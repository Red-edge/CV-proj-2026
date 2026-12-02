#include "cvproj/socketcan_gimbal.hpp"
#include "cvproj/two_axis_gimbal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846;
volatile std::sig_atomic_t interrupted = 0;
void signal_stop(int) { interrupted = 1; }
double monotonic_seconds() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

bool pending(const std::string& value) {
    return value.empty() || value == "pending" || value == "unset" || value == "null";
}

std::string json_string(const std::string& value) {
    std::ostringstream result;
    result << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') result << '\\' << ch;
        else if (ch < 0x20) result << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(ch) << std::dec;
        else result << ch;
    }
    result << '"';
    return result.str();
}

double number(const std::string& value, const std::string& key) {
    std::size_t used = 0;
    double result = 0;
    try { result = std::stod(value, &used); }
    catch (...) { throw std::runtime_error("Invalid numeric setting: " + key); }
    if (used != value.size() || !std::isfinite(result)) throw std::runtime_error("Invalid finite number: " + key);
    return result;
}

std::uint32_t identifier(const std::string& value, const std::string& key) {
    std::size_t used = 0;
    unsigned long result = 0;
    try { result = std::stoul(value, &used, 0); }
    catch (...) { throw std::runtime_error("Invalid CAN identifier: " + key); }
    if (used != value.size() || result > 0x1fffffffUL || value.front() == '-')
        throw std::runtime_error("Invalid CAN identifier: " + key);
    return static_cast<std::uint32_t>(result);
}

bool boolean(const std::string& value, const std::string& key) {
    if (value == "true" || value == "1") return true;
    if (value == "false" || value == "0") return false;
    throw std::runtime_error("Expected true/false for " + key);
}

struct Options {
    std::string config;
    bool real = false;
    bool enable_motion = false;
    bool simulate = false;
    bool validate_only = false;
    double seconds = 0;
    double control_rate_hz = 100;
    double status_rate_hz = 30;
};

void help() {
    std::cout << "cvproj_gimbal: two-axis face-centering servo\n"
                 "  --config PATH       key=value configuration\n"
                 "  --dry-run           default; no SocketCAN device is opened\n"
                 "  --simulate          built-in closed-loop virtual camera/plant\n"
                 "  --seconds N         stop after N seconds (simulate defaults to 10)\n"
                 "  --real --enable-motion   requires complete verified calibration\n"
                 "  --validate-config   report hardware readiness and exit without opening CAN\n"
                 "  --control-rate-hz N --status-rate-hz N\n"
                 "stdin: source frame_id width height cx cy confidence capture_age_ms has_target\n"
                 "source is camera or demo; newline per detection. EOF exits with zero hold.\n"
                 "stdout: JSON lines; dry-run output is virtual, never a motor command.\n";
}

Options options(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") { help(); std::exit(0); }
        else if (arg == "--config") result.config = next();
        else if (arg == "--dry-run") result.real = false;
        else if (arg == "--real") result.real = true;
        else if (arg == "--enable-motion") result.enable_motion = true;
        else if (arg == "--simulate") result.simulate = true;
        else if (arg == "--validate-config") result.validate_only = true;
        else if (arg == "--seconds") result.seconds = number(next(), arg);
        else if (arg == "--control-rate-hz") result.control_rate_hz = number(next(), arg);
        else if (arg == "--status-rate-hz") result.status_rate_hz = number(next(), arg);
        else throw std::runtime_error("Unknown option: " + arg);
    }
    if (result.seconds < 0 || result.control_rate_hz < 20 || result.control_rate_hz > 500 ||
        result.status_rate_hz < 1 || result.status_rate_hz > 100)
        throw std::runtime_error("seconds >= 0, control rate 20..500Hz, status rate 1..100Hz required");
    if (result.simulate && result.real) throw std::runtime_error("--simulate cannot enable hardware");
    if (result.enable_motion && !result.real) throw std::runtime_error("--enable-motion requires --real");
    if (result.simulate && result.seconds == 0) result.seconds = 10;
    return result;
}

using Values = std::map<std::string, std::string>;
Values read_config(const std::string& path) {
    Values values;
    if (path.empty()) return values;
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open configuration: " + path);
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const auto separator = line.find('=');
        if (separator == std::string::npos) throw std::runtime_error("Expected key=value at config line " + std::to_string(line_number));
        const auto key = trim(line.substr(0, separator));
        if (key.empty() || !values.emplace(key, trim(line.substr(separator + 1))).second)
            throw std::runtime_error("Empty/duplicate configuration key: " + key);
    }
    return values;
}

struct Settings {
    cvproj::GimbalServoConfig servo;
    std::string iface = "can0";
    int torque_raw = 200;  // Conservative raw cap; physical Nm must be verified for the exact driver.
    double hardware_watchdog_ms = 0;
    Values values;
};

Settings settings(const Values& values, bool real) {
    Settings result;
    result.values = values;
    result.servo.allow_demo = !real;
    std::set<std::string> accepted = {"mode", "can-interface", "safe-torque-raw", "calibration-verified",
        "axes-mapping-verified", "hardware-watchdog-confirmed", "hardware-watchdog-timeout-ms",
        "target-timeout-ms", "feedback-timeout-ms", "max-loop-gap-ms", "min-confidence"};
    const std::vector<std::string> axis_keys = {"direction", "kp", "ki", "kd", "derivative-tau-s",
        "integral-limit-deg-s", "max-speed-deg-s", "max-accel-deg-s2", "deadband-enter-px",
        "deadband-exit-px", "min-position-deg", "max-position-deg", "limit-margin-deg",
        "fov-deg", "focal-px", "center-px", "id", "feedback-id", "feedback-zero-deg", "axis-deg-per-motor-rev"};
    for (const std::string prefix : {"yaw-", "pitch-"})
        for (const auto& key : axis_keys) accepted.insert(prefix + key);
    for (const auto& entry : values) if (!accepted.count(entry.first))
        throw std::runtime_error("Unknown configuration key: " + entry.first);
    auto mode = values.find("mode");
    if (mode != values.end() && mode->second != "dry-run" && mode->second != "real")
        throw std::runtime_error("Configuration mode must be dry-run or real; CLI flags control hardware activation");
    auto get_number = [&](const std::string& key, double fallback) {
        auto it = values.find(key);
        return it == values.end() || pending(it->second) ? fallback : number(it->second, key);
    };
    auto axis = [&](cvproj::AxisServoConfig& config, const std::string& prefix) {
        const double direction = get_number(prefix + "direction", config.direction);
        if (direction != -1 && direction != 1) throw std::runtime_error(prefix + "direction must be -1 or +1");
        config.direction = static_cast<int>(direction);
        config.kp = get_number(prefix + "kp", config.kp);
        config.ki = get_number(prefix + "ki", config.ki);
        config.kd = get_number(prefix + "kd", config.kd);
        config.derivative_tau_s = get_number(prefix + "derivative-tau-s", config.derivative_tau_s);
        config.integral_limit_deg_s = get_number(prefix + "integral-limit-deg-s", config.integral_limit_deg_s);
        config.max_speed_deg_s = get_number(prefix + "max-speed-deg-s", config.max_speed_deg_s);
        config.max_accel_deg_s2 = get_number(prefix + "max-accel-deg-s2", config.max_accel_deg_s2);
        config.deadband_enter_px = get_number(prefix + "deadband-enter-px", config.deadband_enter_px);
        config.deadband_exit_px = get_number(prefix + "deadband-exit-px", config.deadband_exit_px);
        config.min_position_deg = get_number(prefix + "min-position-deg", config.min_position_deg);
        config.max_position_deg = get_number(prefix + "max-position-deg", config.max_position_deg);
        config.limit_margin_deg = get_number(prefix + "limit-margin-deg", config.limit_margin_deg);
        config.fov_deg = get_number(prefix + "fov-deg", config.fov_deg);
        config.focal_px = get_number(prefix + "focal-px", config.focal_px);
        config.center_px = get_number(prefix + "center-px", config.center_px);
    };
    axis(result.servo.yaw, "yaw-");
    axis(result.servo.pitch, "pitch-");
    result.servo.target_timeout_s = get_number("target-timeout-ms", result.servo.target_timeout_s * 1000) / 1000;
    result.servo.feedback_timeout_s = get_number("feedback-timeout-ms", result.servo.feedback_timeout_s * 1000) / 1000;
    result.servo.max_loop_gap_s = get_number("max-loop-gap-ms", result.servo.max_loop_gap_s * 1000) / 1000;
    result.servo.min_confidence = get_number("min-confidence", result.servo.min_confidence);
    const double torque = get_number("safe-torque-raw", result.torque_raw);
    if (torque != std::floor(torque) || torque < 1 || torque > 500) throw std::runtime_error("safe-torque-raw must be an integer 1..500");
    result.torque_raw = static_cast<int>(torque);
    result.hardware_watchdog_ms = get_number("hardware-watchdog-timeout-ms", 0);
    auto iface = values.find("can-interface");
    if (iface != values.end()) result.iface = iface->second;
    if (result.iface.empty() || result.iface.size() >= 16) throw std::runtime_error("Invalid CAN interface name");
    return result;
}

std::vector<std::string> missing_hardware(const Settings& config) {
    std::vector<std::string> missing;
    const auto& values = config.values;
    for (const std::string key : {"calibration-verified", "axes-mapping-verified", "hardware-watchdog-confirmed"}) {
        auto it = values.find(key);
        if (it == values.end() || pending(it->second) || !boolean(it->second, key)) missing.push_back(key + "=true");
    }
    if (config.hardware_watchdog_ms <= 0 || config.hardware_watchdog_ms > 500)
        missing.push_back("hardware-watchdog-timeout-ms (1..500, verified on the motor)");
    std::vector<std::uint32_t> commands, replies;
    for (const std::string prefix : {"yaw-", "pitch-"}) {
        for (const std::string key : {"id", "feedback-id", "direction", "feedback-zero-deg",
                "min-position-deg", "max-position-deg", "axis-deg-per-motor-rev"}) {
            auto it = values.find(prefix + key);
            if (it == values.end() || pending(it->second)) missing.push_back(prefix + key);
        }
        auto id = values.find(prefix + "id");
        if (id != values.end() && !pending(id->second)) {
            const auto value = identifier(id->second, id->first);
            if ((value & ~0x7fU) != 0x8000U || (value & 0x7fU) == 0 || (value & 0x7fU) == 127)
                missing.push_back(prefix + "id must be extended command 0x8000|node, node 1..126");
            commands.push_back(value);
        }
        auto feedback = values.find(prefix + "feedback-id");
        if (feedback != values.end() && !pending(feedback->second)) replies.push_back(identifier(feedback->second, feedback->first));
        auto ratio = values.find(prefix + "axis-deg-per-motor-rev");
        if (ratio != values.end() && !pending(ratio->second)) {
            const double value = number(ratio->second, ratio->first);
            if (value <= 0 || value > 3600) missing.push_back(prefix + "axis-deg-per-motor-rev must be >0 and <=3600");
        }
        auto zero = values.find(prefix + "feedback-zero-deg");
        if (zero != values.end() && !pending(zero->second))
            (void)number(zero->second, zero->first);
    }
    if (commands.size() == 2 && commands[0] == commands[1]) missing.push_back("yaw/pitch command IDs must be different");
    if (replies.size() == 2 && replies[0] == replies[1]) missing.push_back("yaw/pitch feedback IDs must be different");
    return missing;
}

void validation_json(const std::vector<std::string>& missing) {
    std::cout << "{\"validation_only\":true,\"hardware_output\":false,\"hardware_ready\":" << (missing.empty() ? "true" : "false") << ",\"missing\":[";
    for (std::size_t i = 0; i < missing.size(); ++i) std::cout << (i ? "," : "") << json_string(missing[i]);
    std::cout << "]}" << std::endl;
}

cvproj::SocketCanYawConfig driver_config(const Settings& settings, const std::string& prefix,
                                        const cvproj::AxisServoConfig& axis) {
    cvproj::SocketCanYawConfig config;
    config.iface = settings.iface;
    config.can_id = identifier(settings.values.at(prefix + "id"), prefix + "id");
    config.feedback_can_id = identifier(settings.values.at(prefix + "feedback-id"), prefix + "feedback-id");
    config.dry_run = false;
    config.feedback_zero_deg = number(settings.values.at(prefix + "feedback-zero-deg"), prefix + "feedback-zero-deg");
    config.axis_deg_per_motor_rev = number(settings.values.at(prefix + "axis-deg-per-motor-rev"), prefix + "axis-deg-per-motor-rev");
    config.max_angle_deg = std::max(std::abs(axis.min_position_deg), std::abs(axis.max_position_deg));
    config.limit_margin_deg = axis.limit_margin_deg;
    config.max_rpm = axis.max_speed_deg_s * 60.0 / config.axis_deg_per_motor_rev;
    config.safe_torque_raw = settings.torque_raw;
    config.inner_rate_hz = 100;
    config.inner_feedback_rate_hz = 50;
    config.inner_feedback_timeout_ms = settings.servo.feedback_timeout_s * 1000;
    config.inner_command_timeout_ms = settings.servo.target_timeout_s * 1000;
    config.outer_max_stale_ms = settings.servo.target_timeout_s * 1000;
    config.max_accel_rpm_s = axis.max_accel_deg_s2 * 60.0 / config.axis_deg_per_motor_rev;
    config.inner_mode = "driver-speed";
    return config;
}

cvproj::AxisServoFeedback feedback(const cvproj::YawCommand& value, double degrees_per_rev) {
    return {value.current_yaw_deg, value.measured_rpm * degrees_per_rev / 60.0,
            value.feedback_age_ms / 1000.0, value.feedback_age_ms >= 0, false};
}

struct Input {
    cvproj::VisualServoTarget target;
    double received_s = 0;
    bool have = false;
    bool eof = false;
    std::string buffer;
};

void parse_line(const std::string& line, Input& input, double now) {
    if (trim(line).empty()) return;
    std::istringstream stream(line);
    cvproj::VisualServoTarget target;
    std::string source, extra;
    double age_ms = 0;
    int has_target = 0;
    if (!(stream >> source >> target.frame_id >> target.width >> target.height >> target.cx >> target.cy >> target.confidence >> age_ms >> has_target) || (stream >> extra))
        throw std::runtime_error("Invalid input line; expected nine whitespace-separated fields");
    if (source != "camera" && source != "demo") throw std::runtime_error("Input source must be camera or demo");
    if (target.frame_id < 0 || target.width <= 0 || target.height <= 0 ||
        !std::isfinite(target.cx) || !std::isfinite(target.cy) || !std::isfinite(target.confidence) ||
        !std::isfinite(age_ms) || age_ms < 0 || target.confidence < 0 || target.confidence > 1 ||
        (has_target != 0 && has_target != 1)) throw std::runtime_error("Input geometry, confidence or age is invalid");
    target.source = source == "camera" ? cvproj::TargetSource::Camera : cvproj::TargetSource::Demo;
    target.age_s = age_ms / 1000.0;
    target.has_target = has_target != 0;
    input.target = target;
    input.received_s = now;
    input.have = true;
}

void poll_input(Input& input, double now) {
#if defined(__linux__) || defined(__APPLE__)
    char block[4096];
    while (!input.eof) {
        const auto count = ::read(STDIN_FILENO, block, sizeof(block));
        if (count == 0) { input.eof = true; break; }
        if (count < 0) break;
        input.buffer.append(block, static_cast<std::size_t>(count));
        if (input.buffer.size() > 65536) throw std::runtime_error("Input line buffer exceeded its bound");
        for (;;) {
            const auto end = input.buffer.find('\n');
            if (end == std::string::npos) break;
            const auto line = input.buffer.substr(0, end);
            input.buffer.erase(0, end + 1);
            parse_line(line, input, now);
        }
    }
    if (input.eof && !input.buffer.empty()) { parse_line(input.buffer, input, now); input.buffer.clear(); }
#else
    (void)input; (void)now;
    throw std::runtime_error("Streaming input requires POSIX; use --simulate for portable validation");
#endif
}

void emit(const cvproj::GimbalServoCommand& command, const cvproj::AxisServoFeedback& yaw,
          const cvproj::AxisServoFeedback& pitch, double elapsed, bool real, bool simulation,
          const std::string& source, bool final = false) {
    std::cout << std::setprecision(10) << "{\"source\":" << json_string(source)
        << ",\"mode\":" << json_string(real ? "real" : "dry-run")
        << ",\"hardware_output\":" << (real ? "true" : "false")
        << ",\"closed_loop_simulation\":" << (simulation ? "true" : "false")
        << ",\"final\":" << (final ? "true" : "false")
        << ",\"elapsed_s\":" << elapsed << ",\"armed\":" << (command.armed ? "true" : "false")
        << ",\"reason\":" << json_string(command.reason) << ",\"frame_id\":" << command.target_frame_id
        << ",\"yaw_deg_s\":" << command.yaw_deg_s << ",\"pitch_deg_s\":" << command.pitch_deg_s
        << ",\"yaw_position_deg\":" << yaw.position_deg << ",\"pitch_position_deg\":" << pitch.position_deg
        << ",\"error_x_px\":" << command.error_x_px << ",\"error_y_px\":" << command.error_y_px
        << ",\"yaw_error_deg\":" << command.yaw_error_deg << ",\"pitch_error_deg\":" << command.pitch_error_deg
        << ",\"target_age_s\":" << command.target_age_s
        << ",\"limited\":" << ((command.yaw_limited || command.pitch_limited) ? "true" : "false")
        << ",\"yaw_reason\":" << json_string(command.yaw_reason)
        << ",\"pitch_reason\":" << json_string(command.pitch_reason) << "}" << std::endl;
    if (!std::cout) throw std::runtime_error("Status output closed; stopping control");
}

int run(int argc, char** argv) {
    const auto args = options(argc, argv);
    const auto config = settings(read_config(args.config), args.real);
    cvproj::TwoAxisGimbalServo servo(config.servo);  // Validates all pure control settings before any device access.
    const auto missing = missing_hardware(config);
    if (args.validate_only) { validation_json(missing); return missing.empty() ? 0 : 2; }
    if (args.real && (!args.enable_motion || !missing.empty())) {
        validation_json(missing);
        throw std::runtime_error("Hardware is disabled: --enable-motion and fully verified calibration are required");
    }
    std::signal(SIGINT, signal_stop);
    std::signal(SIGTERM, signal_stop);
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    if (!args.simulate) {
#if defined(__linux__) || defined(__APPLE__)
        const int flags = ::fcntl(STDIN_FILENO, F_GETFL, 0);
        if (flags < 0 || ::fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK) < 0)
            throw std::runtime_error("Cannot make input nonblocking");
#endif
    }
    Input input;
    if (args.real) {
        const double deadline = monotonic_seconds() + 2.0;
        while (!input.have && !input.eof && monotonic_seconds() < deadline && !interrupted) {
            poll_input(input, monotonic_seconds());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (!input.have || input.target.source != cvproj::TargetSource::Camera || !input.target.has_target ||
            input.target.age_s > config.servo.target_timeout_s)
            throw std::runtime_error("Real mode requires a fresh camera target before opening any CAN device");
    }
    std::unique_ptr<cvproj::SocketCanYawController> yaw_driver, pitch_driver;
    cvproj::SocketCanYawConfig yaw_config, pitch_config;
    cvproj::AxisServoFeedback yaw{0, 0, 0, true, false}, pitch{0, 0, 0, true, false};
    if (args.real) {
        yaw_config = driver_config(config, "yaw-", config.servo.yaw);
        pitch_config = driver_config(config, "pitch-", config.servo.pitch);
        yaw_driver = std::make_unique<cvproj::SocketCanYawController>(yaw_config);
        pitch_driver = std::make_unique<cvproj::SocketCanYawController>(pitch_config);
        std::string error;
        if (!yaw_driver->open(&error) || !pitch_driver->open(&error)) throw std::runtime_error(error);
        yaw = feedback(yaw_driver->snapshot(), yaw_config.axis_deg_per_motor_rev);
        pitch = feedback(pitch_driver->snapshot(), pitch_config.axis_deg_per_motor_rev);
    }
    const double started = monotonic_seconds();
    if (!servo.arm(yaw, pitch, started)) throw std::runtime_error("Arming rejected: " + servo.snapshot().reason);
    auto previous = started;
    auto next_status = started;
    auto next_tick = Clock::now();
    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / args.control_rate_hz));
    cvproj::GimbalServoCommand command;
    cvproj::VisualServoTarget simulated_target;
    double simulated_frame_time = started;
    std::string source = args.simulate ? "demo" : "unknown";
    while (!interrupted) {
        const double now = monotonic_seconds();
        const double elapsed = now - started;
        if (args.seconds > 0 && elapsed >= args.seconds) break;
        const double dt = std::clamp(now - previous, 0.0, .1);
        previous = now;
        if (args.real) {
            yaw = feedback(yaw_driver->snapshot(), yaw_config.axis_deg_per_motor_rev);
            pitch = feedback(pitch_driver->snapshot(), pitch_config.axis_deg_per_motor_rev);
        } else {
            yaw.position_deg += yaw.velocity_deg_s * dt;
            pitch.position_deg += pitch.velocity_deg_s * dt;
            yaw.age_s = pitch.age_s = 0;
        }
        cvproj::VisualServoTarget target;
        if (args.simulate) {
            const auto frame_id = static_cast<std::int64_t>(elapsed * 60.5);
            if (simulated_target.frame_id != frame_id) {
                simulated_target.width = 720; simulated_target.height = 540;
                const double fx = 360.0 / std::tan(config.servo.yaw.fov_deg * kPi / 360.0);
                const double fy = 270.0 / std::tan(config.servo.pitch.fov_deg * kPi / 360.0);
                simulated_target.cx = 360.0 + fx * std::tan((8.0 - yaw.position_deg) * kPi / 180.0);
                simulated_target.cy = 270.0 - fy * std::tan((5.0 - pitch.position_deg) * kPi / 180.0);
                simulated_target.frame_id = frame_id;
                simulated_target.confidence = 1; simulated_target.has_target = true;
                simulated_target.source = cvproj::TargetSource::Demo;
                simulated_frame_time = now;
            }
            target = simulated_target;
            target.age_s = now - simulated_frame_time;
        } else {
            poll_input(input, now);
            if (input.have) {
                target = input.target;
                target.age_s += std::max(0.0, now - input.received_s);
                source = target.source == cvproj::TargetSource::Camera ? "camera" : "demo";
            }
            if (input.eof) break;
            if (args.real && input.have && target.source != cvproj::TargetSource::Camera)
                throw std::runtime_error("Demo input cannot drive hardware");
        }
        command = servo.update(target, yaw, pitch, now);
        if (args.real) {
            std::string ignored;
            const bool active = command.armed && command.reason == "tracking";
            yaw_driver->update_velocity_axis_deg_s(command.yaw_deg_s, active, target.frame_id, target.age_s * 1000, &ignored);
            pitch_driver->update_velocity_axis_deg_s(command.pitch_deg_s, active, target.frame_id, target.age_s * 1000, &ignored);
        } else {
            yaw.velocity_deg_s = command.yaw_deg_s;
            pitch.velocity_deg_s = command.pitch_deg_s;
        }
        if (now >= next_status) {
            emit(command, yaw, pitch, elapsed, args.real, args.simulate, source);
            next_status = now + 1.0 / args.status_rate_hz;
        }
        next_tick += period;
        std::this_thread::sleep_until(next_tick);
        if (Clock::now() > next_tick + period) next_tick = Clock::now();
    }
    const auto last_command = command;
    servo.disarm(interrupted ? "signal_stop" : "input_end");
    command = servo.snapshot();
    command.error_x_px = last_command.error_x_px;
    command.error_y_px = last_command.error_y_px;
    command.target_frame_id = last_command.target_frame_id;
    if (args.real) {
        std::string ignored;
        yaw_driver->update_velocity_axis_deg_s(0, false, -1, 0, &ignored);
        pitch_driver->update_velocity_axis_deg_s(0, false, -1, 0, &ignored);
        // close() joins the inner loop and sends zero speed, without the legacy
        // stop/coast command which could release a gravity-loaded pitch axis.
        yaw_driver->close(); pitch_driver->close();
    }
    yaw.velocity_deg_s = pitch.velocity_deg_s = 0;
    emit(command, yaw, pitch, monotonic_seconds() - started, args.real, args.simulate, source, true);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& error) { std::cerr << "cvproj_gimbal: " << error.what() << '\n'; return 2; }
}
