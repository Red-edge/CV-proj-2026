#include "cvproj/two_axis_gimbal.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace cvproj;
constexpr double pi = 3.14159265358979323846;

void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

void near(double value, double expected, double tolerance, const std::string& message) {
    require(std::isfinite(value) && std::abs(value - expected) <= tolerance, message);
}

AxisServoFeedback feedback(double position = 0.0, double speed = 0.0, double age = 0.0) {
    return {position, speed, age, true, false};
}

VisualServoTarget target(std::int64_t id = 1, double cx = 480.0, double cy = 180.0) {
    VisualServoTarget value;
    value.frame_id = id;
    value.width = 720;
    value.height = 540;
    value.cx = cx;
    value.cy = cy;
    value.confidence = 0.9;
    value.has_target = true;
    value.source = TargetSource::Camera;
    return value;
}

void stopped(const GimbalServoCommand& command, const std::string& reason) {
    near(command.yaw_deg_s, 0.0, 0.0, reason + ": yaw must stop");
    near(command.pitch_deg_s, 0.0, 0.0, reason + ": pitch must stop");
    require(command.reason == reason, "Wrong stop reason: expected " + reason + ", got " + command.reason);
}

void initial_disarm_and_signs() {
    TwoAxisGimbalServo servo;
    stopped(servo.update(target(), feedback(), feedback(), 0.0), "disarmed");
    require(servo.arm(feedback(), feedback(), 0.0), "Virtual arm should succeed");
    auto command = servo.update(target(1, 500.0, 400.0), feedback(), feedback(), 0.01);
    require(command.armed && command.yaw_deg_s > 0.0 && command.pitch_deg_s < 0.0,
            "Right/down image errors must yield positive yaw/negative pitch in logical coordinates");
    servo.disarm();
    stopped(servo.update(target(2), feedback(), feedback(), 0.02), "disarmed");
}

void closed_loop_convergence(int yaw_direction) {
    GimbalServoConfig config;
    config.yaw.direction = yaw_direction;
    TwoAxisGimbalServo servo(config);
    require(servo.arm(feedback(), feedback(), 0.0), "Synthetic plant arm failed");
    double yaw = 0.0, pitch = 0.0, yaw_speed = 0.0, pitch_speed = 0.0;
    const double world_yaw = 7.0, world_pitch = -4.0;
    const double fx = 360.0 / std::tan(config.yaw.fov_deg * pi / 360.0);
    const double fy = 270.0 / std::tan(config.pitch.fov_deg * pi / 360.0);
    auto observation = target();
    GimbalServoCommand command;
    double previous_yaw_rate = 0.0, previous_pitch_rate = 0.0;
    for (int step = 1; step <= 2000; ++step) {
        const double now = step * 0.01;
        // Camera observations arrive at 50Hz while the servo loop is 100Hz.
        if (step == 1 || step % 2 == 0) {
            observation = target(step,
                360.0 + fx * std::tan((world_yaw - yaw_direction * yaw) * pi / 180.0),
                270.0 - fy * std::tan((world_pitch - pitch) * pi / 180.0));
        }
        observation.age_s = step % 2 == 1 && step != 1 ? 0.01 : 0.0;
        command = servo.update(observation, feedback(yaw, yaw_speed), feedback(pitch, pitch_speed), now);
        require(command.armed, "Synthetic closed loop unexpectedly disarmed: " + command.reason);
        require(std::abs(command.yaw_deg_s) <= config.yaw.max_speed_deg_s + 1e-9, "Yaw speed exceeded bound");
        require(std::abs(command.pitch_deg_s) <= config.pitch.max_speed_deg_s + 1e-9, "Pitch speed exceeded bound");
        // Deadband entry is an intentional immediate hold. During normal
        // tracking, commanded acceleration must remain bounded.
        if (command.yaw_reason != "deadband")
            require(std::abs(command.yaw_deg_s - previous_yaw_rate) <= config.yaw.max_accel_deg_s2 * 0.01 + 1e-9,
                    "Yaw normal-tracking acceleration exceeded bound");
        if (command.pitch_reason != "deadband")
            require(std::abs(command.pitch_deg_s - previous_pitch_rate) <= config.pitch.max_accel_deg_s2 * 0.01 + 1e-9,
                    "Pitch normal-tracking acceleration exceeded bound");
        previous_yaw_rate = yaw_speed = command.yaw_deg_s;
        previous_pitch_rate = pitch_speed = command.pitch_deg_s;
        yaw += yaw_speed * 0.01;
        pitch += pitch_speed * 0.01;
    }
    const double ex = fx * std::tan((world_yaw - yaw_direction * yaw) * pi / 180.0);
    const double ey = -fy * std::tan((world_pitch - pitch) * pi / 180.0);
    require(std::abs(ex) <= config.yaw.deadband_enter_px + 0.1, "Yaw failed to converge into pixel deadband");
    require(std::abs(ey) <= config.pitch.deadband_enter_px + 0.1, "Pitch failed to converge into pixel deadband");
    stopped(command, "centered");
}

void deadband_hysteresis() {
    TwoAxisGimbalServo servo;
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    auto command = servo.update(target(1, 368.0, 270.0), feedback(), feedback(), 0.01);
    stopped(command, "centered");
    command = servo.update(target(2, 371.0, 270.0), feedback(), feedback(), 0.02);
    require(command.yaw_deg_s > 0.0, "Must start beyond exit deadband");
    command = servo.update(target(3, 368.0, 270.0), feedback(), feedback(), 0.03);
    require(command.yaw_deg_s > 0.0, "Hysteresis must retain tracking between enter/exit thresholds");
    command = servo.update(target(4, 365.0, 270.0), feedback(), feedback(), 0.04);
    stopped(command, "centered");
    command = servo.update(target(5, 368.0, 270.0), feedback(), feedback(), 0.05);
    stopped(command, "centered");
}

void vision_loss_and_stale_frames() {
    TwoAxisGimbalServo servo;
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    require(servo.update(target(1), feedback(), feedback(), 0.01).yaw_deg_s > 0.0, "Expected tracking");
    auto lost = target(2);
    lost.has_target = false;
    auto command = servo.update(lost, feedback(), feedback(), 0.02);
    stopped(command, "target_lost");
    require(command.armed, "Temporary vision loss should retain arm with zero velocity");
    auto frame = target(3);
    require(servo.update(frame, feedback(), feedback(), 0.03).yaw_deg_s > 0.0, "Fresh vision should resume");
    // Repeated age_s=0 must not turn one frozen image into fresh observations.
    for (int step = 4; step <= 35; ++step)
        command = servo.update(frame, feedback(), feedback(), step * 0.01);
    stopped(command, "target_stale");
    require(command.target_age_s >= 0.30, "Repeated frame did not accumulate its original age");
    frame = target(4);
    frame.age_s = 0.25;
    stopped(servo.update(frame, feedback(), feedback(), 0.36), "target_stale");
}

void repeated_metadata_and_sequence() {
    TwoAxisGimbalServo servo;
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    servo.update(target(10), feedback(), feedback(), 0.01);
    auto tampered = target(10);
    tampered.width = 1280;
    stopped(servo.update(tampered, feedback(), feedback(), 0.02), "repeated_frame_changed");
    require(servo.update(target(11), feedback(), feedback(), 0.03).yaw_deg_s > 0.0, "New frame should be accepted");
    auto command = servo.update(target(1), feedback(), feedback(), 0.04);
    stopped(command, "frame_sequence_reversed");
    require(!command.armed, "Frame source restart must latch disarm");
    stopped(servo.update(target(12), feedback(), feedback(), 0.05), "frame_sequence_reversed");
}

void source_isolation() {
    auto demo = target();
    demo.source = TargetSource::Demo;
    TwoAxisGimbalServo real_servo;
    require(real_servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    stopped(real_servo.update(demo, feedback(), feedback(), 0.01), "demo_rejected");
    GimbalServoConfig simulation;
    simulation.allow_demo = true;
    TwoAxisGimbalServo virtual_servo(simulation);
    require(virtual_servo.arm(feedback(), feedback(), 0.0), "Virtual arm failed");
    require(virtual_servo.update(demo, feedback(), feedback(), 0.01).yaw_deg_s > 0.0,
            "Explicit driver-free simulation should accept demo input");
    stopped(virtual_servo.update(target(2), feedback(), feedback(), 0.02), "source_changed");
    require(!virtual_servo.armed(), "Source epoch change should latch disarm");
}

void feedback_and_loop_faults() {
    TwoAxisGimbalServo servo;
    require(!servo.arm(feedback(0.0, 1.0), feedback(), 0.0), "Must not arm an already-moving motor");
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    auto command = servo.update(target(), feedback(0.0, 0.0, 0.16), feedback(), 0.01);
    stopped(command, "yaw_feedback_stale");
    require(!command.armed, "Stale motor feedback must latch disarm");
    require(servo.arm(feedback(), feedback(), 0.02), "Explicit rearm failed");
    auto bad = feedback();
    bad.fault = true;
    stopped(servo.update(target(), feedback(), bad, 0.03), "pitch_motor_fault");
    require(servo.arm(feedback(), feedback(), 0.04), "Explicit rearm failed");
    stopped(servo.update(target(), feedback(), feedback(), 0.151), "loop_timeout");
    require(servo.arm(feedback(), feedback(), 0.2), "Explicit rearm failed");
    stopped(servo.update(target(), feedback(), feedback(), 0.19), "clock_reversed");
}

void position_limits_and_braking() {
    GimbalServoConfig config;
    config.yaw.min_position_deg = -3.0;
    config.yaw.max_position_deg = 3.0;
    config.yaw.limit_margin_deg = 1.0;
    TwoAxisGimbalServo servo(config);
    require(!servo.arm(feedback(3.1), feedback(), 0.0), "Arm outside allowed position must fail");
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    double position = 0.0;
    bool saw_limit = false;
    for (int step = 1; step <= 1500; ++step) {
        auto command = servo.update(target(step, 600.0, 270.0), feedback(position), feedback(), step * 0.01);
        require(command.armed, "Valid limit approach must not spuriously disarm");
        saw_limit = saw_limit || command.yaw_reason == "soft_limit";
        position += command.yaw_deg_s * 0.01;
        require(position <= 3.0 + 1e-9, "Command trajectory crossed software limit");
    }
    require(saw_limit && position > 2.9, "Expected smooth approach to upper position boundary");
    auto command = servo.update(target(1501, 600.0, 270.0), feedback(3.0), feedback(), 15.01);
    near(command.yaw_deg_s, 0.0, 0.0, "Outward rate at upper boundary must be zero");
    command = servo.update(target(1502, 100.0, 270.0), feedback(3.0), feedback(), 15.02);
    require(command.yaw_deg_s < 0.0, "At upper boundary an inward command must remain available");
    command = servo.update(target(1503), feedback(3.06), feedback(), 15.03);
    stopped(command, "yaw_outside_position_limits");
    require(!command.armed, "Outside-limit feedback must latch disarm");
}

void invalid_numeric_inputs() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const double value : {nan, inf}) {
        GimbalServoConfig invalid;
        invalid.yaw.kp = value;
        bool threw = false;
        try { TwoAxisGimbalServo servo(invalid); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "Nonfinite configuration must be rejected");
    }
    TwoAxisGimbalServo servo;
    require(!servo.arm(feedback(), feedback(), nan), "Nonfinite arm clock must be rejected");
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    auto invalid = target();
    invalid.cx = nan;
    stopped(servo.update(invalid, feedback(), feedback(), 0.01), "target_invalid");
    invalid = target(2, 721.0, 270.0);
    stopped(servo.update(invalid, feedback(), feedback(), 0.02), "target_invalid");
    invalid = target(3);
    invalid.age_s = -1.0;
    stopped(servo.update(invalid, feedback(), feedback(), 0.03), "target_age_invalid");
    invalid = target(4);
    invalid.confidence = 0.1;
    stopped(servo.update(invalid, feedback(), feedback(), 0.04), "low_confidence");
    auto bad_feedback = feedback();
    bad_feedback.position_deg = nan;
    auto command = servo.update(target(5), bad_feedback, feedback(), 0.05);
    stopped(command, "yaw_feedback_invalid");
    require(!command.armed && std::isfinite(command.error_x_px) && std::isfinite(command.target_age_s),
            "Invalid numeric state must not leak nonfinite commands or status");
}

void camera_geometry_and_resolution() {
    GimbalServoConfig config;
    config.yaw.center_px = 400.0;
    config.yaw.focal_px = 500.0;
    config.pitch.center_px = 250.0;
    config.pitch.focal_px = 600.0;
    TwoAxisGimbalServo servo(config);
    require(servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    auto command = servo.update(target(1, 500.0, 350.0), feedback(), feedback(), 0.01);
    near(command.yaw_error_deg, std::atan2(100.0, 500.0) * 180.0 / pi, 1e-9, "Calibrated yaw geometry mismatch");
    near(command.pitch_error_deg, -std::atan2(100.0, 600.0) * 180.0 / pi, 1e-9, "Calibrated pitch geometry mismatch");
    TwoAxisGimbalServo default_servo;
    require(default_servo.arm(feedback(), feedback(), 0.0), "Arm failed");
    auto larger = target(1, 640.0, 360.0);
    larger.width = 1280;
    larger.height = 720;
    stopped(default_servo.update(larger, feedback(), feedback(), 0.01), "centered");
}
}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"initial_disarm_and_axis_signs", initial_disarm_and_signs},
        {"two_axis_closed_loop_convergence", [] { closed_loop_convergence(1); }},
        {"reversed_yaw_mount_convergence", [] { closed_loop_convergence(-1); }},
        {"deadband_hysteresis", deadband_hysteresis},
        {"vision_loss_and_repeated_frame_timeout", vision_loss_and_stale_frames},
        {"repeated_metadata_and_source_restart", repeated_metadata_and_sequence},
        {"demo_isolation", source_isolation},
        {"feedback_and_loop_faults", feedback_and_loop_faults},
        {"position_limits_and_braking", position_limits_and_braking},
        {"invalid_numeric_inputs", invalid_numeric_inputs},
        {"calibrated_geometry_and_resolution", camera_geometry_and_resolution},
    };
    int failed = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n';
        }
    }
    std::cout << (tests.size() - failed) << '/' << tests.size() << " servo tests passed\n";
    return failed ? 1 : 0;
}
