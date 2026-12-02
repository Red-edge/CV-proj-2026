#include "cvproj/two_axis_gimbal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cvproj {
namespace {
constexpr double pi = 3.14159265358979323846;

bool finite(double value) { return std::isfinite(value); }

double angle_from_pixel(double error_px, int extent, const AxisServoConfig& axis) {
    const double focal = axis.focal_px > 0.0 ? axis.focal_px :
        (extent * 0.5) / std::tan(axis.fov_deg * pi / 360.0);
    return std::atan2(error_px, focal) * 180.0 / pi * axis.direction;
}

void validate_axis(const AxisServoConfig& axis) {
    if (axis.direction != -1 && axis.direction != 1)
        throw std::invalid_argument("Axis direction must be -1 or +1");
    const double nonnegative[] = {axis.kp, axis.ki, axis.kd,
        axis.derivative_tau_s, axis.integral_limit_deg_s,
        axis.deadband_enter_px, axis.deadband_exit_px, axis.limit_margin_deg,
        axis.focal_px};
    for (const double value : nonnegative)
        if (!finite(value) || value < 0.0)
            throw std::invalid_argument("Servo gains, margins and focal length must be finite and nonnegative");
    if (!finite(axis.max_speed_deg_s) || axis.max_speed_deg_s <= 0.0 ||
        !finite(axis.max_accel_deg_s2) || axis.max_accel_deg_s2 <= 0.0)
        throw std::invalid_argument("Servo speed and acceleration bounds must be positive");
    if (axis.deadband_enter_px > axis.deadband_exit_px)
        throw std::invalid_argument("Deadband enter must not exceed exit");
    if (!finite(axis.min_position_deg) || !finite(axis.max_position_deg) ||
        axis.min_position_deg >= axis.max_position_deg ||
        axis.limit_margin_deg >= (axis.max_position_deg - axis.min_position_deg) * 0.5)
        throw std::invalid_argument("Invalid axis position window or soft-limit margin");
    if (!finite(axis.fov_deg) || axis.fov_deg <= 0.0 || axis.fov_deg >= 180.0 ||
        !finite(axis.center_px) || (axis.center_px < 0.0 && axis.center_px != -1.0))
        throw std::invalid_argument("Invalid camera geometry");
}

bool same_frame_contents(const VisualServoTarget& a, const VisualServoTarget& b) {
    return a.width == b.width && a.height == b.height && a.cx == b.cx &&
        a.cy == b.cy && a.confidence == b.confidence && a.has_target == b.has_target &&
        a.source == b.source;
}
}  // namespace

GimbalServoConfig::GimbalServoConfig() {
    pitch.direction = -1;
    pitch.min_position_deg = -10.0;
    pitch.max_position_deg = 10.0;
    pitch.fov_deg = 55.0;
}

TwoAxisGimbalServo::TwoAxisGimbalServo(GimbalServoConfig config)
    : config_(std::move(config)) {
    validate_axis(config_.yaw);
    validate_axis(config_.pitch);
    const double positive[] = {config_.target_timeout_s, config_.feedback_timeout_s,
        config_.max_loop_gap_s};
    for (const double value : positive)
        if (!finite(value) || value <= 0.0)
            throw std::invalid_argument("Servo timeouts must be finite and positive");
    if (!finite(config_.min_confidence) || config_.min_confidence < 0.0 ||
        config_.min_confidence > 1.0 || !finite(config_.arm_max_velocity_deg_s) ||
        config_.arm_max_velocity_deg_s < 0.0 || !finite(config_.position_tolerance_deg) ||
        config_.position_tolerance_deg < 0.0)
        throw std::invalid_argument("Invalid servo confidence or arm tolerances");
}

void TwoAxisGimbalServo::reset_dynamics() {
    axes_ = {};
}

std::string TwoAxisGimbalServo::feedback_issue(const AxisServoFeedback& feedback,
                                             const AxisServoConfig& axis) const {
    if (!feedback.valid) return "feedback_missing";
    if (!finite(feedback.position_deg) || !finite(feedback.velocity_deg_s) ||
        !finite(feedback.age_s) || feedback.age_s < 0.0) return "feedback_invalid";
    if (feedback.fault) return "motor_fault";
    if (feedback.age_s > config_.feedback_timeout_s) return "feedback_stale";
    if (feedback.position_deg < axis.min_position_deg - config_.position_tolerance_deg ||
        feedback.position_deg > axis.max_position_deg + config_.position_tolerance_deg)
        return "outside_position_limits";
    return {};
}

bool TwoAxisGimbalServo::arm(const AxisServoFeedback& yaw,
                            const AxisServoFeedback& pitch, double now_s) {
    if (!finite(now_s) || now_s < 0.0) {
        disarm("clock_invalid");
        return false;
    }
    const auto yaw_issue = feedback_issue(yaw, config_.yaw);
    const auto pitch_issue = feedback_issue(pitch, config_.pitch);
    if (!yaw_issue.empty() || !pitch_issue.empty()) {
        disarm(!yaw_issue.empty() ? "yaw_" + yaw_issue : "pitch_" + pitch_issue);
        return false;
    }
    if (std::abs(yaw.velocity_deg_s) > config_.arm_max_velocity_deg_s ||
        std::abs(pitch.velocity_deg_s) > config_.arm_max_velocity_deg_s) {
        disarm("motor_moving_at_arm");
        return false;
    }
    if (armed_) return true;
    reset_dynamics();
    command_ = {};
    armed_ = true;
    have_tick_ = true;
    have_frame_ = false;
    last_tick_s_ = now_s;
    last_sample_s_ = now_s;
    command_.armed = true;
    command_.reason = "awaiting_target";
    return true;
}

void TwoAxisGimbalServo::disarm(const std::string& reason) {
    armed_ = false;
    have_tick_ = false;
    have_frame_ = false;
    reset_dynamics();
    command_ = {};
    command_.reason = reason;
}

bool TwoAxisGimbalServo::armed() const noexcept { return armed_; }

const GimbalServoCommand& TwoAxisGimbalServo::snapshot() const noexcept { return command_; }

GimbalServoCommand TwoAxisGimbalServo::hold(const std::string& reason) {
    reset_dynamics();
    last_sample_s_ = last_tick_s_;
    command_.yaw_deg_s = command_.pitch_deg_s = 0.0;
    command_.yaw_limited = command_.pitch_limited = false;
    command_.yaw_accel_limited = command_.pitch_accel_limited = false;
    command_.armed = armed_;
    command_.reason = reason;
    command_.yaw_reason = command_.pitch_reason = "stopped";
    return command_;
}

void TwoAxisGimbalServo::update_axis_target(const AxisServoConfig& axis,
                                           AxisState& state, double pixel_error,
                                           double angle_error, double sample_dt) {
    const double magnitude = std::abs(pixel_error);
    if (state.active ? magnitude <= axis.deadband_enter_px : magnitude < axis.deadband_exit_px) {
        state = {};
        return;
    }
    state.active = true;
    const double dt = std::max(0.0, sample_dt);
    if (state.have_previous_error && dt > 1e-9) {
        const double derivative = (angle_error - state.previous_error) / dt;
        const double alpha = axis.derivative_tau_s > 0.0 ?
            dt / (axis.derivative_tau_s + dt) : 1.0;
        state.derivative += alpha * (derivative - state.derivative);
    } else {
        state.derivative = 0.0;
    }
    state.previous_error = angle_error;
    state.have_previous_error = true;
    double next_integral = std::clamp(state.integral + angle_error * dt,
        -axis.integral_limit_deg_s, axis.integral_limit_deg_s);
    const double candidate = axis.kp * angle_error + axis.ki * next_integral +
        axis.kd * state.derivative;
    // Conditional integration: do not accumulate more error into a saturated
    // speed command. Limit braking separately clears the integral as well.
    if (axis.ki > 0.0 && !((candidate > axis.max_speed_deg_s && angle_error > 0.0) ||
                         (candidate < -axis.max_speed_deg_s && angle_error < 0.0)))
        state.integral = next_integral;
    state.desired_speed = axis.kp * angle_error + axis.ki * state.integral +
        axis.kd * state.derivative;
}

double TwoAxisGimbalServo::axis_speed(const AxisServoConfig& axis, AxisState& state,
                                     const AxisServoFeedback& feedback, double dt,
                                     bool* limited, bool* accel_limited, std::string* reason) {
    *limited = *accel_limited = false;
    if (!state.active) {
        state.speed = 0.0;
        *reason = "deadband";
        return 0.0;
    }
    double desired = std::clamp(state.desired_speed,
        -axis.max_speed_deg_s, axis.max_speed_deg_s);
    *limited = desired != state.desired_speed;
    *reason = *limited ? "speed_limited" : "tracking";
    const double step = axis.max_accel_deg_s2 * std::max(0.0, dt);
    double speed = std::clamp(desired, state.speed - step, state.speed + step);
    *accel_limited = speed != desired;
    // Clip the actual rate after the ordinary acceleration limiter, so a
    // retained outward rate cannot push farther into a position boundary.
    const double distance = speed >= 0.0 ?
        axis.max_position_deg - feedback.position_deg :
        feedback.position_deg - axis.min_position_deg;
    const double remaining = std::max(0.0, distance);
    const double soft_fraction = axis.limit_margin_deg > 0.0 ?
        std::clamp(remaining / axis.limit_margin_deg, 0.0, 1.0) : (remaining > 0.0 ? 1.0 : 0.0);
    const double permitted = std::min(axis.max_speed_deg_s * soft_fraction,
        std::sqrt(2.0 * axis.max_accel_deg_s2 * remaining));
    if (std::abs(speed) > permitted) {
        speed = std::copysign(permitted, speed);
        *limited = true;
        *reason = "soft_limit";
        state.integral = 0.0;
    }
    state.speed = speed;
    return speed;
}

GimbalServoCommand TwoAxisGimbalServo::update(const VisualServoTarget& target,
                                            const AxisServoFeedback& yaw,
                                            const AxisServoFeedback& pitch, double now_s) {
    if (!armed_) return command_;
    if (!finite(now_s) || now_s < 0.0) {
        disarm("clock_invalid");
        return command_;
    }
    if (have_tick_ && now_s < last_tick_s_) {
        disarm("clock_reversed");
        return command_;
    }
    const double dt = have_tick_ ? now_s - last_tick_s_ : 0.0;
    if (dt > config_.max_loop_gap_s) {
        disarm("loop_timeout");
        return command_;
    }
    const auto yaw_issue = feedback_issue(yaw, config_.yaw);
    const auto pitch_issue = feedback_issue(pitch, config_.pitch);
    if (!yaw_issue.empty() || !pitch_issue.empty()) {
        disarm(!yaw_issue.empty() ? "yaw_" + yaw_issue : "pitch_" + pitch_issue);
        return command_;
    }
    have_tick_ = true;
    last_tick_s_ = now_s;
    command_.yaw_feedback_age_s = yaw.age_s;
    command_.pitch_feedback_age_s = pitch.age_s;
    if (target.source == TargetSource::Demo && !config_.allow_demo)
        return hold("demo_rejected");
    if (target.source != TargetSource::Camera && target.source != TargetSource::Demo)
        return hold("source_invalid");
    if (!finite(target.age_s) || target.age_s < 0.0) return hold("target_age_invalid");
    if (!target.has_target) return hold("target_lost");
    if (target.frame_id < 0 || target.width <= 0 || target.height <= 0 ||
        !finite(target.cx) || !finite(target.cy) ||
        target.cx < 0.0 || target.cx > target.width || target.cy < 0.0 || target.cy > target.height ||
        !finite(target.confidence) || target.confidence < 0.0 || target.confidence > 1.0)
        return hold("target_invalid");
    if (target.confidence < config_.min_confidence) return hold("low_confidence");
    if (have_frame_ && target.frame_id < frame_id_) {
        disarm("frame_sequence_reversed");
        return command_;
    }
    if (have_frame_ && target.source != source_) {
        disarm("source_changed");
        return command_;
    }
    const bool new_frame = !have_frame_ || target.frame_id != frame_id_;
    if (new_frame) {
        frame_first_seen_s_ = now_s;
        frame_initial_age_s_ = target.age_s;
    } else if (!same_frame_contents(target, cached_target_)) {
        return hold("repeated_frame_changed");
    }
    command_.target_frame_id = target.frame_id;
    command_.target_age_s = std::max(target.age_s,
        frame_initial_age_s_ + now_s - frame_first_seen_s_);
    if (command_.target_age_s > config_.target_timeout_s) return hold("target_stale");
    if (new_frame) {
        const double x_center = config_.yaw.center_px >= 0.0 ? config_.yaw.center_px : target.width * 0.5;
        const double y_center = config_.pitch.center_px >= 0.0 ? config_.pitch.center_px : target.height * 0.5;
        if (x_center > target.width || y_center > target.height) return hold("camera_geometry_invalid");
        command_.error_x_px = target.cx - x_center;
        command_.error_y_px = target.cy - y_center;
        command_.yaw_error_deg = angle_from_pixel(command_.error_x_px, target.width, config_.yaw);
        command_.pitch_error_deg = angle_from_pixel(command_.error_y_px, target.height, config_.pitch);
        const double sample_dt = have_frame_ ? now_s - last_sample_s_ : 0.0;
        update_axis_target(config_.yaw, axes_[0], command_.error_x_px, command_.yaw_error_deg, sample_dt);
        update_axis_target(config_.pitch, axes_[1], command_.error_y_px, command_.pitch_error_deg, sample_dt);
        for (const auto& axis : axes_) {
            if (!finite(axis.desired_speed) || !finite(axis.derivative) || !finite(axis.integral)) {
                disarm("control_nonfinite");
                return command_;
            }
        }
        frame_id_ = target.frame_id;
        source_ = target.source;
        cached_target_ = target;
        have_frame_ = true;
        last_sample_s_ = now_s;
    }
    command_.yaw_deg_s = axis_speed(config_.yaw, axes_[0], yaw, dt,
        &command_.yaw_limited, &command_.yaw_accel_limited, &command_.yaw_reason);
    command_.pitch_deg_s = axis_speed(config_.pitch, axes_[1], pitch, dt,
        &command_.pitch_limited, &command_.pitch_accel_limited, &command_.pitch_reason);
    command_.armed = true;
    command_.reason = !axes_[0].active && !axes_[1].active ? "centered" : "tracking";
    return command_;
}

}  // namespace cvproj
