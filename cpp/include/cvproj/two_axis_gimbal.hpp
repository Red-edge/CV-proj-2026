#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace cvproj {

// All angles and angular speeds are output-axis degrees and degrees/second.
// Feedback positions are relative to a separately calibrated software zero.
struct AxisServoConfig {
    int direction = 1;
    double kp = 1.5;
    double ki = 0.0;
    double kd = 0.03;
    double derivative_tau_s = 0.08;
    double integral_limit_deg_s = 5.0;
    double max_speed_deg_s = 4.0;
    double max_accel_deg_s2 = 12.0;
    double deadband_enter_px = 6.0;
    double deadband_exit_px = 10.0;
    double min_position_deg = -15.0;
    double max_position_deg = 15.0;
    double limit_margin_deg = 2.0;
    double fov_deg = 70.0;
    double focal_px = 0.0;
    double center_px = -1.0;
};

struct GimbalServoConfig {
    AxisServoConfig yaw;
    AxisServoConfig pitch;
    bool allow_demo = false;  // Set only for a driver-free virtual simulation.
    double target_timeout_s = 0.20;
    double feedback_timeout_s = 0.15;
    double max_loop_gap_s = 0.10;
    double min_confidence = 0.34346098;
    double arm_max_velocity_deg_s = 0.5;
    double position_tolerance_deg = 0.05;

    GimbalServoConfig();
};

struct AxisServoFeedback {
    double position_deg = 0.0;
    double velocity_deg_s = 0.0;
    double age_s = 0.0;
    bool valid = false;
    bool fault = false;
};

enum class TargetSource { Camera, Demo, Unknown };

struct VisualServoTarget {
    std::int64_t frame_id = -1;
    int width = 0;
    int height = 0;
    double cx = 0.0;
    double cy = 0.0;
    double confidence = 0.0;
    double age_s = 0.0;
    bool has_target = false;
    TargetSource source = TargetSource::Unknown;
};

struct GimbalServoCommand {
    double yaw_deg_s = 0.0;
    double pitch_deg_s = 0.0;
    double error_x_px = 0.0;
    double error_y_px = 0.0;
    double yaw_error_deg = 0.0;
    double pitch_error_deg = 0.0;
    double target_age_s = 0.0;
    double yaw_feedback_age_s = 0.0;
    double pitch_feedback_age_s = 0.0;
    std::int64_t target_frame_id = -1;
    bool armed = false;
    bool yaw_limited = false;
    bool pitch_limited = false;
    bool yaw_accel_limited = false;
    bool pitch_accel_limited = false;
    std::string reason = "disarmed";
    std::string yaw_reason = "stopped";
    std::string pitch_reason = "stopped";
};

// Pure visual-servo logic: this class never opens a device or writes CAN.
// A new target frame updates P/I/D. Repeated IDs can be held only until their
// original age expires, even if the caller incorrectly repeats age_s=0.
// Vision loss causes an immediate zero-rate hold; feedback/clock/limit faults
// latch a disarm which must be explicitly re-armed with valid feedback.
// A zero-rate result is only a request. The hardware adapter remains responsible
// for driver watchdogs, communication loss and the motor's hold/stop semantics.
class TwoAxisGimbalServo {
public:
    explicit TwoAxisGimbalServo(GimbalServoConfig config = {});
    bool arm(const AxisServoFeedback& yaw, const AxisServoFeedback& pitch, double now_s);
    void disarm(const std::string& reason = "disarmed");
    bool armed() const noexcept;
    GimbalServoCommand update(const VisualServoTarget& target,
                             const AxisServoFeedback& yaw,
                             const AxisServoFeedback& pitch,
                             double now_s);
    const GimbalServoCommand& snapshot() const noexcept;

private:
    struct AxisState {
        double integral = 0.0;
        double derivative = 0.0;
        double previous_error = 0.0;
        double desired_speed = 0.0;
        double speed = 0.0;
        bool have_previous_error = false;
        bool active = false;
    };

    void reset_dynamics();
    std::string feedback_issue(const AxisServoFeedback& feedback,
                               const AxisServoConfig& axis) const;
    GimbalServoCommand hold(const std::string& reason);
    void update_axis_target(const AxisServoConfig& axis, AxisState& state,
                            double pixel_error, double angle_error, double sample_dt);
    double axis_speed(const AxisServoConfig& axis, AxisState& state,
                      const AxisServoFeedback& feedback, double dt,
                      bool* limited, bool* accel_limited, std::string* reason);

    GimbalServoConfig config_;
    std::array<AxisState, 2> axes_{};
    GimbalServoCommand command_;
    bool armed_ = false;
    bool have_tick_ = false;
    bool have_frame_ = false;
    std::int64_t frame_id_ = -1;
    TargetSource source_ = TargetSource::Unknown;
    double last_tick_s_ = 0.0;
    double frame_first_seen_s_ = 0.0;
    double frame_initial_age_s_ = 0.0;
    double last_sample_s_ = 0.0;
    VisualServoTarget cached_target_;
};

}  // namespace cvproj
