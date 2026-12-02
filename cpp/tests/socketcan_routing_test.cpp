#include "cvproj/socketcan_gimbal.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

static void require(bool value) {
    if (!value) throw std::runtime_error("SocketCAN routing/guard assertion failed");
}

int main() {
    cvproj::SocketCanYawConfig yaw, pitch;
    yaw.can_id = 0x8001;
    pitch.can_id = 0x8002;
    require(cvproj::socketcan_expected_feedback_id(yaw) == 0x100);
    require(cvproj::socketcan_expected_feedback_id(pitch) == 0x200);
    require(cvproj::socketcan_feedback_id_matches(yaw, 0x100));
    require(!cvproj::socketcan_feedback_id_matches(pitch, 0x100));
    require(!cvproj::socketcan_feedback_id_matches(yaw, 0x200));
    pitch.feedback_can_id = 0x456;
    require(cvproj::socketcan_feedback_id_matches(pitch, 0x456));
    require(!cvproj::socketcan_feedback_id_matches(pitch, 0x200));

    // The direct-rate entry rejects malformed commands without any CAN access.
    yaw.dry_run = true;
    cvproj::SocketCanYawController driver(yaw);
    std::string error;
    require(driver.open(&error));
    auto state = driver.update_velocity_axis_deg_s(std::numeric_limits<double>::quiet_NaN(), true, 1, 0, &error);
    require(!state.has_target && state.desired_rpm_outer == 0 && !error.empty());
    state = driver.update_velocity_axis_deg_s(5, true, 2, 10000, &error);
    require(!state.has_target && state.desired_rpm_outer == 0);
    driver.close();
    std::cout << "SocketCAN routing and direct-rate guards passed without CAN hardware\n";
}
