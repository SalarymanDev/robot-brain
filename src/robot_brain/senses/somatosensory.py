"""Somatosensory feature vector builder from LOOI telemetry and optional phone IMU."""

from __future__ import annotations

from robot_brain.schemas.hardware import RobotSensorState
from robot_brain.schemas.senses import PhoneImuReading, SomatosensoryObservation

SOMATOSENSORY_DIM = 16


def build_somatosensory_observation(
    sensors: RobotSensorState,
    phone_imu: PhoneImuReading | None = None,
) -> SomatosensoryObservation:
    """Pack LOOI body telemetry + optional phone IMU into a fixed 16-dim normalized vector."""
    floor = sensors.floor
    fl = 1.0 if (floor is None or floor.front_left) else 0.0
    fr = 1.0 if (floor is None or floor.front_right) else 0.0
    rl = 1.0 if (floor is None or floor.rear_left) else 0.0
    rr = 1.0 if (floor is None or floor.rear_right) else 0.0

    prox = sensors.proximity
    prox_l = 1.0 - (prox.left / 255.0) if prox is not None else 0.0
    prox_r = 1.0 - (prox.right / 255.0) if prox is not None else 0.0

    touch_l = 1.0 if sensors.touch.left else 0.0
    touch_r = 1.0 if sensors.touch.right else 0.0
    docked = 1.0 if sensors.docked else 0.0
    ext_power = 1.0 if sensors.external_power else 0.0
    battery = (sensors.battery_percent / 100.0) if sensors.battery_percent is not None else 0.5
    head_pos = sensors.head_position if sensors.head_position is not None else 0.45

    if phone_imu is not None:
        imu_accel = min(3.0, phone_imu.accel_mag) / 3.0
        imu_jolt = phone_imu.jolt
        imu_pitch = max(-1.0, min(1.0, phone_imu.pitch_deg / 90.0))
        imu_roll = max(-1.0, min(1.0, phone_imu.roll_deg / 90.0))
    else:
        imu_accel, imu_jolt, imu_pitch, imu_roll = 1.0 / 3.0, 0.0, 0.0, 0.0

    vec = [
        fl,
        fr,
        rl,
        rr,
        prox_l,
        prox_r,
        touch_l,
        touch_r,
        docked,
        ext_power,
        battery,
        head_pos,
        imu_accel,
        imu_jolt,
        imu_pitch,
        imu_roll,
    ]
    return SomatosensoryObservation(sensors=sensors, phone_imu=phone_imu, feature_vector=vec)
