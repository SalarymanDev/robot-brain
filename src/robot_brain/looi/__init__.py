"""Clean-room LOOI BLE protocol, transports, controller, and simulator."""

from robot_brain.looi.bleak_transport import BleakTransport
from robot_brain.looi.handshake import (
    COMMUNITY_HANDSHAKE,
    DEFAULT_HANDSHAKE_ORDER,
    HANDSHAKE_VARIANTS,
    TIME_SYNC_HANDSHAKE,
    HandshakeVariantId,
)
from robot_brain.looi.profiles import (
    DeviceProfile,
    JsonFileProfileStore,
    MemoryProfileStore,
    ProfileStore,
)
from robot_brain.looi.protocol import (
    HEAD_SAFE_MAX,
    HEAD_SAFE_MIN,
    Char,
    DeviceInfoChar,
    HeadCalibration,
    Service,
    decode_head,
    describe_proximity,
    encode_drive,
    encode_head,
    encode_light,
    encode_time_sync,
    is_looi_name,
    parse_power,
    parse_telemetry,
    proximity_level,
)
from robot_brain.looi.robot import HandshakeFailedError, LooiRobot, NotReadyError, RobotState
from robot_brain.looi.sim_transport import SimulatedLooiState, SimulatedLooiTransport
from robot_brain.looi.transport import (
    BleTransport,
    ForbiddenWriteError,
    GuardedTransport,
    Peripheral,
    is_writable,
)

__all__ = [
    "BleTransport",
    "BleakTransport",
    "COMMUNITY_HANDSHAKE",
    "Char",
    "DEFAULT_HANDSHAKE_ORDER",
    "DeviceInfoChar",
    "DeviceProfile",
    "ForbiddenWriteError",
    "GuardedTransport",
    "HANDSHAKE_VARIANTS",
    "HEAD_SAFE_MAX",
    "HEAD_SAFE_MIN",
    "HandshakeFailedError",
    "HandshakeVariantId",
    "HeadCalibration",
    "JsonFileProfileStore",
    "LooiRobot",
    "MemoryProfileStore",
    "NotReadyError",
    "Peripheral",
    "ProfileStore",
    "RobotState",
    "Service",
    "SimulatedLooiState",
    "SimulatedLooiTransport",
    "TIME_SYNC_HANDSHAKE",
    "decode_head",
    "describe_proximity",
    "encode_drive",
    "encode_head",
    "encode_light",
    "encode_time_sync",
    "is_looi_name",
    "is_writable",
    "parse_power",
    "parse_telemetry",
    "proximity_level",
]
