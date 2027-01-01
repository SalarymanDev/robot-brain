"""Per-robot device profile persistence (working handshake, head calibration, light format)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel

from robot_brain.looi.handshake import HandshakeVariantId
from robot_brain.looi.protocol import HeadCalibration, LightFormat


class DeviceProfile(BaseModel):
    name: str | None = None
    handshake: HandshakeVariantId | None = None
    firmware: str | None = None
    head_up: int | None = None
    head_down: int | None = None
    light_format: LightFormat | None = None
    last_connected_at: str | None = None

    def head_calibration(self) -> HeadCalibration:
        if self.head_up is not None and self.head_down is not None:
            return HeadCalibration(up=self.head_up, down=self.head_down)
        return HeadCalibration()


class ProfileStore(ABC):
    @abstractmethod
    async def get(self, device_id: str) -> DeviceProfile | None: ...

    @abstractmethod
    async def set(self, device_id: str, profile: DeviceProfile) -> None: ...


class MemoryProfileStore(ProfileStore):
    def __init__(self) -> None:
        self._data: dict[str, DeviceProfile] = {}

    async def get(self, device_id: str) -> DeviceProfile | None:
        prof = self._data.get(device_id)
        return prof.model_copy() if prof is not None else None

    async def set(self, device_id: str, profile: DeviceProfile) -> None:
        self._data[device_id] = profile.model_copy()


class JsonFileProfileStore(ProfileStore):
    """Stores device profiles as JSON at ~/.config/robot-brain/robots.json by default."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (Path.home() / ".config" / "robot-brain" / "robots.json")

    def _load_all(self) -> dict[str, dict[str, object]]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}

    async def get(self, device_id: str) -> DeviceProfile | None:
        entry = self._load_all().get(device_id)
        if entry is None:
            return None
        return DeviceProfile.model_validate(entry)

    async def set(self, device_id: str, profile: DeviceProfile) -> None:
        all_data = self._load_all()
        all_data[device_id] = profile.model_dump(mode="json", exclude_none=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(all_data, indent=2) + "\n", encoding="utf-8")
