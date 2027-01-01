"""Append-only JSONL session recorder and deterministic replayer."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

from robot_brain.schemas.cortex import CortexTickOutput
from robot_brain.schemas.expression import FaceStateMessage, PhoneSensoryMessage
from robot_brain.schemas.hardware import ReflexEvent, TelemetryEvent
from robot_brain.schemas.modulation import NeuromodulatorState, RewardBreakdown
from robot_brain.schemas.senses import SensoryFrame

RecordKind = Literal[
    "telemetry",
    "reflex",
    "sensory_frame",
    "cortex_tick",
    "neuromodulators",
    "reward",
    "face_state",
    "phone_sensory",
    "sleep_metrics",
    "custom",
]

_SCHEMA_ADAPTERS: dict[str, TypeAdapter[Any]] = {
    "telemetry": TypeAdapter(TelemetryEvent),
    "reflex": TypeAdapter(ReflexEvent),
    "sensory_frame": TypeAdapter(SensoryFrame),
    "cortex_tick": TypeAdapter(CortexTickOutput),
    "neuromodulators": TypeAdapter(NeuromodulatorState),
    "reward": TypeAdapter(RewardBreakdown),
    "face_state": TypeAdapter(FaceStateMessage),
    "phone_sensory": TypeAdapter(PhoneSensoryMessage),
}


class SessionRecord(BaseModel):
    """One envelope line in a JSONL session capture."""

    ts_ms: int = Field(ge=0)
    kind: RecordKind
    payload: dict[str, Any]


class SessionRecorder:
    """Append-only JSONL event writer for telemetry, brain ticks, and eval captures."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a", encoding="utf-8")

    def write(
        self,
        kind: RecordKind,
        payload: BaseModel | dict[str, Any],
        ts_ms: int | None = None,
    ) -> SessionRecord:
        stamp = int(time.time() * 1000) if ts_ms is None else ts_ms
        data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
        record = SessionRecord(ts_ms=stamp, kind=kind, payload=data)
        self._fp.write(record.model_dump_json() + "\n")
        self._fp.flush()
        return record

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> SessionRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class SessionReplayer:
    """Deterministic reader that yields typed models from a recorded JSONL session."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def iter_records(self) -> Iterator[SessionRecord]:
        with self.path.open("r", encoding="utf-8") as fp:
            for line in fp:
                stripped = line.strip()
                if not stripped:
                    continue
                yield SessionRecord.model_validate(json.loads(stripped))

    def iter_typed(self) -> Iterator[tuple[int, RecordKind, Any]]:
        for rec in self.iter_records():
            adapter = _SCHEMA_ADAPTERS.get(rec.kind)
            value: Any = (
                adapter.validate_python(rec.payload) if adapter is not None else rec.payload
            )
            yield rec.ts_ms, rec.kind, value
