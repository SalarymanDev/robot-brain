"""End-to-end tests for BrainOrchestrator, Broca, Replay, and Eval Harness (Issue #10)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from robot_brain.language import LocalBrocaClient, extract_taught_label
from robot_brain.runtime import BrainOrchestrator, SessionReplayer, run_all_evals
from robot_brain.runtime.cli import main as cli_main
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.expression import UserEventMessage
from robot_brain.schemas.modulation import NeuromodulatorState


def test_broca_refuses_remote_cloud_endpoints_by_default() -> None:
    with pytest.raises(ValueError, match="non-local"):
        LocalBrocaClient(base_url="https://api.openai.com/v1")

    assert extract_taught_label("Hey LOOI, this is my red mug!") == "red mug"
    assert extract_taught_label("hello there") is None


async def test_broca_async_mock_client_and_label_extraction() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"utterance": "Ooh, nice red mug!", "learned_label": "red mug"}
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        broca = LocalBrocaClient(base_url="http://127.0.0.1:11434/v1", http_client=client)
        res = await broca.respond(
            user_transcript="this is my red mug",
            cortex_out=None,
            neuromodulators=NeuromodulatorState(surprise=0.7),
        )
        assert res.utterance == "Ooh, nice red mug!"
        assert res.learned_label == "red mug"


async def test_end_to_end_sim_orchestrator_record_and_replay(tmp_path: Path) -> None:
    capture = tmp_path / "sim_session.jsonl"
    cfg = BrainConfig(
        latent_dim=64,
        num_slots=6,
        max_loops=4,
        cortex_num_heads=4,
        device="cpu",
        tick_hz=20.0,
        data_dir=tmp_path / "brain_data",
    )
    orch = BrainOrchestrator(
        cfg,
        sim=True,
        record_path=capture,
        start_bridge=False,
    )
    # Teach a concept via simulated phone UI event
    orch._handle_phone_message(
        UserEventMessage(ts_ms=500, event="teach_label", payload="coffee mug")
    )
    await orch.run(duration_s=0.35)
    assert orch.ticks_completed >= 4
    assert capture.exists()

    records = list(SessionReplayer(capture).iter_typed())
    assert any(kind == "cortex_tick" for _, kind, _ in records)
    assert any(kind == "face_state" for _, kind, _ in records)

    # CLI replay works cleanly on the captured file
    cli_main(["replay", str(capture)])


def test_scientific_evaluation_harness_all_four_benchmarks_pass() -> None:
    report = run_all_evals(fast=True)
    md = report.to_markdown()
    assert "Robot Brain Scientific Evaluation Report" in md
    assert report.loop_stability.passed
    assert report.surprise_gating.passed
    assert report.one_shot_recall.passed
    assert report.sleep_consolidation.passed
    assert report.all_passed
