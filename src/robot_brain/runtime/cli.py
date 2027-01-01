"""Top-level `robot-brain` CLI: run (--sim / --ble), eval, and replay."""

from __future__ import annotations

import argparse
import asyncio
import socket
from pathlib import Path

from robot_brain.cortex import FrontalCortex
from robot_brain.runtime.evals import run_ablation_eval, run_all_evals, summarize_sessions
from robot_brain.runtime.orchestrator import BrainOrchestrator
from robot_brain.runtime.recorder import SessionReplayer
from robot_brain.schemas.config import BrainConfig
from robot_brain.schemas.senses import SensoryFrame


def _guess_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


def _cmd_run(args: argparse.Namespace) -> None:
    cfg = BrainConfig(
        bridge_port=args.port,
        enable_language=args.enable_language,
        vision_backend=args.vision,
        audio_backend=args.audio,
        device=args.device,
        ssl_certfile=Path(args.ssl_certfile) if args.ssl_certfile else None,
        ssl_keyfile=Path(args.ssl_keyfile) if args.ssl_keyfile else None,
        data_dir=Path(args.data_dir) if args.data_dir else BrainConfig().data_dir,
    )
    if not args.no_bridge:
        scheme = "https" if (cfg.ssl_certfile and cfg.ssl_keyfile) else "http"
        lan_ip = _guess_lan_ip()
        mode_str = "BLE" if args.ble else "SIM"
        print(
            f"Robot Brain starting ({mode_str}, vision={cfg.vision_backend}, "
            f"audio={cfg.audio_backend}, device={cfg.device})"
        )
        print(f"  Docked Phone Face PWA:  {scheme}://{lan_ip}:{cfg.bridge_port}/")
        print(f"  Desktop Brain Inspector: {scheme}://localhost:{cfg.bridge_port}/inspector")
        print(f"  Standalone Face Debug:   {scheme}://localhost:{cfg.bridge_port}/?debug=1")
    orch = BrainOrchestrator(
        cfg,
        sim=not args.ble,
        record_path=Path(args.record) if args.record else None,
        start_bridge=not args.no_bridge,
    )
    asyncio.run(orch.run(duration_s=args.duration))


def _cmd_eval(args: argparse.Namespace) -> None:
    if args.ablation:
        ablation = run_ablation_eval(
            Path(args.session) if args.session else None,
            steps=25 if args.fast else 50,
        )
        md = ablation.to_markdown()
        print(md)
        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(ablation.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if args.md_out:
            out = Path(args.md_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md + "\n", encoding="utf-8")
        return

    report = run_all_evals(fast=args.fast)
    md = report.to_markdown()
    print(md)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        out = Path(args.md_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md + "\n", encoding="utf-8")
    if not report.all_passed:
        raise SystemExit(1)


def _cmd_report(args: argparse.Namespace) -> None:
    rep = summarize_sessions([Path(s) for s in args.sessions])
    print(rep.to_markdown())


def _cmd_replay(args: argparse.Namespace) -> None:
    replayer = SessionReplayer(Path(args.session))
    frames = [val for _, kind, val in replayer.iter_typed() if kind == "sensory_frame"]
    if not frames:
        print("No sensory_frame records found in session.")
        return
    first: SensoryFrame = frames[0]
    cfg = BrainConfig(latent_dim=first.latent_dim)
    cortex = FrontalCortex(cfg, device="cpu")
    surprises: list[float] = []
    loops: list[int] = []
    for frame in frames:
        out = cortex.tick(frame)
        surprises.append(out.surprise_norm)
        loops.append(out.loop_depth)
    print(
        f"Replayed {len(frames)} frames | mean_surprise={sum(surprises) / len(surprises):.3f} | "
        f"mean_loops={sum(loops) / len(loops):.2f}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="robot-brain", description="Local brain for LOOI robot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run the live or simulated robot brain")
    mode = p_run.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", default=True, help="Simulated LOOI (default)")
    mode.add_argument("--ble", action="store_true", help="Connect to real LOOI over BLE")
    p_run.add_argument("--duration", type=float, default=None, help="Stop after N seconds")
    p_run.add_argument("--record", type=str, default=None, help="Record JSONL session to path")
    p_run.add_argument("--port", type=int, default=8000, help="Face PWA WebSocket port")
    p_run.add_argument(
        "--vision",
        choices=["lightweight", "dinov2"],
        default="lightweight",
        help="Local vision encoder backend",
    )
    p_run.add_argument(
        "--audio",
        choices=["lightweight", "whisper"],
        default="lightweight",
        help="Local audio encoder backend",
    )
    p_run.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="PyTorch compute device",
    )
    p_run.add_argument("--ssl-certfile", type=str, default=None, help="TLS cert for phone HTTPS")
    p_run.add_argument("--ssl-keyfile", type=str, default=None, help="TLS key for phone HTTPS")
    p_run.add_argument("--data-dir", type=str, default=None, help="Local memory/checkpoint dir")
    p_run.add_argument("--no-bridge", action="store_true", help="Disable HTTP/WS Face bridge")
    p_run.add_argument("--enable-language", action="store_true", help="Enable local LLM Broca")

    p_eval = sub.add_parser("eval", help="Run scientific architecture benchmarks & ablations")
    p_eval.add_argument("--fast", action="store_true", help="Faster step count for quick checks")
    p_eval.add_argument(
        "--ablation",
        action="store_true",
        help="Run Phase 2A Looped vs. Fixed-Depth & PonderNet ablation",
    )
    p_eval.add_argument(
        "--session",
        type=str,
        default=None,
        help="Optional recorded JSONL capture for real-world desk ablation",
    )
    p_eval.add_argument("--json-out", type=str, default=None)
    p_eval.add_argument("--md-out", type=str, default=None)

    p_rep = sub.add_parser("replay", help="Replay a recorded JSONL session through Cortex")
    p_rep.add_argument("session", type=str)

    p_long = sub.add_parser("report", help="Summarize longitudinal multi-day JSONL captures")
    p_long.add_argument("sessions", nargs="+", type=str)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        _cmd_run(args)
    elif args.cmd == "eval":
        _cmd_eval(args)
    elif args.cmd == "replay":
        _cmd_replay(args)
    elif args.cmd == "report":
        _cmd_report(args)


if __name__ == "__main__":
    main()
