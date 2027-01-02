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
from robot_brain.schemas.modulation import NeuromodulatorState
from robot_brain.schemas.senses import SensoryFrame
from robot_brain.vocal import (
    VOCAL_PROFILES,
    DifferentiableVocalTract,
    VocalLearner,
    VocalTargetStore,
    make_synthetic_speech_targets,
    play_wav,
    record_mic_wav,
    save_wav,
)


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


def _mood_preset(name: str) -> NeuromodulatorState:
    if name == "happy":
        return NeuromodulatorState(dopamine_fast=0.85, dopamine_slow=0.5, curiosity_boredom=0.4)
    if name == "curious":
        return NeuromodulatorState(surprise=0.65, thinking=0.5, curiosity_boredom=0.8)
    if name == "sleepy":
        return NeuromodulatorState(curiosity_boredom=-0.85)
    if name == "startled":
        return NeuromodulatorState(startle=0.9, surprise=0.9)
    return NeuromodulatorState()


def _cmd_vocal(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir) if args.data_dir else BrainConfig().data_dir
    store = VocalTargetStore(data_dir / "vocal_targets")
    ckpt_path = data_dir / "checkpoints" / "vocal_motor.pt"
    anatomy = VOCAL_PROFILES[args.profile]
    learner = VocalLearner(tract=DifferentiableVocalTract(anatomy))
    if ckpt_path.exists():
        learner.load_checkpoint(ckpt_path)

    if args.vocal_cmd == "babble":
        mods = _mood_preset(args.mood)
        frame_hz = anatomy.sample_rate / anatomy.frame_hop
        audio = learner.synthesize_label(
            args.label,
            num_frames=max(10, int(args.seconds * frame_hz)),
            neuromodulators=mods,
            babble_std=args.explore,
            seed=args.seed,
        )
        out = save_wav(args.out, audio)
        print(f"Saved LOOI babble ({args.mood}, {args.seconds:.2f}s) -> {out}")
        if args.play:
            play_wav(out)
    elif args.vocal_cmd == "record":
        tmp_wav = data_dir / "vocal_targets" / "_tmp_rec.wav"
        print(f"Recording {args.seconds:.1f}s for label {args.label!r} — speak now...")
        record_mic_wav(tmp_wav, seconds=args.seconds)
        target = store.add_wav_file(args.label, tmp_wav, dopamine_weight=args.reward)
        tmp_wav.unlink(missing_ok=True)
        print(
            f"Stored target {target.target_id} ({target.label}) -> {store.root / target.wav_file}"
        )
    elif args.vocal_cmd == "add-target":
        target = store.add_wav_file(args.label, Path(args.wav), dopamine_weight=args.reward)
        print(
            f"Imported target {target.target_id} ({target.label}) -> {store.root / target.wav_file}"
        )
    elif args.vocal_cmd == "train":
        if not store.list_targets():
            if args.synthetic:
                make_synthetic_speech_targets(store)
                print("Created 3 synthetic speech targets: 'hello', 'boop', 'mug'.")
            else:
                raise SystemExit(
                    "No vocal targets found. Record one (`robot-brain vocal record --label hi`), "
                    "import a WAV (`add-target`), or pass `--synthetic`."
                )
        out_dir = Path(args.out_dir) if args.out_dir else (data_dir / "vocal_samples")
        out_dir.mkdir(parents=True, exist_ok=True)
        targets = store.list_targets()
        for t in targets:
            before = learner.synthesize_label(t.label, babble_std=0.20, seed=7)
            save_wav(out_dir / f"{t.label}_before.wav", before)

        report = learner.train_on_store(
            store, steps=args.steps, vtln_warp_override=anatomy.vtln_warp
        )
        learner.save_checkpoint(ckpt_path)
        print(
            f"Vocal training complete ({report.steps} steps, {report.num_targets} targets): "
            f"loss {report.initial_loss:.4f} -> {report.final_loss:.4f} "
            f"(-{report.reduction_pct:.1f}%)"
        )
        for lbl, loss_v in report.per_label_loss.items():
            after = learner.synthesize_label(lbl, babble_std=0.0)
            after_path = save_wav(out_dir / f"{lbl}_after.wav", after)
            print(f"  {lbl:12s} loss={loss_v:.4f}  sample={after_path}")
            if args.play:
                play_wav(after_path)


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

    p_voc = sub.add_parser("vocal", help="Developmental vocal babbling & imitation playground")
    p_voc.add_argument("--data-dir", type=str, default=None)
    p_voc.add_argument(
        "--profile",
        choices=list(VOCAL_PROFILES.keys()),
        default="natural_mid",
        help="VocalAnatomy voice profile preset",
    )
    vsub = p_voc.add_subparsers(dest="vocal_cmd", required=True)

    pv_bab = vsub.add_parser("babble", help="Generate a LOOI vocal-tract babble WAV")
    pv_bab.add_argument("--label", type=str, default="hello")
    pv_bab.add_argument(
        "--mood", choices=["neutral", "happy", "curious", "sleepy", "startled"], default="curious"
    )
    pv_bab.add_argument("--seconds", type=float, default=0.8)
    pv_bab.add_argument("--explore", type=float, default=0.25)
    pv_bab.add_argument("--seed", type=int, default=None)
    pv_bab.add_argument("--out", type=str, default="babble.wav")
    pv_bab.add_argument("--play", action="store_true")

    pv_rec = vsub.add_parser("record", help="Record a target speech clip from your Mac mic")
    pv_rec.add_argument("--label", type=str, required=True)
    pv_rec.add_argument("--seconds", type=float, default=1.2)
    pv_rec.add_argument("--reward", type=float, default=1.2)

    pv_add = vsub.add_parser("add-target", help="Import an existing 16-bit WAV as a vocal target")
    pv_add.add_argument("--label", type=str, required=True)
    pv_add.add_argument("--wav", type=str, required=True)
    pv_add.add_argument("--reward", type=float, default=1.0)

    pv_tr = vsub.add_parser("train", help="Train VocalMotorNet on stored local speech targets")
    pv_tr.add_argument("--steps", type=int, default=220)
    pv_tr.add_argument("--synthetic", action="store_true", help="Seed synthetic targets if empty")
    pv_tr.add_argument("--out-dir", type=str, default=None, help="Directory for before/after WAVs")
    pv_tr.add_argument("--play", action="store_true", help="Play trained samples aloud")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        _cmd_run(args)
    elif args.cmd == "eval":
        _cmd_eval(args)
    elif args.cmd == "replay":
        _cmd_replay(args)
    elif args.cmd == "report":
        _cmd_report(args)
    elif args.cmd == "vocal":
        _cmd_vocal(args)


if __name__ == "__main__":
    main()
