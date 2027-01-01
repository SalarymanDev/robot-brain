"""Diagnostic CLI for scanning, inspecting, and testing LOOI BLE or simulated robots."""

from __future__ import annotations

import argparse
import asyncio

from robot_brain.looi.bleak_transport import BleakTransport
from robot_brain.looi.robot import LooiRobot
from robot_brain.looi.sim_transport import SimulatedLooiTransport
from robot_brain.looi.transport import BleTransport
from robot_brain.schemas.hardware import DriveIntent


def _make_transport(sim: bool) -> BleTransport:
    return SimulatedLooiTransport() if sim else BleakTransport()


async def _cmd_scan(sim: bool, timeout: float) -> None:
    robot = LooiRobot(_make_transport(sim))
    found = 0
    async for p in robot.scan(timeout_s=timeout):
        print(f"{p.id}  name={p.name!r}  rssi={p.rssi}")
        found += 1
    if found == 0:
        print("No LOOI robots found.")


async def _cmd_info(sim: bool, timeout: float) -> None:
    robot = LooiRobot(_make_transport(sim))
    target = None
    async for p in robot.scan(timeout_s=timeout):
        target = p
        break
    if target is None:
        print("No LOOI robot found.")
        return
    await robot.connect(target.id, target.name)
    try:
        info = await robot.read_device_info()
        print(f"Connected: {robot.state.name} ({robot.state.device_id})")
        print(f"Handshake: {robot.state.handshake}  Power: {robot.state.power}")
        print(f"Sensors:   {robot.state.sensors.model_dump()}")
        print(f"DevInfo:   {info}")
    finally:
        await robot.disconnect()


async def _cmd_sim_demo() -> None:
    sim_t = SimulatedLooiTransport()
    robot = LooiRobot(sim_t)
    await robot.connect(sim_t.sim.device_id, sim_t.sim.name)
    try:
        robot.drive(DriveIntent(speed=0.4, turn=0.2))
        await asyncio.sleep(0.1)
        robot.stop()
        await asyncio.sleep(0.12)
        await robot.set_head(0.35)
        await robot.set_light(True)
        print(f"Sim demo OK — drive frames sent: {len(sim_t.sim.drive_history)}")
    finally:
        await robot.disconnect()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m robot_brain.looi.cli")
    parser.add_argument("--sim", action="store_true", help="Use SimulatedLooiTransport")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--timeout", type=float, default=5.0)
    p_info = sub.add_parser("info")
    p_info.add_argument("--timeout", type=float, default=5.0)
    sub.add_parser("sim-demo")

    args = parser.parse_args(argv)
    if args.cmd == "scan":
        asyncio.run(_cmd_scan(args.sim, args.timeout))
    elif args.cmd == "info":
        asyncio.run(_cmd_info(args.sim, args.timeout))
    elif args.cmd == "sim-demo":
        asyncio.run(_cmd_sim_demo())


if __name__ == "__main__":
    main()
