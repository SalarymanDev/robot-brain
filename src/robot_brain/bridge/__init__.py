"""FastAPI + WebSocket bridge between Brain Server and docked Phone Head PWA."""

from robot_brain.bridge.server import BrainBridge, serve_bridge

__all__ = ["BrainBridge", "serve_bridge"]
