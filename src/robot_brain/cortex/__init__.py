"""Frontal cortex: predictive-coding surprise gate, PFC slots, and looped transformer."""

from robot_brain.cortex.frontal import FrontalCortex, select_device
from robot_brain.cortex.looped_block import AdaptiveLoopedTransformer, LoopRunResult
from robot_brain.cortex.predictor import SurpriseGate, WorldModelPredictor, action_kind_to_index
from robot_brain.cortex.workspace import PFCWorkspace

__all__ = [
    "AdaptiveLoopedTransformer",
    "FrontalCortex",
    "LoopRunResult",
    "PFCWorkspace",
    "SurpriseGate",
    "WorldModelPredictor",
    "action_kind_to_index",
    "select_device",
]
