"""Frontal cortex: predictive-coding surprise gate, PFC slots, and looped transformer."""

from robot_brain.cortex.baselines import FixedDepthTransformerBaseline, count_parameters
from robot_brain.cortex.frontal import FrontalCortex, select_device
from robot_brain.cortex.looped_block import AdaptiveLoopedTransformer, HaltingMode, LoopRunResult
from robot_brain.cortex.predictor import SurpriseGate, WorldModelPredictor, action_kind_to_index
from robot_brain.cortex.workspace import PFCWorkspace

__all__ = [
    "AdaptiveLoopedTransformer",
    "FixedDepthTransformerBaseline",
    "FrontalCortex",
    "HaltingMode",
    "LoopRunResult",
    "PFCWorkspace",
    "SurpriseGate",
    "WorldModelPredictor",
    "action_kind_to_index",
    "count_parameters",
    "select_device",
]
