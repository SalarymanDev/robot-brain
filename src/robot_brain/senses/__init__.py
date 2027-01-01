"""Local multimodal sensory cortex encoders, latent projector, and synthetic source."""

from robot_brain.senses.audio import LightweightAudioEncoder, SileroWhisperAudioEncoder
from robot_brain.senses.base import AudioEncoder, SensorySource, VisionEncoder
from robot_brain.senses.projector import UnifiedLatentProjector
from robot_brain.senses.somatosensory import SOMATOSENSORY_DIM, build_somatosensory_observation
from robot_brain.senses.synthetic import ScenarioKind, SyntheticSensorySource
from robot_brain.senses.vision import (
    DinoV2VisionEncoder,
    LightweightVisionEncoder,
    SalienceTracker,
    decode_jpeg_to_rgb,
)

__all__ = [
    "AudioEncoder",
    "DinoV2VisionEncoder",
    "LightweightAudioEncoder",
    "LightweightVisionEncoder",
    "SOMATOSENSORY_DIM",
    "SalienceTracker",
    "ScenarioKind",
    "SensorySource",
    "SileroWhisperAudioEncoder",
    "SyntheticSensorySource",
    "UnifiedLatentProjector",
    "VisionEncoder",
    "build_somatosensory_observation",
    "decode_jpeg_to_rgb",
]
