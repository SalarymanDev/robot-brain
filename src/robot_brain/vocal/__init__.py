"""Developmental vocal babbling: fixed virtual vocal tract, VTLN loss, and sleep vocal learner."""

from robot_brain.vocal.audio_io import load_wav, play_wav, record_mic_wav, save_wav
from robot_brain.vocal.features import (
    estimate_auto_vtln_warp,
    extract_pitch_and_voicing,
    extract_relative_features,
    vocal_imitation_loss,
)
from robot_brain.vocal.learner import (
    VocalLearner,
    VocalTarget,
    VocalTargetStore,
    VocalTrainingReport,
    deterministic_concept_vec,
    make_synthetic_speech_targets,
)
from robot_brain.vocal.motor_net import VocalMotorNet
from robot_brain.vocal.tract import (
    NUM_MUSCLES,
    VOCAL_PROFILES,
    DifferentiableVocalTract,
    MuscleInertiaFilter,
    VocalAnatomy,
)

__all__ = [
    "DifferentiableVocalTract",
    "MuscleInertiaFilter",
    "NUM_MUSCLES",
    "VOCAL_PROFILES",
    "VocalAnatomy",
    "VocalLearner",
    "VocalMotorNet",
    "VocalTarget",
    "VocalTargetStore",
    "VocalTrainingReport",
    "deterministic_concept_vec",
    "estimate_auto_vtln_warp",
    "extract_pitch_and_voicing",
    "extract_relative_features",
    "load_wav",
    "make_synthetic_speech_targets",
    "play_wav",
    "record_mic_wav",
    "save_wav",
    "vocal_imitation_loss",
]
