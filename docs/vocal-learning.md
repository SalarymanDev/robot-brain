# Developmental Vocal Learning & Virtual Vocal Tract

`robot_brain.vocal` implements a biologically grounded **exploratory babbling and vocal imitation** system inspired by human infant speech acquisition and songbird vocal learning—designed to run and train completely standalone on your Mac/PC with **zero third-party datasets or commercial TTS/LLM APIs**.

---

## 1. Why a Virtual Vocal Tract Forces a Coherent "Voice"

If a neural network outputs raw waveforms or unconstrained audio tokens, early exploration sounds like digital static or jumps erratically between random speakers. Biological vocal learners stay coherent because of three physical invariants built directly into `src/robot_brain/vocal/tract.py`:

1. **Frozen Anatomy (`VocalAnatomy` — LOOI's Voice DNA):**
   - Fixed fundamental pitch bounds: $f_0 \in [195\text{ Hz}, 380\text{ Hz}]$ with 36 phase-continuous harmonics—small and bright enough to sound distinctly cute/creature-like while keeping harmonics dense enough to clearly resolve $F_1/F_2$ vowel formants.
   - Hybrid **Klatt 4-formant + nasal resonator + 16-band DDSP filtered-noise** tract:
     - Voiced harmonic source shaped by 4 oral formants ($F_1$–$F_4$), a fixed nasal resonance (~265 Hz) for `m/n/ng`, and controllable glottal spectral tilt.
     - 16 log-spaced differentiable STFT/ISTFT noise bands (250 Hz–7.6 kHz) for crisp plosive bursts and fricatives (`p/b/t/d/k/g/f/s/sh/h`).
   - `VocalMotorNet` is a lightweight temporal Conv1D trajectory decoder (`< 500 KB`) that outputs **24 continuous muscle controls per 10 ms frame**. Every possible muscle command stays inside LOOI's own unmistakable voice.
2. **Physical Muscle Inertia (`MuscleInertiaFilter`):**
   - Smooth differentiable depthwise Gaussian filter (~16 ms time constant) prevents waveform clicks and jitter while remaining fast enough for crisp 20–40 ms consonant stops and plosive releases.
3. **Multi-Resolution STFT + Piecewise VTLN Imitation Loss (`features.py`):**
   - When you speak near LOOI in an adult voice, `vocal_imitation_loss` applies **piecewise Vocal-Tract Length Normalization** (`vtln_warp = 1.12` on vowel formants `< 3.4 kHz` while preserving high-frequency consonant bands) across **3 STFT resolutions** (`128/32`, `512/128`, `1024/256` — capturing 8 ms consonant bursts alongside 64 ms harmonic formants):
     - Multi-resolution VTLN log-mel L1 + spectral convergence,
     - Normalized syllable rhythm (RMS energy envelope), and
     - Relative intonation contour (zero-mean pitch-band centroid trajectory).
   - Result: LOOI imitates your words, cadence, and consonants **inside its own coherent creature voice**, rather than cloning an adult speaker.
4. **Neuromodulator Coupling:**
   - Dopamine brightens harmonics and lifts intonation; startle tightens pitch tension; boredom/sleep softens voicing and lowers energy.

---

## 2. Standalone Computer Playground (No Robot Required)

You can hear LOOI's voice, record your own target sounds/words on your Mac microphone, and train LOOI right at your desk:

```bash
# 1. Hear a Day-1 playful babble in different moods
uv run robot-brain vocal babble --mood curious --out /tmp/curious.wav --play
uv run robot-brain vocal babble --mood happy   --out /tmp/happy.wav   --play
uv run robot-brain vocal babble --mood sleepy  --out /tmp/sleepy.wav  --play

# 2. Build your own personal vocal target dataset from your Mac mic
#    (requires `brew install sox` or `ffmpeg`, or import any WAV with `add-target`)
uv run robot-brain vocal record --label "hello" --seconds 1.2
uv run robot-brain vocal record --label "boop"  --seconds 0.8
uv run robot-brain vocal record --label "mug"   --seconds 1.0

# Or import any existing 16-bit WAV file
uv run robot-brain vocal add-target --label "hello" --wav ~/Desktop/hello.wav

# 3. Train VocalMotorNet via differentiable backprop through the vocal tract
#    (use --synthetic if you haven't recorded clips yet!)
uv run robot-brain vocal train --synthetic --steps 220 --play
```

Training saves `<label>_before.wav` and `<label>_after.wav` side-by-side in `~/.local/share/robot-brain/vocal_samples/` and persists the learned checkpoint to `~/.local/share/robot-brain/checkpoints/vocal_motor.pt`.
