# Developmental Vocal Learning & Virtual Vocal Tract

`robot_brain.vocal` implements a biologically grounded **exploratory babbling and vocal imitation** system inspired by human infant speech acquisition and songbird vocal learning—designed to run and train completely standalone on your Mac/PC with **zero third-party datasets or commercial TTS/LLM APIs**.

---

## 1. Why a Virtual Vocal Tract Forces a Coherent "Voice"

If a neural network outputs raw waveforms or unconstrained audio tokens, early exploration sounds like digital static or jumps erratically between random speakers. Biological vocal learners stay coherent because of three physical invariants built directly into `src/robot_brain/vocal/tract.py`:

1. **Frozen Anatomy (`VocalAnatomy` — LOOI's Voice DNA):**
   - Fixed fundamental pitch bounds: $f_0 \in [260\text{ Hz}, 580\text{ Hz}]$ (warm small-creature register).
   - Fixed 3-formant vocal-tract resonator manifold ($F_1 \in [380, 1050]\text{ Hz}$, $F_2 \in [1050, 2950]\text{ Hz}$, $F_3 \in [2800, 3800]\text{ Hz}$) and glottal harmonic rolloff ($1 / h^{1.35}$).
   - `VocalMotorNet` only outputs **6 continuous muscle controls** (`pitch_rel`, `jaw_open`, `tongue_front`, `lip_round`, `voicing`, `breath_noise`). Every possible muscle command stays inside LOOI's own unmistakable voice.
2. **Physical Muscle Inertia (`MuscleInertiaFilter`):**
   - Smooth differentiable depthwise Gaussian filter (~70 ms time constant) prevents discontinuous jumps, clicks, or robotic jitter—naturally producing smooth vowel glides and syllables.
3. **Vocal-Tract Normalization (`features.py` — Speaker-Invariant Imitation):**
   - When you speak near LOOI in an adult voice (~110–250 Hz), `vocal_imitation_loss` applies **VTLN frequency warping** (`vtln_warp = 1.35`) and compares:
     - **Normalized syllable rhythm** (RMS energy envelope),
     - **Relative intonation contour** (zero-mean pitch-band centroid trajectory), and
     - **VTLN-aligned log-mel vowel shape**.
   - Result: LOOI imitates your cadence, melody, and vowel transitions **inside its own coherent creature voice**, rather than trying to clone an adult voice.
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
uv run robot-brain vocal train --synthetic --steps 120 --play
```

Training saves `<label>_before.wav` and `<label>_after.wav` side-by-side in `~/.local/share/robot-brain/vocal_samples/` and persists the learned checkpoint to `~/.local/share/robot-brain/checkpoints/vocal_motor.pt`.
