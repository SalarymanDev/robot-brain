# Developmental Vocal Learning & Virtual Vocal Tract

`robot_brain.vocal` implements a biologically grounded **exploratory babbling and vocal imitation** system inspired by human infant speech acquisition and songbird vocal learning—designed to run and train completely standalone on your Mac/PC with **zero third-party datasets or commercial TTS/LLM APIs**.

---

## 1. Why a Virtual Vocal Tract Forces a Coherent "Voice"

If a neural network outputs raw waveforms or unconstrained audio tokens, early exploration sounds like digital static or jumps erratically between random speakers. Biological vocal learners stay coherent because of three physical invariants built directly into `src/robot_brain/vocal/tract.py`:

1. **Frozen Anatomy (`VocalAnatomy` & `VOCAL_PROFILES` — LOOI's Voice DNA):**
   - Fixed fundamental pitch bounds (default `natural_mid`: $f_0 \in [175\text{ Hz}, 345\text{ Hz}]$ with 44 harmonics; plus named presets `warm_human`, `soft_child`, `tiny_sprite`, `cozy_deep`, `retro_parallel`).
   - Hybrid **Fant/Klatt cascaded 4-formant + lip-radiation + nasal resonator + Exact-COLA 16-band DDSP filtered-noise** tract running at **5 ms frames (`200 Hz`)**:
     - Voiced harmonic source with Schroeder phase dispersion and subtle `0.25%` organic micro-jitter shaped by cascaded 2nd-order digital Klatt all-pole formants ($F_1$–$F_4$), lip radiation (`+6 dB/oct`), and nasal coupling (~265 Hz).
     - 16 log-spaced differentiable STFT/ISTFT noise bands (`n_fft=320`, 75% overlap exact COLA + silent edge padding for zero onset spikes) for crisp plosives and fricatives (`p/b/t/d/k/g/f/s/sh/h`).
   - `VocalMotorNet` is a lightweight 4-stage dilated Conv1D trajectory decoder (`< 650 KB`) that outputs **24 continuous muscle controls per 5 ms frame**. Every possible muscle command stays inside LOOI's own unmistakable voice.
2. **Physical Muscle Inertia (`MuscleInertiaFilter`):**
   - Smooth differentiable depthwise Gaussian filter (~14 ms time constant) prevents waveform clicks and jitter while preserving crisp 15–30 ms consonant stops and plosive releases.
3. **Speaker-Invariant CMN + $\Delta$-Mel + Auto-VTLN + Direct `f0`/Voicing Supervision (`features.py`):**
   - When you speak near LOOI, `extract_pitch_and_voicing` runs a zero-dependency local autocorrelation tracker to extract your natural pitch melody and voicing breaks, maps your median pitch into LOOI's anatomy register, and automatically computes speaker-adaptive VTLN (`estimate_auto_vtln_warp`, scaling formants via $L \propto f_0^{-0.22}$).
   - Combined with **Speech-Active Cepstral Mean Normalization (CMN)** (subtracting each teacher's static voice timbre/mic coloration) and **temporal $\Delta$-mel** (matching pure formant glides & consonant transitions) across 3 STFT resolutions (`128/32`, `512/128`, `1024/256`), plus glottal-tilt anchoring so LOOI learns *what* is said in **one identical voice** regardless of who taught it.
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
#    (use --profile warm_human|soft_child|tiny_sprite|cozy_deep|natural_mid|retro_parallel)
uv run robot-brain vocal --profile soft_child train --synthetic --steps 220 --play
```

Training saves `<label>_before.wav` and `<label>_after.wav` side-by-side in `~/.local/share/robot-brain/vocal_samples/` and persists the learned checkpoint to `~/.local/share/robot-brain/checkpoints/vocal_motor.pt`.
