"""Acoustic feature extraction shared by training (train_model.py) and serving (app.py).

Keeping a single implementation guarantees the model sees identically computed
features at training time and at inference time (no train/serve skew).
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

# --- Feature contract: must match how ser_lstm_model.keras was trained -------
SAMPLE_RATE = 22050        # librosa's default rate, used during training
RES_TYPE = "kaiser_fast"   # resampler used during training (needs `resampy`)
N_MFCC = 40                # coefficients per frame
HOP_LENGTH = 512           # samples between frames (librosa's default)
MAX_LEN = 150              # frames per window (~3.5 s)

# --- Layout of the training clips, reproduced for every recording ------------
LEAD_SECONDS = 1.0         # quiet before the speech (the RAVDESS median)
SPEECH_TOP_DB = 30         # anything this far below the loudest part counts as quiet

# RAVDESS emotion codes 01..08, in model output order.
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def load_audio(path: str | Path) -> np.ndarray:
    """Load any WAV file as mono float32 at SAMPLE_RATE."""
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, res_type=RES_TYPE)
    return audio


def mfcc_frames(audio: np.ndarray) -> np.ndarray:
    """Return MFCCs with shape (n_frames, N_MFCC)."""
    return librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC).T


def fit_to_window(frames: np.ndarray, max_len: int = MAX_LEN) -> np.ndarray:
    """Zero-pad or truncate (n_frames, N_MFCC) to exactly (max_len, N_MFCC)."""
    if frames.shape[0] >= max_len:
        return frames[:max_len]
    return np.pad(frames, ((0, max_len - frames.shape[0]), (0, 0)), mode="constant")


def extract_mfcc(path: str | Path) -> np.ndarray:
    """Training features: first MAX_LEN frames of the clip, shape (MAX_LEN, N_MFCC)."""
    return fit_to_window(mfcc_frames(load_audio(path)))


def speech_windows(audio: np.ndarray) -> np.ndarray:
    """Cut a recording into model inputs laid out like the training clips.

    Returns shape (n_windows, MAX_LEN, N_MFCC). Every RAVDESS clip has about a second
    of quiet, one short sentence, and quiet again, and the model is only reliable on
    that layout: speech that starts at once, or a window holding mostly silence, is
    heard as "calm" whatever the tone. So the quiet ends are removed and each window
    is rebuilt as LEAD_SECONDS of quiet, then speech, then quiet to fill it up.
    Speech too long for one window is split into windows that overlap by half, the
    last one ending exactly where the speech ends.
    """
    _, (start, end) = librosa.effects.trim(audio, top_db=SPEECH_TOP_DB)
    speech = audio[start:end]
    window = (MAX_LEN - 1) * HOP_LENGTH  # samples that give exactly MAX_LEN frames
    lead = int(LEAD_SECONDS * SAMPLE_RATE)
    room = window - lead

    starts = [0]
    if len(speech) > room:
        starts = [*range(0, len(speech) - room, room // 2), len(speech) - room]

    windows = np.zeros((len(starts), window), dtype=np.float32)
    for row, s in zip(windows, starts):
        piece = speech[s:s + room]
        row[lead:lead + len(piece)] = piece
    return np.stack([fit_to_window(mfcc_frames(row)) for row in windows])
