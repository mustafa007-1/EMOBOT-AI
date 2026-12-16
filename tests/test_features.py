import librosa
import numpy as np
import pytest

from backend.features import (LEAD_SECONDS, MAX_LEN, N_MFCC, SAMPLE_RATE, extract_mfcc, fit_to_window,
                              speech_windows)


def original_extract_mfcc(file_path, max_len=150):
    """Verbatim copy of the feature code the shipped model was trained with."""
    audio, sr = librosa.load(file_path, res_type="kaiser_fast")
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    if mfccs.shape[1] < max_len:
        mfccs = np.pad(mfccs, ((0, 0), (0, max_len - mfccs.shape[1])), mode="constant")
    else:
        mfccs = mfccs[:, :max_len]
    return mfccs.T


def test_features_match_original_training_code(tmp_path, wav_bytes):
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes)
    np.testing.assert_allclose(extract_mfcc(path), original_extract_mfcc(str(path)), rtol=1e-5, atol=1e-4)


def test_fit_to_window_pads_and_truncates():
    assert fit_to_window(np.ones((10, N_MFCC))).shape == (MAX_LEN, N_MFCC)
    assert fit_to_window(np.ones((400, N_MFCC))).shape == (MAX_LEN, N_MFCC)


SR = SAMPLE_RATE


def speech(seconds):
    """A loud tone standing in for speech."""
    return 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * SR)) / SR).astype(np.float32)


def quiet(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_short_speech_is_heard_in_one_window():
    assert speech_windows(speech(2)).shape == (1, MAX_LEN, N_MFCC)


@pytest.mark.parametrize("before, after", [(0, 0), (1, 1.5), (3, 0), (0, 3)])
def test_silence_around_the_speech_does_not_change_the_input(before, after):
    """People start talking at once, or after a pause; the model must hear the same thing."""
    expected = speech_windows(speech(2))
    windows = speech_windows(np.concatenate([quiet(before), speech(2), quiet(after)]))
    assert windows.shape == expected.shape, "silence must not get a window, and a vote, of its own"
    # The trim works in steps of one frame, so the edges can move by a frame.
    assert np.abs(windows[0][50:120] - expected[0][50:120]).mean() < 2


def test_long_speech_is_fully_covered():
    windows = speech_windows(speech(10))
    assert windows.shape[1:] == (MAX_LEN, N_MFCC)
    energy = windows[:, :, 0]  # the first coefficient follows loudness
    lead = int(LEAD_SECONDS * SR / 512)
    for window in energy:      # every window: quiet first, then speech right to the end
        assert window[lead + 5:].min() > window[:lead - 5].max()
    assert len(windows) == 8


def test_silence_only_still_gives_a_window():
    assert speech_windows(quiet(1)).shape == (1, MAX_LEN, N_MFCC)
