import io
import time
import wave

import numpy as np
import pytest

from backend.app import Models, TranscriptionUnavailable, app
from backend.features import EMOTIONS


def make_wav_bytes(seconds: float = 2.0, rate: int = 48000, freq: float = 220.0,
                   amplitude: float = 0.3) -> bytes:
    """A mono 16-bit WAV containing a modulated tone (stand-in for a voice clip)."""
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    signal = amplitude * np.sin(2 * np.pi * freq * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    pcm = (signal * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    return make_wav_bytes()


@pytest.fixture
def make_wav():
    return make_wav_bytes


class FakeModels:
    def __init__(self):
        self.transcript = "great job everyone"
        self.sentiment_result = ("POSITIVE", 0.98)
        self.voice = "angry"
        self.asr_down = False
        self.asr_delay = 0
        self.acoustic_fails = False
        self.acoustic_calls = []

    def acoustic(self, windows):
        if self.acoustic_fails:
            raise RuntimeError("model crashed")
        self.acoustic_calls.append(windows.shape)
        probs = np.full((len(windows), len(EMOTIONS)), 0.02)
        probs[:, EMOTIONS.index(self.voice)] = 0.86
        return probs

    def sentiment(self, text):
        return self.sentiment_result

    def transcribe(self, path):
        time.sleep(self.asr_delay)
        if self.asr_down:
            raise TranscriptionUnavailable("network down")
        return self.transcript


@pytest.fixture
def fake_app():
    """The real app with fake models plugged in; set attributes to change what they return."""
    fake = FakeModels()
    app.state.models = Models(acoustic=fake.acoustic, sentiment=fake.sentiment, transcribe=fake.transcribe)
    yield fake
    app.state.models = None
