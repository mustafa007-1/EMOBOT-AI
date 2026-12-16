"""The real Google transcriber, with only its network call replaced."""

import http.client
import json
import urllib.error

import pytest

pytest.importorskip("speech_recognition")
import speech_recognition.recognizers.google as google  # noqa: E402

from backend.app import TranscriptionUnavailable, make_google_transcriber  # noqa: E402


class Response:
    def __init__(self, body=b"", error=None):
        self.body, self.error = body, error

    def read(self):
        if self.error:
            raise self.error
        return self.body


@pytest.fixture
def transcribe(monkeypatch, tmp_path, make_wav):
    """Return run(response) -> transcript; the request that was sent is in run.request."""
    path = tmp_path / "asr.wav"
    path.write_bytes(make_wav(seconds=1, rate=16000))

    def run(response):
        def urlopen(request, timeout=None):
            run.request = request
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(google, "urlopen", urlopen)
        return make_google_transcriber()(str(path))
    return run


def test_returns_the_transcript(transcribe):
    result = {"result": [{"alternative": [{"transcript": "great job", "confidence": 0.9}], "final": True}]}
    assert transcribe(Response(json.dumps(result).encode())) == "great job"


def test_no_recognizable_speech_is_not_an_error(transcribe):
    assert transcribe(Response(b'{"result":[]}')) is None


def test_recordings_are_sent_encrypted(transcribe):
    transcribe(Response(b'{"result":[]}'))
    assert transcribe.request.full_url.startswith("https://")


@pytest.mark.parametrize("failure", [
    urllib.error.URLError("no route to host"),
    TimeoutError("timed out"),
    ConnectionResetError("connection reset by peer"),
    Response(error=TimeoutError("timed out while reading")),
    Response(error=http.client.IncompleteRead(b"")),
    Response(b"<html>Sorry...</html>"),
], ids=["offline", "timeout", "reset", "slow-body", "truncated", "not-json"])
def test_every_service_failure_is_reported_as_unavailable(transcribe, failure):
    """Anything else would become a 500 and throw away the voice result too."""
    with pytest.raises(TranscriptionUnavailable):
        transcribe(failure)
