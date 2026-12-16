import json
import sys

import pytest

pytest.importorskip("sklearn")

import train_model  # noqa: E402
from train_model import parse_ravdess_name  # noqa: E402


@pytest.mark.parametrize("name, expected", [
    ("03-01-05-02-01-01-12.wav", (4, 12)),   # speech, angry, actor 12
    ("03-01-01-01-01-01-01.wav", (0, 1)),    # speech, neutral
    ("03-02-05-02-01-01-12.wav", None),      # song clip, not speech
    ("03-01-09-01-01-01-01.wav", None),      # emotion code out of range
    ("03-01-05-02-01-01.wav", None),         # too few fields
    ("recording.wav", None),
])
def test_parse_ravdess_name(name, expected):
    assert parse_ravdess_name(name) == expected


@pytest.fixture
def run_training(monkeypatch, tmp_path, make_wav):
    """Run the training script for one epoch on a tiny synthetic dataset, in an empty folder."""
    pytest.importorskip("keras")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()

    def run(*args, actors=5):
        for actor in range(1, actors + 1):
            for emotion in range(1, 9):
                clip = tmp_path / "data/ravdess" / f"03-01-{emotion:02}-01-01-01-{actor:02}.wav"
                clip.parent.mkdir(parents=True, exist_ok=True)
                clip.write_bytes(make_wav(seconds=0.5, rate=22050, freq=100 + 50 * emotion))
        monkeypatch.setattr(sys, "argv", ["train_model.py", "--epochs", "1", *args])
        train_model.main()
        return sorted(p.name for p in (tmp_path / "models").iterdir())
    return run


def test_speaker_independent_run_does_not_replace_the_served_model(run_training, tmp_path):
    served = tmp_path / "models/ser_lstm_model.keras"
    served.write_bytes(b"the shipped model")
    files = run_training("--split", "actor")
    assert served.read_bytes() == b"the shipped model"
    assert files == ["ser_lstm_model.actor.history.csv", "ser_lstm_model.actor.keras",
                     "ser_lstm_model.actor.metrics.json", "ser_lstm_model.keras"]
    metrics = json.loads((tmp_path / "models/ser_lstm_model.actor.metrics.json").read_text())
    assert metrics["config"]["split"] == "actor"


def test_interrupted_run_leaves_the_existing_model_alone(run_training, monkeypatch, tmp_path):
    served = tmp_path / "models/ser_lstm_model.keras"
    served.write_bytes(b"the shipped model")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr("keras.models.load_model", interrupted)  # called right after the last epoch
    with pytest.raises(KeyboardInterrupt):
        run_training(actors=10)
    assert [p.name for p in (tmp_path / "models").iterdir()] == ["ser_lstm_model.keras"]
    assert served.read_bytes() == b"the shipped model"


def test_too_few_actors_is_explained(run_training):
    with pytest.raises(SystemExit, match="at least 3 actors"):
        run_training("--split", "actor", actors=2)
