# EmoVoice AI

**Multimodal Speech Emotion Recognition: what you say, and how you say it**

EmoVoice AI listens to the words and the tone of voice separately, then combines the two to catch what text alone misses, such as sarcasm, quiet disappointment and hidden frustration.

[![tests](https://github.com/mustafa007-1/EMOBOT-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafa007-1/EMOBOT-AI/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%20to%203.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Keras](https://img.shields.io/badge/Voice-LSTM%20%7C%20Keras-D00000?logo=keras&logoColor=white)
![DistilBERT](https://img.shields.io/badge/Text-DistilBERT-FFD21E?logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-blue)

Deep Learning course project · BS Artificial Intelligence · Bahria University, H-11 Campus, Islamabad

---

## Contents

- [What it does](#what-it-does)
- [Key results](#key-results)
- [App features](#app-features)
- [System architecture](#system-architecture)
- [The four modules](#the-four-modules)
- [How a decision is made](#how-a-decision-is-made)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Training your own model](#training-your-own-model)
- [API endpoints](#api-endpoints)
- [Testing](#testing)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Author](#author)
- [Data sources and acknowledgements](#data-sources-and-acknowledgements)
- [References](#references)

---

## What it does

*"Great job."* said through gritted teeth is positive as text and angry as sound. A system that reads only the transcript gets it wrong. EmoVoice AI answers three questions about every recording:

| # | Question | How the system answers it |
|---|---|---|
| 1 | **What** was said, and is it positive or negative? | Google speech recognition writes the transcript; **DistilBERT** scores its sentiment |
| 2 | **How** was it said? | An **LSTM** trained on RAVDESS hears one of 8 emotions in the tone of voice |
| 3 | **What does it mean together?** | A rule-based **fusion engine** combines the two into one decision |

The two paths are independent. If no words are recognised, or the speech service cannot be reached, you still get the voice emotion instead of an error.

![Result page: transcript, text intent, voice emotion, fused decision and the breakdown of all 8 emotions](docs/app.png)

*Screenshot from a test run: the audio is a generated tone and the transcript is a sample.*

---

## Key results

| Module | Result |
|---|---|
| **Voice emotion** (LSTM) | **92.88%** test accuracy on RAVDESS, reported from the original training run with a stratified random 80/20 split of clips |
| **Voice path in the app** | 88.5% on all 1,440 RAVDESS speech clips, with or without silence before the speech. This includes the clips the model was trained on, so it checks the app's audio handling, not accuracy on new voices |
| **Full pipeline** | Checked on 16 December 2026 with the real models and computer-generated speech: all 3 clips (2 WAV, 1 Opus) were transcribed correctly and given the right text sentiment, in 0.6 to 1.9 seconds each |
| **Tests** | 81 tests pass on Python 3.11 and 3.14, including 11 that drive the web page in a real browser |

**About the 92.88%.** A random split puts different clips from the *same actors* in both the training and test sets, so this figure measures voices the model has already heard. Accuracy on new speakers is usually lower. To measure it, train with `--split actor` ([how](#training-your-own-model)) and report both numbers.

---

## App features

| Feature | Details |
|---|---|
| Push-to-talk recording | Hold the button, or hold Space or Enter when it is focused. Stops by itself just before the 30-second limit |
| File upload | Choose or drop a WAV, MP3, M4A, AAC, OGG, Opus, FLAC, WebM or MP4 file, up to 10 MB and 30 seconds. WhatsApp voice notes (`.opus`) work |
| Result card | Transcript, text intent, voice emotion, fused decision, and which of the two signals were used |
| Emotion breakdown | The probability of each of the 8 voice emotions |
| Clear errors | Silent, too short, too long, unreadable and oversized audio each get their own message |
| Phones and keyboard | The layout fits small screens, and every control works without a mouse |
| No outside page files | Styles and icons are stored in the repository, so the page itself loads without internet |

---

## System architecture

```mermaid
flowchart LR
    A["Web page<br/>record or upload"] -- "POST /analyze" --> B["FastAPI<br/>checks the file"]
    B --> C["FFmpeg<br/>decodes the audio"]

    subgraph VOICE["Voice path: how it was said"]
        D["40 MFCCs x 150 frames<br/>librosa"] --> E["LSTM<br/>trained on RAVDESS"]
    end

    subgraph TEXT["Text path: what was said"]
        F["Speech recognition<br/>Google, over HTTPS"] --> G["DistilBERT<br/>sentiment"]
    end

    C -- "mono, original rate" --> D
    C -- "mono, 16 kHz, normalised" --> F
    E -- "1 of 8 emotions" --> H["Fusion engine<br/>rules"]
    G -- "positive, negative<br/>or neutral" --> H
    H -- "JSON" --> R["Result card"]
```

---

## The four modules

| Module | Method | Input | Output | Code |
|---|---|---|---|---|
| **1. Speech to text** | Google Web Speech API | 16 kHz audio | Transcript, or the reason there is none | `backend/app.py` |
| **2. Text intent** | DistilBERT fine-tuned on SST-2 | Transcript | Positive, negative, or neutral when confidence is below 0.70 | `backend/app.py` |
| **3. Voice emotion** | 2-layer LSTM | 40 MFCCs × 150 frames (about 3.5 s) | Probabilities for neutral, calm, happy, sad, angry, fearful, disgust, surprised | `backend/features.py`, `train_model.py` |
| **4. Fusion** | Hand-written rules | Text intent and voice emotion | One decision, and which signals were used | `backend/fusion.py` |

**The LSTM**

```text
Input(150, 40) → LSTM(128, sequences) → Dropout(0.3) → LSTM(64) → Dropout(0.3)
               → Dense(64, relu) → Dense(8, softmax)
```

| Setting | Value |
|---|---|
| Training | Adam · sparse categorical cross-entropy · batch size 32 · up to 50 epochs · balanced class weights |
| Every recording | Silence at both ends is removed, then each window is laid out like a training clip: 1 second of quiet, the speech, quiet to the end. The model is unreliable on any other layout |
| Long recordings | Speech is split into windows that overlap by half; their probabilities are averaged, so the whole recording counts |

Training and the API share the same feature code (`backend/features.py`).

---

## How a decision is made

```mermaid
flowchart TD
    A(["Transcript and<br/>voice emotion"]) --> B{"Any words<br/>recognised?"}
    B -- No --> C{"Voice confidence<br/>at least 0.40?"}
    C -- Yes --> D["Voice only:<br/>report the tone"]
    C -- No --> E["Insufficient data"]
    B -- Yes --> F{"Voice confidence<br/>at least 0.40?"}
    F -- No --> G["Text only:<br/>report the words"]
    F -- Yes --> H["Combine both<br/>using the table below"]
```

| Text ↓ / Voice → | angry, disgust | fearful | sad | calm, neutral | happy, surprised | not confident |
|---|---|---|---|---|---|---|
| **Positive** | Sarcasm or Passive-Aggressive Tone | Sarcasm or Passive-Aggressive Tone | Bittersweet / Melancholic Positivity | Calm Positive / Content | Genuine Positive Emotion | Positive Intent |
| **Negative** | High Hostility • Anger | Deep Emotional Distress | Deep Emotional Distress | Calm Negative / Disappointed Tone | Negative Intent | Negative Intent |
| **Neutral** | Hidden Anger / Frustration | Underlying Sadness or Anxiety | Underlying Sadness or Anxiety | Neutral Emotional State | Subtle Positive Emotion | Neutral Emotional State |

**Try it:**

| Say | Tone | Expected decision |
|---|---|---|
| "Perfect, just perfect." | Angry | Sarcasm or Passive-Aggressive Tone |
| "That's really bad." | Calm, flat | Calm Negative / Disappointed Tone |
| "This is amazing!" | Happy | Genuine Positive Emotion |

---

## Tech stack

| Layer | Tools |
|---|---|
| Voice model | TensorFlow, Keras 3, librosa, resampy |
| Text model | Hugging Face Transformers, PyTorch |
| Speech recognition | SpeechRecognition with Google's Web Speech API |
| Backend API | FastAPI, Uvicorn, pydub, FFmpeg |
| Frontend | HTML, vanilla JavaScript, Tailwind CSS (compiled into the repository), MediaRecorder |
| Training and evaluation | scikit-learn, NumPy |
| Testing | pytest, Playwright, GitHub Actions |

---

## Repository structure

```text
EMOBOT-AI/
├── backend/
│   ├── app.py                    # API: checks, decoding, the models, web page, errors
│   ├── features.py               # MFCC features, shared by training and the API
│   └── fusion.py                 # fusion rules (pure functions)
├── frontend/
│   ├── index.html                # the web page
│   └── tailwind.css              # generated from the classes used in index.html
├── models/
│   └── ser_lstm_model.keras      # the trained LSTM
├── data/
│   └── README.md                 # where to get RAVDESS (goes in data/ravdess/, not in Git)
├── tests/                        # pytest suite (81 tests)
├── docs/                         # screenshots
├── train_model.py                # training script
├── requirements.txt              # needed to run and train
├── requirements-dev.txt          # needed to run the tests
└── .github/workflows/tests.yml   # runs the tests on every push and pull request
```

---

## Getting started

**Requirements**

- **Python 3.11 to 3.14**
- **FFmpeg**, including `ffprobe`, on your `PATH`
  - Windows: `winget install Gyan.FFmpeg`, then open a new terminal
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
- An **internet connection** for speech recognition, and for a one-time download of about 270 MB (DistilBERT) on first start

**Install**

```bash
git clone https://github.com/mustafa007-1/EMOBOT-AI.git
cd EMOBOT-AI
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate

# Optional: the CPU-only version of PyTorch is a much smaller download
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

**Run**

```bash
uvicorn backend.app:app
```

Wait for `Application startup complete.`, then open **http://127.0.0.1:8000** and allow the microphone when the browser asks. The first start takes longer because of the download.

The page also works from another server, such as Live Server in VS Code. It then expects the backend at `http://127.0.0.1:8000`; for a different address, open `index.html?api=http://host:port`.

> Browsers allow the microphone only on `localhost` or over HTTPS. To record from a phone, put the app behind HTTPS. Uploading files works either way.

---

## Configuration

Every setting has a default and can be changed with an environment variable.

| Variable | Default | Purpose |
|---|---|---|
| `EMOVOICE_MODEL_PATH` | `models/ser_lstm_model.keras` | Acoustic model file |
| `EMOVOICE_SENTIMENT_MODEL` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Hugging Face text model |
| `EMOVOICE_VOICE_THRESHOLD` | `0.40` | Minimum voice confidence used by fusion |
| `EMOVOICE_TEXT_NEUTRAL_THRESHOLD` | `0.70` | Text confidence below this counts as neutral |
| `EMOVOICE_MAX_UPLOAD_MB` | `10` | Upload size limit |
| `EMOVOICE_MIN_AUDIO_SECONDS` / `EMOVOICE_MAX_AUDIO_SECONDS` | `0.3` / `30` | Accepted clip length |
| `EMOVOICE_ASR_LANGUAGE` | `en-US` | Speech recognition language |
| `EMOVOICE_ASR_TIMEOUT` | `10` | Seconds before the ASR call gives up |
| `EMOVOICE_ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |
| `EMOVOICE_HOST` / `EMOVOICE_PORT` | `127.0.0.1` / `8000` | Bind address when run with `python backend/app.py` |

Example (PowerShell): `$env:EMOVOICE_VOICE_THRESHOLD="0.5"; uvicorn backend.app:app`

If you change the upload or length limits, also change `MAX_UPLOAD_MB` and `MAX_RECORDING_MS` in `frontend/index.html`.

---

## Training your own model

1. Download RAVDESS from [Kaggle](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) and extract it into `data/ravdess/`. Any folder layout works; duplicate clips and song clips are skipped.
2. Run one of these:

| Command | What it measures | Saved as |
|---|---|---|
| `python train_model.py` | Random split of clips, as for the 92.88% result | `models/ser_lstm_model.keras` (**replaces** the model the API uses) |
| `python train_model.py --split actor` | Accuracy on speakers the model has never heard | `models/ser_lstm_model.actor.keras` (the API's model is left alone) |

Each run also saves a `.metrics.json` file (accuracy, results per emotion, confusion matrix, settings) and a `.history.csv` file (loss and accuracy per epoch). Files are written only when training finishes, so stopping early never damages an existing model.

The test set is never used to make training decisions, and `--seed` (default 42) makes runs repeatable. For all options, run `python train_model.py --help`.

---

## API endpoints

| Endpoint | Request | Response |
|---|---|---|
| `GET /` | – | Opens the web page |
| `POST /analyze` | Form upload with one field, `file` | The full analysis (below) |
| `GET /health` | – | `{"status": "ok", "models_loaded": true}` |
| `GET /docs` | – | Interactive API documentation |

```bash
curl -X POST http://127.0.0.1:8000/analyze -F "file=@sample.wav"
```

```json
{
  "transcript": "great job",
  "text_intent": { "label": "POSITIVE", "confidence": 1.0, "raw_label": "POSITIVE" },
  "voice_emotion": {
    "label": "angry",
    "confidence": 0.81,
    "probabilities": { "neutral": 0.01, "calm": 0.03, "happy": 0.02, "sad": 0.04,
                       "angry": 0.81, "fearful": 0.05, "disgust": 0.03, "surprised": 0.01 }
  },
  "fusion_decision": "Sarcasm or Passive-Aggressive Tone Detected",
  "fusion_mode": "multimodal",
  "asr_status": "ok",
  "duration_seconds": 2.4,
  "processing_ms": 1640
}
```

| Field | Values |
|---|---|
| `transcript` | Recognised text, or `null` when there is none (`asr_status` says why) |
| `text_intent.label` | `POSITIVE`, `NEGATIVE`, `NEUTRAL` (low confidence) or `N/A` (no words) |
| `text_intent.raw_label` | The sentiment model's own label, before the neutral threshold |
| `fusion_mode` | `multimodal`, `text_only` (voice not confident), `voice_only` (no words) or `none` |
| `asr_status` | `ok`, `no_speech` or `unavailable` (speech service not reachable) |

Errors return `{"detail": "<message>"}`:

| Status | When |
|---|---|
| 413 | The file is over the size limit |
| 415 | The file type is not supported |
| 422 | The audio is empty, unreadable, silent, too short or too long |
| 500 | Unexpected error; details are in the server log |

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

| Suite | What it checks | Tests |
|---|---|---|
| `test_fusion.py` | The fusion rules and confidence thresholds | 24 |
| `test_api.py` | Uploads, audio formats, limits, error messages | 18 |
| `test_frontend.py` | The web page in real Chrome with a fake microphone | 11 |
| `test_transcriber.py` | Speech-service failures, and that recordings are sent encrypted | 9 |
| `test_train.py` | Dataset parsing, and that training never damages the served model | 9 |
| `test_features.py` | Features match the original training code; silence around the speech makes no difference | 9 |
| `test_real_model.py` | The real LSTM loads and predicts | 1 |
| **Total** | | **81** |

The tests need FFmpeg but no internet. The browser tests use your installed Google Chrome and are skipped if it is missing.

**Changing the page's styles:** after adding or removing Tailwind classes in `index.html`, rebuild the stylesheet (needs Node.js):

```bash
echo "@tailwind base; @tailwind components; @tailwind utilities;" > input.css
npx tailwindcss@3 -i input.css -o frontend/tailwind.css --content frontend/index.html --minify
```

---

## Limitations and roadmap

**Limitations**

- English only: the speech recognition setting, the sentiment model and the RAVDESS actors are all English.
- Recordings are sent to Google for transcription, over an encrypted connection. The free service is rate-limited and suits a demo, not production.
- RAVDESS is acted speech recorded in a studio. Real microphones, accents and background noise lower the accuracy, noise especially.
- The fusion rules are written by hand, not learned from data.

**Roadmap**

- Whisper running locally, for privacy and offline use
- Learned fusion of text and voice features
- Docker image and cloud deployment

---

## Author

**Mustafa Waheed** · [@mustafa007-1](https://github.com/mustafa007-1) · BS Artificial Intelligence, Bahria University, H-11 Campus

**Related project:** [EMOBOT](https://github.com/mustafa007-1/EMOBOT), a text chatbot that replies with the user's mood in mind.

---

## Data sources and acknowledgements

| Source | Used for |
|---|---|
| [RAVDESS](https://zenodo.org/records/1188976) speech clips: 24 actors, 1,440 clips, 8 emotions (CC BY-NC-SA 4.0) | Training and testing the voice model |
| [DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) by Hugging Face | Text sentiment |
| Google Web Speech API | Transcription |

The code is released under the [MIT License](LICENSE). RAVDESS has its own non-commercial licence.

---

## References

1. Livingstone, S. R. and Russo, F. A. (2018) The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE*, 13(5), e0196391.
2. Hochreiter, S. and Schmidhuber, J. (1997) Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
3. Sanh, V. et al. (2019) DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv:1910.01108*.
4. Socher, R. et al. (2013) Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. *Proc. EMNLP*, 1631–1642.
