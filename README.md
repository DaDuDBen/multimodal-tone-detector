# Multimodal Tone Detector

A Python system that detects **sarcasm and conversational tone** by correlating what someone says (speech NLP) with how they look while saying it (facial expression). The core idea: if someone says "oh great, another meeting" while smiling, or says "I love this" while frowning — that mismatch reveals sarcasm.

## How it works

```
Microphone ──> Whisper (transcribe) ──> RoBERTa (irony + emotion) ──┐
                                                                     ├──> Fusion Engine ──> Tone + Reasoning
Webcam ──> MediaPipe Face Mesh (468 landmarks) ──> Emotion rules ───┘
```

1. **Audio**: Captures 5-second chunks via PyAudio, filters silence, transcribes with OpenAI Whisper
2. **Video**: Tracks 468 facial landmarks with MediaPipe, classifies emotion (happy, surprise, angry, sad, neutral) using geometric ratios
3. **NLP**: Runs HuggingFace RoBERTa models for irony detection and emotion classification
4. **Fusion**: Compares speech sentiment against facial expression — mismatches trigger sarcasm detection. Produces a human-readable reasoning explaining the correlation

## Detected emotions

| Face emotion | How it's detected |
|-------------|-------------------|
| Happy | Wide mouth + broad smile ratio |
| Surprise | Mouth wide open or eyes wide + brows raised |
| Angry | Brows furrowed (pinched together) + lowered + tight mouth |
| Sad | Mouth corners turned down, narrow mouth |
| Neutral | None of the above |

## Tone classifications

| Tone | Trigger |
|------|---------|
| **Sarcastic** | Text irony detected + negative/contradicting face, OR positive speech + negative face, OR negative speech + smiling face |
| **Joking / Playful** | Neutral speech + smiling face |
| **Sincere / Positive** | Positive speech + positive face (they match) |
| **Sincere / Negative** | Negative speech + negative face (they match) |
| **Neutral / Sincere** | No strong signals from either modality |

## Prerequisites

- **Python 3.10–3.12** (avoid 3.13 for ML package compatibility)
- **FFmpeg** installed and on PATH (for file mode audio extraction)

## Installation

```bash
pip install -r requirements.txt
```

If PyAudio fails on Windows:
```bash
pip install pipwin
pipwin install pyaudio
```

## Usage

### Live mode (webcam + microphone)

Opens a camera preview window showing the face mesh and detected emotion. Speak into your mic and the terminal prints the tone analysis with sarcasm reasoning.

```bash
python main.py --mode live
```

Example output:
```
[20:02:15] ----------------------------------------------------------------
  Transcript  : Oh great, another meeting.
  Speech NLP  : anger (78%)  |  irony: irony (85%)
  Face        : happy (72%)
  ..................................................
  TONE        : SARCASTIC (79%)
  Reasoning   : Text flagged as ironic (85%) but face is 'happy' (72%)
                -- smiling while being sarcastic (classic deadpan)
----------------------------------------------------------------
```

### File mode (process a video)

```bash
python main.py --mode file --input path/to/video.mp4
```

Extracts audio, transcribes, analyses faces frame-by-frame, then prints an annotated timeline with tone and reasoning for each speech segment.

## Project structure

```
multimodal-tone-detector/
  pipeline/
    audio.py      Audio capture, silence filtering, queue management
    video.py      MediaPipe Face Mesh, 3D geometry emotion detection
    nlp.py        HuggingFace irony + emotion classifiers (lazy loaded)
    fusion.py     Rule engine: correlates speech and face, outputs reasoning
    sync.py       Temporal alignment of audio and video streams
  main.py         CLI entry point (live + file modes)
  requirements.txt
```

## Constraints

- No DeepFace or fer (broken on Windows)
- No cloud APIs — everything runs locally
- Whisper silence filter prevents hallucination on quiet input
- Audio queue capped at 10 items to prevent memory buildup
