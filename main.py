"""Main application entry point.

CLI with two modes:
  --mode live   : real-time mic + webcam with preview window
  --mode file   : process an existing video file offline
"""
import os
import sys
import time
import argparse
import tempfile
import threading
import queue
import subprocess
import warnings
import logging

import cv2
import numpy as np

# Suppress noisy library warnings before any ML imports
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

import whisper

from pipeline import audio as audio_pipeline
from pipeline import video as video_pipeline
from pipeline import nlp   as nlp_pipeline
from pipeline import fusion as fusion_pipeline
from pipeline import sync   as sync_pipeline


def _separator(char="-", width=64):
    return char * width


# ------------------------------------------------------------------ #
#  LIVE MODE                                                          #
# ------------------------------------------------------------------ #

def run_live_mode():
    """Real-time mic + webcam analysis with camera preview window."""
    print("\n" + _separator("="))
    print("  MULTIMODAL TONE DETECTOR  --  LIVE MODE")
    print(_separator("="))
    print("  Loading Whisper speech model...")
    model = whisper.load_model("base")
    print("  Model ready.")

    stop_event = threading.Event()

    # Audio capture thread
    audio_thread = threading.Thread(
        target=audio_pipeline.capture_audio,
        args=(stop_event,),
        daemon=True,
    )
    audio_thread.start()

    # Video thread with preview window enabled
    video_q = queue.Queue()
    video_thread = threading.Thread(
        target=video_pipeline.run_video_loop,
        args=(video_q, stop_event, 0, True),
        daemon=True,
    )
    video_thread.start()

    print("\n  System active. Speak into your mic; watch the camera window.")
    print("  Press Ctrl+C in terminal (or 'q' in camera) to stop.\n")
    print(_separator("="))

    latest_face = {"emotion": "neutral", "confidence": 0.0}

    try:
        while not stop_event.is_set():
            # Keep face snapshot current
            while not video_q.empty():
                try:
                    v = video_q.get_nowait()
                    latest_face["emotion"]    = v["emotion"]
                    latest_face["confidence"] = v["confidence"]
                except queue.Empty:
                    break

            # Wait for next 5-second audio chunk
            try:
                a_item = audio_pipeline.audio_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            ts = time.strftime("%H:%M:%S", time.localtime(a_item["timestamp"]))

            # Transcribe
            text = model.transcribe(
                a_item["audio"], fp16=False
            ).get("text", "").strip()

            if not text:
                continue

            # NLP analysis
            nlp_res = nlp_pipeline.analyze_text(text)

            # Fuse all signals
            result = fusion_pipeline.classify_tone({
                "text":            text,
                "timestamp":       a_item["timestamp"],
                "irony_label":     nlp_res["irony_label"],
                "irony_score":     nlp_res["irony_score"],
                "emotion_label":   nlp_res["emotion_label"],
                "emotion_score":   nlp_res["emotion_score"],
                "face_emotion":    latest_face["emotion"],
                "face_confidence": latest_face["confidence"],
            })

            # ---- Print readable output ----
            print(f"\n[{ts}] " + _separator())
            print(f"  Transcript  : {text}")
            print(f"  Speech NLP  : {nlp_res['emotion_label']} ({nlp_res['emotion_score']:.0%})"
                  f"  |  irony: {nlp_res['irony_label']} ({nlp_res['irony_score']:.0%})")
            print(f"  Face        : {latest_face['emotion']} ({latest_face['confidence']:.0%})")
            print(f"  " + _separator(".", 50))
            print(f"  TONE        : {result['tone_label'].upper()} ({result['tone_confidence']:.0%})")
            print(f"  Reasoning   : {result['reasoning']}")
            print(_separator())

    except KeyboardInterrupt:
        print("\n  Shutting down...")
        stop_event.set()
        audio_thread.join(timeout=3)
        video_thread.join(timeout=3)
        print("  Done.\n")


# ------------------------------------------------------------------ #
#  FILE MODE                                                          #
# ------------------------------------------------------------------ #

def run_file_mode(filepath: str):
    """Process a video file: extract audio, transcribe, analyse faces."""
    if not os.path.exists(filepath):
        print(f"  Error: file not found -- {filepath}")
        return

    print("\n" + _separator("="))
    print("  MULTIMODAL TONE DETECTOR  --  FILE MODE")
    print(_separator("="))
    print(f"  Input: {filepath}\n")

    # 1. Extract audio via ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    try:
        print("  [1/4] Extracting audio track...")
        subprocess.run(
            ["ffmpeg", "-y", "-i", filepath,
             "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
             wav_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
    except subprocess.CalledProcessError:
        print("  Error: ffmpeg failed. Make sure ffmpeg is installed and on PATH.")
        os.unlink(wav_path)
        return

    # 2. Analyse video frames with MediaPipe
    import mediapipe as mp_lib
    mp_fm = mp_lib.solutions.face_mesh

    print("  [2/4] Analysing video faces (1 frame/sec)...")
    video_results = []
    cap = cv2.VideoCapture(filepath)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0

    with mp_fm.FaceMesh(static_image_mode=True, max_num_faces=1,
                        refine_landmarks=True) as fm:
        while cap.isOpened():
            ok, frm = cap.read()
            if not ok:
                break
            if idx % int(fps) == 0:
                rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                res = fm.process(rgb)
                if res.multi_face_landmarks:
                    em, co = video_pipeline._estimate_emotion_mediapipe(
                        res.multi_face_landmarks[0], frm.shape)
                    video_results.append({
                        "emotion": em, "confidence": co,
                        "timestamp": idx / fps,
                    })
            idx += 1
    cap.release()
    print(f"         {len(video_results)} face samples collected")

    # 3. Transcribe + NLP
    print("  [3/4] Transcribing audio and running NLP...")
    model = whisper.load_model("base")
    wr = model.transcribe(wav_path, fp16=False)

    audio_results = []
    for seg in wr["segments"]:
        txt = seg["text"].strip()
        if txt:
            nr = nlp_pipeline.analyze_text(txt)
            audio_results.append({
                "timestamp":     seg["start"],
                "text":          txt,
                "irony_label":   nr["irony_label"],
                "irony_score":   nr["irony_score"],
                "emotion_label": nr["emotion_label"],
                "emotion_score": nr["emotion_score"],
            })
    print(f"         {len(audio_results)} speech segments")

    # 4. Sync + Fuse
    print("  [4/4] Synchronising and fusing modalities...\n")
    merged = sync_pipeline.sync_segments(audio_results, video_results)

    # ---- Print timeline ----
    print(_separator("="))
    print("  ANNOTATED TIMELINE")
    print(_separator("="))

    for m in merged:
        f = fusion_pipeline.classify_tone(m)

        print(f"\n  [{f['timestamp']:.1f}s] {f['text']}")
        print(f"    Speech NLP : {f['emotion_label']} ({f['emotion_score']:.0%})"
              f"  |  irony: {f['irony_label']} ({f['irony_score']:.0%})")
        print(f"    Face       : {f['face_emotion']} ({f['face_confidence']:.0%})")
        print(f"    TONE       : {f['tone_label'].upper()} ({f['tone_confidence']:.0%})")
        print(f"    Reasoning  : {f['reasoning']}")

    print("\n" + _separator("="))
    print("  Processing complete.\n")

    os.unlink(wav_path)


# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal Tone Detector")
    parser.add_argument(
        "--mode", choices=["live", "file"], required=True,
        help="'live' = webcam + mic, 'file' = process a video",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to video file (required for --mode file)",
    )
    args = parser.parse_args()

    if args.mode == "file":
        if not args.input:
            parser.error("--input is required when --mode is 'file'")
        run_file_mode(args.input)
    else:
        run_live_mode()
