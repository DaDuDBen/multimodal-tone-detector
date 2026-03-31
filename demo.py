"""
Demo mode - live camera + simulated transcripts (no microphone needed).

Usage:
    python demo.py

What it does:
  - Opens your webcam and runs MediaPipe Face Mesh for real-time emotion detection
  - Cycles through pre-scripted sentences (covering sarcasm, sincerity, etc.)
  - Feeds each sentence through the real NLP pipeline (RoBERTa irony + emotion)
  - Fuses NLP output with the live facial emotion via the fusion engine
  - Prints colour-coded results in the terminal + shows the camera preview

Press 'q' in the camera window or Ctrl+C in the terminal to stop.
"""

import os
import io
import sys
import time
import queue
import threading
import warnings
import logging

# Force UTF-8 stdout on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True
    )

import cv2
import numpy as np

# Suppress noisy library warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

from pipeline import video as video_pipeline
from pipeline import nlp   as nlp_pipeline
from pipeline import fusion as fusion_pipeline


# ------------------------------------------------------------------ #
#  DEMO TRANSCRIPTS                                                    #
#  Each item is (sentence, pause_seconds_before_showing_next)          #
# ------------------------------------------------------------------ #

DEMO_SCRIPT = [
    # Sarcastic lines  
    ("Oh great, another Monday morning.", 6),
    ("I just love sitting in traffic for two hours.", 6),
    ("Wow, what a surprise, the printer is broken again.", 6),

    # Sincere positive
    ("This is genuinely the best thing that happened to me today!", 6),
    ("I really enjoyed working on this project with you all.", 6),

    # Sincere negative
    ("I'm really disappointed with how this turned out.", 6),
    ("That was honestly frustrating and exhausting.", 6),

    # Neutral / factual
    ("The meeting is scheduled for three o'clock.", 5),
    ("We need to submit the report by Friday.", 5),

    # Joking / playful
    ("Sure, I'll just magically fix the bug with my mind.", 6),
    ("Oh yeah, I definitely planned for this to happen.", 6),

    # Mixed signals (great for demo - face expression matters most here)
    ("Everything is totally fine, absolutely perfect.", 6),
    ("I couldn't be happier about this situation.", 6),
]


# ------------------------------------------------------------------ #
#  ANSI colours for terminal output                                    #
# ------------------------------------------------------------------ #

# Enable ANSI on Windows 10+
if sys.platform == "win32":
    os.system("")  # triggers VT100 escape processing

class C:
    BOLD   = "\033[1m"
    RED    = "\033[91m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    GREY   = "\033[90m"
    RESET  = "\033[0m"

TONE_COLOURS = {
    "Sarcastic":         C.RED,
    "Sincere / Positive": C.GREEN,
    "Sincere / Negative": C.BLUE,
    "Joking / Playful":  C.YELLOW,
    "Neutral / Sincere": C.CYAN,
}


def _sep(char="-", width=64):
    return C.GREY + (char * width) + C.RESET


def _print(*args, **kwargs):
    """Print with flush=True always."""
    print(*args, flush=True, **kwargs)


# ------------------------------------------------------------------ #
#  MAIN DEMO LOOP                                                      #
# ------------------------------------------------------------------ #

def run_demo():
    _print(f"\n{C.BOLD}{'=' * 64}")
    _print("  MULTIMODAL TONE DETECTOR  --  DEMO MODE")
    _print(f"{'=' * 64}{C.RESET}")
    _print(f"  {C.YELLOW}Microphone disabled -- using scripted transcripts{C.RESET}")
    _print(f"  Camera will open for live face emotion detection")
    _print(f"  Press {C.BOLD}q{C.RESET} in camera window or {C.BOLD}Ctrl+C{C.RESET} to stop\n")

    # Pre-load NLP models so the demo runs smoothly
    _print(f"  {C.GREY}Loading NLP models (first time may take ~30s)...{C.RESET}")
    nlp_pipeline.analyze_text("warmup")
    _print(f"  {C.GREEN}[OK] NLP models ready{C.RESET}")

    stop_event = threading.Event()

    # Start video thread (with preview window)
    video_q = queue.Queue()
    video_thread = threading.Thread(
        target=video_pipeline.run_video_loop,
        args=(video_q, stop_event, 0, True),
        daemon=True,
    )
    video_thread.start()

    # Give the camera a moment to initialise
    time.sleep(1.5)

    _print(f"\n  {C.GREEN}[OK] Camera active -- demo starting!{C.RESET}")
    _print(f"{'=' * 64}\n")

    latest_face = {"emotion": "neutral", "confidence": 0.0}
    script_idx = 0

    try:
        while not stop_event.is_set():
            # --- Update face emotion from video thread ---
            while not video_q.empty():
                try:
                    v = video_q.get_nowait()
                    latest_face["emotion"]    = v["emotion"]
                    latest_face["confidence"] = v["confidence"]
                except queue.Empty:
                    break

            # --- Get current demo sentence ---
            sentence, delay = DEMO_SCRIPT[script_idx % len(DEMO_SCRIPT)]
            script_idx += 1

            ts = time.strftime("%H:%M:%S")

            # --- Run through real NLP pipeline ---
            nlp_res = nlp_pipeline.analyze_text(sentence)

            # --- Fuse with live face emotion ---
            result = fusion_pipeline.classify_tone({
                "text":            sentence,
                "timestamp":       time.time(),
                "irony_label":     nlp_res["irony_label"],
                "irony_score":     nlp_res["irony_score"],
                "emotion_label":   nlp_res["emotion_label"],
                "emotion_score":   nlp_res["emotion_score"],
                "face_emotion":    latest_face["emotion"],
                "face_confidence": latest_face["confidence"],
            })

            # --- Pretty print ---
            tone = result["tone_label"]
            tone_col = TONE_COLOURS.get(tone, C.CYAN)

            _print(_sep())
            _print(f"  {C.GREY}[{ts}]{C.RESET}  {C.BOLD}\"{sentence}\"{C.RESET}")
            _print(f"  {C.GREY}Speech NLP :{C.RESET}  {nlp_res['emotion_label']:<10} "
                   f"({nlp_res['emotion_score']:.0%})  |  "
                   f"irony: {nlp_res['irony_label']} ({nlp_res['irony_score']:.0%})")
            _print(f"  {C.GREY}Face       :{C.RESET}  {latest_face['emotion']:<10} "
                   f"({latest_face['confidence']:.0%})")
            _print(f"  {C.GREY}{'.' * 50}{C.RESET}")
            _print(f"  {tone_col}{C.BOLD}TONE       :  {tone.upper()} "
                   f"({result['tone_confidence']:.0%}){C.RESET}")
            _print(f"  {C.GREY}Reasoning  :{C.RESET}  {result['reasoning']}")
            _print(_sep())
            _print()

            # Wait before next sentence, but check stop_event periodically
            for _ in range(int(delay * 10)):
                if stop_event.is_set():
                    break
                time.sleep(0.1)

    except KeyboardInterrupt:
        _print(f"\n  {C.YELLOW}Shutting down demo...{C.RESET}")
        stop_event.set()
        video_thread.join(timeout=3)
        _print(f"  {C.GREEN}Done.{C.RESET}\n")


if __name__ == "__main__":
    run_demo()
