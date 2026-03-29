"""Streamlit dashboard for the Multimodal Tone Detector.

Architecture notes
------------------
- Background threads push data into module-level queues (never touch
  st.session_state).
- The main Streamlit thread drains those queues into session_state and
  renders the UI.
- Whisper is loaded lazily on first Start click (cached with
  @st.cache_resource so it only loads once even across reruns).
- The page auto-refreshes via st.rerun() gated behind a 0.8 s sleep,
  but ONLY while live_running is True. When stopped the page is static
  and responsive.
"""
import os
import time
import queue
import threading
import tempfile
import warnings

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import whisper
import ffmpeg

warnings.filterwarnings(
    "ignore", category=UserWarning, module="google.protobuf"
)

from pipeline import audio as audio_pipeline
from pipeline import video as video_pipeline
from pipeline import nlp  as nlp_pipeline
from pipeline import fusion as fusion_pipeline
from pipeline import sync  as sync_pipeline

# ================================================================== #
#  MODULE-LEVEL THREAD-SAFE OBJECTS                                   #
# ================================================================== #
_transcript_q: queue.Queue = queue.Queue()
_emotion_q:    queue.Queue = queue.Queue()
_video_q:      queue.Queue = queue.Queue()

_face_lock = threading.Lock()
_face_snap = {"emotion": "neutral", "confidence": 0.0}

# ================================================================== #
#  WORKER THREADS                                                     #
# ================================================================== #

def _transcription_worker(stop_ev, model):
    """Pulls audio chunks, transcribes, runs NLP + fusion, pushes result."""
    while not stop_ev.is_set():
        try:
            item = audio_pipeline.audio_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        text = model.transcribe(item["audio"], fp16=False).get("text", "").strip()
        if not text:
            continue

        nlp_res = nlp_pipeline.analyze_text(text)

        with _face_lock:
            face_emo  = _face_snap["emotion"]
            face_conf = _face_snap["confidence"]

        fused = fusion_pipeline.classify_tone({
            "text": text,
            "timestamp": item["timestamp"],
            "irony_label":   nlp_res["irony_label"],
            "irony_score":   nlp_res["irony_score"],
            "emotion_label": nlp_res["emotion_label"],
            "emotion_score": nlp_res["emotion_score"],
            "face_emotion":     face_emo,
            "face_confidence":  face_conf,
        })
        _transcript_q.put(fused)


def _video_consumer(stop_ev):
    """Keeps _face_snap up-to-date and forwards emotion items for the UI."""
    while not stop_ev.is_set():
        try:
            item = _video_q.get(timeout=0.5)
        except queue.Empty:
            continue
        with _face_lock:
            _face_snap["emotion"]    = item["emotion"]
            _face_snap["confidence"] = item["confidence"]
        _emotion_q.put(item)


# ================================================================== #
#  STREAMLIT HELPERS                                                  #
# ================================================================== #

@st.cache_resource(show_spinner="Loading Whisper model (first time only) …")
def _get_whisper():
    return whisper.load_model("base")


def _flush_queues():
    """Clear all module-level queues."""
    for q in (_transcript_q, _emotion_q, _video_q,
              video_pipeline.frame_queue, audio_pipeline.audio_queue):
        with q.mutex:
            q.queue.clear()


def _drain_into_state():
    """Move items from module queues → session_state (main thread only)."""
    # Camera frame
    while not video_pipeline.frame_queue.empty():
        try:
            st.session_state.frame = video_pipeline.frame_queue.get_nowait()
        except queue.Empty:
            break

    # Emotion updates
    while not _emotion_q.empty():
        try:
            e = _emotion_q.get_nowait()
            st.session_state.face_emo = e["emotion"]
            st.session_state.face_conf = e["confidence"]
        except queue.Empty:
            break

    # Transcript + tone updates
    while not _transcript_q.empty():
        try:
            t = _transcript_q.get_nowait()
            st.session_state.transcript = t["text"]
            st.session_state.tone       = t["tone_label"]
            st.session_state.tone_conf  = t["tone_confidence"]

            st.session_state.history.append({
                "Time":       time.strftime("%H:%M:%S", time.localtime(t["timestamp"])),
                "Transcript": t["text"],
                "Face":       t["face_emotion"].capitalize(),
                "Tone":       t["tone_label"],
                "Confidence": f"{t['tone_confidence']:.0%}",
            })
        except queue.Empty:
            break


# ================================================================== #
#  START / STOP                                                       #
# ================================================================== #

def _start():
    if st.session_state.get("running"):
        return
    _flush_queues()

    model = _get_whisper()
    ev = threading.Event()
    st.session_state.stop_ev = ev

    threads = []
    for target, args in [
        (audio_pipeline.capture_audio, (ev,)),
        (_transcription_worker,        (ev, model)),
        (video_pipeline.run_video_loop, (_video_q, ev, 0, False)),
        (_video_consumer,              (ev,)),
    ]:
        t = threading.Thread(target=target, args=args, daemon=True)
        t.start()
        threads.append(t)

    st.session_state.threads = threads
    st.session_state.running = True


def _stop():
    ev = st.session_state.get("stop_ev")
    if ev:
        ev.set()
    for t in st.session_state.get("threads", []):
        t.join(timeout=2)
    st.session_state.threads = []
    st.session_state.running = False


# ================================================================== #
#  FILE-MODE PROCESSOR                                                #
# ================================================================== #

def _process_file(uploaded):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
        f.write(uploaded.read())
        vid_path = f.name
    wav_path = vid_path + ".wav"

    try:
        with st.spinner("Extracting audio …"):
            (ffmpeg.input(vid_path)
             .output(wav_path, acodec="pcm_s16le", ac=1, ar="16k")
             .overwrite_output()
             .run(capture_stdout=True, capture_stderr=True))
    except ffmpeg.Error as e:
        st.error(f"FFmpeg error: {e.stderr.decode()}")
        os.unlink(vid_path)
        return

    # Video sampling
    import mediapipe as mp_lib
    mp_fm = mp_lib.solutions.face_mesh
    vid_results = []
    with st.spinner("Analysing faces (1 FPS) …"):
        cap = cv2.VideoCapture(vid_path)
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
                        vid_results.append({"emotion": em, "confidence": co,
                                            "timestamp": idx / fps})
                idx += 1
        cap.release()

    # Audio + NLP
    aud_results = []
    with st.spinner("Transcribing + NLP …"):
        model = _get_whisper()
        wr = model.transcribe(wav_path, fp16=False)
        for seg in wr["segments"]:
            txt = seg["text"].strip()
            if txt:
                nr = nlp_pipeline.analyze_text(txt)
                aud_results.append({
                    "timestamp": seg["start"], "text": txt,
                    "irony_label": nr["irony_label"],
                    "irony_score": nr["irony_score"],
                    "emotion_label": nr["emotion_label"],
                    "emotion_score": nr["emotion_score"],
                })

    merged = sync_pipeline.sync_segments(aud_results, vid_results)
    rows = []
    for m in merged:
        f = fusion_pipeline.classify_tone(m)
        rows.append({
            "Time":       f"{f['timestamp']:.1f}s",
            "Transcript": f["text"],
            "Face":       f["face_emotion"].capitalize(),
            "Tone":       f["tone_label"],
            "Confidence": f"{f['tone_confidence']:.0%}",
        })

    st.success("Analysis complete!")
    st.dataframe(pd.DataFrame(rows), width="stretch", height=400)

    os.unlink(vid_path)
    if os.path.exists(wav_path):
        os.unlink(wav_path)


# ================================================================== #
#  COLOUR PALETTE                                                     #
# ================================================================== #

PALETTE = {
    "Sarcastic":         ("#E74C3C", "🔥"),
    "Sincere / Positive":("#2ECC71", "💚"),
    "Joking / Playful":  ("#F39C12", "😄"),
    "Neutral / Sincere": ("#3498DB", "💬"),
}


# ================================================================== #
#  PAGE LAYOUT                                                        #
# ================================================================== #

st.set_page_config(
    page_title="Tone Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- CSS ----
st.markdown("""
<style>
  .stApp { background: linear-gradient(135deg, #fdfcfb 0%, #e2d1c3 100%); }
  section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #fff 0%, #f5f0eb 100%);
  }
  h1 { color: #2C3E50 !important; }
  .metric-card {
      background: #fff;
      border-radius: 14px;
      padding: 22px 26px;
      box-shadow: 0 2px 12px rgba(0,0,0,0.06);
      margin-bottom: 12px;
  }
  .metric-label { font-size: 13px; color: #999; text-transform: uppercase; }
  .metric-value { font-size: 28px; font-weight: 700; margin: 4px 0 0; }
  .bar-bg { height: 8px; background: #eee; border-radius: 4px; margin-top: 10px; }
  .bar-fg { height: 100%; border-radius: 4px; transition: width .4s ease; }
</style>
""", unsafe_allow_html=True)

# ---- Init session state ----
for key, default in {
    "running": False,
    "stop_ev": None,
    "threads": [],
    "frame": None,
    "face_emo": "neutral",
    "face_conf": 0.0,
    "transcript": "Waiting for speech …",
    "tone": "Neutral / Sincere",
    "tone_conf": 0.0,
    "history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---- Header ----
st.title("🎭 Multimodal Tone Detector")
st.caption("Real-time speech + face analysis → conversational tone")

# ---- Sidebar ----
st.sidebar.header("Input Mode")
mode = st.sidebar.radio("Choose:", ["Live", "Upload Video"])

# ============================================================ #
#  LIVE MODE                                                    #
# ============================================================ #
if mode == "Live":

    # Drain queues into state FIRST, before rendering anything
    if st.session_state.running:
        _drain_into_state()

    # ---- Controls ----
    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        st.button("▶  Start", on_click=_start,
                  disabled=st.session_state.running, width="stretch")
    with c2:
        st.button("⏹  Stop", on_click=_stop,
                  disabled=not st.session_state.running, width="stretch")
    with c3:
        if st.session_state.running:
            st.success("🟢  Monitoring …", icon="⚡")
        else:
            st.info("Press Start to begin", icon="💤")

    st.divider()

    # ---- Main grid ----
    cam_col, info_col = st.columns([1.4, 1])

    with cam_col:
        if st.session_state.frame is not None and st.session_state.running:
            st.image(st.session_state.frame, channels="RGB", width="stretch")
        else:
            st.markdown(
                '<div style="height:320px; background:#f0ece6; '
                'border-radius:14px; display:flex; align-items:center; '
                'justify-content:center; color:#aaa; font-size:18px;">'
                '📷 Camera feed will appear here</div>',
                unsafe_allow_html=True,
            )

        # Face emotion pill
        fe = st.session_state.face_emo.upper()
        st.markdown(
            f'<div class="metric-card">'
            f'<span class="metric-label">Face Emotion</span>'
            f'<p class="metric-value">{fe}</p></div>',
            unsafe_allow_html=True,
        )

    with info_col:
        # Tone card
        tone = st.session_state.tone
        conf = st.session_state.tone_conf
        colour, icon = PALETTE.get(tone, ("#999", "❓"))

        st.markdown(f"""
        <div class="metric-card" style="border-left: 6px solid {colour};">
          <span class="metric-label">{icon} Detected Tone</span>
          <p class="metric-value" style="color:{colour};">{tone}</p>
          <div class="bar-bg">
            <div class="bar-fg" style="width:{conf*100:.0f}%; background:{colour};"></div>
          </div>
          <p style="text-align:right; font-size:12px; color:#bbb; margin-top:4px;">
            {conf*100:.0f}%
          </p>
        </div>
        """, unsafe_allow_html=True)

        # Transcript card
        st.markdown(f"""
        <div class="metric-card">
          <span class="metric-label">💬 Latest Transcript</span>
          <p style="font-size:16px; margin-top:8px; color:#444;">
            {st.session_state.transcript}
          </p>
        </div>
        """, unsafe_allow_html=True)

    # ---- History table ----
    st.divider()
    st.subheader("Timeline")
    if st.session_state.history:
        st.dataframe(
            pd.DataFrame(st.session_state.history),
            width="stretch",
            height=260,
        )
    else:
        st.caption("No entries yet — speak into your microphone.")

    # ---- Auto-refresh while running ----
    if st.session_state.running:
        time.sleep(0.8)
        st.rerun()

# ============================================================ #
#  FILE MODE                                                    #
# ============================================================ #
else:
    st.subheader("Upload & Analyse")
    up = st.file_uploader("Drop a video file", type=["mp4", "mov", "avi"])
    if up and st.button("Analyse", type="primary"):
        _process_file(up)
