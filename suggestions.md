# System Roadmap and Suggestions

## Completed

- [x] Unbounded queue fix (maxsize=10, drops oldest on full)
- [x] NLP lazy loading (models load on first use, not import)
- [x] Sync window alignment ([audio_time, audio_time + 5.0])
- [x] Single-modality failure penalty (weighted average in fusion)
- [x] 3D Euclidean distances in MediaPipe (immune to head tilt)
- [x] File mode uses MediaPipe (not Haar Cascades)
- [x] Angry detection via brow-pinch + brow-lowering geometry
- [x] Improved sad detection via mouth-corner droop measurement
- [x] Sarcasm reasoning output (fusion explains speech-to-face correlation)
- [x] Enriched CLI output (plain text, hidden logs, readable analysis)
- [x] Dashboard removed from active use (folder kept for later)

## Open Items

### 1. Audio chunk boundary word-cutting
Audio is sliced into hard 5-second walls. Words spoken across the boundary get split and Whisper struggles with partial words.
*Fix:* Use a sliding window with 0.5s overlap, or integrate voice activity detection (webrtcvad) to chunk on natural pauses.

### 2. Silence threshold is hardcoded
`SILENCE_THRESHOLD = 0.01` works for some microphones but may be too sensitive or too aggressive on others.
*Fix:* Dynamically calculate a baseline from the first 2 seconds of ambient room noise, or make it configurable via a `--silence` CLI flag.

### 3. Sequential NLP inference
The two RoBERTa models (irony + emotion) run one after the other. On CPU this can take longer than 5 seconds per chunk, causing pipeline lag.
*Fix:* Run them concurrently with `concurrent.futures.ThreadPoolExecutor`.

### 4. O(N^2) sync complexity
`sync_segments` does a nested loop over all audio and video results. Fine for short recordings but degrades on long sessions.
*Fix:* Sort both lists by timestamp and use a two-pointer sweep for O(N+M).

### 5. Angry detection may be too strict
The brow_pinch_ratio threshold (< 0.15) requires a very pronounced frown. Some people have naturally closer-set brows.
*Fix:* Calibrate against a 3-second "resting face" baseline at startup to compute per-user thresholds.

### 6. Fusion rules are hardcoded
Boolean thresholds (score > 0.7, etc.) can miss edge cases. A score of 0.69 produces completely different output than 0.71.
*Fix:* Train a lightweight classifier (Random Forest or small MLP) on labelled examples to learn soft decision boundaries.
