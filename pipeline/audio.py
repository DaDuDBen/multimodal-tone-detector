"""Audio processing module.

Handles audio extraction and transcription (e.g., Whisper).
"""
import time
import queue
import threading
import pyaudio
import numpy as np

# --- Module-Level Constants ---
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024
RECORD_SECONDS = 5
SILENCE_THRESHOLD = 0.01

# --- Module-Level State ---
# Queue to hold valid audio chunks. 
# Each item is a dict: {"audio": np.ndarray, "timestamp": float}
# maxsize=10 natively prevents memory blowups on massive continuous live streams.
audio_queue = queue.Queue(maxsize=10)

# Fallback stop event if an external one is not provided.
stop_event = threading.Event()

# Exported variables and functions
__all__ = ["audio_queue", "stop_event", "capture_audio", "SAMPLE_RATE", "RECORD_SECONDS"]


def capture_audio(external_stop_event: threading.Event = None):
    """
    Captures audio from the default microphone continuously in 5-second chunks.
    Valid chunks are placed into the module-level audio_queue.
    
    Args:
        external_stop_event (threading.Event, optional): Event to gracefully stop the capture thread.
    """
    # 1. Use the provided external stop event, or fallback to the module-level one
    active_stop_event = external_stop_event if external_stop_event is not None else stop_event

    # 2. Calculate the number of chunks needed to make up RECORD_SECONDS
    chunks_per_record = int(SAMPLE_RATE / CHUNK_SIZE * RECORD_SECONDS)

    # 3. Initialize PyAudio
    p = pyaudio.PyAudio()
    
    try:
        # Open the audio stream for recording
        stream = p.open(format=pyaudio.paInt16,
                        channels=CHANNELS,
                        rate=SAMPLE_RATE,
                        input=True,
                        frames_per_buffer=CHUNK_SIZE)
        
        print(f"[*] Started audio capture. Recording in {RECORD_SECONDS}s chunks...")
        
        # 4. Continuously capture until the stop event is toggled
        while not active_stop_event.is_set():
            frames = []
            start_timestamp = time.time()
            
            # Inner loop to collect exactly 5 seconds of audio chunks
            for _ in range(chunks_per_record):
                # Break early if a stop is requested during a recording chunk
                if active_stop_event.is_set():
                    break
                
                try:
                    # Read a chunk from the microphone 
                    # exception_on_overflow=False avoids crashes if reading is slightly delayed
                    data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    frames.append(data)
                except Exception as e:
                    print(f"[!] Audio read error: {e}")
                    break
            
            # Exit the outer loop gracefully if stopped midway
            if active_stop_event.is_set():
                break
                
            # If we didn't collect enough frames (e.g. an error occurred), skip processing
            if not frames:
                continue

            # 5. Convert raw bytes to a single byte string
            raw_bytes = b''.join(frames)
            
            # 6. Convert to numpy array of 16-bit integers
            # pyaudio.paInt16 directly corresponds to np.int16
            int16_np = np.frombuffer(raw_bytes, dtype=np.int16)
            
            # 7. Convert to float32 and normalize strictly to [-1.0, 1.0]
            audio_np = int16_np.astype(np.float32) / 32768.0
            
            # 8. Silence filter: IMPORTANT constraint from previous implementation
            # Whisper hallucinates on silence, so drop the chunk if the mean absolute amplitude is low
            if np.abs(audio_np).mean() < SILENCE_THRESHOLD:
                # Optionally debug print (commented out to reduce console spam)
                # print("[-] Dropped silent audio chunk.")
                continue
                
            # 9. Put the valid chunk into the module-level queue safely
            item = {
                "audio": audio_np,
                "timestamp": start_timestamp
            }
            try:
                audio_queue.put(item, block=False)
            except queue.Full:
                # Forcefully drop the oldest accumulated frame (tail drops) 
                # resolving massive pipeline lag locally
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    pass
                audio_queue.put(item)
            
    except Exception as e:
        print(f"[!] Critical error in audio capture: {e}")
    finally:
        # 10. Cleanup PyAudio resources safely
        print("[*] Stopping audio capture...")
        if 'stream' in locals() and stream.is_active():
            stream.stop_stream()
            stream.close()
        p.terminate()

if __name__ == "__main__":
    import whisper
    
    # Simple test script to verify Whisper transcription loop
    print("[*] Loading Whisper model (base)...")
    model = whisper.load_model("base")
    
    # Start the capture function in a background thread
    capture_thread = threading.Thread(target=capture_audio, daemon=True)
    capture_thread.start()
    
    try:
        print("[*] Listening for audio chunks... (Press Ctrl+C to stop)")
        while True:
            # Block until a new valid audio chunk is available
            item = audio_queue.get()
            audio_data = item["audio"]
            timestamp = item["timestamp"]
            
            time_str = time.strftime('%H:%M:%S', time.localtime(timestamp))
            print(f"\n[{time_str}] Processing {RECORD_SECONDS}s chunk...")
            
            # Whisper can take a float32 numpy array directly at 16000Hz.
            # We use fp16=False for better cross-platform compatibility without a GPU.
            result = model.transcribe(audio_data, fp16=False)
            
            text = result.get("text", "").strip()
            if text:
                print(f"Transcript: {text}")
            else:
                print("Transcript: [No meaningful text detected]")
                
    except KeyboardInterrupt:
        print("\n[*] Keyboard interrupt received...")
        # Signal the capture thread to stop and wait for it
        stop_event.set()
        capture_thread.join()
        print("[*] Exited gracefully.")
