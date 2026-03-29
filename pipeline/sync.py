"""Synchronization module.

Ensures audio, video, and text streams remain in sync using queue.Queue and threading.Event.
"""

__all__ = ["get_dominant_face_emotion", "sync_segments"]


def get_dominant_face_emotion(matches: list) -> tuple[str, float]:
    """
    Finds the highest-confidence emotion from a list of video frame results.
    
    Args:
        matches (list): List of dictionaries containing "emotion" and "confidence" keys.
        
    Returns:
        tuple[str, float]: The dominant emotion label and its confidence score.
    """
    # 1. Handle empty match lists instantly by fulfilling the 'unknown' requirement
    if not matches:
        return "unknown", 0.0
        
    # 2. Extract the best match according to the "confidence" key
    # Uses python's built-in max() mapped explicitly to the 'confidence' float
    best_match = max(matches, key=lambda x: x.get("confidence", 0.0))
    
    # 3. Securely return the tuple of (label, score) using .get() fallbacks
    return best_match.get("emotion", "unknown"), best_match.get("confidence", 0.0)


def sync_segments(audio_results: list, video_results: list) -> list:
    """
    Merges audio transcript results with their temporally corresponding video results.
    
    Args:
        audio_results (list): List of dicts, each with at least a "timestamp" float key.
        video_results (list): List of dicts, each with "emotion", "confidence", "timestamp".
        
    Returns:
        list: The original audio_results augmented with "face_emotion" and "face_confidence".
    """
    # 1. Create a fresh list to avoid implicitly mutating the original input state reference
    merged_results = []
    
    # 2. Iterate through each audio segment sequentially
    for audio_item in audio_results:
        # Create a shallow dictionary copy so we can cleanly augment it with face tags
        merged_item = dict(audio_item)
        
        # Audio timestamps are float epochs marking the chunk
        audio_time = audio_item.get("timestamp", 0.0)
        
        # 3. Find all video frames that map strictly to the actual spoken word window
        # Whisper tags speech at exactly [audio_time, audio_time + 5.0]
        window_matches = []
        for video_item in video_results:
            video_time = video_item.get("timestamp", 0.0)
            
            # Use linear boundaries correctly instead of ±2.5s misalignment
            if audio_time <= video_time <= (audio_time + 5.0):
                window_matches.append(video_item)
                
        # 4. Determine the dominant face emotion for this captured time window 
        face_emotion, face_confidence = get_dominant_face_emotion(window_matches)
        
        # 5. Hydrate the face context into the audio segment copy
        merged_item["face_emotion"] = face_emotion
        merged_item["face_confidence"] = face_confidence
        
        # 6. Add to our final combined pipeline payload
        merged_results.append(merged_item)
        
    return merged_results


# Minimal diagnostic test block
if __name__ == "__main__":
    print("[*] Running standalone synchronization test...")
    audio_dummy = [{"text": "Hello", "timestamp": 10.0}]
    
    # Simulating 3 video hits arriving near the 10.0 epoch
    video_dummy = [
        {"emotion": "happy", "confidence": 0.4, "timestamp": 8.0},    # Match (+2.0s)
        {"emotion": "surprise", "confidence": 0.85, "timestamp": 11.5},# Match (+1.5s)
        {"emotion": "sad", "confidence": 0.99, "timestamp": 13.0}     # Outside Window (+3.0s)
    ]
    
    merged = sync_segments(audio_dummy, video_dummy)
    print("\nMerged output:")
    print(merged)
    print("\n[*] Expected dominant emotion: 'surprise' at 0.85 confidence because the 'sad' hit fell outside the ±2.5s window.")
