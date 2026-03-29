"""NLP processing module.

Handles text analysis and tone detection from transcripts.
"""
import time
from transformers import pipeline

# Note: We initialize these as None to enable "lazy loading".
# This prevents the dashboard from hanging completely on startup imports.
irony_classifier = None
emotion_classifier = None

# Exported module interfaces
__all__ = ["analyze_text"]


def analyze_text(text: str) -> dict:
    """
    Analyzes a text string for irony and emotion using HuggingFace models.
    
    Args:
        text (str): The transcript string (e.g., from Whisper).
        
    Returns:
        dict: A dictionary containing irony and emotion labels with confidence scores.
    """
    global irony_classifier, emotion_classifier
    
    # 0. Lazy Load models on the very first function invocation
    if irony_classifier is None:
        print("[*] Lazy Loading cardiffnlp/twitter-roberta-base-irony...")
        irony_classifier = pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-irony")
        
    if emotion_classifier is None:
        print("[*] Lazy Loading j-hartmann/emotion-english-distilroberta-base...")
        emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")

    # 1. Handle empty or None input gracefully with neutral defaults
    if not text or not str(text).strip():
        return {
            "irony_label": "non_irony",
            "irony_score": 1.0,
            "emotion_label": "neutral",
            "emotion_score": 1.0
        }
    
    # 2. Clean up whitespace
    clean_text = str(text).strip()
    
    # 3. Run the Emotion classifier
    # pipeline returns a list of dicts: e.g. [{'label': 'joy', 'score': 0.99}]
    emotion_result = emotion_classifier(clean_text)[0]
    raw_emotion_label = emotion_result['label'].lower()
    emotion_score = float(emotion_result['score'])
    
    # 4. Run the Irony classifier
    irony_result = irony_classifier(clean_text)[0]
    raw_irony_label = irony_result['label'].lower()
    raw_irony_score = float(irony_result['score'])
    
    # 5. Normalize irony labels
    # The RoBERTa model may output "LABEL_1", "irony", "sarcasm", or "ironic" depending on HuggingFace caching.
    irony_synonyms = ["label_1", "irony", "sarcasm", "ironic"]
    
    if raw_irony_label in irony_synonyms:
        final_irony_label = "irony"
        final_irony_score = raw_irony_score
    else:
        # e.g., "LABEL_0" or "non_irony"
        final_irony_label = "non_irony"
        final_irony_score = raw_irony_score

    # 6. Return the structured dictionary
    return {
        "irony_label": final_irony_label,
        "irony_score": final_irony_score,
        "emotion_label": raw_emotion_label,
        "emotion_score": emotion_score
    }


if __name__ == "__main__":
    # 7. Standalone diagnostic test
    print("\n[*] Running standalone NLP tests...")
    
    test_sentences = [
        "I am so incredibly happy that my code crashed in production.", # Sarcastic/Ironic
        "I really love spending time with my family on the weekends.",  # Sincere
        "The package was delivered at 3:00 PM."                         # Neutral
    ]
    
    for sentence in test_sentences:
        print(f"\nText: '{sentence}'")
        
        start_time = time.time()
        result = analyze_text(sentence)
        latency = time.time() - start_time
        
        print(f"  -> Emotion: {result['emotion_label']:<10} ({result['emotion_score']:.2f})")
        print(f"  -> Irony:   {result['irony_label']:<10} ({result['irony_score']:.2f})")
        print(f"  -> Latency: {latency:.2f}s")
        
    print("\n[*] NLP test complete.")
