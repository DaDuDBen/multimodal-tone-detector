"""Multimodal fusion module.

Combines NLP text analysis and facial emotion into a final tone label,
and produces a human-readable `reasoning` string that explains the
speech-to-face correlation — the core of sarcasm detection.
"""

__all__ = ["classify_tone"]

POSITIVE_NLP  = {"joy", "surprise"}
NEGATIVE_NLP  = {"anger", "disgust", "fear", "sadness"}
NEGATIVE_FACE = {"angry", "sad", "fear", "disgust"}
POSITIVE_FACE = {"happy", "surprise"}


def classify_tone(segment: dict) -> dict:
    """
    Fuses NLP and face-emotion signals into a tone classification.

    Returns the original segment dict extended with:
      - tone_label      (str)   e.g. "Sarcastic"
      - tone_confidence (float) 0-1
      - reasoning       (str)   human-readable explanation
    """
    out = dict(segment)

    irony_label  = out.get("irony_label",  "non_irony")
    irony_score  = out.get("irony_score",  0.0)
    emotion_label = out.get("emotion_label", "neutral")
    emotion_score = out.get("emotion_score", 0.0)
    face_emotion  = out.get("face_emotion",  "unknown")
    face_conf     = out.get("face_confidence", 0.0)

    avg = lambda a, b: (a + b) / 2.0

    tone   = "Neutral / Sincere"
    conf   = 0.60
    reason = ""

    # ----- Rules (first match wins) -----

    # Rule 1: Strong textual irony + negative face = confirmed sarcasm
    if irony_label == "irony" and irony_score > 0.7 and face_emotion in NEGATIVE_FACE:
        tone   = "Sarcastic"
        conf   = avg(irony_score, face_conf)
        reason = (f"Text flagged as ironic ({irony_score:.0%}) and face shows "
                  f"'{face_emotion}' ({face_conf:.0%}) -- speech and expression "
                  f"both confirm sarcasm")

    # Rule 2: Strong textual irony + positive face = sarcastic contrast
    elif irony_label == "irony" and irony_score > 0.7 and face_emotion in POSITIVE_FACE:
        tone   = "Sarcastic"
        conf   = avg(irony_score, face_conf) * 0.95
        reason = (f"Text flagged as ironic ({irony_score:.0%}) but face is "
                  f"'{face_emotion}' ({face_conf:.0%}) -- smiling while being "
                  f"sarcastic (classic deadpan)")

    # Rule 3: Moderate textual irony without strong face signal
    elif irony_label == "irony" and irony_score > 0.6:
        tone   = "Sarcastic"
        conf   = irony_score * 0.85
        reason = (f"Text flagged as ironic ({irony_score:.0%}), face is "
                  f"'{face_emotion}' -- sarcasm detected primarily from speech")

    # Rule 4: Text is positive but face is negative = hidden sarcasm
    elif emotion_label in POSITIVE_NLP and face_emotion in NEGATIVE_FACE and face_conf > 0.5:
        tone   = "Sarcastic"
        conf   = avg(emotion_score, face_conf) * 0.90
        reason = (f"Speech sentiment is '{emotion_label}' ({emotion_score:.0%}) "
                  f"but face shows '{face_emotion}' ({face_conf:.0%}) -- "
                  f"saying something positive while looking negative suggests sarcasm")

    # Rule 5: Text is negative but face is positive = possible sarcasm
    elif emotion_label in NEGATIVE_NLP and face_emotion in POSITIVE_FACE and face_conf > 0.5:
        tone   = "Sarcastic"
        conf   = avg(emotion_score, face_conf) * 0.85
        reason = (f"Speech sentiment is '{emotion_label}' ({emotion_score:.0%}) "
                  f"but face shows '{face_emotion}' ({face_conf:.0%}) -- "
                  f"negative words with a smile suggests sarcasm or joking")

    # Rule 6: Neutral text + positive face = playful
    elif face_emotion in POSITIVE_FACE and emotion_label == "neutral":
        tone   = "Joking / Playful"
        conf   = (0.7 * face_conf) + (0.3 * emotion_score)
        reason = (f"Speech is neutral but face is '{face_emotion}' ({face_conf:.0%}) "
                  f"-- likely joking or being playful")

    # Rule 7: Both modalities agree on positive = sincere
    elif emotion_label in POSITIVE_NLP and face_emotion in POSITIVE_FACE:
        tone   = "Sincere / Positive"
        conf   = avg(emotion_score, face_conf)
        reason = (f"Speech sentiment '{emotion_label}' ({emotion_score:.0%}) "
                  f"matches '{face_emotion}' face ({face_conf:.0%}) -- "
                  f"genuinely positive")

    # Rule 8: Both modalities agree on negative = sincere negative
    elif emotion_label in NEGATIVE_NLP and face_emotion in NEGATIVE_FACE:
        tone   = "Sincere / Negative"
        conf   = avg(emotion_score, face_conf)
        reason = (f"Speech sentiment '{emotion_label}' ({emotion_score:.0%}) "
                  f"matches '{face_emotion}' face ({face_conf:.0%}) -- "
                  f"genuinely negative, no sarcasm detected")

    # Rule 9: Default
    else:
        tone   = "Neutral / Sincere"
        conf   = 0.60
        reason = (f"Speech is '{emotion_label}' ({emotion_score:.0%}), "
                  f"face is '{face_emotion}' ({face_conf:.0%}) -- "
                  f"no strong mismatch between speech and expression")

    out["tone_label"]      = tone
    out["tone_confidence"] = round(conf, 2)
    out["reasoning"]       = reason
    return out


# ---- self-test ----
if __name__ == "__main__":
    cases = [
        {"name": "Irony + angry face",
         "irony_label": "irony", "irony_score": 0.85,
         "emotion_label": "joy", "emotion_score": 0.9,
         "face_emotion": "angry", "face_confidence": 0.7,
         "text": "Oh great, another Monday", "timestamp": 0},

        {"name": "Positive text + disgusted face",
         "irony_label": "non_irony", "irony_score": 0.3,
         "emotion_label": "joy", "emotion_score": 0.88,
         "face_emotion": "sad", "face_confidence": 0.65,
         "text": "I love this so much", "timestamp": 5},

        {"name": "Genuinely happy",
         "irony_label": "non_irony", "irony_score": 0.1,
         "emotion_label": "joy", "emotion_score": 0.95,
         "face_emotion": "happy", "face_confidence": 0.82,
         "text": "This is wonderful!", "timestamp": 10},

        {"name": "Neutral baseline",
         "irony_label": "non_irony", "irony_score": 0.2,
         "emotion_label": "neutral", "emotion_score": 0.7,
         "face_emotion": "neutral", "face_confidence": 0.65,
         "text": "The meeting starts at three", "timestamp": 15},
    ]

    for c in cases:
        name = c.pop("name")
        r = classify_tone(c)
        print(f"\n[{name}]")
        print(f"  Tone:   {r['tone_label']} ({r['tone_confidence']:.0%})")
        print(f"  Why:    {r['reasoning']}")
