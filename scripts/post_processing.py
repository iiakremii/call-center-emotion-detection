# post_processing.py
# This is a rule-based correction layer that runs AFTER TuniBert
# It fixes the known weaknesses we discovered in our tests

# ── WHAT THIS FILE DOES ──
# TuniBert gives us: Positive / Negative / Neutral
# But it fails on:
#   1. Neutral questions → it calls them Negative
#   2. Negated positives → "no more cuts" called Negative
#   3. Low confidence predictions → we should flag these
# This file catches and corrects those cases

import re

# ── RULE SET 1: QUESTION WORDS ──
# If the sentence contains these words, it's almost certainly a neutral question
# These are Tunisian Arabic question words
QUESTION_WORDS = [
    "كيفاش", "قداش", "وقتاش", "شنوا", "شكون", "وين", "علاش",
    "هل", "إذا", "واش", "امتى", "كيف", "ما هو", "شو",
    "نحب نسأل", "نحب نعرف", "نحب نفهم", "نحب نعرف",
    "بغيت نسأل", "بغيت نعرف"
]
# ── RULE SET 2: NEGATED POSITIVES ──
# These patterns mean something IMPROVED or is NO LONGER a problem
# Example: "ما عادش فما تقطيع" = "no more cuts" = Positive
NEGATED_POSITIVE_PATTERNS = [
    "ما عادش",
    "مازاد ما",
    "ما بقاش",
    "تحسن",
    "ولى باهي",
    "ولى stable",
    "ولى قوي",
    "ولى سريع",
    "رجع يخدم",
    "تصلح",
    "انحل",
    "تحل",
    "صلح",
]


# ── RULE SET 3: POSITIVE WORDS THAT CONFUSE THE MODEL ──
# When these appear with negation markers, flip to positive
POSITIVE_INDICATORS = [
    "stable", "سريع", "قوي", "باهي", "ممتاز",
    "راضي", "خير", "مستقر", "يخدم", "تحل", "صلح",
    "خدمة ممتازة", "في وقت قصير"
]

# ── CONFIDENCE THRESHOLD ──
# If model confidence is below this, we don't fully trust the label
CONFIDENCE_THRESHOLD = 0.70


def apply_rules(text, predicted_label, confidence):
    """
    Takes TuniBert's output and applies correction rules.
    
    Returns:
        final_label: corrected label
        final_confidence: adjusted confidence
        rule_applied: which rule fired (for logging/debugging)
    """
    
    text_lower = text  # Arabic doesn't have lowercase but keep for consistency
    rule_applied = "none"
    
    # ── RULE 1: Question word detection → force Neutral ──
    for qword in QUESTION_WORDS:
        if qword in text:
            if predicted_label == "Negative" and confidence > 0.70:
                # High confidence Negative on a question = likely wrong
                return "Neutral", 0.80, f"rule1_question_word({qword})"
            elif predicted_label == "Negative" and confidence <= 0.70:
                # Low confidence too = definitely neutral question
                return "Neutral", 0.85, f"rule1_question_word({qword})"
    
    # ── RULE 2: Negated positive patterns → flip to Positive ──
    for pattern in NEGATED_POSITIVE_PATTERNS:
        if pattern in text:
            if predicted_label == "Negative":
                return "Positive", 0.75, f"rule2_negated_positive({pattern})"
    
    # ── RULE 3: Low confidence → check for positive indicators ──
    if confidence < CONFIDENCE_THRESHOLD:
        for word in POSITIVE_INDICATORS:
            if word in text:
                return "Positive", 0.72, "rule3_positive_indicator"
        return "Uncertain", confidence, "rule3_low_confidence"

    # ── NO RULE FIRED: Trust TuniBert's output ──
    return predicted_label, confidence, "none"

def process_prediction(text, raw_label, raw_score):
    """
    Main function — call this for every TuniBert prediction.
    
    Input:
        text: the Arabic sentence
        raw_label: TuniBert output e.g. "LABEL_2"
        raw_score: TuniBert confidence e.g. 0.973
    
    Output:
        dict with all information about the prediction
    """
    
    # Map raw labels to human readable
    label_map = {
        "LABEL_0": "Neutral",
        "LABEL_1": "Positive",
        "LABEL_2": "Negative"
    }
    
    predicted_label = label_map.get(raw_label, raw_label)
    
    # Apply correction rules
    final_label, final_confidence, rule_applied = apply_rules(
        text, predicted_label, raw_score
    )
    
    return {
        "text": text,
        "raw_label": predicted_label,
        "raw_confidence": round(raw_score * 100, 1),
        "final_label": final_label,
        "final_confidence": round(final_confidence * 100, 1),
        "rule_applied": rule_applied,
        "was_corrected": predicted_label != final_label
    }