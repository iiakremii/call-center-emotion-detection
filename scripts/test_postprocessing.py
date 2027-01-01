# test_postprocessing.py
# Runs TuniBert + post-processing rules and compares results

from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from post_processing import process_prediction
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

device = 0 if torch.cuda.is_available() else -1

label_map = {
    "LABEL_0": "Neutral",
    "LABEL_1": "Positive",
    "LABEL_2": "Negative"
}

print("Loading TuniBert...")
tokenizer = AutoTokenizer.from_pretrained("AhmedBou/TuniBert")
model = AutoModelForSequenceClassification.from_pretrained(
    "AhmedBou/TuniBert", weights_only=False
)
classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=device
)
print("Model loaded!\n")

# Test sentences with expected labels
test_cases = [
    # Neutral questions that were failing
    ("نحب نسأل على الفاتورة متاعي",       "Neutral"),
    ("كيفاش نبدل المودام القديم؟",         "Neutral"),
    ("وقتاش يجي التكنيسيان؟",             "Neutral"),
    ("قداش الدابيت متاع الاشتراك؟",        "Neutral"),
    ("كيفاش نعمل reset للمودام؟",          "Neutral"),
    ("شنوا الباكوات المتوفرة؟",            "Neutral"),
    # Negated positives that were failing
    ("ما عادش فما تقطيع في الكونكسيون",   "Positive"),
    ("الخط ولى stable برشا",              "Positive"),
    ("المودام الجديد يخدم خير من القديم", "Positive"),
    ("راضي على الخدمة توا",               "Positive"),
    # Clear negatives — should still work
    ("هذا تحقير مرة ثالثة نعيط",          "Negative"),
    ("الكونكسيون طايحة من الصباح",        "Negative"),
    # Clear positives — should still work
    ("شكرا على سرعة التفاعل متاعكم",      "Positive"),
    ("المشكل تحل في وقت قصير",            "Positive"),
]

before_correct = 0
after_correct = 0

print("=" * 70)
print(f"{'TEXT':<45} {'BEFORE':>10} {'AFTER':>10} {'EXPECTED':>10}")
print("=" * 70)

for text, expected in test_cases:
    # Get raw TuniBert prediction
    result = classifier(text)[0]
    raw_label = result['label']
    raw_score = result['score']
    raw_readable = label_map[raw_label]

    # Apply post-processing
    processed = process_prediction(text, raw_label, raw_score)

    before_ok = raw_readable == expected
    after_ok = processed['final_label'] == expected

    if before_ok: before_correct += 1
    if after_ok: after_correct += 1

    before_icon = "✅" if before_ok else "❌"
    after_icon = "✅" if after_ok else "❌"
    correction_note = f" ← rule: {processed['rule_applied']}" if processed['was_corrected'] else ""

    print(f"{text[:43]:<45} {before_icon} {raw_readable:<8} {after_icon} {processed['final_label']:<8} ({expected}){correction_note}")

print("=" * 70)
print(f"\nBefore post-processing: {before_correct}/{len(test_cases)} correct ({before_correct/len(test_cases)*100:.0f}%)")
print(f"After  post-processing: {after_correct}/{len(test_cases)} correct ({after_correct/len(test_cases)*100:.0f}%)")
print(f"Improvement: +{after_correct - before_correct} correct predictions")
