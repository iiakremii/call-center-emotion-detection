import json
import glob

files = glob.glob('data/ground_truth/annotations.json')
if not files:
    print("No annotations file found")
else:
    with open(files[0], encoding='utf-8') as f:
        ann = json.load(f)
    
    labels = [v['label'] for v in ann.values()]
    real   = [l for l in labels if l != 'SKIP']
    
    print(f"Total annotated: {len(labels)}")
    print(f"Skipped:         {labels.count('SKIP')}")
    print(f"Usable:          {len(real)}")
    print(f"  Negative:      {real.count('Negative')}")
    print(f"  Positive:      {real.count('Positive')}")
    print(f"  Neutral:       {real.count('Neutral')}")
    print()
    if len(real) < 50:
        print("⚠️  Too few usable labels for fine-tuning (need at least 150)")
        print("   Recommendation: Path B or Path C")
    elif len(real) < 150:
        print(f"⚠️  Need {150 - len(real)} more usable labels for fine-tuning")
    else:
        print("✅ Enough labels for fine-tuning!")
