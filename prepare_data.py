"""
prepare_data.py — Download and prepare a real Q&A dataset for fine-tuning.

Source: `databricks/databricks-dolly-15k` from HuggingFace Hub
  - A real, open-source instruction-following dataset (15k samples)
  - We filter to Q&A and open-ended tasks

Output:
  data/train.jsonl  — 90% split
  data/test.jsonl   — 10% split
"""

import os
import json
import random
from datasets import load_dataset

SEED        = 42
DATA_DIR    = "data"
TRAIN_RATIO = 0.9
MAX_SAMPLES = 5000   # Increase for better quality; reduce for faster testing

random.seed(SEED)
os.makedirs(DATA_DIR, exist_ok=True)


def clean(text: str) -> str:
    """Basic text normalization."""
    return text.strip().replace("\n", " ").replace("  ", " ")


def prepare():
    print("📥 Downloading Dolly-15k from HuggingFace …")

    # Load the real dataset
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")

    # Filter to categories that resemble open-domain chatbot Q&A
    valid_categories = {
        "open_qa",
        "general_qa",
        "brainstorming",
        "classification",
        "summarization",
    }

    samples = []
    for item in ds:
        if item["category"] not in valid_categories:
            continue
        prompt   = clean(item["instruction"])
        response = clean(item["response"])
        # Skip very short or very long samples
        if len(prompt) < 10 or len(response) < 20:
            continue
        if len(response) > 800:
            continue
        samples.append({"prompt": prompt, "response": response})

    # Shuffle and cap
    random.shuffle(samples)
    samples = samples[:MAX_SAMPLES]

    # Split
    split_idx    = int(len(samples) * TRAIN_RATIO)
    train_samples = samples[:split_idx]
    test_samples  = samples[split_idx:]

    # Write JSONL
    def write_jsonl(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(f"{DATA_DIR}/train.jsonl", train_samples)
    write_jsonl(f"{DATA_DIR}/test.jsonl",  test_samples)

    print(f"✅ Done!")
    print(f"   Train samples : {len(train_samples)}")
    print(f"   Test samples  : {len(test_samples)}")
    print(f"   Files saved   : {DATA_DIR}/train.jsonl, {DATA_DIR}/test.jsonl")

    # Preview 2 examples
    print("\n─── Sample ───────────────────────────────")
    for item in train_samples[:2]:
        print(f"  Prompt  : {item['prompt'][:80]}…")
        print(f"  Response: {item['response'][:80]}…")
        print()


if __name__ == "__main__":
    prepare()
