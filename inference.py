"""
inference.py — Load the fine-tuned GPT-2 and generate responses.

Also includes:
  - evaluate()  : BLEU score on a held-out test set
  - chat()      : Single-turn response generation
  - batch_eval(): Batch generation for evaluation
"""

import json
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# Download NLTK data (only needed once)
nltk.download("punkt", quiet=True)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR  = "model_output"
TEST_FILE  = "data/test.jsonl"
MAX_NEW_TOKENS = 150
TEMPERATURE    = 0.7   # Higher = more creative, Lower = more deterministic
TOP_P          = 0.9   # Nucleus sampling threshold
TOP_K          = 50    # Top-k sampling


def load_model(model_dir: str = MODEL_DIR):
    """Load fine-tuned model and tokenizer from disk."""
    log.info(f"Loading model from {model_dir} …")
    tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
    model     = GPT2LMHeadModel.from_pretrained(model_dir)
    model.eval()
    model.to(DEVICE)
    log.info("Model ready.")
    return model, tokenizer


def chat(prompt: str, model, tokenizer, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """
    Generate a single response for a given user prompt.

    Args:
        prompt: Raw user input string.
        model:  Fine-tuned GPT2LMHeadModel.
        tokenizer: Matching tokenizer.
        max_new_tokens: How many tokens the model may generate.

    Returns:
        Decoded assistant response string.
    """
    # Build the prompt in the same format used during training
    formatted = f"<|startoftext|>User: {prompt}\nAssistant:"

    inputs = tokenizer(formatted, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,           # Enables sampling (not greedy)
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,   # Discourages repeating the same phrase
        )

    # Decode the full sequence, then extract only the assistant's part
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Strip the prompt prefix and return just the response
    if "Assistant:" in full_text:
        response = full_text.split("Assistant:")[-1].strip()
    else:
        response = full_text.replace(formatted, "").strip()

    return response


def batch_generate(prompts: list[str], model, tokenizer) -> list[str]:
    """Generate responses for a list of prompts (used in evaluation)."""
    return [chat(p, model, tokenizer) for p in prompts]


def evaluate(test_file: str = TEST_FILE):
    """
    Evaluate the fine-tuned model on a held-out test set.

    Metrics:
      - BLEU-1 / BLEU-2: Measures n-gram overlap with reference responses.
      - Average response length: Sanity check for degenerate outputs.
    """
    model, tokenizer = load_model()
    smoother = SmoothingFunction().method1  # Prevents 0 scores for short sequences

    bleu1_scores, bleu2_scores, lengths = [], [], []

    with open(test_file, "r", encoding="utf-8") as f:
        test_samples = [json.loads(line) for line in f]

    log.info(f"Evaluating on {len(test_samples)} test samples …")

    for item in test_samples:
        prompt    = item["prompt"]
        reference = item["response"]

        hypothesis = chat(prompt, model, tokenizer)

        # Tokenize at word level for BLEU
        ref_tokens  = reference.lower().split()
        hyp_tokens  = hypothesis.lower().split()

        bleu1 = sentence_bleu([ref_tokens], hyp_tokens, weights=(1, 0, 0, 0), smoothing_function=smoother)
        bleu2 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)

        bleu1_scores.append(bleu1)
        bleu2_scores.append(bleu2)
        lengths.append(len(hyp_tokens))

    avg_bleu1 = sum(bleu1_scores) / len(bleu1_scores)
    avg_bleu2 = sum(bleu2_scores) / len(bleu2_scores)
    avg_len   = sum(lengths) / len(lengths)

    print("\n" + "="*50)
    print("📊  EVALUATION RESULTS")
    print("="*50)
    print(f"  Samples evaluated : {len(test_samples)}")
    print(f"  BLEU-1            : {avg_bleu1:.4f}")
    print(f"  BLEU-2            : {avg_bleu2:.4f}")
    print(f"  Avg response len  : {avg_len:.1f} tokens")
    print("="*50 + "\n")

    return {"bleu1": avg_bleu1, "bleu2": avg_bleu2, "avg_len": avg_len}


if __name__ == "__main__":
    # Quick smoke-test
    model, tokenizer = load_model()
    test_prompt = "What is machine learning?"
    print(f"\nPrompt   : {test_prompt}")
    print(f"Response : {chat(test_prompt, model, tokenizer)}\n")
