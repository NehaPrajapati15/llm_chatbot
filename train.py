"""
train.py — Fine-tune a GPT-2 model on a custom Q&A dataset using PyTorch + HuggingFace Transformers.

Pipeline:
  1. Load & tokenize the dataset
  2. Configure the model (GPT-2 small)
  3. Train with a causal language-modeling objective
  4. Save the fine-tuned model + tokenizer
"""


import os
import json
import torch
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler  # Mixed-precision training
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME   = "gpt2"          # Base checkpoint (gpt2 / gpt2-medium / gpt2-large)
OUTPUT_DIR   = "model_output"  # Where the fine-tuned model is saved
DATA_FILE    = "data/train.jsonl"
MAX_LEN      = 256             # Token limit per sample
BATCH_SIZE   = 4
EPOCHS       = 3
LR           = 5e-5
WARMUP_STEPS = 100
GRAD_CLIP    = 1.0             # Gradient clipping to prevent exploding gradients
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Dataset ───────────────────────────────────────────────────────────────────

class ChatDataset(Dataset):
    """
    Reads a JSONL file where each line is:
      {"prompt": "...", "response": "..."}

    Formats each example as:
      <|startoftext|>User: {prompt}\nAssistant: {response}<|endoftext|>
    """

    def __init__(self, path: str, tokenizer: GPT2Tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.examples  = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                text = (
                    f"<|startoftext|>"
                    f"User: {item['prompt']}\n"
                    f"Assistant: {item['response']}"
                    f"<|endoftext|>"
                )
                self.examples.append(text)

        log.info(f"Loaded {len(self.examples)} training examples from {path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.examples[idx],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        # For causal LM, labels == input_ids (the model learns to predict the next token)
        input_ids      = enc["input_ids"].squeeze()
        attention_mask = enc["attention_mask"].squeeze()
        labels         = input_ids.clone()

        # Mask padding tokens so they don't contribute to the loss
        labels[attention_mask == 0] = -100

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }

# ─── Training Loop ─────────────────────────────────────────────────────────────

def train():
    log.info(f"Device: {DEVICE}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load tokenizer; add special tokens used in our prompt template
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens({
        "bos_token": "<|startoftext|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
    })

    # Load model and resize embeddings to account for the new special tokens
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))
    model.to(DEVICE)

    dataset    = ChatDataset(DATA_FILE, tokenizer, MAX_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    optimizer  = AdamW(model.parameters(), lr=LR)
    total_steps = len(dataloader) * EPOCHS
    
    scheduler  = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps
    )
    scaler = GradScaler()  # For mixed-precision (no-op on CPU)

    log.info(f"Starting training — {EPOCHS} epochs, {total_steps} steps total")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(dataloader, 1):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            # Mixed-precision forward pass
            with autocast(enabled=(DEVICE == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()

            if step % 10 == 0:
                avg = total_loss / step
                log.info(f"Epoch {epoch} | Step {step}/{len(dataloader)} | Loss: {avg:.4f}")

        avg_epoch_loss = total_loss / len(dataloader)
        log.info(f"✅ Epoch {epoch} complete — Avg Loss: {avg_epoch_loss:.4f}")

    # Save fine-tuned model and tokenizer
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    log.info(f"Model saved to ./{OUTPUT_DIR}/")

if __name__ == "__main__":
    train()
