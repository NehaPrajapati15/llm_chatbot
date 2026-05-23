# 🤖 Fine-Tuned LLM Chatbot

A complete end-to-end AI chatbot project: fine-tune GPT-2 on a real instruction dataset,
evaluate with BLEU scores, and serve through a polished Gradio web UI.

---

## 🗂 Project Structure

```
llm_chatbot/
├── prepare_data.py   # Download & split the Dolly-15k dataset
├── train.py          # Fine-tune GPT-2 with PyTorch + HuggingFace
├── inference.py      # Generation + BLEU evaluation
├── app.py            # Gradio web UI
├── requirements.txt  # All dependencies
├── data/             # Auto-created by prepare_data.py
│   ├── train.jsonl
│   └── test.jsonl
└── model_output/     # Auto-created by train.py
    ├── config.json
    ├── pytorch_model.bin
    └── tokenizer files…
```

---

## ⚡ Quick Setup (5 steps)

### 1. Clone / create the project folder
```bash
mkdir llm_chatbot && cd llm_chatbot
# Copy all project files here
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU users (recommended):** install PyTorch with CUDA first:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Prepare the dataset
```bash
python prepare_data.py
```
Downloads ~15k real instruction samples from HuggingFace, filters and splits them.
Output: `data/train.jsonl` (≈4 500 samples) and `data/test.jsonl` (≈500 samples).

### 5. Train the model
```bash
python train.py
```
Fine-tunes GPT-2 for 3 epochs. On a GPU this takes ~15 min; on CPU ~2–3 hours.
Output: saved model in `model_output/`.

---

## 🧪 Evaluation

```bash
python inference.py         # Single-sample smoke test
python -c "from inference import evaluate; evaluate()"
```

Sample output:
```
==================================================
📊  EVALUATION RESULTS
==================================================
  Samples evaluated : 500
  BLEU-1            : 0.2841
  BLEU-2            : 0.1563
  Avg response len  : 38.2 tokens
==================================================
```

---

## 🌐 Launch the Web UI

```bash
python app.py
```

Open your browser at **http://localhost:7860**

To expose a public link (useful for demos):
```python
# In app.py, change the last line to:
demo.launch(share=True)
```

---

## 🔧 Key Configuration

| File | Variable | Description |
|------|----------|-------------|
| `train.py` | `MODEL_NAME` | Base model (`gpt2`, `gpt2-medium`, `gpt2-large`) |
| `train.py` | `EPOCHS` | Training epochs (more = better quality, slower) |
| `train.py` | `MAX_LEN` | Max token length per sample |
| `prepare_data.py` | `MAX_SAMPLES` | How many samples to use (max 15 000) |
| `inference.py` | `TEMPERATURE` | Response creativity (0.1–1.5) |

---

## 🚀 Improvements & Next Steps

### Model Quality
- **Upgrade base model** → `gpt2-medium` (345M) or `gpt2-large` (774M) for significantly better outputs
- **Use a stronger base** → `microsoft/DialoGPT-medium` (trained on conversations) or `mistralai/Mistral-7B`
- **LoRA / QLoRA fine-tuning** → Fine-tune billion-parameter models on a single GPU using PEFT:
  ```bash
  pip install peft bitsandbytes
  ```
- **RLHF** → Add reward model + PPO training for alignment (see TRL library)

### Data
- Increase `MAX_SAMPLES` to the full 15 000
- Mix in domain-specific data for a specialized assistant

### Evaluation
- Add **ROUGE-L** and **BERTScore** for semantic similarity metrics
- Implement human-preference evaluation in the Gradio UI

### Deployment
```
Option A — HuggingFace Spaces (free):
  1. Create a Space at huggingface.co/spaces
  2. Push model to Hub: model.push_to_hub("your-username/my-chatbot")
  3. Set Space SDK to Gradio

Option B — Docker:
  FROM python:3.11-slim
  WORKDIR /app
  COPY . .
  RUN pip install -r requirements.txt
  EXPOSE 7860
  CMD ["python", "app.py"]

Option C — FastAPI backend + React frontend:
  Use inference.py as the core, wrap in a /chat POST endpoint,
  build a React frontend that calls it.
```

---

## 📦 Tech Stack

| Component | Library |
|-----------|---------|
| Model | GPT-2 (HuggingFace Transformers) |
| Training | PyTorch 2.x + mixed precision (AMP) |
| Dataset | Databricks Dolly-15k (HuggingFace Hub) |
| Evaluation | NLTK BLEU |
| Frontend | Gradio 4.x |

---

## 📄 License
MIT — free to use and modify.
