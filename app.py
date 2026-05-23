"""
app.py — Gradio web UI for the fine-tuned GPT-2 chatbot.
Fixed for newer Gradio versions (messages format).
"""

import gradio as gr
from inference import load_model, chat
import torch

print("Loading model …")
model, tokenizer = load_model()
print("Model loaded — launching UI")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def respond(user_message, history, temperature, top_p, max_new_tokens, system_prompt):
    context = ""
    if system_prompt.strip():
        context += f"Context: {system_prompt.strip()}\n\n"
    for msg in history[-8:]:
        if msg["role"] == "user":
            context += f"User: {msg['content']}\n"
        elif msg["role"] == "assistant":
            context += f"Assistant: {msg['content']}\n"
    context += f"User: {user_message}"

    import inference
    inference.TEMPERATURE    = temperature
    inference.TOP_P          = top_p
    inference.MAX_NEW_TOKENS = max_new_tokens

    return chat(context, model, tokenizer, max_new_tokens=max_new_tokens)


def submit(user_msg, history, temp, tp, max_tok, sys_p):
    history = history or []
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": ""})
    yield "", history

    reply = respond(user_msg, history[:-2], temp, tp, max_tok, sys_p)
    partial = ""
    for char in reply:
        partial += char
        history[-1]["content"] = partial
        yield "", history


CSS = """
body { background: #0f0f13; }
.title-banner { text-align:center; padding:20px 0 8px; }
.title-banner h1 { font-size:2.2rem; font-weight:800; background:linear-gradient(90deg,#a78bfa,#60a5fa); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0; }
.title-banner p { color:#6b7280; font-size:.95rem; margin:4px 0 0; }
.badge { display:inline-block; background:#1e1e2e; border:1px solid #3b3b55; border-radius:99px; padding:3px 12px; font-size:.78rem; color:#a78bfa; }
.metric-row { display:flex; gap:12px; margin-top:4px; }
.metric-card { flex:1; background:#13131c; border:1px solid #2e2e3e; border-radius:10px; padding:10px 14px; }
.metric-label { font-size:.72rem; color:#6b7280; text-transform:uppercase; }
.metric-value { font-size:1rem; font-weight:700; color:#a78bfa; }
footer { display:none !important; }
"""

with gr.Blocks(css=CSS, title="LLM Chatbot") as demo:

    gr.HTML("""
    <div class="title-banner">
      <h1>🤖 Fine-Tuned LLM Chatbot</h1>
      <p>GPT-2 fine-tuned on Databricks Dolly-15k &nbsp;·&nbsp; PyTorch + HuggingFace</p>
      <span class="badge">&#x25CF; Model ready</span>
    </div>
    """)

    gr.HTML(f"""
    <div class="metric-row">
      <div class="metric-card"><div class="metric-label">Model</div><div class="metric-value">GPT-2</div></div>
      <div class="metric-card"><div class="metric-label">Device</div><div class="metric-value">{DEVICE.upper()}</div></div>
      <div class="metric-card"><div class="metric-label">Params</div><div class="metric-value">124M</div></div>
      <div class="metric-card"><div class="metric-label">Dataset</div><div class="metric-value">Dolly-15k</div></div>
    </div>
    """)

    gr.HTML("<div style='height:16px'></div>")

    with gr.Row(equal_height=False):
        with gr.Column(scale=7):
            chatbot = gr.Chatbot(
                label="Conversation",
                height=480,
                show_label=False,
                
            )
            with gr.Row():
                user_input = gr.Textbox(placeholder="Ask me anything …", show_label=False, scale=9, container=False)
                send_btn   = gr.Button("Send ↵", variant="primary", scale=1, min_width=80)
            clear_btn = gr.Button("🗑  Clear conversation", variant="secondary", size="sm")

        with gr.Column(scale=3):
            gr.Markdown("### ⚙️ Generation Settings")
            system_prompt  = gr.Textbox(label="System Prompt", lines=2, value="You are a helpful, concise, and friendly AI assistant.")
            temperature    = gr.Slider(label="🌡 Temperature",   minimum=0.1, maximum=1.5, value=0.7, step=0.05, info="Higher = more creative")
            top_p          = gr.Slider(label="🎯 Top-p",          minimum=0.5, maximum=1.0, value=0.9, step=0.05)
            max_new_tokens = gr.Slider(label="📏 Max new tokens", minimum=20,  maximum=300, value=150, step=10)
            gr.Markdown("---\n**Tips**\n- Low temp (0.3) → factual\n- High temp (1.0) → creative\n- Edit system prompt to change persona")

    send_btn.click(submit,   inputs=[user_input, chatbot, temperature, top_p, max_new_tokens, system_prompt], outputs=[user_input, chatbot])
    user_input.submit(submit, inputs=[user_input, chatbot, temperature, top_p, max_new_tokens, system_prompt], outputs=[user_input, chatbot])
    clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, user_input])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, share=False, show_error=True)
