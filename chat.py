"""Phase 8: talk to your own model in a small web page, on your laptop's CPU.

Put sft.pt (from Google Drive) in the checkpoints folder, then run:  python chat.py
"""
import os
import torch
import gradio as gr
from tokenizers import Tokenizer
from model.gpt import GPT, GPTConfig
from prompt_format import make_prompt

# Use the fine-tuned model if it's there, otherwise the pretrained one
path = "checkpoints/sft.pt" if os.path.exists("checkpoints/sft.pt") else "checkpoints/ckpt.pt"
ck = torch.load(path, map_location="cpu")
model = GPT(GPTConfig(**ck["config"])).eval()
model.load_state_dict(ck["model"])
tok = Tokenizer.from_file("tokenizer/tinystories_8k.json")
print(f"Loaded {path} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)")


def write_story(about, words, temperature, top_k):
    if not about.strip() and not words.strip():
        return "Type what the story should be about, or a few words to use."
    prompt = make_prompt(summary=about.strip(), words=words.strip())
    ids = torch.tensor([tok.encode(prompt).ids])
    out = model.generate(ids, 300, temperature=temperature, top_k=int(top_k), eos_id=0)
    return tok.decode(out[0, ids.shape[1]:].tolist()).strip()


demo = gr.Interface(
    fn=write_story,
    inputs=[
        gr.Textbox(label="What should the story be about?",
                   placeholder="A little dog finds a red kite in the park and flies it with his friend."),
        gr.Textbox(label="Words to use (optional)", placeholder="kite, windy, brave"),
        gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperature (low = safe, high = creative)"),
        gr.Slider(1, 100, value=50, step=1, label="Top-k (how many choices it may pick from)"),
    ],
    outputs=gr.Textbox(label="Your model's story", lines=14),
    title="My own language model",
    description=f"A {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M-parameter GPT built and trained from scratch.",
)

if __name__ == "__main__":
    demo.launch()
