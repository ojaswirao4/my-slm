"""Phase 7, step 2: teach the pretrained model to follow requests.

Same loop as train.py, with three differences:
  1. it starts from the pretrained model instead of random knobs,
  2. each example is one request + its story,
  3. the model is only graded on the story, not on the request.
"""
import argparse, math, os, time
import numpy as np
import torch
from tokenizers import Tokenizer
from model.gpt import GPT, GPTConfig
from prompt_format import make_prompt

p = argparse.ArgumentParser()
p.add_argument("--base", default="checkpoints/ckpt.pt")     # the pretrained model
p.add_argument("--data_dir", default="data/clean")
p.add_argument("--out", default="checkpoints/sft.pt")
p.add_argument("--iters", type=int, default=4000)
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4)            # smaller than pretraining (1e-3)
p.add_argument("--eval_every", type=int, default=500)
p.add_argument("--log_every", type=int, default=100)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
torch.manual_seed(1337)

# ---- 1. Start from the pretrained model ----
ck = torch.load(args.base, map_location=device)
cfg = GPTConfig(**ck["config"])
model = GPT(cfg).to(device)
model.load_state_dict(ck["model"])
print(f"Device: {device} | loaded pretrained model (val loss {ck['val_loss']:.3f})")

# ---- 2. Request + story examples ----
def load(split):
    d = np.load(os.path.join(args.data_dir, f"sft_{split}.npz"))
    return d["ids"], d["plen"], d["length"]

train, val = load("train"), load("valid")
T = cfg.block_size
print(f"{len(train[0]):,} training examples | {len(val[0]):,} validation examples")

def get_batch(split):
    ids, plen, length = train if split == "train" else val
    ix = np.random.randint(0, len(ids), size=args.batch_size)
    chunk = torch.from_numpy(ids[ix, :T + 1].astype(np.int64))
    x, y = chunk[:, :-1].clone(), chunk[:, 1:].clone()
    pos = torch.arange(1, T + 1)                             # position of each answer token
    p_ = torch.from_numpy(plen[ix]).long().unsqueeze(1)
    l_ = torch.from_numpy(length[ix]).long().unsqueeze(1)
    # 3. Only grade the story: hide request tokens and padding from the loss
    y[(pos < p_) | (pos >= l_)] = -100
    return x.to(device), y.to(device)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

def get_lr(it, warmup=100):
    if it < warmup:
        return args.lr * (it + 1) / warmup
    progress = (it - warmup) / max(1, args.iters - warmup)
    return args.lr * 0.1 + 0.5 * (args.lr * 0.9) * (1 + math.cos(math.pi * progress))

@torch.no_grad()
def estimate_loss(n=20):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        total = 0.0
        for _ in range(n):
            x, y = get_batch(split)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            total += loss.item()
        out[split] = total / n
    model.train()
    return out

# ---- The loop (same four steps as pretraining) ----
t0 = time.time()
for it in range(args.iters):
    for g in opt.param_groups:
        g["lr"] = get_lr(it)
    if it % args.eval_every == 0 or it == args.iters - 1:
        losses = estimate_loss()
        print(f"step {it}: train loss {losses['train']:.3f} | val loss {losses['val']:.3f}")
    x, y = get_batch("train")
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    if it % args.log_every == 0:
        print(f"  iter {it}: loss {loss.item():.3f} | lr {get_lr(it):.1e} | {time.time() - t0:.0f}s")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
torch.save({"model": model.state_dict(), "config": cfg.__dict__,
            "iter": args.iters, "val_loss": losses["val"]}, args.out)
print(f"Saved fine-tuned model to {args.out}")

# ---- Try a request ----
tok = Tokenizer.from_file("tokenizer/tinystories_8k.json")
model.eval()
prompt = make_prompt(summary="A little cat finds a lost boat and sails it on the pond with her friend the duck.",
                     words="boat, brave, splash")
ids = torch.tensor([tok.encode(prompt).ids], device=device)
out = model.generate(ids, 250, temperature=0.8, top_k=50, eos_id=0)
print("\n--- " + prompt + tok.decode(out[0, ids.shape[1]:].tolist()))
