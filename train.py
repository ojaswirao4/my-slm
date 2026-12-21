import argparse, math, os, time
import numpy as np
import torch
from tokenizers import Tokenizer
from model.gpt import GPT, GPTConfig

# Two sizes: "tiny" to test on a laptop CPU, "full" for the real run on Colab's GPU
PRESETS = {
    "tiny": dict(n_layer=2, n_head=2, n_embd=64, block_size=64, batch_size=16,
                 max_iters=300, eval_every=100, lr=1e-3, warmup=30),
    "full": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, batch_size=64,
                 max_iters=15000, eval_every=500, lr=1e-3, warmup=500),
}

p = argparse.ArgumentParser()
p.add_argument("--preset", default="tiny", choices=PRESETS)
p.add_argument("--data_dir", default="data/clean")
p.add_argument("--train_file", default="train.bin")
p.add_argument("--val_file", default="valid.bin")
p.add_argument("--out_dir", default="checkpoints")
p.add_argument("--max_iters", type=int, default=None)
p.add_argument("--resume", action="store_true")
args = p.parse_args()

cfg = PRESETS[args.preset]
if args.max_iters:
    cfg["max_iters"] = args.max_iters
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"                # 16-bit math only on the GPU
torch.manual_seed(1337)
os.makedirs(args.out_dir, exist_ok=True)
print(f"Device: {device} | preset: {args.preset}")

# ---- Data: pick random chunks of the token file ----
def load(name):
    return np.memmap(os.path.join(args.data_dir, name), dtype=np.uint16, mode="r")

train_data, val_data = load(args.train_file), load(args.val_file)
B, T = cfg["batch_size"], cfg["block_size"]

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = np.random.randint(0, len(data) - T - 1, size=B)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

# ---- Model and optimizer ----
mcfg = GPTConfig(vocab_size=8192, block_size=T, n_layer=cfg["n_layer"],
                 n_head=cfg["n_head"], n_embd=cfg["n_embd"])
model = GPT(mcfg).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
start = 0
if args.resume and os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    start = ck["iter"] + 1
    print(f"Resumed from step {start}")

# ---- Learning rate: warm up, then slowly cool down ----
def get_lr(it):
    lr, w, M = cfg["lr"], cfg["warmup"], cfg["max_iters"]
    if it < w:
        return lr * (it + 1) / w
    progress = (it - w) / max(1, M - w)
    return lr * 0.1 + 0.5 * (lr * 0.9) * (1 + math.cos(math.pi * progress))

@torch.no_grad()
def estimate_loss(n=50):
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

def save(it, val_loss):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "config": mcfg.__dict__, "iter": it, "val_loss": val_loss}, ckpt_path)

# ---- The training loop ----
t0 = time.time()
for it in range(start, cfg["max_iters"]):
    for g in opt.param_groups:
        g["lr"] = get_lr(it)

    if it % cfg["eval_every"] == 0 or it == cfg["max_iters"] - 1:
        losses = estimate_loss()
        print(f"step {it}: train loss {losses['train']:.3f} | val loss {losses['val']:.3f}")
        save(it, losses["val"])

    x, y = get_batch("train")                                   # 1. take some text
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        _, loss = model(x, y)                                   # 2. guess next tokens, measure mistakes
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()                               # 3. work out which knobs caused the mistakes
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)     #    (cap extreme corrections)
    scaler.step(opt)                                            # 4. turn the knobs a little
    scaler.update()

    if it % 50 == 0:
        print(f"  iter {it}: loss {loss.item():.3f} | lr {get_lr(it):.1e} | {time.time() - t0:.0f}s")

# ---- Write a sample story ----
tok = Tokenizer.from_file("tokenizer/tinystories_8k.json")
model.eval()
start_ids = torch.tensor([tok.encode("Once upon a time").ids], device=device)
out = model.generate(start_ids, 150, temperature=0.8, top_k=50, eos_id=0)
print("\n--- Sample ---\n" + tok.decode(out[0].tolist()))
