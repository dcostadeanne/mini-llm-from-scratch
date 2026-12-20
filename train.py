"""Step 2 of the upgrade: train the model on the tokenized TinyStories data.

Run (in Colab, with a GPU):  python train.py
Creates: model.pt (best checkpoint), loss_curve.png
"""
import math
import time
from dataclasses import asdict

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Config, MiniGPT

torch.manual_seed(1337)
np.random.seed(1337)

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"          # mixed precision (fp16) = faster and lighter on GPU
print("Using", device)

# ---- settings ----
batch_size = 64
max_iters = 5000
warmup_iters = 200                  # start with a tiny learning rate, ramp up
eval_every = 250
eval_batches = 50
max_lr = 6e-4
min_lr = 6e-5
weight_decay = 0.1
grad_clip = 1.0                     # stops rare huge gradients from wrecking training

# ---- data & model ----
tok = Tokenizer.from_file("tokenizer.json")
cfg = Config()
cfg.vocab_size = tok.get_vocab_size()

train_data = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("data/val.bin", dtype=np.uint16, mode="r")


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = np.random.randint(0, len(d) - cfg.block_size - 1, (batch_size,))
    x = np.stack([d[i:i + cfg.block_size].astype(np.int64) for i in ix])
    y = np.stack([d[i + 1:i + 1 + cfg.block_size].astype(np.int64) for i in ix])  # shifted by one
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


model = MiniGPT(cfg).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"{n_params / 1e6:.2f}M parameters")

# weight decay only on matrices (not on biases / LayerNorm)
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": weight_decay},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=max_lr, betas=(0.9, 0.95),
)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


def get_lr(it):
    """Warmup, then cosine decay from max_lr down to min_lr."""
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    if it >= max_iters:
        return min_lr
    ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_batches)
        for k in range(eval_batches):
            x, y = get_batch(split)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(val_loss):
    # store weights in half precision to keep the file small (loading converts back to float32)
    torch.save(
        {"model": {k: v.half() for k, v in model.state_dict().items()},
         "cfg": asdict(cfg), "val_loss": val_loss},
        "model.pt",
    )


# ---- training loop ----
history, best_val, t0 = [], float("inf"), time.time()
model.train()
for it in range(max_iters + 1):
    lr = get_lr(it)
    for g in optimizer.param_groups:
        g["lr"] = lr

    if it % eval_every == 0 or it == max_iters:
        l = estimate_loss()
        history.append((it, l["train"], l["val"]))
        mark = ""
        if l["val"] < best_val:
            best_val = l["val"]
            save_checkpoint(best_val)
            mark = "  <- saved"
        print(f"step {it}: train {l['train']:.3f} | val {l['val']:.3f} | "
              f"val ppl {math.exp(l['val']):.1f} | {time.time() - t0:.0f}s{mark}")

    if it == max_iters:
        break

    x, y = get_batch("train")
    with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
        _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()

print(f"Best validation loss: {best_val:.3f}  (saved in model.pt)")

# ---- loss curve for your README ----
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps, tr, va = zip(*history)
    plt.figure(figsize=(7, 4))
    plt.plot(steps, tr, label="train")
    plt.plot(steps, va, label="validation")
    plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.grid(alpha=0.3)
    plt.title("Training curve")
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    print("Saved loss_curve.png")
except ImportError:
    print("matplotlib not installed, skipping the loss curve")
