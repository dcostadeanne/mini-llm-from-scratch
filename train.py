text = open("data/input.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}   # string → int
itos = {i: c for c, i in stoi.items()}       # int → string
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(encode("hi"), decode(encode("hi")))

import torch, numpy as np
from model import MiniGPT, Config

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using", device)

# ---- data & tokenizer ----
text = open("data/input.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

n = int(0.9 * len(data))                  # 90% train, 10% validation
train_data, val_data = data[:n], data[n:]

cfg = Config()
cfg.vocab_size = len(chars)

batch_size = 32
max_iters = 3000
eval_every = 250
lr = 3e-4

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])   # shifted by 1
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(50)
        for k in range(50):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

model = MiniGPT(cfg).to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

history = []
for it in range(max_iters + 1):
    if it % eval_every == 0:
        l = estimate_loss()
        history.append((it, l["train"], l["val"]))
        print(f"step {it}: train {l['train']:.3f} | val {l['val']:.3f} | val perplexity {np.exp(l['val']):.1f}")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()                         # backpropagation
    optimizer.step()                        # update weights

# ---- save everything needed to reload ----
torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "chars": chars}, "model.pt")
print("Saved model.pt")