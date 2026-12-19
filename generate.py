import torch
from model import MiniGPT, Config

def load(path="model.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device)
    cfg = Config()
    cfg.__dict__.update(ckpt["cfg"])
    model = MiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    chars = ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return model, stoi, itos

def complete(model, stoi, itos, prompt, n=300, temperature=0.8, top_k=40, device="cpu"):
    prompt = "".join(c for c in prompt if c in stoi) or "\n"   # drop unknown chars
    idx = torch.tensor([[stoi[c] for c in prompt]], device=device)
    out = model.generate(idx, n, temperature, top_k)[0].tolist()
    return "".join(itos[i] for i in out)

if __name__ == "__main__":
    model, stoi, itos = load()
    print(complete(model, stoi, itos, "ROMEO:"))