import torch
from tokenizers import Tokenizer

from model import Config, MiniGPT

EOT = "<|endoftext|>"


def load(model_path="model.pt", tok_path="tokenizer.json", device="cpu"):
    ckpt = torch.load(model_path, map_location=device)
    cfg = Config(**ckpt["cfg"])
    model = MiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])   # half-precision weights are converted to float32 here
    model.eval()
    tok = Tokenizer.from_file(tok_path)
    return model, tok


def complete(model, tok, prompt, max_new_tokens=200, temperature=0.8, top_k=40, device="cpu"):
    eot_id = tok.token_to_id(EOT)
    ids = tok.encode(prompt).ids or [eot_id]          # an empty prompt starts a fresh story
    idx = torch.tensor([ids], device=device)
    out = model.generate(idx, max_new_tokens, temperature, top_k)[0].tolist()
    new = out[len(ids):]
    if eot_id in new:                                 # stop when the model ends the story
        new = new[:new.index(eot_id)]
    return tok.decode(ids + new)


if __name__ == "__main__":
    model, tok = load()
    for t in (0.5, 0.8, 1.1):
        print(f"--- temperature {t} ---")
        print(complete(model, tok, "Once upon a time", max_new_tokens=150, temperature=t))
        print()
