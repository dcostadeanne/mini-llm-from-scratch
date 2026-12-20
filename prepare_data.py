"""Step 1 of the upgrade: build the dataset and the BPE tokenizer.

Run once (in Colab):  python prepare_data.py
Creates: tokenizer.json, data/train.bin, data/val.bin
"""
import os

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

N_STORIES = 100_000      # raise to 300_000 for a better model (needs more training time)
VOCAB_SIZE = 4096
EOT = "<|endoftext|>"    # marks the end of a story

os.makedirs("data", exist_ok=True)

# 1. Download stories (streaming = no need to download the whole 2 GB dataset)
print("Downloading TinyStories...")
ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
stories = []
for i, row in enumerate(ds):
    if i >= N_STORIES:
        break
    stories.append(row["text"].strip())
print(f"Got {len(stories):,} stories")

# 2. Train a byte-level BPE tokenizer
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=[EOT],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # every byte is covered, so no unknown tokens
)
tok.train_from_iterator(stories, trainer)
tok.save("tokenizer.json")
print("Tokenizer vocab size:", tok.get_vocab_size())

# sanity check: text -> ids -> text must round-trip
sample = stories[0][:200]
assert tok.decode(tok.encode(sample).ids) == sample, "tokenizer round-trip failed"
print("Round-trip OK. Example tokens:", tok.encode("Once upon a time").tokens)

# 3. Convert every story to token ids and save as compact binary files
eot_id = tok.token_to_id(EOT)
split = int(0.95 * len(stories))  # 95% train, 5% validation
for name, subset in [("train", stories[:split]), ("val", stories[split:])]:
    chunks = []
    for i in range(0, len(subset), 1000):
        for enc in tok.encode_batch(subset[i:i + 1000]):
            chunks.append(np.array(enc.ids + [eot_id], dtype=np.uint16))
    arr = np.concatenate(chunks)
    arr.tofile(f"data/{name}.bin")
    print(f"{name}: {len(arr):,} tokens")

print("Done.")