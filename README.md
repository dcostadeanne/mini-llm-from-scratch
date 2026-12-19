# 🤖 Mini LLM: A GPT-style Language Model Built From Scratch

A small character-level GPT (decoder-only Transformer) built with **PyTorch**, trained on Tiny Shakespeare, and deployed as an interactive **Streamlit** web app.

> Built for learning: every component (attention, embeddings, training loop, text generation) is written by hand, with no pretrained weights.

**Live demo:** _add your Streamlit app link here_

---

## Features

- Transformer implemented from scratch (multi-head causal self-attention, feed-forward blocks, residual connections, LayerNorm)
- Character-level tokenizer
- Training loop with train/validation evaluation and perplexity
- Text generation with **temperature** and **top-k** sampling
- Streamlit UI to prompt the model and tune sampling settings

## Project Structure

```
mini-llm/
├── data/
│   └── input.txt        # training text (Tiny Shakespeare)
├── model.py             # Transformer architecture (MiniGPT)
├── train.py             # training loop, saves model.pt
├── generate.py          # model loading + text generation helpers
├── app.py               # Streamlit web app
├── model.pt             # trained weights (created by train.py)
├── requirements.txt
└── README.md
```

## Model Architecture

| Setting | Value |
|---|---|
| Type | Decoder-only Transformer (GPT-style) |
| Tokenizer | Character-level |
| Context length (`block_size`) | 128 |
| Embedding size (`n_embd`) | 256 |
| Attention heads (`n_head`) | 4 |
| Layers (`n_layer`) | 4 |
| Dropout | 0.1 |
| Optimizer | AdamW (lr = 3e-4) |

**How it works:** the model reads a sequence of characters and learns to predict the next one. Self-attention lets each character look at earlier characters (a causal mask hides the future), and stacking several attention + feed-forward blocks lets it learn spelling, structure and style.

## Setup

```bash
git clone https://github.com/<your-username>/mini-llm.git
cd mini-llm
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Training

Training is much faster on a GPU. The easiest free option is Google Colab (Runtime → Change runtime type → T4 GPU).

```bash
python train.py
```

This prints train/validation loss and perplexity every 250 steps and saves the trained weights to `model.pt`.

## Generating Text

```bash
python generate.py
```

## Running the App

```bash
streamlit run app.py
```

Use the sidebar to change:
- **Temperature**: low is safer and more repetitive, high is more creative and chaotic
- **Top-k**: sample only from the k most likely characters
- **Length**: number of characters to generate

## Evaluation

| Metric | Value |
|---|---|
| Starting loss (random guessing) | ~4.17 (ln 65) |
| Final train loss | _fill in_ |
| Final validation loss | _fill in_ |
| Validation perplexity | _fill in_ |

Watch the gap between train and validation loss: a widening gap means overfitting.

## Deployment

The app is deployed on **Streamlit Community Cloud**:

1. Push the repo (including `model.pt`) to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**
3. Select the repo, branch and `app.py`, then click **Deploy**

## Key Concepts

| Term | Meaning |
|---|---|
| Token | A unit of text (here, one character) |
| Embedding | A learnable vector that represents a token |
| Self-attention | Lets each token weigh how relevant earlier tokens are |
| Loss | How wrong the next-token predictions are (cross-entropy) |
| Perplexity | `exp(loss)`; roughly how many options the model is torn between |
| Temperature / top-k | Controls for randomness when sampling |

## Limitations

- Character-level and tiny, so output resembles Shakespeare in style but is often nonsensical
- Only trained on about 1 MB of text
- Not a chatbot: it continues text rather than following instructions

## Future Improvements

- [ ] BPE tokenizer (Hugging Face `tokenizers`)
- [ ] Larger dataset (e.g. TinyStories)
- [ ] LR warmup and cosine decay, gradient clipping, mixed precision
- [ ] Fine-tune a pretrained model (GPT-2) with Hugging Face `transformers`
- [ ] Instruction tuning for chat-style behavior

## Tech Stack

Python · PyTorch · NumPy · Streamlit · Hugging Face · VS Code · Google Colab

## Acknowledgements

Inspired by Andrej Karpathy's *Let's build GPT* and nanoGPT. Dataset: Tiny Shakespeare.

## License

MIT
