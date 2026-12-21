📖 Mini LLM: A GPT Built From Scratch

A small GPT-style language model (decoder-only Transformer) written from scratch in PyTorch, trained on the TinyStories dataset with a custom BPE tokenizer (Hugging Face tokenizers), and deployed as an interactive Streamlit app.

Live demo: https://mini-llm-from-scratch.streamlit.app/

Built for learning: the attention mechanism, training loop and text generation are all written by hand. No pretrained weights are used.

Version History
	v1: Shakespeare	v2: TinyStories (current)
Tokenizer	Character-level (65 tokens)	BPE, 4,096-token vocabulary
Data	Tiny Shakespeare (~1 MB)	100k TinyStories stories (~20M+ tokens)
Parameters	3.22M	~12M
Context length	128	256
Layers / heads / embedding	4 / 4 / 256	6 / 6 / 384
Training steps	5,000	5,000
Training setup	Basic AdamW	LR warmup + cosine decay, gradient clipping, mixed precision
Final train loss	1.306	1.76
Final validation loss	1.533	1.79
Output quality	Shakespeare-like words, many typos	describe after testing

Losses are not directly comparable between versions: v1 predicts characters, v2 predicts BPE tokens. Compare the generated samples instead.

Features
Transformer from scratch: multi-head causal self-attention, feed-forward blocks, residual connections, LayerNorm, weight tying
Byte-level BPE tokenizer trained on the dataset (no unknown tokens)
Training with learning-rate warmup and cosine decay, gradient clipping, mixed precision and best-checkpoint saving
Text generation with temperature and top-k sampling, stopping at the end-of-story token
Streamlit web app with example prompts and adjustable sampling settings

Project Structure
mini-llm/
├── prepare_data.py        # downloads TinyStories, trains the BPE tokenizer, writes token files
├── model.py               # Transformer architecture (MiniGPT)
├── train.py               # training loop, saves model.pt and loss_curve.png
├── generate.py            # model loading and text generation helpers
├── app.py                 # Streamlit app
├── tokenizer.json         # trained BPE tokenizer
├── model.pt               # trained weights (fp16 to keep the file small)
├── requirements.txt       # for running the app / deployment
├── requirements-train.txt # extra packages for data prep and training
└── README.md
How It Works
Tokenize: BPE merges frequent character pairs into subwords, so text becomes short sequences of integers.
Embed: each token ID becomes a learnable vector, plus a position vector.
Transformer blocks: self-attention lets each token look at earlier tokens (a causal mask hides the future), then a feed-forward network processes the result.
Predict: the output layer scores every token in the vocabulary; softmax turns scores into probabilities for the next token.
Train: minimize cross-entropy loss with AdamW. Backpropagation computes how to adjust each weight.
Generate: sample one token at a time, feeding each choice back in.
Setup
bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
Training (Google Colab recommended)
Open Colab, then Runtime → Change runtime type → T4 GPU
Run:
python
!git clone https://github.com/<your-username>/<your-repo>.git
%cd <your-repo>
!pip install -q -r requirements-train.txt
!python prepare_data.py     # ~5 min: builds tokenizer.json, data/train.bin, data/val.bin
!python train.py            # saves model.pt (best validation loss)
Download model.pt and tokenizer.json, place them in the project folder.
Generating Text
bash
python generate.py
Running the App
bash
streamlit run app.py

Sidebar controls:

Temperature: low is safer and more repetitive, high is more creative and chaotic
Top-k: sample only from the k most likely tokens
Tokens to generate: output length
Evaluation

Add your loss curve after training:

Training curve

Metric	Value
Train loss	1.76
Validation loss	1.79
Parameters	~12M

A growing gap between train and validation loss means overfitting.

Sample output
Prompt: Once upon a time
Once upon a time, there was a little boy named Timmy. Timmy loved playing with his toy boat, especially his duck friend. They would always have fun together and have lots of fun.

One day, Timmy's mom asked him to clean up his toys, but Timmy didn't want to clean up. He said, "I don't want to clean up my toys and I don't want to clean up."

His mom replied, "It's okay, Timmy. We can clean up the toys and clean them up together. What matters, we can still have fun with your little fish friend."

Timmy thought about it and realized that he could make his own toy boat even better. He was happy and grateful that he could clean up his toys. From that day on, Timmy always cleaned up his toys and was happy that he could clean up.

Deployment

Deployed on Streamlit Community Cloud: push the repo (with model.pt and tokenizer.json) to GitHub, then choose the repo and app.py at share.streamlit.io.

Limitations
Tiny model (~12M parameters) trained on a small slice of data, so stories can drift or repeat
Vocabulary and style are limited to simple children's stories
A text-continuation model, not an instruction-following chatbot
Future Improvements
[ ] Train on more stories (300k+) and for more steps
[ ] Fine-tune a pretrained model (e.g. GPT-2) with Hugging Face transformers
[ ] Instruction tuning for chat-style behavior
[ ] Publish weights to the Hugging Face Hub
[ ] Add quantitative evaluation beyond loss
Tech Stack

Python · PyTorch · NumPy · Hugging Face (datasets, tokenizers) · Streamlit · Google Colab · VS Code

Acknowledgements

Inspired by Andrej Karpathy's Let's build GPT and nanoGPT. Data: TinyStories (Eldan & Li, 2023).

License

MIT