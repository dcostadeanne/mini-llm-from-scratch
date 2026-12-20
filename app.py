import streamlit as st

from generate import complete, load

st.set_page_config(page_title="Mini LLM v2", page_icon="📖")
st.title("📖 My Mini LLM (v2)")
st.caption("A ~12M-parameter GPT trained from scratch on TinyStories, with a custom BPE tokenizer.")


@st.cache_resource          # load once, reuse on every click
def get_model():
    return load("model.pt", "tokenizer.json")


model, tok = get_model()

with st.sidebar:
    st.header("Settings")
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.05,
                            help="Low = safe and repetitive, high = creative and chaotic")
    top_k = st.slider("Top-k", 1, 200, 40,
                      help="Sample only from the k most likely tokens")
    length = st.slider("Tokens to generate", 20, 400, 200, 10)

examples = [
    "Once upon a time",
    "One day, a little girl named Lily",
    "Tom and his dog went to the park",
]
choice = st.selectbox("Try an example prompt", examples)
prompt = st.text_area("Prompt", value=choice, height=100)

if st.button("Generate"):
    with st.spinner("Writing..."):
        text = complete(model, tok, prompt, length, temperature, top_k)
    st.write(text)
