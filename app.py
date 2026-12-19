import streamlit as st
from generate import load, complete

st.set_page_config(page_title="Mini LLM", page_icon="🤖")
st.title("🤖 My Mini LLM")
st.caption("A tiny GPT trained from scratch on Shakespeare.")

@st.cache_resource          # load the model once, not on every click
def get_model():
    return load("model.pt")

model, stoi, itos = get_model()

with st.sidebar:
    st.header("Settings")
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.05)
    top_k = st.slider("Top-k", 1, 65, 40)
    length = st.slider("Characters to generate", 50, 1000, 300, 50)

prompt = st.text_area("Prompt", "ROMEO:", height=100)

if st.button("Generate"):
    with st.spinner("Thinking..."):
        text = complete(model, stoi, itos, prompt, length, temperature, top_k)
    st.text(text)