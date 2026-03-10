from __future__ import annotations

import json
from pathlib import Path
import sys

import requests
import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import APIClient


st.set_page_config(page_title="AI NLP Analyzer", page_icon="🤖", layout="wide")

client = APIClient()

st.title("AI NLP Analyzer")
st.caption("Transformer-powered NLP workflows served by FastAPI.")

with st.sidebar:
    st.header("Configuration")
    min_summary = st.slider("Summary Min Length", min_value=10, max_value=120, value=30)
    max_summary = st.slider("Summary Max Length", min_value=40, max_value=240, value=120)
    chat_tokens = st.slider("Chat Max New Tokens", min_value=16, max_value=256, value=80)
    chat_temperature = st.slider("Chat Temperature", min_value=0.1, max_value=1.5, value=0.7)
    if st.button("Refresh Models"):
        st.session_state["models"] = client.get_models()

try:
    models = st.session_state.get("models") or client.get_models()
    st.session_state["models"] = models
except requests.RequestException as exc:
    st.error(f"Unable to reach API: {exc}")
    st.stop()

with st.expander("Loaded Models", expanded=False):
    st.json(models)

tab_sentiment, tab_ner, tab_summary, tab_qa, tab_chat = st.tabs(
    ["Sentiment", "NER", "Summarization", "Question Answering", "GPT Chatbot"]
)

with tab_sentiment:
    sentiment_text = st.text_area(
        "Input text",
        value="The new release improves latency and the user experience feels much smoother.",
        height=150,
        key="sentiment_text",
    )
    if st.button("Analyze Sentiment", use_container_width=True):
        try:
            result = client.sentiment(sentiment_text)
            st.metric("Label", result["result"]["label"])
            st.metric("Confidence", f'{result["result"]["score"]:.4f}')
        except requests.RequestException as exc:
            st.error(str(exc))

with tab_ner:
    ner_text = st.text_area(
        "Entity extraction text",
        value="Satya Nadella met developers in Seattle before Microsoft Build 2026.",
        height=150,
        key="ner_text",
    )
    if st.button("Extract Entities", use_container_width=True):
        try:
            result = client.ner(ner_text)
            st.dataframe(result["entities"], use_container_width=True)
        except requests.RequestException as exc:
            st.error(str(exc))

with tab_summary:
    summary_text = st.text_area(
        "Long-form text",
        value=(
            "Transformers changed natural language processing by enabling models to capture long-range "
            "dependencies with self-attention. Production systems now use these architectures for "
            "classification, sequence labeling, generation, summarization, question answering, and retrieval."
        ),
        height=200,
        key="summary_text",
    )
    if st.button("Generate Summary", use_container_width=True):
        try:
            result = client.summarize(summary_text, min_summary, max_summary)
            st.write(result["summary"])
        except requests.RequestException as exc:
            st.error(str(exc))

with tab_qa:
    qa_question = st.text_input(
        "Question",
        value="What changed natural language processing?",
        key="qa_question",
    )
    qa_context = st.text_area(
        "Context",
        value=(
            "Transformers changed natural language processing by enabling models to capture long-range "
            "dependencies with self-attention."
        ),
        height=180,
        key="qa_context",
    )
    if st.button("Get Answer", use_container_width=True):
        try:
            result = client.question_answer(qa_question, qa_context)
            st.metric("Answer", result["answer"])
            st.metric("Score", f'{result["score"]:.4f}')
        except requests.RequestException as exc:
            st.error(str(exc))

with tab_chat:
    chat_prompt = st.text_area(
        "Prompt",
        value="Explain why transformers are effective for multi-task NLP systems.",
        height=180,
        key="chat_prompt",
    )
    if st.button("Generate Reply", use_container_width=True):
        try:
            result = client.chat(chat_prompt, chat_tokens, chat_temperature)
            st.write(result["response"])
        except requests.RequestException as exc:
            st.error(str(exc))

st.divider()
st.subheader("Raw Response Inspector")
inspection_task = st.selectbox(
    "Select task",
    options=["sentiment", "ner", "summarize", "question_answer", "chat"],
)
if st.button("Inspect Example Payload", use_container_width=True):
    sample = {
        "sentiment": client.sentiment("This API is reliable and easy to integrate."),
        "ner": client.ner("Google opened a new office in Bengaluru."),
        "summarize": client.summarize(
            "Transformer models can be specialized for many NLP tasks while sharing a common inference stack.",
            min_summary,
            max_summary,
        ),
        "question_answer": client.question_answer(
            "What can transformer models be specialized for?",
            "Transformer models can be specialized for many NLP tasks while sharing a common inference stack.",
        ),
        "chat": client.chat("Provide a short greeting for an AI product launch.", chat_tokens, chat_temperature),
    }
    st.code(json.dumps(sample[inspection_task], indent=2), language="json")
