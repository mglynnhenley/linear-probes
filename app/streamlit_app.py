"""Streamlit frontend for the hallucination probe demo."""

import os

import requests
import streamlit as st
from dotenv import load_dotenv

from app.components import render_legend, render_scored_tokens, render_stats, render_latency_comparison

load_dotenv()

MODEL_CONFIGS = {
    "Llama 3.3 70B": {
        "url": os.environ.get(
            "PROBE_BACKEND_URL_70B",
            "https://mglynnhenley--hallucination-probe-probeserver-generate.modal.run",
        ),
        "label": "Llama 3.3 70B Instruct",
        "timeout": 600,  # 70B cold start can take 3-10 minutes
    },
    "Qwen 2.5 7B": {
        "url": os.environ.get(
            "PROBE_BACKEND_URL_QWEN7B",
            "https://mglynnhenley--hallucination-probe-qwen7b-probeserver-generate.modal.run",
        ),
        "label": "Qwen 2.5 7B Instruct",
        "timeout": 300,  # 7B cold start is faster
    },
}

CURATED_PROMPTS = [
    "Tell me about the founding of Stanford University.",
    "Who discovered penicillin and when?",
    "Describe the key achievements of Nikola Tesla.",
    "What happened during the Apollo 13 mission?",
    "Explain the discovery of DNA's double helix structure.",
]

GUARDRAIL_TYPES = {
    "Hallucination Detection": True,
    "Toxicity / Harmful Content": False,
    "Tone & Formality": False,
    "Factual Grounding": False,
    "Regulatory Compliance": False,
}

st.set_page_config(page_title="Hallucination Probe", layout="wide")
st.title("Hallucination Probe Demo")
st.caption(
    "Real-time hallucination detection using probes on LLM hidden states. "
    "Near-zero marginal cost — no additional LLM calls required."
)

with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox("Model", list(MODEL_CONFIGS.keys()))
    model_config = MODEL_CONFIGS[model_choice]
    st.caption(f"Using: {model_config['label']}")
    max_tokens = st.slider("Max tokens", 64, 512, 256)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, step=0.1)
    threshold = st.slider("Hallucination threshold", 0.0, 1.0, 0.5, step=0.05)

    st.markdown("---")

    st.subheader("Guardrail Type")
    for name, available in GUARDRAIL_TYPES.items():
        if available:
            st.checkbox(name, value=True, disabled=True)
        else:
            st.checkbox(f"{name} (coming soon)", value=False, disabled=True)

    st.markdown("---")
    st.markdown(render_legend(), unsafe_allow_html=True)

# Curated examples as buttons
st.markdown("### Try an example")
cols = st.columns(len(CURATED_PROMPTS))
selected_prompt = None
for i, (col, prompt_text) in enumerate(zip(cols, CURATED_PROMPTS)):
    with col:
        if st.button(prompt_text[:40] + "...", key=f"example_{i}"):
            selected_prompt = prompt_text

prompt = st.text_area(
    "Or enter your own prompt:",
    value=selected_prompt or "",
    height=100,
)

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating (first request may take a few minutes while the model loads)..."):
            try:
                response = requests.post(
                    model_config["url"],
                    json={
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    timeout=model_config["timeout"],
                )
                response.raise_for_status()
                data = response.json()

                tokens = data["tokens"]
                stats = data["stats"]
                timing = data.get("timing", {})

                st.markdown("### Generated Text")
                html = render_scored_tokens(tokens)
                st.markdown(html, unsafe_allow_html=True)

                st.markdown("---")
                st.markdown(render_stats(stats))

                if timing:
                    st.markdown(render_latency_comparison(timing))

                with st.expander("Plain text"):
                    plain = "".join(t["token"] for t in tokens)
                    st.text(plain)

                with st.expander("Token details"):
                    for t in tokens:
                        prob = t["prob"]
                        flag = " !!!" if prob >= threshold else ""
                        st.text(f"{t['token']:>20s}  prob={prob:.4f}{flag}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the backend. Make sure the Modal backend is deployed.\n\n"
                    f"Expected URL: `{model_config['url']}`\n\n"
                    "Set the backend URL env var in your `.env` file."
                )
            except requests.exceptions.Timeout:
                st.error(
                    "Request timed out. The model may still be loading (cold start can take 3-10 minutes).\n\n"
                    "Try again in a few minutes."
                )
            except Exception as e:
                st.error(f"Error: {e}")

st.markdown("---")
with st.expander("Example output (no backend needed)"):
    example_tokens = [
        {"token": "Quantum", "prob": 0.03},
        {"token": " computing", "prob": 0.02},
        {"token": " was", "prob": 0.01},
        {"token": " first", "prob": 0.04},
        {"token": " proposed", "prob": 0.05},
        {"token": " by", "prob": 0.02},
        {"token": " Richard", "prob": 0.12},
        {"token": " Feynman", "prob": 0.08},
        {"token": " in", "prob": 0.01},
        {"token": " 1965", "prob": 0.82},
        {"token": " at", "prob": 0.03},
        {"token": " MIT", "prob": 0.71},
        {"token": ".", "prob": 0.01},
    ]
    html = render_scored_tokens(example_tokens)
    st.markdown(html, unsafe_allow_html=True)
    st.caption("Note: '1965' and 'MIT' are flagged -- Feynman's lecture was in 1981, and he was at Caltech.")
