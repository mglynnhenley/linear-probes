"""Streamlit frontend for the hallucination probe demo."""

import os

import requests
import streamlit as st
from dotenv import load_dotenv

from app.components import render_legend, render_scored_tokens, render_stats

load_dotenv()

BACKEND_URL = os.environ.get("PROBE_BACKEND_URL", "https://YOUR_MODAL_URL.modal.run")

st.set_page_config(page_title="Hallucination Probe", layout="wide")
st.title("Hallucination Probe Demo")
st.caption("Real-time detection of hallucinated entities using linear probes on LLM hidden states")

with st.sidebar:
    st.header("Settings")
    max_tokens = st.slider("Max tokens", 64, 512, 256)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, step=0.1)
    threshold = st.slider("Hallucination threshold", 0.0, 1.0, 0.6, step=0.05)

    st.markdown("---")
    st.markdown(render_legend(), unsafe_allow_html=True)

prompt = st.text_area(
    "Enter a prompt:",
    value="Tell me about the history of quantum computing and its key milestones.",
    height=100,
)

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating..."):
            try:
                response = requests.post(
                    BACKEND_URL,
                    json={
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()

                tokens = data["tokens"]
                stats = data["stats"]

                st.markdown("### Generated Text")
                html = render_scored_tokens(tokens)
                st.markdown(html, unsafe_allow_html=True)

                st.markdown("---")
                st.markdown(render_stats(stats))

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
                    f"Expected URL: `{BACKEND_URL}`\n\n"
                    "Set `PROBE_BACKEND_URL` in your `.env` file."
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
