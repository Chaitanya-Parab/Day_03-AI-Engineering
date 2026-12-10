"""A beginner-friendly Streamlit interface for Mini GPT text generation."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from generate import generate_text, load_checkpoint
from model import MiniGPT
from tokenizer import WordTokenizer

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "model" / "mini_gpt.pt"


@st.cache_resource(show_spinner=False)
def _load_cached_model(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
) -> tuple[MiniGPT, WordTokenizer]:
    if Path(checkpoint_path).stat().st_mtime_ns != checkpoint_mtime_ns:
        raise RuntimeError("Checkpoint changed while loading; please generate again.")
    return load_checkpoint(checkpoint_path)


def main() -> None:
    st.set_page_config(
        page_title="Mini GPT – Next Word Predictor",
        page_icon="🧠",
        layout="centered",
    )
    st.title("Mini GPT – Next Word Predictor")
    st.caption(
        "A tiny decoder-only Transformer trained from scratch on the sample corpus."
    )

    if not CHECKPOINT_PATH.is_file():
        st.info("No trained checkpoint found. From this folder, run `python train.py` first.")

    starting_text = st.text_input(
        "Starting sentence",
        placeholder="The baker opens the shop",
        help="Words outside the training vocabulary are represented as <unk>.",
    )
    controls = st.columns(2)
    with controls[0]:
        num_words = st.slider(
            "Number of words to generate",
            min_value=1,
            max_value=50,
            value=12,
        )
    with controls[1]:
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=2.0,
            value=0.8,
            step=0.1,
            help="Lower values are more predictable; higher values are more varied.",
        )

    if st.button("Generate", type="primary", use_container_width=True):
        st.session_state.pop("generated_text", None)
        if not starting_text.strip():
            st.warning("Enter a starting sentence before generating text.")
        elif not CHECKPOINT_PATH.is_file():
            st.error("Checkpoint not found. Run `python train.py` before using the app.")
        else:
            with st.spinner("Generating text..."):
                try:
                    checkpoint_mtime_ns = CHECKPOINT_PATH.stat().st_mtime_ns
                    model, tokenizer = _load_cached_model(
                        str(CHECKPOINT_PATH),
                        checkpoint_mtime_ns,
                    )
                    generated_text = generate_text(
                        model,
                        tokenizer,
                        starting_text,
                        num_words=num_words,
                        temperature=temperature,
                    )
                except FileNotFoundError:
                    st.error("Checkpoint not found. Run `python train.py` before using the app.")
                except (RuntimeError, ValueError) as error:
                    st.error(f"Could not generate text: {error}")
                else:
                    st.session_state["generated_text"] = generated_text

    generated_text = st.session_state.get("generated_text")
    if generated_text:
        st.subheader("Generated text")
        st.text_area(
            "Output",
            value=generated_text,
            height=150,
            disabled=True,
            label_visibility="collapsed",
        )

    st.caption("This model only learns from the text in `data/training.txt`.")


if __name__ == "__main__":
    main()
