"""
Streamlit interactive demo for FinTech AI Agent Intent Router.

Run locally after training (or pointing to a Hugging Face Hub model ID):
    streamlit run app.py
"""

import os
import pandas as pd
import streamlit as st

from router import DEFAULT_MODEL_PATH, DEFAULT_THRESHOLD, IntentRouter, TOOL_DESCRIPTIONS

st.set_page_config(
    page_title="FinTech AI Agent Intent Router",
    page_icon="🤖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .tool-badge {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 0.5rem;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .badge-ok { background-color: #064e3b; color: #ecfdf5; border: 1px solid #10b981; }
    .badge-esc { background-color: #78350f; color: #fffbeb; border: 1px solid #f59e0b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading DistilBERT intent router...")
def load_router(model_source: str) -> IntentRouter:
    return IntentRouter(model_name_or_path=model_source)


st.title("FinTech AI Agent Intent Router")
st.caption(
    "Fine-tuned DistilBERT (PyTorch + Hugging Face Transformers) classifying 77 banking intents "
    "into structured Agent Tool Calls with confidence-based human escalation."
)

with st.sidebar:
    st.header("Router Configuration")
    default_src = os.getenv("MODEL_NAME_OR_PATH", DEFAULT_MODEL_PATH)
    model_source = st.text_input(
        "Model path or Hugging Face Hub ID",
        value=default_src,
        help="Path to ./fintech_intent_router_best saved from Colab or your HF Hub repo ID.",
    )
    threshold = st.slider(
        "Confidence Escalation Threshold",
        min_value=0.30,
        max_value=0.95,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        help="Queries scoring below this confidence are routed to escalate_to_human_agent.",
    )
    top_k = st.slider("Top-K Intents to Display", min_value=3, max_value=7, value=5)

    st.divider()
    st.subheader("Available Agent Tools")
    for tool_name, desc in TOOL_DESCRIPTIONS.items():
        st.markdown(f"**`{tool_name}`** — {desc}")

# Sample query buttons
st.markdown("**Try a sample customer query:**")
samples = [
    "My card still hasn't arrived after two weeks",
    "I was charged twice for the same coffee shop order",
    "How do I convert USD to EUR with lower fees?",
    "I forgot my passcode and can't log in",
    "I transferred money yesterday and my balance didn't update",
    "Something feels wrong, I need help",
]
if "query_text" not in st.session_state:
    st.session_state["query_text"] = samples[0]

cols = st.columns(3)
for idx, s in enumerate(samples):
    if cols[idx % 3].button(s, use_container_width=True, key=f"sample_{idx}"):
        st.session_state["query_text"] = s

query = st.text_area(
    "Customer message",
    value=st.session_state["query_text"],
    height=90,
    placeholder="Enter a retail banking customer inquiry...",
)

run_btn = st.button("Route to Agent Tool", type="primary")

if run_btn or query.strip():
    model_exists_locally = os.path.isdir(model_source)
    looks_like_hf_id = "/" in model_source and not model_source.startswith(".")

    if not model_exists_locally and not looks_like_hf_id:
        st.warning(
            f"Local model folder `{model_source}` was not found yet. "
            "Run `fintech_intent_router_dl.ipynb` on Google Colab to generate "
            "`./fintech_intent_router_best`, or enter a public Hugging Face Hub model ID in the sidebar."
        )
    elif not query.strip():
        st.info("Please enter a customer query above.")
    else:
        try:
            router = load_router(model_source)
            result = router.route(query, threshold=threshold, top_k=top_k)

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Intent", result["predicted_intent"])
            m2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
            m3.metric(
                "Routing Decision",
                "Human Escalation" if result["escalated_to_human"] else "Automated Tool Call",
            )

            badge_cls = "badge-esc" if result["escalated_to_human"] else "badge-ok"
            st.markdown(
                f'Selected Tool: <span class="tool-badge {badge_cls}">{result["routed_tool"]}</span>',
                unsafe_allow_html=True,
            )
            st.write(result["tool_description"])

            left, right = st.columns([1.2, 1])
            with left:
                st.subheader(f"Top-{top_k} Intent Probabilities")
                df = pd.DataFrame(result["top_k_candidates"]).set_index("intent")
                st.bar_chart(df["confidence"])
            with right:
                st.subheader("Structured Tool-Call Payload (JSON)")
                st.json(result)

        except Exception as exc:
            st.error(f"Could not load model or run inference: {exc}")
