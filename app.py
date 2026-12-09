"""Streamlit UI for the Multimodal Product Chatbot.

Run from the repository's top-level folder:
    streamlit run app.py
"""

import os
from pathlib import Path

import streamlit as st
from PIL import Image

# --- Bridge Streamlit secrets into environment variables (must run BEFORE importing src) ---
for _key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "PROJECT_DATA_DIR"):
    try:
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
    except Exception:
        pass  # no secrets.toml: rely on normal environment variables

from src.backend import create_backend  # noqa: E402

st.set_page_config(page_title="Product Assistant", page_icon="🛍️", layout="wide")

SHOW_IMAGE_WORDS = ("show me", "picture", "photo of", "image of", "what does it look like")


# ---------------------------------------------------------------- helpers
def get_backend():
    """One backend per browser session (it stores that user's chat memory)."""
    if "backend" not in st.session_state:
        with st.spinner("Loading models and product index (first run can take a minute)..."):
            st.session_state.backend = create_backend()
    return st.session_state.backend


def show_product_card(product, rank):
    with st.container(border=True):
        image_path = product.get("image_file")
        if image_path and Path(str(image_path)).exists():
            st.image(str(image_path), use_container_width=True)
        st.markdown(f"**{rank}. {product.get('name', 'Unknown product')}**")
        category = product.get("leaf_category") or product.get("category")
        if category:
            st.caption(category)
        price = product.get("price")
        try:
            st.markdown(f"**${float(price):.2f}**")
        except (TypeError, ValueError):
            st.markdown("Price: N/A")
        about = str(product.get("about") or "")
        if about:
            with st.expander("Details"):
                st.write(about[:600])
        url = product.get("url")
        if url:
            st.link_button("View product", str(url))


def show_products(products, wants_picture=False):
    if not products:
        return
    if wants_picture:  # "show me a picture of X" -> large image of the top match
        top = products[0]
        path = top.get("image_file")
        if path and Path(str(path)).exists():
            st.image(str(path), caption=top.get("name"), width=300)
    with st.expander(f"Retrieved products ({len(products)})", expanded=not wants_picture):
        columns = st.columns(min(len(products), 5))
        for column, (rank, product) in zip(columns, enumerate(products, 1)):
            with column:
                show_product_card(product, rank)


def render_message(message):
    with st.chat_message(message["role"]):
        if message.get("user_image") is not None:
            st.image(message["user_image"], width=220)
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("low_confidence"):
                st.warning("I'm not fully sure about this match. A clearer photo, brand, or model number would help.")
            show_products(message.get("products", []), message.get("wants_picture", False))
            if message.get("mode"):
                st.caption(f"Mode: {message['mode']}"
                           + (f" | top score: {message['top_score']}" if message.get("top_score") is not None else ""))


# ---------------------------------------------------------------- state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛍️ Product Assistant")
    st.write("Ask about products by text, or upload a photo to identify one.")

    uploaded = st.file_uploader(
        "Upload a product photo",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"uploader_{st.session_state.uploader_key}",
    )
    pil_image = None
    if uploaded is not None:
        pil_image = Image.open(uploaded).convert("RGB")
        st.image(pil_image, caption="Your photo", use_container_width=True)
        st.caption("Type a question below, or just press Enter with a question like 'What is this?'")

    st.divider()
    st.markdown("**Try asking:**")
    st.markdown(
        "- What are the features of a bamboo longboard?\n"
        "- Compare these two products\n"
        "- Show me a picture of ...\n"
        "- (with photo) What is this and how do I use it?"
    )
    if st.button("🗑️ New conversation", use_container_width=True):
        st.session_state.messages = []
        if "backend" in st.session_state:
            st.session_state.backend.reset()
        st.session_state.uploader_key += 1
        st.rerun()

# ---------------------------------------------------------------- main chat
st.header("Multimodal Product Chatbot")

if not st.session_state.messages:
    st.info("👋 Hi! Ask a product question, or upload a photo in the sidebar and ask what it is.")

for message in st.session_state.messages:
    render_message(message)

question = st.chat_input("Ask about a product...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question, "user_image": pil_image}
    )
    render_message(st.session_state.messages[-1])

    try:
        backend = get_backend()
        with st.chat_message("assistant"):
            with st.spinner("Searching products..."):
                result = backend.answer(question, pil_image)
        lowered = question.lower()
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "products": result["products"],
                "mode": result["mode"],
                "low_confidence": result["low_confidence"],
                "top_score": result["top_score"],
                "wants_picture": any(w in lowered for w in SHOW_IMAGE_WORDS),
            }
        )
    except Exception as error:  # show a friendly error instead of a crash
        st.session_state.messages.append(
            {"role": "assistant", "content": f"Sorry, something went wrong: `{error}`"}
        )

    # Clear the uploaded photo after it's used so it isn't re-sent on the next question
    if pil_image is not None:
        st.session_state.uploader_key += 1
    st.rerun()
