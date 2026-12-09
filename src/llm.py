"""LLM connection and grounded answer generation."""

import os

from .prompts import build_messages


class LLMClient:
    """Small wrapper for a hosted, OpenAI-compatible chat endpoint.

    Set LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL in the environment. The model
    should be the open-source Llama or Mixtral model chosen by the team.
    """

    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.model = model or os.getenv("LLM_MODEL")
        self.enabled = bool(self.api_key and self.model)
        self.client = None

        if self.enabled:
            from openai import OpenAI

            options = {"api_key": self.api_key}
            if self.base_url:
                options["base_url"] = self.base_url
            self.client = OpenAI(**options)

    def complete(self, messages):
        if not self.enabled:
            raise RuntimeError(
                "LLM is not configured. Set LLM_API_KEY, LLM_MODEL, and, when "
                "required by the provider, LLM_BASE_URL."
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=350,
        )
        return response.choices[0].message.content.strip()


def _display_price(product):
    price = product.get("price")
    if price in (None, "", "nan"):
        return "N/A"
    try:
        return f"${float(price):.2f}"
    except (TypeError, ValueError):
        return str(price)


def build_context(products):
    """Turn retrieved product dictionaries into numbered LLM context."""
    rows = []
    for number, product in enumerate(products, 1):
        rows.append(
            f"{number}. {product.get('name', 'Unknown product')} | "
            f"Category: {product.get('leaf_category') or product.get('category') or 'Unknown'} | "
            f"Price: {_display_price(product)} | "
            f"About: {str(product.get('about') or '')[:500]} | "
            f"URL: {product.get('url') or 'N/A'}"
        )
    return "\n".join(rows)


def extractive_fallback(products, low_confidence=False):
    """Return a basic answer when an API key is unavailable."""
    if not products:
        return "I could not find a matching product."

    product = products[0]
    beginning = "I am not certain this is the right product. " if low_confidence else ""
    details = str(product.get("about") or "No description is available.")[:300]
    return (
        f"{beginning}Best match: {product.get('name', 'Unknown product')} "
        f"({_display_price(product)}). {details}"
    )


def generate_answer(
    question,
    products,
    *,
    client=None,
    prompt_style="few-shot",
    history=None,
    low_confidence=False,
    image_query=False,
):
    """Generate an answer using only the retrieved product records."""
    client = client or LLMClient()
    if not client.enabled:
        return extractive_fallback(products, low_confidence=low_confidence)

    context = build_context(products)
    if image_query:
        context = "The records are ranked from best image match to worst.\n" + context
    if low_confidence:
        context += (
            "\n\nRetrieval confidence is low. Say that you are not certain and ask "
            "for a clearer photo, brand, model number, or more product details."
        )

    messages = build_messages(
        prompt_style,
        context,
        question,
        history=history,
    )
    return client.complete(messages)
