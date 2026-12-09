"""Main back-end interface used by the Streamlit UI."""

import math

from .llm import LLMClient, generate_answer


def _safe_value(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _records(results):
    """Accept a pandas DataFrame or a list of dictionaries."""
    if hasattr(results, "to_dict"):
        records = results.to_dict(orient="records")
    else:
        records = [dict(row) for row in results]
    return [{key: _safe_value(value) for key, value in row.items()} for row in records]


def _default_followup(question):
    words = (question or "").lower()
    phrases = (
        "which one",
        "which is",
        "cheapest",
        "the first",
        "the second",
        "compare them",
        "what about it",
    )
    return any(phrase in words for phrase in phrases)


class ShoppingBackend:
    """Connect retrieval, confidence checking, prompting, and conversation memory."""

    def __init__(
        self,
        retrieve_fn,
        thresholds,
        *,
        followup_fn=None,
        llm_client=None,
        prompt_style="few-shot",
        context_k=5,
        max_history_turns=3,
    ):
        self.retrieve_fn = retrieve_fn
        self.thresholds = thresholds
        self.followup_fn = followup_fn or _default_followup
        self.llm_client = llm_client or LLMClient()
        self.prompt_style = prompt_style
        self.context_k = context_k
        self.max_history_turns = max_history_turns
        self.history = []
        self.last_products = None

    def reset(self):
        self.history = []
        self.last_products = None

    def _low_confidence(self, mode, top_score):
        threshold = self.thresholds.get(mode, {}).get("threshold")
        return threshold is not None and top_score < float(threshold)

    def answer(self, question="", image=None):
        """Return a UI-friendly dictionary with answer, products, and status."""
        question = (question or "").strip()
        if not question and image is None:
            return {
                "answer": "Please type a question or upload a product photo.",
                "products": [],
                "mode": "empty",
                "low_confidence": False,
                "top_score": None,
            }

        followup = (
            image is None
            and self.last_products is not None
            and self.followup_fn(question)
        )

        if followup:
            products = self.last_products
            mode = "follow-up"
            top_score = products[0].get("score") if products else None
            low_confidence = False
        else:
            results, mode = self.retrieve_fn(
                query_text=question or None,
                query_image=image,
                k=self.context_k,
            )
            products = _records(results)
            if not products:
                return {
                    "answer": "I could not find a matching product.",
                    "products": [],
                    "mode": mode,
                    "low_confidence": True,
                    "top_score": None,
                }
            top_score = float(products[0]["score"])
            low_confidence = self._low_confidence(mode, top_score)
            self.last_products = products

        prompt_question = question or (
            "Identify the product in the uploaded photo. Explain what it is used "
            "for and give its price and category when those details are available."
        )
        recent_history = self.history[-2 * self.max_history_turns :]
        answer_text = generate_answer(
            prompt_question,
            products,
            client=self.llm_client,
            prompt_style=self.prompt_style,
            history=recent_history,
            low_confidence=low_confidence,
            image_query=image is not None and not followup,
        )

        self.history.extend(
            [
                {
                    "role": "user",
                    "content": question or "[User uploaded a product photo]",
                },
                {"role": "assistant", "content": answer_text},
            ]
        )

        return {
            "answer": answer_text,
            "products": products,
            "mode": mode,
            "low_confidence": low_confidence,
            "top_score": round(top_score, 3) if top_score is not None else None,
        }


def create_backend():
    """Create the production back end after the retrieval owner adds retriever.py."""
    try:
        from .retriever import THRESH, is_followup, retrieve_final
    except ImportError as error:
        raise ImportError(
            "src/retriever.py is missing. Ask the retrieval teammate to push the "
            "file that exposes retrieve_final, THRESH, and is_followup."
        ) from error

    return ShoppingBackend(
        retrieve_fn=retrieve_final,
        thresholds=THRESH,
        followup_fn=is_followup,
    )
