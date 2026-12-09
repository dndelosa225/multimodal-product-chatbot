"""Small tests that run without the real index or an API key."""

import unittest

from src.backend import ShoppingBackend
from src.llm import LLMClient


PRODUCTS = [
    {
        "name": "Bamboo Cruiser Longboard",
        "leaf_category": "Longboards",
        "price": 59.99,
        "about": "A bamboo longboard designed for cruising.",
        "url": "https://example.com/longboard",
        "image_file": "images/1.jpg",
        "score": 0.91,
    }
]


def fake_retrieve(query_text=None, query_image=None, k=5):
    return PRODUCTS[:k], "image" if query_image is not None else "text"


class BackendTests(unittest.TestCase):
    def setUp(self):
        disabled_client = LLMClient(api_key=None, model=None)
        self.backend = ShoppingBackend(
            retrieve_fn=fake_retrieve,
            thresholds={"text": {"threshold": 0.5}, "image": {"threshold": 0.5}},
            llm_client=disabled_client,
        )

    def test_empty_input(self):
        result = self.backend.answer()
        self.assertEqual(result["mode"], "empty")

    def test_text_question_returns_products(self):
        result = self.backend.answer("Show me a bamboo longboard")
        self.assertEqual(result["products"][0]["name"], "Bamboo Cruiser Longboard")
        self.assertFalse(result["low_confidence"])
        self.assertIn("Bamboo Cruiser Longboard", result["answer"])

    def test_followup_reuses_products(self):
        self.backend.answer("Show me a bamboo longboard")
        result = self.backend.answer("Which one is cheapest?")
        self.assertEqual(result["mode"], "follow-up")


if __name__ == "__main__":
    unittest.main()
