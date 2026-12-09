"""Prompt templates for grounded product answers."""

ZERO_SHOT_SYSTEM = (
    "You are a shopping assistant. Answer the question using only the product "
    "records provided by the application."
)

GROUNDED_SYSTEM = """You are a helpful e-commerce shopping assistant.
Answer ONLY from the product records in CONTEXT. If the records do not contain an answer, say so.
Be concise. Mention exact product names and prices when they are available.
For comparisons, compare the products attribute by attribute.
If asked to show a product, say that the application is displaying its picture.
Never invent specifications, prices, links, availability, ratings, or policies."""

FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": (
            "CONTEXT:\n"
            "1. Acme Echo Mini | Category: Smart Speakers | Price: $49.99 | "
            "About: Voice assistant, 1.6-inch speaker, Bluetooth.\n\n"
            "QUESTION: What are the features of the Acme Echo Mini?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "The Acme Echo Mini costs $49.99 and includes a voice assistant, "
            "a 1.6-inch speaker, and Bluetooth."
        ),
    },
    {
        "role": "user",
        "content": (
            "CONTEXT:\n"
            "1. Trail Pro Backpack | Category: Backpacks | Price: $79.00 | "
            "About: 40-liter waterproof backpack.\n\n"
            "QUESTION: Does it have a laptop sleeve?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "The record says the Trail Pro Backpack is a 40-liter waterproof "
            "backpack, but it does not mention a laptop sleeve, so I cannot confirm that."
        ),
    },
]

MULTI_SHOT_MESSAGES = FEW_SHOT_MESSAGES + [
    {
        "role": "user",
        "content": (
            "CONTEXT:\n"
            "1. Junior Builder Set | Category: Building Toys | Price: $24.00 | "
            "About: 150 colorful pieces for ages 6 and older.\n"
            "2. First Blocks | Category: Building Toys | Price: $18.00 | "
            "About: 80 large blocks for ages 3 and older.\n\n"
            "QUESTION: Which set is cheaper and better for a four-year-old?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "First Blocks is cheaper at $18.00 and is listed for ages 3 and older, "
            "so it is the better match for a four-year-old. Junior Builder Set costs "
            "$24.00 and is listed for ages 6 and older."
        ),
    },
    {
        "role": "user",
        "content": (
            "CONTEXT:\n"
            "1. Kitchen Helper Mixer | Category: Stand Mixers | Price: $199.00 | "
            "About: Five-quart bowl with mixing and kneading attachments.\n\n"
            "QUESTION: What is this product used for?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "The Kitchen Helper Mixer costs $199.00. Its five-quart bowl and mixing "
            "and kneading attachments make it useful for mixing ingredients and kneading dough."
        ),
    },
    {
        "role": "user",
        "content": (
            "CONTEXT:\n"
            "1. City Fitness Band | Category: Activity Trackers | Price: N/A | "
            "About: Tracks steps and sleep.\n\n"
            "QUESTION: How much does it cost?"
        ),
    },
    {
        "role": "assistant",
        "content": "The record does not include a price for the City Fitness Band.",
    },
]

PROMPT_STYLES = ("zero-shot", "few-shot", "multi-shot")


def build_messages(style, context, question, history=None):
    """Build chat messages for one of the three required prompt styles."""
    if style not in PROMPT_STYLES:
        raise ValueError(f"Unknown prompt style: {style}")

    history = list(history or [])
    user_message = {
        "role": "user",
        "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}",
    }

    if style == "zero-shot":
        return [
            {"role": "system", "content": ZERO_SHOT_SYSTEM},
            *history,
            user_message,
        ]

    examples = FEW_SHOT_MESSAGES if style == "few-shot" else MULTI_SHOT_MESSAGES
    return [
        {"role": "system", "content": GROUNDED_SYSTEM},
        *examples,
        *history,
        user_message,
    ]
