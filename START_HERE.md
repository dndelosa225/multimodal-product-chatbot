# Start Here

You already supplied the final-project materials. You do not need to understand
or upload every large data file to GitHub.

## Your job

Push the code in `src/`, the small `config/` file, the tests, and the written
instructions to the team's Multimodal Product Chatbot repository.

Your code receives a question or photo, retrieves products, sends those products
to the chosen open-source LLM, and returns an answer for the UI.

## Your UI teammate's job

The UI teammate writes `app.py` with Streamlit. Streamlit creates the webpage,
including the chat box, image-upload button, product cards, and colors. Their code
calls:

```python
from src.backend import create_backend

backend = create_backend()
result = backend.answer(question, image)
```

You do not need to design the Streamlit webpage.

## Google Drive files

Keep these files in the shared Drive project folder:

```text
images.tar
indices/final_config.json
indices/catalogue.csv
indices/fused_final_clip-vit-large-patch14.index
```

The attached files with `(1)` in their names contain the same items. Rename and
place them as shown above in Drive. The threshold values were recovered from the
saved notebook output and are included in `config/retrieval_thresholds.json`.

The `.npy` and `.npz` files are experiment and embedding caches. The final
back end does not require them. The raw Amazon CSV and `products.csv` are source
data. The final back end uses `catalogue.csv` instead.

## One question for your team

Ask only this:

> Which hosted open-source model and provider are we using for the final chatbot,
> and what environment-variable names should hold its API key, base URL, and model name?

This package expects `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`. The actual
secret values stay outside GitHub.

## Code to push

```text
src/__init__.py
src/retriever.py
src/prompts.py
src/llm.py
src/backend.py
config/retrieval_thresholds.json
tests/test_backend.py
START_HERE.md
BACKEND_HANDOFF.md
```

Merge `requirements-backend.txt` into the repository's `requirements.txt`.
