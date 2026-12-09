# Multimodal Product Chatbot Back-End Handoff

This package contains the LLM side of the final project. The retrieval teammate's
code finds products. This package converts those products into a grounded answer.

## Who owns what

- Back-end owner: `src/prompts.py`, `src/llm.py`, `src/backend.py`, prompt tests,
  answer-quality evaluation, and the LLM setup instructions.
- Retrieval code: `src/retriever.py`, extracted from the completed project notebook.
  The shared Drive continues to hold its large artifacts.
- UI owner: Streamlit `app.py`, page layout, chat box, image uploader, product
  cards, and displaying the dictionary returned by `ShoppingBackend.answer()`.

Streamlit is a Python tool for building the webpage. The UI teammate owns that
file. The back-end owner only supplies the function that the webpage calls.

## Repository folders

From the repository's top-level folder, create the folders with:

```bash
mkdir -p src tests results notebooks
```

Copy this package's `src` and `tests` folders into those folders. Merge the three
lines in `requirements-backend.txt` into the repository's existing
`requirements.txt`.

The included `src/retriever.py` exposes:

```python
retrieve_final(query_text=None, query_image=None, k=5)
THRESH
is_followup(text)
```

## Shared Drive files

Large files stay in Google Drive, following the existing `.gitignore`:

```text
Final_Project/
├── images.tar
└── indices/
    ├── final_config.json
    ├── catalogue.csv
    ├── fused_final_clip-vit-large-patch14.index
    └── thresholds_...json
```

Do not commit API keys, `.streamlit/secrets.toml`, product photos, embeddings,
model downloads, `.npy`, `.npz`, `.tar`, or `.index` files.

## Configure the LLM

Choose the hosted open-source Llama or Mixtral model approved by the team. Set
these values locally using the provider's instructions:

```text
LLM_API_KEY
LLM_BASE_URL
LLM_MODEL
```

`LLM_BASE_URL` is optional only when the chosen provider uses the default OpenAI
client endpoint. Never paste the key into Python code or GitHub.

## Test the package

The small tests do not need the real index or an API key:

```bash
python -m unittest discover -s tests
```

After the retrieval file and Drive artifacts are ready, test the real back end:

```python
from src.backend import create_backend

backend = create_backend()
result = backend.answer("Show me a bamboo longboard")

print(result["answer"])
print(result["products"])
print(result["low_confidence"])
```

The UI teammate uses the same `backend.answer(question, image)` call.

## Remaining back-end work

1. Add the chosen provider's secret values outside GitHub.
2. Arrange the shared Drive files as shown in `START_HERE.md`.
3. Run the real text, image, and text-plus-image sanity checks.
4. Complete the handoff notebook's context-size and prompt-style comparison.
5. Save the small result CSVs under `results/`, because `indices/` is ignored.
6. Rate 25 to 40 answers from 1 to 5 for relevance and grounding.
7. Set the winning `context_k` and `prompt_style` when creating the back end.
8. Push the code, completed notebook, small result CSVs, and documentation on a
   branch for team review.

## Suggested Git commands

Replace `main` if the team uses another main branch.

```bash
git pull origin main
git checkout -b llm-backend
git status
git add src tests requirements.txt BACKEND_HANDOFF.md
git commit -m "Add grounded LLM back end"
git push -u origin llm-backend
```

Review `git status` before committing. It should not list secrets or large model,
image, embedding, or index files.
