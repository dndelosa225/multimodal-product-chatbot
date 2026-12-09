"""Final multimodal product retriever extracted from the project notebook.

Large data artifacts remain outside Git. Set PROJECT_DATA_DIR to the shared
Google Drive project folder or to an equivalent local folder before importing
this module.
"""

import json
import os
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DATA_DIR = Path(os.getenv("PROJECT_DATA_DIR", ".")).expanduser()
INDEX_DIR = PROJECT_DATA_DIR / "indices"
IMAGE_DIR = Path(os.getenv("PRODUCT_IMAGE_DIR", PROJECT_DATA_DIR / "images"))
IMAGE_ARCHIVE = PROJECT_DATA_DIR / "images.tar"

DEFAULT_THRESHOLDS = {
    "text": {"threshold": 7.3044, "top1_acc": 0.950, "wrong_caught": 0.267},
    "image": {"threshold": 0.7617, "top1_acc": 0.933, "wrong_caught": 0.500},
    "text+image": {"threshold": 0.7315, "top1_acc": 0.957, "wrong_caught": 0.615},
}


def _first_existing(*paths):
    for path in paths:
        path = Path(path)
        if path.exists():
            return path
    return Path(paths[0])


CONFIG_PATH = _first_existing(
    INDEX_DIR / "final_config.json",
    PROJECT_DATA_DIR / "final_config.json",
    PROJECT_DATA_DIR / "final_config(1).json",
)
CATALOGUE_PATH = _first_existing(
    INDEX_DIR / "catalogue.csv",
    PROJECT_DATA_DIR / "catalogue.csv",
    PROJECT_DATA_DIR / "catalogue(1).csv",
)


def _load_thresholds():
    configured = os.getenv("RETRIEVAL_THRESHOLDS_PATH")
    candidates = [Path(configured)] if configured else []
    candidates.extend(INDEX_DIR.glob("thresholds_*.json"))
    candidates.append(PROJECT_DATA_DIR / "config" / "retrieval_thresholds.json")
    for path in candidates:
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                return json.load(stream)
    return DEFAULT_THRESHOLDS


THRESH = _load_thresholds()


def _required(path, label):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}. Follow START_HERE.md to arrange the "
            "Google Drive artifacts."
        )
    return path


def _extract_images():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if any(IMAGE_DIR.iterdir()):
        return
    _required(IMAGE_ARCHIVE, "product image archive")
    with tarfile.open(IMAGE_ARCHIVE) as archive:
        archive.extractall(IMAGE_DIR)


def _l2(values):
    denominator = np.linalg.norm(values, axis=-1, keepdims=True).clip(1e-12)
    return values / denominator


GENERIC_WORDS = {
    "what", "whats", "is", "this", "that", "these", "those", "the", "a",
    "an", "it", "its", "product", "item", "thing", "photo", "picture",
    "pic", "image", "how", "do", "does", "i", "use", "used", "usage",
    "can", "you", "identify", "tell", "me", "about", "describe", "name",
    "of", "and", "are", "to", "please", "show", "in", "uploaded", "above",
    "which", "kind", "type", "for", "work", "works", "my", "who", "makes",
    "brand", "price", "cost", "much", "called", "s",
}

FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|them|they|those|these|compare|cheaper|cheapest|which one|"
    r"the other|both|the first one|the second one|top two)\b",
    re.IGNORECASE,
)


def is_generic(text):
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return not [token for token in tokens if token not in GENERIC_WORDS]


def is_followup(text):
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return is_generic(text) or (
        bool(FOLLOWUP_PATTERN.search(text or "")) and len(tokens) <= 8
    )


class ProductRetriever:
    """Load the saved CLIP/FAISS stack and retrieve matching products."""

    def __init__(self):
        import faiss
        import torch
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder
        from transformers import CLIPModel, CLIPProcessor

        _required(CONFIG_PATH, "final configuration")
        _required(CATALOGUE_PATH, "catalogue")
        with CONFIG_PATH.open(encoding="utf-8") as stream:
            self.config = json.load(stream)

        self.model_name = self.config["clip_model"]
        model_tag = self.model_name.split("/")[-1]
        self.index_path = _first_existing(
            INDEX_DIR / f"fused_final_{model_tag}.index",
            PROJECT_DATA_DIR / f"fused_final_{model_tag}.index",
            PROJECT_DATA_DIR / f"fused_final_{model_tag}(1).index",
        )
        _required(self.index_path, "final FAISS index")

        _extract_images()
        self.catalogue = pd.read_csv(CATALOGUE_PATH)
        for column in ("about", "category", "leaf_category", "embed_text"):
            self.catalogue[column] = self.catalogue[column].fillna("").astype(str)

        image_column = (
            self.catalogue["image_file"]
            if "image_file" in self.catalogue
            else self.catalogue["image_path"]
        )
        self.catalogue["image_file"] = [
            str(IMAGE_DIR / Path(str(value)).name) for value in image_column
        ]

        self.names = self.catalogue["name"].astype(str).to_numpy()
        self.about = self.catalogue["about"].astype(str).to_numpy()
        self.leaf = self.catalogue["leaf_category"].astype(str).to_numpy()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.index = faiss.read_index(str(self.index_path))
        if self.index.ntotal != len(self.catalogue):
            raise ValueError("The FAISS index and catalogue come from different runs.")
        self.fused_vectors = self.index.reconstruct_n(0, self.index.ntotal)

        self.clip = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        if self.fused_vectors.shape[1] != self.clip.config.projection_dim:
            raise ValueError("The FAISS index was built with a different CLIP model.")

        tokenize = self._tokenize
        self.bm25 = BM25Okapi(
            [tokenize(name + " " + description) for name, description in zip(self.names, self.about)]
        )
        self.cross_encoder = None
        if self.config.get("rerank", True):
            self.cross_encoder = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                device=self.device,
            )

    @staticmethod
    def _tokenize(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def _embed_text(self, text):
        import torch

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)
        with torch.no_grad():
            pooled = self.clip.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            ).pooler_output
            values = self.clip.text_projection(pooled).float().cpu().numpy()
        return _l2(values).astype("float32")

    def _embed_image(self, image):
        import torch

        inputs = self.processor(images=[image.convert("RGB")], return_tensors="pt").to(self.device)
        with torch.no_grad():
            pooled = self.clip.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
            values = self.clip.visual_projection(pooled).float().cpu().numpy()
        return _l2(values).astype("float32")

    @staticmethod
    def _rank(scores):
        return np.argsort(np.argsort(-scores))

    def typed_search(self, question, k=5):
        dense = (self._embed_text(question) @ self.fused_vectors.T)[0]
        keyword = self.bm25.get_scores(self._tokenize(question))
        rrf_k = self.config.get("rrf_k", 60)
        combined = 1 / (rrf_k + self._rank(dense)) + 1 / (rrf_k + self._rank(keyword))
        pool_size = self.config.get("rerank_pool", 30)
        candidates = np.argsort(-combined)[:pool_size]

        if self.cross_encoder is not None:
            pairs = [
                (
                    question,
                    f"{self.names[index]}. {self.leaf[index]}. {self.about[index][:300]}",
                )
                for index in candidates
            ]
            scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
            order = np.argsort(-scores)[:k]
            candidates = candidates[order]
            scores = scores[order]
        else:
            candidates = candidates[:k]
            scores = combined[candidates]

        results = self.catalogue.iloc[candidates].copy()
        results["score"] = scores
        return results

    def retrieve(self, query_text=None, query_image=None, k=5):
        if query_image is None:
            if not query_text:
                raise ValueError("A text question or image is required.")
            return self.typed_search(query_text, k=k), "text"

        query_parts = [self._embed_image(query_image)]
        use_text = bool(query_text) and not is_generic(query_text)
        if use_text:
            query_parts.append(self._embed_text(query_text))
        query = _l2(np.mean(query_parts, axis=0)).astype("float32")
        scores = (query @ self.fused_vectors.T)[0]
        top = np.argsort(-scores)[:k]
        results = self.catalogue.iloc[top].copy()
        results["score"] = scores[top]
        return results, "text+image" if use_text else "image"


_RETRIEVER = None


def get_retriever():
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = ProductRetriever()
    return _RETRIEVER


def retrieve_final(query_text=None, query_image=None, k=5):
    """Public function called by the LLM back end and Streamlit UI."""
    return get_retriever().retrieve(query_text=query_text, query_image=query_image, k=k)
