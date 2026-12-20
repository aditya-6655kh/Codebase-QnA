"""Local BGE inference, with window pooling for symbols longer than model input."""
import os
from pathlib import Path

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, device: str = "auto", cache: str = ".cache/models"):
        os.environ.setdefault("HF_HOME", str(Path(cache).resolve().parent / "huggingface"))
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        from sentence_transformers import SentenceTransformer

        selected = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if selected == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in the installed torch build; use cpu or auto.")
        self.model = SentenceTransformer(MODEL_NAME, device=selected,
                                         cache_folder=cache, trust_remote_code=False)
        if self.model.get_embedding_dimension() != 384:
            raise ValueError("BGE model must produce 384 dimensions.")
        self.device = selected

    def documents(self, texts: list[str]) -> np.ndarray:
        """Mean-pool overlapping token windows; retain one vector per AST chunk."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        tokenizer = self.model.tokenizer
        capacity = self.model.max_seq_length - tokenizer.num_special_tokens_to_add(False)
        stride = max(1, capacity - 48)
        pooled = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
            windows = []
            for start in range(0, max(1, len(ids)), stride):
                windows.append(tokenizer.decode(ids[start:start + capacity],
                                                 skip_special_tokens=True))
                if start + capacity >= len(ids):
                    break
            vectors = self.model.encode(windows, batch_size=8, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False)
            vector = np.asarray(vectors, dtype=np.float32).mean(axis=0)
            pooled.append(vector / max(float(np.linalg.norm(vector)), 1e-12))
        return np.asarray(pooled, dtype=np.float32)

    def query(self, text: str) -> np.ndarray:
        return self.model.encode(QUERY_PREFIX + text, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
