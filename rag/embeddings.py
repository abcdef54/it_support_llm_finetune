from __future__ import annotations

from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

from rag import config as C


class BGEEmbeddings(HuggingFaceEmbeddings):
    """BGE embedding model with query instruction support."""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(C.QUERY_INSTRUCTION + text)


def get_embeddings(
    root=C.PROJECT_ROOT,
    device: str | None = None,
    batch_size: int = C.EMBEDDING_BATCH_SIZE,
) -> BGEEmbeddings:
    """Create an accelerated BGE embedding instance with FP16 and batching."""
    import torch

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    local = Path(root) / C.EMBEDDING_LOCAL
    use_local = local.exists()
    model_name = str(local) if use_local else C.EMBEDDING_MODEL

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if str(resolved_device).startswith("cuda") else torch.float32

    model_kwargs = {"device": resolved_device, "model_kwargs": {"torch_dtype": dtype}}
    if not use_local:
        # Pin the remote model to the revision the index/benchmark config claims.
        model_kwargs["revision"] = C.EMBEDDING_REVISION

    return BGEEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
    )


class Embedder:
    """LangChain-backed embedding wrapper for backward compatibility."""

    def __init__(self, root=C.PROJECT_ROOT, *, device=None, batch_size=C.EMBEDDING_BATCH_SIZE):
        self.embeddings = get_embeddings(root, device=device, batch_size=batch_size)
        self.dimension = 768
        self.batch_size = batch_size
        self.truncated_documents = 0
        self.truncated_queries = 0
        self.last_truncation_flags = []

    def encode(self, texts: list[str], *, query: bool = False):
        import numpy as np

        if isinstance(texts, (str, bytes)):
            raise ValueError("texts must be a sequence of strings")
        texts = list(texts)
        if not all(isinstance(text, str) for text in texts):
            raise ValueError("texts must be a sequence of strings")
        self.last_truncation_flags = [False] * len(texts)
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if query:
            vectors = np.array([self.embeddings.embed_query(t) for t in texts], dtype=np.float32)
        else:
            vectors = np.array(self.embeddings.embed_documents(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an unexpected number of vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def close(self):
        pass
