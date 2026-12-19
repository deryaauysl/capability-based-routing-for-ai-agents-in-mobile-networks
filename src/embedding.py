"""Text -> normalized embedding vectors, cached to data/embeddings.npz.

An agent's *address* is the unit-length embedding of its capability text.
Because all vectors are normalized, cosine similarity is just a dot product.

Run directly to build the cache and print the no-network upper-bound accuracy:
    python -m src.embedding
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402


def load_dataset():
    """Return (capabilities, requests) as lists of dicts from data/."""
    with open(config.CAPABILITIES_FILE) as f:
        capabilities = json.load(f)
    with open(config.REQUESTS_FILE) as f:
        requests = json.load(f)
    return capabilities, requests


def _encode(texts):
    """Encode a list of sentences into unit-length vectors (one row per sentence)."""
    from sentence_transformers import SentenceTransformer  # slow import, only when needed
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def load_embeddings():
    """Return dict with capability/request ids, texts and normalized vectors.

    Uses the cache if it exists and was built from exactly the same texts and model;
    otherwise re-encodes and rewrites the cache.
    """
    capabilities, requests = load_dataset()
    cap_texts = [c["text"] for c in capabilities]
    req_texts = [r["text"] for r in requests]

    if os.path.exists(config.EMBEDDINGS_CACHE):
        cache = np.load(config.EMBEDDINGS_CACHE, allow_pickle=False)
        if (str(cache["model"]) == config.EMBEDDING_MODEL
                and list(cache["cap_texts"]) == cap_texts
                and list(cache["req_texts"]) == req_texts):
            return {k: cache[k] for k in cache.files}

    vectors = _encode(cap_texts + req_texts)
    data = {
        "model": np.array(config.EMBEDDING_MODEL),
        "cap_ids": np.array([c["id"] for c in capabilities]),
        "cap_texts": np.array(cap_texts),
        "cap_vecs": vectors[:len(cap_texts)].astype(np.float32),
        "req_texts": np.array(req_texts),
        "req_targets": np.array([r["target"] for r in requests]),
        "req_vecs": vectors[len(cap_texts):].astype(np.float32),
    }
    np.savez(config.EMBEDDINGS_CACHE, **data)
    return data


def upper_bound_accuracy(emb):
    """Fraction of requests whose most similar capability (over ALL agents,
    no network) is the correct one. This is the best any router can achieve."""
    sims = emb["req_vecs"] @ emb["cap_vecs"].T          # cosine similarity matrix
    predicted = emb["cap_ids"][np.argmax(sims, axis=1)]
    return float(np.mean(predicted == emb["req_targets"])), predicted, sims


if __name__ == "__main__":
    emb = load_embeddings()
    acc, predicted, sims = upper_bound_accuracy(emb)
    n = len(emb["req_targets"])
    print(f"Capabilities: {len(emb['cap_ids'])}, requests: {n}, "
          f"vector dim: {emb['cap_vecs'].shape[1]}")
    print(f"Cache: {config.EMBEDDINGS_CACHE}")
    print(f"No-network upper-bound accuracy: {acc * 100:.1f}% ({int(round(acc * n))}/{n})")

    wrong = np.where(predicted != emb["req_targets"])[0]
    if len(wrong):
        print("\nMisclassified requests:")
        for i in wrong:
            print(f"  [{emb['req_targets'][i]} -> {predicted[i]}] {emb['req_texts'][i]}")
