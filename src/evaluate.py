import numpy as np
from sklearn.metrics import silhouette_score


def binary_labels(labels):
    """Collapse 4-class Karate Club labels into 2 factions (Mr. Hi vs Officer)."""
    return (labels >= 2).astype(int)


def compute_silhouette(embeddings, labels):
    return silhouette_score(embeddings, labels)


def print_comparison(results):
    """
    results: list of dicts with 'name' and 'score'
    """
    print("=" * 50)
    print("Silhouette Score Comparison (higher is better)")
    print("=" * 50)
    for r in results:
        print(f"  {r['name']}: {r['score']:.4f}")

    best = max(results, key=lambda r: r['score'])
    print(f"\n  → Best: {best['name']} ({best['score']:.4f})")
