import argparse
import os
import numpy as np
import yaml
from torch_geometric.datasets import KarateClub

from src.train import train_node2vec
from src.visualize import reduce_tsne, build_comparison_figure
from src.evaluate import binary_labels, compute_silhouette, print_comparison


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path="config.yaml"):
    cfg = load_config(config_path)

    # --- Load dataset ---
    dataset = KarateClub()
    data = dataset[0]
    labels = data.y.numpy()

    print("=" * 50)
    print("Karate Club Dataset Info")
    print("=" * 50)
    print(f"  Nodes : {data.num_nodes}")
    print(f"  Edges : {data.num_edges}")
    for label in data.y.unique():
        count = (data.y == label).sum().item()
        print(f"  Community {label.item()}: {count} members")

    n2v_cfg = cfg["node2vec"]
    experiments = cfg["experiments"]
    tsne_cfg = cfg["tsne"]

    # --- Train ---
    embeddings_list = []
    for exp in experiments:
        print(f"\n{'='*50}")
        print(f"Experiment: {exp['description']}")
        print("=" * 50)
        emb = train_node2vec(
            data.edge_index, data.num_nodes,
            p=exp["p"], q=exp["q"],
            embedding_dim=n2v_cfg["embedding_dim"],
            walk_length=n2v_cfg["walk_length"],
            context_size=n2v_cfg["context_size"],
            walks_per_node=n2v_cfg["walks_per_node"],
            num_epochs=n2v_cfg["num_epochs"],
            lr=n2v_cfg["lr"],
            batch_size=n2v_cfg["batch_size"],
        )
        print(f"  Embedding shape: {emb.shape}")
        embeddings_list.append(emb)

    # --- t-SNE ---
    print("\nRunning t-SNE dimensionality reduction...")
    tsne_results = [
        reduce_tsne(emb, **tsne_cfg) for emb in embeddings_list
    ]
    print("t-SNE complete.")

    # --- Visualize ---
    fig = build_comparison_figure(tsne_results, labels, experiments)

    out_cfg = cfg.get("output", {})
    if out_cfg.get("save_html"):
        os.makedirs("outputs", exist_ok=True)
        fig.write_html(out_cfg["html_path"])
        print(f"\nPlot saved to {out_cfg['html_path']}")

    fig.show()

    # --- Evaluate ---
    bin_labels = binary_labels(labels)
    results = [
        {"name": exp["description"], "score": compute_silhouette(emb, bin_labels)}
        for exp, emb in zip(experiments, embeddings_list)
    ]
    print_comparison(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Node2Vec parameter comparison on Karate Club")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()
    main(args.config)
