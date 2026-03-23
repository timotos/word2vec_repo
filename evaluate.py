import argparse
import pickle
import numpy as np


def load_model(path: str):
    """
    :param path: path to pickled model file
    :return: (model, word2idx, idx2word) tuple
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["word2idx"], data["idx2word"]


def word_similarity_table(model, word2idx, idx2word, words, topn=8):
    """
    :param model: trained Word2Vec instance
    :param word2idx: vocabulary mapping
    :param idx2word: inverse vocabulary mapping
    :param words: list of probe words
    :param topn: number of neighbours per word
    """
    print("\n" + "=" * 60)
    print("  WORD SIMILARITY")
    print("=" * 60)
    for w in words:
        if w not in word2idx:
            print(f"  '{w}' not in vocabulary")
            continue
        nbrs = model.most_similar(w, word2idx, idx2word, topn=topn)
        row = ", ".join(f"{n} ({s:.3f})" for n, s in nbrs)
        print(f"  {w:12s} -> {row}")


def analogy_table(model, word2idx, idx2word, analogies):
    """
    :param model: trained Word2Vec instance
    :param word2idx: vocabulary mapping
    :param idx2word: inverse vocabulary mapping
    :param analogies: list of (a, b, c) tuples for a - b + c = ?
    """
    print("\n" + "=" * 60)
    print("  ANALOGIES  (a - b + c = ?)")
    print("=" * 60)
    for a, b, c in analogies:
        if any(w not in word2idx for w in [a, b, c]):
            print(f"  {a}-{b}+{c}: skipped (OOV)")
            continue
        results = model.analogy(a, b, c, word2idx, idx2word, topn=3)
        row = ", ".join(f"{w} ({s:.3f})" for w, s in results)
        print(f"  {a:8s} - {b:8s} + {c:8s} = {row}")


def plot_embeddings(model, word2idx, idx2word, words, method="pca"):
    """
    :param model: trained Word2Vec instance
    :param word2idx: vocabulary mapping
    :param idx2word: inverse vocabulary mapping
    :param words: list of words to plot
    :param method: dimensionality reduction method ("pca" or "tsne")
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot.")
        return

    ids = [word2idx[w] for w in words if w in word2idx]
    labels = [idx2word[i] for i in ids]
    vecs = model.W_in[ids]

    if method == "tsne":
        try:
            from sklearn.manifold import TSNE
            reduced = TSNE(n_components=2, random_state=42,
                           perplexity=min(30, len(ids) - 1)).fit_transform(vecs)
        except ImportError:
            print("sklearn not installed, falling back to PCA.")
            method = "pca"

    if method == "pca":
        vecs -= vecs.mean(axis=0)
        _, _, Vt = np.linalg.svd(vecs, full_matrices=False)
        reduced = vecs @ Vt[:2].T

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(reduced[:, 0], reduced[:, 1], s=10, alpha=0.6)
    for i, label in enumerate(labels):
        ax.annotate(label, reduced[i], fontsize=9, alpha=0.8)
    ax.set_title(f"Word embeddings ({method.upper()})")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    plt.tight_layout()
    plt.savefig("output/embeddings.png", dpi=150)
    print("Plot saved -> output/embeddings.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="output/model.pkl")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--method", default="pca", choices=["pca", "tsne"])
    args = parser.parse_args()

    model, word2idx, idx2word = load_model(args.model)
    print(f"Loaded model  |  vocab={len(word2idx):,}  dim={model.D}  neg={model.K}")

    word_similarity_table(model, word2idx, idx2word, [
        "king", "queen", "man", "woman",
        "paris", "london", "france", "dog",
        "science", "mathematics", "computer",
    ])

    analogy_table(model, word2idx, idx2word, [
        ("king", "man", "woman"),
        ("paris", "france", "london"),
        ("bigger", "big", "small"),
        ("walked", "walk", "run"),
    ])

    if args.plot:
        top_words = [idx2word[i] for i in range(min(300, len(idx2word)))]
        plot_embeddings(model, word2idx, idx2word, top_words, method=args.method)


if __name__ == "__main__":
    main()
