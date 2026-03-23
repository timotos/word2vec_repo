import os
import pickle
import time
import yaml
import numpy as np
from collections import Counter

from word2vec import (
    Word2Vec, NegativeSampler,
    tokenize, build_vocab, subsample_tokens, skipgram_pairs
)
from utils import setup_logging

def load_config(path: str = "config.yaml") -> dict:
    """
    :param path: path to the .yzml config file
    :return: configuration dictionary
    """
    with open(path) as f:
        return yaml.safe_load(f)


def get_text(dataset: str) -> str:
    """
    :param dataset: dataset identifier ("text8", "tiny", or custom name)
    :return: raw text string
    """
    if dataset == "tiny":
        base = " ".join([
            "the king is a strong man",
            "the queen is a wise woman",
            "a boy is a young man",
            "a girl is a young woman",
            "the prince is a young king",
            "the princess is a young queen",
            "the man is strong",
            "the woman is wise",
        ])
        return " ".join([base] * 200)
    else:
        path_txt = f"data/{dataset}.txt"
        path_no_ext = f"data/{dataset}"
        
        if os.path.exists(path_txt):
            return open(path_txt).read()
        elif os.path.exists(path_no_ext):
            return open(path_no_ext).read()
        else:
            raise FileNotFoundError(f"Expected file at {path_txt} or {path_no_ext}")


def main():
    logger = setup_logging()
    cfg = load_config()

    rng = np.random.default_rng(cfg["seed"])

    logger.info(f"{'='*55}")
    logger.info(f"  Word2Vec  |  Skip-Gram  |  Negative Sampling")
    logger.info(f"{'='*55}")

    logger.info("\n[1/5] Loading corpus...")
    raw = get_text(cfg["dataset"])
    tokens = tokenize(raw)
    logger.info(f"      Tokens (raw): {len(tokens):,}")

    logger.info("\n[2/5] Building vocabulary...")
    counts = Counter(tokens)
    min_count = 1 if cfg["dataset"] == "tiny" else cfg["min_count"]
    word2idx, idx2word = build_vocab(tokens, min_count=min_count)
    V = len(word2idx)
    logger.info(f"      Vocabulary size: {V:,}")

    logger.info("\n[3/5] Subsampling & encoding...")
    tokens_sub = subsample_tokens(tokens, word2idx, counts,
                                  t=cfg["subsample"], rng=rng)
    token_ids = [word2idx[w] for w in tokens_sub]
    logger.info(f"      Tokens after subsampling: {len(token_ids):,}")

    logger.info("\n[4/5] Generating training pairs...")
    t0 = time.time()
    pairs = skipgram_pairs(token_ids, window=cfg["window"], rng=rng)
    logger.info(f"      Pairs: {len(pairs):,}  ({time.time()-t0:.1f}s)")

    logger.info(f"\n[5/5] Training (D={cfg['dim']}, K={cfg['neg']}, "
                f"epochs={cfg['epochs']}, lr={cfg['lr']})...\n")

    neg_sampler = NegativeSampler(counts, word2idx)

    model = Word2Vec(
        vocab_size=V,
        embed_dim=cfg["dim"],
        neg_samples=cfg["neg"],
        lr=cfg["lr"],
        seed=cfg["seed"]
    )

    t0 = time.time()
    losses = model.train(pairs, neg_sampler, epochs=cfg["epochs"])
    elapsed = time.time() - t0
    logger.info(f"\nTraining done in {elapsed/60:.1f} min")

    save_path = "output/model.pkl"
    with open(save_path, "wb") as f:
        pickle.dump({"model": model, "word2idx": word2idx, "idx2word": idx2word}, f)
    logger.info(f"Model saved -> {save_path}")

    logger.info("\nNearest neighbours:")
    probes = ["king", "woman", "france", "dog", "science"]
    for w in probes:
        if w in word2idx:
            nbrs = model.most_similar(w, word2idx, idx2word, topn=5)
            logger.info(f"  {w:12s}: {', '.join(n for n,_ in nbrs)}")

    logger.info("\nAnalogy: king - man + woman")
    if all(w in word2idx for w in ["king", "man", "woman"]):
        res = model.analogy("king", "man", "woman", word2idx, idx2word)
        logger.info(f"  -> {', '.join(w for w,_ in res)}")


if __name__ == "__main__":
    main()
