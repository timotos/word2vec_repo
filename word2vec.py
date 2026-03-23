import numpy as np
import re
import logging
from collections import Counter
from typing import List, Tuple, Dict


def tokenize(text: str) -> List[str]:
    """
    :param text: raw input string
    :return: list of lowercase alphabetic tokens
    """
    return re.findall(r"[a-z]+", text.lower())


def build_vocab(
    tokens: List[str],
    min_count: int = 5
) -> Tuple[Dict[str, int], List[str]]:
    """
    :param tokens: list of tokens from the corpus
    :param min_count: minimum frequency threshold
    :return: (word2idx mapping, idx2word list)
    """
    counts = Counter(tokens)
    vocab = [w for w, c in counts.items() if c >= min_count]
    vocab.sort()
    word2idx = {w: i for i, w in enumerate(vocab)}
    return word2idx, vocab


def subsample_tokens(
    tokens: List[str],
    word2idx: Dict[str, int],
    counts: Counter,
    t: float = 1e-3,
    rng: np.random.Generator = None
) -> List[str]:
    """
    Mikolov's subsampling of frequent words: P(discard | w) = 1 - sqrt(t / freq(w))

    :param tokens: list of corpus tokens
    :param word2idx: vocabulary mapping
    :param counts: word frequency counts
    :param t: subsampling threshold
    :param rng: numpy random generator
    :return: filtered token list
    """
    if rng is None:
        rng = np.random.default_rng()
    total = sum(counts[w] for w in word2idx)
    keep_prob = {
        w: min(1.0, (t / (counts[w] / total)) ** 0.5)
        for w in word2idx
    }
    return [
        w for w in tokens
        if w in word2idx and rng.random() < keep_prob[w]
    ]


def skipgram_pairs(
    token_ids: List[int],
    window: int = 5,
    rng: np.random.Generator = None
) -> List[Tuple[int, int]]:
    """
    Generate (center, context) pairs with dynamic window sampling.

    :param token_ids: list of integer-encoded tokens
    :param window: maximum context window size
    :param rng: numpy random generator
    :return: list of (center_id, context_id) tuples
    """
    if rng is None:
        rng = np.random.default_rng()
    pairs = []
    for i, center in enumerate(token_ids):
        win = rng.integers(1, window + 1)
        left = max(0, i - win)
        right = min(len(token_ids), i + win + 1)
        for j in range(left, right):
            if j != i:
                pairs.append((center, token_ids[j]))
    return pairs


class NegativeSampler:
    """
    Noise word sampler from the smoothed unigram distribution: P(w) ~ freq(w)^(3/4)
    """

    def __init__(
        self,
        counts: Counter,
        word2idx: Dict[str, int],
        power: float = 0.75,
        table_size: int = 1_000_000
    ):
        """
        :param counts: word frequency counts
        :param word2idx: vocabulary mapping
        :param power: exponent for distribution smoothing
        :param table_size: size of the alias table
        """
        vocab = list(word2idx.keys())
        freqs = np.array([counts[w] for w in vocab], dtype=np.float64)
        freqs = freqs ** power
        freqs /= freqs.sum()

        self.table = np.zeros(table_size, dtype=np.int32)
        idx = 0
        cumulative = 0.0
        for i, p in enumerate(freqs):
            cumulative += p
            while idx < table_size and idx / table_size < cumulative:
                self.table[idx] = i
                idx += 1

    def sample(
        self,
        k: int,
        exclude: int,
        rng: np.random.Generator
    ) -> np.ndarray:
        """
        :param k: number of negative samples
        :param exclude: index to exclude (positive context word)
        :param rng: numpy random generator
        :return: array of k noise word indices
        """
        samples = []
        while len(samples) < k:
            candidates = self.table[
                rng.integers(0, len(self.table), size=k * 2)
            ]
            samples.extend(c for c in candidates if c != exclude)
        return np.array(samples[:k], dtype=np.int32)


class Word2Vec:
    """
    Skip-Gram with Negative Sampling (SGNS) trained via SGD with linear LR decay.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        neg_samples: int = 5,
        lr: float = 0.025,
        seed: int = 42
    ):
        """
        :param vocab_size: number of unique tokens (V)
        :param embed_dim: embedding dimensionality (D)
        :param neg_samples: number of noise words per positive pair (K)
        :param lr: initial learning rate
        :param seed: random seed
        """
        self.V = vocab_size
        self.D = embed_dim
        self.K = neg_samples
        self.lr = lr
        self.rng = np.random.default_rng(seed)

        self.W_in = (self.rng.random((self.V, self.D)) - 0.5) / self.D
        self.W_out = (self.rng.random((self.V, self.D)) - 0.5) / self.D

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """
        :param x: input array
        :return: element-wise sigmoid, numerically clipped to [-500, 500]
        """
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    def train_pair(
        self,
        center_id: int,
        context_id: int,
        neg_ids: np.ndarray
    ) -> float:
        """
        Forward pass, loss computation, backpropagation, and SGD update for a single pair.

        :param center_id: index of the center word
        :param context_id: index of the positive context word
        :param neg_ids: array of negative sample indices
        :return: scalar loss value
        """
        u = self.W_in[center_id]
        v_pos = self.W_out[context_id]
        v_neg = self.W_out[neg_ids]

        s_pos = v_pos @ u
        s_neg = v_neg @ u

        sig_pos = self.sigmoid(s_pos)
        sig_neg = self.sigmoid(s_neg)

        loss = -np.log(sig_pos + 1e-10) \
               - np.sum(np.log(self.sigmoid(-s_neg) + 1e-10))

        delta_pos = sig_pos - 1.0
        delta_neg = sig_neg

        grad_u = delta_pos * v_pos + delta_neg @ v_neg
        grad_v_pos = delta_pos * u
        grad_v_neg = np.outer(delta_neg, u)

        self.W_in[center_id] -= self.lr * grad_u
        self.W_out[context_id] -= self.lr * grad_v_pos
        np.add.at(self.W_out, neg_ids, -self.lr * grad_v_neg)

        return float(loss)

    def train(
        self,
        pairs: List[Tuple[int, int]],
        neg_sampler: NegativeSampler,
        epochs: int = 5,
        lr_schedule: bool = True,
        report_every: int = 100_000
    ) -> List[float]:
        """
        :param pairs: list of (center_id, context_id) training pairs
        :param neg_sampler: NegativeSampler instance
        :param epochs: number of training epochs
        :param lr_schedule: linearly decay LR to lr * 0.0001 over training
        :param report_every: print progress every N pairs
        :return: list of average epoch losses
        """
        logger = logging.getLogger()
        
        if not pairs:
            logger.info("No training pairs, skipping.")
            return []

        total_pairs = len(pairs) * epochs
        processed = 0
        initial_lr = self.lr
        losses = []
        running_loss = 0.0

        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(pairs))
            epoch_loss = 0.0

            for idx in order:
                center_id, context_id = pairs[idx]
                neg_ids = neg_sampler.sample(self.K, context_id, self.rng)

                loss = self.train_pair(center_id, context_id, neg_ids)
                epoch_loss += loss
                running_loss += loss
                processed += 1

                if lr_schedule:
                    progress = processed / total_pairs
                    self.lr = max(initial_lr * (1.0 - progress),
                                  initial_lr * 0.0001)

                if processed % report_every == 0:
                    avg = running_loss / report_every
                    pct = 100 * processed / total_pairs
                    logger.info(f"  [{pct:5.1f}%] avg loss: {avg:.4f}  lr: {self.lr:.6f}")
                    running_loss = 0.0

            avg_epoch = epoch_loss / len(pairs)
            losses.append(avg_epoch)
            logger.info(f"Epoch {epoch}/{epochs}  avg loss: {avg_epoch:.4f}")

        return losses

    def get_embedding(self, word_id: int) -> np.ndarray:
        """
        :param word_id: vocabulary index
        :return: averaged embedding vector from W_in and W_out
        """
        return (self.W_in[word_id] + self.W_out[word_id]) / 2.0

    def most_similar(
        self,
        word: str,
        word2idx: Dict[str, int],
        idx2word: List[str],
        topn: int = 10
    ) -> List[Tuple[str, float]]:
        """
        :param word: query word
        :param word2idx: vocabulary mapping
        :param idx2word: inverse vocabulary mapping
        :param topn: number of results
        :return: list of (word, cosine_similarity) tuples
        """
        if word not in word2idx:
            return []
        wid = word2idx[word]
        query = self.W_in[wid]
        query = query / (np.linalg.norm(query) + 1e-10)

        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10
        sims = (self.W_in / norms) @ query
        sims[wid] = -1

        top_ids = np.argpartition(sims, -topn)[-topn:]
        top_ids = top_ids[np.argsort(sims[top_ids])[::-1]]
        return [(idx2word[i], float(sims[i])) for i in top_ids]

    def analogy(
        self,
        pos1: str, neg1: str, pos2: str,
        word2idx: Dict[str, int],
        idx2word: List[str],
        topn: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Solve: pos1 - neg1 + pos2 ~ ?

        :param pos1: positive word a
        :param neg1: negative word b
        :param pos2: positive word c
        :param word2idx: vocabulary mapping
        :param idx2word: inverse vocabulary mapping
        :param topn: number of results
        :return: list of (word, cosine_similarity) tuples
        """
        def vec(w):
            v = self.W_in[word2idx[w]]
            return v / (np.linalg.norm(v) + 1e-10)

        query = vec(pos1) - vec(neg1) + vec(pos2)
        query /= np.linalg.norm(query) + 1e-10

        exclude = {word2idx.get(w) for w in [pos1, neg1, pos2]}
        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10
        sims = (self.W_in / norms) @ query
        for eid in exclude:
            if eid is not None:
                sims[eid] = -1

        top_ids = np.argpartition(sims, -topn)[-topn:]
        top_ids = top_ids[np.argsort(sims[top_ids])[::-1]]
        return [(idx2word[i], float(sims[i])) for i in top_ids]
