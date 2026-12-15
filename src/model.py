"""Character-aware neural boundary scorer, from scratch in pure NumPy.

The scorer answers one question: "how plausible is word R immediately after
word L inside a compound?"  It is a small MLP over

* learned embeddings of the left and right words (these let the model learn
  collocation / semantic-coherence preferences between components, which a
  unigram model cannot represent),
* one-hot character-class features of the junction (last character of L,
  first character of R, grouped into phonetic classes),
* numeric features: log-frequencies, word lengths, whether sandhi actually
  changed the junction, and the length change sandhi caused.

Training is binary classification (true adjacent pair vs. negative pair)
with Adam, implemented by hand — forward pass, backprop through the MLP and
into the embedding tables, no autograd, no sklearn.  A gradient-check test
verifies the backprop numerically.

The trained logit is used as the per-boundary score inside the DP decoder.
"""

from __future__ import annotations

import numpy as np

from lexicon import Lexicon
from sandhi_rules import join, rule_applied

# Phonetic classes for junction characters.
_CLASSES = [
    "aā", "iī", "uū", "ṛ", "eo", "ḥ", "ṃṅñṇnm", "kgṅ", "cj", "ṭḍ",
    "td", "pb", "yrlv", "śṣs", "h",
]
_CLASS_OF: dict[str, int] = {}
for _i, _group in enumerate(_CLASSES):
    for _ch in _group:
        _CLASS_OF[_ch] = _i
N_CLASSES = len(_CLASSES)
N_NUMERIC = 6
N_FEATURES = 2 * N_CLASSES + N_NUMERIC


def _one_hot(cls: int) -> np.ndarray:
    v = np.zeros(N_CLASSES)
    v[cls] = 1.0
    return v


def pair_features(lex: Lexicon, left: int, right: int) -> np.ndarray:
    """Fixed (non-embedding) features for a candidate adjacent pair."""
    lw, rw = lex.words[left], lex.words[right]
    left_cls = _CLASS_OF.get(lw[-1], N_CLASSES - 1)
    right_cls = _CLASS_OF.get(rw[0], N_CLASSES - 1)
    joined_len = len(join(lw, rw))
    numeric = np.array([
        lex.log_freq[left] / 3.0,
        lex.log_freq[right] / 3.0,
        len(lw) / 10.0,
        len(rw) / 10.0,
        1.0 if rule_applied(lw, rw) else 0.0,
        (len(lw) + len(rw) - joined_len) / 3.0,
    ])
    return np.concatenate([_one_hot(left_cls), _one_hot(right_cls), numeric])


class NeuralBoundaryScorer:
    """MLP with word embeddings, trained with hand-written Adam."""

    def __init__(
        self,
        lex: Lexicon,
        emb_dim: int = 16,
        hidden: int = 64,
        seed: int = 0,
    ) -> None:
        self.lex = lex
        rng = np.random.default_rng(seed)
        vocab = len(lex)
        self.emb_dim = emb_dim
        self.params: dict[str, np.ndarray] = {
            "E_left": rng.normal(0, 0.3, (vocab, emb_dim)),
            "E_right": rng.normal(0, 0.3, (vocab, emb_dim)),
            "W1": rng.normal(0, np.sqrt(2.0 / (2 * emb_dim + N_FEATURES)),
                             (2 * emb_dim + N_FEATURES, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(2.0 / hidden), (hidden, 1)),
            "b2": np.zeros(1),
        }
        self._feature_cache: dict[tuple[int, int], np.ndarray] = {}

    # -- feature assembly ---------------------------------------------------
    def _features(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        rows = []
        for l, r in zip(left, right):
            key = (int(l), int(r))
            if key not in self._feature_cache:
                self._feature_cache[key] = pair_features(self.lex, *key)
            rows.append(self._feature_cache[key])
        return np.array(rows)

    def _forward(self, left: np.ndarray, right: np.ndarray):
        p = self.params
        x = np.concatenate(
            [p["E_left"][left], p["E_right"][right], self._features(left, right)],
            axis=1,
        )
        h_pre = x @ p["W1"] + p["b1"]
        h = np.tanh(h_pre)
        logit = (h @ p["W2"] + p["b2"]).ravel()
        return logit, (x, h)

    def score_pairs(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        logit, _ = self._forward(np.asarray(left), np.asarray(right))
        return logit

    def score_pair(self, left: int, right: int) -> float:
        return float(self.score_pairs(np.array([left]), np.array([right]))[0])

    def pair_score_table(self) -> np.ndarray:
        """All V x V boundary scores, for fast DP decoding."""
        v = len(self.lex)
        left = np.repeat(np.arange(v), v)
        right = np.tile(np.arange(v), v)
        return self.score_pairs(left, right).reshape(v, v)

    # -- training -------------------------------------------------------------
    def loss_and_grads(
        self, left: np.ndarray, right: np.ndarray, y: np.ndarray,
        weight_decay: float = 1e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        p = self.params
        logit, (x, h) = self._forward(left, right)
        # Stable binary cross-entropy.
        loss = np.mean(np.maximum(logit, 0) - logit * y
                       + np.log1p(np.exp(-np.abs(logit))))
        loss += weight_decay * sum(float((p[k] ** 2).sum())
                                    for k in ("W1", "W2", "E_left", "E_right"))
        n = len(y)
        dlogit = ((1.0 / (1.0 + np.exp(-logit))) - y) / n
        grads: dict[str, np.ndarray] = {}
        grads["W2"] = h.T @ dlogit[:, None] + 2 * weight_decay * p["W2"]
        grads["b2"] = np.array([dlogit.sum()])
        dh = np.outer(dlogit, p["W2"].ravel()) * (1.0 - h ** 2)
        grads["W1"] = x.T @ dh + 2 * weight_decay * p["W1"]
        grads["b1"] = dh.sum(axis=0)
        dx = dh @ p["W1"].T
        d = self.emb_dim
        grads["E_left"] = 2 * weight_decay * p["E_left"]
        grads["E_right"] = 2 * weight_decay * p["E_right"]
        np.add.at(grads["E_left"], left, dx[:, :d])
        np.add.at(grads["E_right"], right, dx[:, d:2 * d])
        return float(loss), grads

    def fit(
        self,
        left: np.ndarray,
        right: np.ndarray,
        y: np.ndarray,
        epochs: int = 60,
        batch: int = 256,
        lr: float = 0.01,
        seed: int = 0,
    ) -> list[float]:
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_ = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        history: list[float] = []
        n = len(y)
        for epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                loss, grads = self.loss_and_grads(left[idx], right[idx], y[idx])
                step += 1
                for k in self.params:
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v_[k] = 0.999 * v_[k] + 0.001 * grads[k] ** 2
                    m_hat = m[k] / (1 - 0.9 ** step)
                    v_hat = v_[k] / (1 - 0.999 ** step)
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                epoch_loss += loss * len(idx)
                seen += len(idx)
            history.append(epoch_loss / seen)
        return history
