"""Tests for the lattice decoder, data generation, metrics and neural scorer."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from baselines import split_greedy, split_unigram_dp
from data import CompoundGenerator, build_training_pairs
from decoder import Lattice, decode_dp, enumerate_segmentations
from lexicon import Lexicon
from metrics import boundary_offsets, evaluate
from model import N_FEATURES, NeuralBoundaryScorer, pair_features
from sandhi_rules import join_all

LEX = Lexicon()
LAT = Lattice(LEX)


def test_lexicon_no_duplicates_and_reasonable_size():
    assert len(LEX.words) == len(set(LEX.words))
    assert len(LEX) > 400


def test_gold_segmentation_always_in_lattice():
    gen = CompoundGenerator(LEX, beta=2.0)
    rng = np.random.default_rng(3)
    examples = gen.make_split(rng, {2: 60, 3: 60, 4: 60}, exclude=set())
    for ex in examples:
        segs = enumerate_segmentations(ex.surface, LAT, cap=200)
        assert ex.words in segs, (ex.surface, ex.words)


def test_surface_is_join_of_gold():
    gen = CompoundGenerator(LEX, beta=2.0)
    rng = np.random.default_rng(4)
    for ex in gen.make_split(rng, {3: 40}, exclude=set()):
        assert ex.surface == join_all([LEX.words[i] for i in ex.words])


def test_splits_are_disjoint_combinations():
    gen = CompoundGenerator(LEX, beta=2.0)
    rng = np.random.default_rng(5)
    train = gen.make_split(rng, {2: 100, 3: 100}, exclude=set())
    seen = {tuple(e.words) for e in train}
    test = gen.make_split(rng, {2: 100, 3: 100}, exclude=seen)
    assert not ({tuple(e.words) for e in test} & seen)


def test_known_ambiguity_devālaya():
    segs = enumerate_segmentations("devālaya", LAT, cap=50)
    as_words = [[LEX.words[i] for i in s] for s in segs]
    assert ["devālaya"] in as_words
    assert ["deva", "ālaya"] in as_words


def test_dp_score_matches_brute_force_optimum():
    gen = CompoundGenerator(LEX, beta=2.0)
    rng = np.random.default_rng(6)
    for ex in gen.make_split(rng, {2: 25, 3: 25}, exclude=set()):
        result = decode_dp(ex.surface, LAT,
                           word_score=lambda j: float(LEX.log_freq[j]))
        assert result is not None
        words, score = result
        brute = max(
            sum(float(LEX.log_freq[j]) for j in seg)
            for seg in enumerate_segmentations(ex.surface, LAT, cap=500)
        )
        assert abs(score - brute) < 1e-9
        assert join_all([LEX.words[i] for i in words]) == ex.surface


def test_dp_returns_none_for_impossible_surface():
    assert decode_dp("zzzzqq", LAT, word_score=lambda j: 0.0) is None
    assert split_unigram_dp("zzzzqq", LAT) is None


def test_greedy_longest_match_prefers_lexicalised_compound():
    pred = split_greedy("devālaya", LAT)
    assert pred == [LEX.index["devālaya"]]


def test_metrics_perfect_predictions():
    gen = CompoundGenerator(LEX, beta=2.0)
    rng = np.random.default_rng(7)
    examples = gen.make_split(rng, {2: 30, 3: 30}, exclude=set())
    m = evaluate([e.words for e in examples], examples, LEX)
    assert m["exact_match"] == 1.0
    assert m["boundary_f1"] == 1.0
    assert m["word_accuracy"] == 1.0
    assert m["errors"]["correct"] == len(examples)


def test_boundary_offsets():
    words = [LEX.index["deva"], LEX.index["ālaya"]]
    assert boundary_offsets(words, LEX) == {len("deva")}


def test_pair_features_shape():
    feats = pair_features(LEX, LEX.index["deva"], LEX.index["ālaya"])
    assert feats.shape == (N_FEATURES,)


def test_neural_gradient_check():
    scorer = NeuralBoundaryScorer(LEX, emb_dim=8, hidden=16, seed=1)
    rng = np.random.default_rng(0)
    left = rng.integers(0, len(LEX), size=12)
    right = rng.integers(0, len(LEX), size=12)
    y = rng.integers(0, 2, size=12).astype(float)
    _, grads = scorer.loss_and_grads(left, right, y)
    eps = 1e-6
    checks = [("W2", (0, 0)), ("W2", (3, 0)), ("b2", (0,)),
              ("W1", (0, 0)), ("W1", (5, 7)),
              ("E_left", (int(left[0]), 0)), ("E_right", (int(right[0]), 1))]
    for name, idx in checks:
        orig = scorer.params[name][idx]
        scorer.params[name][idx] = orig + eps
        loss_plus, _ = scorer.loss_and_grads(left, right, y)
        scorer.params[name][idx] = orig - eps
        loss_minus, _ = scorer.loss_and_grads(left, right, y)
        scorer.params[name][idx] = orig
        numeric = (loss_plus - loss_minus) / (2 * eps)
        assert abs(numeric - grads[name][idx]) < 1e-5, (name, idx, numeric,
                                                        grads[name][idx])


def test_neural_training_reduces_loss():
    gen = CompoundGenerator(LEX, beta=2.0)
    rng = np.random.default_rng(8)
    train = gen.make_split(rng, {2: 300, 3: 300}, exclude=set())
    left, right, y, counts = build_training_pairs(
        train, LEX, LAT, hard_negative_examples=300)
    assert counts["positives"] > 0
    assert counts["random_negatives"] > 0
    scorer = NeuralBoundaryScorer(LEX, emb_dim=8, hidden=32, seed=2)
    history = scorer.fit(left, right, y, epochs=15, batch=128, lr=0.01, seed=2)
    assert history[-1] < history[0]


def test_pair_score_table_shape():
    scorer = NeuralBoundaryScorer(LEX, emb_dim=4, hidden=8, seed=3)
    table = scorer.pair_score_table()
    assert table.shape == (len(LEX), len(LEX))
    assert np.isfinite(table).all()
