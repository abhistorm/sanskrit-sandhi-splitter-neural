"""End-to-end experiment: generate data, train the neural boundary scorer,
tune decoder weights on dev, evaluate all three splitters on held-out test
compounds (unseen word combinations), and write results + figures.

Usage:  python3 scripts/run_experiment.py
Outputs: results/results.json, docs/images/*.png (exactly three figures)
Everything is seeded; rerunning reproduces the same numbers.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from baselines import split_greedy, split_unigram_dp  # noqa: E402
from data import CompoundGenerator, build_training_pairs  # noqa: E402
from decoder import Lattice, decode_dp, enumerate_segmentations  # noqa: E402
from lexicon import Lexicon  # noqa: E402
from metrics import evaluate  # noqa: E402
from model import NeuralBoundaryScorer  # noqa: E402

SEED = 42
BETA = 2.0  # semantic-coherence strength of the synthetic generator

METHOD_LABELS = {
    "greedy": "Greedy longest-match",
    "unigram_dp": "DP + unigram frequency",
    "neural_dp": "DP + neural boundary scorer",
}
COLORS = {"greedy": "#b0b0b0", "unigram_dp": "#4c78a8", "neural_dp": "#e4572e"}


def main() -> None:
    t0 = time.time()
    lex = Lexicon()
    lattice = Lattice(lex)
    gen = CompoundGenerator(lex, beta=BETA)
    rng = np.random.default_rng(SEED)

    train = gen.make_split(rng, {2: 2000, 3: 2000, 4: 2000}, exclude=set())
    seen = {tuple(e.words) for e in train}
    dev = gen.make_split(rng, {2: 200, 3: 200, 4: 200}, exclude=seen)
    seen |= {tuple(e.words) for e in dev}
    test = gen.make_split(rng, {2: 500, 3: 500, 4: 500}, exclude=seen)
    print(f"lexicon={len(lex)} train={len(train)} dev={len(dev)} test={len(test)}")

    ambiguity = [len(enumerate_segmentations(e.surface, lattice, cap=24))
                 for e in test]
    frac_ambiguous = float(np.mean([a > 1 for a in ambiguity]))
    print(f"test ambiguity: mean segmentations={np.mean(ambiguity):.2f}, "
          f"fraction with >1 segmentation={frac_ambiguous:.3f}")

    # ---- train neural boundary scorer -------------------------------------
    left, right, y, pair_counts = build_training_pairs(train, lex, lattice)
    print("training pairs:", pair_counts)
    scorer = NeuralBoundaryScorer(lex, emb_dim=16, hidden=64, seed=SEED)
    history = scorer.fit(left, right, y, epochs=50, batch=256, lr=0.01,
                         seed=SEED)
    print(f"training loss: {history[0]:.4f} -> {history[-1]:.4f}")
    pair_table = scorer.pair_score_table()

    def neural_split(surface: str, w_freq: float, w_pair: float,
                     penalty: float) -> list[int] | None:
        result = decode_dp(
            surface, lattice,
            word_score=lambda j: w_freq * float(lex.log_freq[j]),
            pair_score=lambda i, j: w_pair * float(pair_table[i, j]),
            word_penalty=penalty,
        )
        return result[0] if result else None

    # ---- tune decoder weights on dev ---------------------------------------
    best_cfg, best_dev = None, -1.0
    for w_freq in (0.0, 0.3, 0.6):
        for w_pair in (0.8, 1.2):
            for penalty in (0.0, -1.0):
                preds = [neural_split(e.surface, w_freq, w_pair, penalty)
                         for e in dev]
                em = evaluate(preds, dev, lex)["exact_match"]
                if em > best_dev:
                    best_dev, best_cfg = em, (w_freq, w_pair, penalty)
    print(f"best dev config w_freq={best_cfg[0]} w_pair={best_cfg[1]} "
          f"penalty={best_cfg[2]} dev exact-match={best_dev:.4f}")

    # ---- evaluate on held-out test -----------------------------------------
    predictions = {
        "greedy": [split_greedy(e.surface, lattice) for e in test],
        "unigram_dp": [split_unigram_dp(e.surface, lattice) for e in test],
        "neural_dp": [neural_split(e.surface, *best_cfg) for e in test],
    }
    metrics = {name: evaluate(preds, test, lex)
               for name, preds in predictions.items()}
    for name, m in metrics.items():
        print(f"{METHOD_LABELS[name]:32s} exact={m['exact_match']:.4f} "
              f"boundaryF1={m['boundary_f1']:.4f} "
              f"wordAcc={m['word_accuracy']:.4f}")

    # ---- worked examples: neural right where unigram is wrong, and plain --
    examples = []
    for ex, g, u, n in zip(test, predictions["greedy"],
                           predictions["unigram_dp"], predictions["neural_dp"]):
        if n == ex.words and u != ex.words and len(examples) < 6:
            examples.append({
                "surface": ex.surface,
                "gold": [lex.words[i] for i in ex.words],
                "unigram_dp": [lex.words[i] for i in u] if u else None,
                "neural_dp": [lex.words[i] for i in n],
            })

    results = {
        "config": {
            "seed": SEED,
            "generator_beta": BETA,
            "lexicon_size": len(lex),
            "train_compounds": len(train),
            "dev_compounds": len(dev),
            "test_compounds": len(test),
            "test_lengths": {"2": 500, "3": 500, "4": 500},
            "training_pairs": pair_counts,
            "decoder_weights": {"w_freq": best_cfg[0], "w_pair": best_cfg[1],
                                "word_penalty": best_cfg[2]},
            "dev_exact_match_neural": best_dev,
            "test_fraction_ambiguous": frac_ambiguous,
            "test_mean_segmentations_capped24": float(np.mean(ambiguity)),
            "train_loss_first_epoch": history[0],
            "train_loss_last_epoch": history[-1],
            "data_note": "Synthetic compounds generated from a hand-built "
                         "lexicon with documented sandhi rules; test "
                         "compounds are unseen word combinations.",
        },
        "metrics": metrics,
        "examples_neural_correct_unigram_wrong": examples,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    make_figures(metrics)
    print(f"done in {results['runtime_seconds']}s; "
          f"wrote results/results.json and 3 figures")


def make_figures(metrics: dict) -> None:
    img_dir = ROOT / "docs" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    methods = list(METHOD_LABELS)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # 1) Exact-match accuracy by compound length
    lengths = ["2", "3", "4"]
    x = np.arange(len(lengths))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, name in enumerate(methods):
        vals = [metrics[name]["exact_by_length"][L]["accuracy"]
                for L in lengths]
        bars = ax.bar(x + (k - 1) * width, vals, width,
                      label=METHOD_LABELS[name], color=COLORS[name])
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"{L} words" for L in lengths])
    ax.set_ylabel("Exact-match accuracy")
    ax.set_ylim(0, 1.08)
    ax.set_title("Sandhi splitting exact-match by compound length\n"
                 "(held-out unseen combinations, n=500 per length)")
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()
    fig.savefig(img_dir / "accuracy_by_length.png", dpi=160)
    plt.close(fig)

    # 2) Boundary precision / recall / F1 comparison
    keys = ["boundary_precision", "boundary_recall", "boundary_f1"]
    labels = ["Precision", "Recall", "F1"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, name in enumerate(methods):
        vals = [metrics[name][key] for key in keys]
        bars = ax.bar(x + (k - 1) * width, vals, width,
                      label=METHOD_LABELS[name], color=COLORS[name])
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Boundary score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Boundary precision / recall / F1 by method (test, n=1500)")
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()
    fig.savefig(img_dir / "boundary_f1_comparison.png", dpi=160)
    plt.close(fig)

    # 3) Error breakdown (stacked shares)
    cats = ["correct", "wrong_same_count", "wrong_count", "no_segmentation"]
    cat_labels = ["Correct", "Wrong split, same #words",
                  "Wrong #words", "No segmentation found"]
    cat_colors = ["#2ca25f", "#f2c14e", "#e4572e", "#8856a7"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bottoms = np.zeros(len(methods))
    for cat, label, color in zip(cats, cat_labels, cat_colors):
        vals = np.array([metrics[name]["errors"][cat] / metrics[name]["n"]
                         for name in methods])
        ax.bar([METHOD_LABELS[m] for m in methods], vals, bottom=bottoms,
               label=label, color=color)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 0.03:
                ax.annotate(f"{v:.1%}", (i, b + v / 2), ha="center",
                            va="center", fontsize=9, color="white")
        bottoms += vals
    ax.set_ylabel("Share of test compounds")
    ax.set_ylim(0, 1.0)
    ax.set_title("Error breakdown by method (test, n=1500)")
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(img_dir / "error_breakdown.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
