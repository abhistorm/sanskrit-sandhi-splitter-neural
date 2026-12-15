"""Baselines, sharing the exact same sandhi-aware lattice as the neural model.

1. Greedy longest-match: left-to-right, always take the candidate consuming
   the most surface characters; no backtracking (fails on dead ends).
2. DP + unigram frequency: Viterbi decoding where a segmentation scores the
   sum of component log-frequencies.  This is the classic lexicon+frequency
   splitter; it knows nothing about which words go together.
"""

from __future__ import annotations

from decoder import Lattice, decode_dp, decode_greedy


def split_greedy(surface: str, lattice: Lattice) -> list[int] | None:
    return decode_greedy(surface, lattice)


def split_unigram_dp(surface: str, lattice: Lattice) -> list[int] | None:
    lex = lattice.lex
    result = decode_dp(surface, lattice, word_score=lambda j: float(lex.log_freq[j]))
    return result[0] if result else None
