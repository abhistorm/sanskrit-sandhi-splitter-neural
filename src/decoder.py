"""Sandhi-aware segmentation lattice and dynamic-programming decoder.

Why the lattice looks the way it does
-------------------------------------
Sandhi rewrites the junction between two words, so a component word usually
does NOT appear verbatim in the surface string (deva + ālaya -> devālaya:
neither "deva" nor "ālaya" is a substring).  A naive substring segmenter
therefore cannot work.

Observation: sandhi only ever rewrites the *tail* of the left word (its last
one or two characters) together with the *first unit* of the right word.
So the decoder places words left to right and keeps the last placed word's
tail "pending":

* placing the first word w consumes surface matching head(w) = w minus its pending tail;
* placing the next word v consumes boundary_surface(w, v) (which resolves
  w's pending tail against v's first unit) followed by the middle of v,
  v[consumed : len(v)-len(tail(v))], leaving v's own tail pending;
* the segmentation is complete when the remaining surface equals the last
  word's tail exactly.

A DP state is (surface_position, last_word_index).  Transitions try every
lexicon word as the next component and keep those whose required surface
text matches.  Scoring is pluggable: a per-word score plus a per-boundary
(left, right) score, which is how the unigram baseline and the neural model
share exactly the same search space — only the scoring differs.
"""

from __future__ import annotations

from collections.abc import Callable

from lexicon import Lexicon
from sandhi_rules import boundary_surface, head, tail

WordScore = Callable[[int], float]
PairScore = Callable[[int, int], float]


class Lattice:
    """Precomputed transition surface strings for a lexicon.

    trans[i][j] is the surface text that must appear when word j follows
    word i (boundary resolution + middle of j).  Precomputing all pairs once
    makes decoding a sequence of cheap startswith checks.
    """

    def __init__(self, lexicon: Lexicon) -> None:
        self.lex = lexicon
        self.heads = [head(w) for w in lexicon.words]
        self.tails = [tail(w) for w in lexicon.words]
        self.trans: list[list[str]] = []
        # trans_by_first[last][char] = [(next_word, surface_text), ...]
        self.trans_by_first: list[dict[str, list[tuple[int, str]]]] = []
        for left in lexicon.words:
            row = []
            by_first: dict[str, list[tuple[int, str]]] = {}
            for j, right in enumerate(lexicon.words):
                text, consumed = boundary_surface(left, right)
                middle = right[consumed:len(right) - len(tail(right))]
                full = text + middle
                row.append(full)
                if full:
                    by_first.setdefault(full[0], []).append((j, full))
            self.trans.append(row)
            self.trans_by_first.append(by_first)


def decode_dp(
    surface: str,
    lattice: Lattice,
    word_score: WordScore,
    pair_score: PairScore | None = None,
    word_penalty: float = 0.0,
) -> tuple[list[int], float] | None:
    """Best-scoring segmentation of ``surface`` (Viterbi over the lattice).

    Returns (word_indices, total_score), or None if no segmentation exists.
    """
    n = len(surface)
    # best[(pos, last_word)] = (score, predecessor_state)
    best: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {}
    for j, h in enumerate(lattice.heads):
        if surface.startswith(h):
            state = (len(h), j)
            score = word_score(j) + word_penalty
            if state not in best or score > best[state][0]:
                best[state] = (score, None)

    # Process states in increasing surface position.  Transitions always
    # consume >= 1 character (the boundary text is never empty), so a simple
    # position-ordered sweep is a valid topological order.
    for pos in range(n + 1):
        states = [(p, j) for (p, j) in list(best) if p == pos]
        for state in states:
            score, _ = best[state]
            p, last = state
            options = (lattice.trans_by_first[last].get(surface[p], [])
                       if p < n else [])
            for j, text in options:
                if surface.startswith(text, p):
                    new_state = (p + len(text), j)
                    new_score = score + word_score(j) + word_penalty
                    if pair_score is not None:
                        new_score += pair_score(last, j)
                    if new_state not in best or new_score > best[new_state][0]:
                        best[new_state] = (new_score, state)

    # Complete states: remaining surface is exactly the last word's tail.
    best_final: tuple[float, tuple[int, int]] | None = None
    for (pos, j), (score, _) in best.items():
        if surface[pos:] == lattice.tails[j]:
            if best_final is None or score > best_final[0]:
                best_final = (score, (pos, j))
    if best_final is None:
        return None

    words: list[int] = []
    state: tuple[int, int] | None = best_final[1]
    while state is not None:
        words.append(state[1])
        state = best[state][1]
    words.reverse()
    return words, best_final[0]


def enumerate_segmentations(
    surface: str, lattice: Lattice, cap: int = 24
) -> list[list[int]]:
    """Enumerate up to ``cap`` distinct segmentations (for hard negatives)."""
    results: list[list[int]] = []
    n = len(surface)

    def rec(pos: int, last: int, acc: list[int]) -> None:
        if len(results) >= cap:
            return
        if surface[pos:] == lattice.tails[last]:
            results.append(list(acc))
            # A longer segmentation may also exist; keep exploring.
        options = (lattice.trans_by_first[last].get(surface[pos], [])
                   if pos < n else [])
        for j, text in options:
            if pos + len(text) <= n and surface.startswith(text, pos):
                acc.append(j)
                rec(pos + len(text), j, acc)
                acc.pop()
                if len(results) >= cap:
                    return

    for j, h in enumerate(lattice.heads):
        if surface.startswith(h):
            rec(len(h), j, [j])
            if len(results) >= cap:
                break
    return results


def decode_greedy(surface: str, lattice: Lattice) -> list[int] | None:
    """Greedy longest-match baseline (sandhi-aware, no backtracking).

    At each step take the candidate word that consumes the most surface
    characters (ties broken by frequency).  If it walks into a dead end it
    fails outright — that brittleness is the point of the baseline.
    """
    lex = lattice.lex
    # First word: longest head match, but the head alone is weak evidence,
    # so require the following boundary to be resolvable too (handled by
    # simply taking the longest head and letting the loop fail if wrong).
    candidates = [j for j, h in enumerate(lattice.heads) if surface.startswith(h)]
    if not candidates:
        return None
    first = max(candidates, key=lambda j: (len(lattice.heads[j]), lex.log_freq[j]))
    words = [first]
    pos = len(lattice.heads[first])
    last = first
    while surface[pos:] != lattice.tails[last]:
        if pos >= len(surface):
            return None
        row = lattice.trans[last]
        options = [
            j for j, text in lattice.trans_by_first[last].get(surface[pos], [])
            if surface.startswith(text, pos)
        ]
        if not options:
            return None
        nxt = max(options, key=lambda j: (len(row[j]), lex.log_freq[j]))
        pos += len(row[nxt])
        words.append(nxt)
        last = nxt
        if len(words) > 12:  # safety net against pathological loops
            return None
    return words
