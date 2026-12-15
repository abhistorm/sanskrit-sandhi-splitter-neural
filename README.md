# Sanskrit Sandhi Splitter — Lexicon + DP + Neural Boundary Scorer

Segmenting sandhi-joined Sanskrit back into its component words, combining a
hand-built lexicon and a dynamic-programming decoder over a **sandhi-aware
lattice** with a **character-aware neural boundary scorer** written from
scratch in pure NumPy (embeddings + MLP, hand-derived backprop, Adam — no
scikit-learn, no autograd).

```text
devālaya    → deva + ālaya        (देवालय → देव + आलय)
sūryodaya   → sūrya + udaya       (सूर्योदय → सूर्य + उदय)
maharṣi     → mahā + ṛṣi         (महर्षि → महा + ऋषि)
manaśśānti  → manaḥ + śānti       (मनश्शान्ति → मनः + शान्ति)
tattva      → tat + tva           (तत्त्व → तत् + त्व)
```

## Why this is not ordinary word segmentation

Sandhi rewrites the junction between words, so components usually do **not**
appear verbatim in the surface string: in `devālaya` neither `deva` nor
`ālaya` is a substring. A substring segmenter cannot even represent the
correct answer. This project handles that by making the decoder
sandhi-aware: each word is placed with its final one/two characters left
"pending", and the pending tail is resolved against the next word's first
unit using explicit sandhi rules (see `src/sandhi_rules.py`).

## Results (held-out test, unseen word combinations)

Test set: 1,500 synthetic compounds (500 each of 2, 3 and 4 components) whose
exact component combinations never appear in training. 9.0% of test surfaces
admit more than one valid lexicon segmentation (mean 1.11 segmentations,
capped at 24) — those are the cases scoring has to resolve. All numbers below
are taken from `results/results.json`, produced by actually running
`scripts/run_experiment.py` (seeded, ~90 s).

| Method | Exact-match | Boundary P | Boundary R | Boundary F1 | Word accuracy |
|---|---|---|---|---|---|
| Greedy longest-match | 0.431 | 0.999 | 0.392 | 0.563 | 0.405 |
| DP + unigram frequency | 0.948 | 0.981 | 0.999 | 0.990 | 0.982 |
| **DP + neural boundary scorer** | **0.978** | **0.998** | **0.999** | **0.998** | **0.992** |

Exact-match by compound length:

| Method | 2 words | 3 words | 4 words |
|---|---|---|---|
| Greedy longest-match | 0.580 | 0.398 | 0.316 |
| DP + unigram frequency | 0.978 | 0.936 | 0.930 |
| **DP + neural boundary scorer** | **0.990** | **0.982** | **0.962** |

The neural scorer cuts the unigram DP's error rate by more than half
(5.2% → 2.2% of compounds wrong). Its remaining errors are almost all
"wrong split, same number of words" (31 of 33 errors); the unigram DP's
errors are dominated by inserting extra short words (55 wrong-word-count
errors vs 2 for the neural model).

![Exact-match by compound length](docs/images/accuracy_by_length.png)
![Boundary precision/recall/F1](docs/images/boundary_f1_comparison.png)
![Error breakdown](docs/images/error_breakdown.png)

### Worked examples from the test set (neural correct, unigram wrong)

| Surface | Gold = neural prediction | Unigram DP prediction |
|---|---|---|
| vyayanāthavīthyāśrama | vyaya + nātha + vīthī + āśrama | vyaya + na + atha + vīthī + āśrama |
| tatsūryendra | tat + sūryā + indra | tat + sūrya + indra |
| aṅgaṇavidyāpriya | aṅgaṇa + vidyā + apriya | aṅgaṇa + vidyā + priya |
| puruṣārthavidyāsadā | puruṣārtha + vidyā + sadā | puruṣa + artha + vidyā + sadā |
| kārāmāprabhu | kā + rāmā + prabhu | kaḥ + rāmā + prabhu |
| āhāraśaradcintānādi | āhāra + śarad + cintā + anādi | āhāra + śarad + cintā + na + ādi |

These are the classic sandhi ambiguities: a long vowel can belong to either
side of the junction (`nātha` vs `na + atha`, `sūryā + indra` vs
`sūrya + indra` — both join to `sūryendra`), and frequency alone prefers
splitting into short common words. The boundary scorer resolves them from
learned component compatibility.

### Sandhi rules implemented (examples)

| Rule | Example | Devanagari |
|---|---|---|
| a + ā → ā | deva + ālaya → devālaya | देव + आलय → देवालय |
| a + u → o | sūrya + udaya → sūryodaya | सूर्य + उदय → सूर्योदय |
| ā + ṛ → ar | mahā + ṛṣi → maharṣi | महा + ऋषि → महर्षि |
| a + ai → ai | deva + aiśvarya → devaiśvarya | देव + ऐश्वर्य → देवैश्वर्य |
| ī + a → ya | nadī + atra → nadyatra | नदी + अत्र → नद्यत्र |
| u + ā → vā | guru + ādeśa → gurvādeśa | गुरु + आदेश → गुर्वादेश |
| aḥ + a → o' | rāmaḥ + atra → rāmo'tra | रामः + अत्र → रामोऽत्र |
| aḥ + voiced → o | rāmaḥ + gacchati → rāmogacchati | रामः + गच्छति → रामोगच्छति |
| ḥ + ś → śś | manaḥ + śānti → manaśśānti | मनः + शान्ति → मनश्शान्ति |
| t + ś → cch | tat + śabda → tacchabda | तत् + शब्द → तच्छब्द |
| m + consonant → ṃ | sam + gacchati → saṃgacchati | सम् + गच्छति → संगच्छति |

## Method

1. **Lexicon** (`src/lexicon.py`): 543 real Sanskrit words in IAST
   (stems, some nominative forms in -ḥ, pronouns, particles, and a few
   lexicalised compounds such as `devālaya` that create genuine ambiguity),
   each tagged with a semantic field. Frequencies are synthetic
   (seeded log-normal) and labelled as such.
2. **Sandhi rules** (`src/sandhi_rules.py`): a documented subset of
   classical external sandhi — vowel sandhi (guṇa/vṛddhi, yaṇ, ay/av/āy/āv),
   visarga sandhi, and common consonant assimilation (t/k/ṭ voicing,
   t + ś → cch, n/m assimilation to anusvāra, etc.).
3. **Data** (`src/data.py`): synthetic compounds of 2–4 components sampled
   with semantic-coherence preferences (components prefer compatible
   fields, as real compounds do) and joined with the rules above.
   Train/dev/test = 6,000 / 600 / 1,500, split by compound identity so test
   combinations are unseen.
4. **Decoder** (`src/decoder.py`): Viterbi DP over states
   (surface position, last word), where transitions consume the
   sandhi-resolved boundary text plus the next word's middle. All three
   methods share this exact lattice — only scoring differs.
5. **Neural boundary scorer** (`src/model.py`): MLP over learned left/right
   word embeddings (16-d each), phonetic-class one-hots of the junction
   characters, and numeric features (log-frequencies, lengths, whether
   sandhi fired, length change). Trained as binary classification on
   12,000 gold adjacent pairs vs 621 hard negatives (pairs from alternative
   valid segmentations of training surfaces) and 11,270 random negatives,
   with hand-written Adam; training loss 0.772 → 0.625 over 50 epochs.
   Decoder weights (frequency weight, pair weight, per-word penalty) are
   tuned on dev; the chosen configuration uses the neural score with a
   per-word penalty and no unigram term.
6. **Baselines** (`src/baselines.py`): greedy longest-match (sandhi-aware,
   no backtracking — it walks into dead ends on 56.4% of test compounds)
   and DP with unigram log-frequency scoring.

## How to run

```bash
pip install -r requirements.txt   # numpy, matplotlib only
python3 scripts/run_experiment.py # regenerates results/results.json + figures (~90 s)
python3 tests/run_tests.py        # 40 tests, plain runner (pytest also works)
```

## Project structure

```text
src/
  lexicon.py        543-word lexicon, semantic fields, synthetic frequencies
  sandhi_rules.py   documented external-sandhi rule set (join / boundary)
  data.py           synthetic compound generation + training-pair mining
  model.py          neural boundary scorer from scratch (NumPy + Adam)
  decoder.py        sandhi-aware lattice, Viterbi DP, greedy, enumeration
  baselines.py      greedy longest-match and unigram-DP baselines
  metrics.py        exact-match, boundary P/R/F1, word accuracy, errors
scripts/
  run_experiment.py end-to-end training, tuning, evaluation, figures
tests/              40 tests (individual rules, DP optimality vs brute
                    force, gradient check, split disjointness, ...)
results/results.json
docs/images/        accuracy_by_length.png, boundary_f1_comparison.png,
                    error_breakdown.png
```

## Caveats — read before quoting numbers

- **The data is synthetic.** Compounds are generated from the lexicon with
  the implemented rules and a disclosed semantic-coherence sampling process.
  The numbers measure how well each method inverts *this* generation
  process on unseen combinations; they are not accuracy on real Sanskrit
  text, where morphology, unknown words and a far larger lexicon dominate
  the difficulty.
- **Rule coverage is a subset** of the Pāṇinian system: no optional rules
  (e.g. visarga optionally retained before ś/ṣ/s), internal ay/av forms for
  e/o + vowel instead of the external avagraha form, no ṝ/ḷ vocalics, no
  accent, and only common consonant assimilations. The splitter only has to
  invert the rules that generated the data.
- **Closed lexicon:** every component must be in the 543-word lexicon;
  there is no unknown-word handling. Frequencies are synthetic.
- Internal representation is IAST transliteration; Devanagari is shown for
  examples only. Boundary F1 uses surface character offsets, so genuinely
  ambiguous splits can share boundaries — exact-match is the stricter,
  headline metric.

## License

MIT — see `LICENSE`.
