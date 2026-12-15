"""External sandhi (joining) rules for Sanskrit, in IAST transliteration.

This module implements a documented subset of the classical external-sandhi
rules (the rules that apply where two words meet), following the standard
presentation found in Sanskrit grammars (e.g. Whitney, *Sanskrit Grammar*,
ch. V; Coulson, *Teach Yourself Sanskrit*, lessons on external sandhi).

Covered rule families
---------------------
1. Vowel sandhi (svara-sandhi)
   * a/ā + a/ā -> ā            (deva + ālaya -> devālaya)
   * a/ā + i/ī -> e            (sura + indra -> surendra)
   * a/ā + u/ū -> o            (sūrya + udaya -> sūryodaya)
   * a/ā + ṛ   -> ar           (mahā + ṛṣi -> maharṣi)
   * a/ā + e/ai -> ai          (sadā + eva -> sadaiva)
   * a/ā + o/au -> au
   * i/ī + i/ī -> ī ;  i/ī + other vowel -> y + vowel  (nadī + atra -> nadyatra)
   * u/ū + u/ū -> ū ;  u/ū + other vowel -> v + vowel  (guru + ādeśa -> gurvādeśa)
   * ṛ + vowel -> r + vowel
   * e + vowel -> ay + vowel ; o + vowel -> av + vowel   (internal-sandhi form)
   * ai + vowel -> āy + vowel ; au + vowel -> āv + vowel
2. Visarga sandhi
   * aḥ + a            -> o + ’ (avagraha)   (rāmaḥ + atra -> rāmo ’tra)
   * aḥ + voiced sound -> o                  (rāmaḥ + gacchati -> rāmo gacchati)
   * aḥ + other vowel  -> a (visarga drops)  (rāmaḥ + uvāca -> rāma uvāca)
   * āḥ + vowel/voiced -> ā (visarga drops)  (devāḥ + gacchanti -> devā gacchanti)
   * iḥ/uḥ + vowel/voiced -> ir/ur          (agniḥ + atra -> agnir atra)
   * aḥ + r            -> ā + r              (punaḥ + ramate -> punā ramate)
   * ḥ + c/ch -> śc/ch ; ḥ + ṭ/ṭh -> ṣṭ/ṭh ; ḥ + t/th -> st/th
   * ḥ + ś/ṣ/s -> śś/ṣṣ/ss (assimilation to the sibilant)
   * ḥ + k/kh/p/ph -> ḥ (unchanged, the common written form)
3. Consonant assimilation (vyañjana-sandhi, common cases)
   * final t + voiced consonant/vowel -> d   (tat + atra -> tad atra)
   * t + ś -> cch ; t + c/ch -> cc/ch ; t + j -> jj ; t + ṭ -> ṭṭ ; t + l -> ll ;
     t + n -> nn
   * final k + voiced/vowel -> g ; final ṭ + voiced/vowel -> ḍ
   * final n + c/ch -> ñc/ch ; n + j -> ñj ; n + ṭ/ḍ -> ṇṭ/ḍ ; n + ś -> ñś ;
     n + p/ph/b/bh/m -> m + that consonant
   * final m + consonant -> ṃ + consonant (anusvāra) ; m + vowel unchanged

Known limits (stated honestly): this is NOT the full Pāṇinian system.
Not covered: optional rules (e.g. ḥ before k/p optionally becoming jihvāmūlīya/
upadhmānīya, n + ś optionally ñcch), the e/o + a avagraha form used in external
sandhi (we use the internal ay/av form, appropriate for compounds), final
consonant simplifications beyond the cases above, ṝ/ḷ vocalics, and accent.
The splitter therefore only has to invert exactly the rules implemented here.
"""

from __future__ import annotations

VOWELS = set("aāiīuūṛeo")  # ai/au handled as two-character units
VOICED_CONSONANTS = set("gṅjñḍṇdnbm yrlvh".replace(" ", ""))
SIBILANTS = set("śṣs")
STOPS_VOICELESS = set("kṭtpc")


def _final_unit(word: str) -> tuple[str, str]:
    """Split a word into (stem, final_unit).

    The final unit is the part of the word that sandhi can rewrite: the last
    two characters for visarga endings (aḥ, iḥ, ...) and diphthongs (ai, au),
    otherwise the last character.
    """
    if len(word) >= 2 and (word[-1] == "ḥ" or word[-2:] in ("ai", "au")):
        return word[:-2], word[-2:]
    return word[:-1], word[-1:]


def _starts_with_vowel(word: str) -> bool:
    return bool(word) and (word[0] in VOWELS)


def merge(final_unit: str, right_word: str) -> tuple[str, int]:
    """Surface form replacing ``final_unit`` + the next word's first unit.

    Returns (surface_text, n_chars_consumed_from_right_word).  The first unit
    of the right word is two characters for ai/au-initial words, else one.
    """
    a = final_unit
    b = right_word[:2] if right_word[:2] in ("ai", "au") else right_word[0]
    consumed = len(b)

    # --- visarga -----------------------------------------------------------
    if a.endswith("ḥ"):
        base = a[0]  # vowel before the visarga: a, ā, i, u, ...
        if b in "cC":
            return (base + "ś" + b), consumed
        if b in "ṭṬ":
            return (base + "ṣ" + b), consumed
        if b in "tT":
            return (base + "s" + b), consumed
        if b in SIBILANTS:
            return (base + b + b), consumed  # ḥ assimilates: rāmaḥ śete -> rāmaśśete
        if b in "kK pP".replace(" ", ""):
            return (a + b), consumed  # visarga retained in writing
        # vowel or voiced consonant follows
        if base == "a":
            if b == "a":
                return ("o’"), consumed  # rāmaḥ atra -> rāmo ’tra (avagraha)
            if b == "r":
                return ("ār"), consumed  # punaḥ ramate -> punā ramate
            if _starts_with_vowel(b):
                return ("a" + b), consumed  # visarga drops before other vowels
            return ("o" + b), consumed  # before voiced consonants
        if base == "ā":
            return ("ā" + b), consumed  # visarga drops
        # iḥ, uḥ, ṛḥ, eḥ, oḥ -> r
        return (base + "r" + b), consumed

    # --- vowel + vowel ------------------------------------------------------
    if a in ("a", "ā") and b[0] in VOWELS:
        if b == "ai":
            return ("ai"), consumed
        if b == "au":
            return ("au"), consumed
        if b in "aā":
            return ("ā"), consumed
        if b in "iī":
            return ("e"), consumed
        if b in "uū":
            return ("o"), consumed
        if b == "ṛ":
            return ("ar"), consumed
        if b == "e":
            return ("ai"), consumed
        if b == "o":
            return ("au"), consumed
    if a in ("i", "ī") and b[0] in VOWELS:
        if b in "iī":
            return ("ī"), consumed
        return ("y" + b), consumed
    if a in ("u", "ū") and b[0] in VOWELS:
        if b in "uū":
            return ("ū"), consumed
        return ("v" + b), consumed
    if a == "ṛ" and b[0] in VOWELS:
        return ("r" + b), consumed
    if a == "e" and b[0] in VOWELS:
        return ("ay" + b), consumed
    if a == "o" and b[0] in VOWELS:
        return ("av" + b), consumed
    if a == "ai" and b[0] in VOWELS:
        return ("āy" + b), consumed
    if a == "au" and b[0] in VOWELS:
        return ("āv" + b), consumed

    # --- consonant assimilation --------------------------------------------
    voiced_next = b in VOICED_CONSONANTS or b[0] in VOWELS
    if a == "t":
        if b == "ś":
            return ("cch"), consumed
        if b == "c":
            return ("cc"), consumed
        if b == "j":
            return ("jj"), consumed
        if b == "ṭ":
            return ("ṭṭ"), consumed
        if b == "l":
            return ("ll"), consumed
        if b == "n":
            return ("nn"), consumed
        if voiced_next:
            return ("d" + b), consumed
    if a == "k" and voiced_next:
        return ("g" + b), consumed
    if a == "ṭ" and voiced_next:
        return ("ḍ" + b), consumed
    if a == "n":
        if b in "cC":
            return ("ñ" + b), consumed
        if b in "jJ":
            return ("ñ" + b), consumed
        if b in "ṭḍ":
            return ("ṇ" + b), consumed
        if b == "ś":
            return ("ñś"), consumed
        if b in "pPbB m".replace(" ", ""):
            return ("m" + b), consumed
    if a == "m" and b[0] not in VOWELS:
        return ("ṃ" + b), consumed

    # No rule applies: plain concatenation of the boundary characters.
    return (a + b), consumed


def boundary_surface(left_word: str, right_word: str) -> tuple[str, int]:
    """Surface string for the junction of two words.

    This is the surface contribution of ``left_word``'s final unit together
    with ``right_word``'s first character, e.g. boundary_surface('deva',
    'ālaya') == ('vā', 1).  The decoder uses this to match candidate words against
    a surface string without committing to the left word's final characters
    before the right word is known.
    """
    stem, unit = _final_unit(left_word)
    # Characters of the left word between the decoder's consumed prefix
    # (word[:-2]) and the final unit must be reproduced verbatim.
    prefix = head(left_word)
    middle = stem[len(prefix):] if len(stem) >= len(prefix) else ""
    text, consumed = merge(unit, right_word)
    return middle + text, consumed


def tail(word: str) -> str:
    """The pending tail of a word: the part sandhi may rewrite.

    Two characters normally (to cover aḥ/iḥ/ai/au endings), but only one for
    two-character words, whose first character is already consumed by the
    preceding boundary.
    """
    return word[-2:] if len(word) >= 3 else word[-1:]


def head(word: str) -> str:
    """The part of a word before its tail; never rewritten by sandhi."""
    return word[:len(word) - len(tail(word))]


def join(left: str, right: str) -> str:
    """Join two words applying sandhi at the junction."""
    stem, unit = _final_unit(left)
    text, consumed = merge(unit, right)
    return stem + text + right[consumed:]


def join_all(words: list[str]) -> str:
    """Join a sequence of words left to right (compound formation)."""
    if not words:
        return ""
    surface = words[0]
    for w in words[1:]:
        surface = join(surface, w)
    return surface


def rule_applied(left: str, right: str) -> bool:
    """True if sandhi changed anything at this junction."""
    return join(left, right) != left + right
