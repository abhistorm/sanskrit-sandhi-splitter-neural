"""A small hand-built Sanskrit lexicon in IAST transliteration.

Each entry is (word, semantic_field).  The words are real Sanskrit vocabulary
(common nouns, adjectives and particles, mostly in stem form, plus some
nominative-singular forms in -ḥ so visarga sandhi occurs).  A few lexicalised
compounds (devālaya, vidyālaya, sūryodaya, maharṣi) are included on purpose:
they create genuine segmentation ambiguity of exactly the kind a real splitter
faces.

Word frequencies are SYNTHETIC: drawn once from a seeded log-normal
distribution.  They stand in for corpus frequencies and are labelled as such
in the README.  Semantic fields are used only by the synthetic data generator
(compounds prefer semantically coherent components, as real compounds do);
the splitter itself never sees the fields.
"""

from __future__ import annotations

import numpy as np

FIELDS = ["divine", "nature", "human", "abstract", "place", "quality"]

_ENTRIES: list[tuple[str, str]] = [
    # divine / sacred
    ("deva", "divine"), ("devī", "divine"), ("devaḥ", "divine"),
    ("īśvara", "divine"), ("śiva", "divine"), ("viṣṇu", "divine"),
    ("brahmā", "divine"), ("indra", "divine"), ("agni", "divine"),
    ("agniḥ", "divine"), ("vāyu", "divine"), ("vāyuḥ", "divine"),
    ("sūrya", "divine"), ("sūryaḥ", "divine"), ("candra", "divine"),
    ("candraḥ", "divine"), ("gaṅgā", "divine"), ("yamunā", "divine"),
    ("sarasvatī", "divine"), ("lakṣmī", "divine"), ("durgā", "divine"),
    ("kṛṣṇa", "divine"), ("rāma", "divine"), ("rāmaḥ", "divine"),
    ("hari", "divine"), ("guru", "divine"), ("guruḥ", "divine"),
    ("ṛṣi", "divine"), ("muni", "divine"), ("yogī", "divine"),
    ("tapas", "divine"), ("mantra", "divine"), ("yajña", "divine"),
    ("homa", "divine"), ("pūjā", "divine"), ("stotra", "divine"),
    ("ātman", "divine"), ("brahman", "divine"), ("mokṣa", "divine"),
    ("dharma", "divine"), ("karma", "divine"), ("yoga", "divine"),
    ("bhakti", "divine"), ("śānti", "divine"), ("ānanda", "divine"),
    ("aiśvarya", "divine"), ("ojas", "divine"), ("tejas", "divine"),
    ("maharṣi", "divine"), ("tat", "abstract"), ("sat", "abstract"),
    ("vāk", "abstract"), ("manaḥ", "abstract"), ("punaḥ", "abstract"),
    # nature
    ("vana", "nature"), ("nadī", "nature"), ("giri", "nature"),
    ("parvata", "nature"), ("vṛkṣa", "nature"), ("puṣpa", "nature"),
    ("phala", "nature"), ("patra", "nature"), ("mūla", "nature"),
    ("śākhā", "nature"), ("megha", "nature"), ("varṣā", "nature"),
    ("vṛṣṭi", "nature"), ("jala", "nature"), ("bhūmi", "nature"),
    ("pṛthivī", "nature"), ("ākāśa", "nature"), ("vāta", "nature"),
    ("uṣā", "nature"), ("rātri", "nature"), ("dina", "nature"),
    ("kāla", "nature"), ("ṛtu", "nature"), ("vasanta", "nature"),
    ("grīṣma", "nature"), ("śarad", "nature"), ("hemanta", "nature"),
    ("śiśira", "nature"), ("samudra", "nature"), ("sāgara", "nature"),
    ("tīra", "nature"), ("kūla", "nature"), ("dvīpa", "nature"),
    ("arṇava", "nature"), ("gau", "nature"), ("nau", "place"),
    ("auṣadhi", "nature"), ("oṣadhi", "nature"), ("anna", "nature"),
    ("kṣīra", "nature"), ("ghṛta", "nature"), ("madhu", "nature"),
    ("rasa", "nature"), ("udaya", "nature"), ("asta", "nature"),
    ("sūryodaya", "nature"),
    # human / society
    ("nara", "human"), ("nārī", "human"), ("manuṣya", "human"),
    ("putra", "human"), ("putraḥ", "human"), ("putrī", "human"),
    ("mātā", "human"), ("pitā", "human"), ("bhrātā", "human"),
    ("svasā", "human"), ("mitra", "human"), ("mitraḥ", "human"),
    ("śatru", "human"), ("rājā", "human"), ("prajā", "human"),
    ("jana", "human"), ("loka", "human"), ("śiṣya", "human"),
    ("ācārya", "human"), ("paṇḍita", "human"), ("kavi", "human"),
    ("sevaka", "human"), ("rakṣaka", "human"), ("dātā", "human"),
    ("netā", "human"), ("kartā", "human"), ("bhartā", "human"),
    # abstract
    ("satya", "abstract"), ("jñāna", "abstract"), ("buddhi", "abstract"),
    ("mana", "abstract"), ("citta", "abstract"), ("hṛdaya", "abstract"),
    ("prāṇa", "abstract"), ("jīva", "abstract"), ("deha", "abstract"),
    ("śarīra", "abstract"), ("indriya", "abstract"), ("viṣaya", "abstract"),
    ("sukha", "abstract"), ("duḥkha", "abstract"), ("bhaya", "abstract"),
    ("krodha", "abstract"), ("lobha", "abstract"), ("moha", "abstract"),
    ("kāma", "abstract"), ("prema", "abstract"), ("dayā", "abstract"),
    ("karuṇā", "abstract"), ("maitrī", "abstract"), ("ahiṃsā", "abstract"),
    ("tyāga", "abstract"), ("vairāgya", "abstract"), ("viveka", "abstract"),
    ("śraddhā", "abstract"), ("mukti", "abstract"), ("bandha", "abstract"),
    ("janma", "abstract"), ("maraṇa", "abstract"), ("saṃsāra", "abstract"),
    ("māyā", "abstract"), ("avidyā", "abstract"), ("prakṛti", "abstract"),
    ("puruṣa", "abstract"), ("guṇa", "abstract"), ("doṣa", "abstract"),
    ("pāpa", "abstract"), ("puṇya", "abstract"), ("svarga", "abstract"),
    ("naraka", "abstract"), ("vidyā", "abstract"), ("artha", "abstract"),
    ("śabda", "abstract"), ("vāṇī", "abstract"), ("bhāṣā", "abstract"),
    ("kathā", "abstract"), ("gīta", "abstract"), ("nāma", "abstract"),
    ("rūpa", "abstract"), ("varṇa", "abstract"), ("gati", "abstract"),
    ("sthiti", "abstract"), ("vṛddhi", "abstract"), ("kṣaya", "abstract"),
    ("laya", "abstract"), ("patana", "abstract"), ("jaya", "abstract"),
    ("vijaya", "abstract"), ("parājaya", "abstract"), ("rakṣā", "abstract"),
    ("sevā", "abstract"), ("dāna", "abstract"), ("ekatva", "abstract"),
    # place / objects
    ("grāma", "place"), ("nagara", "place"), ("gṛha", "place"),
    ("dvāra", "place"), ("śālā", "place"), ("ālaya", "place"),
    ("devālaya", "place"), ("vidyālaya", "place"), ("mandira", "place"),
    ("sthāna", "place"), ("āsana", "place"), ("śayana", "place"),
    ("bhojana", "place"), ("pāna", "place"), ("snāna", "place"),
    ("yāna", "place"), ("vāhana", "place"), ("mārga", "place"),
    ("patha", "place"), ("setu", "place"), ("prākāra", "place"),
    ("pustaka", "place"), ("gamana", "place"), ("āgamana", "place"),
    ("ayana", "place"), ("atra", "place"), ("tatra", "place"),
    ("kutra", "place"), ("sarvatra", "place"), ("iha", "place"),
    # qualities / particles
    ("mahat", "quality"), ("mahān", "quality"), ("laghu", "quality"),
    ("dīrgha", "quality"), ("hrasva", "quality"), ("nava", "quality"),
    ("purāṇa", "quality"), ("śubha", "quality"), ("aśubha", "quality"),
    ("priya", "quality"), ("apriya", "quality"), ("sundara", "quality"),
    ("madhura", "quality"), ("kaṭu", "quality"), ("tikta", "quality"),
    ("uṣṇa", "quality"), ("śīta", "quality"), ("śītala", "quality"),
    ("śuddha", "quality"), ("aśuddha", "quality"), ("pūrṇa", "quality"),
    ("śūnya", "quality"), ("rikta", "quality"), ("sthira", "quality"),
    ("cala", "quality"), ("jaḍa", "quality"), ("cetana", "quality"),
    ("eka", "quality"), ("sadā", "quality"), ("tadā", "quality"),
    ("yadā", "quality"), ("kadā", "quality"), ("atha", "quality"),
    ("tataḥ", "quality"), ("yataḥ", "quality"), ("ca", "quality"),
    ("na", "quality"), ("hi", "quality"), ("vā", "quality"),
    ("tu", "quality"), ("api", "quality"), ("eva", "quality"),
    ("iva", "quality"), ("sma", "quality"), ("kila", "quality"),
    ("vai", "quality"), ("aho", "quality"), ("sam", "quality"),
    # --- expanded vocabulary: pronouns, verb forms, derived nouns, and
    # --- morphologically related pairs (a/ā, i/ī, a-/an- prefixes) that
    # --- create genuine segmentation ambiguity
    ("śivā", "divine"), ("kṛṣṇā", "divine"), ("rāmā", "divine"),
    ("sūryā", "divine"), ("śakti", "divine"), ("amṛta", "divine"),
    ("mṛta", "abstract"), ("nanda", "human"), ("ārāma", "place"),
    ("kāśa", "nature"), ("ācāra", "abstract"), ("cāra", "human"),
    ("āhāra", "place"), ("hāra", "abstract"), ("ādeśa", "abstract"),
    ("deśa", "place"), ("āśrama", "place"), ("śrama", "abstract"),
    ("hiṃsā", "abstract"), ("adharma", "abstract"), ("asatya", "abstract"),
    ("ajñāna", "abstract"), ("akāla", "abstract"), ("anātha", "human"),
    ("nātha", "human"), ("ananta", "abstract"), ("anta", "abstract"),
    ("anādi", "abstract"), ("ādi", "abstract"), ("aneka", "quality"),
    ("anṛta", "abstract"), ("ṛta", "abstract"), ("nada", "nature"),
    ("tva", "abstract"), ("sattva", "abstract"), ("tattva", "abstract"),
    ("saḥ", "human"), ("sā", "human"), ("etat", "abstract"),
    ("idam", "abstract"), ("ayam", "human"), ("iyam", "human"),
    ("aham", "human"), ("tvam", "human"), ("kaḥ", "human"),
    ("kā", "human"), ("kim", "abstract"), ("yaḥ", "human"),
    ("yā", "human"), ("yat", "abstract"), ("eṣaḥ", "human"),
    ("eṣā", "human"), ("asti", "abstract"), ("bhavati", "abstract"),
    ("gacchati", "abstract"), ("paśyati", "abstract"), ("karoti", "abstract"),
    ("dadāti", "abstract"), ("nayati", "abstract"), ("vadati", "abstract"),
    ("hasati", "abstract"), ("tiṣṭhati", "abstract"), ("śṛṇoti", "abstract"),
    ("nayana", "human"), ("dhyāna", "abstract"), ("māna", "abstract"),
    ("āśā", "abstract"), ("icchā", "abstract"), ("cintā", "abstract"),
    ("gāthā", "abstract"), ("sāma", "divine"), ("yajus", "divine"),
    ("veda", "divine"), ("vedānta", "divine"), ("upaniṣad", "divine"),
    ("sūtra", "abstract"), ("śāstra", "abstract"), ("itihāsa", "abstract"),
    ("kāvya", "abstract"), ("nāṭaka", "abstract"), ("saṅgīta", "abstract"),
    ("nṛtya", "abstract"), ("vādya", "place"), ("citra", "abstract"),
    ("śilpa", "abstract"), ("kalā", "abstract"),
    ("aśva", "nature"), ("gaja", "nature"), ("siṃha", "nature"),
    ("vyāghra", "nature"), ("mṛga", "nature"), ("matsya", "nature"),
    ("kūrma", "nature"), ("sarpa", "nature"), ("nāga", "nature"),
    ("vānara", "nature"), ("ṛkṣa", "nature"), ("śaśa", "nature"),
    ("aja", "nature"), ("avi", "nature"), ("mahiṣa", "nature"),
    ("vṛṣabha", "nature"), ("dhenu", "nature"), ("vatsa", "nature"),
    ("taru", "nature"), ("latā", "nature"), ("gulma", "nature"),
    ("tṛṇa", "nature"), ("dhānya", "nature"), ("vrīhi", "nature"),
    ("yava", "nature"), ("godhūma", "nature"), ("śāli", "nature"),
    ("mudga", "nature"), ("māṣa", "nature"), ("tila", "nature"),
    ("sarṣapa", "nature"), ("ikṣu", "nature"), ("veṇu", "nature"),
    ("kadalī", "nature"), ("āmra", "nature"), ("jambū", "nature"),
    ("dāḍima", "nature"), ("drākṣā", "nature"), ("nārikela", "nature"),
    ("panasa", "nature"), ("bilva", "nature"), ("aśvattha", "nature"),
    ("vaṭa", "nature"), ("nimba", "nature"), ("tulasī", "nature"),
    ("kamala", "nature"), ("padma", "nature"), ("utpala", "nature"),
    ("kumuda", "nature"), ("mālā", "nature"), ("kusuma", "nature"),
    ("mañjarī", "nature"), ("aṅkura", "nature"), ("bīja", "nature"),
    ("sāra", "nature"), ("tvak", "nature"),
    ("śiśu", "human"), ("bāla", "human"), ("bālā", "human"),
    ("kumāra", "human"), ("kumārī", "human"), ("yuvā", "human"),
    ("yuvatī", "human"), ("vṛddha", "human"), ("vṛddhā", "human"),
    ("pati", "human"), ("patnī", "human"), ("bhāryā", "human"),
    ("jāyā", "human"), ("sakhā", "human"), ("sakhī", "human"),
    ("bandhu", "human"), ("suhṛt", "human"), ("ari", "human"),
    ("ripu", "human"), ("dūta", "human"), ("dāsa", "human"),
    ("dāsī", "human"), ("bhṛtya", "human"), ("svāmin", "human"),
    ("prabhu", "human"), ("īśa", "divine"), ("adhipa", "human"),
    ("senā", "human"), ("sainika", "human"), ("yodha", "human"),
    ("vīra", "human"), ("śūra", "human"), ("dhīra", "human"),
    ("budha", "human"), ("vidvān", "human"), ("jñānin", "human"),
    ("tapasvin", "human"), ("saṃnyāsin", "human"), ("brahmacārin", "human"),
    ("gṛhastha", "human"), ("vānaprastha", "human"),
    ("hetu", "abstract"), ("kāraṇa", "abstract"), ("kārya", "abstract"),
    ("prayojana", "abstract"), ("uddeśa", "abstract"), ("lakṣya", "abstract"),
    ("siddhi", "abstract"), ("ṛddhi", "abstract"), ("hāni", "abstract"),
    ("lābha", "abstract"), ("vyaya", "abstract"), ("dhana", "abstract"),
    ("puruṣārtha", "abstract"), ("saṃskāra", "abstract"),
    ("vāsanā", "abstract"), ("smṛti", "abstract"), ("mati", "abstract"),
    ("dhī", "abstract"), ("prajñā", "abstract"), ("medhā", "abstract"),
    ("pratibhā", "abstract"), ("tarka", "abstract"), ("nyāya", "abstract"),
    ("vaiśeṣika", "abstract"), ("sāṅkhya", "abstract"),
    ("mīmāṃsā", "abstract"), ("darśana", "abstract"), ("mata", "abstract"),
    ("siddhānta", "abstract"), ("pakṣa", "abstract"),
    ("pūrvapakṣa", "abstract"), ("uttarapakṣa", "abstract"),
    ("vāda", "abstract"), ("vivāda", "abstract"), ("saṃvāda", "abstract"),
    ("ākhyāna", "abstract"), ("upākhyāna", "abstract"),
    ("pura", "place"), ("purī", "place"), ("nagarī", "place"),
    ("rājadhānī", "place"), ("durga", "place"), ("koṭa", "place"),
    ("prāsāda", "place"), ("harmya", "place"), ("kuṭī", "place"),
    ("kuṭīra", "place"), ("maṭha", "place"), ("vihāra", "place"),
    ("caitya", "place"), ("stūpa", "place"), ("tīrtha", "place"),
    ("kṣetra", "place"), ("janapada", "place"), ("rāṣṭra", "place"),
    ("rājya", "place"), ("sāmrājya", "place"), ("cakra", "place"),
    ("maṇḍala", "place"), ("kośa", "place"), ("āpaṇa", "place"),
    ("haṭṭa", "place"), ("vīthī", "place"), ("rathyā", "place"),
    ("catvara", "place"), ("toraṇa", "place"), ("stambha", "place"),
    ("bhitti", "place"), ("aṅgaṇa", "place"), ("prāṅgaṇa", "place"),
    ("udyāna", "place"), ("upavana", "place"), ("saras", "place"),
    ("taḍāga", "place"), ("vāpī", "place"), ("kūpa", "place"),
    ("srota", "place"), ("dhārā", "place"), ("pravāha", "place"),
    ("velā", "place"), ("pulina", "place"), ("saikata", "place"),
    ("śikhara", "place"), ("śṛṅga", "place"), ("guhā", "place"),
    ("darī", "place"), ("kandarā", "place"), ("upatyakā", "place"),
    ("adhityakā", "place"),
]


class Lexicon:
    """Word list with synthetic frequencies and semantic fields."""

    def __init__(self, seed: int = 7) -> None:
        words = [w for w, _ in _ENTRIES]
        assert len(words) == len(set(words)), "duplicate lexicon entries"
        self.words: list[str] = words
        self.index: dict[str, int] = {w: i for i, w in enumerate(words)}
        self.field_of: list[int] = [FIELDS.index(f) for _, f in _ENTRIES]
        rng = np.random.default_rng(seed)
        # Synthetic corpus frequencies (log-normal). Short particles and a few
        # very common stems get a boost, as in real corpora.
        log_freq = rng.normal(0.0, 0.45, size=len(words))
        for i, w in enumerate(words):
            if len(w) <= 3:
                log_freq[i] += 0.5
        self.log_freq: np.ndarray = log_freq
        freq = np.exp(log_freq)
        self.prob: np.ndarray = freq / freq.sum()

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, word: str) -> bool:
        return word in self.index
