"""Unit tests for individual sandhi rules (IAST)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sandhi_rules import boundary_surface, join, join_all, rule_applied


def test_a_plus_long_a_gives_long_a():
    assert join("deva", "ālaya") == "devālaya"
    assert join("vidyā", "ālaya") == "vidyālaya"


def test_a_plus_i_gives_e():
    assert join("sura", "indra") == "surendra"
    assert join("deva", "iva") == "deveva"


def test_a_plus_u_gives_o():
    assert join("sūrya", "udaya") == "sūryodaya"
    assert join("gaṅgā", "udaka") == "gaṅgodaka"


def test_a_plus_vocalic_r_gives_ar():
    assert join("mahā", "ṛṣi") == "maharṣi"


def test_a_plus_e_gives_ai():
    assert join("sadā", "eva") == "sadaiva"


def test_a_plus_ai_au():
    assert join("deva", "aiśvarya") == "devaiśvarya"
    assert join("deva", "auṣadhi") == "devauṣadhi"


def test_i_becomes_y_before_dissimilar_vowel():
    assert join("nadī", "atra") == "nadyatra"
    assert join("hari", "atra") == "haryatra"


def test_i_plus_i_gives_long_i():
    assert join("nadī", "iva") == "nadīva"


def test_u_becomes_v_before_dissimilar_vowel():
    assert join("guru", "ādeśa") == "gurvādeśa"
    assert join("madhu", "atra") == "madhvatra"


def test_vocalic_r_becomes_r():
    assert join("pitṛ", "atra") == "pitratra"


def test_e_o_diphthong_internal_forms():
    assert join("te", "atra") == "tayatra"
    assert join("gau", "atra") == "gāvatra"


def test_visarga_a_plus_a_avagraha():
    assert join("rāmaḥ", "atra") == "rāmo’tra"


def test_visarga_a_before_voiced_consonant_gives_o():
    assert join("rāmaḥ", "gacchati") == "rāmogacchati"
    assert join("devaḥ", "vadati") == "devovadati"


def test_visarga_a_drops_before_other_vowels():
    assert join("rāmaḥ", "uvāca") == "rāmauvāca"
    assert join("rāmaḥ", "iva") == "rāmaiva"


def test_visarga_long_a_drops():
    assert join("devāḥ", "gacchanti") == "devāgacchanti"


def test_visarga_i_u_become_r():
    assert join("agniḥ", "atra") == "agniratra"
    assert join("guruḥ", "vadati") == "gururvadati"


def test_visarga_before_r_lengthens():
    assert join("punaḥ", "ramate") == "punāramate"


def test_visarga_assimilates_to_sibilant():
    assert join("manaḥ", "śānti") == "manaśśānti"
    assert join("rāmaḥ", "sītā") == "rāmassītā"


def test_visarga_before_t_c():
    assert join("rāmaḥ", "tathā") == "rāmastathā"
    assert join("rāmaḥ", "ca") == "rāmaśca"


def test_final_t_assimilation():
    assert join("tat", "śabda") == "tacchabda"
    assert join("tat", "ca") == "tacca"
    assert join("tat", "jaya") == "tajjaya"
    assert join("tat", "loka") == "talloka"
    assert join("tat", "nāma") == "tannāma"


def test_final_t_voices_before_vowel():
    assert join("tat", "atra") == "tadatra"
    assert join("mahat", "gacchati") == "mahadgacchati"


def test_final_k_voices():
    assert join("vāk", "devī") == "vāgdevī"


def test_final_n_assimilation():
    assert join("mahān", "ca") == "mahāñca"
    assert join("mahān", "paśyati") == "mahāmpaśyati"


def test_final_m_becomes_anusvara():
    assert join("sam", "gacchati") == "saṃgacchati"
    assert join("sam", "atra") == "samatra"  # before vowel: unchanged


def test_join_all_compound():
    assert join_all(["deva", "ālaya", "dvāra"]) == "devālayadvāra"
    assert join_all(["sūrya", "udaya"]) == "sūryodaya"
    assert join_all([]) == ""


def test_boundary_surface_and_rule_applied():
    assert boundary_surface("deva", "ālaya") == ("vā", 1)
    assert rule_applied("deva", "ālaya") is True
    assert rule_applied("deva", "gacchati") is False
