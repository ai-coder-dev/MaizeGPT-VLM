"""knowledge/advice.json must follow the ICAR-IIMR rules (Dec 2026 feedback).

* No variety/hybrid is named as resistant or tolerant (resistance advice stays generic).
* Chemical doses are farmer-usable: a number, English text (the UI is English).
* Advice comes from MaizeGPT-BE's shared problem cards, so the chatbot gives the same chemicals.

Run: python -m pytest tests -q
"""

import json
import re
from pathlib import Path

ADVICE = json.loads((Path(__file__).resolve().parents[1] / "knowledge" / "advice.json").read_text())
CULTIVAR = re.compile(r"\b(?:IMH|IQMH|DHM|PMH|HQPM|DMRH|DMH|HM|PEHM|LQMH|ISCH|CoH|COH|BH|PAC|JH|VL|APQH|BIO|NK|DKC|"
                      r"Vivek|Pusa|Shaktiman|Buland|Pratap|Prakash|Rajendra)\s*[-(]?\s*[A-Z]*\s*\d", re.IGNORECASE)
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def lines(entry):
    return entry.get("cultural", []) + entry.get("biological", [])


def test_no_cultivar_names_in_advice():
    offending = {pid: [l for l in lines(e) if CULTIVAR.search(l)] for pid, e in ADVICE.items()}
    assert not {k: v for k, v in offending.items() if v}


def test_chemicals_have_english_numeric_doses():
    for pid, entry in ADVICE.items():
        for chem in entry.get("chemical", []):
            assert re.search(r"\d", chem["dose"]), (pid, chem)
            assert not DEVANAGARI.search(chem["product"] + chem["dose"]), (pid, chem)


def test_advice_comes_from_shared_cards():
    assert all(entry.get("from_card") for entry in ADVICE.values())


def test_key_problems_have_chemicals():
    for pid in ("fall_armyworm", "turcicum_leaf_blight", "maydis_leaf_blight", "stem_borer",
                "banded_leaf_sheath_blight", "downy_mildew"):
        assert ADVICE[pid]["chemical"], pid
