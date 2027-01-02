"""Jede Zahl der README wird hier nachgerechnet: über dieselben Funktionen wie in der App, die teuren aus `dgr_daten.json` (die test_daten.py
in Stichproben und `tools/dgr_erzeugen.py --check` vollständig prüft). Die Tests vergleichen die formatierten Zahlen mit dem README-Text."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import dgr_constants as C
import dgr_evaluation as ev
import dgr_messung as M

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
D = M.lade_daten()


def _kz(r):
    return M.abstand(r)


def _paar(r):
    z = _kz(r)
    return f"{ev.jj(z['median'])} / {ev.jj(z['q90'])}"


def _drin(text):
    assert text in README, text


def test_schwellentabelle():
    s = M.schwellen_aus_daten(D)
    for schwelle, name in ((1.02, "2 %"), (1.10, "10 %")):
        z = s[schwelle]
        assert None not in z["kritiker"] and None not in z["reinforce"]
        _drin(f"| {name} | {ev.schwelle_von_bis(z['kritiker'])} Schritte | {ev.schwelle_von_bis(z['reinforce'])} Schritte |")
    assert max(s[1.02]["kritiker"]) * 10 <= min(s[1.02]["reinforce"])
    _drin("zwischen 8 000 und 10 000")


@pytest.mark.parametrize("strecke", ["wagen", "doppelwagen"])
def test_tabellen_gleiche_schrittzahl(strecke):
    e1 = D["e1"][strecke]
    _drin("| Kritiker, Sprung | " + " | ".join(_paar(e1["gierig"][str(b)]) for b in C.BUDGETS) + " |")
    _drin("| REINFORCE | " + " | ".join(_paar(e1["reinforce"][str(b)]) for b in C.BUDGETS) + " |")


def test_startregel_und_reinforce_bei_64():
    for strecke in ("wagen", "doppelwagen"):
        _drin(f"J/J\\* = {ev.jj(D['e1'][strecke]['start'])}")
    cfg = C.KERN["wagen"]["reinforce"][64]
    assert cfg["T"] * cfg["E"] == 80 and _kz(D["e1"]["wagen"]["reinforce"]["64"])["median"] == pytest.approx(D["e1"]["wagen"]["start"])
    _drin("erst nach 80 Schritten (4 Episoden zu 20)")
    for b in (64, 256):
        assert round(100 * _kz(D["e1"]["doppelwagen"]["gierig"][str(b)])["instabil"]) == 3
    _drin("bei 64 und 256 Schritten 3 % der Kritiker-Läufe instabil")


def test_schrittarten_und_kontrolle():
    e = D["e1"]["wagen"]
    nat = _kz(e["natur"]["64"])
    _drin(f"am Wagen bei 64 Schritten Median {ev.jj(nat['median'])}, q90 {ev.jj(nat['q90'])}, kein Lauf instabil")
    assert nat["instabil"] == 0
    inst = [round(100 * _kz(e["gradient"][str(b)])["instabil"]) for b in (64, 256, 1000)]
    _drin(f"bei 64 bis 1 000 Schritten {min(inst)} bis {max(inst)} % der Läufe instabil")
    _drin(f"Median bei 1 000 Schritten {ev.jj(_kz(e['gradient']['1000'])['median'])}")
    inst_g = [round(100 * _kz(e["gauss"][str(b)])["instabil"]) for b in (64, 256, 1000)]
    _drin(f"am Wagen {min(inst_g)} bis {max(inst_g)} % instabil bei 64 bis 1 000 Schritten")
    _drin(f"{ev.jj(_kz(e['gauss']['64'])['median'])} statt {ev.jj(_kz(e['gradient']['64'])['median'])}")
    _drin(f"Wagen, Median {ev.jj(_kz(e['gauss']['256'])['median'])} gegen")
    _drin(f"{ev.jj(_kz(e['reinforce']['256'])['median'])}), ist dort aber in {ev.anteil(_kz(e['gauss']['256'])['instabil'])} der Läufe instabil")


def test_ohne_alte_daten():
    k = D["kontrollen"]
    _drin(f"bei 4 000 Schritten in {ev.anteil(_kz(k['sprung_ohne']['4000'])['instabil'])} der Läufe instabil")
    assert _kz(k["sprung_speicher"]["4000"])["instabil"] == 0
    gr = _kz(k["gradient_ohne"]["4000"])
    assert gr["instabil"] == 0
    mit = ev.anteil(_kz(k["gradient_speicher"]["4000"])["instabil"])
    _drin(f"in keinem Lauf instabil (Median {ev.jj(gr['median'])}), mit allen Daten in {mit}.")


# ------------------------------------------------------------------ live gerechnet

@lru_cache(maxsize=None)
def _e2(sigma, budget):
    return M.e2(sigma, budget, C.SEED_MESSEN)


@pytest.mark.parametrize("sigma", C.SIGMA_WERTE)
def test_e2_tabelle(sigma):
    r = _e2(sigma, 1000)
    q90 = ev.jj(r["kz"]["q90"])
    if sigma == 0.0:   # nicht bestimmbares Gleichungssystem: der genaue Anteil hängt am Rechner
        assert r["rang"] == 4 and r["kz"]["instabil"] >= 0.9
        _drin(f"| 0,00 | 4 von 7 | fast alle | {q90} |")
        return
    _drin(f"| {ev.komma(sigma, 2)} | {r['rang']} von {r['voll']} | {ev.anteil(r['kz']['instabil'])} | {q90} |")


@lru_cache(maxsize=None)
def _e3(s):
    return M.e3(s, 500, C.SEED_MESSEN)


@pytest.mark.parametrize("s", [0.2, 0.6, 1.0])
def test_e3_tabelle(s):
    r = _e3(s)
    l, q = r["mittel"], r["residuum"]
    _drin(f"| {ev.komma(s, 1)} | {ev.jj(l['kz']['q90'])} | {ev.anteil(l['instabil'])} | {ev.jj(q['kz']['q90'])} | {ev.anteil(q['instabil'])} |")


def test_e4_tabelle():
    for fall in C.E4_FAELLE:
        for b in C.E4_BUDGETS:
            k, r = _kz(D["e4"][fall]["kritiker"][str(b)]), _kz(D["e4"][fall]["reinforce"][str(b)])
            g = "–" if C.E4_GRENZE[fall] is None else _zelle(_kz(D["gekappt"][fall][str(b)]))
            _drin(f"| {C.E4_NAMEN[fall].replace('|', chr(92) + '|')} | {ev.ganz(b)} | {_zelle(k)} | {g} | {_zelle(r)} |")


def test_gekappte_zielaktion_richtung_der_aussagen():
    """„Bei 0,3 Median höher, bei 0,2 niedriger und mehr weggelaufen; bei 0,2 in beiden Fassungen unbrauchbar“ für jede Schrittzahl."""
    for b in C.E4_BUDGETS:
        for fall in ("grenze03", "grenze02"):
            k, g = _kz(D["e4"][fall]["kritiker"][str(b)]), _kz(D["gekappt"][fall][str(b)])
            if fall == "grenze03":
                assert g["median"] > k["median"]
            else:
                assert g["median"] < k["median"] and g["instabil"] > k["instabil"]
                assert ev._schlecht(k) and ev._schlecht(g)


def _zelle(z):
    t = f"{ev.jj(z['median'])} / {ev.jj(z['q90'])}"
    return t + (f", {ev.anteil(z['instabil'])} instabil" if z["instabil"] > 0 else "")


def test_e4_laengeres_lernen():
    for fall in ("grenze03", "grenze02"):
        z = _kz(D["e4"][fall]["reinforce_64000"])
        _drin(f"{ev.jj(z['median'])} / {ev.jj(z['q90'])}")


def test_brechen():
    for schluessel, z in D["brechen"].items():
        name, werte = schluessel.split(":")
        k, r = _kz(z["kritiker"]), _kz(z["reinforce"])
        _drin(f"| {name}, {werte.replace('=', ' = ').replace('.', ',')} | {_zelle(k)} | {_zelle(r)} |")


def test_reinforce_braucht_10000_schritte_bis_2_prozent():
    assert set(M.schwellen_aus_daten(D)[1.02]["reinforce"]) == {10000}
    _drin("REINFORCE braucht am Wagen, gestartet bei 0,6-mal der besten Regel, 10 000 Schritte, bis 90 % seiner Läufe höchstens 2 % über dem Optimum liegen")


def test_lstd_instabil_ueber_die_fuenf_seeds():
    anteile = [M.e3(1.0, 500, seed)["mittel"]["instabil"] for seed in C.SCHWELLEN_SEEDS]
    _drin(f"(Störung 1,0: über die fünf Zufalls-Seeds {int(round(100 * min(anteile)))} bis {ev.anteil(max(anteile))})")


def test_handbeispiel_steht_im_text():
    for teil in ("P = 5/3", "½ → 5/8 → 89/144", "−2/9", "Rang 2 statt 4", "K = 5/18 statt 5/8"):
        _drin(teil)
