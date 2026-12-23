"""`dgr_daten.json`: vollständig, und Stichproben neu gerechnet (die vollständige Kontrolle ist `tools/dgr_erzeugen.py --check`).

Die Vergleiche haben eine Toleranz, weil LSTD und Riccati über BLAS/LAPACK laufen."""

import numpy as np
import pytest

import dgr_constants as C
import dgr_messung as M
import dgr_welt as w

D = M.lade_daten()


def test_vollstaendig():
    assert set(D) >= {"wahl", "e1", "schwelle", "kontrollen", "e4", "gekappt", "brechen", "jstern"}
    for fall in ("grenze03", "grenze02"):
        assert [len(D["gekappt"][fall][str(b)]) for b in C.E4_BUDGETS] == [C.LAEUFE] * len(C.E4_BUDGETS)
    for strecke in ("wagen", "doppelwagen"):
        for name in ("reinforce", "gierig", "gradient", "natur", "gauss"):
            assert [len(D["e1"][strecke][name][str(b)]) for b in C.BUDGETS] == [C.LAEUFE] * len(C.BUDGETS)
        for b in C.BUDGETS:
            for schritt in ("gradient", "natur"):
                cfg = D["wahl"][f"{strecke}/{schritt}/{b}"]
                assert cfg["regel"] == schritt and cfg["alpha"] in C.GRAD_ALPHA and cfg["jede"] in C.GRAD_JEDE and cfg["dmax"] in C.GRAD_DMAX
    assert set(D["e4"]) == set(C.E4_FAELLE)
    assert set(D["schwelle"]["kritiker"]) == {str(s) for s in C.SCHWELLEN_SEEDS}


def test_gesicherte_vergleichswerte_passen_zu_den_konstanten():
    for u, wert in C.J_STERN_GRENZE.items():
        assert D["jstern"][str(u)] == pytest.approx(wert, rel=2e-3)


@pytest.mark.parametrize("strecke,schritt,budget", [("wagen", "gierig", 64), ("wagen", "gierig", 256), ("wagen", "natur", 256),
                                                     ("wagen", "gradient", 64), ("wagen", "gauss", 256), ("doppelwagen", "gierig", 64)])
def test_kritiker_stichproben(strecke, schritt, budget):
    neu = M.kritiker_zeile(strecke, schritt, budget, D["wahl"])
    assert M.abstand(neu)["median"] == pytest.approx(M.abstand(D["e1"][strecke][schritt][str(budget)])["median"], rel=1e-3)


@pytest.mark.parametrize("strecke,budget", [("wagen", 1000), ("wagen", 4000), ("doppelwagen", 1000)])
def test_reinforce_stichproben(strecke, budget):
    neu = M.reinforce_zeile(strecke, budget)
    assert neu == pytest.approx(np.array(D["e1"][strecke]["reinforce"][str(budget)]), rel=1e-3)


def test_schwellen_stichprobe():
    kr = M.schwellen_kritiker(2000, budgets=(64, 1000))
    for b, z in kr.items():
        assert z["q90"] == pytest.approx(D["schwelle"]["kritiker"]["2000"][str(b)]["q90"], rel=1e-3)


@pytest.mark.parametrize("fall,laeufe", [("keine", C.LAEUFE), ("start0", C.LAEUFE), ("grenze03", 3), ("grenze02", 3)])
def test_e4_stichproben(fall, laeufe):
    """Ein Lauf hängt nicht von den anderen ab: mit Stellgrenze reichen die ersten drei (die Simulation ist teuer). Davonlaufende Läufe
    haben riesige Werte, die auf die letzte Stelle nicht stabil sein müssen: verglichen wird bis höchstens 100."""
    cfg = D["e4"][fall]["cfg"]["kritiker"]["1000"]
    ratios, _ = M.e4_messen(fall, "kritiker", cfg, 1000, laeufe=laeufe)
    erwartet = np.array(D["e4"][fall]["kritiker"]["1000"])[:laeufe]
    assert np.minimum(ratios, 100.0) == pytest.approx(np.minimum(erwartet, 100.0), rel=1e-2)


@pytest.mark.parametrize("fall", ["grenze03", "grenze02"])
def test_gekappt_stichproben(fall):
    """Die ersten drei Läufe der Gegenmessung neu gerechnet (wie bei E4: verglichen wird bis höchstens 100)."""
    ratios = M.e4_messen_gekappt(fall, D["e4"][fall]["cfg"]["kritiker"]["1000"], 1000, laeufe=3)
    assert np.minimum(ratios, 100.0) == pytest.approx(np.minimum(D["gekappt"][fall]["1000"][:3], 100.0), rel=1e-2)


def test_vergleichswert_mit_grenze_liegt_unter_der_linearen_regel():
    """Die Gitterregel muss mindestens so gut sein wie die gekappte beste lineare Regel (kurze Simulation)."""
    K = w.riccati(w.wagen())[1]
    for u, stern in C.J_STERN_GRENZE.items():
        st = w.wagen(u_max=u)
        linear = w.kosten_simuliert(st, lambda x: w.linear(K, x), seed=9001, laeufe=600, T=300, einlauf=100)
        assert linear >= stern * 0.98
