"""Randfälle: keine Störung, keine Würfe, Raster ohne Treffer, nicht endliche Regeln, Verlauf mit null Verbesserungen."""

import numpy as np

import dgr_constants as C
import dgr_kritiker as K_
import dgr_messung as M
import dgr_welt as w


def test_erste_schwelle_braucht_auch_alle_groesseren_punkte():
    assert M.erste_schwelle({1: 1.0, 2: 1.5, 3: 1.01, 4: 1.0}, 1.02) == 3
    assert M.erste_schwelle({1: 2.0, 2: 1.5}, 1.02) is None
    assert M.erste_schwelle({1: 1.02}, 1.02) == 1                      # einschließlich


def test_ohne_stoerung_gibt_es_nur_den_abstand_der_gewichte():
    r = M.e3(0.0, 200, 1000)
    assert r["mittel"]["kz"] is None and r["residuum"]["kz"] is None
    assert r["mittel"]["dK"] < 1e-3 and r["residuum"]["dK"] < 1e-3 and r["mittel"]["instabil"] == 0.0


def test_ohne_wuerfeln_ist_der_rang_zu_klein():
    r = M.e2(0.0, 100, 1000)
    assert r["voll"] == 7 and r["rang"] == 4
    assert np.allclose(r["U"][:, 0], -(r["X"] @ r["K0"][0]))
    assert M.e2(1.0, 100, 1000)["rang"] == 7


def test_verlauf_mit_weniger_schritten_als_der_takt():
    st = w.wagen()
    staende = K_.verlauf(st, K_.start_regel(st), 10, 1000, sigma_e=1.0, jede=20, regel="gierig", alpha=0.0)
    assert len(staende) == 1 and staende[0].H is None and staende[0].schritt == 0


def test_kritiker_schnitt_bei_instabiler_regel_bleibt_leer():
    st = M.e4_schnitt("keine", np.zeros((1, 2)), 1.0, 100)
    assert st["wahr"] is None and st["kritiker"] is None


def test_weggelaufene_laeufe_zaehlen_als_instabil():
    """Zählregel: J/J* über 100 gilt als weggelaufen und geht als unendlich ein; genau 100 noch nicht."""
    z = M.abstand([1.0, 1.0, 100.0, 2.5e9])
    assert z["instabil"] == 0.25 and z["q90"] == np.inf and C.WEG_AB == 100.0
    assert M.abstand([1.0, 100.0])["instabil"] == 0.0
    daten = M.lade_daten()["e4"]
    anzahl = {(fall, b): round(32 * M.abstand(daten[fall]["kritiker"][str(b)])["instabil"]) for fall in ("grenze03", "grenze02")
              for b in C.E4_BUDGETS}
    assert anzahl == {("grenze03", 1000): 2, ("grenze03", 4000): 0, ("grenze03", 16000): 0,
                      ("grenze02", 1000): 2, ("grenze02", 4000): 1, ("grenze02", 16000): 0}


def test_instabile_regel_zaehlt_als_instabil():
    st = w.wagen()
    assert M.abstand(M.e4_bewerten("keine", np.zeros((2, 1, 2))))["instabil"] == 1.0
    assert M.e4_start("start0").tolist() == [[0.0, 0.0]] and st.u_max is None
    assert M.e4_strecke("grenze02").u_max == 0.2 and M.e4_strecke("grenze03").u_max == C.E4_GRENZE["grenze03"]
