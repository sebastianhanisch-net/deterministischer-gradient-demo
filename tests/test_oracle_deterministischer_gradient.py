"""Orakel mit anderem Rechenweg: Handbeispiel in Brüchen, eigene LSTD-Schätzung mit vollständigem Datensatz, eigene Schleife des Lernlaufs,
Differenzenquotient, Erwartungswert des Gauß-Scores, Rang mit exakter Elimination."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

import dgr_constants as C
import dgr_gauss as G
import dgr_kritiker as K_
import dgr_rng as rng
import dgr_verfahren as v
import dgr_welt as w


# ------------------------------------------------------------------ Hilfen in Brüchen (skalar, a = b = q = r = 1)

def _loese(A, b):
    n = len(b)
    M = [list(z) + [r] for z, r in zip(A, b)]
    for s in range(n):
        p = next(i for i in range(s, n) if M[i][s] != 0)
        M[s], M[p] = M[p], M[s]
        M[s] = [e / M[s][s] for e in M[s]]
        for i in range(n):
            if i != s:
                M[i] = [a - M[i][s] * c for a, c in zip(M[i], M[s])]
    return [z[n] for z in M]


def _rang(A):
    M = [list(z) for z in A]
    r = 0
    for s in range(len(M[0])):
        p = next((i for i in range(r, len(M)) if M[i][s] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        for i in range(r + 1, len(M)):
            f = M[i][s] / M[r][s]
            M[i] = [a - f * c for a, c in zip(M[i], M[r])]
        r += 1
    return r


def _p(K):
    return (1 + K * K) / (1 - (1 - K) ** 2)


def test_sprung_ist_die_fibonacci_folge_und_h_stimmt():
    K, folge = F(1, 2), [F(1, 2)]
    for _ in range(2):
        P = _p(K)
        K = P / (1 + P)
        folge.append(K)
    assert folge == [F(1, 2), F(5, 8), F(89, 144)]
    assert _p(F(1, 2)) == F(5, 3)
    H = K_.matrix_wahr(w.skalar(), np.array([[0.5]]))
    assert H == pytest.approx(np.array([[8 / 3, 5 / 3], [5 / 3, 8 / 3]]))


def test_vier_uebergaenge_ohne_stoerung_ergeben_h_exakt_und_den_sprung():
    """Ungestörter Lauf, K = 1/2, Übergänge (x,u) = (1,0), (0,1), (1,1), (0,0): die Bellman-Gleichung bestimmt H und die mittleren Kosten 0
    (vier Unbekannte, vier Gleichungen)."""
    X, U = np.array([[1.0], [0.0], [1.0], [0.0]]), np.array([[0.0], [1.0], [1.0], [0.0]])
    Xn = X + U
    c = (X ** 2 + U ** 2)[:, 0]
    H = K_.kritiker_aus_daten(X, U, c, Xn, np.array([[0.5]]))
    assert H == pytest.approx(np.array([[8 / 3, 5 / 3], [5 / 3, 8 / 3]]), rel=1e-6)
    assert H[1, 0] / H[1, 1] == pytest.approx(5 / 8, rel=1e-6)


def test_gradient_ist_minus_zwei_neuntel():
    K, s2 = F(1, 2), F(1, 4)
    P = _p(K)
    Sigma = s2 / (1 - (1 - K) ** 2)
    grad = 2 * ((1 + P) * K - P) * Sigma
    assert grad == F(-2, 9)
    st = w.skalar(s=0.5)
    assert w.gradient(st, [[0.5]])[0, 0] == pytest.approx(-2 / 9, rel=1e-9)
    h = 1e-5
    assert (w.kosten(st, [[0.5 + h]]) - w.kosten(st, [[0.5 - h]])) / (2 * h) == pytest.approx(-2 / 9, rel=1e-6)


def test_gradientenschritt_des_kerns_mit_exaktem_kritiker():
    """Ein Kritiker mit exaktem H und Sigma: Schritt = -alpha * Ableitung von J."""
    st = w.skalar(s=0.5)
    K = np.array([[[0.5]]])
    kr = v.Kritiker(1, 1, 1)
    kr.h = lambda *a, **k: K_.matrix_wahr(st, K[0])[None]
    kr.S, kr.N = w.sigma_stationaer(st, K[0])[None], 1
    neu = v._verbessere(kr, K, "gradient", 0.1, None, "mittel", 1.0)
    assert neu[0, 0, 0] == pytest.approx(0.5 - 0.1 * (-2 / 9), rel=1e-9)
    natur = v._verbessere(kr, K, "natur", 0.1, None, "mittel", 1.0)
    assert natur[0, 0, 0] == pytest.approx(0.5 - 0.1 * (-2 / 9) / (2 * 1 / 3), rel=1e-9)


def test_stoerung_verzerrt_die_regression_aber_nicht_lstd():
    """x aus {-1,0,1}, u aus {-1,0,1}, Störung +-1/2 je mit gleichem Gewicht: LSTD trifft H, die Regression liefert K = 5/18."""
    punkte = [(F(x), F(u)) for x in (-1, 0, 1) for u in (-1, 0, 1)]
    K = F(1, 2)
    zeilen = []
    X, U, C_, Xn = [], [], [], []
    for (x, u), stoer in product(punkte, (F(-1, 2), F(1, 2))):
        xn = x + u + stoer
        psi = [xn * xn, 2 * xn * (-K * xn), (K * xn) ** 2]
        phi = [x * x, 2 * x * u, u * u]
        zeilen.append((phi + [F(1)], [p - q for p, q in zip(phi, psi)] + [F(1)], x * x + u * u))
        X.append([float(x)])
        U.append([float(u)])
        C_.append(float(x * x + u * u))
        Xn.append([float(xn)])
    res = _loese([[sum(z[1][i] * z[1][j] for z in zeilen) for j in range(4)] for i in range(4)],
                 [sum(z[1][i] * z[2] for z in zeilen) for i in range(4)])
    lstd = _loese([[sum(z[0][i] * z[1][j] for z in zeilen) for j in range(4)] for i in range(4)],
                  [sum(z[0][i] * z[2] for z in zeilen) for i in range(4)])
    assert lstd[:3] == [F(8, 3), F(5, 3), F(8, 3)] and res[1] / res[2] == F(5, 18)
    daten = [np.array(z) for z in (X, U, C_, Xn)]
    H_l = K_.kritiker_aus_daten(*daten, np.array([[0.5]]))
    H_r = K_.kritiker_aus_daten(*daten, np.array([[0.5]]), art="residuum")
    assert H_l[1, 0] / H_l[1, 1] == pytest.approx(5 / 8, rel=1e-6) and H_r[1, 0] / H_r[1, 1] == pytest.approx(5 / 18, rel=1e-6)


def test_ohne_wuerfeln_haben_die_merkmale_rang_2_von_4():
    zeilen = [[x * x, 2 * x * (-x / 2), (x / 2) ** 2, F(1)] for x in (F(1), F(2), F(3), F(-5))]
    assert _rang(zeilen) == 2
    X = np.array([[1.0], [2.0], [3.0], [-5.0]])
    assert K_.rang_merkmale(X, -X / 2) == 2 and K_.rang_merkmale(X, -X / 2 + np.array([[0.1], [0.3], [-0.2], [0.7]])) == 4
    assert K_.anzahl_unbekannte(1, 1) == 4 and K_.anzahl_unbekannte(2, 1) == 7 and K_.anzahl_unbekannte(4, 2) == 22


def _lstd_naiv(X, U, c, Xn, K):
    """LSTD aus dem ganzen Datensatz, eigene Merkmale und eigene Matrizen: eine Zeile je Übergang."""
    n, m = X.shape[1], U.shape[1]
    d = n + m
    idx = [(i, j) for i in range(d) for j in range(i, d)]
    Phi, Psi = [], []
    for x, u, xn in zip(X, U, Xn):
        z, zn = np.concatenate([x, u]), np.concatenate([xn, -K @ xn])
        Phi.append([z[i] * z[j] for i, j in idx] + [1.0])
        Psi.append([zn[i] * zn[j] for i, j in idx] + [0.0])
    Phi, Psi = np.array(Phi), np.array(Psi)
    regressor = Phi - Psi
    regressor[:, -1] = 1.0
    M = Phi.T @ regressor + 1e-9 * len(c) * np.eye(len(idx) + 1)
    theta = np.linalg.lstsq(M, Phi.T @ c, rcond=None)[0]
    H = np.zeros((d, d))
    for k, (i, j) in enumerate(idx):
        H[i, j] = H[j, i] = theta[k] if i == j else theta[k] / 2
    return H


@pytest.mark.parametrize("strecke", [w.wagen(), w.doppelwagen()], ids=lambda s: s.name)
def test_kritiker_gegen_eigene_schaetzung_aus_dem_ganzen_datensatz(strecke):
    K = 0.6 * w.riccati(strecke)[1]
    X, U, c, Xn = K_.daten_sammeln(strecke, K, 400, 3, 1.0)
    assert K_.kritiker_aus_daten(X, U, c, Xn, K) == pytest.approx(_lstd_naiv(X, U, c, Xn, K), rel=1e-6, abs=1e-6)


def test_lernlauf_gegen_eigene_schleife():
    """Ein Lauf, 60 Schritte mit Takt 20 (drei Sprünge): eigene Schleife mit eigener LSTD aus allen bisherigen Daten gegen `kritiker_regel`."""
    st = w.wagen()
    seed, lauf = 1000, np.array([5])
    K = 0.6 * w.riccati(st)[1]
    daten = []
    x = w.start(st, seed, lauf, 0)
    for t in range(60):
        if t > 0 and t % 50 == 0:
            x = w.start(st, seed, lauf, t // 50)
        u = -(K @ x[0]) + 1.0 * rng.normal(seed, rng.STROM_POLITIK, lauf, t)
        xn, c = w.schritt(st, x, u[None, :], seed, lauf, t)
        daten.append((x[0].copy(), u.copy(), float(c[0]), xn[0].copy()))
        x = xn
        if (t + 1) % 20 == 0:
            X, U, C_, Xn = (np.array([d[i] for d in daten]) for i in range(4))
            H = _lstd_naiv(X, U, C_, Xn, K)
            K = np.linalg.solve(H[2:, 2:], H[2:, :2])
    ziel = v.kritiker_regel(st, 0.6 * w.riccati(st)[1], [60], lauf, seed, sigma_e=1.0, jede=20)[60][0]
    assert K == pytest.approx(ziel, rel=1e-6)


def test_verlauf_ist_der_kernlauf():
    st = w.wagen()
    K0 = K_.start_regel(st)
    for regel, alpha in (("gierig", 0.0), ("gradient", 0.03), ("natur", 0.1)):
        staende = K_.verlauf(st, K0, 100, 1000, sigma_e=1.0, jede=20, regel=regel, alpha=alpha)
        ziel = v.kritiker_regel(st, K0, [20, 60, 100], np.arange(1), 1000, sigma_e=1.0, jede=20, regel=regel, alpha=alpha or 0.1)
        for schritt, idx in ((20, 1), (60, 3), (100, 5)):
            assert np.array_equal(staende[idx].K_neu, ziel[schritt][0]), (regel, schritt)


def test_erwartete_richtung_des_gauss_scores_ist_der_deterministische_gradient():
    """Für quadratisches Q ist der Mittelwert über die Würfe gleich 2 (H_uu K - H_ux) mal Mittel von x x'."""
    st = w.wagen()
    K = K_.start_regel(st)
    H = K_.matrix_wahr(st, K)
    Huu, Hux = H[None, 2:, 2:], H[None, 2:, :2]
    Z = np.array([[1.5, 0.0], [-1.0, 0.5], [0.3, -0.7]])[:, None, :]
    rep = 400_000
    Zr = np.tile(Z, (rep, 1, 1))
    eps = rng.normal(7, rng.STROM_POLITIK, np.zeros(1, dtype=int), np.arange(len(Zr), dtype=np.uint64))[:, None, None]
    geschaetzt = G.score_richtung(Huu, Hux, K[None], Zr, eps, 0.3)[0]
    S = (Z[:, 0, :].T @ Z[:, 0, :]) / len(Z)
    exakt = 2 * (Huu[0] @ K - Hux[0]) @ S
    assert geschaetzt == pytest.approx(exakt, rel=0.02, abs=0.02)


def test_gauss_kontrolle_nutzt_alle_zustaende_wie_der_gradient(monkeypatch):
    """Die Kontrolle darf sich nur im Würfeln unterscheiden: gleiche Zustände (alle bisherigen). Mit der exakten erwarteten Richtung statt
    der Würfe muss sie deshalb dieselbe Regel liefern wie der deterministische Gradient."""
    gesehen = []

    def erwartet(Huu, Hux, K, Z, eps, sg):
        gesehen.append(len(Z))
        return 2 * (Huu @ K - Hux) @ (np.einsum("bln,blk->lnk", Z, Z) / len(Z))

    monkeypatch.setattr(G, "score_richtung", erwartet)
    st = w.wagen()
    K0 = K_.start_regel(st)
    cfg = dict(sigma_e=1.0, jede=20, alpha=0.03, dmax=0.2)       # gekappt: die Gewichte bleiben weit von der Schranke 20 der Kontrolle
    K = G.gauss_mit_kritiker(st, K0, [300], np.arange(2), 1000, **cfg)[300]
    assert gesehen == list(range(20, 301, 20))
    assert K == pytest.approx(v.kritiker_regel(st, K0, [300], np.arange(2), 1000, regel="gradient", **cfg)[300], rel=1e-9)


def test_gekappte_zielaktion_ohne_wirksame_grenze_ist_der_kern():
    """Grenze weit weg: nichts wird gekappt, also dieselbe Regel wie `kritiker_regel` (dort aus laufenden Summen, hier aus dem Speicher)."""
    st = w.wagen(u_max=1e9)
    K0 = K_.start_regel(w.wagen())
    a = K_.kritiker_gekappt(st, K0, [100, 300], np.arange(3), 1000, sigma_e=1.0, jede=50)
    b = v.kritiker_regel(st, K0, [100, 300], np.arange(3), 1000, sigma_e=1.0, jede=50)
    for budget in (100, 300):
        assert a[budget] == pytest.approx(b[budget], rel=1e-6)


def test_gekappte_zielaktion_gegen_eigene_schaetzung_mit_wirksamer_grenze():
    """Ein Sprung nach 50 Schritten: eigene LSTD mit nächster Aktion clip(-K x') aus den Daten der Startregel."""
    st = w.wagen(u_max=0.3)
    K = K_.start_regel(w.wagen())
    X, U, c, Xn = K_.daten_sammeln(st, K, 50, 1000, 1.0)
    ziel = np.clip(-Xn @ K.T, -0.3, 0.3)
    assert np.any(np.abs(Xn @ K.T) > 0.3)                       # die Grenze wirkt wirklich
    idx = [(i, j) for i in range(3) for j in range(i, 3)]
    Z, Zn = np.concatenate([X, U], axis=1), np.concatenate([Xn, ziel], axis=1)
    Phi = np.array([[z[i] * z[j] for i, j in idx] + [1.0] for z in Z])
    Psi = np.array([[z[i] * z[j] for i, j in idx] + [0.0] for z in Zn])
    theta = np.linalg.solve(Phi.T @ (Phi - Psi + np.eye(7)[-1]) + 1e-9 * 50 * np.eye(7), Phi.T @ c)
    H = np.zeros((3, 3))
    for k, (i, j) in enumerate(idx):
        H[i, j] = H[j, i] = theta[k] if i == j else theta[k] / 2
    neu = K_.kritiker_gekappt(st, K, [50], np.arange(1), 1000, sigma_e=1.0, jede=50)[50][0]
    assert neu == pytest.approx(np.linalg.solve(H[2:, 2:], H[2:, :2]), rel=1e-6)


def test_kritiker_schnitt_und_wahrer_schnitt_ohne_grenze():
    st = w.wagen()
    K = K_.start_regel(st)
    x, u = np.array([1.5, 0.0]), np.array([-1.0, 0.0, 0.7])
    H = K_.matrix_wahr(st, K)
    voll = [np.concatenate([x, [a]]) @ H @ np.concatenate([x, [a]]) - np.concatenate([x, [0]]) @ H @ np.concatenate([x, [0]]) for a in u]
    assert K_.kritiker_schnitt(H, x, u) == pytest.approx(voll)
    assert K_.wahrer_schnitt(st, K, x, u) == pytest.approx(voll)


def test_wahrer_schnitt_mit_wirkungsloser_grenze_trifft_die_formel():
    """Grenze weit weg: die Gitterrechnung muss die Formel treffen."""
    st = w.wagen(u_max=30.0)
    K = K_.start_regel(w.wagen())
    x, u = np.array([1.5, 0.0]), np.array([-1.0, -0.5, 0.5, 1.0])
    exakt = K_.wahrer_schnitt(w.wagen(), K, x, u)
    assert K_.wahrer_schnitt(st, K, x, u) == pytest.approx(exakt, rel=0.05, abs=0.05)


def test_grenzkosten_messen_wie_beschrieben():
    st = w.wagen(u_max=0.3)
    K = w.riccati(w.wagen())[1]
    mess = dict(seed=9001, laeufe=300, T=150, einlauf=50)
    wert = w.kosten_simuliert(st, lambda x: w.linear(K, x), **mess)
    assert K_.kosten_grenze(st, K[None], mess)[0] == pytest.approx(wert / C.J_STERN_GRENZE[0.3])
    assert np.isinf(K_.kosten_grenze(st, np.full((1, 1, 2), np.nan), mess))[0]
