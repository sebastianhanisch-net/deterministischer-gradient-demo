"""Kontrolle „Gauß-Score“: dasselbe Schätzverfahren wie beim deterministischen Gradienten, aber die Richtung kommt aus dem Score einer Gauß-Politik.

Der deterministische Gradient leitet den Kritiker nach der Aktion ab. Hier wird stattdessen an jedem bisher gesehenen Zustand eine Aktion aus
N(-Kx, sg^2) gewürfelt, der Kritiker dort ausgewertet und die Richtung aus dem Score gebildet (Basislinie: der Kritiker an der Stelle -Kx, sie
hängt nicht vom gewürfelten Wert ab). Auswahl der Zustände (alle bisher gesehenen), Schrittweite, Takt `jede` und Kappung `dmax` sind gleich.
Im Verfahren unterscheidet sich die Kontrolle darin, dass die Richtung gewürfelt statt abgeleitet wird (Streuung `SG`, ein Wurf je Zustand); ab
der ersten Änderung laufen die Regeln und damit die Daten auseinander."""

import numpy as np

import dgr_rng as rng
import dgr_verfahren as v
import dgr_welt as w

SG = 0.3               # Streuung der gewürfelten Aktion um -Kx
SEED_VERSATZ = 7       # eigener Zufallsstrom für die Würfe der Kontrolle
ZAEHLER_JE_SCHRITT = 10_000        # Zufallszähler t * dieser Wert: Schätzungen überlappen nicht und der Zähler bleibt unter 2^32


def score_richtung(Huu: np.ndarray, Hux: np.ndarray, K: np.ndarray, Z: np.ndarray, eps: np.ndarray, sg: float) -> np.ndarray:
    """Geschätzte Richtung (L, m, n) aus Würfen um -Kx. Huu (L, m, m), Hux (L, m, n), K (L, m, n), Z (B, L, n) Zustände, eps (B, L, m).

    Für quadratisches Q(x,u) ist der Erwartungswert über eps genau 2 (Huu K - Hux) mal dem Mittel von x x' über die Zustände."""
    mu = -np.einsum("lmn,bln->blm", K, Z)
    a = mu + sg * eps
    diff = (np.einsum("blm,lmk,blk->bl", a, Huu, a) + 2 * np.einsum("blm,lmn,bln->bl", a, Hux, Z)
            - np.einsum("blm,lmk,blk->bl", mu, Huu, mu) - 2 * np.einsum("blm,lmn,bln->bl", mu, Hux, Z))
    return -np.einsum("blm,bln,bl->lmn", eps / sg, Z, diff) / Z.shape[0]


def gauss_mit_kritiker(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma_e: float, jede: int, alpha: float, dmax: float | None,
                       sg: float = SG) -> dict:
    """Wie `dgr_verfahren.kritiker_regel(regel="gradient")`, nur die Richtung aus `score_richtung`. Rückgabe {budget: K (L, m, n)}."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    assert max(budgets) * ZAEHLER_JE_SCHRITT < 2 ** 32 and max(budgets) * m <= jede * ZAEHLER_JE_SCHRITT
    K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L,) + np.asarray(K0).shape).copy()
    kr = v.Kritiker(L, n, m)
    X, U, C, Xn = np.zeros((jede, L, n)), np.zeros((jede, L, m)), np.zeros((jede, L)), np.zeros((jede, L, n))
    x = w.start(strecke, seed, laeufe, 0)
    aus, voll, t = {}, 0, 0
    gesehen = np.zeros((max(budgets), L, n))        # alle Zustände, an denen gewürfelt wird
    for budget in sorted(budgets):
        while t < budget:
            if t > 0 and t % 50 == 0:
                x = w.start(strecke, seed, laeufe, t // 50)
            u = w.linear(K, x)
            for j in range(m):
                u[:, j] += sigma_e * rng.normal(seed, rng.STROM_POLITIK, laeufe, t * m + j)
            xn, c = w.schritt(strecke, x, u, seed, laeufe, t)
            X[voll], U[voll], C[voll], Xn[voll] = x, w.klemme(strecke, u), c, xn
            gesehen[t] = x
            voll += 1
            weg = ~np.all(np.abs(xn) < 1e3, axis=1)
            x = np.where(weg[:, None], w.start(strecke, seed, laeufe, 100_000 + t), xn) if weg.any() else xn
            t += 1
            if voll == jede:
                kr.neu(X, U, C, Xn)
                voll = 0
                H = kr.h(K)
                Huu, Hux = H[:, n:, n:], H[:, n:, :n]
                Z = gesehen[:t]
                eps = rng.normal(seed + SEED_VERSATZ, rng.STROM_POLITIK, laeufe[None, :, None],
                                 np.uint64(t) * np.uint64(ZAEHLER_JE_SCHRITT) + np.arange(t, dtype=np.uint64)[:, None, None] * np.uint64(m)
                                 + np.arange(m, dtype=np.uint64)[None, None, :])
                delta = -alpha * np.nan_to_num(score_richtung(Huu, Hux, K, Z, eps, sg))
                if dmax is not None:
                    laenge = np.sqrt((delta ** 2).sum(axis=(1, 2)))
                    delta = delta * np.minimum(1.0, dmax / np.maximum(laenge, 1e-12))[:, None, None]
                K = np.clip(K + delta, -20, 20)
        aus[budget] = K.copy()
    return aus
