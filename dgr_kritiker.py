"""Zusätze zum Messkern: Kritiker-Schnitt über die Aktion, Rang der Merkmale, wahre Werte zum Vergleich, der Lauf des wachsenden Beispiels.

Der Kern (`dgr_welt`, `dgr_verfahren`) wird nur benutzt, nie verändert."""

from dataclasses import dataclass

import numpy as np

import dgr_constants as C
import dgr_rng as rng
import dgr_verfahren as v
import dgr_welt as w


def start_regel(strecke: w.Strecke, faktor: float = C.STARTFAKTOR) -> np.ndarray:
    return faktor * w.riccati(strecke)[1]


# ------------------------------------------------------------------ Merkmale, Rang

def merkmale(X: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Quadratische Merkmale x_i x_j, x_i u, u u und eine Konstante je Übergang; X (B, n), U (B, m)."""
    z = np.concatenate([X, U], axis=1)
    return np.concatenate([v._quad(z), np.ones((z.shape[0], 1))], axis=1)


def rang_merkmale(X: np.ndarray, U: np.ndarray, rel: float = 1e-8) -> int:
    """Rang der Merkmalsmatrix (Spalten auf Länge 1 skaliert, Singulärwerte unter rel mal dem größten zählen nicht)."""
    F = merkmale(X, U)
    laenge = np.linalg.norm(F, axis=0)
    s = np.linalg.svd(F / np.where(laenge > 0, laenge, 1.0), compute_uv=False)
    return int(np.sum(s > rel * s[0]))


def anzahl_unbekannte(n: int, m: int) -> int:
    """Einträge der symmetrischen Matrix H und die mittleren Kosten."""
    return (n + m) * (n + m + 1) // 2 + 1


# ------------------------------------------------------------------ Kritiker-Schnitt und wahre Werte

def kritiker_schnitt(H: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Q(x,u) - Q(x,0) des Kritikers über die Aktion u (eine Stellgröße); H (n+m, n+m), x (n,), u (k,)."""
    n = len(x)
    Huu, Hux = H[n, n], H[n, :n]
    return Huu * u * u + 2.0 * u * float(np.dot(Hux, x))


def matrix_wahr(strecke: w.Strecke, K: np.ndarray) -> np.ndarray:
    """Exakte Wertmatrix H der Regel K ohne Stellgrenze: Q(z) = z' H z + Konstante."""
    P = w.p_von(strecke, K)
    A, B = strecke.A, strecke.B
    return np.block([[strecke.Q + A.T @ P @ A, A.T @ P @ B], [B.T @ P @ A, strecke.R + B.T @ P @ B]])


def wahrer_schnitt(strecke: w.Strecke, K: np.ndarray, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Q(x,u) - Q(x,0) der Regel K, wie sie wirklich ist. Ohne Stellgrenze aus der Formel, mit Stellgrenze aus dem Gitter
    (Kosten je Schritt plus Erwartungswert des Folgezustands; nur eine Stellgröße)."""
    if strecke.u_max is None:
        return kritiker_schnitt(matrix_wahr(strecke, K), x, u)
    loes = w.dp_grenze(strecke, regel=lambda s: w.linear(K, s))
    werte = []
    for a in np.concatenate([[0.0], u]):
        a = float(np.clip(a, -strecke.u_max, strecke.u_max))
        erwartet = strecke.R[0, 0] * a * a
        for gewicht, z in zip(w._GH_W, w._GH_X):
            ziel = [strecke.B[i, 0] * (a + strecke.s * z) + float(np.dot(strecke.A[i], x)) for i in range(strecke.n)]
            erwartet = erwartet + gewicht * w._interpoliere(loes.achsen, loes.h, [np.array([zi]) for zi in ziel])[0]
        werte.append(erwartet)
    werte = np.array(werte)
    return werte[1:] - werte[0]


# ------------------------------------------------------------------ Kosten mit Stellgrenze

def kosten_grenze(strecke: w.Strecke, K: np.ndarray, mess: dict | None = None) -> np.ndarray:
    """J/J* je Lauf mit Stellgrenze: simulierte Kosten der Regel u = -K x (gekappt) durch den Vergleichswert, gleiche Würfe wie dieser."""
    mess = dict(C.MESS_GRENZE if mess is None else mess)
    stern = C.J_STERN_GRENZE[strecke.u_max]
    aus = []
    for k in K:
        if not np.all(np.isfinite(k)) or np.max(np.abs(k)) > 1e6:
            aus.append(np.inf)
            continue
        wert = w.kosten_simuliert(strecke, lambda x, k=k: w.linear(k, x), **mess)
        aus.append(wert / stern if np.isfinite(wert) else np.inf)
    return np.array(aus)


# ------------------------------------------------------------------ Daten einer festen Regel

def daten_sammeln(strecke: w.Strecke, K: np.ndarray, schritte: int, seed: int, sigma_e: float, lauf: int = 0):
    """Übergänge eines Laufs mit der festen Regel u = -K x + sigma_e*eps: (X, U angelegt, C, Xn), Neustart wie im Kern alle 50 Schritte."""
    laeufe = np.array([lauf])
    n, m = strecke.n, strecke.m
    Kl = np.asarray(K, dtype=np.float64)[None]
    X, U, C_, Xn = np.zeros((schritte, n)), np.zeros((schritte, m)), np.zeros(schritte), np.zeros((schritte, n))
    x = w.start(strecke, seed, laeufe, 0)
    for t in range(schritte):
        if t > 0 and t % 50 == 0:
            x = w.start(strecke, seed, laeufe, t // 50)
        u = w.linear(Kl, x)
        for j in range(m):
            u[:, j] += sigma_e * rng.normal(seed, rng.STROM_POLITIK, laeufe, t * m + j)
        xn, c = w.schritt(strecke, x, u, seed, laeufe, t)
        X[t], U[t], C_[t], Xn[t] = x[0], w.klemme(strecke, u)[0], c[0], xn[0]
        weg = ~np.all(np.abs(xn) < 1e3, axis=1)
        x = w.start(strecke, seed, laeufe, 100_000 + t) if weg.any() else xn
    return X, U, C_, Xn


def kritiker_aus_daten(X: np.ndarray, U: np.ndarray, C_: np.ndarray, Xn: np.ndarray, K: np.ndarray, art: str = "mittel") -> np.ndarray:
    """H der Regel K aus einem Datensatz (ein Lauf), mit dem LSTD des Kerns."""
    kr = v.Kritiker(1, X.shape[1], U.shape[1])
    kr.neu(X[:, None, :], U[:, None, :], C_[:, None], Xn[:, None, :])
    return kr.h(np.asarray(K, dtype=np.float64)[None], art)[0]


# ------------------------------------------------------------------ Gegenmessung: Sprung mit gekappter Zielaktion

def kritiker_gekappt(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma_e: float, jede: int, ridge: float = 1e-9) -> dict:
    """Wie `dgr_verfahren.kritiker_regel(regel="gierig")`, nur bewertet das LSTD als nächste Aktion die an der Stellgrenze gekappte clip(-Kx')
    statt -Kx' (der Kern nimmt die ungekappte). Die gekappte Aktion ist nicht linear in K, deshalb wird bei jeder Schätzung der ganze Speicher
    neu durchlaufen. Rückgabe {budget: K (L, m, n)}."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    d = n + m
    paare = v._paare(d)
    p = len(paare)
    K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L,) + np.asarray(K0).shape).copy()
    PHI, XN, Cs = np.zeros((max(budgets), L, p)), np.zeros((max(budgets), L, n)), np.zeros((max(budgets), L))
    x = w.start(strecke, seed, laeufe, 0)
    aus, t = {}, 0
    with np.errstate(over="ignore", invalid="ignore"):
        for budget in sorted(budgets):
            while t < budget:
                if t > 0 and t % 50 == 0:
                    x = w.start(strecke, seed, laeufe, t // 50)
                u = w.linear(K, x)
                for j in range(m):
                    u[:, j] += sigma_e * rng.normal(seed, rng.STROM_POLITIK, laeufe, t * m + j)
                xn, c = w.schritt(strecke, x, u, seed, laeufe, t)
                PHI[t] = v._quad(np.concatenate([x, w.klemme(strecke, u)], axis=1))
                XN[t], Cs[t] = xn, c
                weg = ~np.all(np.abs(xn) < 1e3, axis=1)
                x = np.where(weg[:, None], w.start(strecke, seed, laeufe, 100_000 + t), xn) if weg.any() else xn
                t += 1
                if t % jede:
                    continue
                ziel = w.klemme(strecke, -np.einsum("lmn,tln->tlm", K, XN[:t]))            # die gekappte Zielaktion
                diff = PHI[:t] - v._quad(np.concatenate([XN[:t], ziel], axis=2))
                A = np.zeros((L, p + 1, p + 1))
                A[:, :p, :p] = np.einsum("tli,tlj->lij", PHI[:t], diff, optimize=True)
                A[:, p, :p] = diff.sum(0)
                A[:, :p, p] = PHI[:t].sum(0)
                A[:, p, p] = t
                r = np.zeros((L, p + 1))
                r[:, :p] = np.einsum("tli,tl->li", PHI[:t], Cs[:t], optimize=True)
                r[:, p] = Cs[:t].sum(0)
                A = A + ridge * t * np.eye(p + 1)
                try:
                    th = np.linalg.solve(A, r[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    th = np.stack([np.linalg.lstsq(A[k], r[k], rcond=None)[0] for k in range(L)])
                H = np.zeros((L, d, d))
                for k, (i, j) in enumerate(paare):
                    H[:, i, j] = H[:, j, i] = th[:, k] if i == j else th[:, k] / 2
                Huu, Hux = H[:, n:, n:], H[:, n:, :n]
                ok = np.all(np.isfinite(H), axis=(1, 2))
                ok = ok & (np.linalg.eigvalsh(np.where(ok[:, None, None], Huu, np.eye(m))).min(axis=1) > 1e-9)
                neu = K.copy()
                if ok.any():
                    neu[ok] = np.linalg.solve(Huu[ok], Hux[ok])
                K = K + np.nan_to_num(neu - K)
            aus[budget] = K.copy()
    return aus


# ------------------------------------------------------------------ Lauf des wachsenden Beispiels

@dataclass(frozen=True)
class Stand:
    schritt: int                 # Zahl der Schritte in der Umgebung
    K_alt: np.ndarray            # (m, n)
    K_neu: np.ndarray            # (m, n)
    H: np.ndarray | None         # Kritiker, aus dem K_neu entstanden ist (None am Anfang)
    X: np.ndarray                # (jede, n) Zustände dieses Abschnitts
    U: np.ndarray                # (jede, m) angelegte Aktionen
    ratio: float                 # J/J* von K_neu (inf = instabil)


def verlauf(strecke: w.Strecke, K0: np.ndarray, schritte: int, seed: int, *, sigma_e: float, jede: int, regel: str, alpha: float,
            lauf: int = 0) -> list[Stand]:
    """Ein einzelner Lauf wie `dgr_verfahren.kritiker_regel`, aber mit allem, was zwischendurch geschieht. Erstes Element: Start (Schritt 0)."""
    laeufe = np.array([lauf])
    n, m = strecke.n, strecke.m
    K = np.asarray(K0, dtype=np.float64)[None].copy()
    kr = v.Kritiker(1, n, m)
    X, U, Cs, Xn = np.zeros((jede, 1, n)), np.zeros((jede, 1, m)), np.zeros((jede, 1)), np.zeros((jede, 1, n))
    x = w.start(strecke, seed, laeufe, 0)
    jopt = w.kosten_optimal(strecke)
    aus = [Stand(0, K[0].copy(), K[0].copy(), None, np.zeros((0, n)), np.zeros((0, m)), w.kosten(strecke, K[0]) / jopt)]
    voll = 0
    for t in range(schritte):
        if t > 0 and t % 50 == 0:
            x = w.start(strecke, seed, laeufe, t // 50)
        u = w.linear(K, x)
        for j in range(m):
            u[:, j] += sigma_e * rng.normal(seed, rng.STROM_POLITIK, laeufe, t * m + j)
        xn, c = w.schritt(strecke, x, u, seed, laeufe, t)
        X[voll], U[voll], Cs[voll], Xn[voll] = x, w.klemme(strecke, u), c, xn
        voll += 1
        weg = ~np.all(np.abs(xn) < 1e3, axis=1)
        x = np.where(weg[:, None], w.start(strecke, seed, laeufe, 100_000 + t), xn) if weg.any() else xn
        if voll == jede:
            kr.neu(X, U, Cs, Xn)
            voll = 0
            H = kr.h(K)[0]
            alt = K
            K = v._verbessere(kr, K, regel, alpha, None, "mittel", 1.0)
            aus.append(Stand(t + 1, alt[0].copy(), K[0].copy(), H, X[:, 0].copy(), U[:, 0].copy(),
                             float(v.kosten_verhaeltnis(strecke, K)[0])))
    return aus
