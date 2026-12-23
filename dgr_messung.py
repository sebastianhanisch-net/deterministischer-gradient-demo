"""Die Messungen der Experimente als reine Funktionen: E1 bis E4, die Schwellen und die Varianten. Die App rechnet E2 und E3 selbst,
E1, E4 und die Kontrollen liest sie aus `dgr_daten.json` (Erzeuger: `tools/dgr_erzeugen.py`)."""

import json
from pathlib import Path

import numpy as np

import dgr_constants as C
import dgr_gauss as G
import dgr_kritiker as K_
import dgr_verfahren as v
import dgr_welt as w

STRECKEN = {"skalar": w.skalar, "wagen": w.wagen, "doppelwagen": w.doppelwagen}


DATEI = Path(__file__).resolve().parent / "dgr_daten.json"


def lade_daten() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def schwellen_aus_daten(daten: dict) -> dict:
    """{Schwelle: {"kritiker": [Schritte je Seed], "reinforce": [beste Einstellung je Seed]}}; None, wenn im Raster nicht erreicht."""
    aus = {}
    for schwelle in C.SCHWELLEN:
        kr, rf = [], []
        for seed in C.SCHWELLEN_SEEDS:
            kr.append(erste_schwelle({int(b): z["q90"] for b, z in daten["schwelle"]["kritiker"][str(seed)].items()}, schwelle))
            je_cfg = [erste_schwelle({int(b): z["q90"] for b, z in daten["schwelle"]["reinforce"][str(c)][str(seed)].items()}, schwelle)
                      for c in C.SCHWELLE_REINFORCE_CFG]
            erreicht = [x for x in je_cfg if x is not None]
            rf.append(min(erreicht) if erreicht else None)
        aus[schwelle] = {"kritiker": kr, "reinforce": rf}
    return aus


def abstand(ratios) -> dict:
    """Median, q90 und Anteil instabil von J/J* (wie im Kern). Läufe mit J/J* über `C.WEG_AB` sind weggelaufen und zählen als instabil."""
    r = np.asarray(ratios, dtype=np.float64)
    return v.kennzahlen(np.where(r > C.WEG_AB, np.inf, r))


# ------------------------------------------------------------------ E1: Kritiker gegen REINFORCE

def reinforce_zeile(strecke: str, budget: int, seed: int = C.SEED_MESSEN, laeufe: int = C.LAEUFE, cfg: dict | None = None) -> np.ndarray:
    st = STRECKEN[strecke]()
    cfg = cfg or C.KERN[strecke]["reinforce"][budget]
    K = v.reinforce(st, K_.start_regel(st), [budget], np.arange(laeufe), seed, **cfg)[budget]
    return v.kosten_verhaeltnis(st, K)


def kritiker_cfg(strecke: str, schritt: str, budget: int, wahl: dict | None = None) -> dict:
    """Einstellung des Kritikers: Sprung = Kern, Gradientenfassungen aus der eigenen Abstimmung `wahl` ({"strecke/schritt/budget": cfg}),
    Gauß-Kontrolle = Einstellung des deterministischen Gradienten."""
    if schritt == "gierig":
        return dict(C.KERN[strecke]["kritiker"][budget])
    assert wahl is not None
    return dict(wahl[f"{strecke}/{'gradient' if schritt == 'gauss' else schritt}/{budget}"])


def kritiker_zeile(strecke: str, schritt: str, budget: int, wahl: dict | None = None, seed: int = C.SEED_MESSEN,
                   laeufe: int = C.LAEUFE, st: w.Strecke | None = None, K0=None, **extra) -> np.ndarray:
    st = st or STRECKEN[strecke]()
    K0 = K_.start_regel(STRECKEN[strecke]()) if K0 is None else K0
    cfg = {**kritiker_cfg(strecke, schritt, budget, wahl), **extra}
    if schritt == "gauss":
        K = G.gauss_mit_kritiker(st, K0, [budget], np.arange(laeufe), seed, **{k: cfg[k] for k in ("sigma_e", "jede", "alpha", "dmax")})[budget]
    else:
        cfg.setdefault("regel", schritt)
        K = v.kritiker_regel(st, K0, [budget], np.arange(laeufe), seed, **cfg)[budget]
    return v.kosten_verhaeltnis(st, K)


def _schluessel(z: dict):
    return (z["instabil"] > 0.2, z["median"] if np.isfinite(z["median"]) else 1e300, z["q90"] if np.isfinite(z["q90"]) else 1e300)


def gradienten_abstimmen(strecke: str, budgets=C.BUDGETS, melde=None) -> dict:
    """Eigene Abstimmung (Zufalls-Seed 500, 16 Läufe) für deterministischen Gradienten und natürlichen Schritt, gleiche Regel wie im Kern:
    zuerst höchstens 20 % instabil, dann kleinster Median, dann kleinstes q90."""
    st = STRECKEN[strecke]()
    K0 = K_.start_regel(st)
    gitter = [dict(regel=r, alpha=a, jede=j, dmax=d, sigma_e=1.0)
              for r in ("gradient", "natur") for a in C.GRAD_ALPHA for j in C.GRAD_JEDE for d in C.GRAD_DMAX]
    ergebnisse = []
    for cfg in gitter:
        aus = v.kritiker_regel(st, K0, list(budgets), np.arange(C.LAEUFE_ABSTIMMEN), C.SEED_ABSTIMMEN, **cfg)
        ergebnisse.append({b: v.kosten_verhaeltnis(st, aus[b]) for b in budgets})
        if melde:
            melde(cfg)
    wahl = {}
    for b in budgets:
        for r in ("gradient", "natur"):
            beste = min((i for i in range(len(gitter)) if gitter[i]["regel"] == r), key=lambda i: _schluessel(abstand(ergebnisse[i][b])))
            wahl[f"{strecke}/{r}/{b}"] = gitter[beste]
    return wahl


# ------------------------------------------------------------------ Schwellen (wie viele Schritte bis q90 <= Schwelle)

def schwellen_kritiker(seed: int, budgets=C.SCHWELLE_KRITIKER, laeufe: int = C.LAEUFE) -> dict:
    st = w.wagen()
    cfg = C.KERN["wagen"]["kritiker"][64]
    aus = v.kritiker_regel(st, K_.start_regel(st), list(budgets), np.arange(laeufe), seed, **cfg)
    return {b: abstand(v.kosten_verhaeltnis(st, aus[b])) for b in budgets}


def schwellen_reinforce(seed: int, cfg_budget: int, budgets=C.SCHWELLE_REINFORCE, laeufe: int = C.LAEUFE) -> dict:
    st = w.wagen()
    aus = v.reinforce(st, K_.start_regel(st), list(budgets), np.arange(laeufe), seed, **C.KERN["wagen"]["reinforce"][cfg_budget])
    return {b: abstand(v.kosten_verhaeltnis(st, aus[b])) for b in budgets}


def erste_schwelle(q90: dict, schwelle: float):
    """Kleinste Schrittzahl des Rasters, ab der q90 <= schwelle auch für alle größeren Rasterpunkte gilt; sonst None."""
    budgets = sorted(q90)
    for i, b in enumerate(budgets):
        if all(q90[x] <= schwelle for x in budgets[i:]):
            return b
    return None


# ------------------------------------------------------------------ E2: ohne Würfeln

def e2(sigma_e: float, budget: int, seed: int) -> dict:
    """32 Läufe mit Sprung und Takt E2_JEDE am Wagen; dazu Rang und Daten des ersten Abschnitts von Lauf 0 (Startregel)."""
    st = w.wagen()
    K0 = K_.start_regel(st)
    K = v.kritiker_regel(st, K0, [budget], np.arange(C.LAEUFE), seed, sigma_e=sigma_e, jede=C.E2_JEDE)[budget]
    ratios = v.kosten_verhaeltnis(st, K)
    erster = K_.verlauf(st, K0, C.E2_JEDE, seed, sigma_e=sigma_e, jede=C.E2_JEDE, regel="gierig", alpha=0.0)[1]
    return {"ratios": ratios, "kz": abstand(ratios), "rang": K_.rang_merkmale(erster.X, erster.U),
            "voll": K_.anzahl_unbekannte(st.n, st.m), "X": erster.X, "U": erster.U, "K0": K0}


# ------------------------------------------------------------------ E3: LSTD gegen Regression auf den Bellman-Fehler

def e3(s: float, budget: int, seed: int) -> dict:
    """Beide Schätzarten auf dem Wagen mit Störung s. Ohne Störung sind die Kosten am Optimum 0: dann zählt nur der Abstand von K zu K*."""
    st = w.wagen(s=s)
    K0 = K_.start_regel(w.wagen())
    K_stern = w.riccati(st)[1]
    aus = {}
    for art in ("mittel", "residuum"):
        K = v.kritiker_regel(st, K0, [budget], np.arange(C.LAEUFE), seed, sigma_e=C.E3_SIGMA, jede=C.E3_JEDE, art=art)[budget]
        dK = np.max(np.abs(K - K_stern), axis=(1, 2))
        ratios = v.kosten_verhaeltnis(st, K) if s > 0 else None
        kz = None if ratios is None else abstand(ratios)
        instabil = (kz["instabil"] if kz is not None else
                    float(np.mean([w.spektralradius(st, k) >= 1.0 - 1e-9 if np.all(np.isfinite(k)) else True for k in K])))
        aus[art] = {"K": K, "dK": float(np.median(dK)), "kz": kz, "instabil": instabil}
    aus["K_stern"] = K_stern
    return aus


# ------------------------------------------------------------------ E4: Gegenfall

def e4_strecke(fall: str) -> w.Strecke:
    return w.wagen(u_max=C.E4_GRENZE[fall])


def e4_start(fall: str) -> np.ndarray:
    return K_.start_regel(w.wagen(), 0.0 if fall == "start0" else C.STARTFAKTOR)


def e4_bewerten(fall: str, K: np.ndarray, mess: dict | None = None) -> np.ndarray:
    """J/J* je Lauf: mit Stellgrenze simuliert gegen die Gitterregel, sonst exakt."""
    st = e4_strecke(fall)
    if st.u_max is None:
        return v.kosten_verhaeltnis(st, K)
    return K_.kosten_grenze(st, K, mess)


def e4_training(fall: str, methode: str, cfg: dict, budgets, seed: int, laeufe: int) -> dict:
    st = e4_strecke(fall)
    K0 = e4_start(fall)
    fn = v.reinforce if methode == "reinforce" else v.kritiker_regel
    return fn(st, K0, list(budgets), np.arange(laeufe), seed, **cfg)


def e4_abstimmen(fall: str, methode: str, budgets=C.E4_BUDGETS) -> dict:
    """Abstimmung unter der Stellgrenze (Zufalls-Seed 500, 16 Läufe), Bewertung mit kürzerer Simulation (1 000 Läufe, 300 Schritte): nur
    die Rangfolge zählt. Ohne Stellgrenze gelten die Kern-Einstellungen. Rückgabe {budget: cfg}."""
    if C.E4_GRENZE[fall] is None:
        return {b: dict(C.KERN["wagen"][methode][b]) for b in budgets}
    gitter = C.E4_KRITIKER_GITTER if methode == "kritiker" else C.E4_REINFORCE_GITTER
    mess = dict(C.MESS_GRENZE, laeufe=1000, T=300)
    ergebnisse = []
    for cfg in gitter:
        aus = e4_training(fall, methode, cfg, budgets, C.SEED_ABSTIMMEN, C.LAEUFE_ABSTIMMEN)
        ergebnisse.append({b: abstand(e4_bewerten(fall, aus[b], mess)) for b in budgets})
    return {b: dict(gitter[min(range(len(gitter)), key=lambda i: _schluessel(ergebnisse[i][b]))]) for b in budgets}


def e4_messen(fall: str, methode: str, cfg: dict, budget: int, seed: int = C.SEED_MESSEN, laeufe: int = C.LAEUFE):
    """(J/J* je Lauf, K (L, m, n)) mit fester Einstellung."""
    K = e4_training(fall, methode, cfg, [budget], seed, laeufe)[budget]
    return e4_bewerten(fall, K), K


def e4_messen_gekappt(fall: str, cfg: dict, budget: int, seed: int = C.SEED_MESSEN, laeufe: int = C.LAEUFE) -> np.ndarray:
    """Gegenmessung unter der Stellgrenze: derselbe Sprung mit derselben Einstellung, aber mit gekappter Zielaktion; J/J* je Lauf."""
    assert C.E4_GRENZE[fall] is not None and cfg.get("regel", "gierig") == "gierig"
    K = K_.kritiker_gekappt(e4_strecke(fall), e4_start(fall), [budget], np.arange(laeufe), seed, sigma_e=cfg["sigma_e"], jede=cfg["jede"])[budget]
    return e4_bewerten(fall, K)


E4_X = (1.5, 0.0)                    # Zustand des Kritiker-Schnitts (Ort 1,5, Geschwindigkeit 0)
E4_U = tuple(round(-1.0 + 0.05 * i, 2) for i in range(41))


def e4_schnitt(fall: str, K: np.ndarray, sigma_e: float, budget: int, seed: int = C.SEED_MESSEN) -> dict:
    """Kritiker und wahrer Wert der gelernten Regel K (ein Lauf) über der Aktion, am Zustand E4_X. Der Kritiker ist der LSTD des Kerns auf
    `budget` Übergängen, die die gelernte Regel mit dem Würfeln `sigma_e` neu sammelt. Ohne Stellgrenze hat eine instabile Regel keinen
    Wert; mit Stellgrenze bleibt die Schleife beschränkt, auch wenn die Regel ohne Grenze instabil wäre."""
    st = e4_strecke(fall)
    x, u = np.array(E4_X), np.array(E4_U)
    K = np.asarray(K, dtype=np.float64)
    if not np.all(np.isfinite(K)) or (st.u_max is None and w.spektralradius(st, K) >= 1.0 - 1e-9):
        return {"u": list(E4_U), "kritiker": None, "wahr": None, "K": np.nan_to_num(K).tolist()}
    H = K_.kritiker_aus_daten(*K_.daten_sammeln(st, K, budget, seed, sigma_e), K)
    return {"u": list(E4_U), "kritiker": K_.kritiker_schnitt(H, x, u).tolist(), "wahr": K_.wahrer_schnitt(st, K, x, u).tolist(),
            "K": K.tolist()}
