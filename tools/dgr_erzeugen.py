"""Erzeugt `dgr_daten.json` (vorgerechnete Teile der Demo) und prüft sie nach.

Aufruf:  python tools/dgr_erzeugen.py --teil abstimmen|e1|schwelle|kontrollen|e4|gekappt|brechen|jstern|alle [--check]
Ohne --check werden die Teile in die Datei geschrieben (andere Teile bleiben stehen); mit --check wird neu gerechnet und mit der Datei
verglichen (Zahlen mit relativer Toleranz 1e-3, weil Teile über BLAS/LAPACK laufen), ohne zu schreiben. Ein Lauf nach dem anderen, ein Kern."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import numpy as np  # noqa: E402

import dgr_constants as C  # noqa: E402
import dgr_messung as M  # noqa: E402
import dgr_verfahren as v  # noqa: E402
import dgr_welt as w  # noqa: E402

DATEI = WURZEL / "dgr_daten.json"


def melde(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def liste(a):
    return [float(x) for x in np.asarray(a).reshape(-1)]


def lese():
    return json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}


# ------------------------------------------------------------------ Teile

def teil_abstimmen(daten):
    wahl = {}
    for strecke in ("wagen", "doppelwagen"):
        t = time.time()
        wahl.update(M.gradienten_abstimmen(strecke))
        melde(f"abgestimmt {strecke} in {time.time() - t:.0f} s")
    return wahl


def teil_e1(daten):
    wahl = daten["wahl"]
    aus = {}
    for strecke in ("wagen", "doppelwagen"):
        z = {"start": float(v.kosten_verhaeltnis(M.STRECKEN[strecke](), M.K_.start_regel(M.STRECKEN[strecke]())[None])[0])}
        z["reinforce"] = {str(b): liste(M.reinforce_zeile(strecke, b)) for b in C.BUDGETS}
        for schritt in ("gierig", "gradient", "natur", "gauss"):
            z[schritt] = {}
            for b in C.BUDGETS:
                t = time.time()
                z[schritt][str(b)] = liste(M.kritiker_zeile(strecke, schritt, b, wahl))
                melde(f"E1 {strecke} {schritt} {b} ({time.time() - t:.1f} s)")
        aus[strecke] = z
    return aus


def teil_schwelle(daten):
    aus = {"kritiker": {}, "reinforce": {str(c): {} for c in C.SCHWELLE_REINFORCE_CFG}}
    for seed in C.SCHWELLEN_SEEDS:
        aus["kritiker"][str(seed)] = {str(b): z for b, z in M.schwellen_kritiker(seed).items()}
        for c in C.SCHWELLE_REINFORCE_CFG:
            aus["reinforce"][str(c)][str(seed)] = {str(b): z for b, z in M.schwellen_reinforce(seed, c).items()}
        melde(f"Schwelle Seed {seed}")
    return aus


def teil_kontrollen(daten):
    """Ohne Speicher (nur die letzten `jede` Schritte), 1 000 und 4 000 Schritte, Wagen."""
    st = w.wagen()
    K0 = M.K_.start_regel(st)
    aus = {}
    for name, cfg in (("sprung_speicher", dict(sigma_e=1.0, jede=20)), ("sprung_ohne", dict(sigma_e=1.0, jede=20, nur_letzte=True)),
                      ("gradient_speicher", dict(sigma_e=1.0, jede=50, regel="gradient", alpha=0.03)),
                      ("gradient_ohne", dict(sigma_e=1.0, jede=50, regel="gradient", alpha=0.03, nur_letzte=True))):
        K = v.kritiker_regel(st, K0, [1000, 4000], np.arange(C.LAEUFE), C.SEED_MESSEN, **cfg)
        aus[name] = {str(b): liste(v.kosten_verhaeltnis(st, K[b])) for b in (1000, 4000)}
        melde(f"Kontrolle {name}")
    return aus


def teil_e4(daten):
    aus = {}
    for fall in C.E4_FAELLE:
        z = {"cfg": {}, "kritiker": {}, "reinforce": {}, "schnitt": {}}
        for methode in ("kritiker", "reinforce"):
            t = time.time()
            cfgs = M.e4_abstimmen(fall, methode)
            z["cfg"][methode] = {str(b): c for b, c in cfgs.items()}
            melde(f"E4 {fall} {methode} abgestimmt ({time.time() - t:.0f} s): {cfgs}")
            for b in C.E4_BUDGETS:
                t = time.time()
                ratios, K = M.e4_messen(fall, methode, cfgs[b], b)
                z[methode][str(b)] = liste(ratios)
                if methode == "kritiker":
                    z["schnitt"][str(b)] = M.e4_schnitt(fall, K[0], cfgs[b]["sigma_e"], b)
                melde(f"E4 {fall} {methode} {b}: {M.abstand(ratios)} ({time.time() - t:.0f} s)")
        # längeres Lernen: REINFORCE mit der bei 16 000 gewählten Einstellung bei 64 000 Schritten
        cfg = z["cfg"]["reinforce"][str(16000)]
        ratios, _ = M.e4_messen(fall, "reinforce", cfg, 64000)
        z["reinforce_64000"] = liste(ratios)
        melde(f"E4 {fall} reinforce 64000: {M.abstand(ratios)}")
        aus[fall] = z
    return aus


def teil_gekappt(daten):
    """Gegenmessung: Sprung unter der Stellgrenze mit gekappter Zielaktion, Einstellungen wie im Teil e4."""
    aus = {}
    for fall in C.E4_FAELLE:
        if C.E4_GRENZE[fall] is None:
            continue
        aus[fall] = {}
        for b in C.E4_BUDGETS:
            t = time.time()
            ratios = M.e4_messen_gekappt(fall, daten["e4"][fall]["cfg"]["kritiker"][str(b)], b)
            aus[fall][str(b)] = liste(ratios)
            melde(f"gekappt {fall} {b}: {M.abstand(ratios)} ({time.time() - t:.0f} s)")
    return aus


def teil_brechen(daten):
    """Andere Strecke, gleiche Einstellung (1 000 Schritte, Kern-Einstellung der gleichen Streckenart)."""
    aus = {}
    skalar_cfg = {"kritiker": dict(sigma_e=1.0, jede=50), "reinforce": dict(sigma=1.0, alpha=0.1, schritt="norm", dmax=None, T=20, E=4)}
    for name, kw in C.BRECHEN:
        st = M.STRECKEN[name](**kw)
        K0 = M.K_.start_regel(M.STRECKEN[name]())
        zeile = {}
        for methode, fn in (("kritiker", v.kritiker_regel), ("reinforce", v.reinforce)):
            cfg = skalar_cfg[methode] if name == "skalar" else C.KERN["wagen"][methode][1000]
            K = fn(st, K0, [1000], np.arange(C.LAEUFE), C.SEED_MESSEN, **cfg)[1000]
            zeile[methode] = liste(v.kosten_verhaeltnis(st, K))
        aus[f"{name}:{','.join(f'{k}={v_}' for k, v_ in kw.items())}"] = zeile
        melde(f"Brechen {name} {kw}")
    return aus


def teil_jstern(daten):
    aus = {}
    for u in C.J_STERN_GRENZE:
        t = time.time()
        aus[str(u)] = w.vergleichswert_grenze(w.wagen(u_max=u))
        melde(f"J* {u} = {aus[str(u)]:.6f} ({time.time() - t:.0f} s)")
    return aus


TEILE = {"abstimmen": ("wahl", teil_abstimmen), "e1": ("e1", teil_e1), "schwelle": ("schwelle", teil_schwelle),
         "kontrollen": ("kontrollen", teil_kontrollen), "e4": ("e4", teil_e4), "gekappt": ("gekappt", teil_gekappt),
         "brechen": ("brechen", teil_brechen),
         "jstern": ("jstern", teil_jstern)}


def vergleiche(neu, alt, pfad, fehler):
    if isinstance(neu, dict):
        for k in neu:
            if k not in alt:
                fehler.append(f"{pfad}/{k}: fehlt in der Datei")
            else:
                vergleiche(neu[k], alt[k], f"{pfad}/{k}", fehler)
    elif isinstance(neu, list):
        if len(neu) != len(alt):
            fehler.append(f"{pfad}: Länge {len(neu)} gegen {len(alt)}")
        for i, (a, b) in enumerate(zip(neu, alt)):
            vergleiche(a, b, f"{pfad}[{i}]", fehler)
    elif isinstance(neu, float):
        if not (math.isinf(neu) and math.isinf(alt)) and not (math.isnan(neu) and math.isnan(alt)) and \
                not math.isclose(neu, alt, rel_tol=1e-3, abs_tol=1e-9):
            fehler.append(f"{pfad}: {neu} gegen {alt}")
    elif neu != alt:
        fehler.append(f"{pfad}: {neu!r} gegen {alt!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teil", default="alle", choices=list(TEILE) + ["alle"])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    namen = list(TEILE) if args.teil == "alle" else [args.teil]
    datei = lese()
    fehler = []
    for name in namen:
        schluessel, fn = TEILE[name]
        t = time.time()
        neu = json.loads(json.dumps(fn(datei)))       # wie nach dem Speichern (Schlüssel als Text)
        melde(f"Teil {name} fertig ({time.time() - t:.0f} s)")
        if args.check:
            if schluessel not in datei:
                fehler.append(f"Teil {name} fehlt in der Datei")
            else:
                vergleiche(neu, datei[schluessel], schluessel, fehler)
        else:
            datei = lese()
            datei[schluessel] = neu
            DATEI.write_text(json.dumps(datei, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.check:
        for f in fehler[:30]:
            print("ABWEICHUNG", f)
        print(f"GESAMT: {len(namen)} Teile geprüft, {len(fehler)} Abweichungen")
        sys.exit(1 if fehler else 0)
    print("FERTIG")


if __name__ == "__main__":
    main()
