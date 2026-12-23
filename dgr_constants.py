"""Konstanten: Regler, feste Annahmen, abgestimmte Einstellungen, Farben und Presets."""

# Zufalls-Seeds: abgestimmt wird auf 500, gemessen auf 1000 (Standard der Seitenleiste).
SEED_ABSTIMMEN, SEED_MESSEN = 500, 1000
LAEUFE, LAEUFE_ABSTIMMEN = 32, 16
SEED_MAX = 999999
SCHWELLEN_SEEDS = (1000, 2000, 3000, 4000, 5000)

STARTFAKTOR = 0.6                  # Startregel: 0,6 mal die beste Regel (stabil)
# Zählregel: Ein Lauf zählt als instabil („weggelaufen“), wenn seine Regel instabil ist oder J/J* über diesem Wert liegt. Unter der Stellgrenze
# bleiben die simulierten Kosten eines weggelaufenen Laufs sonst endlich (bis 2,5e9).
WEG_AB = 100.0

# Simulierte Kosten der Gitterregel mit Stellgrenze (Wagen), Zufalls-Seed 9001, 4 000 Läufe, 600 Schritte, Einlauf 100.
# Berechnet mit dgr_welt.vergleichswert_grenze; Kontrolle: tools/dgr_erzeugen.py --teil jstern --check
J_STERN_GRENZE = {0.3: 0.2803, 0.2: 0.8244}
MESS_GRENZE = dict(seed=9001, laeufe=4000, T=600, einlauf=100)       # dieselben Würfe wie beim Vergleichswert

# Kern-Einstellungen (Abstimmung der Linie auf Zufalls-Seed 500, 16 Läufe, Startregel 0,6 K*), je Strecke, Verfahren und Schrittzahl.
BUDGETS = (64, 256, 1000, 4000, 16000)
KERN = {
    "wagen": {
        "reinforce": {
            64: dict(sigma=0.1, alpha=0.01, schritt="norm", dmax=None, T=20, E=4),
            256: dict(sigma=1.0, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4),
            1000: dict(sigma=1.0, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4),
            4000: dict(sigma=1.0, alpha=0.01, schritt="natur", dmax=0.1, T=20, E=4),
            16000: dict(sigma=0.3, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4),
            64000: dict(sigma=1.0, alpha=0.01, schritt="norm", dmax=None, T=50, E=4),
        },
        "kritiker": {
            64: dict(sigma_e=1.0, jede=20),
            256: dict(sigma_e=1.0, jede=100),
            1000: dict(sigma_e=1.0, jede=50),
            4000: dict(sigma_e=1.0, jede=50),
            16000: dict(sigma_e=1.0, jede=50),
        },
    },
    "doppelwagen": {
        "reinforce": {
            64: dict(sigma=0.1, alpha=0.01, schritt="norm", dmax=None, T=20, E=4),
            256: dict(sigma=1.0, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4),
            1000: dict(sigma=1.0, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4),
            4000: dict(sigma=1.0, alpha=0.01, schritt="natur", dmax=0.1, T=20, E=4),
            16000: dict(sigma=0.3, alpha=0.03, schritt="norm", dmax=None, T=20, E=4),
        },
        "kritiker": {
            64: dict(sigma_e=1.0, jede=50),
            256: dict(sigma_e=1.0, jede=50),
            1000: dict(sigma_e=1.0, jede=100),
            4000: dict(sigma_e=1.0, jede=100),
            16000: dict(sigma_e=1.0, jede=100),
        },
    },
}

STRECKEN_NAMEN = {"wagen": "Wagen (eine Stellgröße)", "doppelwagen": "Doppelwagen (zwei Stellgrößen)"}

# Schrittarten des Kritikers
SCHRITTE = ("gierig", "gradient", "natur")
SCHRITT_NAMEN = {"gierig": "Sprung zum Minimum", "gradient": "deterministischer Gradient", "natur": "natürlicher Schritt",
                 "gauss": "Kontrolle: Gauß-Score"}
# Raster für die eigene Abstimmung der beiden Gradientenfassungen (Zufalls-Seed 500, 16 Läufe, sigma_e = 1)
GRAD_ALPHA = (0.03, 0.1, 0.3, 1.0)
GRAD_JEDE = (20, 50)
GRAD_DMAX = (None, 0.2)

# Wachsendes Beispiel
BEISPIEL_JEDE = 20                  # Takt der Einstellung für 64 Schritte
BEISPIEL_SCHRITTE_MAX = 10          # so viele Verbesserungen
BEISPIEL_ALPHA = {"gradient": 0.03, "natur": 0.1}      # Schrittweiten der Gradientenfassungen im Beispiel (bei 1 000 Schritten abgestimmt)
SIGMA_WERTE = (0.0, 0.03, 0.1, 0.3, 1.0)
STOERUNG_WERTE = (0.0, 0.05, 0.2, 0.6, 1.0)

# E2 (Würfeln) und E3 (Schätzung): live
E2_BUDGETS = (100, 200, 500, 1000)
E2_JEDE = 50
E3_BUDGETS = (100, 200, 500)
E3_JEDE = 50
E3_SIGMA = 1.0

# E4 (Gegenfall): vorgerechnet
E4_FAELLE = ("keine", "grenze03", "grenze02", "start0")
E4_NAMEN = {"keine": "keine Stellgrenze (Form passt)", "grenze03": "Stellgrenze |u| ≤ 0,3", "grenze02": "Stellgrenze |u| ≤ 0,2",
            "start0": "Start mit K = 0 (instabil)"}
E4_GRENZE = {"keine": None, "grenze03": 0.3, "grenze02": 0.2, "start0": None}
E4_BUDGETS = (1000, 4000, 16000)

# Abstimmraster unter der Stellgrenze (Zufalls-Seed 500, 16 Läufe)
E4_KRITIKER_GITTER = tuple(
    [dict(regel="gierig", sigma_e=s, jede=50) for s in (0.05, 0.1, 0.3, 1.0)]
    + [dict(regel="gierig", sigma_e=s, jede=j) for s in (0.3, 1.0) for j in (20, 100)]
    + [dict(regel=r, alpha=0.03, sigma_e=s, jede=50) for r in ("gradient", "natur") for s in (0.05, 0.1, 0.3, 1.0)]
)
E4_REINFORCE_GITTER = tuple(
    dict(sigma=s, alpha=a, schritt=art, dmax=None if art == "norm" else 0.1, T=20, E=4)
    for s in (0.05, 0.1, 0.3, 1.0) for art, a in (("norm", 0.01), ("norm", 0.03), ("natur", 0.003), ("natur", 0.01), ("natur", 0.03))
)

# Schwellen „wann ist man am Ziel“
SCHWELLEN = (1.02, 1.10)
SCHWELLE_KRITIKER = (20, 40, 60, 64, 80, 100, 200, 500, 1000, 2000, 4000)
SCHWELLE_REINFORCE = (500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 16000, 24000, 32000)
SCHWELLE_REINFORCE_CFG = (1000, 4000, 16000)        # Kern-Einstellungen, die verglichen werden

# Befund-Varianten („die Form passt, aber die Strecke ist anders“): 1 000 Schritte
BRECHEN = (("wagen", {"s": 0.8}), ("wagen", {"s": 0.02}), ("wagen", {"r": 0.1}), ("wagen", {"r": 10.0}),
           ("skalar", {"s": 2.0}), ("skalar", {"a": 1.3}))

COLOR_KRITIKER = "#2F6B65"
COLOR_REINFORCE = "#e07a3f"
COLOR_ZIEL = "#4c78a8"
COLOR_GRAU = "rgba(150,150,150,0.65)"
COLOR_ROT = "#b3432b"

# Presets: (Seitenleiste) Schrittart, Würfeln, Zufalls-Seed und die Regler der Experimente
DEFAULTS = dict(
    schritt="gierig", sigma=1.0, seed=SEED_MESSEN, bsp_verbesserung=3,
    e1_strecke="wagen", e1_budget=64, e2_sigma=1.0, e2_budget=500, e3_s=0.2, e3_budget=500, e4_fall="keine", e4_budget=4000,
)
PRESETS = {
    "Standardfall (Wagen, 64 Schritte)": {},
    "Zwei Stellgrößen (Doppelwagen)": {"e1_strecke": "doppelwagen", "e1_budget": 256},
    "Ohne Würfeln": {"sigma": 0.0, "e2_sigma": 0.0},
    "Störung 0,6: Regression statt LSTD": {"e3_s": 0.6},
    "Enge Stellgrenze 0,2": {"e4_fall": "grenze02"},
    "Start ohne Regel (K = 0)": {"e4_fall": "start0"},
}
PRESET_HELP = {
    "Standardfall (Wagen, 64 Schritte)": "Wagen, Sprung zum Minimum, gewürfelt mit Streuung 1, Zufalls-Seed 1000. Kritiker gegen REINFORCE nach 64 Schritten.",
    "Zwei Stellgrößen (Doppelwagen)": "Vier Zustände und zwei Stellgrößen: Der Kritiker hat 22 statt 7 Unbekannte. Vergleich nach 256 Schritten.",
    "Ohne Würfeln": "Die Regel würfelt nicht. Solange sie gleich bleibt, kann der Kritiker Zustand und Aktion nicht unterscheiden.",
    "Störung 0,6: Regression statt LSTD": "Starke Störung: Die einfache Regression auf den Bellman-Fehler verzerrt, die Instrumentenschätzung (LSTD) auf lange Sicht nicht.",
    "Enge Stellgrenze 0,2": "Die Aktion ist an ±0,2 gekappt. Die quadratische Form des Kritikers passt dann nicht mehr.",
    "Start ohne Regel (K = 0)": "Die Startregel tut nichts und lässt den Wagen davonlaufen. Der Kritiker braucht eine stabile Startregel.",
}
