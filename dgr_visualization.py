"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dgr_constants as C
from dgr_evaluation import komma


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


# ------------------------------------------------------------------ wachsendes Beispiel

def figur_schale(u, kritiker, wahr, u_alt: float, u_neu: float, titel_x: str):
    """Kritiker Q(x,u) - Q(x,0) und wahrer Wert über der Aktion u; alte Aktion der Regel und neue (Sprung bzw. Schritt)."""
    fig = go.Figure()
    if wahr is not None:
        fig.add_trace(go.Scatter(x=list(u), y=np.round(wahr, 5).tolist(), mode="lines", name="wahr (alte Regel)",
                                 line=dict(color=C.COLOR_ZIEL, width=3, dash="dot")))
    fig.add_trace(go.Scatter(x=list(u), y=np.round(kritiker, 5).tolist(), mode="lines", name="Kritiker (geschätzt)",
                             line=dict(color=C.COLOR_KRITIKER, width=3)))
    for wert, name, farbe, sym in ((u_alt, "Aktion vorher", C.COLOR_GRAU, "circle"), (u_neu, "Aktion nachher", C.COLOR_ROT, "star")):
        y = float(np.interp(wert, u, kritiker))
        fig.add_trace(go.Scatter(x=[wert], y=[y], mode="markers", name=name, marker=dict(size=14, color=farbe, symbol=sym)))
    fig.update_xaxes(title_text=titel_x, range=[float(u[0]), float(u[-1])])
    fig.update_yaxes(title_text="Q(x, u) − Q(x, 0)")
    return _base(fig)


def figur_weg(staende, K_stern):
    """Weg der zwei Gewichte (K1, K2) des Wagens mit der besten Regel als Ziel."""
    k1 = [float(s.K_neu[0, 0]) for s in staende]
    k2 = [float(s.K_neu[0, 1]) for s in staende]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k1, y=k2, mode="lines+markers", name="Weg der Regel", line=dict(color=C.COLOR_KRITIKER, width=2),
                             marker=dict(size=8), hovertemplate="K₁ %{x:.3f}, K₂ %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[float(K_stern[0, 0])], y=[float(K_stern[0, 1])], mode="markers", name="beste Regel K*",
                             marker=dict(size=14, color=C.COLOR_ROT, symbol="x")))
    fig.add_trace(go.Scatter(x=[k1[-1]], y=[k2[-1]], mode="markers", name="aktueller Stand", marker=dict(size=13, color=C.COLOR_KRITIKER)))
    spanne_x = [min(min(k1), float(K_stern[0, 0])), max(max(k1), float(K_stern[0, 0]))]
    spanne_y = [min(min(k2), float(K_stern[0, 1])), max(max(k2), float(K_stern[0, 1]))]
    for achse, sp in ((fig.update_xaxes, spanne_x), (fig.update_yaxes, spanne_y)):
        rand = 0.1 * max(sp[1] - sp[0], 0.1)
        achse(range=[sp[0] - rand, sp[1] + rand])
    fig.update_xaxes(title_text="Gewicht K₁ (Ort)")
    fig.update_yaxes(title_text="Gewicht K₂ (Geschwindigkeit)")
    return _base(fig)


def figur_abstand(staende, jede: int):
    """J/J* - 1 nach jeder Verbesserung, logarithmisch."""
    x = [i * jede for i in range(len(staende))]
    y = [max(s.ratio - 1.0, 1e-6) if s.ratio <= C.WEG_AB else None for s in staende]
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", name="Abstand zum Optimum", line=dict(color=C.COLOR_KRITIKER, width=3),
                               hovertemplate="%{x} Schritte: %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Schritte in der Umgebung", range=[0, x[-1] if x[-1] else jede])
    fig.update_yaxes(title_text="J/J* − 1", type="log", range=[-6, 0.5])
    return _base(fig)


# ------------------------------------------------------------------ E1

def figur_kurven(budgets, reinforce_kz, kritiker_kz, schrittname: str):
    """Zwei Felder: Abstand zum Optimum (q90 - 1, logarithmisch) und Anteil instabiler Läufe, je über den Schritten."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.08)
    for name, farbe, kz in (("REINFORCE", C.COLOR_REINFORCE, reinforce_kz), (f"Kritiker: {schrittname}", C.COLOR_KRITIKER, kritiker_kz)):
        for feld, strich in (("q90", "solid"), ("median", "dot")):
            y = [None if not np.isfinite(z[feld]) else max(z[feld] - 1.0, 1e-5) for z in kz]
            fig.add_trace(go.Scatter(x=list(budgets), y=y, mode="lines+markers", name=f"{name}, {'q90' if feld == 'q90' else 'Median'}",
                                     line=dict(color=farbe, width=3 if feld == "q90" else 1.5, dash=strich),
                                     hovertemplate="%{x}: %{y:.4f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Bar(x=list(budgets), y=[100 * z["instabil"] for z in kz], name=f"{name}, instabil", marker_color=farbe,
                             hovertemplate="%{y:.0f} %<extra></extra>"), row=2, col=1)
    fig.update_xaxes(type="log", tickvals=list(budgets), ticktext=[str(b) for b in budgets], row=1, col=1)
    fig.update_xaxes(type="log", tickvals=list(budgets), ticktext=[str(b) for b in budgets], title_text="Schritte in der Umgebung je Lauf",
                     row=2, col=1)
    fig.update_yaxes(title_text="J/J* − 1", type="log", row=1, col=1)
    fig.update_yaxes(title_text="instabil %", range=[0, 105], row=2, col=1)
    fig.update_layout(barmode="group")
    return _base(fig, height=520)


# ------------------------------------------------------------------ E2

def figur_wuerfeln(X, U, K0, sigma_e: float):
    """Angelegte Aktion gegen die Aktion, die die Regel ohne Würfeln gewählt hätte: ohne Würfeln liegt alles auf einer Geraden."""
    regel = -(X @ np.asarray(K0)[0])
    lo, hi = float(min(regel.min(), U.min())), float(max(regel.max(), U.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Regel ohne Würfeln", line=dict(color=C.COLOR_GRAU, dash="dash")))
    fig.add_trace(go.Scatter(x=np.round(regel, 4).tolist(), y=np.round(U[:, 0], 4).tolist(), mode="markers",
                             name=f"gesehene Aktionen (Streuung {komma(sigma_e, 2)})", marker=dict(size=8, color=C.COLOR_KRITIKER)))
    fig.update_xaxes(title_text="Aktion nach der Regel, −K₀x")
    fig.update_yaxes(title_text="angelegte Aktion u")
    return _base(fig)


# ------------------------------------------------------------------ E3

def figur_schaetzen(lstd, residuum, K_stern):
    """Gelernte Gewichte aller Läufe (K1 gegen K2) für beide Schätzarten."""
    fig = go.Figure()
    for name, farbe, K, sym in (("LSTD (Instrumente)", C.COLOR_KRITIKER, lstd, "circle"),
                                ("Regression auf den Bellman-Fehler", C.COLOR_REINFORCE, residuum, "diamond")):
        fin = K[np.all(np.isfinite(K), axis=(1, 2))]
        fig.add_trace(go.Scatter(x=np.round(fin[:, 0, 0], 4).tolist(), y=np.round(fin[:, 0, 1], 4).tolist(), mode="markers", name=name,
                                 marker=dict(size=9, color=farbe, symbol=sym, opacity=0.75)))
    fig.add_trace(go.Scatter(x=[float(K_stern[0, 0])], y=[float(K_stern[0, 1])], mode="markers", name="beste Regel K*",
                             marker=dict(size=15, color=C.COLOR_ROT, symbol="x")))
    fig.update_xaxes(title_text="Gewicht K₁ (Ort)", range=[-0.2, 1.4])
    fig.update_yaxes(title_text="Gewicht K₂ (Geschwindigkeit)", range=[0.2, 2.2])
    return _base(fig)


# ------------------------------------------------------------------ E4

def figur_form(schnitt: dict):
    """Kritiker und wahrer Wert der gelernten Regel über der Aktion (am Zustand Ort 1,5, Geschwindigkeit 0)."""
    u = schnitt["u"]
    fig = go.Figure()
    if schnitt["wahr"] is not None:
        fig.add_trace(go.Scatter(x=u, y=np.round(schnitt["wahr"], 4).tolist(), mode="lines", name="wahr",
                                 line=dict(color=C.COLOR_ZIEL, width=3, dash="dot")))
        fig.add_trace(go.Scatter(x=u, y=np.round(schnitt["kritiker"], 4).tolist(), mode="lines", name="Kritiker (quadratisch)",
                                 line=dict(color=C.COLOR_KRITIKER, width=3)))
    fig.update_xaxes(title_text="Aktion u", range=[u[0], u[-1]])
    fig.update_yaxes(title_text="Q(x, u) − Q(x, 0)")
    return _base(fig)
