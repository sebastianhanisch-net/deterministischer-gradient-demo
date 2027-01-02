"""Ein Kritiker liefert die Richtung – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine lineare Regel u = -K x (Stellgröße aus dem Zustand) wird aus Schritten in der Umgebung gelernt. Statt die Richtung zu würfeln, schätzt ein
Kritiker die Kosten als quadratische Funktion von Zustand und Aktion (LSTD) und liefert die Richtung selbst. Vergleich mit REINFORCE am Wagen und
Doppelwagen; die teureren Zählungen liegen vorgerechnet in `dgr_daten.json` (Neuberechnung: `tools/dgr_erzeugen.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import dgr_constants as C
import dgr_evaluation as ev
import dgr_kritiker as K_
import dgr_messung as M
import dgr_welt as w
from dgr_evaluation import anteil, ganz, jj, komma
from dgr_layout import dunkles_design, kopf_css
from dgr_pdf_export import bericht
from dgr_presets import bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params
from dgr_visualization import figur_abstand, figur_form, figur_kurven, figur_schaetzen, figur_schale, figur_weg, figur_wuerfeln

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Ein Kritiker liefert die Richtung – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _daten():
    return M.lade_daten()


@st.cache_data(show_spinner=False)
def _beispiel(sigma, seed, schritt):
    st_ = w.wagen()
    staende = K_.verlauf(st_, K_.start_regel(st_), C.BEISPIEL_JEDE * C.BEISPIEL_SCHRITTE_MAX, seed, sigma_e=sigma, jede=C.BEISPIEL_JEDE,
                         regel=schritt, alpha=C.BEISPIEL_ALPHA.get(schritt, 0.0))
    return staende


@st.cache_data(show_spinner=False)
def _e2(sigma, budget, seed):
    return M.e2(sigma, budget, seed)


@st.cache_data(show_spinner=False)
def _e3(s, budget, seed):
    return M.e3(s, budget, seed)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in dgr_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Ein Kritiker liefert die Richtung")
st.markdown(
    """
Die Regel soll eine **Zahl** wählen (etwa eine Beschleunigung), nicht eine von wenigen Stufen. Statt die Richtung nur aus den Kosten gewürfelter
Aktionen zu schätzen, lernt ein **Kritiker**, was Zustand und Aktion zusammen kosten, und sagt damit, in welche **Richtung** die Regel geändert
werden muss.
Weiter unten: das wachsende Beispiel, vier **🔬 Experimente**, **🚧 Wo die Annahmen enden** und die **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert der Kritiker als Richtungsgeber", expanded=True):
    st.markdown(
        r"""
* **Stetige Aktion:** Die Stellgröße $u$ ist eine reelle Zahl (beim Wagen die Beschleunigung).
* **Regel:** $u = -Kx$. Sie rechnet aus dem Zustand $x$ (Ort und Geschwindigkeit) die Aktion aus.
* **Gewicht:** Die Zahlen in $K$ sind die Gewichte. Der Wagen hat zwei, der Doppelwagen (zwei Wagen nebeneinander) acht.
* **J/J\*:** mittlere Kosten je Schritt der gelernten Regel ohne Würfeln, geteilt durch die der besten Regel. 1 ist optimal, 1,02 heißt 2 % darüber.
  **Instabil** heißt: Die Regel lässt den Wagen davonlaufen. Als instabil zählt auch jeder Lauf mit J/J\* über 100.
* **Würfeln:** Beim Lernen kommt zur Aktion eine Zufallszahl (Streuung $\sigma$) dazu, damit sich die Aktionen unterscheiden.
* **Kritiker:** eine **quadratische** Funktion $Q(x,u)$, die aus allen bisherigen Übergängen geschätzt wird. Passt die Schätzung, ist sie je
  Zustand eine Schale über der Aktion. Ihr tiefster Punkt ist der **Sprung** (ohne Schale bleibt er aus), ihre Steigung an der alten Aktion die
  Richtung des **deterministischen Gradienten**.
* **REINFORCE** zum Vergleich: Die Regel würfelt und zieht aus den Kosten ganzer Episoden eine Richtung, ohne Kritiker für die Aktion (nur mit
  einer Basislinie).

REINFORCE steht hier für ein Verfahren **in Anlehnung an** Williams (1992): Restkosten je Schritt, die Basislinie aus demselben Stapel, normierte, natürliche oder gekappte Schritte. Die Sätze der Arbeit werden nicht in Anspruch genommen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Kritiker**")
    schritt = st.selectbox("Schrittart", C.SCHRITTE, key="schritt", format_func=C.SCHRITT_NAMEN.get,
                           help="Wie der Kritiker die Regel ändert. Wirkt im wachsenden Beispiel und in Experiment 1.")
    sigma = st.select_slider("Würfeln: Streuung σ", options=C.SIGMA_WERTE, key="sigma", format_func=lambda x: komma(x, 2),
                             help="So stark wird die Aktion beim Lernen verrauscht. Wirkt im wachsenden Beispiel.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed"), key="seed", step=1,
                           help="Wirkt im wachsenden Beispiel und in den Experimenten 2 und 3; die übrigen Zahlen sind vorgerechnet. "
                                "1000 ist der Seed der Messungen.")
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)

daten = _daten()

# --- Wachsendes Beispiel ---------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Das wachsende Beispiel: der Wagen")
st.markdown(
    f"Ein Wagen auf einer Schiene soll an seinem Ziel bleiben, obwohl ihn Stöße stören. Die Startregel ist 0,6-mal die beste Regel (stabil, aber "
    f"zu zaghaft). Alle {C.BEISPIEL_JEDE} Schritte schätzt der Kritiker neu und ändert die Regel einmal: **{C.SCHRITT_NAMEN[schritt]}**."
)
verbesserungen = st.slider("Verbesserungen", 0, C.BEISPIEL_SCHRITTE_MAX, key="bsp_verbesserung",
                           help=f"Eine Verbesserung je {C.BEISPIEL_JEDE} Schritte in der Umgebung.")
staende = _beispiel(float(sigma), int(seed), schritt)
stand = staende[min(verbesserungen, len(staende) - 1)]
K_stern = w.riccati(w.wagen())[1]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Gewicht K₁ (Ort)", komma(stand.K_neu[0, 0], 3), delta=f"beste Regel {komma(K_stern[0, 0], 3)}", delta_color="off")
m2.metric("Gewicht K₂ (Geschwindigkeit)", komma(stand.K_neu[0, 1], 3), delta=f"beste Regel {komma(K_stern[0, 1], 3)}", delta_color="off")
m3.metric("J/J*", jj(stand.ratio), delta=f"Start {jj(staende[0].ratio)}", delta_color="off")
m4.metric("Schritte in der Umgebung", ganz(stand.schritt))

kind, text = ev.verdict_beispiel(stand.ratio, staende[0].ratio, verbesserungen)
getattr(st, kind)(text)

x_bild = np.array(M.E4_X)
u_gitter = np.array(M.E4_U) * 2.5
col_a, col_b = st.columns(2)
with col_a:
    if verbesserungen == 0 or stand.H is None:
        st.info("Stellen Sie mindestens eine Verbesserung ein, um den Kritiker zu sehen.")
    else:
        u_alt = float(-(stand.K_alt @ x_bild)[0])
        u_neu = float(-(stand.K_neu @ x_bild)[0])
        kritiker = K_.kritiker_schnitt(stand.H, x_bild, u_gitter)
        # für eine instabile Regel gibt es keinen endlichen Wert
        wahr = K_.wahrer_schnitt(w.wagen(), stand.K_alt, x_bild, u_gitter) if w.spektralradius(w.wagen(), stand.K_alt) < 1 else None
        u_alt = float(np.clip(u_alt, u_gitter[0], u_gitter[-1]))
        u_neu = float(np.clip(u_neu, u_gitter[0], u_gitter[-1]))
        st.plotly_chart(figur_schale(u_gitter, kritiker, wahr, u_alt, u_neu, "Aktion u am Zustand Ort 1,5, Geschwindigkeit 0"), width="stretch",
                        key="bsp_schale")
        st.caption("Was die Aktion an diesem Zustand kostet: gepunktet der wahre Wert der alten Regel (fehlt, wenn sie instabil ist), "
                   "durchgezogen der geschätzte Kritiker. Der Stern ist die Aktion der neuen Regel.")
with col_b:
    st.plotly_chart(figur_weg(staende[: verbesserungen + 1], K_stern), width="stretch", key="bsp_weg")
    st.caption("Der Weg der zwei Gewichte; das Kreuz ist die beste Regel.")
st.plotly_chart(figur_abstand(staende[: verbesserungen + 1], C.BEISPIEL_JEDE), width="stretch", key="bsp_abstand")
st.caption("Abstand zum Optimum nach jeder Verbesserung (logarithmisch). Ein fehlender Punkt heißt instabil.")

# --- Kernfrage -------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viele Schritte spart der Kritiker?")
schwellen = M.schwellen_aus_daten(daten)
kind, text = ev.verdict_schwellen(schwellen[1.02]["kritiker"], schwellen[1.02]["reinforce"], 1.02)
getattr(st, kind)(text)
st.markdown(
    "| Ziel: 90 % der Läufe höchstens … über dem Optimum | Kritiker (Sprung, σ = 1) | REINFORCE (beste von drei Einstellungen) |\n"
    "|---|---|---|\n"
    + "\n".join(f"| {ev.prozent_ueber(s)} | {ev.schwelle_von_bis(z['kritiker'])} | {ev.schwelle_von_bis(z['reinforce'])} |"
                for s, z in schwellen.items())
)
st.caption(
    f"Wagen, je 32 Läufe, {len(C.SCHWELLEN_SEEDS)} Zufalls-Seeds (1000 bis 5000); Spanne über die Seeds. Gezählt wird die erste Schrittzahl des "
    "Messrasters, ab der die Schwelle gehalten wird; feiner als das Raster wird nicht gemessen. Die Einstellungen wurden nach dem Median gewählt, die "
    "Schwelle am q90 (dem Wert, unter dem 90 % der Läufe liegen) gemessen. Die Kosten während des Lernens zählen nicht. "
    "REINFORCE: je Seed die beste der drei Einstellungen, die bei 1 000, 4 000 und 16 000 Schritten abgestimmt wurden; das ist zugunsten von REINFORCE gerechnet."
)

eintraege = [("Schrittart", C.SCHRITT_NAMEN[schritt]), ("Würfeln, Streuung", komma(float(sigma), 2)), ("Zufalls-Seed", int(seed)),
             ("Verbesserungen", verbesserungen), ("Gewichte K", f"{komma(stand.K_neu[0, 0], 3)}; {komma(stand.K_neu[0, 1], 3)}"),
             ("J/J*", jj(stand.ratio))]
if st.button("📄 PDF-Bericht erstellen", key="pdf_knopf"):
    st.download_button("PDF herunterladen", bericht("Ein Kritiker liefert die Richtung", eintraege, [ev.verdict_beispiel(stand.ratio, staende[0].ratio, verbesserungen)[1], text]),
                       file_name="kritiker-richtung.pdf", mime="application/pdf", key="pdf_download")

st.markdown("---")

# --- Experiment 1 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Spart der Kritiker Schritte?")
st.markdown("Gleiche Strecke, gleiche Startregel, gleiche Zahl von Schritten: Wie weit kommt jedes Verfahren?")
c1, c2 = st.columns(2)
with c1:
    e1_strecke = st.radio("Strecke", list(C.STRECKEN_NAMEN), key="e1_strecke", format_func=C.STRECKEN_NAMEN.get, horizontal=True)
with c2:
    e1_budget = st.select_slider("Schritte je Lauf", options=C.BUDGETS, key="e1_budget", format_func=ganz)
e1 = daten["e1"][e1_strecke]
r_kz = [M.abstand(e1["reinforce"][str(b)]) for b in C.BUDGETS]
k_kz = [M.abstand(e1[schritt][str(b)]) for b in C.BUDGETS]
i = C.BUDGETS.index(e1_budget)
st.plotly_chart(figur_kurven(C.BUDGETS, r_kz, k_kz, C.SCHRITT_NAMEN[schritt]), width="stretch", key="e1_kurven")
kind, text = ev.verdict_vergleich(k_kz[i], r_kz[i], e1["start"])
getattr(st, kind)(text)
cfg_r = C.KERN[e1_strecke]["reinforce"][e1_budget]
if e1_budget < cfg_r["T"] * cfg_r["E"]:
    st.caption(f"REINFORCE ändert seine Regel erst nach {cfg_r['E']} Episoden zu {cfg_r['T']} Schritten, also nach "
               f"{ganz(cfg_r['T'] * cfg_r['E'])} Schritten. Bei {ganz(e1_budget)} Schritten steht es noch bei der Startregel.")
gauss_kz = M.abstand(e1["gauss"][str(e1_budget)])
grad_kz = M.abstand(e1["gradient"][str(e1_budget)])
st.markdown(
    f"**Kontrolle bei {ganz(e1_budget)} Schritten:** Gleiches Schätzverfahren mit gleicher Einstellung, die Richtung aber aus einem **Gauß-Score** "
    f"(mit Streuung 0,3 würfeln statt ableiten):Median J/J* {jj(gauss_kz['median'])}, q90 {jj(gauss_kz['q90'])}, instabil {anteil(gauss_kz['instabil'])}. "
    f"Mit der Ableitung: Median {jj(grad_kz['median'])}, q90 {jj(grad_kz['q90'])}, instabil {anteil(grad_kz['instabil'])}."
)
st.caption("Vorgerechnet: 32 Läufe, Zufalls-Seed 1000. Jeder Punkt der Kurven hat seine eigens abgestimmte Einstellung (Abstimmung auf "
           "Zufalls-Seed 500); die Gauß-Kontrolle übernimmt die des Gradienten. Die Zahl der Schritte begrenzt, wie oft der Kritiker schätzt: bei 64 "
           "Schritten und Takt 50 nur einmal.")

st.markdown("---")

# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Was passiert ohne Würfeln?")
st.markdown(
    "Würfelt die Regel nicht, ist die Aktion durch den Zustand festgelegt: $u = -Kx$. Solange dieselbe Regel läuft, kann der Kritiker dann nicht "
    "auseinanderhalten, was der Zustand und was die Aktion kostet."
)
c1, c2 = st.columns(2)
with c1:
    e2_sigma = st.select_slider("Streuung σ beim Lernen", options=C.SIGMA_WERTE, key="e2_sigma", format_func=lambda x: komma(x, 2))
with c2:
    e2_budget = st.select_slider("Schritte je Lauf", options=C.E2_BUDGETS, key="e2_budget", format_func=ganz)
r2 = _e2(float(e2_sigma), int(e2_budget), int(seed))
st.plotly_chart(figur_wuerfeln(r2["X"], r2["U"], r2["K0"], float(e2_sigma)), width="stretch", key="e2_bild")
st.caption(f"Die ersten {C.E2_JEDE} Schritte des ersten Laufs: gesehene Aktion gegen die Aktion der Regel ohne Würfeln.")
m1, m2, m3 = st.columns(3)
m1.metric("Unterscheidbare Unbekannte (Rang)", f"{r2['rang']} von {r2['voll']}")
m2.metric("q90 von J/J*", jj(r2["kz"]["q90"]))
m3.metric("Instabile Läufe", anteil(r2["kz"]["instabil"]))
kind, text = ev.verdict_wuerfeln(float(e2_sigma), r2["rang"], r2["voll"], r2["kz"])
getattr(st, kind)(text)
st.caption(f"32 Läufe, Sprung zum Minimum, neue Schätzung alle {C.E2_JEDE} Schritte, Zufalls-Seed wie in der Seitenleiste.")

st.markdown("---")

# --- Experiment 3 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Wie wird geschätzt?")
st.markdown(
    "Die Kritiker-Gleichung enthält den Folgezustand, und der ist verrauscht. Eine einfache **Regression auf den Bellman-Fehler** wird davon "
    "verzerrt. **LSTD** nimmt die Merkmale vor dem Übergang als Instrumente; dann verfälscht die Störung die Schätzung auf lange Sicht nicht "
    "(solange die Form passt)."
)
c1, c2 = st.columns(2)
with c1:
    e3_s = st.select_slider("Störung der Strecke s", options=C.STOERUNG_WERTE, key="e3_s", format_func=lambda x: komma(x, 2))
with c2:
    e3_budget = st.select_slider("Schritte je Lauf", options=C.E3_BUDGETS, key="e3_budget", format_func=ganz)
r3 = _e3(float(e3_s), int(e3_budget), int(seed))
st.plotly_chart(figur_schaetzen(r3["mittel"]["K"], r3["residuum"]["K"], r3["K_stern"]), width="stretch", key="e3_bild")
st.caption("Die gelernten Gewichte aller 32 Läufe (Läufe mit Gewichten außerhalb des Bildes sind nicht zu sehen).")
kind, text = ev.verdict_schaetzen(float(e3_s), r3["mittel"], r3["residuum"])
getattr(st, kind)(text)

def _zeile(name, teil):
    kz = teil["kz"]
    if kz is None:
        return f"| {name} | {komma(teil['dK'], 4)} | – | – | {anteil(teil['instabil'])} |"
    return f"| {name} | {komma(teil['dK'], 3)} | {jj(kz['median'])} | {jj(kz['q90'])} | {anteil(teil['instabil'])} |"


st.markdown("| Schätzung | Median Abstand max\\|K − K\\*\\| | Median J/J* | q90 J/J* | instabil |\n|---|---|---|---|---|\n"
            + _zeile("LSTD", r3["mittel"]) + "\n" + _zeile("Regression", r3["residuum"]))
st.caption(f"Takt {C.E3_JEDE}, Streuung σ = {komma(C.E3_SIGMA, 0)}, Zufalls-Seed wie in der Seitenleiste. Ohne Störung sind die Kosten am Optimum "
           "null; dann gibt es kein J/J*, nur den Abstand der Gewichte.")

st.markdown("---")

# --- Experiment 4 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Wo Form oder Start nicht passen")
st.markdown(
    "Der quadratische Kritiker ist nur dann die richtige Form, wenn die Strecke linear ist und die Kosten quadratisch sind. Eine **Stellgrenze** "
    "$|u| \\le u_{max}$ bricht das. Außerdem braucht der Kritiker eine Startregel, die den Wagen nicht davonlaufen lässt."
)
c1, c2 = st.columns(2)
with c1:
    e4_fall = st.selectbox("Gegenfall", C.E4_FAELLE, key="e4_fall", format_func=C.E4_NAMEN.get)
with c2:
    e4_budget = st.select_slider("Schritte je Lauf", options=C.E4_BUDGETS, key="e4_budget", format_func=ganz)
e4 = daten["e4"][e4_fall]
k4 = M.abstand(e4["kritiker"][str(e4_budget)])
r4 = M.abstand(e4["reinforce"][str(e4_budget)])
schnitt = e4["schnitt"][str(e4_budget)]
g4 = None if C.E4_GRENZE[e4_fall] is None else M.abstand(daten["gekappt"][e4_fall][str(e4_budget)])
if schnitt["wahr"] is None or not e4["kritiker"][str(e4_budget)][0] <= C.WEG_AB:
    st.info("Die gelernte Regel des ersten Laufs ist instabil; für sie wird kein Vergleichsbild gezeigt.")
else:
    st.plotly_chart(figur_form(schnitt), width="stretch", key="e4_bild")
    st.caption("Der wahre Wert der gelernten Regel (erster Lauf) und der quadratische Kritiker, am Zustand Ort 1,5, Geschwindigkeit 0.")
if g4 is not None:
    st.markdown(
        "Der Kritiker bewertet als nächste Aktion $-Kx'$, nicht die gekappte, die wirklich angelegt würde. Die Gegenmessung kappt sie (gleiche "
        "Einstellung, nicht neu abgestimmt): Bei $0{,}3$ liegt ihr Median höher, bei $0{,}2$ niedriger, dafür laufen dort mehr Läufe weg. "
        "Das Bild zeigt die ungekappte Fassung."
    )
kind, text = ev.verdict_form(k4, r4, g4)
getattr(st, kind)(text)
cfg_k, cfg_r = e4["cfg"]["kritiker"][str(e4_budget)], e4["cfg"]["reinforce"][str(e4_budget)]
laenger = M.abstand(e4["reinforce_64000"])
st.markdown(
    f"Gewählte Einstellung: Kritiker {C.SCHRITT_NAMEN[cfg_k.get('regel', 'gierig')]}, Takt {cfg_k['jede']}, σ = {komma(cfg_k['sigma_e'], 2)}; "
    f"REINFORCE σ = {komma(cfg_r['sigma'], 2)}. Bei **64 000** Schritten hat REINFORCE (Einstellung von 16 000) Median {jj(laenger['median'])}, "
    f"q90 {jj(laenger['q90'])}, instabil {anteil(laenger['instabil'])}."
)
if C.E4_GRENZE[e4_fall] is not None:
    st.caption("Mit Stellgrenze: J/J* gegen die simulierten Kosten der Gitterregel (dieselben Würfe; je Punkt eines Zustandsgitters eine "
               "Stellgröße innerhalb der Grenze, per Wertiteration berechnet, keine gekappte lineare Regel); der Wert "
               "kann knapp unter 1 liegen, weil das Gitter nur näherungsweise ist. Ein Lauf mit J/J* über 100 ist weggelaufen und zählt als "
               "instabil. Einstellungen unter der Grenze abgestimmt (Zufalls-Seed 500), gemessen auf 1000.")
else:
    st.caption("32 Läufe, Zufalls-Seed 1000; Einstellungen aus der Abstimmung ohne Stellgrenze (Zufalls-Seed 500).")

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
kontrolle = daten["kontrollen"]
ohne = M.abstand(kontrolle["sprung_ohne"]["4000"])
mit = M.abstand(kontrolle["sprung_speicher"]["4000"])
median03 = [M.abstand(daten["e4"]["grenze03"]["kritiker"][str(b)])["median"] for b in C.E4_BUDGETS]
median03_g = [M.abstand(daten["gekappt"]["grenze03"][str(b)])["median"] for b in C.E4_BUDGETS]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Was dagegen hilft |
|---|---|---|
| Die Aktionen streuen | Ohne Würfeln sind die Merkmale unter einer festen Regel linear abhängig, die Schätzung ist nicht bestimmbar (Experiment 2). | beim Lernen würfeln |
| Die Form passt | Bei \\|u\\| ≤ 0,2 wird der quadratische Kritiker unbrauchbar, bei 0,3 schlechter (Median J/J* {jj(min(median03))} bis {jj(max(median03))}, mit gekappter Zielaktion {jj(min(median03_g))} bis {jj(max(median03_g))}; Experiment 4). | REINFORCE kommt näher ans Optimum; einen biegsamen Kritiker zeigt diese Demo nicht |
| Die Startregel ist stabil | Mit K = 0 sind viele Läufe des Sprungs instabil (Experiment 4). | eine stabile Startregel; REINFORCE kommt hier ab 4 000 Schritten im Median an |
| Richtig geschätzt | Bei starker Störung verzerrt die Regression auf den Bellman-Fehler die Gewichte (Experiment 3). | LSTD |
| Der Sprung sieht alle alten Daten | Ohne die alten Daten sind es bei 4 000 Schritten {anteil(ohne['instabil'])} instabile Läufe statt {anteil(mit['instabil'])}. | alle Daten behalten |
"""
)
st.markdown(
    "Der Befund gilt für die **lineare Regel** und den **quadratischen Kritiker** auf linearen Strecken mit quadratischen Kosten. DDPG setzt die "
    "Idee (ein Kritiker liefert die Richtung) für allgemeine Strecken mit neuronalen Netzen, Zielnetzen und Speicher um; das zeigt diese Demo nicht."
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben** ist die Strecke $x_{t+1} = A x_t + B(u_t + w_t)$ mit Störung $w_t \sim \mathcal N(0, s^2)$ und Kosten $c_t = x_t^\top Q x_t + u_t^\top R u_t$.
**Gesucht** ist eine Regel $u = -Kx$ mit kleinen mittleren Kosten $J(K)$.

| Symbol | Bedeutung |
|---|---|
| $x$, $u$ | Zustand (Ort, Geschwindigkeit), Stellgröße (Beschleunigung) |
| $A$, $B$, $Q$, $R$, $s$ | Strecke, Kostengewichte, Streuung der Störung |
| $K$, $K^*$ | Gewichte der Regel, beste Regel (Riccati-Gleichung) |
| $J(K)$, $J^*$ | mittlere Kosten je Schritt der Regel, der besten Regel |
| $\Sigma$ | Streuung des Zustands im eingeschwungenen Zustand unter $K$ |
| $P$ | Wertmatrix der Regel: $P = Q + K^\top R K + (A-BK)^\top P (A-BK)$ |
| $H$ | Kritiker-Matrix: $Q_K(x,u) = (x,u)^\top H\,(x,u) + \text{const}$, Blöcke $H_{xx}, H_{ux}, H_{uu}$ |
| $\sigma$ | Streuung beim Würfeln während des Lernens |

**Wahre Werte ohne Stellgrenze.** $H = \begin{pmatrix} Q + A^\top P A & A^\top P B \\ B^\top P A & R + B^\top P B \end{pmatrix}$ und
$J(K) = \operatorname{Spur}\big((Q + K^\top R K)\,\Sigma\big)$.

**Schätzung (LSTD, mit winziger Regularisierung).** Mit $\phi = $ alle Produkte zweier Einträge von $(x,u)$ und $\phi' = \phi(x_{t+1}, -Kx_{t+1})$ löst man
$$\sum_t \begin{pmatrix}\phi_t\\1\end{pmatrix}\Big[(\phi_t - \phi'_t)^\top \theta + \rho - c_t\Big] = 0,$$
wobei $\theta$ die Einträge von $H$ und $\rho$ die mittleren Kosten sind. Die Regression auf den Bellman-Fehler minimiert stattdessen $\sum_t \big[(\phi_t-\phi'_t)^\top\theta+\rho-c_t\big]^2$
und wird durch die Störung in $\phi'_t$ verzerrt. Auch unter einer Stellgrenze steht in $\phi'_t$ die ungekappte Aktion $-Kx_{t+1}$;
Experiment 4 misst die gekappte Fassung dagegen.

**Drei Schritte aus demselben Kritiker.**
$$\text{Sprung: } K' = H_{uu}^{-1} H_{ux}, \qquad \text{Gradient: } K' = K - \alpha \cdot 2\,(H_{uu} K - H_{ux})\,\widehat\Sigma,
\qquad \text{natürlich: } K' = K - \alpha\,(H_{uu} K - H_{ux}),$$
mit $\widehat\Sigma$ dem Mittel von $xx^\top$ über alle Daten. In manchen abgestimmten Einstellungen wird die Länge eines Gradientenschritts auf
$0{,}2$ gekappt. Mit exaktem $H$ und $\Sigma$ ist $2(H_{uu}K - H_{ux})\Sigma = \nabla_K J$. Der Sprung ist Politikiteration (Bradtke 1992),
die Ableitung des Kritikers der deterministische Politikgradient (Silver u. a. 2014).

**Handbeispiel** (skalar, $A = B = Q = R = 1$). Für $K = \tfrac12$ ist $P = \tfrac53$ und $H = \begin{pmatrix}8/3 & 5/3\\ 5/3 & 8/3\end{pmatrix}$.
Der Sprung führt $\tfrac12 \to \tfrac58 \to \tfrac{89}{144}$ (beste Regel $\approx 0{,}618$). Bei Störung $s = \tfrac12$ ist der Gradient $\nabla_K J = -\tfrac29$.
Ohne Würfeln sind bei fester Regel $x^2$, $2xu$, $u^2$ Vielfache von $x^2$: Die Merkmale haben mit Konstante Rang 2 statt 4.

**Was nicht in den Formeln steht.** Beim Kritiker beginnt alle 50 Schritte eine neue Episode mit neuem Zufallsstart; läuft der Zustand über den
Betrag $1000$, startet der Lauf neu. Ein Lauf zählt als instabil, wenn seine Regel instabil ist oder $J/J^*$ über $100$ liegt; er geht als
unendlich in Median und q90 ein.

**Literatur.** Bradtke (1992), Reinforcement Learning Applied to Linear Quadratic Regulation, NeurIPS 5. Silver, Lever, Heess, Degris, Wierstra, Riedmiller
(2014), Deterministic Policy Gradient Algorithms, ICML.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

sync_query_params({"schritt": schritt, "sigma": float(sigma), "seed": int(seed), "bsp_verbesserung": int(verbesserungen),
                   "e1_strecke": e1_strecke, "e1_budget": int(e1_budget),
                   "e2_sigma": float(e2_sigma), "e2_budget": int(e2_budget), "e3_s": float(e3_s), "e3_budget": int(e3_budget),
                   "e4_fall": e4_fall, "e4_budget": int(e4_budget)})
