"""Verdikte (reine Funktionen: Art, Text) und Formatierung. Schwellen stehen hier als Konstanten."""

import math

import dgr_constants as C

VORN = 0.5          # „vorn“: der Abstand zum Optimum (q90 - 1) ist höchstens halb so groß
ETWAS = 0.8          # „etwas besser“: Abstand höchstens 0,8-mal so groß
NAH = 0.002          # beide höchstens 0,2 % über dem Optimum: kein sichtbarer Unterschied
AM_START = 0.95      # der Median hat höchstens 5 % des Start-Abstands abgebaut
INSTABIL = 0.10      # mehr als 10 % instabile Läufe: „zu oft instabil“
ZIEL = 1.02          # „am Ziel“: q90 höchstens 2 % über dem Optimum


def komma(x, stellen: int = 2) -> str:
    """Deutsche Dezimalschreibweise; inf als Wort."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if math.isinf(x):
        return "instabil"
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n) -> str:
    """Ganze Zahl mit Tausendertrennung durch ein geschütztes Leerzeichen."""
    return f"{int(n):,}".replace(",", " ")


def jj(x) -> str:
    """J/J* zum Anzeigen: drei Nachkommastellen, große Werte gröber."""
    if x is None or math.isinf(x) or math.isnan(x):
        return "instabil"
    if x > 100:
        return "über 100"
    if x >= 10:
        return komma(x, 1)
    return komma(x, 3)


def prozent_ueber(x: float) -> str:
    """„x % über dem Optimum“ als Zahl für J/J* = x."""
    if math.isinf(x) or math.isnan(x):
        return "instabil"
    p = 100.0 * (x - 1.0)
    if p < 0:                       # mit Stellgrenze kann die Schätzung der Gitterregel knapp unterschritten werden
        return "0,0 %"
    return f"{komma(p, 1 if p >= 0.95 else 2)} %"


def anteil(x: float) -> str:
    return f"{int(round(100 * x))} %"


# ------------------------------------------------------------------ E1

def verdict_vergleich(kritiker: dict, reinforce: dict, start: float) -> tuple[str, str]:
    """`kritiker`, `reinforce`: Kennzahlen (median, q90, instabil); `start`: J/J* der Startregel."""
    ki, ri = kritiker["instabil"], reinforce["instabil"]
    if ki > INSTABIL:
        return "warning", f"**Kritiker zu oft instabil:** {anteil(ki)} der Läufe (REINFORCE: {anteil(ri)})."
    if ri > INSTABIL:
        return "success", f"**Kritiker vorn:** REINFORCE ist in {anteil(ri)} der Läufe instabil, der Kritiker in {anteil(ki)}."
    abstand_start = start - 1.0
    if kritiker["median"] - 1.0 >= AM_START * abstand_start and reinforce["median"] - 1.0 >= AM_START * abstand_start:
        return "warning", (f"**Beide noch am Start:** Median J/J* {jj(kritiker['median'])} (Kritiker) und {jj(reinforce['median'])} (REINFORCE), "
                           f"die Startregel hatte {jj(start)}.")
    dk, dr = max(kritiker["q90"] - 1.0, 0.0), max(reinforce["q90"] - 1.0, 0.0)
    werte = f"90 % der Läufe liegen höchstens {prozent_ueber(kritiker['q90'])} (Kritiker) bzw. {prozent_ueber(reinforce['q90'])} (REINFORCE) über dem Optimum."
    if ki > 0 or ri > 0:
        werte += f" Instabil: Kritiker {anteil(ki)}, REINFORCE {anteil(ri)} der Läufe."
    if max(dk, dr) < NAH:
        return "info", f"**Kein sichtbarer Unterschied:** bei 90 % der Läufe sind beide am Ziel. {werte}"
    if dk <= VORN * dr:
        return "success", f"**Kritiker vorn:** höchstens halb so weit vom Optimum. {werte}"
    if dr <= VORN * dk:
        return "warning", f"**REINFORCE vorn:** höchstens halb so weit vom Optimum. {werte}"
    if dk < ETWAS * dr:
        return "info", f"**Kritiker etwas besser**, aber nicht halb so weit vom Optimum. {werte}"
    if dr < ETWAS * dk:
        return "info", f"**REINFORCE etwas besser**, aber nicht halb so weit vom Optimum. {werte}"
    return "info", f"**Kein großer Unterschied.** {werte}"


# ------------------------------------------------------------------ E2

def verdict_wuerfeln(sigma_e: float, rang: int, voll: int, kz: dict) -> tuple[str, str]:
    inst = anteil(kz["instabil"])
    if rang < voll:
        return "error", (f"**Nicht bestimmbar:** Aus dem ersten Abschnitt lassen sich nur {rang} der {voll} Unbekannten trennen. "
                         f"Nach dem Lernen sind {inst} der Läufe instabil.")
    if kz["instabil"] > INSTABIL:
        return "warning", f"**Oft instabil:** {inst} der Läufe mit Streuung {komma(sigma_e, 2)} lassen den Wagen davonlaufen."
    if kz["instabil"] > 0:
        return "info", f"**Gelegentlich instabil:** {inst} der Läufe mit Streuung {komma(sigma_e, 2)} laufen davon."
    if not kz["q90"] <= ZIEL:
        return "info", (f"**Stabil, aber nicht am Ziel:** 90 % der Läufe liegen höchstens {prozent_ueber(kz['q90'])} über dem Optimum, "
                        f"mehr als die 2 % der Zielschwelle.")
    return "success", f"**Klappt:** keine instabilen Läufe, 90 % höchstens {prozent_ueber(kz['q90'])} über dem Optimum."


# ------------------------------------------------------------------ E3

def verdict_schaetzen(s: float, lstd: dict, residuum: dict) -> tuple[str, str]:
    """`lstd`, `residuum`: {"dK": Median max|K-K*|, "kz": Kennzahlen oder None, "instabil": Anteil}."""
    if s == 0.0:
        if max(lstd["dK"], residuum["dK"]) < 1e-3:
            return "info", "**Kein Unterschied:** Ohne Störung treffen beide Schätzungen die beste Regel bis auf Rundung."
        return "warning", (f"**Ohne Störung noch nicht am Ziel:** Abstand der Gewichte zur besten Regel {komma(lstd['dK'], 3)} (LSTD) "
                           f"und {komma(residuum['dK'], 3)} (Regression).")
    li, ri = lstd["instabil"], residuum["instabil"]
    if li > INSTABIL:
        return "warning", f"**Auch LSTD wackelt:** {anteil(li)} der LSTD-Läufe sind instabil, bei der Regression {anteil(ri)}."
    if ri > INSTABIL:
        return "error", f"**Die Regression kippt:** {anteil(ri)} ihrer Läufe sind instabil, bei LSTD {anteil(li)}."
    dl, dr = max(lstd["kz"]["q90"] - 1.0, 0.0), max(residuum["kz"]["q90"] - 1.0, 0.0)
    text = (f"90 % der Läufe höchstens {prozent_ueber(lstd['kz']['q90'])} (LSTD) bzw. {prozent_ueber(residuum['kz']['q90'])} (Regression) "
            f"über dem Optimum.")
    if li > 0 or ri > 0:
        text += f" Instabil: LSTD {anteil(li)}, Regression {anteil(ri)} der Läufe."
    if dr > 2.0 * dl and dr > NAH:
        return "warning", f"**Leicht verzerrt:** Die Regression bleibt weiter vom Optimum weg als LSTD. {text}"
    if dl > 2.0 * dr and dl > NAH:
        return "info", f"**Hier liegt die Regression näher.** {text}"
    return "info", f"**Kein großer Unterschied.** {text}"


# ------------------------------------------------------------------ E4

SCHLECHT_MEDIAN = 1.5
KOMMT_AN = 1.10


def _schlecht(kz: dict) -> bool:
    return kz["instabil"] > INSTABIL or not kz["median"] <= SCHLECHT_MEDIAN


def _kommt_an(kz: dict) -> bool:
    return kz["instabil"] <= INSTABIL and kz["median"] <= KOMMT_AN


def _zeile(name: str, kz: dict) -> str:
    return f"{name}: Median {jj(kz['median'])}, q90 {jj(kz['q90'])}, instabil {anteil(kz['instabil'])}"


def _stufe(kz: dict) -> str:
    """Wie gut ein Kritiker im Gegenfall ist: schlecht, ziel (am Ziel), einzelne (am Ziel, aber einzelne Läufe instabil), etwas."""
    if _schlecht(kz):
        return "schlecht"
    if kz["q90"] <= ZIEL:
        return "ziel" if kz["instabil"] == 0 else "einzelne"
    return "etwas"


def verdict_form(kritiker: dict, reinforce: dict, gekappt: dict | None = None) -> tuple[str, str]:
    """Kritiker-Sprung gegen REINFORCE im Gegenfall (Kennzahlen von J/J*). `gekappt`: unter einer Stellgrenze die Gegenmessung mit gekappter
    Zielaktion; ein Urteil über „den Kritiker“ gibt es nur, wenn beide Fassungen in derselben Stufe liegen."""
    name = "Kritiker" if gekappt is None else "Kritiker, Zielaktion ungekappt"
    zeilen = [_zeile(name, kritiker)] + ([] if gekappt is None else [_zeile("Kritiker, Zielaktion gekappt", gekappt)])
    zahlen = "; ".join(zeilen + [_zeile("REINFORCE", reinforce)]) + "."
    if gekappt is not None:
        if _stufe(gekappt) != _stufe(kritiker):
            return "warning", f"**Das Urteil hängt an der Zielaktion.** {zahlen}"
        zahlen = f"Das gilt mit ungekappter und mit gekappter Zielaktion. {zahlen}"
    if _schlecht(kritiker):
        if _kommt_an(reinforce):
            return "error", f"**Kritiker unbrauchbar, REINFORCE kommt im Median an.** {zahlen}"
        if not _schlecht(reinforce):
            return "error", f"**Kritiker unbrauchbar, REINFORCE deutlich besser, aber nicht am Ziel.** {zahlen}"
        return "error", f"**Beide scheitern.** {zahlen}"
    if kritiker["instabil"] == 0 and kritiker["q90"] <= ZIEL:
        return "success", f"**Form passt:** Der Kritiker ist am Ziel. {zahlen}"
    if kritiker["q90"] <= ZIEL:
        return "warning", f"**Einzelne Läufe des Kritikers sind instabil:** {anteil(kritiker['instabil'])}. {zahlen}"
    return "warning", f"**Etwas schlechter:** Der Kritiker kommt nicht bis auf 2 % an das Optimum heran. {zahlen}"


# ------------------------------------------------------------------ Schwellen (Kernfrage)

def schwelle_von_bis(werte: list) -> str:
    """Spanne der Schrittzahlen über die Zufalls-Seeds; None steht für „nicht erreicht“."""
    erreicht = [x for x in werte if x is not None]
    if not erreicht:
        return "nie (bis 32 000)"
    lo, hi = min(erreicht), max(erreicht)
    text = ganz(lo) if lo == hi else f"{ganz(lo)} bis {ganz(hi)}"
    if len(erreicht) < len(werte):
        text += f" (in {len(werte) - len(erreicht)} von {len(werte)} Zufalls-Seeds nicht erreicht)"
    return text


def verdict_schwellen(kritiker: list, reinforce: list, schwelle: float) -> tuple[str, str]:
    """Schritte bis q90 <= `schwelle` je Zufalls-Seed (None: nicht erreicht) für Kritiker und REINFORCE."""
    pz = prozent_ueber(schwelle)
    ein = f"Bis 90 % der Läufe höchstens {pz} über dem Optimum liegen: Kritiker {schwelle_von_bis(kritiker)} Schritte, REINFORCE {schwelle_von_bis(reinforce)} Schritte."
    if None in kritiker:
        return "warning", f"**Der Kritiker erreicht die Schwelle nicht in jedem Lauf.** {ein}"
    erreicht_r = [x for x in reinforce if x is not None]
    if erreicht_r and max(kritiker) * 10 <= min(erreicht_r):
        return "success", f"**Mindestens zehnmal weniger Schritte** (in jedem der {len(kritiker)} Zufalls-Seeds). {ein}"
    if erreicht_r and max(kritiker) < min(erreicht_r):
        return "info", f"**Weniger Schritte, aber nicht zehnmal weniger.** {ein}"
    return "info", ein


# ------------------------------------------------------------------ Beispiel

def verdict_beispiel(stand_ratio: float, start_ratio: float, verbesserungen: int) -> tuple[str, str]:
    if verbesserungen == 0:
        return "info", f"**Start:** J/J* = {jj(start_ratio)}. Noch keine Verbesserung."
    if not stand_ratio <= C.WEG_AB:
        return "warning", f"**Instabil:** Nach {verbesserungen} Verbesserungen läuft der Wagen davon (oder J/J* liegt über {ganz(C.WEG_AB)})."
    if stand_ratio <= ZIEL:
        return "success", f"**Am Ziel:** J/J* = {jj(stand_ratio)} nach {verbesserungen} Verbesserungen (Start {jj(start_ratio)})."
    if stand_ratio < start_ratio:
        return "info", f"**Besser als der Start:** J/J* = {jj(stand_ratio)} nach {verbesserungen} Verbesserungen (Start {jj(start_ratio)})."
    return "warning", f"**Schlechter als der Start:** J/J* = {jj(stand_ratio)} nach {verbesserungen} Verbesserungen (Start {jj(start_ratio)})."
