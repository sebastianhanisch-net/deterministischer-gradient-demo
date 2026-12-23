"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import dgr_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    werte: tuple | None = None          # erlaubte Werte (Auswahl, Stufen-Regler)


def _spec(url, default, werte=None, lo=None, hi=None):
    return SettingSpec(url, type(default), default, lo, hi, werte)


SETTING_SPECS = {
    "schritt": _spec("schritt", C.DEFAULTS["schritt"], werte=C.SCHRITTE),
    "sigma": _spec("sigma", C.DEFAULTS["sigma"], werte=C.SIGMA_WERTE),
    "seed": _spec("seed", C.DEFAULTS["seed"], lo=0, hi=C.SEED_MAX),
    "bsp_verbesserung": _spec("bsp", C.DEFAULTS["bsp_verbesserung"], lo=0, hi=C.BEISPIEL_SCHRITTE_MAX),
    "e1_strecke": _spec("e1s", C.DEFAULTS["e1_strecke"], werte=tuple(C.STRECKEN_NAMEN)),
    "e1_budget": _spec("e1n", C.DEFAULTS["e1_budget"], werte=C.BUDGETS),
    "e2_sigma": _spec("e2s", C.DEFAULTS["e2_sigma"], werte=C.SIGMA_WERTE),
    "e2_budget": _spec("e2n", C.DEFAULTS["e2_budget"], werte=C.E2_BUDGETS),
    "e3_s": _spec("e3s", C.DEFAULTS["e3_s"], werte=C.STOERUNG_WERTE),
    "e3_budget": _spec("e3n", C.DEFAULTS["e3_budget"], werte=C.E3_BUDGETS),
    "e4_fall": _spec("e4f", C.DEFAULTS["e4_fall"], werte=C.E4_FAELLE),
    "e4_budget": _spec("e4n", C.DEFAULTS["e4_budget"], werte=C.E4_BUDGETS),
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def einrasten(spec: SettingSpec, text: str):
    """Wert aus der Adresszeile: bei Auswahlen der nächstliegende erlaubte Wert, sonst auf die Grenzen begrenzt; Unsinn: None."""
    try:
        value = spec.caster(text)
    except (ValueError, TypeError):
        return None
    if isinstance(value, float) and value != value:
        return None
    if spec.werte is not None:
        if value in spec.werte:
            return value
        if isinstance(value, str):
            return None
        return min(spec.werte, key=lambda w_: abs(w_ - value))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf erlaubte Werte gebracht."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = einrasten(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def preset_werte(name) -> dict:
    """Alle Einstellungen eines Presets: fehlt ein Eintrag, gilt der Standard."""
    return {k: C.PRESETS[name].get(k, spec.default) for k, spec in SETTING_SPECS.items()}


def apply_preset(name):
    for state_key, wert in preset_werte(name).items():
        st.session_state[state_key] = wert


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    for name in C.PRESETS:
        if all(st.session_state.get(k, SETTING_SPECS[k].default) == wert for k, wert in preset_werte(name).items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
