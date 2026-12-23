"""AppTest: Standard, jedes Preset mit der erwarteten Verdikt-Zeile, Permalink, Reglergrenzen, PDF auf Klick."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import dgr_constants as C
import dgr_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))

# Verdikte je Preset: (Kernfrage, Experiment 1, 2, 3, 4) mit dem Anfang des fett gesetzten Satzes
ERWARTET = {
    "Standardfall (Wagen, 64 Schritte)": ["**Am Ziel:**", "**Mindestens zehnmal weniger Schritte**", "**Kritiker vorn:**", "**Klappt:**",
                                          "**Form passt:**", "**Leicht verzerrt:**"],
    "Zwei Stellgrößen (Doppelwagen)": ["**Kritiker vorn:**", "**Form passt:**"],
    "Ohne Würfeln": ["**Instabil:**", "**Nicht bestimmbar:**"],
    "Störung 0,6: Regression statt LSTD": ["**Die Regression kippt:**"],
    "Enge Stellgrenze 0,2": ["**Kritiker unbrauchbar, REINFORCE deutlich besser, aber nicht am Ziel.**"],
    "Start ohne Regel (K = 0)": ["**Kritiker unbrauchbar, REINFORCE kommt im Median an.**"],
}


def _fresh(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, wert in query.items():
        at.query_params[k] = wert
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _verdikte(at) -> list:
    """Alle Meldungen in Reihenfolge der Seite, die mit Fettdruck beginnen."""
    alle = [e for typ in (at.success, at.info, at.warning, at.error) for e in typ]
    return [e.value for e in alle if e.value.startswith("**")]


def test_app_laedt_ohne_fehler_und_zeigt_die_abschnitte():
    at = _fresh()
    ueberschriften = [s.value for s in at.subheader]
    assert any("Experiment 1" in s for s in ueberschriften) and any("Experiment 4" in s for s in ueberschriften)
    assert len(_verdikte(at)) == 6                  # Beispiel, Kernfrage, vier Experimente


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_erwarteten_verdikte(name):
    at = _fresh()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    texte = " | ".join(_verdikte(at))
    for erwartet in ERWARTET[name]:
        assert erwartet in texte, (name, erwartet, texte)


def test_erwartete_verdikte_fuer_alle_presets():
    assert set(ERWARTET) == set(C.PRESETS)


def test_permalink_wird_uebernommen_und_eingerastet():
    at = _fresh(schritt="natur", sigma="0.29", seed="7", e1s="doppelwagen", e1n="999999", e4f="start0", e2s="abc")
    assert at.sidebar.selectbox(key="schritt").value == "natur"
    assert at.sidebar.select_slider(key="sigma").value == 0.3
    assert at.sidebar.number_input(key="seed").value == 7
    assert at.radio(key="e1_strecke").value == "doppelwagen"
    assert at.select_slider(key="e1_budget").value == 16000
    assert at.selectbox(key="e4_fall").value == "start0"
    assert at.select_slider(key="e2_sigma").value == P.SETTING_SPECS["e2_sigma"].default


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_reglergrenzen(key):
    spec = P.SETTING_SPECS[key]
    werte = (spec.werte[0], spec.werte[-1]) if spec.werte else (spec.lo, spec.hi)
    for wert in werte:
        at = _fresh(**{spec.url_param: str(wert)})
        assert not at.exception, (key, wert)


def test_verbesserungen_regler_grenzen_und_schrittarten():
    for schritt in C.SCHRITTE:
        for n in (0, C.BEISPIEL_SCHRITTE_MAX):
            at = _fresh(schritt=schritt)
            at.slider(key="bsp_verbesserung").set_value(n).run()
            assert not at.exception, (schritt, n)


def test_verbesserungen_stehen_in_der_adresszeile():
    at = _fresh(bsp="7")
    assert at.slider(key="bsp_verbesserung").value == 7
    at.slider(key="bsp_verbesserung").set_value(5).run()
    assert at.query_params["bsp"] in ("5", ["5"])


def test_alle_regler_gleichzeitig_an_den_grenzen():
    for ende in (0, -1):
        query = {}
        for spec in P.SETTING_SPECS.values():
            query[spec.url_param] = str(spec.werte[ende] if spec.werte else (spec.lo if ende == 0 else spec.hi))
        assert not _fresh(**query).exception


def test_neuer_seed_und_pdf_auf_klick():
    at = _fresh()
    at.sidebar.button[-1].click().run()
    assert not at.exception
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run()
    assert not at.exception
    assert at.get("download_button")
