"""Presets: vollständig, Werte erlaubt, Standard-Preset gleich Standardeinstellungen; Einrasten der Adresszeile."""

import dgr_constants as C
import dgr_presets as P


def test_jedes_preset_hat_hilfe_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.SETTING_SPECS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_erlaubt():
    for name in C.PRESETS:
        werte = P.preset_werte(name)
        for key, spec in P.SETTING_SPECS.items():
            if spec.werte is not None:
                assert werte[key] in spec.werte, (name, key)
            else:
                assert spec.lo <= werte[key] <= spec.hi


def test_erstes_preset_ist_der_standard():
    name = next(iter(C.PRESETS))
    assert P.preset_werte(name) == {k: s.default for k, s in P.SETTING_SPECS.items()}
    assert set(C.DEFAULTS) == set(P.SETTING_SPECS)


def test_presets_sind_verschieden():
    stand = [tuple(sorted(P.preset_werte(n).items())) for n in C.PRESETS]
    assert len(set(stand)) == len(stand)


def test_einrasten():
    spec = P.SETTING_SPECS["e1_budget"]
    assert P.einrasten(spec, "256") == 256 and P.einrasten(spec, "300") == 256 and P.einrasten(spec, "999999") == 16000
    assert P.einrasten(spec, "abc") is None
    spec = P.SETTING_SPECS["e2_sigma"]
    assert P.einrasten(spec, "0.31") == 0.3 and P.einrasten(spec, "nan") is None
    assert P.einrasten(P.SETTING_SPECS["e4_fall"], "grenze02") == "grenze02"
    assert P.einrasten(P.SETTING_SPECS["e4_fall"], "nichts") is None
    seed = P.SETTING_SPECS["seed"]
    assert P.einrasten(seed, "-5") == 0 and P.einrasten(seed, "10000000") == C.SEED_MAX
