"""Verdikte an von Hand gesetzten Werten: jeder Zweig, jede Zahl im Text."""

import math

import dgr_evaluation as ev


def _kz(median=1.0, q90=1.0, instabil=0.0):
    return dict(median=median, q90=q90, instabil=instabil)


def test_formate():
    assert ev.komma(1.234, 2) == "1,23" and ev.komma(math.inf) == "instabil" and ev.komma(None) == "–"
    assert ev.jj(1.0016) == "1,002" and ev.jj(12.34) == "12,3" and ev.jj(101.0) == "über 100" and ev.jj(math.inf) == "instabil"
    assert ev.prozent_ueber(1.0073) == "0,73 %" and ev.prozent_ueber(1.2) == "20,0 %" and ev.prozent_ueber(0.998) == "0,0 %"
    assert ev.ganz(10000) == "10 000" and ev.anteil(0.125) == "12 %"


def test_vergleich_instabil():
    art, text = ev.verdict_vergleich(_kz(1.0, math.inf, 0.16), _kz(1.2, 1.3, 0.0), 1.44)
    assert art == "warning" and "Kritiker zu oft instabil" in text and "16 %" in text
    art, text = ev.verdict_vergleich(_kz(1.0, 1.01, 0.10), _kz(2.0, math.inf, 0.2), 1.44)          # 10 % ist noch erlaubt
    assert art == "success" and "REINFORCE ist in 20 %" in text


def test_vergleich_am_start():
    art, text = ev.verdict_vergleich(_kz(1.444, 1.444), _kz(1.44, 1.44), 1.444)
    assert art == "warning" and "Beide noch am Start" in text and "1,444" in text
    assert "Beide noch am Start" not in ev.verdict_vergleich(_kz(1.02, 1.02), _kz(1.44, 1.44), 1.444)[1]


def test_vergleich_vorn_etwas_gleich():
    start = 1.444
    assert "Kritiker vorn" in ev.verdict_vergleich(_kz(1.001, 1.005), _kz(1.02, 1.04), start)[1]
    assert "Kritiker vorn" in ev.verdict_vergleich(_kz(1.01, 1.02), _kz(1.02, 1.04), start)[1]         # genau halb
    assert "REINFORCE vorn" in ev.verdict_vergleich(_kz(1.02, 1.04), _kz(1.001, 1.005), start)[1]
    assert "Kritiker etwas besser" in ev.verdict_vergleich(_kz(1.01, 1.03), _kz(1.02, 1.04), start)[1]
    assert "REINFORCE etwas besser" in ev.verdict_vergleich(_kz(1.02, 1.04), _kz(1.01, 1.03), start)[1]
    assert "Kein großer Unterschied" in ev.verdict_vergleich(_kz(1.02, 1.04), _kz(1.02, 1.038), start)[1]
    assert "Kein sichtbarer Unterschied" in ev.verdict_vergleich(_kz(1.0, 1.0005), _kz(1.0, 1.0001), start)[1]


def test_wuerfeln():
    art, text = ev.verdict_wuerfeln(0.0, 4, 7, _kz(instabil=0.97, q90=math.inf))
    assert art == "error" and "4 der 7" in text and "97 %" in text
    assert ev.verdict_wuerfeln(0.1, 7, 7, _kz(1.0, math.inf, 0.19))[0] == "warning"
    art, text = ev.verdict_wuerfeln(0.3, 7, 7, _kz(1.0, 1.01, 0.03))
    assert art == "info" and "Gelegentlich instabil" in text and "0,30" in text
    art, text = ev.verdict_wuerfeln(1.0, 7, 7, _kz(1.01, 1.0201, 0.0))
    assert art == "info" and "nicht am Ziel" in text
    assert ev.verdict_wuerfeln(1.0, 7, 7, _kz(1.0, 1.02, 0.0))[0] == "success"          # Schwelle einschließlich


def test_schaetzen():
    def t(dk=0.0, kz=None, instabil=0.0):
        return dict(dK=dk, kz=kz, instabil=instabil)

    assert "Kein Unterschied" in ev.verdict_schaetzen(0.0, t(1e-6), t(1e-6))[1]
    assert "Ohne Störung noch nicht" in ev.verdict_schaetzen(0.0, t(0.1), t(1e-6))[1]
    assert "Auch LSTD wackelt" in ev.verdict_schaetzen(1.0, t(kz=_kz(), instabil=0.5), t(kz=_kz(), instabil=0.6))[1]
    art, text = ev.verdict_schaetzen(1.0, t(kz=_kz(1.0, 1.01)), t(kz=_kz(1.3, math.inf), instabil=0.4))
    assert art == "error" and "Die Regression kippt" in text and "40 %" in text
    art, text = ev.verdict_schaetzen(0.6, t(kz=_kz(1.0, 1.005)), t(kz=_kz(1.1, 1.05)))
    assert art == "warning" and "Leicht verzerrt" in text
    assert "Hier liegt die Regression näher" in ev.verdict_schaetzen(0.2, t(kz=_kz(1.0, 1.02)), t(kz=_kz(1.0, 1.001)))[1]
    assert "Kein großer Unterschied" in ev.verdict_schaetzen(0.2, t(kz=_kz(1.0, 1.001)), t(kz=_kz(1.0, 1.0015)))[1]


def test_form():
    assert "Form passt" in ev.verdict_form(_kz(1.0001, 1.0006), _kz(1.01, 1.03))[1]
    art, text = ev.verdict_form(_kz(1.03, 1.1), _kz(1.01, 1.05))
    assert art == "warning" and "Etwas schlechter" in text
    art, text = ev.verdict_form(_kz(6.0, 25.0), _kz(1.03, 1.4))
    assert art == "error" and "Kritiker unbrauchbar, REINFORCE kommt im Median an" in text and "q90 1,400" in text
    assert "Beide scheitern" in ev.verdict_form(_kz(6.0, 25.0), _kz(2.0, 6.0))[1]
    assert "REINFORCE deutlich besser, aber nicht am Ziel" in ev.verdict_form(_kz(6.0, 25.0), _kz(1.2, 1.8))[1]
    assert "Beide scheitern" in ev.verdict_form(_kz(6.0, 25.0), _kz(1.2, math.inf, 0.2))[1]
    assert "unbrauchbar" in ev.verdict_form(_kz(1.0, math.inf, 0.5), _kz(1.007, 1.04))[1]


def test_form_mit_gekappter_zielaktion():
    """Ein Urteil über „den Kritiker“ nur, wenn beide Fassungen in derselben Stufe liegen."""
    art, text = ev.verdict_form(_kz(6.0, 25.0), _kz(1.2, 1.8), _kz(1.4, math.inf, 0.28))
    assert art == "error" and "Kritiker unbrauchbar, REINFORCE deutlich besser" in text
    assert "Das gilt mit ungekappter und mit gekappter Zielaktion" in text and "Kritiker, Zielaktion gekappt: Median 1,400" in text
    art, text = ev.verdict_form(_kz(1.06, 1.4), _kz(1.02, 1.1), _kz(1.26, 1.4))
    assert art == "warning" and "Etwas schlechter" in text and "Kritiker, Zielaktion ungekappt: Median 1,060" in text
    art, text = ev.verdict_form(_kz(1.06, 1.4), _kz(1.02, 1.1), _kz(2.0, 5.0))
    assert art == "warning" and "Das Urteil hängt an der Zielaktion" in text and "unbrauchbar" not in text


def test_einzelne_instabile_laeufe_werden_genannt():
    """Kein Erfolgs- oder Ziel-Verdikt verschweigt instabile Läufe."""
    art, text = ev.verdict_form(_kz(1.001, 1.01, 0.06), _kz(1.01, 1.03))
    assert art == "warning" and "Einzelne Läufe des Kritikers sind instabil" in text and "6 %" in text
    for k, r in ((_kz(1.001, 1.005, 0.03), _kz(1.02, 1.04)), (_kz(1.0, 1.0005, 0.03), _kz(1.0, 1.0001))):
        assert "Instabil: Kritiker 3 %, REINFORCE 0 %" in ev.verdict_vergleich(k, r, 1.444)[1]
    art, text = ev.verdict_schaetzen(0.6, dict(dK=0.0, kz=_kz(1.0, 1.005), instabil=0.03), dict(dK=0.0, kz=_kz(1.1, 1.05), instabil=0.0))
    assert "Instabil: LSTD 3 %, Regression 0 %" in text
    art, text = ev.verdict_beispiel(500.0, 1.44, 2)
    assert art == "warning" and "Instabil" in text and "über 100" in text


def test_schwellen_und_beispiel():
    art, text = ev.verdict_schwellen([40, 60, 40], [8000, 10000, 12000], 1.02)
    assert art == "success" and "Kritiker 40 bis 60" in text and "REINFORCE 8 000 bis 12 000" in text and "2,0 %" in text
    assert ev.verdict_schwellen([60], [500], 1.10)[0] == "info"
    assert ev.verdict_schwellen([None], [500], 1.02)[0] == "warning"
    assert ev.schwelle_von_bis([None, None]) == "nie (bis 32 000)"
    assert ev.schwelle_von_bis([1000, None]) == "1 000 (in 1 von 2 Zufalls-Seeds nicht erreicht)"
    assert ev.verdict_beispiel(1.0, 1.44, 0)[0] == "info"
    assert ev.verdict_beispiel(math.inf, 1.44, 2)[0] == "warning"
    assert ev.verdict_beispiel(1.02, 1.44, 2)[0] == "success"
    assert "Besser als der Start" in ev.verdict_beispiel(1.2, 1.44, 2)[1]
    assert "Schlechter als der Start" in ev.verdict_beispiel(2.0, 1.44, 2)[1]
