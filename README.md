# Ein Kritiker liefert die Richtung – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-deterministischer-gradient-demo.streamlit.app/)**

Demo der Konzepte-Reihe zu stetigen Aktionen für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe fragt, was sich ändert, wenn die Aktion eine Zahl ist (etwa eine
Beschleunigung). Eine lineare Regel u = −Kx wird aus Schritten in der Umgebung gelernt und gegen die ausrechenbar beste Regel gemessen. Vorher kommt das Würfelverfahren REINFORCE, das die Richtung aus
gewürfelten Aktionen und den Kosten ganzer Episoden schätzt (`gauss-politik-demo`). Diese Demo fragt: **Kann ein Kritiker die Richtung liefern?**

## Warum dieses Problem

REINFORCE braucht am Wagen, gestartet bei 0,6-mal der besten Regel, 10 000 Schritte, bis 90 % seiner Läufe höchstens 2 % über dem Optimum liegen. Ein Kritiker, der die Kosten als Funktion von Zustand **und** Aktion schätzt, weiß mehr: Er sagt, in welche Richtung sich die
Aktion ändern muss. Die Idee steht hinter Verfahren wie DDPG; DDPG selbst braucht neuronale Netze, Zielnetze und Speicher und wird hier nicht gebaut.

## Modell

- **Strecken:** Wagen (Ort und Geschwindigkeit, Beschleunigung als Stellgröße, Störung 0,2), Doppelwagen (zwei Stellgrößen), skalar für die Handbeispiele und zwei Zeilen unter „Andere Strecken“. Alle linear mit
  quadratischen Kosten.
- **Regel:** u = −Kx, beim Lernen mit Würfeln der Streuung σ. Startregel 0,6-mal die beste Regel (stabil).
- **Maß:** J/J\* = mittlere Kosten je Schritt der gelernten Regel **ohne** Würfeln, geteilt durch die der besten Regel. Die Kosten während des Lernens sind nicht gezählt.
- **Zählregel:** Ein Lauf zählt als instabil (weggelaufen), wenn seine Regel instabil ist oder J/J\* über 100 liegt; er geht als unendlich in Median, q90 und Anteil ein. Mit Stellgrenze bleiben die simulierten
  Kosten eines weggelaufenen Laufs sonst endlich, aber riesig.
- **Kritiker:** quadratische Funktion Q(x,u) mit Matrix H, geschätzt mit LSTD aus allen bisherigen Übergängen. Ohne Stellgrenze ist die quadratische Form die wahre; das ist vorgegebenes Wissen.
- **Drei Schritte:** Sprung K ← H_uu⁻¹H_ux (Politikiteration), deterministischer Gradient 2(H_uu K − H_ux)Σ, natürlicher Schritt (H_uu K − H_ux). In manchen abgestimmten Einstellungen wird die Länge eines
  Gradientenschritts auf 0,2 gekappt.

## Methodik

REINFORCE und die drei Kritiker-Schritte laufen auf denselben Strecken, mit derselben Startregel und derselben Zahl von Schritten. Die Einstellungen der Verfahrensvergleiche (gleiche Schrittzahl, Schwellen,
Stellgrenze) sind auf dem Zufalls-Seed 500 mit 16 Läufen gewählt (zuerst höchstens 20 % instabil, dann kleinster Median, dann kleinstes q90) und auf dem Zufalls-Seed 1000 (Schwellen: 1000 bis 5000) mit 32
Läufen gemessen. „Ohne Würfeln“, „Regression gegen LSTD“ und die Kontrollen haben feste Einstellungen. q90 ist der Wert, unter dem 90 % der Läufe liegen. Zufall kommt nur aus SplitMix64. Die teuren
Zählungen liegen vorgerechnet in `dgr_daten.json` (`python tools/dgr_erzeugen.py`, Prüfen mit `--check`).

**Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch normierte, natürliche oder gekappte Schritte gehen über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

## Befunde (gemessen, keine Behauptungen)

### Wie viele Schritte bis zum Ziel?

Wagen, je 32 Läufe, fünf Zufalls-Seeds (1000 bis 5000). Gezählt ist die erste Schrittzahl des Messrasters, ab der q90 die Schwelle hält. Kritiker: Sprung mit σ = 1 und neuer Schätzung alle 20 Schritte.
REINFORCE: je Seed die beste der drei Einstellungen, die bei 1 000, 4 000 und 16 000 Schritten abgestimmt wurden (zugunsten von REINFORCE gerechnet).

| q90 höchstens über dem Optimum | Kritiker | REINFORCE |
|---|---|---|
| 2 % | 40 bis 60 Schritte | 10 000 Schritte |
| 10 % | 20 bis 40 Schritte | 1 000 bis 1 500 Schritte |

Bei 2 % braucht der Kritiker in jedem der fünf Zufalls-Seeds mindestens zehnmal weniger Schritte. Das gilt für diese Strecke, diese Startregel und diese Schwelle; das Raster misst zwischen 8 000 und 10 000
nichts.

### Gleiche Schrittzahl, 32 Läufe (Zufalls-Seed 1000, Median / q90 von J/J\*)

| Wagen | 64 | 256 | 1 000 | 4 000 | 16 000 |
|---|---|---|---|---|---|
| Kritiker, Sprung | 1,002 / 1,007 | 1,001 / 1,003 | 1,000 / 1,001 | 1,000 / 1,000 | 1,000 / 1,000 |
| REINFORCE | 1,444 / 1,444 | 1,171 / 1,284 | 1,022 / 1,097 | 1,006 / 1,034 | 1,003 / 1,007 |

Die Startregel hat J/J\* = 1,444. REINFORCE ändert seine Regel erst nach 80 Schritten (4 Episoden zu 20), steht bei 64 Schritten also noch beim Start.

| Doppelwagen | 64 | 256 | 1 000 | 4 000 | 16 000 |
|---|---|---|---|---|---|
| Kritiker, Sprung | 1,036 / 1,257 | 1,003 / 1,005 | 1,001 / 1,002 | 1,000 / 1,000 | 1,000 / 1,000 |
| REINFORCE | 1,444 / 1,444 | 1,330 / 1,445 | 1,143 / 1,248 | 1,046 / 1,069 | 1,017 / 1,044 |

Beim Doppelwagen sind bei 64 und 256 Schritten 3 % der Kritiker-Läufe instabil.

### Welcher Schritt?

- **Natürlicher Schritt:** am Wagen bei 64 Schritten Median 1,003, q90 1,014, kein Lauf instabil.
- **Deterministischer Gradient:** am Wagen sind bei 64 bis 1 000 Schritten 12 bis 16 % der Läufe instabil, obwohl der Median bei 1 000 Schritten 1,000 ist.
- **Kontrolle Gauß-Score** (gleiches Schätzverfahren und gleiche Einstellung, Richtung mit Streuung 0,3 gewürfelt statt abgeleitet): am Wagen 19 bis 25 % instabil bei 64 bis 1 000 Schritten, Median bei 64 Schritten 1,050 statt 1,022.
  Die Einstellung wurde für den deterministischen Gradienten gewählt, nicht für den Score. Auch mit dem Score liegt der Kritiker bei 256 Schritten im Median weit vor REINFORCE (Wagen, Median 1,003 gegen
  1,171), ist dort aber in 25 % der Läufe instabil. Der Vorsprung im Median hängt also nicht daran, dass die Richtung abgeleitet statt gewürfelt wird.
- **Ohne alte Daten** (nur die letzten 20 Schritte): der Sprung ist bei 4 000 Schritten in 50 % der Läufe instabil, mit allen Daten in keinem. Der Gradient (Takt 50) ist ohne alte Daten bei 4 000
  Schritten in keinem Lauf instabil (Median 1,001), mit allen Daten in 3 %.

### Ohne Würfeln

Wagen, Sprung, neue Schätzung alle 50 Schritte, 1 000 Schritte, 32 Läufe, Zufalls-Seed 1000. Der Rang zählt, wie viele der 7 Unbekannten (6 Einträge von H und die mittleren Kosten) sich aus dem ersten
Abschnitt trennen lassen.

| Streuung σ | Rang | instabile Läufe | q90 von J/J\* |
|---|---|---|---|
| 0,00 | 4 von 7 | fast alle | instabil |
| 0,03 | 7 von 7 | 38 % | instabil |
| 0,10 | 7 von 7 | 19 % | instabil |
| 0,30 | 7 von 7 | 3 % | 1,005 |
| 1,00 | 7 von 7 | 0 % | 1,001 |

Ohne Würfeln ist u eine Funktion von x, so verrauscht x auch ist. Solange dieselbe Regel läuft, sind die Merkmale dann linear abhängig. Die Schätzung ist dann nicht bestimmt; welche Läufe genau wegkippen, hängt am Rechner. Bei Streuung 1 klappt es; eine kleine Streuung reicht hier nicht.

### Regression gegen LSTD

Wagen, Sprung, neue Schätzung alle 50 Schritte, σ = 1, 500 Schritte, Zufalls-Seed 1000. Ohne Störung (s = 0) treffen beide Schätzungen die beste Regel bis auf Rundung.

| Störung s | LSTD: q90 | LSTD: instabil | Regression: q90 | Regression: instabil |
|---|---|---|---|---|
| 0,2 | 1,001 | 0 % | 1,009 | 0 % |
| 0,6 | 1,008 | 3 % | instabil | 22 % |
| 1,0 | 1,017 | 3 % | instabil | 84 % |

Bei kleiner Störung ist der Unterschied klein; erst bei starker Störung kippt die Regression. Auch LSTD ist dann in einzelnen Läufen instabil (Störung 1,0: über die fünf Zufalls-Seeds 0 bis 12 %).

### Wo die Form nicht passt

Mit einer Stellgrenze |u| ≤ u_max ist die quadratische Form nicht mehr die wahre. Einstellungen unter der Grenze auf dem Zufalls-Seed 500 gewählt, auf 1000 mit 32 Läufen gemessen. Verglichen wird mit
den simulierten Kosten der Gitterregel (dieselben Würfe): je Punkt eines Zustandsgitters eine Stellgröße innerhalb der Grenze, per Wertiteration berechnet, dazwischen interpoliert. Sie ist keine gekappte lineare Regel und nur näherungsweise optimal. Zelle: Median / q90 von J/J\*, dahinter der Anteil instabiler oder weggelaufener Läufe (Zählregel oben), wenn er nicht
null ist.

Der Kritiker bewertet als nächste Aktion −Kx′, nicht die gekappte, die wirklich angelegt würde. Die Gegenmessung (Spalte „gekappt“, gleiche Einstellung, nicht neu abgestimmt) kappt sie: Bei Grenze 0,3 liegt ihr
Median höher, bei 0,2 niedriger, dafür laufen dort mehr Läufe weg. Bei 0,2 ist der Kritiker in beiden Fassungen unbrauchbar (Median über 1,5 oder mehr als 10 % instabil).

| Fall | Schritte | Kritiker (ungekappt) | Kritiker (gekappt) | REINFORCE |
|---|---|---|---|---|
| keine Stellgrenze (Form passt) | 1 000 | 1,000 / 1,001 | – | 1,022 / 1,097 |
| keine Stellgrenze (Form passt) | 4 000 | 1,000 / 1,000 | – | 1,006 / 1,034 |
| keine Stellgrenze (Form passt) | 16 000 | 1,000 / 1,000 | – | 1,003 / 1,007 |
| Stellgrenze \|u\| ≤ 0,3 | 1 000 | 1,071 / 1,765, 6 % instabil | 1,217 / 20,8, 9 % instabil | 1,022 / 1,074 |
| Stellgrenze \|u\| ≤ 0,3 | 4 000 | 1,065 / 1,315 | 1,275 / 1,518 | 1,022 / 1,117 |
| Stellgrenze \|u\| ≤ 0,3 | 16 000 | 1,059 / 1,126 | 1,263 / 1,342 | 1,025 / 1,093 |
| Stellgrenze \|u\| ≤ 0,2 | 1 000 | 4,178 / 29,3, 6 % instabil | 2,711 / instabil, 28 % instabil | 1,107 / 1,961 |
| Stellgrenze \|u\| ≤ 0,2 | 4 000 | 7,936 / 28,9, 3 % instabil | 3,110 / instabil, 28 % instabil | 1,201 / 1,782 |
| Stellgrenze \|u\| ≤ 0,2 | 16 000 | 6,135 / 20,6 | 1,325 / instabil, 12 % instabil | 1,077 / 1,788 |
| Start mit K = 0 (instabil) | 1 000 | instabil / instabil, 53 % instabil | – | 1,131 / 1,319 |
| Start mit K = 0 (instabil) | 4 000 | instabil / instabil, 53 % instabil | – | 1,007 / 1,038 |
| Start mit K = 0 (instabil) | 16 000 | instabil / instabil, 50 % instabil | – | 1,004 / 1,008 |

Mit fester Einstellung hilft längeres Lernen REINFORCE unter der Grenze im Median nicht: Mit der bei 16 000 gewählten Einstellung hat es bei 64 000 Schritten bei Grenze 0,3 die Werte 1,084 / 1,224 (bei 16 000: 1,025 / 1,093),
bei Grenze 0,2 die Werte 1,112 / 1,622 (bei 16 000: 1,077 / 1,788). Bei Grenze 0,2 liegt auch REINFORCE weit vom Optimum (q90 zwischen 1,6 und 2,0).

### Andere Strecken, gleiche Einstellung

1 000 Schritte, jeweils die Einstellung der gleichen Streckenart (nicht neu abgestimmt), gleiche Startregel wie auf der Grundstrecke. Zelle wie oben.

| Strecke | Kritiker | REINFORCE |
|---|---|---|
| wagen, s = 0,8 | 1,003 / 1,009, 6 % instabil | 1,041 / 1,138 |
| wagen, s = 0,02 | 1,000 / 1,000 | 1,020 / 1,082 |
| wagen, r = 0,1 | 1,000 / 1,000 | 1,068 / 1,113 |
| wagen, r = 10,0 | 1,000 / 1,001 | 1,039 / 1,179 |
| skalar, s = 2,0 | 1,003 / instabil, 16 % instabil | 1,004 / 1,202 |
| skalar, a = 1,3 | 1,000 / 1,003, 3 % instabil | 1,028 / 1,314 |

Der Median des Kritikers liegt in allen sechs Fällen höchstens 0,3 % über dem Optimum, aber in drei Fällen sind Läufe instabil (3 %, 6 % und 16 %).

### Handbeispiel (skalar, a = b = q = r = 1)

- Für K = ½ ist P = 5/3 und H = [[8/3, 5/3], [5/3, 8/3]]. Der Sprung führt ½ → 5/8 → 89/144; die beste Regel ist 0,618.
- Der Gradient an K = ½ bei Störung ½ ist −2/9.
- Ohne Würfeln sind bei fester Regel x², xu und u² Vielfache von x²: Die Merkmale mit Konstante haben Rang 2 statt 4.
- Mit Störung ±½ (9 Punkte je mit beiden Vorzeichen) trifft LSTD H exakt, die Regression liefert K = 5/18 statt 5/8.

## Befunde und Korrekturen

Gegenüber früheren Vormessungen, neu gemessen mit dem Code der Demo:

- Die Schwelle 2 % erreicht der Kritiker in 40 bis 60 Schritten (fünf Zufalls-Seeds, neue Schätzung alle 20 Schritte). Eine frühere Messung nannte 30 Schritte bei Schätzung alle 10; das hielt nicht auf allen
  Zufalls-Seeds.
- Der Gauß-Score mit demselben Schätzverfahren ist am Wagen öfter instabil als der deterministische Gradient (Zahlen oben). Er nutzt dabei dessen Einstellung.
- Unter der Stellgrenze 0,3 liegt der Kritiker (ungekappt) im Median bei 1,06 bis 1,07, früher waren es 1,02 bis 1,03. Damals war die Einstellung am Messseed abgelesen worden; hier wird sie auf dem Zufalls-Seed 500
  gewählt und auf 1000 gemessen.
- REINFORCE liegt unter der Grenze 0,3 bei 1,02, früher waren es 1,00 (anderes Abstimmraster, anders gemessener Vergleichswert).
- Bei Grenze 0,2 liegt REINFORCE im Median nur bei 16 000 Schritten unter 1,10 (bei 1 000, 4 000 und 64 000 darüber) und bleibt im q90 weit vom Optimum.

## Ehrliche Grenzen

- Nur lineare Regel und quadratischer Kritiker auf linearen Strecken mit quadratischen Kosten; die Form passt ohne Stellgrenze exakt.
- Die Kosten während des Lernens sind nicht gezählt. Der Sprung probiert Regeln, die beim Lernen weit daneben liegen können.
- Ohne eine stabile Startregel ist der Sprung in vielen Läufen instabil.
- Unter der Stellgrenze hängt es an der bewerteten Zielaktion, wie der Kritiker scheitert (Abschnitt „Wo die Form nicht passt“). Die gekappte Fassung ist nicht neu abgestimmt.
- Ein gemessenes Raster: Die Schwellen sagen nur, ab welchem Punkt des Rasters sie gehalten werden.
- Neuronale Netze, Zielnetze, Speicher mit Minibatches, TD3 und SAC sind nicht gebaut.

## Tests

167 Tests (`pytest tests`).

- **Orakel:** Handbeispiele in Brüchen; Kritiker gegen eine eigene LSTD-Schätzung aus dem ganzen Datensatz und gegen die exakte Wertmatrix; ein Lernlauf gegen eine eigene Schleife; Gradient gegen den
  Differenzenquotienten; der erwartete Gauß-Score gegen den deterministischen Gradienten; die gekappte Fassung gegen den Kern (ohne wirksame Grenze) und gegen eine eigene Schätzung; Kosten gegen Simulation.
- **Verdikte, Presets, Layout, AppTest:** jeder Regler an seinen Grenzen, jedes Preset mit seinen Verdikten, Permalink, PDF.
- **Zahlen:** Die Messwerte dieser README werden nachgerechnet oder gegen `dgr_daten.json` geprüft. Die Angaben zu früheren Vormessungen (Abschnitt „Befunde und Korrekturen“) sind nicht getestet.
  `python tools/dgr_erzeugen.py --check` rechnet alle Teile neu.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `dgr_welt.py`, `dgr_verfahren.py`, `dgr_rng.py` | Strecken, Verfahren, SplitMix64 (wortgleich aus dem Messkern der Reihe) |
| `dgr_kritiker.py` | Kritiker-Schnitt, Rang, wahre Werte, Sprung mit gekappter Zielaktion (Gegenmessung), Lauf des wachsenden Beispiels |
| `dgr_gauss.py` | Kontrolle mit Gauß-Score |
| `dgr_messung.py` | Messungen der Experimente |
| `dgr_daten.json`, `tools/dgr_erzeugen.py` | vorgerechnete Zahlen mit Erzeuger |
| `dgr_constants.py`, `dgr_evaluation.py`, `dgr_presets.py`, `dgr_layout.py`, `dgr_visualization.py`, `dgr_pdf_export.py` | Regler, Verdikte, Presets, Kopf, Diagramme, PDF |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | Kern, Orakel, Verdikte, Presets, Layout, AppTest, Zahlen der README |

## Bewusst nicht enthalten

- Neuronale Netze, Zielnetze und Speicher mit Minibatches (DDPG).
- Zwei Kritiker und verzögertes Nachziehen (TD3) und Entropie (SAC).
- Modell schätzen und dann rechnen (`modell-dann-lqr-demo`), ein biegsamer Kritiker (`kritiker-ausnutzen-demo`).
- Kosten während des Lernens (Regret).

## Abgrenzung

- [`actor-critic-demo`](https://github.com/sebastian-hanisch/actor-critic-demo): Kritiker V, wenige Richtungen als Aktion, Basislinie.
- Die Reihe zur Regelung (`lqr-riccati-demo`): Modell bekannt und gerechnet; hier wird aus Schritten gelernt.
- `gauss-politik-demo`: REINFORCE mit Gauß-Regel.

## Quellen

Bradtke (1992), Reinforcement Learning Applied to Linear Quadratic Regulation, NeurIPS 5 (Volltext gelesen; System dort ohne Störung). Silver, Lever, Heess, Degris, Wierstra und Riedmiller (2014),
Deterministic Policy Gradient Algorithms, ICML (Haupttext gelesen).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12803
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
