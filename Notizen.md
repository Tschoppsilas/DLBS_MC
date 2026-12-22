# Notizen DLBS Mini-Challenge

Stand: 22.12.2026. Kapitel 0 bis 7 im Notebook sind gerechnet (Testset einmal ausgewertet, nichts mehr ändern), offen sind Diskussion 7.5 und der Report. Abgabe M4: **10.1.2027** (Sonntag), Ziel fertig bis Fr 8.1.

## Termine
- M2 Lernaustausch: **1.12.2026**. 10 Min Demo + 5 Min Q&A. Inhalt: Problemstellung und Anwendungsfall, Dateninspektion, Baseline bis zum Overfitting-Stadium.
- Zusätzlich strukturiertes Feedback an ein anderes Team: Stärken, Verbesserungspotenzial, Key Takeaway.
- Proposal (M1) ist abgegeben. Die übrigen Termine (M3, M4) stehen im Spaces-Kalender, noch nachsehen.

## Stand
- Env `dlbs-mc` (Python 3.12, PyTorch 2.15.0+cu132, Ultralytics 8.4.208), GPU RTX 4050 (6 GB) wird erkannt.
- `requirements.txt` ist ein `pip freeze`. Prüfen, dass die erste Zeile `--extra-index-url https://download.pytorch.org/whl/cu132` enthält.
- Haupt-Notebook `02_Code/notebooks/abgabe.ipynb` mit Kapiteln 0 Setup, 1 Dateninspektion, 2 Gruppen-Split, 3 Baseline (inkl. COCO-Referenz auf Valid), 4 Overfit, 5 Regularize, 6 Tune, 7 Ergebnisse. Kapitel 0 bis 5 sind fertig, 6 läuft, 7 ist Platzhalter.
- Baseline (yolo26n, ohne Augmentation, 100 Epochen, Seeds 42/43/44): mAP50-95 auf Valid 0.548 (Std 0.005), AP50 goal 0.929, goalie 0.788, player 0.913, referee 0.785. Bestes Modell (`best.pt`) wird nach Ultralytics-Fitness gewählt (0.1 mAP50 + 0.9 mAP50-95), nicht nach mAP50 allein. Valid-Loss steigt nach wenigen Epochen, Trainingsloss sinkt weiter (Overfitting).
- COCO-Referenz (Klasse `person`, Valid): AP50 0.482, mAP50-95 0.168. Test-Auswertung folgt in Kapitel 7.
- Ein-Batch-Overfit (16 Bilder, `weight_decay=0`, `nbs=16`, `warmup_epochs=0`, `patience=0`, 200 Epochen): Loss geht gegen null, mAP50 0.99 in allen 3 Seeds.
- Hilfsfunktionen `evaluiere` und `tabelle_ueber_seeds` im Setup, werden in den Kapiteln 5 bis 7 wiederverwendet.
- Split-Code ausgelagert nach `02_Code/src/splits.py` (`video_id`, `load_boxes`, `make_group_split`, `write_split_files`). Das Notebook ruft die Funktionen auf und zeigt Parameter und Kontrollen. Braucht nur `numpy`, `pandas` und `pyyaml`.
- Susannes Notebook (Split, Leakage, Duplikate, Embeddings) liegt in `02_Code/Susannes_Notebooks/` (nicht im Git).

## Ergebnisse Kapitel 5 (Valid, Mittel über 3 Seeds, 21.12.)
| | mAP50-95 | goal | goalie | player | referee |
|---|---|---|---|---|---|
| Baseline | 0.548 | 0.929 | 0.788 | 0.913 | 0.785 |
| Augmentation | 0.681 | 0.988 | 0.890 | 0.958 | 0.912 |
| Weight Decay (0.005) | 0.552 | 0.920 | 0.770 | 0.924 | 0.800 |
| Early Stopping (patience 20) | 0.548 | identisch zur Baseline | | | |
- Welch-Test gegen Baseline (mAP50-95, alpha = 0.05/3): Augmentation +0.133, p = 0.0003 (signifikant); Weight Decay +0.004, p = 0.27; Early Stopping 0.0, p = 1.0.
- Beste Epochen: Baseline 17/17/22, aug 87-90, wd 7-11, es 17/17/22 (Abbruch nach 37-42 Epochen).
- Mit Augmentation ist der Abstand Referee zu Player auf Valid nur 4.6 Pp (0.958 vs. 0.912), und Goalie (0.890) hat den tiefsten AP50. H1 und H2 gelten fürs Testset, die Hypothesen werden nicht angepasst. Bestätigt oder verworfen erst nach dem Test.
- Bilder (5.5/5.6, Seed 42): Augmentation findet in 39 von 188 Valid-Bildern mit Referee mehr Referee-Boxen als die Baseline, in 24 weniger, in 125 gleich viele. Gewinne vor allem bei am Bildrand angeschnittenen Referees, aber auch falsch positive Boxen. Kleine Referees in Spielergruppen bleiben schwierig.
- Wichtig: Mit `optimizer=auto` ignoriert Ultralytics `lr0` und nimmt AdamW mit lr 0.00125, momentum 0.9 (Log und `lr/pg0` in results.csv). Alle Läufe bis Kapitel 5 nutzen das. Im Report bei den Parametern erwähnt.

## Kapitel 6 Tune (Suche fertig, 22.12.)
- Random Search über `lr0`: 6 Werte log-uniform aus [1e-4, 1e-2] (`default_rng(SEED)`), je 1 Training mit Seed 42, Augmentation an, `optimizer="AdamW"`, `momentum=0.9`. Läufe in `outputs/runs/lr_<lr>_s42`, rund 30 bis 34 Min pro Lauf.
- Ergebnis (mAP50-95 Valid, Seed 42): 0.00015: 0.658; 0.00075: 0.677; 0.00125 (Referenz aug): 0.681; 0.00248: 0.676; 0.00353: 0.681; 0.00521: 0.679; 0.00894: 0.672 (Referee-AP50 0.871 statt 0.906).
- Plateau von 0.00075 bis 0.0052, nur die Extremwerte sind schlechter. 0.00353 und die Referenz sind auf drei Stellen gleich (0.681, aus results.csv 0.6809 vs. 0.6800); `idxmax` nimmt bei Gleichstand die Referenz. Keine Bestätigung mit Seeds 43/44, `aug` bleibt das getunte Modell (kein Gewinn durch Tuning).
- `trainiere(lauf, seeds=TRAIN_SEEDS, **kwargs)` überspringt Läufe mit `fertig.txt`.

## Ergebnisse Testset (Kapitel 7, 22.12., einmal ausgewertet)
| Test (Mittel ± Std, 3 Seeds) | mAP50-95 | goal | goalie | player | referee |
|---|---|---|---|---|---|
| Baseline | 0.397 ± 0.021 | 0.675 ± 0.057 | 0.541 ± 0.033 | 0.888 ± 0.005 | 0.664 ± 0.023 |
| Augmentation (Endmodell) | 0.526 ± 0.014 | 0.811 ± 0.054 | 0.716 ± 0.052 | 0.941 ± 0.003 | 0.843 ± 0.013 |
- Endmodell gegen Baseline (mAP50-95): +0.129, Welch p = 0.0016. COCO-Referenz auf Test (person): AP50 0.496, mAP50-95 0.170 (Valid: 0.482 / 0.168).
- **H1 bestätigt:** Lücke Player minus Referee beim Endmodell 9.8 Pp (Seeds 10.4 / 10.7 / 8.3), Baseline 22.4 Pp.
- **H2 verworfen:** In allen Seeds und bei beiden Modellen hat goalie den tiefsten AP50 (Endmodell 0.716), referee liegt darüber (0.843).
- Konfusionsmatrix Test (Endmodell Seed 42, normiert pro wahre Klasse): goal 0.77, goalie 0.65 (25 % als player), player 0.97, referee 0.78 (20 % als player); 71 % der falsch positiven Boxen sind player.
- Alle Klassen unter den Valid-Werten, am stärksten goal (0.988 auf 0.811) und goalie (0.890 auf 0.716). Valid = zwei Videos und für die Modellwahl benutzt, Test = viele kleine Quellen. Auf Valid war die Lücke Player/Referee mit 4.6 Pp kleiner als auf Test.

## Stichpunkte für die Diskussion (Report, 450 Wörter, erst nach dem Test schreiben)
- Baseline: Overfitting ab Epoche 17-22; Referee 31 % und Goalie 25 % werden als Player erkannt.
- Augmentation: +0.133 mAP50-95, grösster Gewinn bei Referee und Goalie; Abstand Referee/Player auf Valid geschrumpft.
- Weight Decay und Early Stopping ohne Effekt.
- Bildbeispiele: angeschnittene Referees am Rand besser, aber auch falsch positive; kleine Referees in Gruppen schwierig.
- Grenzen: 3 Seeds, Valid nur zwei Videos, Seed 42 für die Auswahl der Lernrate, Epochenzahl nicht getestet (beste Epoche 87-90 von 100), Test aus vielen kleinen Gruppen, ein Spiel macht 53 % des Trainings aus.
- Tuning: Lernrate im Bereich 0.00075 bis 0.0052 ohne Einfluss, Standardwert von Ultralytics bereits gut; kein Gewinn durch Tuning.
- Offen bis nach dem Test: H1, H2.

## Entscheidungen zum Split (Kapitel 2)
- Mitgelieferter Roboflow-Split wird nicht verwendet: 14 von 23 Gruppen liegen in mehreren Splits, 68 % der Bilder betroffen.
- Beim Ansehen von Beispielbildern: Die sechs Clips `VAN_NJD_HI_v2-<Zeitstempel>` zeigen alle dasselbe Spiel (Vancouver gegen New Jersey, gleiche Halle, Trikots, Spielstandanzeige). Deshalb sind sie **eine Gruppe** (599 Bilder, 36 %) und kommen komplett ins Training.
- Übrige Gruppen: Zufallssuche (20'000 Mischungen, `numpy`, fester Seed) in `make_group_split`: Gruppen der Reihe nach zu Test, dann Valid, bis je etwa 15 % der Bilder. Bewertet nur nach Grösse und Klassenanteilen (Boxen), keine Gruppe über 50 % des Testsets. `StratifiedGroupKFold` wurde verworfen: Bei gleichem Seed kam auf Silas' Laptop (1290 / 179 / 183, Test zu 89 % ein Video) ein anderer Split als in meiner Umgebung (1158 / 249 / 245) heraus, die scikit-learn-Version ändert das Ergebnis. Ausserdem braucht es ein Label pro Bild.
- Ergebnis in meiner Umgebung (Seed 42): Train 1153, Valid 249, Test 250. Nach dem Neulauf auf dem Laptop prüfen (sollte identisch sein, da nur numpy).
- Test enthält viele kleine Gruppen, darunter `png_unbenannt` (120 Bilder, Herkunft unbekannt, knapp die Hälfte des Tests), Valid zwei Videos (138 und 111 Bilder). Bei den offenen Punkten besprechen.
- Klassenanteile (goal/goalie/player/referee) Valid: 6.3 / 6.9 / 76.5 / 10.4, Test: 5.8 / 6.0 / 78.7 / 9.4.
- Split wird als `train.txt`, `val.txt`, `test.txt` und `data.yaml` in `02_Code/outputs/splits/` gespeichert.

## Offene Punkte (nächstes Mal diskutieren)
1. **Gruppendefinition geprüft (24.11.).** Je ein Bild aus `-10-10-01_12_2024`, `-16-16-01_12_2024`, `-13-13-30_11_2024`, `InShot_20250113` und `InShot_20250114` angesehen: verschiedene Hallen und Mannschaften, also getrennte Spiele. Der Split bleibt unverändert. Gemeinsam sind Sendergrafiken und Wasserzeichen ("PRO VIDEO"), als Einschränkung im Bericht erwähnen. Es wurde nur ein Bild pro Gruppe angesehen.
2. **Zusammensetzung von Valid und Test (Stand 24.11., Seed 42, auf dem Laptop bestätigt: 1153 / 249 / 250).** Test = 11 kleine Gruppen aus vielen verschiedenen Spielen und Hallen (NHL-/NCAA-Sendungen, Hallenaufnahmen, `png_unbenannt` mit 120 Bildern, die nach SPBHL.ru-Sendergrafik aus mehreren Spielen stammen). Das ist breit, aber anders als die Videoclips im Training. Valid = nur zwei Videos (138 und 111 Bilder). Da Valid für Regularisierung und Tuning zur Modellwahl dient, ist es mit zwei Spielen eine schmale Basis. Diskutieren: reicht das, oder soll Valid breiter werden (z. B. Seed ändern oder Bedingung \"keine Gruppe über 50 %\" auch für Valid)?
3. **Das eine Spiel macht 53 % des Trainings aus.** Auswirkung auf die Generalisierung? Eventuell in der Diskussion erwähnen.
4. **Proposal vs. Umsetzung.** Im Proposal steht "gruppiert nach Quellvideo (Dateinamenpräfix)". Jetzt wird nach Spiel gruppiert. Im Bericht erwähnen, ob das Proposal angepasst oder nur erklärt werden muss.
5. **Seed-Auswahl** (300 Kandidaten, nur nach Splitqualität) im Bericht kurz begründen. Alternative zum Label "seltenste Klasse" besprechen.
6. **COCO-Referenz (erledigt auf Valid, 24.11.):** Auf Valid gebaut (Labelkopie mit `person`, ohne `goal`). Die Auswertung auf dem Test-Set folgt in Kapitel 7 mit derselben Funktion (`baue_person_split` für den Testsplit).
7. **Optional aus Susannes Notebook:** pHash-Duplikatsuche und DINOv2-Embeddings (UMAP) zur Dateninspektion. Nur bei genug Zeit.
8. **Aufwand abschätzen:** Zeit pro Epoche mit einem kurzen Probelauf messen, dann Läufe planen (3 Seeds pro Konfiguration, max. 100 Epochen).

## Nächste Schritte
1. Kapitel 6 abschliessen: Diskussion Tune eintragen (6.5), Ausgaben von 6.2 und 6.3 leeren.
2. Kapitel 7: Endmodelle einmal auf dem Testset auswerten (inkl. COCO-Referenz auf Test mit `baue_person_split`), H1 und H2 prüfen, Konfusionsmatrix.
3. Im Proposal nachsehen, ob für Kapitel 4 ein zweites Modell (Bonus, z. B. `yolo26s`) versprochen wurde (optional).
4. Report: Problem, Daten, Methoden stehen als Entwurf, Ergebnisse (Baseline und Regularisierung) stehen, offen: Tuning und Test in Ergebnisse, Diskussion (450), Reflexion mit Selbstbewertung (150, je Rubrik-Kategorie), Literaturverzeichnis, Workflow-Abbildung (`workflow.tex`, Boxen 6/7 aktualisiert).
5. Zeitplan: ab 23.12. nur halbe Tage, 24.-26.12. und 30.12.-1.1. frei. Suche läuft ab 21.12.; Kapitel 7 und Report 2.-6.1.; Aufräumen, Restart & Run All, HTML-Export, README 7.-8.1.; Reserve 9.-10.1.

## Aufräumen
- Leeren Ordner `02_Code/archive` von Hand löschen (wurde versehentlich angelegt).
- Vor dem Export Ausgaben der Trainingszellen (Baseline, 5.1 bis 5.3, 6.1) und der Auswertung 5.4 leeren, `import random` steht in Zelle 2.
- Vor der Abgabe: lange Trainingsausgabe (Baseline-Zelle) verstecken oder leeren, kein auskommentierter Code, Notebook mit "Restart & Run All" prüfen, HTML exportieren (`jupyter nbconvert --to html notebooks/abgabe.ipynb`), README aktuell halten, Zugriff für den Dozenten im Repository (GitHub `susuter` bzw. GitLab `susanne.suter@fhnw.ch`).

## Quellen
- [Kar19] Karpathy, A Recipe for Training Neural Networks, 2019.
- [Lon23] Lones, How to avoid machine learning pitfalls, arXiv:2108.02497.

## Laufzeiten und Technik (24.11.)
- Baseline: 3 Seeds mit je 100 Epochen liefen in rund 2.5 Stunden durch. Ein-Batch-Test: 3 Seeds à 200 Epochen in wenigen Minuten.
- Absturz beim Probelauf: `CUDA error: resource already mapped` im Pin-Memory-Thread (Speicherproblem). Behoben mit `workers=4` und `PIN_MEMORY=False` (vor dem Import von ultralytics setzen).
- Warnung "Slow image access": Daten liegen in OneDrive. Bei Bedarf Daten lokal ablegen oder `cache="ram"` testen.
- Ultralytics speicherte früher in den alten Ordner `06_Semester\KIP\runs\...`, weil ein relativer `project`-Pfad an die Einstellung `runs_dir` angehängt wird. Fix: absoluter Pfad. Den falsch angelegten Ordner `KIP\runs\outputs\runs\probe` kann man von Hand löschen.
