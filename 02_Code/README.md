# DLBS Mini-Challenge – Eishockey Object Detection

Detektion von Spielern (`player`), Torhütern (`goalie`), Schiedsrichtern (`referee`) und Toren (`goal`) auf Eishockeybildern (Roboflow-Datensatz `hockey_without_puck`) mit Ultralytics YOLO26 (`yolo26n`).

**Hypothesen:** H1: Der AP50 von `referee` liegt auf Test mindestens 5 Prozentpunkte unter dem von `player` (bestätigt). H2: `referee` hat den tiefsten AP50 der vier Klassen (verworfen, `goalie` ist am schwächsten).

**Hauptdatei:** `02_Code/notebooks/abgabe.ipynb` (HTML-Export: `02_Code/notebooks/abgabe.html`). Es gliedert sich in Setup, Dateninspektion, Gruppen-Split, Baseline, Overfit, Regularize, Tune sowie Ergebnisse und Hypothesenprüfung.

## Umgebung
Conda-Env `dlbs-mc` (Python 3.12, PyTorch mit CUDA, Ultralytics, JupyterLab). Kernel in Jupyter/VS Code: **dlbs-mc**.

```powershell
conda create -n dlbs-mc python=3.12 -y
conda activate dlbs-mc
pip install -r 02_Code/requirements.txt
```

## Daten
Der Datensatz wird mit `02_Code/src/data_download.py` von Roboflow geladen. Dafür braucht es eine Datei `02_Code/.env` mit dem Eintrag `ROBOFLOW_API_KEY=<Key>`. Die Datei ist nicht im Git. Daten, Modelle und Trainingsläufe liegen nicht im Repository.

## Struktur
- `02_Code/notebooks/abgabe.ipynb`: Haupt-Notebook (Einstiegspunkt)
- `02_Code/src/`: wiederverwendbarer Code (`splits.py` für den Gruppen-Split, `data_download.py`)
- `02_Code/data/`: Datensatz (nicht im Git)
- `02_Code/models/`: vortrainierte Gewichte (nicht im Git)
- `02_Code/outputs/`: Splits, Trainingsläufe, Plots (nicht im Git)

## Trainingsläufe
- Das Notebook trainiert alle Konfigurationen mit 3 Seeds (42, 43, 44) und speichert sie in `outputs/runs/<lauf>_s<seed>/`. Fertige Läufe erkennt `trainiere` an der Datei `fertig.txt` und überspringt sie.
- Ein Lauf dauert rund 30 Minuten (100 Epochen, RTX 4050 mit 6 GB), mit Augmentation rund 40 Minuten. Ein vollständiger Durchlauf ohne vorhandene Läufe dauert grob 10 Stunden, mit vorhandenen Läufen nur die Auswertung (10 bis 15 Minuten).
- Windows und Ultralytics: `PIN_MEMORY=False` und `workers=4` (im Setup gesetzt).
- Alle Läufe nutzen den von Ultralytics automatisch gewählten Optimizer (AdamW, `lr0 = 0.00125`), ausser die Lernratensuche in Kapitel 6.
- Die Ausgaben von Ultralytics sind im Notebook ausgeschaltet. Mit `VERBOSE = True` im Setup erscheinen sie wieder.

## Ergebnis in Kürze
Das Endmodell (Standard-Augmentation) erreicht auf dem Testset einen mAP50-95 von 0.526 (Baseline 0.397), Mittel über 3 Seeds. Die Lernratensuche brachte keinen Gewinn.

## Abgabe
Notebook sauber durchlaufen lassen (Kernel → Restart & Run All), dann als HTML exportieren:
```powershell
cd 02_Code
jupyter nbconvert --to html notebooks/abgabe.ipynb
```