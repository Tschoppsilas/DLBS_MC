# DLBS Mini-Challenge – Eishockey Object Detection

Detektion von Spielern, Torhütern, Schiedsrichtern und Toren auf Eishockeybildern
(Roboflow-Datensatz `hockey_without_puck`) mit Ultralytics YOLO26.

## Umgebung
Conda-Env `dlbs-mc` (Python 3.12, PyTorch mit CUDA 13.2, Ultralytics, JupyterLab).
Kernel in Jupyter/VS Code: **dlbs-mc**.

```powershell
conda create -n dlbs-mc python=3.12 -y
conda activate dlbs-mc
pip install -r requirements.txt
```

## Struktur
- `notebooks/abgabe.ipynb` – Haupt-Notebook (Einstiegspunkt), gliedert sich in Setup, Dateninspektion, Gruppen-Split, Baseline, Overfit, Regularize, Tune, Ergebnisse
- `src/` – wiederverwendbarer Code
- `data/` – Datensatz (nicht im Git, Download siehe `src/data_download.py`)
- `models/` – vortrainierte Gewichte (nicht im Git)
- `outputs/` – Trainingsläufe, Plots, Logs (nicht im Git)

## Trainingsläufe
- Das Notebook trainiert alle Konfigurationen mit 3 Seeds (42, 43, 44) und speichert sie in `outputs/runs/<lauf>_s<seed>/`. Fertige Läufe erkennt `trainiere` an der Datei `fertig.txt` und überspringt sie.
- Dauer: rund 30 Minuten pro Lauf (100 Epochen, RTX 4050 mit 6 GB), mit Augmentation rund 40 Minuten. Ein vollständiges "Restart & Run All" ohne vorhandene Läufe dauert mehrere Stunden.
- Hinweis zu Windows und Ultralytics: `PIN_MEMORY=False` und `workers=4` (im Setup gesetzt).
- Alle Läufe nutzen den von Ultralytics automatisch gewählten Optimizer (AdamW, `lr0 = 0.00125`), ausser die Lernratensuche in Kapitel 6.

## Abgabe
Notebook sauber durchlaufen lassen (Kernel → Restart & Run All), dann als HTML exportieren:
```powershell
jupyter nbconvert --to html notebooks/abgabe.ipynb
```
