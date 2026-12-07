# Handoff-Zusammenfassung — Agentic AutoML (Case 3, Stand 2026-12-06)

> Diese Datei fasst den kompletten Projekt-, Branch-, Benchmark- und Architekturstand zusammen, damit in einem neuen Chat ohne Vorwissen direkt weitergearbeitet werden kann.

---

## 1. Repository, Branches & Harte Regeln

- **Workspace:** `c:\Users\juliu\Projects\Case-3-hackathon-dataset-automl-retail-1`
- **Aktiver lokaler Branch:** `WorkJulius`
- **Harte Regeln:**
  - **Niemals auf `main` pushen** oder `main` verändern.
  - Keine Rohdaten (`data/`), Secrets (`.env`), Runs (`runs/`), Outputs (`output*/`) oder `*.joblib` committen.
  - **Data Residency:** Rohe Datenzeilen verlassen niemals die lokale Python-Umgebung; LLMs erhalten nur aggregierte Statistiken, Spaltennamen, Metriken und optional das Data Dictionary.
  - **Kein datensatzspezifischer Code** in `orchestrator/`, `automl/` oder `automl_runtime/` (volle Reusability für beliebige binäre & Multiclass-CSVs).
  - **Nur ein schwerer Lauf gleichzeitig** und Threads sauber begrenzen (`OMP_NUM_THREADS=4` / `pick_threads`), da OpenMP-Oversubscription auf 16 logischen Kernen bis zu ~19× langsamer ist.

### Eingezogene Remote-Branches (bereits lokal gefetcht)
- `origin/main` (`8c47e2e`): Finaler Hackathon-Stand + deutsches Pitch-Deck (`deck_de.html`).
- `origin/claude/dazzling-johnson-yee0js` (`b6b3ad4`): 2-Agenten-Pipeline (`automl/`), Streamlit-Demo-UI (`ui/app.py`), unveränderte `main`-Kopien unter `engines/main_branch_latest/`.
- `origin/claude/accuracy-toward-999` (`2b22e9d`): Fehleranalyse & 3 Versuche Richtung 99,9 % Accuracy → nach `docs/accuracy_push_999.md`, `experiments/toward_999/`, `recipes/` gezogen.
- `origin/claude/eager-shannon-7togp5` (`8e2d199`): Tiefgehende Architektur- und Verifikationsstudie → nach `reports/` und `research_notes/Local tabular AutoML architecture/` gezogen.

---

## 2. Aufgabenstellung & Ziel-Constraints

- **Ziel:** Lokales, wiederverwendbares **Multi-Agenten-AutoML-System** (`python -m orchestrator.main ...`), das aus beliebigen tabellarischen CSVs (binär & Multiclass) vollautomatisch ein getestetes, lokal deploybares ML-Projekt (`model.joblib`, `predict.py`, `requirements.txt`, `metrics.json`, `model_card.md`, `pytest`-Suite) erzeugt.
- **Haupt-Case-Datensatz:** *Retail Replenishment Contact Routing*
  - `data/train.csv`: `64.053` Zeilen × 39 Spalten (`row_id`, 37 Features, Zielspalte `contact` mit **16 Klassen**, `CONTACT_09` = 42.767 Zeilen / 66,8 % bis `CONTACT_12` = 29 Zeilen / 0,05 %).
  - `data/test_features.csv`: `15.944` Zeilen (ohne Labels).
  - Besonderheiten: `7.854` exakte Feature-Duplikate (nur 2 konfliktbehaftete Gruppen), 8 ISO-Datums-Spalten inkl. `2099-12-31` Evergreen-Sentinel (~9,9 %), aussagekräftige Missingness (`safety_stock_qty` 99,3 % null), 3 Near-Constant-Spalten.
- **Weitere Test-Datensätze (Reusability):** OpenML Adult (binär), OpenML Car (4 Klassen), synthetischer 3k-Gauntlet (`engines/main_branch_latest/tests/data/gauntlet.csv` mit fehlenden Labels, Duplikaten, High-Card-Kategorien, 3-Zeilen-Klasse und gepflanztem Post-Outcome-Leak `refund_issued_date`).
- **Ziel-Budgets & Aktueller Fokus:**
  - Demo-Modus `≤ 60 s`, Full-Modus `≤ 8 min` auf 16-Core-CPU, Inferenz `< 1 s` pro 1.000 Zeilen (`€0` LLM-Kosten zur Inferenzzeit).
  - **Aktuelle Priorität:** Wir brauchen **keine höhere Accuracy mehr** (ist am Daten-Limit), sondern **mehr Geschwindigkeit, weniger CPU-Kosten und höhere Effizienz**, ohne Accuracy zu verlieren.

---

## 3. Code-Landkarte im Workspace

| Pfad | Inhalt |
| :--- | :--- |
| `orchestrator/` | 4-Agenten-CLI im Root (`main.py`, `agents.py`, `schemas.py` mit Pydantic v2, `llm.py` mit Data-Residency-Guard, `cost.py`, `tools/*`, `templates/*` mit 7 Inferenz-Contract-Tests). |
| `automl_runtime/` | Isolierte Runtime für `model.joblib` (`preprocessing.py`, `postprocessing.py`, `prediction.py` + `features.py`/`model.py` von `automl`). Geprüft durch `tests/test_runtime_isolation.py`. |
| `automl/` & `ui/app.py` | Zweite Engine (`dazzling-johnson`) inkl. Streamlit-Vergleichs-UI. |
| `engines/main_branch_latest/` | Unveränderte Vergleichskopie von `main` inkl. `docs/solo_timings.md`, `docs/experiments_toward_097.md`, `docs/results_for_pitch.md`. |
| `reports/Local tabular AutoML architecture.md` | Haupt-Architekturbericht aus `claude/eager-shannon-7togp5` (+ 8 Detail-Notizen in `research_notes/Local tabular AutoML architecture/`). |
| `docs/accuracy_push_999.md` | Fehleranalyse & Beweis der Accuracy-Obergrenze aus `claude/accuracy-toward-999`. |
| `automl_tabular_architecture_biased.md` | Vorheriger repo-basierter Architektur-Report. |

---

## 4. Gesicherte Messwerte & Erkenntnisse (Nicht neu erfinden!)

### A) Qualität & Realistische Obergrenze (`accuracy_push_999.md` + `experiments_toward_097.md`)
- **Default-Baseline (`--no-llm`, Blend LightGBM-400 + HistGB-300, 5-Fold Duplicate-Grouped CV):**
  - **210 Fehler** auf 64.053 Zeilen → **99,672 % Accuracy**, **0.9645 Macro-F1** (± 0.013 Fold-SD), **0.9612 Balanced Accuracy** (vs. DecisionTree `0.912`, Dummy `0.050`).
- **Warum 99,9 % Accuracy nicht erreichbar ist:**
  - **63 Fehler** sind prinzipiell unlernbar (Label-Rauschen / gegensätzliche Zwillinge).
  - **75 Fehler** haben kein vergleichbares `(distributor_id, assortment_wave_id)`-Paar im Training.
  - Realistisches Maximum: ~170–180 Fehler (`~99,72 %`).
- **Was getestet wurde und NICHT geholfen hat:**
  - Zusätzliche abgeleitete Features (`retail_a.json`: 233 Fehler, `retail_b.json`: 223 Fehler) → schlechter als die plain Fallback-Features.
  - `blend3` (LightGBM×3 + HistGB + XGBoost×3): Macro-F1 `0.9686` (+0.004, 4/5 Folds), aber **217 Fehler (+7)**, **2,2× langsamer** (`778 s` statt `355 s`) und neue Abhängigkeit `xgboost` → verworfen.
  - Early Stopping (`0.927`), Optuna-Tuning (`0.9608`), freies Per-Class-Probability-Scaling (`0.9607`) → kein Gewinn oder schlechter.
- **Erwarteter Hidden-Test-Score (`test_features.csv`):**
  - Nur **26,6 %** der Testzeilen teilen den 4-Spalten-SKU-Wave-Key mit `train.csv` (vs. **65,3 %** in der Duplicate-Grouped-CV).
  - Umgewichtet auf den Test-Mix: **`~99,3–99,4 %` Accuracy** und **`~0.93–0.943` Macro-F1** (Best Guess: `~0.93–0.94`).

### B) Geschwindigkeit, CPU-Kosten & Effizienz (`solo_timings.md` + Freund-Tests)
- **Full Blend (`LightGBM-400 + HistGB-300`):** `~202 s` Wall-Time, `~1.624 CPU-s` (`€0,018` Compute @ €0,04/vCPU-h + `€0,0015` LLM = **~2 Cent/Lauf**).
- **Kosten-Verteilung:** **87 % der Laufzeit** stecken im Training (`CV` 145 s + `Refit` 29 s), davon verbraucht **`HistGB-300` ~70–75 % der CPU** für nur `+0.004` Macro-F1.
- **Verifizierter Effizienz-Sweet-Spot (vom Team/Freund getestet):**
  - **Nur LightGBM auf 300 (bzw. 100) Bäumen** statt Blend spart massiv Zeit und CPU, ohne zu viel Accuracy einzubüßen.
  - **Alle anderen getesteten Speed-Tricks** (Mehrheitsklassen-Downsampling, aggressives Binning, Feature-Kürzen etc.) **ziehen die Accuracy spürbar runter** und sollten nicht verwendet werden.
- **OpenMP-Schutz:** `OMP_NUM_THREADS=4` / `threadpoolctl` verhindert den ~19× Spinlock-Einbruch bei Hintergrundlast auf 16-Core-CPUs.

### C) Architektur-Prinzipien aus `claude/eager-shannon-7togp5`
- **Leitprinzip:** *„Python decides, agents propose, gates promote.“*
- **Statistisch saubere Promotion (`G0–G5`):** Bei `~0.013` Fold-SD liegt die Rauschgrenze bei `δ = max(0.01, t_0.95 · s_d · √(1/n + 1/(k−1)))` (corrected resampled t-test + ROPE `±1 %`), plus **gruppen-resampeltes BBC-CV** gegen Model-Selection-Bias und **Wilson-Intervalle** für seltene Klassen.
- **Decision Layer (optional/prüfbar):** `argmax_k(log p_k(x) + b_k)` mit Saerens-Prior-Korrektur (`b_k = -log w_k`) + 1-Parameter-Skala `α ∈ [0,1]` + Temperature Scaling, strikt off-fold cross-fitted.
- **Modelle & Lizenzen:** `TabPFN 2.5/2.6/3/3.5` sind für kommerzielle/produktive Nutzung ausgeschlossen; `TabPFN v2` endet bei 10k Zeilen / 10 Klassen; `TabICLv2` (`BSD-3`) ist nur ein zeitbegrenztes Nebenexperiment (`N ≤ 5k`). Produktiver CPU-Kern bleibt GBDT (`LightGBM`, optional `CatBoost 1.2.10` Apache-2.0).
- **Agenten-Rolle:** Data Dictionary bewegte den Case-Score nur um `+0.0003` bei `+56 %` Tokens. Wert der Agenten ist **semantisch & erklärend** (Leakage, Datentypen, Model Card):
  - Leakage-Ausschluss nur bei **Bestätigung** (Dictionary-Timing *oder* statistisches Timing-Signal + LLM).
  - `Modeler` maximal zur Budget-Reihenfolge; `Evaluator`-Refinement nur übernehmen, wenn es das Incumbent-Gate `G4` (`Δ > δ`) schlägt; `Packager`-Text gegen Fakten-Tabelle auf erfundene Zahlen prüfen.
- **Packaging & Sicherheit:** `skops` hat eine bekannte Audit-Bypass-Lücke (`OSV PYSEC-2026-1926`) → bei `joblib` in einer hash-gepinnten Umgebung (`uv pip compile --generate-hashes`) + SHA-256-`metadata.json` + Unseen-Category-Drift-Ausgabe bleiben.

---

## 5. Wichtige CLI-Befehle

```powershell
# Deterministischer Lauf (ohne API-Key)
.\.venv\Scripts\python.exe -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --docs docs/data_dictionary.md --mode full --no-llm

# Schneller Single-LightGBM-Lauf
.\.venv\Scripts\python.exe -m orchestrator.main --data data/train.csv --target contact --test data/test_features.csv --mode full --force-model lgbm --no-llm

# Demo-Lauf (Collapse-Recovery)
.\.venv\Scripts\python.exe -m orchestrator.main --data data/train.csv --target contact --mode demo --force-model lgbm_default --no-llm

# Tests
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 6. Mögliche nächste Schritte im neuen Chat

1. **Effizienz-Profil festziehen:** Default oder `--fast`-Profil auf reines **LightGBM (100–300 Bäume, ohne HistGB)** umstellen und Wall-Time / CPU-Sekunden / Macro-F1 sauber gegen den Blend abwägen.
2. **Gate & Messung aus `eager-shannon-7togp5` übernehmen (Phase 0–2):** Rausch-Schwelle `δ` (`G0–G5`), bestätigte Leakage-Regel (2 Signale), SHA-256-`metadata.json` und Unseen-Rate-Logging in `predict.py`.
3. **Branch aufräumen / committen:** Nur auf `WorkJulius` committen (niemals auf `main`), vorher `python -m pytest -q` und Secret-/Daten-Check fahren.
