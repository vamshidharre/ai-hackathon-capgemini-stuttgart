# /goal – Agentic AutoML bauen (für Claude Opus 5.5, Effort high)

> Diesen Text komplett als `/goal` übergeben. Er ist eigenständig: Alles Nötige steht hier oder in den genannten Dateien.

---

## Ziel

Baue im Repo `ai-hackathon-capgemini-stuttgart` auf dem Branch **`claude/dazzling-johnson-yee0js`** das System „Agentic AutoML“ fertig, so dass dieser eine Befehl auf einer frischen Maschine funktioniert:

```bash
python -m automl run --train data/data/train.csv --test data/data/test_features.csv --target contact --budget 600
```

Der Befehl soll aus **jeder** Tabelle mit Zielspalte selbstständig ein validiertes, lokal lauffähiges ML-Projekt machen: Daten profilieren → (LLM-)Strategie → Training mit fairer CV → (LLM-)Review → Projekt generieren (Modell, `predict.py`, `metrics.json`, `model_card.md`, 18 pytest-Tests, `submission.csv`) – mit Laufprotokoll, Kosten- und Laufzeit-Erfassung.

**Fertig ist es erst, wenn alle Abnahmen unter „Definition of Done“ grün sind und alles auf dem Branch gepusht ist.**

## Verbindliche Quellen (zuerst lesen)

1. `IMPLEMENTATION_PLAN.md` – **der verbindliche Plan (v3)**: Entscheidungen (§2), Datenverträge (§3), Modul-Specs (§4), ML-Rezept (§5), Agenten (§6), generiertes Projekt (§7), Testbett (§8), **Tickets T00–T22 mit Abnahme-Befehlen (§9)**, Risiken (§11).
2. `prototypes/` – getestete Prototypen, die zusammengesetzt werden (im Plan als `$W` bezeichnet, also `W=prototypes`):
   - `prototypes/engineering/skeleton/` – Paket-Gerüst `automl/` (CLI, Orchestrator, Budget, Logging), 12 Tests, Makefile, `pyproject.toml`
   - `prototypes/packaging/src/automl_runtime/` – Laufzeit-Klassen (werden ins generierte Projekt kopiert); `prototypes/packaging/src/automl/packager.py` + `templates/project/*`; `prototypes/packaging/src/benchmarks/` (Messy-Generator, Testbett); `prototypes/packaging/scripts/validate_submission.py`; `prototypes/packaging/tests/test_runtime_isolation.py`
   - `prototypes/agents/proto/` – LLM-Schicht (`llm.py`, `agents.py`, Schemas, `policy.py`) + Mock-Testsuite `test_agents_mock.py`
   - `prototypes/modeling/`, `prototypes/validation/` – Experimente (Referenz für Presets P1/P2, Split-Signatur-Erkennung)
3. `PLAN.md` – Ziele und Bewertungskriterien (30 % Qualität, 25 % Wiederverwendbarkeit, 20 % Zuverlässigkeit/Laufzeit, 15 % Kosten, 10 % Pitch).

## Harte Regeln

- **Nur auf `claude/dazzling-johnson-yee0js` arbeiten.** Niemals nach `main` pushen, `main` mergen oder Code von `main` übernehmen. Commit nach jedem grünen Ticket (Nachricht: `T0x: <was>`), danach `git push -u origin claude/dazzling-johnson-yee0js`.
- **Keine Daten, Keys, Modelle oder Laufartefakte committen.** `data`, `runs/`, `output/`, `.env`, `*.joblib` bleiben ignoriert. Vor jedem Push: `git ls-files | grep -E '^(data|runs|output)/|\.env$|\.joblib$'` muss leer sein.
- **Keine Spaltennamen oder Datensatz-Sonderfälle im Code** (Reusability). Alles wird aus Profil und Daten abgeleitet.
- **Generiertes Projekt darf nur `automl_runtime` importieren**, nie `automl.*` (sonst lässt sich `model.joblib` woanders nicht laden).
- **Nur ein Case-Lauf gleichzeitig**, Threads = freie Kerne (`pick_threads`). Überbelegung macht LightGBM ~19× langsamer (gemessen).
- **LLM ist optional.** Jeder Lauf muss mit `--no-llm`, ohne API-Key und mit kaputter LLM-Antwort durchlaufen (Retry 1×, dann deterministische Policy). Für Tests `LLM_PROVIDER=mock`.
- LLM-Aufrufe (Anthropic): Standardmodell `claude-haiku-5-5`, `output_config.effort="low"`, **kein** `temperature`/`top_p`, max. 3 Calls und 15k Tokens pro Lauf; Provider/Modell/Key aus `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `ANTHROPIC_API_KEY`). `.env.example` committen, `.env` nie.
- Frag nicht nach, wenn du eine vernünftige Entscheidung selbst treffen kannst. Halte Entscheidungen, die vom Plan abweichen, in `DECISIONS.md` fest (1 Zeile + Grund). Nur stoppen und fragen, wenn du wirklich blockiert bist (z. B. Daten fehlen).

## Umgebung einrichten (zuerst, Teil von T00/T01)

- **Python:** Wenn `/tmp/claude-0/s/740109407822/scratchpad/venv/bin/python` existiert (Cloud-Sitzung), nimm es als `PY`. Sonst: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` und `PY=.venv/bin/python`. Python 3.11–3.13 muss gehen (pandas 2 und 3).
- **Daten:** Der Plan erwartet `data/` = Wurzel des Veranstalter-Pakets, also `data/data/train.csv`, `data/data/test_features.csv`, `data/baseline/evaluate.py`, `data/docs/*.md`.
  - Cloud-Sitzung: `ln -sfn /tmp/claude-0/s/740109407822/scratchpad/data data`
  - Lokal: ZIP `Case_3_hackathon-dataset-automl-retail` nach `./data` entpacken (gleiche Struktur).
  - Fehlen die Daten und gibt es beides nicht → **stoppen und den Nutzer bitten, das ZIP bereitzustellen.**

## Reihenfolge und Zeitplan

Prüfe die Uhrzeit regelmäßig mit `date` (Ausgabe ist UTC; Ortszeit Stuttgart = UTC+1). Arbeite die Tickets aus `IMPLEMENTATION_PLAN.md` §9 in dieser Reihenfolge ab, jeweils erst weiter, wenn der Abnahme-Befehl grün ist:

| Phase | Tickets | Zielzeit (Ortszeit) | Checkpoint |
|---|---|---|---|
| 1 – MVP | T00 → T01 → T02 → T03 + T05 → T04 → T06 | **15:30** | **CP1:** MVP-Lauf mit `--no-llm` Exit 0, `submission.csv` valide (Validator + offizielles `evaluate.py`-Format), generiertes Projekt 18/18 Tests grün, dup-CV macro-F1 ≥ 0,955 und > DecisionTree im selben Lauf. **Danach sofort committen + pushen + eine Kopie von `submission.csv` außerhalb von `output/` sichern (z. B. `submissions/submission_mvp.csv`, diese Datei darf committed werden).** |
| 2 – ehrlich & agentisch | T07 → T08 → T10 → T12 → T11 → T09 | **17:15** | **CP2:** Case-Lauf mit Split-Signatur-CV + Agenten (echt, falls Key da, sonst Mock) Exit 0; `metrics.json` enthält `cv.scheme`, `dup_aware_macro_f1`, `test_mix_estimate`; `cost.json` + `decisions.jsonl` vorhanden. |
| 3 – Beweis Wiederverwendbarkeit | T13 (Testbett: case, breast_cancer, wine, iris, digits, messy, messy+leak) → T14 (nur falls API-Key vorhanden) | **17:45** | `runs/summary.md`: alle Datensätze Exit 0, schlagen Dummy und DecisionTree, generierte Tests grün. |
| 4 – Final | T15 (finaler Case-Lauf `--budget 900`, Maschine sonst frei, `git tag v1.0`) → T16 (README + Frisch-venv-Test) → T17 (4 Grafiken nach `pitch/`) | **18:15** | Feature-Freeze. Danach nur Bugfixes (jeweils Tag `v1.0.x`). |
| optional | T21, T22 | nur wenn vor 17:00 alles bis CP2 grün ist | sonst streichen |

**Wenn ein Checkpoint verfehlt wird:** Kürzungsreihenfolge aus §9 anwenden (T21 → T22 → Test-Mix-Schätzung → Adversarial-AUC → Reviewer nur als Regel → …). **CP1 hat absolute Priorität** – ohne gültige Abgabe ist alles andere wertlos.

Die Folien (T18) und die Demo-Aufnahme (T19) macht das Team. Liefere dafür nur `pitch/DEMO.md` mit den exakten Demo-Befehlen (Schnellmodus auf einem kleinen Datensatz, < 90 s) und die Grafiken aus T17.

## Definition of Done (alles muss grün sein)

```bash
$PY -m pytest -q                                   # alle Repo-Tests grün
$PY -m automl run --train data/data/train.csv --test data/data/test_features.csv --target contact --budget 600 --no-llm
                                                   # Exit 0, < 11 min
$PY -m automl.validate_submission <output>/submission.csv data/data/test_features.csv   # Exit 0
cd <output> && $PY -I -m pytest -q                 # generiertes Projekt: 18 passed
LLM_PROVIDER=mock $PY -m automl run ...            # Agenten-Pfad Exit 0, cost.json zählt Calls
$PY -m automl run --train <messy.csv> --budget 60  # fremder Datensatz ohne Codeänderung, Exit 0
```

Zusätzlich:
- `README.md` mit Quickstart für einen **frischen Laptop** (venv anlegen, `pip install -r requirements.txt`, Daten nach `./data`, Befehl ausführen, Ergebnisse finden, optional `.env` mit API-Key). Ein Frisch-venv-Test des generierten Projekts ist bestanden (T16).
- `metrics.json` zeigt Dummy, DecisionTree und unser Modell **im selben Lauf und auf denselben Folds**, dazu die strenge CV, die Duplikat-CV und die Test-Mix-Schätzung.
- Alles committed und gepusht auf `claude/dazzling-johnson-yee0js`; `git status` sauber; keine Secrets und keine Daten im Repo.

## Berichten

- Nach CP1, CP2 und am Ende: kurzer Status auf **Deutsch, in einfacher Sprache** (der Teamlead ist kein ML-Profi). Inhalt: was läuft, die Kennzahlen (macro-F1 je CV-Art, Laufzeit, Kosten pro Lauf), was gestrichen wurde und warum.
- Am Ende zusätzlich: **die exakten Befehle, mit denen das Team das System auf dem eigenen Laptop startet**, und wo die Abgabedatei liegt.
- Ehrlich berichten: Schlägt eine Abnahme fehl, die Ausgabe zeigen und sagen, was fehlt. Nichts als fertig melden, was nicht geprüft ist.
