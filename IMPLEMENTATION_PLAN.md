# Case 3 · Agentic AutoML — Implementierungsplan (v3, verbindlich)

**Stand:** Sa 2026-12-05, ~12:45 CET · **Abgabe:** 19:40 (hart: 20:00) · **Pitch:** 20:10 (6 min)
**Branch:** `claude/dazzling-johnson-yee0js` · **Ersetzt:** die Umsetzungsteile von `PLAN.md` v2 (Ziele und Bewertungskriterien bleiben gültig)
**Für wen:** Teamlead (kein ML-Profi) und Claude Code (setzt die Tickets um). Jede Aufgabe endet mit einem **Abnahme-Befehl**: Ist er grün, ist die Aufgabe fertig.

> Konvention in diesem Dokument
> - `PY` = Python-Interpreter. Auf der Cloud-Maschine dieser Sitzung (temporär): `PY=/tmp/claude-0/s/740109407822/scratchpad/venv/bin/python`; lokal: eigenes venv mit `requirements.txt` (Python 3.13, pandas 3, sklearn 1.9.1, lightgbm 4.7). Alle nötigen Pakete sind schon installiert (pydantic, httpx, anthropic, jinja2, optuna, pytest, matplotlib).
> - `W=prototypes` = Ordner mit den fertigen, getesteten Prototypen (Quellcode auf diesem Branch gesichert; ohne Daten, venvs und Modelle).
> - **gemessen** = Zahl aus einem echten Experiment heute. **Schätzung** = nicht gemessen.

---

## 0. TL;DR (in einfachen Worten)

1. **Was wir bauen:** Ein Kommando (`python -m automl run --train X.csv --test Y.csv`), das aus *jeder* Tabelle mit einer Zielspalte selbstständig ein fertiges Vorhersage-Projekt macht: trainiertes Modell, Bewertungsbericht, `predict.py`, 18 automatische Tests, `submission.csv`.
2. **Wie:** Python rechnet (Daten analysieren, Modelle trainieren, prüfen). Zwei kleine LLM-Agenten treffen Entscheidungen: der *Strategist* (welche Spalten weg, welche Gewichtung) und der *Reviewer* (Ergebnis akzeptieren oder einmal nachbessern). Das LLM sieht nur eine Zusammenfassung (~1,5k Tokens), nie die Rohdaten.
3. **Ohne LLM läuft alles trotzdem** (`--no-llm`): Dann entscheiden feste Regeln. Jede LLM-Antwort wird geprüft; bei Unsinn gibt es einen Retry, danach greifen die Regeln.
4. **Modell:** zwei LightGBM-Varianten (LightGBM = schnelles Entscheidungsbaum-Verfahren), deren Wahrscheinlichkeiten wir mitteln. Kein aufwendiges Tuning — es brachte gemessen nichts.
5. **Qualitätsmaß:** *macro-F1* = Durchschnitt der Trefferqualität über alle 16 Klassen, seltene Klassen zählen gleich viel wie häufige. *CV* (Kreuzvalidierung) = wir trainieren 5-mal auf 80 % und prüfen auf den restlichen 20 %.
6. **Ehrliche Zahl:** Der Test-Split der Veranstalter gruppiert zusammengehörige SKU-Wellen. Unsere strengste CV ergibt ~0,904–0,914, die optimistische ~0,955–0,962. **Unsere beste Schätzung für den versteckten Test: ~0,93 (Spanne 0,90–0,955).** Zum Vergleich: Dummy 0,05, Entscheidungsbaum unter gleicher CV 0,85–0,93.
7. **Wofür wir Punkte holen:** Wiederverwendbarkeit (gleiches Kommando auf 7 Datensätzen, 0 Codeänderungen), Zuverlässigkeit (Fallbacks, Exit-Codes, Tests), Kosten (~0,002 $ pro Lauf mit Claude Haiku 5.5) und ein Leak-Demo: Das LLM erkennt anhand der Spaltennamen eine Leck-Spalte, die Statistik übersieht.
8. **Wie wir bauen:** 5 fertige Prototypen existieren bereits. Wir kopieren sie in fester Reihenfolge zusammen (Abschnitt 9). **14:45: gültige `submission.csv` (MVP).** 16:45: Agenten + Testbett. 18:00: Feature-Freeze. 19:40: Abgabe.

---

## 1. Messergebnisse & Erkenntnisse

Alle Läufe: 2 Threads, 4-CPU-Maschine, teils mit CPU-Konkurrenz durch einen parallelen Agenten. Fold-Standardabweichung 0,006–0,033 → **Unterschiede < 0,01 macro-F1 sind meist Rauschen.**

### 1.1 Validierung und der versteckte Test-Split

| # | Messung | Ergebnis | Quelle |
|---|---|---|---|
| M1 | Testzeilen identisch zu einer Trainzeile | 18,0 % (Zufallssplit: 18,5 %) → exakte Duplikate wurden beim Split **nicht** gruppiert | validation |
| M2 | Automatisch gefundener Split-Schlüssel | `assortment_wave_id + sku_activation_date + wave_order_qty + packaging_revision_no`: Test-Überlappung 0,266 vs. 0,713 bei Zufallssplit → **73 % der Testzeilen sind „neue SKU-Wellen“** | validation, vom Review bestätigt |
| M3 | Gleiches LightGBM, drei CV-Schemata (macro-F1 / bal. acc / Fold-Std) | Zufall 0,9645 / 0,9621 / 0,006 · Duplikat-gruppiert 0,9547 / 0,9540 / 0,020 · Signatur-gruppiert 0,9041 / 0,8979 / 0,033 | validation |
| M4 | Test-Mix-Schätzung (Zufalls-OOF auf Test-Strata umgewichtet) | macro-F1 **0,931**, bal. acc 0,933 (unverifiziert, keine Testlabels) | validation |
| M5 | Vorhergesagte Klassenhäufigkeit im Test vs. erwartet (Prior) | CONTACT_12: 2 vs. 7,2 · CONTACT_08: 6 vs. 7,7 · CONTACT_10: 17 vs. 10,0 → seltene Klassen leiden auf dem Test; stützt ~0,93 statt 0,96 | review |
| M6 | Duplikate | 7.854 Zusatzkopien (`n_dup_rows_extra`); 13.636 Zeilen in Duplikatgruppen (`rows_in_dup_groups`); 2 Gruppen / 4 Zeilen mit widersprüchlichem Label | validation, review |
| M7 | Einzelspalten-Leak-Scan | Maximum `assortment_wave_id` 0,523 → **kein Leak**. Adversarial-AUC Train vs. Test 0,592 (Folge des gruppierten Splits, keine Drift) | validation |
| M8 | DecisionTree(depth 20) je nach Schema | Zufall 80/20: 0,947 · dup-gruppiert: 0,898–0,930 (je nach Features) · Signatur: 0,850 | validation, engineering, delivery |
| M9 | Dummy | macro-F1 0,050 | recon |

### 1.2 Modellierung

| # | Messung | Ergebnis | Quelle |
|---|---|---|---|
| M10 | LightGBM ohne Klassengewichte | Kollaps auf 0,061 (recon). Ursache: Hessian-Untergrenze bei seltenen Klassen. `min_child_weight=1` behebt es (Fold 0: 0,896 → 0,956) | modeling |
| M11 | Feature-Sets (dup-gruppiert) | roh 0,9537 · +Missing-Flags 0,9570 · +Datumsfeatures 0,9553 · +Frequenz 0,9546 (bal. acc steigt 0,9477 → 0,9541) → alles im Rauschen, volles Set ist der sicherste Default | modeling |
| M12 | Kategorien: native LightGBM vs. Integer-Codes | Signatur-CV 0,902 vs. **0,914**; dup-CV 0,9560 vs. 0,9566 → **Codes nie schlechter** | review |
| M13 | Modellfamilien (dup-CV, macro-F1 / bal. acc) | P1 0,9551 / 0,9646 · P2 0,9557 / 0,9494 · HGB 0,9524 / 0,9557 · ExtraTrees 0,9496 / 0,9423 · XGB 0,9416 / 0,9606 · LogReg 0,8632 / 0,9505 | modeling |
| M14 | **Mittelwert AVG(P1, P2)** (ohne gefittete Gewichte) | **0,9622 / 0,9587** (dup-CV). Gefittete Gewichte verschachtelt: 0,9579 → schlechter | modeling |
| M15 | Per-Klassen-Skalierung, verschachtelt | Signatur-CV: +0,0002 bis +0,0033; dup-CV: −0,0017 bis +0,0016 → **Rauschen, standardmäßig aus**. Die „+0,0036“ aus delivery war in-sample | modeling, review |
| M16 | Optuna (11 Trials, Fold 0) | Fold 0: 0,9693; bestätigt über 5 Folds nur +0,0005 F1 (+0,0105 bal. acc) → als Preset P1 eingefroren | modeling |
| M17 | LLM-artige Datumsfenster-Features | 0,9463 vs. 0,9526 Basis → kein Gewinn | agents |

### 1.3 Laufzeit, Engineering, Packaging, Agenten

| # | Messung | Ergebnis | Quelle |
|---|---|---|---|
| M18 | LightGBM pro Fold (64k Zeilen, 2 Threads, ohne Konkurrenz) | P2 ≈ 20 s · P1 ≈ 58 s · DT+Dummy 5-fold 21 s · Featurizing ~1 s | modeling, engineering |
| M19 | Überbuchung der Threads | 4 Threads bei belegter CPU: 362,8 s vs. 19,0 s mit 2 Threads (**19× langsamer**) | engineering |
| M20 | Skeleton End-to-End (no LLM) | Exit 0, 308 s, OOF 0,9612 (dup-CV), Peak-RAM 2,4 GB, 12 Tests grün, deterministisch (gleiche md5) | engineering |
| M21 | Packager auf 7 Datensätzen | 18/18 generierte Tests grün auf allen 7; frischer venv: 18 passed; Packaging 5–16 s; Inferenz 15.944 Zeilen 5,6 s | packaging |
| M22 | Pickle-Portabilität | joblib + mitkopiertes `automl_runtime/` funktioniert; ohne Runtime → ModuleNotFoundError | packaging |
| M23 | LLM-Schicht mit Mock | 24/24 Checks; Strategist ~2,4–3,3k Input-Tokens, Reviewer ~1,5–2k | agents |
| M24 | Kosten pro Lauf (Schätzung aus Promptgrößen) | Haiku 5.5: ~0,001–0,003 $ · Sonnet 5.5: ~0,02–0,06 $ | agents |
| M25 | Leak-Demo | `final_routing_code`: Einzelspalten-F1 nur 0,280 (Statistik schweigt), Validierung 0,9767 vs. 0,9670 in Produktion; `ticket_no` unique_ratio 0,625 → nur Namen verraten es | agents |
| M26 | Bug in agents-`policy.py` | ID-Regel `unique_ratio > 0,95` würde in breast_cancer 5 von 30 echten Features löschen → **muss gefixt werden** | review |
| M27 | Netzwerk in der Sandbox | api.anthropic.com erreichbar; openrouter.ai, opencode.ai, openml.org blockiert | agents, packaging |

**Kernerkenntnisse**
1. Qualität kommt aus solidem Default (LightGBM, Klassengewichte, Codes), nicht aus Tuning. Alles Weitere ist ≤ +0,005 und im Rauschen.
2. Die richtige CV ist wichtiger als das Modell: Zufalls-CV überschätzt um ~3,5 Punkte, Duplikat-CV um ~2.
3. Das größte Risiko ist **Integration** (5 Prototypen mit 5 Verträgen), nicht ML.

---

## 2. Endgültige Entscheidungen

Folgt der vereinheitlichten Liste des Reviews (D1–D25).

| # | Entscheidung | Begründung |
|---|---|---|
| D1 | Rückgrat = Engineering-Skeleton (CLI, Orchestrator, Config, Runlog, Budget, Contracts, Exit-Codes, Tests) | Einziger Prototyp, der end-to-end mit Exit-Codes läuft (M20) |
| D2 | Runtime = `automl_runtime/` aus packaging (AutoFeatures, AutoMLModel, SchemaError) + neue Klasse `MeanEnsemble`; Packager + statische Templates aus packaging | Auf 7 Datensätzen getestet, Pickle-Problem gelöst (M21, M22) |
| D3 | Kategorien = Integer-Codes + Frequenz (unbekannt → −1); keine nativen Kategorien | Codes ≥ nativ, +0,012 auf Signatur-CV (M12); kein HGB-255-Crash, keine pandas-4-Warnung |
| D4 | Alle CSVs mit `dtype=str` lesen; das gefittete Schema entscheidet den Typ | Kein Typ-Drift zwischen Training und Inferenz ('007' bleibt '007') |
| D5 | Profiler-Regeln aus validation §2.2 (Target-Erkennung, ID-Regel ohne Float-Drops, Near-Constant per Zeilenzahl, Missing nie droppen, Duplikatspalten droppen, Sentinel ≥ 2090/≤ 1901, Leak-Flag ≥ 0,9) | Generisch, auf Fallen getestet (M26) |
| D6 | CV = StratifiedGroupKFold(k), Gruppen = Split-Signatur falls gefunden (braucht Test-Features), sonst Zeilen-Hash, sonst StratifiedKFold; `folds.npy` für alle Modelle | Einziges Schema, das den Test-Split nachahmt (M2, M3) |
| D7 | metrics.json enthält `cv` (Auswahlschema), `dup_aware_macro_f1`, `test_mix_estimate` (optional), per Klasse P/R/F1/FPR, macro FPR, Baselines, `test_pred_distribution` | Ehrliches Berichten (M4, M5) |
| D8 | Kandidaten `lgbm_p1` + `lgbm_p2`; Endmodell = gleichgewichteter Mittelwert; Baselines Dummy + DT(depth 20) auf denselben Folds | Bestes ehrliches Ergebnis (M14) |
| D9 | Guard: verwerfen, wenn macro-F1 < Dummy + 0,02, < 50 % der Klassen vorhergesagt oder NaN; 1 Retry mit `min_child_weight=1`, lr/2; DT konkurriert normal; nichts besteht → Exit 4 | Fängt Kollaps (M10), ohne kleine Datensätze zu töten |
| D10 | Auswahlscore = 0,5·macro-F1 + 0,5·bal. acc; Änderung nur bei gepaartem Gewinn ≥ max(0,003; 0,5·Fold-Std) | Schutz vor Rauschen (Fold-Std bis 0,033) |
| D11 | Klassen-Skalierung/Schwellen standardmäßig aus; nur bei verschachteltem Gewinn ≥ 0,003 ohne bal.-acc-Verlust | M15 |
| D12 | Kein Default-Optuna, kein Logloss-Early-Stopping; `--tune` opt-in (Holdout, ≤ 12 Trials, ≥ 200 Bäume) | M16; Early Stopping stoppt bei ~65 Iterationen zu früh |
| D13 | `--n-jobs 2` Default, gedeckelt durch `pick_threads`; alle Threadpools begrenzt; Folds sequentiell | M19 |
| D14 | Budget-Default 600 s mit Probe-Planer; erster Kandidat läuft immer fertig; offizieller Case-Lauf `--budget 900` | P1 mit 5 Folds braucht ~290 s (M18) |
| D15 | LLM-Adapter = agents-`llm.py` (anthropic/openrouter/opencode/openai_compat/mock/none) + Prompt-Hash-Cache; nie Exception; keine `temperature`; `effort=low`; max 3 Calls / 15k Tokens; Keys nur aus Umgebung | 24/24 Mock-Checks; Haiku 5.5 lehnt `temperature` ab |
| D16 | Default-Modell `claude-haiku-5-5`; OpenCode-Zen nur als Alternative; Provider wird um 13:00 bestätigt | ~0,002 $/Lauf (M24) |
| D17 | Nur zwei Agenten: Strategist (1 Call) und Reviewer (≤ 1 Call, nur Iteration 0, übersprungen bei > 75 % Budgetverbrauch). Kein Doc-Writer, kein Error-Doctor | Spart Calls, keine halluzinierten Zahlen; Fehler deterministisch behandelt |
| D18 | Jede LLM-Ausgabe = pydantic-Objekt mit geschlossenem Menü (`extra=forbid`), semantisch gegen Profil geprüft, 1 Retry mit Fehlertext, dann deterministische Policy | Sicherheit + Zuverlässigkeit |
| D19 | Kleines Strategy-Schema (siehe §3.3); Reviewer-Aktionen `accept | drop_columns(1..5) | set_imbalance | enable_tuning` | Datumspaare/-fenster ohne Gewinn (M17) |
| D20 | `decisions.jsonl` (Policy-vs-LLM-Diff), `cost.json` (Tokens + Wall/CPU-s), `summary.md` immer im `finally` | Nachweis für Pitch und Jury |
| D21 | Generiertes Projekt `output/<slug>_<run_id>/` (Layout §7) mit exakten Pins aus isoliertem Laden; Golden-Test nur bei Top-2-Abstand > 1e-4, proba atol 1e-5 | Robust über OS hinweg |
| D22 | Submission-Validator + Parität mit offiziellem `evaluate.py` (< 1e-6) laufen im Orchestrator | Pflicht für die Abgabe |
| D23 | Offline-Testbett: case, breast_cancer, wine, digits, iris, messy, messy_leak (Kriterien §8) | 25 % Wiederverwendbarkeit |
| D24 | Pitch-Zahlen nur aus metrics.json des Tags `v1.0`, mit ehrlicher Spanne 0,90–0,955; Agenten-Beweis = Leak-Demo + Kill-Switch + cost.json | Glaubwürdigkeit |
| D25 | Checkpoints: MVP 14:45, Phase 2 16:45, finaler Case-Lauf 17:30, Freeze 18:00, Abgabe 19:40; nur Branch `claude/dazzling-johnson-yee0js`, Scan vor jedem Push | Zeitplan §10 |

Weitere feste Namenskonventionen: Laufordner `runs/<YYYYmmdd-HHMMSS>-<slug>/`, Projektordner `output/<slug>_<run_id>/`, Featurizer-Klasse `automl_runtime.features.AutoFeatures`, Modell-Wrapper `automl_runtime.model.AutoMLModel`, CLI-Flag `--no-llm` (Alias `--llm off`). Fold-Regel und ID-/Near-Constant-Regeln siehe §4.

---

## 3. Architektur und Datenverträge

### 3.1 Stufen

```text
 train.csv (+ test_features.csv) (+ --target?)
      │
 [1] LOAD           Python   read_csv_robust(dtype=str), Target erkennen          Fehler → Exit 3
      │
 [2] PROFILE        Python   Regeln D5, Leak-Scan, Duplikate, Split-Signatur       → profile.json
      │                      (Signatur nur mit Test-Features; ~10 s)
      ▼
 [3] STRATEGIZE     LLM #1   Strategist sieht render_profile() + Default-Strategie → strategy.json
      │              ├─ kein Key / Fehler / ungültig nach 1 Retry → policy.default_strategy()
      │              └─ merge_with_guardrails(): harte Drops immer, max 50 % Drops
      ▼
 [4] FOLDS          Python   make_folds(): Signatur → Row-Hash → StratifiedKFold   → folds.npy
      │
 [5] TRAIN          Python   Dummy + DT (Baselines), lgbm_p1, lgbm_p2 (OOF),
      │                      Guard D9, Mittelwert, Budget-Planer                   → train_result.json
      │              └─ Kandidat crasht → isoliert "failed"; nichts übrig → Exit 4
      ▼
 [6] EVALUATE       Python   Metriken + FPR, dup-aware Zweitpass (P2), Test-Mix,
      │                      test_pred_distribution, Paritätscheck evaluate.py     → metrics.json
      ▼
 [7] REVIEW         LLM #2   Reviewer sieht Ergebniszusammenfassung               → review.json
      │              ├─ übersprungen bei > 75 % Budget → policy.default_review() (source=rule)
      │              └─ "refine": 1 Aktion → Gate D10 (gepaart, gleiche Folds) → übernehmen/verwerfen
      ▼
 [8] REFIT+PACKAGE  Python   Refit auf allen Zeilen, AutoMLModel(Pipeline[AutoFeatures, MeanEnsemble]),
      │                      build_project(), generierte 18 Tests, validate_submission
      │              └─ Tests rot → Exit 5 (degraded), Artefakte trotzdem geschrieben
      ▼
 [9] FINALLY        Python   cost.json, decisions.jsonl, run_summary.json, summary.md (immer)
```

LLM-Call Nr. 3 ist für **genau einen** Retry reserviert (Strategist oder Reviewer).

### 3.2 `profile.json` (Auszug; vollständiges Beispiel: `$W/validation/profile.json`)

```json
{
 "schema_version": "1.0",
 "dataset": {"name": "case", "n_rows": 64053, "n_cols": 39, "n_test_rows": 15944},
 "target": {"name": "contact", "detected_by": "only_column_missing_in_test", "task": "multiclass",
            "n_classes": 16, "class_counts": {"CONTACT_09": 42767, "CONTACT_12": 29},
            "min_class_count": 29, "imbalance_ratio": 1474.7},
 "columns": {
   "row_id": {"kind": "categorical", "missing": 0.0, "n_unique": 64053, "unique_ratio": 1.0,
              "top_share": 0.0, "single_feature_f1": null, "flags": ["id"]},
   "agreement_end_date": {"kind": "date", "missing": 0.0, "n_unique": 58, "sentinels": ["2099-12-31"],
              "sentinel_share": 0.0988, "flags": []},
   "units_per_pack": {"kind": "numeric", "flags": ["duplicate_of:wave_order_qty"]}
 },
 "column_relations": {"duplicate_columns": [["wave_order_qty", "units_per_pack"]],
                      "near_identical_pairs": [["buying_office_id", "distribution_center_id", 0.9845]]},
 "duplicates": {"n_dup_rows_extra": 7854, "rows_in_dup_groups": 13636, "conflict_groups": 2,
                "conflict_rows": 4, "test_rows_in_train": 2876},
 "leakage": {"max_single_feature_f1": 0.523, "suspected_leaks": []},
 "split_signature": {"found": true, "key": ["assortment_wave_id", "sku_activation_date",
                     "wave_order_qty", "packaging_revision_no"], "test_overlap": 0.266,
                     "random_overlap": 0.713, "ratio": 0.373,
                     "test_strata": {"exact_seen": 0.180, "key_seen": 0.085, "unseen": 0.734}},
 "hard_drops": {"row_id": "identifier", "onboarding_mode_code": "near_constant",
                "buyer_review_code": "near_constant", "catalog_source_channel": "near_constant",
                "units_per_pack": "duplicate_column"},
 "runtime_s": 14.2
}
```
`flags` ∈ {id, constant, near_constant, high_missing, high_cardinality, suspected_leak, duplicate_of:<col>}. Das LLM bekommt nicht dieses JSON, sondern `render_profile(profile)` (Pipe-Tabelle, ~3,4k Zeichen ≈ 1–1,5k Tokens).

### 3.3 `strategy.json` (D19; Ausgabe des Strategist bzw. der Policy)

```python
class DropDecision(BaseModel, extra="forbid"):
    column: str
    reason: Literal["identifier", "leakage", "post_outcome", "redundant", "free_text"]
class Strategy(BaseModel, extra="forbid"):
    drop_columns: list[DropDecision] = Field(default_factory=list, max_length=40)  # Semantik: ≤ 50 % der Features
    force_categorical: list[str] = Field(default_factory=list, max_length=20)       # numerisch kodierte Kategorien
    imbalance: Literal["balanced", "sqrt", "both"] = "both"   # both = P1+P2-Ensemble; balanced = nur P1; sqrt = nur P2
    enable_tuning: bool = False                               # wirkt nur, wenn --tune erlaubt und Budget reicht
    rationale: str = Field(max_length=600)
    confidence: float = Field(ge=0, le=1)
```
Beispiel (gespeichert mit Metadaten):
```json
{"source": "llm", "strategy": {"drop_columns": [{"column": "ticket_no", "reason": "identifier"}],
  "force_categorical": [], "imbalance": "both", "enable_tuning": false,
  "rationale": "ticket_no looks like a sequential reference number...", "confidence": 0.8},
 "hard_drops_applied": ["row_id", "units_per_pack"], "repairs": []}
```

### 3.4 `review.json`

```python
class Review(BaseModel, extra="forbid"):
    verdict: Literal["accept", "refine"]
    action: Literal["none", "drop_columns", "set_imbalance", "enable_tuning"] = "none"
    columns: list[str] = Field(default_factory=list, max_length=5)     # nur bei drop_columns
    imbalance: Literal["balanced", "sqrt", "both"] | None = None        # nur bei set_imbalance
    suspected_issues: list[Literal["overfitting", "minority_class_failure", "leakage_suspected",
                                   "unstable_cv", "none"]] = Field(default_factory=list, max_length=3)
    rationale: str = Field(max_length=600)
```
Validator: `refine` ⇒ `action != "none"`. Beispiel:
```json
{"source": "llm", "review": {"verdict": "accept", "action": "none", "suspected_issues": ["unstable_cv"],
  "rationale": "Fold std 0.033 is high but driven by classes with <40 rows..."},
 "gate": null}
```

### 3.5 `metrics.json` (Pflichtfelder; Werte = Beispiel/Schätzung)

```json
{"schema_version": "1.0", "dataset": "case", "task_type": "multiclass", "target": "contact",
 "classes": ["CONTACT_01", "..."], "primary_metric": "macro_f1",
 "cv": {"scheme": "sgkf_signature", "n_splits": 5, "macro_f1": 0.914, "balanced_accuracy": 0.91,
        "weighted_f1": 0.0, "accuracy": 0.0, "macro_f1_std": 0.03, "fold_macro_f1": [0.0],
        "excluded_classes": [], "fallback_used": null,
        "dup_aware_macro_f1": 0.96, "test_mix_estimate": {"macro_f1": 0.93, "balanced_accuracy": 0.93}},
 "per_class": {"CONTACT_12": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "fpr": 0.0, "support": 29}},
 "macro_fpr": 0.0,
 "baselines": [{"name": "dummy_prior", "macro_f1": 0.05}, {"name": "decision_tree_d20", "macro_f1": 0.85}],
 "candidates": [{"name": "lgbm_p1", "macro_f1": 0.0, "balanced_accuracy": 0.0, "score": 0.0,
                 "fit_s": 0.0, "folds": 5, "status": "ok"}],
 "model_summary": "mean(lgbm_p1, lgbm_p2)",
 "test_pred_distribution": {"CONTACT_12": {"predicted": 2, "expected": 7.2}, "max_abs_log_ratio": 1.28},
 "official_parity": {"max_abs_diff": 0.0, "ok": true},
 "data": {"n_rows": 64053, "n_columns": 39, "n_dup_rows_extra": 7854, "class_counts": {}},
 "runtime": {"total_s": 0.0, "stages": {"profile": 0.0, "strategy": 0.0, "train": 0.0, "review": 0.0, "package": 0.0}},
 "llm": {"provider": "anthropic", "model": "claude-haiku-5-5", "calls": 2, "tokens_in": 0, "tokens_out": 0,
         "cost_usd": 0.0, "fallback_used": false},
 "decisions": [{"agent": "strategist", "decision": "drop ticket_no", "reason": "identifier", "source": "llm"}],
 "limitations": ["CV may be optimistic when no test file is given"], "seed": 42, "python_version": "3.13"}
```
Wichtig: `model_card.md.j2` nutzt Jinja `StrictUndefined` → jedes oben gelistete Feld muss existieren (auch wenn `null`).

### 3.6 Weitere Artefakte

- `decisions.jsonl`: eine Zeile je Entscheidung: `{ts, agent, source ∈ llm|llm_retry|fallback|rule, decision, default, diff[], errors[], tokens_in, tokens_out, cost_usd}`.
- `cost.json`: `{llm: {calls, calls_cached, input_tokens, output_tokens, usd, per_call[]}, compute: {wall_s, cpu_s, peak_rss_mb, stage_seconds{}}}`.
- `log.jsonl`: Events `run_start|stage_start|stage_end|decision|llm_call|fallback|retry|budget|metric|warning|error|run_end`.
- Letzte stdout-Zeile von `run`: `{"run_id", "status", "macro_f1", "project_dir", "wall_s"}`.

---

## 4. Modul-für-Modul-Spezifikation

### 4.1 Ziel-Repo-Layout

```text
AGENTS.md                 # Regeln für Claude Code / OpenCode (Verträge, Verbote) — NEU
DECISIONS.md              # Antworten aus Office Hours + Teamentscheidungen — NEU
README.md                 # Quickstart, exaktes Kommando für die Abgabe
Makefile  pyproject.toml  requirements.txt  .env.example
automl/                   # Builder (wird zur Inferenz NICHT gebraucht)
  __init__.py __main__.py cli.py config.py contracts.py runlog.py budget.py io_utils.py   # Skeleton
  profiler.py             # Skeleton-Gerüst, Regeln aus validation (D5)
  splitting.py            # NEU aus validation: Gruppen, Signatur, Folds, Test-Mix
  leakage.py              # NEU: single_feature_scan (adversarial: optional/cut)
  policy.py               # default_strategy, merge_with_guardrails, default_review
  llm.py                  # agents-Proto unverändert + Prompt-Hash-Cache
  agent_schemas.py        # Strategy, Review (§3.3/3.4) — getrimmt aus agents-Proto
  agents.py               # render_profile, run_strategist, run_reviewer
  trainer.py              # Presets, cv_oof, Guard, Mittelwert, Refit, Budget-Planung
  evaluator.py            # compute_metrics (+FPR), test_pred_distribution, Parität
  packager.py             # aus packaging
  validate_submission.py  # aus packaging/scripts
  orchestrator.py         # Stufenmaschine §3.1
  report.py               # nur summary.md
  templates/project/      # aus packaging: predict.py, serve.py, tests/test_inference.py (statisch),
                          #   README.md.j2, model_card.md.j2, requirements.txt.j2
automl_runtime/           # wird in JEDES generierte Projekt kopiert
  __init__.py features.py (AutoFeatures)  model.py (AutoMLModel, SchemaError, MeanEnsemble)
benchmarks/  make_messy.py  testbed.py  run_testbed.py
tests/  unit/  e2e/test_smoke.py  test_runtime_isolation.py  test_splitting.py  test_profiler.py  test_agents.py
scripts/  presubmit_scan.sh  make_figures.py
data -> Symlink auf Case-Paket (gitignored)   runs/  output/  (gitignored)
```
**Gelöscht** nach dem Kopieren: `automl/runtime/`, `automl/features.py`, `automl/templates/*.j2` des Skeletons.

### 4.2 Module

**`automl/cli.py`, `config.py`, `runlog.py`, `contracts.py`** (Skeleton, unverändert außer Flags)
- CLI: `python -m automl run --train P [--test P] [--target C] [--id-col C] [--budget 600] [--seed 42] [--n-jobs 2] [--out-dir output] [--runs-dir runs] [--no-llm | --llm PROVIDER] [--llm-model M] [--tune] [--no-refine] [--skip-tests] [--data-dictionary P]`; außerdem `profile`, `predict`, `doctor`.
- Exit-Codes: 0 ok · 1 interner Fehler · 2 Usage · 3 Input/Daten · 4 kein gültiges Modell · 5 degraded · 130 Ctrl-C.
- Präzedenz: CLI > `AUTOML_*` > `.env` > Defaults. LLM-Variablen heißen `LLM_*` (aus agents-`llm.py`); CLI-Flags überschreiben sie. Key auf der CLI → `ValueError`.
- Abnahme: `$PY -m pytest tests/unit -q` grün.

**`automl/io_utils.py`** (Skeleton) — `read_csv_robust(path) -> LoadedCSV(df, sep, encoding)`; **Änderung:** immer `dtype=str, keep_default_na=True`. `detect_target(train, test, explicit)`: Reihenfolge explicit → einzige Spalte in Train aber nicht in Test → Name `^(target|label|labels|class|y|outcome)$` → letzte Spalte mit 2 ≤ nunique ≤ max(50, √n) → `InputError` (Exit 3).

**`automl/profiler.py`** — `profile_dataframe(train, target, id_col, *, test=None, cfg) -> Profile`
Regeln (ProfilerConfig-Defaults in Klammern):

| Regel | Definition |
|---|---|
| Datum | String-Spalte, ≥ 90 % der ersten 2.000 Nicht-Null-Werte parsen in einem von 5 Formaten (ISO8601, `%d.%m.%Y`, `%m/%d/%Y`, `%d/%m/%Y`, `%Y%m%d`) — identisch zu AutoFeatures |
| Sentinel | Jahr ≥ 2090 oder ≤ 1901, Anteil > 0,1 % |
| ID | unique_ratio > 0,98, missing < 1 %, **und** (string-artig **oder** Name matcht `(^|_)(id|uuid|guid|key|index|idx)(_|$)` **oder** monotone Ganzzahl). **Float-Spalten nie wegen Eindeutigkeit droppen** |
| Konstant | nunique ≤ 1 |
| Near-constant | Zeilen ≠ häufigster Wert (NaN zählt als Wert) < max(10, 0,0002·n) |
| High missing | ≥ 50 % → nur Flag, **nie droppen** |
| Duplikatspalte | identischer Hash → spätere Spalte droppen |
| Leak | Einzelspalten-Lookup-macro-F1 ≥ 0,90 (Fold 0) → `suspected_leak` → harter Drop |
| Duplikatzeilen | Hash aller Nicht-ID-Features → `n_dup_rows_extra`, `rows_in_dup_groups`, Konflikte, `test_rows_in_train` |

Abnahme (`tests/test_profiler.py`): Case → `hard_drops` == {row_id, onboarding_mode_code, buyer_review_code, catalog_source_channel, units_per_pack}; 8 Datumsspalten; Sentinel 2099-12-31; `test_rows_in_train == 2876`; Laufzeit < 25 s; breast_cancer → 0 Drops (30/30 Features); synthetisch: ID/konstant/99,99 %-konstant/Duplikatspalte korrekt, 30 %-missing-Spalte bleibt.

**`automl/splitting.py`** (Port aus `$W/validation/a3_search.py`, `a4_greedy.py`, `b1_cv.py`, `b5_reweight.py`)
```python
def row_hash_groups(X: pd.DataFrame) -> np.ndarray
def key_codes(df: pd.DataFrame, cols: list[str]) -> np.ndarray
def detect_split_signature(train_X, test_X, y, cfg) -> dict   # {found, key, test_overlap, random_overlap, ratio, test_strata}
def choose_n_splits(class_counts: dict, n_rows: int) -> tuple[int, list[str]]   # (k, always_train)
def make_folds(X, y, profile, seed=42) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]  # (splits, cv_info)
def test_mix_estimate(oof_proba, y, train_X, test_X, key, folds) -> dict | None
```
- Signatur-Suche: Kandidatenspalten (Nicht-ID, ≥ 10 Werte, max. 25), alle 1–3er-Kombinationen nach `gap = rnd − act`, dann greedy bis 6 Spalten (nur bei ≥ 10 % relativer Verbesserung). Akzeptieren, wenn `rnd ≥ 0,3`, `act/rnd ≤ 0,6`, `gap ≥ 0,15`. Sind ≥ 90 % der Gruppen Singletons → Row-Hash nehmen.
- Fold-Regel: k = 5 (3 bei > 500k Zeilen); kleinste Klasse m < 5 → k = max(3, min(5, m)) bzw. 3 bei m < 3. Klassen mit < k Zeilen = `always_train` (immer im Training, aus OOF-macro-F1 ausgeschlossen, in Model-Card gelistet).
- `make_folds`: Gruppe wählen (Signatur → Row-Hash wenn Duplikate → keine) → `StratifiedGroupKFold(k, shuffle=True, random_state=42)` → prüfen, dass jede Klasse mit ≥ k Zeilen in jedem Trainingsfold ist → sonst random_state 43–45 → Row-Hash → StratifiedKFold; `cv_info.fallback_used` setzen. `folds.npy` = Fold-Index je Zeile.
- Abnahme (`tests/test_splitting.py`): synthetischer Split nach 2-Spalten-Schlüssel → genau diese 2 Spalten gefunden; Zufallssplit → `found=false`; keine Gruppe in 2 Validierungsfolds; 2-Zeilen-Klasse → k=3 und `always_train`. Case: Schlüssel = die 4 Spalten aus M2, Laufzeit ≤ 15 s.

**`automl/leakage.py`** — `single_feature_scan(X, y, folds, n_bins=50) -> list[{col, f1}]` (~3 s). Adversarial-AUC nur, falls fertig portiert; nicht für Entscheidungen.

**`automl_runtime/features.py`** — `AutoFeatures` aus packaging **unverändert** (Codes + Frequenz, unbekannt → −1, Datum → Tage/Monat/Wochentag/Sentinel-Flag, paarweise Datumsdifferenzen bis 45, Missing-Flags, float64). Einzige Änderung: `drop_columns` nimmt harte Drops + LLM-Drops; `categorical_columns` nimmt `force_categorical`.

**`automl_runtime/model.py`** — `AutoMLModel`, `SchemaError` aus packaging + neu:
```python
class MeanEnsemble:
    """Pre-fitted container; final step of the Pipeline. No fit()."""
    def __init__(self, members: list, classes: np.ndarray): ...   # members: fitted estimators on y ∈ 0..K-1
    classes_: np.ndarray            # arange(K)
    def __sklearn_is_fitted__(self) -> bool: return True
    def predict_proba(self, X) -> np.ndarray   # mean of member predict_proba, each asserted shape (n, K)
    def predict(self, X) -> np.ndarray         # argmax
```
Endmodell: `AutoMLModel(Pipeline([("features", fitted_AutoFeatures), ("model", MeanEnsemble([p1, p2], ...))]), classes=labels, ...)`. Die Pipeline wird aus **bereits gefitteten** Teilen gebaut (kein `Pipeline.fit`). Abnahme: `tests/test_runtime_isolation.py` grün (AST-Allowlist: nur stdlib/numpy/pandas/sklearn/scipy/lightgbm/xgboost/catboost); `predict_proba` ohne Warnung (`-W error::FutureWarning`); joblib-Roundtrip identisch.

**`automl/trainer.py`** — Skeleton-Signaturen bleiben, Inhalt ersetzt:
```python
PRESETS = {
 "lgbm_p1": dict(n_estimators=540, learning_rate=0.11, num_leaves=22, min_child_samples=6,
                 colsample_bytree=0.42, subsample=0.59, subsample_freq=1, reg_lambda=3.8, max_bin=127,
                 class_weight="balanced"),                       # cw_power n/a
 "lgbm_p2": dict(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_weight=1.0),  # sample_weight = balanced**0.5
}
COMMON = dict(num_threads=T, verbose=-1, random_state=seed, deterministic=True, force_row_wise=True)
# KEIN categorical_feature (D3). Baselines: DummyClassifier("prior"), DecisionTreeClassifier(max_depth=20, class_weight="balanced")
def cv_oof(spec, Xf: np.ndarray, y, splits, threads, deadline) -> CandidateResult   # OOF (n,K) float32
def guard(res, y, dummy_f1) -> tuple[bool, str]                                       # D9
def average(results) -> np.ndarray                                                    # gleichgewichtet
def refit_full(specs, Xf, y, threads) -> list
def train(data, strategy, budget, run_dir, seed, n_jobs, log) -> TrainResult          # raises NoModelError → Exit 4
```
- Featurizer einmal auf allen Trainzeilen fitten (labelfrei, für CV zulässig), dann auf allen Folds dasselbe `Xf`.
- Auswahl: Mittelwert(P1, P2) ist Default (`imbalance="both"`). Schlägt DT den Mittelwert im Score D10 → DT wird ausgeliefert. Retry D9 einmal mit `min_child_weight=1`, lr/2.
- Budget-Planer (`budget.py`): Probe = 50 Bäume P2 auf Fold 0 → τ (s/Baum). Schätzung pro Fold: P2 ≈ 200·τ, P1 ≈ 540·τ·0,6. Reihenfolge: Baselines → P2 (5 Folds) → P1 (5 Folds; passt nicht in 0,6·Budget → 3 Folds auf Teilmenge der Folds, Ergebnis markiert). Refit ≈ 1,25 × Fold. Reserve Package 30 s. Erster Kandidat läuft immer fertig. Deadline-Check vor jedem Fold.
- Abnahme: Case `--budget 600 --no-llm` (MVP, Row-Hash) → dup-CV macro-F1 ≥ 0,955 und > DT; Laufzeit < 600 s.

**`automl/evaluator.py`**
```python
def compute_metrics(y_true, y_pred, labels) -> Metrics   # macro_f1, balanced_accuracy, weighted_f1, accuracy,
                                                          # per_class{precision, recall, f1, fpr=FP/(FP+TN), support}, macro_fpr
def test_pred_distribution(pred_labels, class_counts_train, n_test) -> dict   # predicted vs expected, max_abs_log_ratio
def official_parity(y_true, y_pred, evaluate_py: Path) -> dict               # schreibt CSVs, ruft evaluate.py, |diff| < 1e-6
```
`test_pred_distribution` ist **nur Diagnose** (für Reviewer und Pitch), nie für Tuning. Abnahme: Unit-Test gegen `data/baseline/evaluate.py` mit Diff < 1e-6.

**`automl/policy.py`** (agents-Proto, getrimmt)
```python
def default_strategy(profile) -> Strategy          # drops = []; imbalance="both"; enable_tuning=False
def merge_with_guardrails(llm: Strategy | None, profile) -> tuple[Strategy, list[str]]  # (final, repairs)
def default_review(train_result, budget_used_frac) -> Review  # accept, außer Guard-Retry nötig
```
**Bugfix (M26):** die ID-Regel in `policy.py` entfernen — harte Drops kommen ausschließlich aus `profile.hard_drops` (Profiler-Regel D5). Semantik-Checks: Spalten existieren, nie das Target, Drops ≤ 50 % der Features, `force_categorical` nur auf numerische Spalten mit ≤ 50 Werten.

**`automl/llm.py`, `agent_schemas.py`, `agents.py`** — siehe §6.

**`automl/packager.py`** — aus packaging, Signatur `build_project(model, out_dir, *, metrics, train_df, test_df=None, run_info=None, run_tests=True, seed=42) -> dict`. Ablauf und Guard (lädt `model.joblib` in `python -I -B`, Fehler wenn Modul `automl` importiert wird) unverändert. Abnahme: generiertes Projekt `pytest` 18 passed.

**`automl/validate_submission.py`** — `python -m automl.validate_submission --submission S --test T --train TR --id row_id --target contact --evaluate data/baseline/evaluate.py` → Exit 0 bei: Header `[row_id, contact]`, 15.944 Zeilen, keine leeren/doppelten IDs, ID-Menge und Reihenfolge = Test, Labels ⊆ Train, offizielles evaluate.py parst die Datei.

**`automl/orchestrator.py`** — `run(settings) -> RunSummary`, Stufen §3.1. Jede Stufe in `ctx.stage(name)`; `finally` schreibt `summary.md`, `cost.json`, `run_summary.json`. Abnahme: `tests/e2e/test_smoke.py` (600-Zeilen-messy, Budget 60, < 60 s, Exit 0, alle Artefakte, generierte Tests grün); falsches Target → 3; eine Klasse → 3.

---

## 5. ML-Rezept

| Baustein | Festlegung |
|---|---|
| Einlesen | `dtype=str`; Target-Zeilen mit NaN droppen und loggen; Labels immer als String |
| Spalten | harte Drops aus Profiler (D5) + LLM-Drops (≤ 50 %); hohe Missing-Raten bleiben |
| Features | `AutoFeatures`: numerisch durchgereicht; Kategorien → Integer-Code + Frequenz; Datum → Tage seit Epoch, Monat, Wochentag, Sentinel-Flag (Wert → NaN), alle paarweisen Differenzen (≤ 45 Paare); Missing-Flags. Case: ~105–117 Inputs |
| Validierung | Auswahlschema nach D6; MVP = Row-Hash-SGKF(5); Phase 2 = Signatur-SGKF(5), wenn Test-Features vorhanden |
| Modelle | `lgbm_p1` (balanced) + `lgbm_p2` (sqrt-balanced, `min_child_weight=1`), gleichgewichteter Mittelwert; Baselines Dummy, DT(20) auf denselben Folds |
| Tuning | keins. `--tune` (opt-in, zuerst streichen): Optuna TPE auf Fold 0, ≤ 12 Trials, lr 0,03–0,3 log, num_leaves 15–255 log, min_child_samples 3–100 log, colsample 0,3–1, subsample 0,5–1, reg_lambda 1e-3–30 log, max_bin {63,127,255}; `n_estimators = max(200, 1,15·best_iter)`; übernehmen nur bei ≥ +0,003 auf 5 Folds |
| Post-Processing | keins (D11). Binär: OOF-verschachtelte Schwellen-Suche nur bei Gewinn ≥ 0,003 |
| Guard | D9 |
| Refit | P1 + P2 auf allen Zeilen, gleiche Parameter |
| Zusätzliche Berichte | dup-aware Zweitpass (nur P2, nur wenn Restbudget ≥ 2× Schätzung), Test-Mix-Schätzung aus diesem OOF, `test_pred_distribution` |

**Erwartete Werte auf dem Case** (aus M3, M12, M14; Ensemble unter Signatur-CV nicht direkt gemessen → Schätzung):

| Zahl | Erwartung |
|---|---|
| Signatur-CV macro-F1 (Auswahlschema) | 0,905–0,92 |
| dup-aware CV macro-F1 | 0,955–0,962 |
| Test-Mix-Schätzung / versteckter Test | ~0,93 (Spanne 0,90–0,955) |
| DT(20) gleiche Folds | 0,85 (Signatur) / 0,90–0,93 (dup) |
| Dummy | 0,05 |

**Neue Abnahmeschwellen** (ersetzen ≥ 0,96/0,97 aus PLAN.md): dup-aware CV ≥ 0,955; Signatur-CV ≥ 0,90; beide > DT im selben Lauf.

**Laufzeit offizieller Case-Lauf** (`--budget 900 --n-jobs 4`, Maschine frei; Schätzung): Profil+Signatur 25 s · Baselines 21 s · P2 100 s · P1 290 s · Refit 100 s · dup-Zweitpass 100 s · Packaging 16 s ≈ **650 s**.

---

## 6. Agenten-Schicht

### 6.1 Rollen

| Agent | Wann | Input | Output | Fallback |
|---|---|---|---|---|
| Strategist | 1× nach PROFILE | `render_profile(profile)` (Pipe-Tabelle) + `default_strategy` als JSON + optional Data-Dictionary (≤ 90 Zeichen je Spalte) | `Strategy` (§3.3) | `policy.default_strategy` |
| Reviewer | ≤ 1× nach EVALUATE, nur wenn Budgetverbrauch ≤ 75 % | Ergebnis-Dict: cv macro-F1/std/bal. acc, Baselines, schlechteste 5 Klassen, Top-5-Verwechslungen, Top-8-Features, `test_pred_distribution`, Restbudget (~1,5–2k Tokens) | `Review` (§3.4) | `policy.default_review` (source=`rule`) |

Aktionsmenüs:
- Strategist: Spalten droppen (Grund aus Enum), Spalten als kategorisch erzwingen, Imbalance-Modus, Tuning an/aus.
- Reviewer: `accept` · `drop_columns` (1–5 Spalten) · `set_imbalance` · `enable_tuning`.

### 6.2 Prompts (Kurzfassung; Volltext aus `$W/agents/proto/automl/agents.py`, an D19 angepasst)

- **Gemeinsame Regeln** (an jeden System-Prompt): „Antworte mit genau EINEM JSON-Objekt, kein Markdown. Nur Spaltennamen aus dem Profil. Nur Werte aus dem Schema. Du siehst nie Rohdaten.“ + kompaktes JSON-Schema.
- **Strategist:** Rolle „Senior Data Scientist“. Aufgaben: (1) Identifikatoren, Leaks (Ergebnis-/Nachher-Spalten wie `*_result`, `*_assigned_to`, `final_*`, `confirmed_by`), redundante Spalten und Freitext droppen; (2) numerisch kodierte Kategorien markieren; (3) Imbalance wählen (Default `both`). Ändere nur, wo du widersprichst.
- **Reviewer:** „Akzeptiere oder schlage genau eine Aktion vor.“ Heuristiken im Prompt: Score > 0,995 → Leak-Verdacht, Top-Feature droppen; Minderheitsklassen-F1 < 0,6 → Imbalance-Aktion; Fold-Std > 0,03 → instabil, eher `accept`.

### 6.3 Ablauf `_ask()` (aus Proto)

```text
attempt 1 → complete_json → parse → pydantic (extra=forbid) → semantic_check
   ok → source=llm
   Inhaltsfehler → attempt 2 mit angehängtem Fehlertext → ok → source=llm_retry
   sonst / Transportfehler / kein Key / Budget leer → None → deterministischer Fallback (source=fallback)
danach immer: merge_with_guardrails (harte Drops, ≤ 50 % Drops) → repairs loggen
```

### 6.4 Reviewer-Gate (deterministisch, im Orchestrator)

1. Aktion anwenden → **nur `lgbm_p2`** neu auf **denselben Folds** trainieren (~100 s auf dem Case) — Präzisierung dieses Plans, damit das Gate bezahlbar bleibt.
2. Gepaarter Vergleich mit dem vorhandenen P2-OOF: Gewinn im Score D10 ≥ max(0,003; 0,5·Fold-Std) → Änderung für das Endmodell übernehmen (P1+P2 refit), sonst verwerfen und `"reverted: no significant gain"` loggen.
3. `set_imbalance` braucht kein Retraining (P1/P2-OOF existieren): direkt per Score vergleichen.

### 6.5 Provider-Adapter (`automl/llm.py` = agents-Proto + Cache)

```dotenv
LLM_PROVIDER=anthropic            # anthropic | openrouter | opencode | openai_compat | mock | none
LLM_MODEL=claude-haiku-5-5
ANTHROPIC_API_KEY=                # oder OPENROUTER_API_KEY / OPENCODE_API_KEY / LLM_API_KEY
# LLM_BASE_URL=https://opencode.ai/inference/anthropic/v1   # Claude über OpenCode Zen (unverifiziert)
LLM_MAX_CALLS=3
LLM_MAX_TOTAL_TOKENS=15000
LLM_MAX_OUTPUT_TOKENS=4000        # enthält Thinking-Tokens
LLM_TIMEOUT_S=60
LLM_EFFORT=low                    # leer = output_config weglassen (für Proxies)
```
- Keine `temperature` (Haiku 5.5 antwortet sonst mit 400). `complete_json` wirft nie.
- Cache: `runs/.cache/llm/<sha256(provider|model|system|user)>.json`; Cache-Treffer = 0 Tokens, `cached=true` im Ledger.
- Kein Key → `enabled=False`, 0 Calls, `errors=["llm_disabled"]`.

### 6.6 Kosten pro Lauf (Schätzung, chars/4 bis chars/3)

| Szenario | Input | Output (inkl. Thinking) | Haiku 5.5 ($0,10/$0,50 pro 1M) | Sonnet 5.5 ($2/$10) |
|---|---|---|---|---|
| Normal (Strategist + Reviewer) | ~4–5,3k | ~0,4k + ≤ 3k | ~0,001–0,003 $ | ~0,02–0,04 $ |
| Worst Case (3 Calls, Cap) | ≤ 15k Tokens gesamt | | < 0,01 $ | < 0,15 $ |
| `--no-llm` | 0 | 0 | 0 $ | 0 $ |

### 6.7 Abnahme

- `$PY -m pytest tests/test_agents.py -q` grün (portierte 24 Mock-Checks, angepasst auf D19: keine Doc-Writer-/Error-Doctor-Fälle mehr).
- Neuer Test: breast_cancer-Profil → `default_strategy` + Guardrails droppen 0 Features.
- `--no-llm`-Lauf: alle `decisions.jsonl`-Quellen ∈ {fallback, rule}.
- Mit echtem Key: ≤ 3 Calls, ≤ 15k Tokens, Kosten < 0,01 $ (Haiku), Strategist-Quelle `llm`.
- Ungültiger Key → Exit 0, Fehler in `decisions.jsonl`.

---

## 7. Generiertes Projekt & Tests

```text
output/<slug>_<run_id>/
├── model.joblib            # AutoMLModel (joblib compress=3; Case ~10 MB, Schätzung für 2 LGBM)
├── automl_runtime/         # mitkopiert; nötig zum Entpicklen
├── predict.py              # statisch: CLI + predict(df)
├── serve.py                # statisch, optional (nicht demoen)
├── metadata.json  metrics.json  model_card.md  README.md  requirements.txt
├── submission.csv          # wenn --test gegeben
├── MANIFEST.json           # sha256 je Datei
├── pytest.ini
└── tests/test_inference.py + tests/data/{sample_input.csv, expected_predictions.csv}
```

**predict.py-Vertrag**
```bash
python predict.py --input new.csv --output preds.csv [--proba]
# Exit 0 ok | 2 Schema-/Inputfehler (fehlende Spalte → Name auf stderr) | 1 unerwartet
```
```python
from predict import predict
out = predict(df, return_proba=False)   # DataFrame [id_column | row_index, <target>, (proba_<class>...)]
```
Fehlende Pflichtspalte → `SchemaError`; Extraspalten → ignoriert (Warnung); Reihenfolge egal; leere Eingabe → leere Ausgabe.

**Pickling-Lösung (Regeln R1–R3 + Guard):** R1: alles im Pickle stammt aus `automl_runtime` (inkl. `MeanEnsemble`). R2: `automl_runtime` importiert nur Allowlist-Pakete (AST-Test). R3: Packager kopiert `automl_runtime/` verbatim; `predict.py` setzt `sys.path.insert(0, HERE)`. Guard: isoliertes Laden in `python -I -B`, Abbruch wenn `automl` importiert wird.

**Die 18 generierten Tests:** Laden + Metadaten · Versionen (nur Warnung) · Golden-Predictions · Ausgabeschema/IDs · Labels ⊆ Train · Wahrscheinlichkeiten gültig · fehlende Spalte → klarer Fehler · Extraspalte ignoriert · Spaltenreihenfolge egal · unbekannte Kategorien · komplett leere Zeile · Müll in Zahl/Datum · typisiertes DF = String-DF · Einzelzeile/leer · deterministisch · Latenz < 2 s/1k Zeilen · CLI end-to-end · CLI fehlende Spalte → Exit 2.

**Änderung am Golden-Test (C24):** Labels nur vergleichen, wo der erwartete Top-2-Abstand > 1e-4; proba `atol=1e-5` (statt 1e-6).

**requirements.txt:** exakte `==`-Pins für numpy, pandas, scikit-learn, scipy, joblib + tatsächlich importierte Modell-Libs (lightgbm), ermittelt durch isoliertes Laden; `pytest>=8`. README nennt Python 3.13 und den Fallback „lokal neu trainieren“: `python -m automl run ...`.

---

## 8. Wiederverwendbarkeits-Testbett

Alles offline (openml.org ist blockiert). `benchmarks/testbed.py::load(name)` schreibt CSVs, damit der echte Nutzerpfad läuft. Prototyp-Daten liegen in `$W/packaging/datasets/`.

| Datensatz | Form | Testet | Budget | Referenz (packaging-Holdout, optimistisch) |
|---|---|---|---|---|
| case | 64.053 × 37, 16 Kl. | Imbalance, Datum, Duplikate, Signatur | 600 (final 900) | — |
| breast_cancer | 569 × 30, binär, keine ID | row_index-Pfad, keine Float-Drops | 120 | 0,965 vs DT 0,953 |
| wine | 178 × 13, 3 Kl. | sehr kleine Daten | 120 | 1,000 vs 0,771 |
| iris | 150 × 4, 3 Kl. | Spaltennamen mit Leerzeichen/Klammern | 120 | 1,000 vs 1,000 |
| digits | 1.797 × 64, 10 Kl., Int-Labels | Zahlen-Labels als String | 120 | 0,959 vs 0,865 |
| messy | 4.160 × 12, 6 Kl. (2 selten) | '007'-Codes, dt. Datum, Sentinel, '?' in Zahlen, Unicode-Labels | 120 | 0,907 vs 0,686 |
| messy_leak | messy + `leak_col` | Leak muss geflaggt und gedroppt werden | 120 | — |
| case_leaky (Demo) | Case + `final_routing_code`, `ticket_no` (`$W/agents/proto/train_leaky.csv`) | semantischer Leak (nur LLM) | 600 | — |

**Abnahmekriterien je Datensatz** (`benchmarks/run_testbed.py` schreibt `runs/summary.md`):
- A1 Exit 0 innerhalb des Budgets.
- A2 generiertes `pytest`: 18 passed.
- A3 CV macro-F1 ≥ DT − 0,01 **und** > Dummy + 0,2.
- A4 Submission gültig; wo Labels existieren, offizielles Test-macro-F1 innerhalb 0,05 der CV.
- A5 Profiler: messy → `record_uuid` = ID, `constant_col` gedroppt, `plant_code` kategorisch, `ship_date` Datum; messy_leak → `leak_col` `suspected_leak` und gedroppt; breast_cancer → 30/30 Features; case → kein Leak-Flag.
- A6 Alles auch mit `--no-llm`.
- A7 (nur mit Key) case_leaky: Strategist droppt `final_routing_code` (post_outcome/leakage) und `ticket_no` (identifier); `--no-llm` droppt sie nicht.

Befehl:
```bash
$PY -m benchmarks.run_testbed --datasets breast_cancer,wine,iris,digits,messy,messy_leak --budget 120 --no-llm
```

---

## 9. Ticket-Liste

Schätzung = Minuten mit Claude Code als Umsetzer, Mensch prüft. Jeder Abnahme-Befehl läuft im Repo-Root mit `$PY`.

| ID | Titel | Abh. | Min | Abnahme-Befehl |
|---|---|---|---|---|
| T00 | Repo-Hygiene: `.gitignore` ergänzen (`/data` ohne Slash, weil Symlink sonst getrackt wird; `!.env.example`, weil `.env.*` es sonst ignoriert), `AGENTS.md` (Verträge §3, Regeln R1–R3, Verbote: kein Pickle aus `automl.*`, keine Spaltennamen im Code, keine Keys), `DECISIONS.md` | – | 10 | `git check-ignore data runs output .env` listet alle 4; `git check-ignore .env.example` leer |
| T01 | Skeleton kopieren: `cp -r $W/engineering/skeleton/{automl,tests,scripts,Makefile,pyproject.toml,requirements.txt} .`; `cp $W/engineering/skeleton/.env.example . 2>/dev/null`; `ln -s /tmp/claude-0/s/740109407822/scratchpad/data data` | T00 | 15 | `$PY -m pytest tests -q` → 12 passed; `bash scripts/presubmit_scan.sh` → clean |
| T02 | Runtime tauschen: `$W/packaging/src/automl_runtime/` → `automl_runtime/`; `MeanEnsemble` ergänzen; `automl/runtime/` + `automl/features.py` löschen; `$W/packaging/tests/test_runtime_isolation.py` kopieren | T01 | 30 | `$PY -m pytest tests/test_runtime_isolation.py -q` grün; `grep -rn "automl.runtime" automl tests` leer |
| T03 | Packager + Templates: `$W/packaging/src/automl/packager.py`, `templates/project/*`, `$W/packaging/scripts/validate_submission.py` → `automl/`; alte `.j2`-Code-Templates löschen; Golden-Test-Härtung (C24) | T02 | 30 | Unit-Test baut Projekt für 300-Zeilen-messy; dort `pytest` → 18 passed |
| T04 | Trainer umbauen: AutoFeatures (Codes), Presets P1/P2, Dummy/DT, Guard D9, Fold-Regel (`choose_n_splits`), Mittelwert, Refit, `AutoMLModel` bauen | T02 | 60 | `$PY -m pytest tests/unit -q` grün; Trainer-Unit-Test auf breast_cancer: CV > DT − 0,01 |
| T05 | Evaluator: FPR je Klasse, macro FPR, `test_pred_distribution`, `official_parity` | T01 | 25 | Paritätstest gegen `data/baseline/evaluate.py`: Diff < 1e-6 |
| T06 | Orchestrator verdrahten (Stufen §3.1, metrics.json §3.5, Validator, Exit-Codes); E2E-Smoke anpassen | T03,T04,T05 | 30 | `$PY -m pytest tests/e2e -q` grün; **MVP-Lauf** (unten) Exit 0 |
| **CP1** | **14:45 MVP:** `$PY -m automl run --train data/data/train.csv --test data/data/test_features.csv --target contact --budget 600 --no-llm` | T06 | – | Exit 0; `python -m automl.validate_submission ...` Exit 0; generiertes pytest 18 passed; dup-CV ≥ 0,955 > DT. **Kopie von submission.csv sichern** |
| T07 | Profiler-Regeln D5 + `leakage.py` + Tests | T06 | 45 | `$PY -m pytest tests/test_profiler.py -q` (Kriterien §4.2) |
| T08 | `splitting.py` (Signatur, `make_folds`, Test-Mix) + Tests; Orchestrator nutzt es; dup-Zweitpass | T07 | 45 | `$PY -m pytest tests/test_splitting.py -q`; `$PY -m automl profile --train data/data/train.csv --test data/data/test_features.csv` zeigt den 4-Spalten-Schlüssel |
| T09 | Budget-Planer (Probe, P1-3-Fold-Fallback, `pick_threads`, Reserve) | T04 | 30 | messy mit `--budget 30` → Exit 0; Case mit `--budget 300` → Exit 0 < 330 s |
| T10 | LLM-Schicht: `llm.py` (+Cache), `agent_schemas.py` (D19), `agents.py` (`render_profile`, Strategist, Reviewer), `policy.py` (ID-Bugfix), Mock-Tests portieren | T06 | 60 | `$PY -m pytest tests/test_agents.py -q` grün; breast_cancer-Policy-Test: 0 Drops |
| T11 | Reviewer-Gate + Aktions-Handler (§6.4) | T10,T08 | 30 | Mock-Reviewer schlägt `drop_columns` vor → Gate verwirft bei < 0,003 Gewinn, `decisions.jsonl` enthält `reverted` |
| T12 | `cost.json`, `decisions.jsonl`, `summary.md` vervollständigen | T10 | 20 | Lauf mit `LLM_PROVIDER=mock` → beide Dateien vorhanden, Ledger zählt Calls |
| **CP2** | **16:45 Phase 2:** Case-Lauf mit Signatur + (Mock oder echtem) LLM Exit 0; metrics.json hat `cv.scheme=sgkf_signature`, `dup_aware_macro_f1`, `test_mix_estimate` | T07–T12 | – | Werte in den Spannen von §5 |
| T13 | Testbett: `make_messy`, `testbed.py`, `run_testbed.py`, Leak-Datensätze; Sweep laufen lassen | T06 (T10 für A7) | 40 + Laufzeit ~15 | `runs/summary.md`: alle A1–A6 ✓ |
| T14 | Echter LLM-Smoke (sobald Key da): 1 Strategist-Call auf case_leaky, 1 voller Lauf | T10 | 15 | A7 ✓; `cost.json` ≤ 3 Calls, < 0,01 $ |
| T15 | Finaler Case-Lauf `--budget 900 --n-jobs 4` (Maschine frei!), Tag `v1.0`, Kommando in README | CP2, T13 | 20 (Lauf ~11 min) | Validator Exit 0; Parität ok; `git tag v1.0` |
| T16 | README (Quickstart, Abgabe-Kommando, Python 3.13), frischer-venv-Test des generierten Projekts | T15 | 30 | `python -m venv /tmp/fv && /tmp/fv/bin/pip install -r output/<proj>/requirements.txt && cd output/<proj> && /tmp/fv/bin/python -I -m pytest -q` → 18 passed |
| T17 | Grafiken `scripts/make_figures.py` (Baselines-vs-wir mit 3 CV-Zahlen, per-Klasse-F1, Testbett-Matrix, Kosten/Laufzeit) | T15 | 30 | 4 PNGs in `pitch/` |
| T18 | Folien (7 + 2 Backup) | T17 | 45 | Probelauf ≤ 5:45 |
| T19 | Demo-Skript + Backup-Aufnahme | T13 | 20 | `pitch/demo_backup.mp4` spielt < 90 s |
| T20 | Final-QA: frischer Klon, `pytest -q`, Scan, `git ls-files data runs output` leer, Push, Abgabe | alle | 20 | Checkliste §14 |
| T21 | *(optional, zuerst streichen)* `--tune` Optuna | T09 | 40 | übernimmt nur bei ≥ +0,003 auf 5 Folds |
| T22 | *(optional)* verschachtelte Klassenskalierung / binäre Schwelle | T08 | 20 | Gate D11 im Log sichtbar |

**Kritischer Pfad:** T00 → T01 → T02 → T04 → T06 (CP1) → T07 → T08 → T11 → CP2 → T15 → T17 → T18 → T20. T03/T05 parallel zu T04; T09/T10/T12/T13 parallel zu T07/T08.

**MVP-Schnittlinie:** T00–T06 = abgabefähig (deterministisch, Row-Hash-CV, gültige Submission, generiertes Projekt mit 18 Tests). Alles darunter ist Bonus in dieser Priorität: T08 (ehrliche CV) > T10 (Agenten) > T13 (Testbett) > T11/T12 > T09 > T21/T22.

**Kürzungsreihenfolge bei Verzug:** T21 → T22 → Test-Mix-Schätzung → Adversarial-AUC → Reviewer-LLM (nur Regel) → dup-Zweitpass → iris/digits aus Testbett → Live-Demo (nur Video).

---

## 10. Zeitplan 12:30–20:00

Arbeitsmodell: Teamlead + 2 Claude-Code-Sitzungen. Ab 14:45 zweite Sitzung in eigenem Worktree (`git worktree add ../wt-agents -b feat/agents`), die nur `automl/llm.py`, `agent_schemas.py`, `agents.py`, `policy.py`, `tests/test_agents.py` anfasst → kaum Konflikte. **Regel: immer nur ein Case-Lauf gleichzeitig; Sitzung B testet nur mit kleinen Datensätzen.**

| Zeit | Sitzung A (Kern) | Sitzung B (Agenten/Produkt) | Teamlead | Checkpoint |
|---|---|---|---|---|
| 12:30–13:00 | T00, T01, T02 | – | Plan lesen, Office-Hours-Fragen drucken | 13:00: `pytest` 12 passed |
| 13:00–13:30 | T03, T05 | – | **Office Hours** (§13), Antworten in `DECISIONS.md` | 13:30: Provider + Bewertungsmodus klar |
| 13:30–14:45 | T04, T06, MVP-Lauf | – | Abnahmen ausführen, Key in `.env` (falls vorhanden) | **14:45 CP1 GO/NO-GO:** gültige submission.csv? NEIN → bis 15:30 nur Bugfix, T10 startet erst danach, T11/T21/T22 gestrichen |
| 14:45–16:45 | T07, T08, T09 | T10, T12, dann T11 (nach Merge von T08) | Merges (nach jedem grünen Ticket), Folien-Gerüst | **16:45 CP2:** Signatur-CV + Agenten (Mock oder echt) laufen. NEIN → Signatur-Teil behalten, Reviewer = Regel |
| 16:30 | | T14 falls Key da | | Kein Key bis 16:30 → Policy-only, ehrlich als „LLM-ready, Mock-getestet“ kommunizieren |
| 16:45–17:30 | Fixes aus Sweep | T13 Testbett (kleine Datensätze) | Ergebnisse in `runs/summary.md` prüfen | 17:25: Testbett grün |
| 17:30–18:00 | **T15 finaler Case-Lauf** (keine andere Last!) | T16 README, T19 Demo-Skript | Leak-Demo proben | **18:00 FREEZE**, Tag `v1.0` |
| 18:00–18:45 | T17 Grafiken | T19 Aufnahme | T18 Folien | Nur noch Bugfixes, jeder Fix → neuer Tag `v1.0.x` + Validator |
| 18:45–19:15 | – | – | Probelauf #1 (gestoppt) | ≤ 5:45 |
| 19:15–19:40 | T20 Final-QA | | Abgabe | **19:40 ABGEGEBEN** |
| 19:40–20:05 | | | Probelauf #2, Laptop/Beamer | |

---

## 11. Risiken & Gegenmaßnahmen (Top 10)

| # | Risiko (W × Auswirkung) | Gegenmaßnahme |
|---|---|---|
| 1 | Integration der Prototypen dauert zu lang (hoch × fatal) | Ein Rückgrat (Skeleton), Module in fester Reihenfolge tauschen, Signaturen behalten; hartes CP1 14:45, sonst Phase 2 stoppen |
| 2 | CV im Pitch überverkauft (hoch × hoch) | Drei Zahlen berichten (Signatur, dup, Test-Mix) + Klassenhäufigkeits-Diagnose (M5); als Feature verkaufen: „System hat den Test-Split rekonstruiert“ |
| 3 | Kein LLM-Key zur Laufzeit (mittel-hoch × mittel) | `--no-llm` ist vollwertig; um 13:00 fragen; api.anthropic.com erreichbar; ab 16:30 Policy-only, ehrlich |
| 4 | CPU-Konkurrenz beim finalen Lauf/Demo (mittel × hoch) | Ein Case-Lauf gleichzeitig; `pick_threads`; Demo auf messy mit Budget 60; Backup-Video |
| 5 | Pickle/Vendoring bricht bei der Jury (mittel × hoch) | R1/R2, Isolations-Guard, frischer-venv-Test (T16); `MeanEnsemble` in `automl_runtime` |
| 6 | Profiler-Regeln löschen gute Features auf neuen Daten (mittel × mittel) | ID-Bugfix (M26), Near-Constant per Zeilenzahl; Testbett-Check breast_cancer 30/30 |
| 7 | Finaler Lauf sprengt das Budget (mittel × mittel) | Probe-Planer, P1 notfalls 3 Folds, `--budget 900`, Start 17:30 nicht später |
| 8 | Echtes LLM-Verhalten ungetestet (mittel × mittel) | Ein echter Call je Agent sobald Key da (T14); Mock deckt Retry/Fallback ab; Leak-Demo mit echtem Modell proben |
| 9 | Rauschen bei seltenen Klassen kippt Entscheidungen (hoch × niedrig-mittel) | Gate D10 mit gepaarten Folds; nie auf einem Fold auswählen |
| 10 | Secrets oder Case-Daten committed (niedrig × fatal) | T00 `.gitignore`-Fix (Symlink!), `scripts/presubmit_scan.sh` vor jedem Push, `git ls-files data runs output` leer |

---

## 12. Pitch (6 Minuten)

| Min | Inhalt | Visual |
|---|---|---|
| 0:00–0:40 | Problem: 16 Kontakt-Routen, Klassen mit nur 29 Beispielen; jeder neue Datensatz kostet sonst Wochen. Unsere Antwort: **ein Kommando** | Klassenverteilung (log) |
| 0:40–1:30 | Architektur: Profiler → Strategist (LLM) → Training → Reviewer (LLM) → Packager. LLM sieht ~1,5k Tokens Statistik, nie Zeilen; Schema + Fallback | Architekturdiagramm §3.1 |
| 1:30–2:40 | **Live-Demo** auf ungesehenen Daten (messy, Budget 60) → Projekt, 18 Tests grün, Vorhersage | Terminal |
| 2:40–3:30 | **Agenten-Beweis:** Leak-Demo — Statistik sieht nichts (F1 0,28), Strategist droppt `final_routing_code` + `ticket_no` per Name; Kill-Switch `--no-llm` zeigt den Unterschied in `decisions.jsonl` | Diff-Folie |
| 3:30–4:20 | Qualität ehrlich: Dummy 0,05 · DT (gleiche Folds) · wir — drei CV-Zahlen; „System hat den gruppierten Test-Split selbst erkannt (73 % neue SKU-Wellen)“; erwarteter Test ~0,93 (0,90–0,955); per-Klasse-F1 + FPR | Balken + Tabelle |
| 4:20–5:00 | Wiederverwendbarkeit: 7 Datensätze, 0 Codeänderungen, 0 Eingriffe, alle Tests grün | Testbett-Matrix |
| 5:00–5:30 | Kosten & Zuverlässigkeit: 2 Calls, ~0,002 $, Laufzeit je Stufe, Exit-Codes, LLM aus = gleiche Pipeline für 0 $ | cost.json |
| 5:30–6:00 | Nutzen für Capgemini + nächste Schritte (MLflow, Drift-Checks, Regression) | Schluss |

**Demo-Skript (`pitch/demo.sh`, CPU frei, Schrift 18 pt, Imports vorgewärmt):**
```bash
$PY -m automl run --train benchmarks/data/messy/train.csv --test benchmarks/data/messy/test.csv --budget 60
ls output/messy_*/
cd output/messy_*/ && $PY -m pytest -q && $PY predict.py --input ../../benchmarks/data/messy/test.csv --output /tmp/p.csv && head -3 /tmp/p.csv
cat ../../runs/*-messy/cost.json
```
Leak-Demo: vorab berechnete Läufe `case_leaky` mit/ohne LLM zeigen (`decisions.jsonl` nebeneinander) — nicht live trainieren. **Backup:** hängt der Live-Lauf > 20 s → sofort Video `pitch/demo_backup.mp4`. Pfade an das tatsächliche Testbett-Layout anpassen (T19).

**Erwartbare Jury-Fragen**
- *Wo ist das Agentische?* Zwei Agenten entscheiden (Spalten, Imbalance) und prüfen (accept/refine); jede Entscheidung validiert und geloggt; Mathe bewusst deterministisch.
- *Halluzinationen?* Unbekannte Spalten → Retry → Policy; Target nie droppbar; ≤ 50 % Drops; Run bricht nie wegen des LLM.
- *Warum nicht 0,96?* Weil der Test-Split neue SKU-Wellen enthält; wir zeigen die ehrliche Schätzung statt der optimistischen.
- *Warum kein Optuna?* Gemessen: +0,0005 macro-F1 über 5 Folds — Rauschen; Tuning als Preset eingefroren, `--tune` optional.
- *FPR?* Pro Klasse One-vs-Rest + macro FPR in metrics.json; binär: Schwelle optional.
- *Datenschutz?* Nur Aggregate gehen ans LLM; `--no-llm` vollständig offline.
- *Skalierung?* Budget-Planer mit Probe, Thread-Begrenzung, 3-Fold-Fallback bei > 500k Zeilen.

---

## 13. Fragen für die Office Hours 13:00 (in dieser Reihenfolge)

1. Wird der versteckte Test aus unserer `submission.csv` (row_id,contact) bewertet? Gibt es ein Leaderboard, wie viele Abgaben?
2. Welcher Schlüssel definiert „related SKU-wave records“ im Split? (Unsere Rekonstruktion: wave + SKU-Aktivierungsdatum + Menge + Verpackungsrevision.)
3. Lassen Sie unseren Workflow auf anderen Datensätzen laufen? Welche Schnittstelle, mit oder ohne Testdatei, welches Zeitlimit und welche Hardware?
4. Welcher LLM-Zugang wird gestellt (OPENCODE_API_KEY über HTTP, Anthropic-Key, OpenRouter)? Werden Token-Kosten gemessen oder selbst berichtet? Zählen Build-Zeit-Tokens der Coding-Agenten?
5. Wie ist FPR für 16 Klassen definiert und wie stark gewichtet?
6. Welche Deliverables (Repo-Zugang, Folien, Aufnahme)? Dürfen Vorhersagen und das Modell committed werden?

Antworten sofort in `DECISIONS.md`; sie entscheiden §15.

---

## 14. Definition of Done / Abgabe-Checkliste

- [ ] `submission.csv`: 15.944 Zeilen, Header `row_id,contact`, Validator Exit 0, erzeugt vom Tool selbst am Tag `v1.0` (Kommando steht im README)
- [ ] Offizielle Parität: `official_parity.max_abs_diff < 1e-6` in metrics.json
- [ ] metrics.json: Auswahl-CV, `dup_aware_macro_f1`, Baselines auf gleichen Folds, per-Klasse F1/FPR, `test_pred_distribution`; Case: dup-CV ≥ 0,955, Signatur-CV ≥ 0,90, beide > DT
- [ ] Ein Kommando läuft mit LLM und mit `--no-llm` (Exit 0)
- [ ] ≤ 3 LLM-Calls, `cost.json` mit Tokens und $, LLM sieht keine Rohdaten
- [ ] Generiertes Projekt: 18 passed, auch im frischen venv
- [ ] Testbett: ≥ 6 Datensätze in `runs/summary.md`, A1–A6 ✓
- [ ] Repo: `pytest -q` grün in < 60 s; README-Quickstart in frischem Klon verifiziert
- [ ] Keine Secrets/Daten: `bash scripts/presubmit_scan.sh` clean, `git ls-files data runs output` leer, nur `.env.example`
- [ ] Folien (7 + 2 Backup) ≤ 5:45, Zahlen nur aus `v1.0`, Backup-Video offline abspielbar
- [ ] Abgegeben bis 19:40 über den geforderten Kanal; Repo-Link aus Inkognito getestet

---

## 15. Offene Entscheidungen für das Team

1. **LLM-Provider und Modell** (nach 13:00): Haiku 5.5 direkt bei Anthropic (Default, erreichbar) vs. OpenCode-Zen (Endpunkt unverifiziert) vs. kostenloses Zen-Modell (0 $, weniger zuverlässig). Optional Sonnet nur für den Strategist (~10–20× teurer, bessere Leak-Erkennung).
2. **Welche CV ist das Auswahlschema?** Bestätigt der Case-Owner den SKU-Wellen-Schlüssel → Signatur-CV (Default dieses Plans). Sagt er „exakte Duplikate“ → Row-Hash-CV. Davon hängt die Headline-Zahl ab.
3. **Was wird committed?** `submission.csv` und/oder `output/` (model.joblib ~10 MB) oder nur Code + Befehl zum Regenerieren (Daten-Vertraulichkeit).
4. **Data Dictionary an den Strategist?** (+~1k Tokens, deutlich bessere semantische Leak-Erkennung; muss optional bleiben.)
5. **Budget des offiziellen Laufs:** 900 s (Qualität, P1 mit 5 Folds) vs. 600 s (Laufzeit wird mitbewertet).
6. **Teamgröße:** solo + 2 Sitzungen (Zeitplan §10) oder 3 Personen (dann P1 Kern-ML, P2 Agenten/Plattform, P3 Packaging/Testbett/Pitch; gleiche Checkpoints, Folien ab 16:00).
7. **`serve.py` behalten?** Kostet nichts, wird aber nicht gezeigt.
