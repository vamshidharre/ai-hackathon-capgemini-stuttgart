import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("no_llm", [True, False], ids=["no-llm", "missing-key"])
def test_synthetic_walkthrough(tmp_path, no_llm):
    rows = []
    for label, count in (("primary", 75), ("secondary", 32), ("rare", 6)):
        for example in range(count):
            rows.append({
                "record_key": f"example-{len(rows)}",
                "segment": label if example else None,
                "group_number": example // 2,
                "event_date": f"2001-02-{1 + len(rows) % 28:02d}",
                "expiry": "2099-12-31" if example % 2 else "2001-03-01",
                "constant_value": "fixed",
                "label": label,
            })
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(train, index=False)
    pd.DataFrame(rows[:3]).drop(columns="label").assign(
        record_key=["001", "002", "003"], segment=["new", None, "primary"],
    ).to_csv(test, index=False)
    out = tmp_path / "generated"
    if no_llm:
        command = [sys.executable, "-m", "orchestrator.main", "--no-llm"]
    else:
        command = [sys.executable, "-c",
                   "import orchestrator.main as cli; cli.load_key = lambda: None; cli.main()"]
    result = subprocess.run(
        [
            *command,
            "--data", str(train), "--target", "label", "--test", str(test),
            "--mode", "full", "--force-model", "lgbm", "--out", str(out),
        ],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=55,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout
    assert {path.name for path in out.iterdir()} >= {
        "model.joblib", "automl_runtime", "feature_plan.json", "predict.py", "requirements.txt",
        "metrics.json", "model_card.md", "README.md", "predictions.csv", "tests",
    }
    plan = json.loads((out / "feature_plan.json").read_text(encoding="utf-8"))
    assert plan["id_column"] == "record_key"
    assert plan["columns"]["event_date"]["transform"] == "date_to_days"
    assert plan["columns"]["segment"]["textual"]
    predictions = pd.read_csv(out / "predictions.csv", dtype="string")
    assert predictions["record_key"].tolist() == ["001", "002", "003"]
    assert set(predictions["label"]) <= {"primary", "secondary", "rare"}
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_splits"] == 5
    assert metrics["folds_evaluated"] == 5
    assert metrics["models"].keys() == {"lightgbm", "decision_tree", "dummy"}
    assert metrics["models"]["lightgbm"]["macro_f1"]["mean"] < metrics["models"]["decision_tree"]["macro_f1"]["mean"]
    assert metrics["candidate"] == "decision_tree"
    assert metrics["decision"]["promoted_gate_passed"]
    assert metrics["decision"]["family"] == "decision_tree"
    log_line = next(line for line in result.stdout.splitlines() if line.startswith("Run log: "))
    log_path = ROOT / log_line.removeprefix("Run log: ")
    run_log = json.loads(log_path.read_text(encoding="utf-8"))
    oof = pd.read_csv(log_path.with_name("oof_predictions.csv"))
    assert len(oof) == len(rows)
    assert oof["source_index"].is_unique and set(oof["fold"]) == set(range(1, 6))
    assert oof["actual"].tolist() == [rows[index]["label"] for index in oof["source_index"]]
    assert oof.filter(like="probability:").idxmax(axis="columns").str.split(":").str[1].equals(oof["predicted"])
    cost = metrics["cost"]
    assert run_log["llm_mode"] == ("disabled" if no_llm else "credential_missing")
    assert set(run_log["agents"].values()) == {"fallback"}
    assert cost == run_log["cost"]
    assert cost["cpu_seconds"] > 0
    assert cost["peak_memory_mb"] > 0
    assert cost["cpu_cores"] > 0
    assert cost["compute_cost_eur_estimate"] > 0
    assert cost["total_cost_eur_estimate"] == cost["compute_cost_eur_estimate"]
    assert cost["stages"].keys() == run_log["stage_seconds"].keys()
    assert cost["stages"]["cross_validate"]["cpu_seconds"] > 0
    llm = cost["llm"]
    zero_usage = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_eur": 0.0}
    assert {key: llm[key] for key in zero_usage} == zero_usage
    assert llm["per_agent"] == dict.fromkeys(run_log["agents"], zero_usage)
    assert "## Cost of this run" in (out / "model_card.md").read_text(encoding="utf-8")
