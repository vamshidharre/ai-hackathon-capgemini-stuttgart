"""End-to-end: CLI run on a 600-row messy dataset, no LLM. Must finish < 60 s."""
import json
import subprocess
import sys
import time
from pathlib import Path


def test_cli_run_no_llm(messy_csv, tmp_path):
    train, test = messy_csv
    t = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "automl", "run", "--train", str(train), "--test", str(test),
                        "--budget", "60", "--no-llm", "--runs-dir", str(tmp_path / "runs"),
                        "--out-dir", str(tmp_path / "out"), "--run-id", "smoke", "--quiet"],
                       capture_output=True, text=True, timeout=120, cwd=Path(__file__).parents[2])
    wall = time.perf_counter() - t
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["status"] == "success" and out["macro_f1"] > 0.3
    run = tmp_path / "runs" / "smoke"
    for f in ("config.json", "env.json", "log.jsonl", "profile.json", "strategy.json", "train_result.json",
              "review.json", "package.json", "cost.json", "summary.md", "model.joblib"):
        assert (run / f).is_file(), f
    events = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert {"run_start", "stage_start", "stage_end", "fallback", "run_end"} <= {e["event"] for e in events}
    proj = Path(out["project_dir"])
    sub = (proj / "submission.csv").read_text().splitlines()
    assert sub[0] == "row_id,label" and len(sub) == 51
    assert json.loads((run / "package.json").read_text())["tests_passed"] is True
    assert wall < 60, wall


def test_cli_bad_target_exit_3(messy_csv, tmp_path):
    train, _ = messy_csv
    r = subprocess.run([sys.executable, "-m", "automl", "run", "--train", str(train), "--target", "nope",
                        "--no-llm", "--runs-dir", str(tmp_path / "runs"), "--quiet"],
                       capture_output=True, text=True, timeout=60, cwd=Path(__file__).parents[2])
    assert r.returncode == 3


def test_cli_single_class_exit_3(tmp_path):
    p = tmp_path / "one.csv"
    p.write_text("a;b;y\n1;2;x\n3;4;x\n5;6;x\n")
    r = subprocess.run([sys.executable, "-m", "automl", "run", "--train", str(p), "--target", "y", "--no-llm",
                        "--runs-dir", str(tmp_path / "runs"), "--quiet"],
                       capture_output=True, text=True, timeout=60, cwd=Path(__file__).parents[2])
    assert r.returncode == 3, r.stderr
