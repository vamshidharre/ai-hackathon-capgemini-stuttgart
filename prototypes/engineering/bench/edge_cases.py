"""Run the CLI on edge-case datasets; record exit code, status, wall, fallbacks."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
SK = "/tmp/claude-0/s/740109407822/scratchpad/work/engineering/skeleton"
sys.path.insert(0, SK)
from tests.conftest import make_messy
D = Path(sys.argv[1]); D.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
cases = {}
m = make_messy(800)
m.to_csv(D / "semicolon_cp1252.csv", sep=";", index=False, encoding="cp1252"); cases["semicolon_cp1252"] = ("semicolon_cp1252.csv", "label", None)
t = m.copy(); t.loc[rng.random(len(t)) < 0.1, "label"] = np.nan; t.to_csv(D / "target_nan.csv", index=False); cases["target_nan"] = ("target_nan.csv", "label", None)
b = load_breast_cancer(as_frame=True).frame; b.to_csv(D / "breast_cancer.csv", index=False); cases["all_numeric_binary"] = ("breast_cancer.csv", "target", None)
i = load_iris(as_frame=True).frame; i.to_csv(D / "iris.csv", index=False); cases["iris_int_target_autodetect"] = ("iris.csv", None, None)
h = m.copy(); h["free_text"] = [" ".join(rng.choice(["lorem", "ipsum", "dolor", "sit", "amet", "foo", "bar"], 8)) + f" #{k}" for k in range(len(h))]; h.to_csv(D / "text_col.csv", index=False); cases["high_card_text"] = ("text_col.csv", "label", None)
s = m.copy(); s.loc[0, "label"] = "SINGLETON"; s.to_csv(D / "singleton_class.csv", index=False); cases["singleton_class"] = ("singleton_class.csv", "label", None)
bo = m.copy(); bo["label"] = bo["num"].fillna(0) > 0; bo.to_csv(D / "bool_target.csv", index=False); cases["bool_target"] = ("bool_target.csv", "label", None)
(D / "empty.csv").write_text(""); cases["empty_file"] = ("empty.csv", None, None)
(D / "header_only.csv").write_text("a,b,label\n"); cases["header_only"] = ("header_only.csv", "label", None)
te = m.drop(columns=["label", "num"]).head(40).copy(); te["cat"] = "UNSEEN"; te.to_csv(D / "test_missing_col.csv", index=False)
cases["test_missing_col_unseen_cat"] = ("semicolon_cp1252.csv", "label", "test_missing_col.csv")
dup = pd.concat([m] * 3, ignore_index=True); dup.to_csv(D / "dups.csv", index=False); cases["heavy_duplicates"] = ("dups.csv", "label", None)
res = {}
for name, (f, tgt, test) in cases.items():
    cmd = [sys.executable, "-m", "automl", "run", "--train", str(D / f), "--budget", "45", "--no-llm", "--quiet",
           "--runs-dir", str(D / "runs"), "--out-dir", str(D / "out"), "--run-id", name, "--n-jobs", "2"]
    if tgt: cmd += ["--target", tgt]
    if test: cmd += ["--test", str(D / test)]
    t0 = time.perf_counter(); r = subprocess.run(cmd, capture_output=True, text=True, cwd=SK, timeout=300)
    out = {}
    try: out = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: pass
    rs = D / "runs" / name / "run_summary.json"
    fb = json.loads(rs.read_text())["fallbacks"] if rs.exists() else None
    err = ""
    sm = D / "runs" / name / "summary.md"
    if sm.exists():
        for line in sm.read_text().splitlines():
            if line.startswith("**Error"): err = line[:160]
    res[name] = {"exit": r.returncode, "status": out.get("status"), "macro_f1": out.get("macro_f1"), "wall_s": round(time.perf_counter() - t0, 1), "error": err or r.stderr[-200:]}
    print(name, res[name], flush=True)
json.dump(res, open(D / "edge_results.json", "w"), indent=1)
