import sys, time, json, subprocess
PY = sys.executable
mods = ["numpy", "pandas", "sklearn", "sklearn.ensemble", "sklearn.model_selection", "lightgbm", "optuna", "pydantic", "jinja2", "joblib", "xgboost", "catboost", "openai", "anthropic", "httpx"]
res = {}
base = None
for m in ["pass"] + mods:
    code = "pass" if m == "pass" else f"import {m}"
    ts = []
    for _ in range(3):
        t = time.perf_counter(); subprocess.run([PY, "-I", "-c", code], check=True); ts.append(time.perf_counter() - t)
    res[m] = round(min(ts), 3)
print(json.dumps(res, indent=1))
