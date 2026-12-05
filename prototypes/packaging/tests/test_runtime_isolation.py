"""Source-repo guard: automl_runtime must be self-contained (it is vendored into every generated project)."""
import ast
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "src" / "automl_runtime"
ALLOWED = {"__future__", "itertools", "re", "warnings", "math", "json", "typing", "dataclasses",
           "numpy", "pandas", "sklearn", "scipy", "lightgbm", "xgboost", "catboost"}


def test_runtime_imports_only_allowed_packages():
    bad = []
    for f in RUNTIME.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:          # relative import inside automl_runtime: fine
                    continue
                mods = [node.module]
            else:
                continue
            bad += [f"{f.name}: {m}" for m in mods if m.split(".")[0] not in ALLOWED]
    assert not bad, f"automl_runtime must not import: {bad}"
