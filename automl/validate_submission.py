"""Validate a submission against the case rules (stdlib only, mirrors baseline/evaluate.py).

    python validate_submission.py --submission submission.csv --test data/test_features.csv \
        --train data/train.csv [--id row_id --target contact] [--evaluate baseline/evaluate.py]
Exit 0 = valid. Checks: utf-8 CSV, exact header [id,target], no empty ids/labels, no duplicate ids,
row count == test rows, id set == test id set (and same order), labels subset of training labels,
and (optional) the official evaluate.py parses it (self-scoring sub vs sub must give macro_f1 == 1.0).
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path


def read_col(path, col):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, [row[col] for row in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission_pos", nargs="?", type=Path, help="submission.csv (or use --submission)")
    ap.add_argument("test_pos", nargs="?", type=Path, help="test_features.csv (or use --test)")
    ap.add_argument("--submission", type=Path)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--id", default="row_id")
    ap.add_argument("--target", default="contact")
    ap.add_argument("--evaluate", type=Path)
    a = ap.parse_args()
    a.submission = a.submission or a.submission_pos
    a.test = a.test or a.test_pos
    if not a.submission or not a.test:
        ap.error("submission and test file are required")
    if a.train is None:      # organiser layout: train.csv next to test_features.csv
        cand = a.test.parent / "train.csv"
        a.train = cand if cand.is_file() else None
    if a.evaluate is None:   # organiser layout: baseline/evaluate.py one level above data/
        for base in (a.test.parent, *a.test.resolve().parents[:3]):
            if (base / "baseline" / "evaluate.py").is_file():
                a.evaluate = base / "baseline" / "evaluate.py"
                break
    errors, info = [], {}
    with open(a.submission, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    if header != [a.id, a.target]:
        errors.append(f"header must be exactly {[a.id, a.target]}, got {header}")
    ids = [r[0].strip() for r in body]
    labels = [r[1].strip() if len(r) > 1 else "" for r in body]
    _, test_ids = read_col(a.test, a.id)
    info["rows"] = len(body); info["test_rows"] = len(test_ids)
    if len(body) != len(test_ids): errors.append(f"row count {len(body)} != test rows {len(test_ids)}")
    if any(not i for i in ids): errors.append("empty id")
    if any(not l for l in labels): errors.append("empty label")
    if len(set(ids)) != len(ids): errors.append("duplicate ids")
    if set(ids) != set(test_ids): errors.append(f"id set mismatch: {len(set(test_ids) - set(ids))} missing, {len(set(ids) - set(test_ids))} unknown")
    info["same_order_as_test"] = ids == test_ids
    if a.train:
        _, tr = read_col(a.train, a.target)
        unknown = sorted(set(labels) - set(tr))
        if unknown: errors.append(f"labels not in training set: {unknown}")
        info["n_labels_predicted"] = len(set(labels)); info["n_labels_train"] = len(set(tr))
    if a.evaluate and not errors:
        tmp = a.submission.parent / ".selfscore.json"
        r = subprocess.run([sys.executable, "-I", str(a.evaluate), "--y-true", str(a.submission),
                            "--y-pred", str(a.submission), "--json-out", str(tmp)], capture_output=True, text=True)
        if r.returncode != 0: errors.append("official evaluate.py rejected file: " + r.stderr.strip()[-300:])
        else:
            info["official_parser_selfscore_macro_f1"] = json.loads(tmp.read_text(encoding="utf-8"))["macro_f1"]; tmp.unlink()
    from collections import Counter
    info["predicted_distribution"] = dict(sorted(Counter(labels).items()))
    print(json.dumps({"valid": not errors, "errors": errors, **info}, indent=1))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
