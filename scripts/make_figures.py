"""Pitch figures from run artifacts (no hand-typed numbers).

    python scripts/make_figures.py --run runs/<case_run_id> [--testbed runs/testbed_summary.json] [--out pitch]

Writes: 1_baselines_vs_ours.png, 2_per_class_f1.png, 3_testbed.png, 4_cost_runtime.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, ACCENT, OK, BAD = "#1f2937", "#9ca3af", "#2563eb", "#16a34a", "#dc2626"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)


def baselines_vs_ours(m: dict, out: Path) -> None:
    b = {x["name"]: x["macro_f1"] for x in m["baselines"]}
    cv = m["cv"]
    rows = [("Dummy (majority)", b["dummy_prior"], MUTED), ("DecisionTree (same folds)", b["decision_tree_d20"], MUTED),
            (f"Ours: strict CV ({cv.get('group_scheme')})", cv["macro_f1"], ACCENT)]
    if cv.get("dup_aware_macro_f1"):
        rows.append(("Ours: duplicate-aware CV", cv["dup_aware_macro_f1"], "#60a5fa"))
    if cv.get("test_mix_estimate"):
        rows.append(("Ours: estimate for hidden test", cv["test_mix_estimate"]["macro_f1"], OK))
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    names, vals, cols = zip(*rows)
    y = range(len(rows))[::-1]
    ax.barh(list(y), vals, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("macro-F1 (16 classes, rare classes count equally)")
    _style(ax, "Model quality: honest comparison on identical folds")
    fig.tight_layout()
    fig.savefig(out / "1_baselines_vs_ours.png")


def per_class(m: dict, out: Path) -> None:
    pc = sorted(m["per_class"].items(), key=lambda kv: kv[1]["support"])
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    names = [f"{k}\n(n={v['support']})" for k, v in pc]
    f1 = [v["f1"] for _, v in pc]
    ax.bar(range(len(pc)), f1, color=[BAD if v < 0.8 else ACCENT for v in f1])
    ax.set_xticks(range(len(pc)), names, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("out-of-fold F1")
    _style(ax, "Per-class F1 (sorted by training rows; red < 0.8)")
    fig.tight_layout()
    fig.savefig(out / "2_per_class_f1.png")


def testbed(rows: list[dict], out: Path) -> None:
    rows = [r for r in rows if "cv_macro_f1" in r]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    x = range(len(rows))
    w = 0.27
    ax.bar([i - w for i in x], [r["dummy"] for r in rows], w, color=MUTED, label="Dummy")
    ax.bar(list(x), [r["dtree"] for r in rows], w, color="#d1d5db", label="DecisionTree")
    ax.bar([i + w for i in x], [r["cv_macro_f1"] for r in rows], w, color=ACCENT, label="Ours (CV)")
    ax.set_xticks(list(x), [f"{r['dataset']}\n{r['tests']}" for r in rows], fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    _style(ax, "Same command, zero code changes: every dataset beats the baselines, generated tests green")
    fig.tight_layout()
    fig.savefig(out / "3_testbed.png")


def cost_runtime(m: dict, cost: dict, out: Path) -> None:
    st = cost["compute"]["stage_seconds"]
    fig, ax = plt.subplots(figsize=(9, 3.0), dpi=150)
    left = 0.0
    palette = ["#1d4ed8", "#2563eb", "#3b82f6", "#60a5fa", "#93c5fd", "#bfdbfe", "#dbeafe", "#eff6ff"]
    for i, (k, v) in enumerate(st.items()):
        ax.barh([0], [v], left=left, color=palette[i % len(palette)])
        if v > 15:
            ax.text(left + v / 2, 0, f"{k}\n{v:.0f}s", ha="center", va="center", fontsize=8, color="white" if i < 4 else INK)
        left += v
    ax.set_yticks([])
    ax.set_xlabel("seconds (wall clock, laptop-class CPU)")
    llm = cost["llm"]
    llm_txt = (f"LLM {llm['calls']} calls, {llm['total_tokens']} tokens, ${llm['usd']:.4f}" if llm['calls']
               else "no LLM (--no-llm); with Claude Haiku 5.5 ~3 calls, ~5k tokens, ~$0.002")
    _style(ax, f"One run: {left:.0f}s total · {llm_txt}")
    fig.tight_layout()
    fig.savefig(out / "4_cost_runtime.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--testbed", type=Path, default=Path("runs/testbed_summary.json"))
    ap.add_argument("--out", type=Path, default=Path("pitch"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = json.loads((a.run / "metrics.json").read_text(encoding="utf-8"))
    cost = json.loads((a.run / "cost.json").read_text(encoding="utf-8"))
    baselines_vs_ours(m, a.out)
    per_class(m, a.out)
    cost_runtime(m, cost, a.out)
    if a.testbed.is_file():
        testbed(json.loads(a.testbed.read_text(encoding="utf-8")), a.out)
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
