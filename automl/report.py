"""summary.md (per run) and runs/summary.md (leaderboard over all runs) generation. Stdlib + json only."""
from __future__ import annotations

import json
from pathlib import Path

from .contracts import RunSummary


def _load(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def render_summary(run_dir: Path, s: RunSummary, error: str | None = None) -> str:
    prof, strat, tr, pkg, met = (_load(run_dir / f) for f in ("profile.json", "strategy.json", "train_result.json",
                                                             "package.json", "metrics.json"))
    L = [f"# Run {s.run_id}", "", f"**Status:** {s.status} (exit {s.exit_code})  ", f"**Wall time:** {s.wall_seconds:.1f}s  ",
         f"**LLM:** {s.llm_calls} calls, {s.llm_tokens} tokens, ${s.llm_usd:.4f}  "]
    if error:
        L += ["", f"**Error:** `{error}`"]
    if s.fallbacks:
        L += ["", "**Fallbacks:** " + ", ".join(s.fallbacks)]
    if prof:
        t = prof["target"]
        L += ["", "## Data", f"{prof['n_rows']} rows x {prof['n_cols']} cols, target `{t['name']}` ({t['task']}, "
              f"{t['n_classes']} classes, imbalance {t['imbalance_ratio']:.0f}:1), "
              f"{prof['n_duplicate_feature_rows']} duplicate feature rows"]
    if strat:
        why = strat.get("drop_reasons", {})
        L += ["", f"## Strategy ({strat['source']})",
              "Dropped: " + (", ".join(f"`{c}` ({why.get(c, '?')})" for c in strat["drop_columns"]) or "none") + "  ",
              f"Imbalance treatment: {strat.get('imbalance', 'both')}, CV folds {strat['cv_folds']}  ",
              f"Rationale: {strat.get('rationale', '')[:300]}"]
    if tr:
        L += ["", "## Results (out-of-fold)", "| model | macro-F1 | bal.acc | fit s | status |", "|---|---|---|---|---|"]
        for k, m in tr["baseline_metrics"].items():
            L.append(f"| baseline:{k} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | | |")
        for c in tr["candidates"]:
            L.append(f"| {c['model']} | {c['cv_metrics']['macro_f1']:.4f} | {c['cv_metrics']['balanced_accuracy']:.4f} "
                     f"| {c['fit_seconds']:.1f} | {c['status']} |")
        o = tr["oof_metrics"]
        L.append(f"| **final: {tr.get('model_summary') or '+'.join(tr['ensemble_members'])}** | **{o['macro_f1']:.4f}** "
                 f"| **{o['balanced_accuracy']:.4f}** | | |")
        L += ["", f"CV scheme: `{tr['cv_scheme']}`, fold macro-F1 {tr.get('fold_macro_f1')}"]
    if met:
        cv = met["cv"]
        L += ["", "## Honest numbers", f"- strict CV ({cv.get('group_scheme')}): macro-F1 **{cv['macro_f1']:.4f}**",
              f"- duplicate-aware CV: {cv.get('dup_aware_macro_f1')}",
              f"- estimate for the test population: {(cv.get('test_mix_estimate') or {}).get('macro_f1')}"]
        td = met.get("test_pred_distribution")
        if td:
            L.append(f"- test prediction distribution vs. training prior: max |log ratio| {td['max_abs_log_ratio']}")
    L += ["", "## Stages", "| stage | seconds |", "|---|---|"] + [f"| {k} | {v:.1f} |" for k, v in s.stages.items()]
    if pkg:
        L += ["", "## Output project", f"`{pkg['project_dir']}` - tests: {pkg['tests_summary']}"]
    return "\n".join(L) + "\n"


def leaderboard(runs_dir: Path) -> str:
    rows = ["| run | status | macro-F1 | bal.acc | wall s | LLM tokens | fallbacks |", "|---|---|---|---|---|---|---|"]
    for p in sorted(runs_dir.glob("*/run_summary.json")):
        d = _load(p)
        if not d:
            continue
        m = d.get("metrics") or {}
        rows.append(f"| {d['run_id']} | {d['status']} | {m.get('macro_f1', float('nan')):.4f} | "
                    f"{m.get('balanced_accuracy', float('nan')):.4f} | {d['wall_seconds']:.0f} | {d['llm_tokens']} | "
                    f"{len(d['fallbacks'])} |")
    return "# All runs\n\n" + "\n".join(rows) + "\n"
