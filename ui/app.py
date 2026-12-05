"""Live demo UI for the Agentic AutoML pipeline.

    streamlit run ui/app.py

Starts the same CLI the jury can run (`python -m automl run ...`) as a subprocess and renders its run log live:
stages, model scores as they arrive, every agent decision with its source (rule / LLM / fallback) and rationale,
cost, the data profile and the generated project. Finished runs can be re-opened any time (backup for live demos).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import main_engine

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
UPLOADS = REPO / "ui_uploads"
sys.path.insert(0, str(REPO))

STAGES = [("load", "Load"), ("profile", "Profile"), ("strategize", "Strategist agent"), ("train", "Train & CV"),
          ("evaluate", "Evaluate"), ("review", "Reviewer agent"), ("package", "Package & test")]
LLM_MODES = {"Rules only (no LLM)": ["--no-llm"], "Claude (Anthropic API)": ["--llm", "anthropic"],
             "OpenRouter": ["--llm", "openrouter"], "Offline mock LLM": ["--llm", "mock"]}
BLUE, GREY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"

st.set_page_config(page_title="Agentic AutoML", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stAppDeployButton"] {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.stage {border-radius: 10px; padding: 10px 12px; border: 1px solid #e6e6e6; background: #fafafa; min-height: 74px;}
.stage .name {font-size: 0.82rem; color: #666; text-transform: uppercase; letter-spacing: .04em;}
.stage .state {font-size: 1.05rem; font-weight: 600; margin-top: 4px;}
.stage.done {border-color: #b9dcc0; background: #f1faf3;}
.stage.run {border-color: #9cc3f0; background: #eef5fd; box-shadow: 0 0 0 2px #d6e7fb;}
.stage.err {border-color: #f0b4b4; background: #fdf0f0;}
.feed {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.86rem; line-height: 1.55;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem; font-weight:600;}
.b-llm {background:#eef5fd; color:#1b5fae;} .b-rule {background:#f2f2f2; color:#444;} .b-fb {background:#fff4e0; color:#8a5a00;}
.quote {border-left: 3px solid #257de0; padding: 6px 12px; color: #333; background: #f7f9fc; border-radius: 0 6px 6px 0;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- helpers
def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def key_present(provider: str) -> bool:
    names = {"anthropic": ["ANTHROPIC_API_KEY", "LLM_API_KEY"], "openrouter": ["OPENROUTER_API_KEY", "LLM_API_KEY"]}
    env = {}
    if (REPO / ".env").is_file():
        for line in (REPO / ".env").read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.split("#")[0].strip().strip('"').strip("'")
    return any(os.environ.get(n) or env.get(n) for n in names.get(provider, []))


def datasets() -> dict[str, dict]:
    out = {}
    case = REPO / "data" / "data"
    if (case / "train.csv").is_file():
        out["Retail case — 64k rows, 16 contacts"] = {"train": case / "train.csv", "test": case / "test_features.csv",
                                                      "target": "contact"}
    for name, label in [("messy_post", "Demo: messy data with a post-outcome trap"),
                        ("messy", "Messy synthetic (dates, codes, missing)"), ("breast_cancer", "Breast cancer (binary)"),
                        ("wine", "Wine (3 classes)"), ("digits", "Handwritten digits (10 classes)")]:
        out[label] = {"testbed": name}
    return out


def resolve(ds: dict) -> dict:
    if "testbed" in ds:
        from benchmarks.testbed import load
        d = load(ds["testbed"])
        return {"train": d.train_csv, "test": d.test_csv, "target": d.target, "labels": d.labels_csv}
    return ds


def stage_cards(state: dict[str, tuple[str, str]]) -> str:
    html = []
    for key, label in STAGES:
        s, txt = state.get(key, ("todo", "waiting"))
        cls = {"done": "done", "run": "run", "err": "err"}.get(s, "")
        html.append(f'<div class="stage {cls}"><div class="name">{label}</div><div class="state">{txt}</div></div>')
    return ('<div style="display:grid;grid-template-columns:repeat(7,1fr);gap:8px;">' + "".join(html) + "</div>")


def stage_state(events: list[dict], finished: bool) -> dict:
    state: dict[str, tuple[str, str]] = {}
    for e in events:
        st_ = e.get("stage")
        if e["event"] == "stage_start" and st_:
            state[st_] = ("run", "running …")
        elif e["event"] == "stage_end" and st_:
            ok = e.get("status") == "ok"
            state[st_] = ("done" if ok else "err", f"{'✓' if ok else '✗'} {e.get('duration_s', 0):.1f} s")
    if "refine" in state:
        state["review"] = state["refine"]
    return state


def pretty(e: dict) -> str | None:
    d, ev = e.get("data", {}), e["event"]
    t = f"[{e['t_rel_s']:6.1f}s]"
    if ev == "metric":
        n = d.get("name")
        if n == "features":
            return f"{t} features: {d['n_inputs']} model inputs engineered, {d['dropped']} columns dropped, {d['threads']} threads"
        if n == "baselines":
            return f"{t} baselines on identical folds: Dummy {d['dummy']:.3f} · DecisionTree {d['dtree']:.3f}"
        if n and n.startswith("cv_"):
            kind = {"cv_lgbm_p1": "LightGBM P1 (balanced, 540 trees)", "cv_lgbm_p2": "LightGBM P2 (sqrt-balanced)",
                    "cv_lgbm_p3": "LightGBM P3 (balanced)"}.get(n, n)
            g = "" if d.get("guard") == "ok" else f" — rejected: {d.get('guard')}"
            return f"{t} {kind}: macro-F1 {d['macro_f1']:.3f}, bal.acc {d['bal_acc']:.3f} ({d['seconds']:.0f} s){g}"
        if n == "ensemble":
            return f"{t} final model = mean({', '.join(d['members'])}): macro-F1 {d['macro_f1']:.3f}, bal.acc {d['bal_acc']:.3f}"
        if n == "refit":
            return f"{t} refit on all rows: {d['seconds']:.0f} s"
        if n == "dup_aware_pass":
            return f"{t} duplicate-aware CV: macro-F1 {d['macro_f1']:.3f}" if "macro_f1" in d else None
        if n == "submission_check":
            return f"{t} submission check: {'valid ✓' if d.get('valid') else 'INVALID ✗'}"
    if ev == "budget" and d.get("decision") == "skip":
        return f"{t} budget: skipped {d.get('name')} (needs ~{d.get('est_s')} s, {d.get('left_s')} s left)"
    if ev == "decision" and d.get("what") in ("strategist", "reviewer"):
        src = d.get("source")
        if src == "llm":
            return f"{t} {d['what']} (LLM): {json.dumps(d.get('value'))[:160]}"
    if ev == "fallback":
        return f"{t} {d.get('where')}: deterministic rules ({d.get('reason')})"
    if ev == "error":
        return f"{t} ERROR — see raw log"
    return None


def holdout_from(test_path, pred_path) -> dict | None:
    """Score a prediction CSV (id, label) against benchmarks' test_labels.csv next to the test file, if present."""
    if not test_path or not pred_path:
        return None
    lab = Path(test_path).parent / "test_labels.csv"
    if not lab.is_file() or not Path(pred_path).is_file():
        return None
    from sklearn.metrics import balanced_accuracy_score, f1_score
    t, p_ = pd.read_csv(lab, dtype=str), pd.read_csv(pred_path, dtype=str)
    j = t.merge(p_, left_on=t.columns[0], right_on=p_.columns[0], suffixes=("_true", "_pred"))
    if j.empty:
        return None
    yt, yp = j[t.columns[1] + "_true"], j[p_.columns[1] + "_pred"]
    return {"macro_f1": float(f1_score(yt, yp, average="macro")), "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "n": len(j)}


def holdout_score(run_dir: Path) -> dict | None:
    """If the test file has a sibling test_labels.csv (benchmarks), score the submission against the true labels."""
    cfg, pkg = read_json(run_dir / "config.json"), read_json(run_dir / "package.json")
    if not cfg or not pkg or not cfg.get("test") or not pkg.get("submission_path"):
        return None
    lab = Path(cfg["test"]).parent / "test_labels.csv"
    lab = lab if lab.is_absolute() else REPO / lab
    sub = Path(pkg["submission_path"])
    sub = sub if sub.is_absolute() else REPO / sub
    if not lab.is_file() or not sub.is_file():
        return None
    from sklearn.metrics import balanced_accuracy_score, f1_score
    t, p_ = pd.read_csv(lab, dtype=str), pd.read_csv(sub, dtype=str)
    j = t.merge(p_, left_on=t.columns[0], right_on=p_.columns[0], suffixes=("_true", "_pred"))
    yt, yp = j[t.columns[1] + "_true"], j[p_.columns[1] + "_pred"]
    return {"macro_f1": float(f1_score(yt, yp, average="macro")), "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "n": len(j)}


def badge(source: str) -> str:
    cls, txt = {"llm": ("b-llm", "LLM"), "fallback": ("b-fb", "fallback → rules")}.get(source, ("b-rule", "rule"))
    return f'<span class="badge {cls}">{txt}</span>'


# --------------------------------------------------------------------------- result view
def render_results(run_dir: Path) -> None:
    m, cost = read_json(run_dir / "metrics.json"), read_json(run_dir / "cost.json")
    summ, prof = read_json(run_dir / "run_summary.json"), read_json(run_dir / "profile.json")
    strat, pkg = read_json(run_dir / "strategy.json"), read_json(run_dir / "package.json")
    if not summ:
        st.warning("This run has no summary yet.")
        return
    if summ["status"] != "success" or not m:
        st.error(f"Run finished with status **{summ['status']}** (exit {summ['exit_code']}). See the raw log tab.")
    if not m:
        return
    cv, base = m["cv"], {b["name"]: b for b in m["baselines"]}
    dt = base["decision_tree_d20"]["macro_f1"]

    c = st.columns(6)
    c[0].metric("Strict CV macro-F1", f"{cv['macro_f1']:.3f}", f"{cv['macro_f1'] - dt:+.3f} vs DecisionTree")
    c[1].metric("DecisionTree, same folds", f"{dt:.3f}")
    c[2].metric("Duplicate-aware CV", f"{cv['dup_aware_macro_f1']:.3f}" if cv.get("dup_aware_macro_f1") else "–")
    tm = cv.get("test_mix_estimate")
    ho = holdout_score(run_dir)
    if ho:
        c[3].metric("Hold-out, true labels", f"{ho['macro_f1']:.3f}")
        c[3].caption(f"{ho['n']:,} unseen rows scored against their real labels")
    else:
        c[3].metric("Estimate for test data", f"{tm['macro_f1']:.3f}" if tm else "–")
    c[4].metric("Runtime", f"{summ['wall_seconds']:.0f} s")
    llm = cost["llm"] if cost else {"calls": 0, "total_tokens": 0, "usd": 0}
    c[5].metric(f"LLM cost · {llm['calls']} calls", f"${llm['usd']:.4f}")
    c[5].caption(f"{llm['total_tokens']:,} tokens")
    st.caption(f"CV: `{cv['scheme']}` · model: {m['model_summary']} · {m['n_model_inputs']} engineered inputs · "
               f"{m['data']['n_rows']:,} rows · {len(m['classes'])} classes")

    t1, tl, te, t2, t3, t4, t5 = st.tabs(["Quality", "Learning curve", "Engine comparison", "Agents & decisions",
                                          "Data profile", "Generated project", "Raw log"])
    with te:
        cfg_ = read_json(run_dir / "config.json") or {}
        engine_comparison(_norm(cfg_.get("train")), _norm(cfg_.get("test")))
    with tl:
        learning_curve_section(run_dir)
    with t1:
        left, right = st.columns([5, 6])
        rows = [("Dummy (majority)", base["dummy_prior"]["macro_f1"], "baseline"),
                ("DecisionTree (same folds)", dt, "baseline"), ("Ours — strict CV", cv["macro_f1"], "ours")]
        if cv.get("dup_aware_macro_f1"):
            rows.append(("Ours — duplicate-aware CV", cv["dup_aware_macro_f1"], "ours"))
        if tm:
            rows.append(("Ours — estimate for test data", tm["macro_f1"], "ours"))
        if ho:
            rows.append(("Ours — hold-out (true labels)", ho["macro_f1"], "ours"))
        q = pd.DataFrame(rows, columns=["model", "macro_f1", "group"])
        bars = alt.Chart(q).mark_bar(cornerRadiusEnd=4, height=22).encode(
            y=alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)), x=alt.X("macro_f1:Q", scale=alt.Scale(domain=[0, 1.05]), title="macro-F1"),
            color=alt.Color("group:N", scale=alt.Scale(domain=["baseline", "ours"], range=[GREY, BLUE]), legend=None),
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("macro_f1:Q", format=".4f")])
        labels = bars.mark_text(align="left", dx=6).encode(text=alt.Text("macro_f1:Q", format=".3f"), color=alt.value(INK))
        left.markdown("**Macro-F1: every class counts equally**")
        left.altair_chart((bars + labels).properties(height=230), use_container_width=True)
        pc = pd.DataFrame([{"class": k, "f1": v["f1"], "support": v["support"], "fpr": v.get("fpr", 0)}
                           for k, v in m["per_class"].items()]).sort_values("support")
        right.markdown("**Per-class F1** (sorted by training rows — rare classes on the left)")
        pcc = alt.Chart(pc).mark_bar(cornerRadiusEnd=4, color=BLUE).encode(
            x=alt.X("class:N", sort=list(pc["class"]), title=None), y=alt.Y("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1"),
            tooltip=["class", alt.Tooltip("f1:Q", format=".3f"), "support", alt.Tooltip("fpr:Q", format=".5f", title="false-positive rate")])
        right.altair_chart(pcc.properties(height=230), use_container_width=True)
        td = m.get("test_pred_distribution")
        if td:
            st.caption(f"Diagnostic: predicted test class mix vs. training prior, max |log ratio| = {td['max_abs_log_ratio']} "
                       f"· macro false-positive rate {m['macro_fpr']:.5f}")
    with t2:
        decisions = read_jsonl(run_dir / "decisions.jsonl")
        for d in decisions:
            if d["what"] in ("strategist", "reviewer"):
                st.markdown(f"#### {d['what'].capitalize()} {badge(d['source'])}", unsafe_allow_html=True)
                if d["source"] == "llm":
                    st.markdown(f'<div class="quote">{d.get("reason", "")}</div>', unsafe_allow_html=True)
                    st.json(d.get("value"), expanded=True)
                else:
                    st.write(f"Deterministic rules used ({d.get('reason')}).")
        if strat:
            st.markdown("#### Columns removed before training")
            dr = strat.get("drop_reasons", {})
            st.dataframe(pd.DataFrame([{"column": c_, "reason": dr.get(c_, "?"),
                                        "decided by": "LLM" if str(dr.get(c_, "")).startswith("llm:") else "rule"}
                                       for c_ in strat["drop_columns"]]), hide_index=True, use_container_width=True)
            if strat.get("categorical_columns"):
                st.caption("Treated as categorical codes (LLM): " + ", ".join(strat["categorical_columns"]))
        rv = read_json(run_dir / "review.json")
        if rv and rv.get("issues"):
            st.caption("Reviewer flagged: " + "; ".join(rv["issues"]))
    with t3:
        if prof:
            dr = (strat or {}).get("drop_reasons", {})
            dfp = pd.DataFrame([{"column": c_["name"], "kind": c_["kind"], "missing %": round(100 * c_["missing_frac"], 1),
                                 "unique": c_["n_unique"], "single-column F1": c_.get("target_assoc"),
                                 "flags": ", ".join(c_["flags"] + [f"sentinel {s}" for s in c_.get("sentinel_values", [])]),
                                 "decision": f"dropped ({dr[c_['name']]})" if c_["name"] in dr else "used"}
                                for c_ in prof["columns"]])
            st.dataframe(dfp, hide_index=True, use_container_width=True, height=420)
            st.caption("The LLM sees only this kind of statistics table — never raw rows. "
                       f"Duplicate feature rows: {prof['n_duplicate_feature_rows']:,}.")
            sig = (read_json(run_dir / "split_info.json") or {}).get("signature")
            if sig and sig.get("found"):
                s = sig["test_strata"]
                st.info(f"**Split signature detected:** the test set was split by `{' + '.join(sig['key'])}`. "
                        f"{100 * s['unseen']:.0f} % of test rows are unseen entities, so CV groups by this key.")
    with t4:
        if pkg:
            st.markdown(f"**`{pkg['project_dir']}`** — generated tests: **{pkg['tests_summary']}**")
            st.code("\n".join(sorted(pkg["files"])), language=None)
            proj = Path(pkg["project_dir"])
            proj = proj if proj.is_absolute() else REPO / proj
            if pkg.get("submission_path"):
                sub = proj / "submission.csv"
                if sub.is_file():
                    st.download_button("Download submission.csv", sub.read_bytes(), "submission.csv", "text/csv")
            card = proj / "model_card.md"
            if card.is_file():
                with st.expander("Model card"):
                    st.markdown(card.read_text(encoding="utf-8"))
    if pkg:
        proj = Path(pkg["project_dir"])
        st.markdown("---")
        predict_demo(proj if proj.is_absolute() else REPO / proj, run_dir)
    st.markdown("---")
    continue_panel(run_dir, m)
    with t5:
        st.code((run_dir / "summary.md").read_text(encoding="utf-8") if (run_dir / "summary.md").is_file() else "", language="markdown")
        with st.expander("log.jsonl (every event)"):
            st.code((run_dir / "log.jsonl").read_text(encoding="utf-8")[-20000:], language="json")


def predict_demo(proj: Path, run_dir: Path | None = None) -> None:
    st.markdown("#### Try the deployed model")
    meta = read_json(proj / "metadata.json")
    cfg = read_json(run_dir / "config.json") if run_dir else None
    src = (cfg or {}).get("test") or st.session_state.get("last_test")
    if src and not Path(src).is_absolute():
        src = str(REPO / src)
    if not meta or not src or not Path(src).is_file():
        st.caption("Run with a test file to try batch predictions here.")
        return
    n = st.select_slider("Rows to score", options=[100, 500, 1000, 5000], value=1000, key=f"n_{proj.name}")
    if st.button(f"Predict {n:,} rows", key=f"p_{proj.name}"):
        import joblib
        df = pd.read_csv(src, dtype=str, keep_default_na=True).head(n)
        model = joblib.load(proj / "model.joblib")
        model.predict(df.head(3))
        t = time.perf_counter()
        pred = model.predict(df)
        ms = (time.perf_counter() - t) * 1000
        st.success(f"{len(pred):,} rows scored in **{ms:.0f} ms** on this laptop, no network, no LLM.")
        idc = meta.get("id_column")
        out = pd.DataFrame({idc or "row": df[idc] if idc in df.columns else range(len(df)), meta["target"]: pred})
        st.dataframe(out.head(15), hide_index=True)


# --------------------------------------------------------------------------- runs & continued learning
LINEAGE = RUNS / ".lineage"


def get_lineage(rd: Path) -> dict:
    """UI lineage of a run (written BEFORE the run starts, so a closed browser cannot lose it)."""
    return read_json(LINEAGE / f"{rd.name}.json") or read_json(rd / "ui_lineage.json") or {}


def mode_args_from(cfg: dict) -> list[str]:
    prov = (cfg or {}).get("llm_provider", "none")
    return ["--no-llm"] if prov in ("none", "", None) else ["--llm", prov]


def subset_csv(full: Path, frac: float) -> Path:
    """Deterministic nested subsets: one fixed shuffle, the first frac*n rows. 25 % is a prefix of 50 %, so
    'adding data' really adds new rows to the previous ones."""
    if frac >= 1:
        return full
    out = UPLOADS / "subsets" / f"{full.parent.name}_{int(round(frac * 100))}pct.csv"
    if not out.is_file():
        df = pd.read_csv(full, dtype=str, keep_default_na=True).sample(frac=1.0, random_state=0)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.head(max(50, int(round(frac * len(df))))).to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({"source": str(full.resolve()), "fraction": frac}), encoding="utf-8")
    return out


def launch_run(spec: dict, mode_args: list[str], n_jobs: int, budget: int, lineage: dict) -> Path:
    """Start `python -m automl run` as a subprocess and render its log live. Returns the run directory."""
    stem = Path(lineage.get("source_train") or spec["train"]).parent.name[:18].lower()
    run_id = "ui-" + datetime.now().strftime("%H%M%S") + "-" + stem + (f"-{lineage['step']}" if lineage.get("step") else "")
    cmd = [sys.executable, "-m", "automl", "run", "--train", str(spec["train"]), "--budget", str(budget),
           "--n-jobs", str(n_jobs), "--run-id", run_id, "--quiet", *mode_args]
    if spec.get("test"):
        cmd += ["--test", str(spec["test"])]
        st.session_state["last_test"] = str(spec["test"])
    if spec.get("target"):
        cmd += ["--target", spec["target"]]
    st.markdown("##### Command (exactly what runs)")
    st.code(" ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)).replace(str(REPO) + os.sep, ""),
            language="bash")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    LINEAGE.mkdir(parents=True, exist_ok=True)
    (LINEAGE / f"{run_id}.json").write_text(json.dumps(lineage, indent=1), encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    run_dir = RUNS / run_id
    cards, timer, feed_box = st.empty(), st.empty(), st.empty()
    t0 = time.perf_counter()
    while True:
        done = proc.poll() is not None
        events = read_jsonl(run_dir / "log.jsonl")
        cards.markdown(stage_cards(stage_state(events, done)), unsafe_allow_html=True)
        timer.caption(f"⏱ {time.perf_counter() - t0:.0f} s elapsed" + ("" if done else " — running"))
        lines = [x for x in (pretty(e) for e in events) if x]
        feed_box.markdown('<div class="feed">' + "<br>".join(lines[-14:]) + "</div>", unsafe_allow_html=True)
        if done:
            break
        time.sleep(0.6)
    out, err = proc.communicate()
    if proc.returncode not in (0, 5):
        st.error(f"Run failed (exit {proc.returncode}).")
        st.code((err or out)[-3000:])
    if run_dir.is_dir():
        (run_dir / "ui_lineage.json").write_text(json.dumps(lineage, indent=1), encoding="utf-8")
    st.session_state["current_run"] = str(run_dir)
    st.session_state.pop("current_main", None)
    return run_dir


def continue_panel(run_dir: Path, m: dict) -> None:
    st.markdown("#### Continue learning — give the model more labeled data")
    st.caption("The model is retrained from scratch on old + new rows (reliable and reproducible), "
               "then compared with this run on the same test data.")
    cfg = read_json(run_dir / "config.json") or {}
    lin = get_lineage(run_dir)
    base_job = {"mode_args": mode_args_from(cfg), "n_jobs": int(cfg.get("n_jobs", 2)), "budget": int(cfg.get("budget_s", 120))}
    test, target = cfg.get("test"), m.get("target")
    a, b = st.columns(2)
    with a:
        frac = float(lin.get("fraction", 1.0))
        src = lin.get("source_train")
        if src and frac < 1:
            nxt = [f for f in (0.25, 0.5, 0.75, 1.0) if f > frac + 1e-9]
            to = st.selectbox("Add more rows of the same dataset", [f"{int(frac*100)}% → {int(f*100)}%" for f in nxt],
                              key=f"more_{run_dir.name}")
            if st.button("➕ Add data & retrain", key=f"go_more_{run_dir.name}", type="primary"):
                f_new = nxt[[f"{int(frac*100)}% → {int(f*100)}%" for f in nxt].index(to)]
                st.session_state["pending"] = {**base_job, "spec": {"train": subset_csv(Path(src), f_new), "test": test,
                                                                    "target": target},
                                               "lineage": {"source_train": src, "fraction": f_new, "parent": run_dir.name,
                                                           "step": int(lin.get("step", 0)) + 1,
                                                           "how": f"added rows: {int(frac*100)}% → {int(f_new*100)}%"}}
                st.session_state["pick_reset"] = True
                st.rerun()
        else:
            st.caption("This run used all rows of its dataset. Tip for a demo: start a new run with "
                       "'Training data share' 25 % and add data step by step.")
    with b:
        up = st.file_uploader("…or upload NEW labeled rows (same columns incl. the target)", type=["csv"],
                              key=f"up_{run_dir.name}")
        if up is not None and st.button("➕ Append & retrain", key=f"go_up_{run_dir.name}"):
            base = pd.read_csv(cfg["train"] if Path(cfg["train"]).is_absolute() else REPO / cfg["train"], dtype=str,
                               keep_default_na=True)
            new = pd.read_csv(up, dtype=str, keep_default_na=True)
            missing = [c for c in base.columns if c not in new.columns]
            if missing:
                st.error(f"The new file is missing {len(missing)} column(s): {missing[:10]}")
                return
            comb = pd.concat([base, new[base.columns]], ignore_index=True)
            d = UPLOADS / ("cont-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
            d.mkdir(parents=True, exist_ok=True)
            comb.to_csv(d / "train.csv", index=False)
            st.session_state["pending"] = {**base_job, "spec": {"train": d / "train.csv", "test": test, "target": target},
                                           "lineage": {"source_train": str(d / "train.csv"), "fraction": 1.0,
                                                       "parent": run_dir.name, "step": int(lin.get("step", 0)) + 1,
                                                       "how": f"appended {len(new):,} uploaded rows"}}
            st.session_state["pick_reset"] = True
            st.rerun()


def render_comparison(old: Path, new: Path) -> None:
    mo, mn = read_json(old / "metrics.json"), read_json(new / "metrics.json")
    if not mo or not mn:
        return
    lin = get_lineage(new)
    ho_o, ho_n = holdout_score(old), holdout_score(new)
    dt = lambda m: {b["name"]: b["macro_f1"] for b in m["baselines"]}["decision_tree_d20"]  # noqa: E731
    rows = [("Training rows", mo["data"]["n_rows"], mn["data"]["n_rows"]),
            ("Strict CV macro-F1", mo["cv"]["macro_f1"], mn["cv"]["macro_f1"]),
            ("DecisionTree, same folds", dt(mo), dt(mn))]
    if ho_o and ho_n:
        rows.append(("Hold-out macro-F1 (true labels, same test rows)", ho_o["macro_f1"], ho_n["macro_f1"]))
    df = pd.DataFrame([{"metric": k, "before": v0, "after": v1,
                        "change": (f"{v1 - v0:+,}" if isinstance(v0, int) else f"{v1 - v0:+.3f}")} for k, v0, v1 in rows])
    st.markdown(f"#### Before → after continued learning ({lin.get('how', '')})")
    st.dataframe(df, hide_index=True, use_container_width=True)
    key = rows[-1]
    if key[2] > key[1]:
        st.success(f"More labeled data → better model: {key[0]} {key[1]:.3f} → **{key[2]:.3f}**.")
    else:
        st.info(f"{key[0]}: {key[1]:.3f} → {key[2]:.3f}. With few extra rows the change can be within noise.")


def _norm(p) -> str | None:
    if not p:
        return None
    q = Path(p)
    return str((q if q.is_absolute() else REPO / q).resolve())


def run_source(rd: Path) -> tuple[str | None, str | None, float]:
    cfg = read_json(rd / "config.json") or {}
    lin = get_lineage(rd)
    if not lin and cfg.get("train"):                      # subset file knows its origin
        side = read_json(Path(_norm(cfg["train"])).with_suffix(".json"))
        if side:
            lin = {"source_train": side["source"], "fraction": side["fraction"]}
    return _norm(lin.get("source_train") or cfg.get("train")), _norm(cfg.get("test")), float(lin.get("fraction", 1.0))


def curve_points(run_dir: Path) -> pd.DataFrame:
    """All finished runs on the same source data (and same test file): one point per training size (latest wins)."""
    src, test, _ = run_source(run_dir)
    pts = {}
    for rd in sorted((p for p in RUNS.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime):
        m = read_json(rd / "metrics.json")
        if not m or not (rd / "run_summary.json").is_file():
            continue
        s2, t2, frac = run_source(rd)
        if s2 != src or t2 != test:
            continue
        ho = holdout_score(rd)
        dt = {b["name"]: b["macro_f1"] for b in m["baselines"]}["decision_tree_d20"]
        pts[m["data"]["n_rows"]] = {"rows": m["data"]["n_rows"], "share": f"{int(round(frac * 100))}%", "run": rd.name,
                                    "Ours — strict CV": m["cv"]["macro_f1"], "DecisionTree — same CV": dt,
                                    "Ours — hold-out (true labels)": ho["macro_f1"] if ho else None}
    return pd.DataFrame(sorted(pts.values(), key=lambda r: r["rows"]))


def learning_curve_section(run_dir: Path, with_button: bool = True) -> None:
    df = curve_points(run_dir)
    st.markdown("**Does it learn?** Score vs. number of training rows — every point is a full pipeline run on the same "
                "dataset (same test rows for the hold-out line).")
    if len(df) >= 1:
        long = df.melt(id_vars=["rows", "share", "run"], var_name="series", value_name="macro_f1").dropna()
        order = ["Ours — hold-out (true labels)", "Ours — strict CV", "DecisionTree — same CV"]
        order = [o for o in order if o in set(long["series"])]
        colors = {"Ours — hold-out (true labels)": "#f47230", "Ours — strict CV": BLUE, "DecisionTree — same CV": GREY}
        base = alt.Chart(long).encode(
            x=alt.X("rows:Q", title="training rows", scale=alt.Scale(zero=False), axis=alt.Axis(format=",d")),
            y=alt.Y("macro_f1:Q", title="macro-F1", scale=alt.Scale(domain=[max(0, long["macro_f1"].min() - 0.05), 1])),
            color=alt.Color("series:N", sort=order, scale=alt.Scale(domain=order, range=[colors[o] for o in order]),
                            legend=alt.Legend(orient="top", title=None, labelLimit=320)),
            tooltip=["series", "share", alt.Tooltip("rows:Q", format=","), alt.Tooltip("macro_f1:Q", format=".3f"), "run"])
        chart = base.mark_line(strokeWidth=2) + base.mark_point(size=80, filled=True, stroke="white", strokeWidth=2)
        last = long.sort_values("rows").groupby("series").tail(1)
        labels = alt.Chart(last).mark_text(align="left", dx=8, color=INK).encode(
            x="rows:Q", y="macro_f1:Q", text=alt.Text("macro_f1:Q", format=".3f"))
        st.altair_chart((chart + labels).properties(height=320), use_container_width=True)
        with st.expander("Table view"):
            st.dataframe(df, hide_index=True, use_container_width=True)
    src, test, _ = run_source(run_dir)
    done = set(df["share"]) if len(df) else set()
    todo = [f for f in (0.1, 0.25, 0.5, 0.75, 1.0) if f"{int(f * 100)}%" not in done]
    cfg = read_json(run_dir / "config.json") or {}
    n_rows = (read_json(run_dir / "metrics.json") or {}).get("data", {}).get("n_rows", 0)
    big = n_rows > 20000
    if not with_button:
        return
    if todo and src and Path(src).is_file():
        st.caption(f"Missing points: {', '.join(f'{int(f*100)}%' for f in todo)}"
                   + (" — on this large dataset each point takes several minutes." if big else " — about 20-40 s each."))
        if st.button("📈 Build the learning curve automatically", key=f"lc_{run_dir.name}"):
            m = read_json(run_dir / "metrics.json") or {}
            base_job = {"mode_args": mode_args_from(cfg), "n_jobs": int(cfg.get("n_jobs", 2)),
                        "budget": int(cfg.get("budget_s", 120))}
            st.session_state["queue"] = [{**base_job, "spec": {"train": subset_csv(Path(src), f), "test": test,
                                                               "target": m.get("target")},
                                          "lineage": {"source_train": src, "fraction": f, "step": 0, "curve": True,
                                                      "how": f"learning curve {int(f*100)}%"}} for f in todo]
            st.session_state["queue_total"] = len(todo)
            st.session_state["pick_reset"] = True
            st.rerun()
    elif len(df) < 2:
        st.caption("Tip: start a run with 'Use only part of the training rows' at 25 %, then press "
                   "'Add data & retrain' — the curve grows with every step.")


def ours_summary(rd: Path) -> dict | None:
    m, summ, cost = read_json(rd / "metrics.json"), read_json(rd / "run_summary.json"), read_json(rd / "cost.json")
    if not m or not summ:
        return None
    b = {x["name"]: x["macro_f1"] for x in m["baselines"]}
    cfg = read_json(rd / "config.json") or {}
    return {"engine": "ours (automl, this branch)", "run": rd.name, "model": m["model_summary"],
            "cv_scheme": m["cv"]["scheme"], "macro_f1": m["cv"]["macro_f1"],
            "dup_aware": m["cv"].get("dup_aware_macro_f1"), "dtree": b.get("decision_tree_d20"),
            "dummy": b.get("dummy_prior"), "runtime_s": summ["wall_seconds"],
            "llm": {"none": "off"}.get(cfg.get("llm_provider"), cfg.get("llm_provider")),
            "llm_calls": (cost or {}).get("llm", {}).get("calls", 0), "llm_usd": (cost or {}).get("llm", {}).get("usd", 0.0),
            "holdout": holdout_score(rd), "train": _norm(cfg.get("train")), "test": _norm(cfg.get("test"))}


def latest_pair(train: str | None, test: str | None) -> tuple[dict | None, dict | None]:
    ours = None
    for rd in sorted((p for p in RUNS.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
        cfg = read_json(rd / "config.json") or {}
        if _norm(cfg.get("train")) == train and _norm(cfg.get("test")) == test and (rd / "metrics.json").is_file():
            ours = ours_summary(rd)
            break
    main = None
    for rec in main_engine.records():
        if _norm(rec.get("train")) == train and _norm(rec.get("test")) == test:
            s_ = main_engine.load(rec)
            if s_ and s_.get("macro_f1") is not None:
                s_["holdout"] = holdout_from(rec.get("test"), s_.get("predictions"))
                s_["llm"] = rec.get("llm")
                main = s_
                break
    return ours, main


def engine_comparison(train: str | None, test: str | None) -> None:
    ours, main = latest_pair(train, test)
    st.markdown("**Same data, two engines** — the latest finished run of each engine on exactly this training file"
                + (" and test file." if test else "."))
    if not ours or not main:
        missing = "our engine" if not ours else "the main-branch engine"
        st.info(f"No finished run of {missing} on this data yet. Choose it under **Engine** in the sidebar and run.")
    rows = []
    def add(label, fo, fm, fmt="{:.4f}"):
        g = lambda d, f: (fmt.format(f(d)) if d and f(d) is not None else "–")  # noqa: E731
        rows.append({"": label, "ours (automl)": g(ours, fo), "main branch (orchestrator)": g(main, fm)})
    add("Model", lambda d: d["model"], lambda d: d["model"], "{}")
    add("CV scheme of the headline score", lambda d: d["cv_scheme"], lambda d: d["cv_scheme"], "{}")
    add("Headline CV macro-F1", lambda d: d["macro_f1"], lambda d: d["macro_f1"])
    add("Duplicate-aware CV macro-F1 (comparable)", lambda d: d.get("dup_aware"), lambda d: d["macro_f1"])
    add("DecisionTree on the same folds", lambda d: d["dtree"], lambda d: d["dtree"])
    add("Hold-out macro-F1, true labels (apples to apples)", lambda d: (d.get("holdout") or {}).get("macro_f1"),
        lambda d: (d.get("holdout") or {}).get("macro_f1"))
    add("Runtime (s)", lambda d: d["runtime_s"], lambda d: d["runtime_s"], "{:.0f}")
    add("LLM", lambda d: f"{d['llm']} · {d['llm_calls']} calls", lambda d: f"{d['llm']} · {d['llm_calls']} calls", "{}")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Our headline uses the stricter split-signature CV when a test file reveals entity groups; the "
               "main branch groups exact duplicate rows. Compare the duplicate-aware row with the main-branch "
               "headline, and the hold-out row whenever true labels exist (test-bed datasets).")


def run_main_live(spec: dict, use_llm: bool, n_jobs: int, source: str | None, frac: float) -> dict:
    r = main_engine.MainRun(Path(spec["train"]), spec.get("target"), Path(spec["test"]) if spec.get("test") else None,
                            use_llm, n_jobs, source=source, fraction=frac)
    st.markdown("##### Command (exactly what runs — main-branch pipeline, unchanged copy)")
    st.code(r.display_cmd(), language="bash")
    if not use_llm or r.record["llm"] == "off":
        st.caption("Main-branch agents use OpenRouter only; without an OpenRouter key they run as deterministic fallbacks.")
    timer, box = st.empty(), st.empty()
    t0 = time.perf_counter()
    while True:
        done = r.done()
        timer.caption(f"⏱ {time.perf_counter() - t0:.0f} s elapsed" + ("" if done else " — running"))
        box.code("\n".join(r.lines[-22:]) or "starting …", language=None)
        if done:
            break
        time.sleep(0.7)
    rec = r.finish()
    st.session_state["current_main"] = rec["id"]
    st.session_state.pop("current_run", None)
    return rec


def show_main(rec: dict) -> None:
    s_ = main_engine.load(rec)
    st.markdown(f"##### Main-branch run `{rec['id']}`")
    if not s_:
        st.error(f"This run has no result (exit {rec.get('exit_code')}).")
        return
    if s_.get("status") != "passed":
        st.error(f"Run status: {s_.get('status')} — {s_.get('error')}")
    ho = holdout_from(rec.get("test"), s_.get("predictions"))
    c = st.columns(5)
    c[0].metric("Grouped CV macro-F1", f"{s_['macro_f1']:.3f}" if s_["macro_f1"] is not None else "–",
                f"{s_['macro_f1'] - s_['dtree']:+.3f} vs DecisionTree" if s_["macro_f1"] and s_["dtree"] else None)
    c[1].metric("DecisionTree, same folds", f"{s_['dtree']:.3f}" if s_["dtree"] else "–")
    c[2].metric("Hold-out, true labels", f"{ho['macro_f1']:.3f}" if ho else "–")
    c[3].metric("Runtime", f"{s_['runtime_s']:.0f} s" if s_["runtime_s"] else "–")
    c[4].metric(f"LLM · {s_['llm_calls']} calls", f"€{s_['llm_eur']:.4f}")
    st.caption(f"Model: {s_['model']} · CV: `{s_['cv_scheme']}` · LLM: {rec.get('llm')}")
    t1, t2, t3, t4 = st.tabs(["Engine comparison", "Models", "Agents & decisions", "Console"])
    with t1:
        engine_comparison(_norm(rec.get("train")), _norm(rec.get("test")))
    with t2:
        st.dataframe(pd.DataFrame([{"model": k, **{kk: (round(vv, 4) if vv is not None else None) for kk, vv in v.items()}}
                                   for k, v in s_["models_table"].items()]), hide_index=True, use_container_width=True)
    with t3:
        for agent, e in s_["agents"].items():
            st.markdown(f"**{agent}** — {e.get('mode')}" + (f" ({e['reason']})" if e.get("reason") else ""))
        if s_["dropped"]:
            st.dataframe(pd.DataFrame([{"column": k, "reason": v} for k, v in s_["dropped"].items()]), hide_index=True)
        for r_ in s_["rounds"]:
            st.caption(f"Round {r_.get('round', 0) + 1}: {r_.get('model')} ({r_.get('imbalance')}) macro-F1 "
                       f"{r_.get('macro_f1', 0):.4f} → {r_.get('action')} ({r_.get('agent')})")
    with t4:
        st.caption(f"run log: `{rec.get('run_log')}` · project: `{rec.get('out')}`")
        if s_.get("predictions"):
            st.download_button("Download predictions.csv", Path(s_["predictions"]).read_bytes(), "predictions.csv")


# --------------------------------------------------------------------------- page
if st.session_state.pop("pick_reset", False):
    st.session_state["pick"] = "—"
st.markdown("## ⚙️ Agentic AutoML")
st.caption("Any tabular CSV → profiled, honestly validated, packaged and tested classifier. "
           "Python does the maths; two small LLM agents make the judgement calls on a statistics-only profile.")

DESCRIPTIONS = {
    "Retail case": ("The real hackathon data: 64,053 orders → 16 contacts.", 900,
                    "Takes 8-15 min — for the live demo better open a finished run below."),
    "Demo": ("3,300 messy rows with a hidden trap: a column filled in only AFTER the decision.", 60,
             "Best live demo (~30-45 s): watch the agent catch the trap."),
    "Messy": ("Messy rows: German dates, codes like '007', missing values, umlauts.", 60, "~25 s"),
    "Breast": ("Medical classic: benign vs. malignant (2 classes).", 45, "~10 s"),
    "Wine": ("Only 142 rows, 3 wine types — tiny data.", 45, "~10 s"),
    "Handwritten": ("Handwritten digits 0-9 as 64 pixel values.", 60, "~25 s"),
    "Upload": ("Your own CSV: one row per example, one column with the answer.", 120, "Depends on size."),
}
BUDGETS = {45: "45 s — quick demo", 60: "1 min — small data", 120: "2 min — default", 300: "5 min",
           600: "10 min — large data (core)", 900: "15 min — large data, full report"}
AGENT_HELP = {
    "Rules only (no LLM)": "Free. Fixed rules decide (ids, constant columns, …).",
    "Claude (Anthropic API)": "Claude Haiku judges column meaning and results. ~$0.002 per run.",
    "OpenRouter": "Same agents via OpenRouter.",
    "Offline mock LLM": "Offline stand-in, no internet — for rehearsals.",
}


def describe(choice: str) -> tuple[str, int, str]:
    for k, v in DESCRIPTIONS.items():
        if choice.startswith(k) or k.lower() in choice.lower():
            return v
    return ("", 120, "")


def run_label(p: Path) -> str:
    m, cfg, lin = read_json(p / "metrics.json"), read_json(p / "config.json") or {}, get_lineage(p)
    ts = datetime.fromtimestamp(p.stat().st_mtime).strftime("%H:%M")
    name = (m or {}).get("dataset") or p.name
    f1 = f"F1 {m['cv']['macro_f1']:.3f}" if m else "failed"
    agent = {"none": "rules", "anthropic": "Claude", "openrouter": "OpenRouter", "mock": "mock"}.get(cfg.get("llm_provider"), "?")
    share = f" · {int(round(float(lin['fraction']) * 100))}%" if lin.get("fraction") not in (None, 1.0) else ""
    return f"{ts} · {name}{share} · {f1} · {agent}"


ENGINES = ["Ours — automl (this branch)", "Main branch — orchestrator (copied)"]

with st.sidebar:
    engine = st.radio("Engine", ENGINES if main_engine.available() else ENGINES[:1], horizontal=False,
                      help="Run our pipeline or the main-branch pipeline (an unchanged copy in engines/main_branch) "
                           "on the same data, then compare them in 'Engine comparison'.")
    use_main = engine.startswith("Main")
    if use_main:
        st.caption("Main-branch agents run via OpenRouter only (key `OPENROUTER_API_KEY` in `.env`); "
                   "otherwise deterministic fallbacks. Time limit is fixed by the main pipeline (full mode).")
    st.markdown("### ① Data")
    dsets = datasets()
    choice = st.selectbox("Dataset", list(dsets) + ["Upload your own CSV …"])
    desc, rec_budget, rec_time = describe(choice)
    st.caption(f"{desc}  \n*{rec_time}*")
    up_train = up_test = None
    if choice.startswith("Upload"):
        up_train = st.file_uploader("Training CSV — rows WITH the answer column", type=["csv"])
        up_test = st.file_uploader("Test CSV (optional) — same columns, WITHOUT the answer",
                                   type=["csv"], help="Needed for a submission file and to detect how train/test were split.")
    target = st.text_input("Column to predict", value="", placeholder="leave empty = detect automatically",
                           help="Name of the answer column, exactly as in the CSV header. Only needed if the "
                                "automatic detection picks the wrong column.")
    share = st.select_slider("Use only part of the training rows", options=["10%", "25%", "50%", "75%", "100%"],
                             value="100%", help="For the learning demo: start small, then press "
                                                "'Add data & retrain' under the results.")
    if share != "100%":
        st.caption(f"Starts with {share} of the rows — add the rest later with *Continue learning*.")

    st.markdown("### ② AI agents")
    mode = st.radio("Who makes the judgement calls?", list(LLM_MODES), index=1 if key_present("anthropic") else 0,
                    label_visibility="collapsed")
    prov = LLM_MODES[mode][-1]
    st.caption(AGENT_HELP[mode])
    if prov in ("anthropic", "openrouter"):
        if key_present(prov):
            st.caption("✅ API key found in `.env`")
        else:
            st.warning("No API key in `.env` — this run will use the rules instead.")

    st.markdown("### ③ Speed")
    cpus = os.cpu_count() or 2
    n_jobs = st.slider("CPU cores", 1, cpus, max(1, min(cpus - 2, 6)),
                       help="More cores only matter for large data. Keep 1-2 free for the presentation.")
    budget = st.select_slider("Time limit", options=list(BUDGETS), value=rec_budget, format_func=lambda v: BUDGETS[v],
                              help="Upper limit for the whole run. The first model always finishes; optional extras "
                                   "are skipped when time is short.")
    go = st.button("▶ Run pipeline", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown("### Finished runs")
    past = sorted([p for p in RUNS.glob("*") if p.is_dir() and (p / "run_summary.json").is_file()],
                  key=lambda p: p.stat().st_mtime, reverse=True)[:40]
    labels = {p.name: p for p in past}
    mains = {f"main:{r['id']}": r for r in main_engine.records()[:20]}

    def _lab(k: str) -> str:
        if k == "—":
            return k
        if k.startswith("main:"):
            r = mains[k]
            s_ = main_engine.load(r)
            f1 = f"F1 {s_['macro_f1']:.3f}" if s_ and s_.get("macro_f1") is not None else "no result"
            return f"[main] {r['started'][11:16]} · {Path(r['train']).parent.name} · {f1}"
        return run_label(labels[k])
    pick = st.selectbox("Open a finished run (no recomputation)", ["—"] + list(labels) + list(mains), key="pick",
                        format_func=_lab)


def show_run(rd: Path) -> None:
    st.markdown(f"##### Run `{rd.name}`")
    st.markdown(stage_cards(stage_state(read_jsonl(rd / "log.jsonl"), True)), unsafe_allow_html=True)
    lin = get_lineage(rd)
    if lin.get("parent") and (RUNS / lin["parent"]).is_dir():
        render_comparison(RUNS / lin["parent"], rd)
    st.markdown("---")
    render_results(rd)


if st.session_state.get("queue"):
    queue = st.session_state["queue"]
    job = queue.pop(0)
    total = st.session_state.get("queue_total", 1)
    st.markdown(f"### 📈 Learning curve — run {total - len(queue)} of {total} ({job['lineage']['how']})")
    rd = launch_run(job["spec"], job["mode_args"], job["n_jobs"], job["budget"], job["lineage"])
    if queue:
        st.rerun()
    st.session_state.pop("queue", None)
    st.markdown("---")
    learning_curve_section(rd, with_button=False)
    st.markdown("---")
    render_results(rd)
elif st.session_state.get("pending"):
    job = st.session_state.pop("pending")
    st.markdown("### 🔁 Continue learning")
    rd = launch_run(job["spec"], job["mode_args"], job["n_jobs"], job["budget"], job["lineage"])
    if (RUNS / job["lineage"]["parent"]).is_dir():
        render_comparison(RUNS / job["lineage"]["parent"], rd)
    st.markdown("---")
    render_results(rd)
elif go:
    if choice.startswith("Upload"):
        if not up_train:
            st.error("Please upload a training CSV.")
            st.stop()
        d = UPLOADS / datetime.now().strftime("%Y%m%d-%H%M%S")
        d.mkdir(parents=True, exist_ok=True)
        (d / up_train.name).write_bytes(up_train.getvalue())
        spec = {"train": d / up_train.name, "test": None, "target": None}
        if up_test:
            (d / up_test.name).write_bytes(up_test.getvalue())
            spec["test"] = d / up_test.name
    else:
        with st.spinner("Preparing dataset …"):
            spec = resolve(dsets[choice])
    frac = int(share.rstrip("%")) / 100
    full = Path(spec["train"])
    spec = {**spec, "train": subset_csv(full, frac), "target": target.strip() or spec.get("target")}
    if use_main:
        rec = run_main_live(spec, prov == "openrouter", n_jobs, str(full), frac)
        st.markdown("---")
        show_main(rec)
    else:
        st.session_state.pop("current_main", None)
        rd = launch_run(spec, LLM_MODES[mode], n_jobs, budget, {"source_train": str(full), "fraction": frac, "step": 0})
        st.markdown("---")
        render_results(rd)
elif pick != "—" and pick.startswith("main:"):
    show_main(mains[pick])
elif pick != "—":
    show_run(labels[pick])
elif st.session_state.get("current_main"):
    rec = next((r for r in main_engine.records() if r["id"] == st.session_state["current_main"]), None)
    if rec:
        show_main(rec)
elif st.session_state.get("current_run"):
    show_run(Path(st.session_state["current_run"]))
else:
    st.info("Choose a dataset on the left and press **Run pipeline** — or open a finished run.")
    c = st.columns(3)
    c[0].markdown("**1 · Profile**  \nTypes, dates, missing values, duplicates, leaks and how train/test were split — "
                  "computed in Python.")
    c[1].markdown("**2 · Agents decide**  \nA strategist and a reviewer (Claude) judge column meaning and results "
                  "from a statistics-only table. Without a key, rules take over.")
    c[2].markdown("**3 · Train, test, ship**  \nHonest CV against baselines on identical folds, then a "
                  "self-contained project with 18 passing tests, a submission file — and continued learning "
                  "when new labeled data arrives.")
