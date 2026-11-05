import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import pandas as pd

    HERE = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(HERE))
    import hscore
    from common import DATA_DIR, dataset_of, read_window
    return DATA_DIR, HERE, alt, dataset_of, hscore, json, mo, pd, read_window


@app.cell
def _(mo):
    mo.md(
        """
        # Hermes SOC results explorer

        Independent exercise, separate from ACE. Reads `_runs/*/scores.json` written by
        `python score_all.py`, so it never calls a model. Pick a metric and a dataset, then compare _runs.
        """
    )
    return


@app.cell
def _(HERE, dataset_of, json, pd):
    _runs, _wins = [], []
    for _p in sorted((HERE / "runs").glob("*/scores.json")):
        _r = json.loads(_p.read_text())
        _info = _r.get("run_info", {})
        for _m, _s in _r["summary"].items():
            _runs.append({"run": _r["run"], "condition": _info.get("condition", ""), "metric": _m,
                         "mean": _s["mean"], "lo": _s["ci95"][0], "hi": _s["ci95"][1], "n": _s["n_windows"]})
        for _w, _v in _r["per_window"].items():
            _wins.append({"run": _r["run"], "window": _w, "dataset": dataset_of(_w),
                         **{k: _v[k] for k in ("f1", "precision", "recall", "purity", "fcr", "recovery",
                                              "n_groups", "n_events", "n_campaigns")},
                         "cost_usd": _v.get("cost_usd")})
    runs_df, wins_df = pd.DataFrame(_runs), pd.DataFrame(_wins)
    return runs_df, wins_df


@app.cell
def _(mo, wins_df):
    mo.stop(wins_df.empty, mo.md("No scored runs yet. Run `python score_all.py`."))
    metric = mo.ui.dropdown(["f1", "precision", "recall", "purity", "fcr", "recovery"], value="f1", label="Metric")
    dataset = mo.ui.dropdown(["all", "ait-ads", "stealthcup"], value="all", label="Dataset")
    mo.hstack([metric, dataset], justify="start")
    return dataset, metric


@app.cell
def _(alt, dataset, metric, mo, pd, wins_df):
    _d = wins_df if dataset.value == "all" else wins_df[wins_df.dataset == dataset.value]
    _g = _d.groupby("run")[metric.value]
    _agg = pd.DataFrame({"mean": _g.mean(), "n": _g.count(), "sd": _g.std()}).reset_index()
    _agg["se"] = _agg.sd / _agg.n ** 0.5
    _agg["lo"], _agg["hi"] = _agg["mean"] - 1.96 * _agg.se, _agg["mean"] + 1.96 * _agg.se
    _base = alt.Chart(_agg).encode(y=alt.Y("run:N", sort="-x", title=None))
    _bars = _base.mark_bar().encode(x=alt.X("mean:Q", title=f"mean {metric.value}"), tooltip=["run", "mean", "n"])
    _err = _base.mark_errorbar().encode(x=alt.X("lo:Q", title=""), x2="hi:Q")
    mo.vstack([mo.md(f"### {metric.value} by run ({dataset.value}); bars show a normal-approximation 95% interval "
                     "(the scorer's bootstrap CIs are in the table below)"), _bars + _err])
    return


@app.cell
def _(mo, runs_df):
    mo.vstack([mo.md("### Run summary with bootstrap 95% CIs (all windows)"),
               mo.ui.table(runs_df.round(3), selection=None)])
    return


@app.cell
def _(mo, wins_df):
    _names = sorted(wins_df.run.unique())
    # default to two runs scored on the same windows (a dev run vs a test run shares none)
    _wins = {n: set(wins_df[wins_df.run == n].window) for n in _names}
    _pair = next(((x, y) for x in _names for y in reversed(_names) if x != y and _wins[x] & _wins[y]),
                 (_names[0], _names[-1]))
    a = mo.ui.dropdown(_names, value=_pair[0], label="Run A")
    b = mo.ui.dropdown(_names, value=_pair[1], label="Run B")
    mo.vstack([mo.md("### Paired comparison (A minus B, same windows)"), mo.hstack([a, b], justify="start")])
    return a, b


@app.cell
def _(a, alt, b, hscore, json, HERE, metric, mo, pd, wins_df):
    _ra = json.loads((HERE / "runs" / a.value / "scores.json").read_text())
    _rb = json.loads((HERE / "runs" / b.value / "scores.json").read_text())
    _cmp = hscore.compare(_ra, _rb, metric.value)
    _f = lambda x: "-" if x is None else f"{x:.3f}"
    _lo, _hi = _cmp["ci95"]
    _verdict = ("no windows in common" if not _cmp["n_windows"] else
                "CI above 0 (A better)" if _cmp["a_beats_b"] else "CI includes 0 or is below it")
    _pa = wins_df[wins_df.run == a.value].set_index("window")[metric.value]
    _pb = wins_df[wins_df.run == b.value].set_index("window")[metric.value]
    _pair = pd.DataFrame({"A": _pa, "B": _pb}).dropna().reset_index()
    _diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="y")
    _pts = alt.Chart(_pair).mark_circle(size=70).encode(
        x=alt.X("B:Q", scale=alt.Scale(domain=[0, 1]), title=f"B ({b.value})"),
        y=alt.Y("A:Q", scale=alt.Scale(domain=[0, 1]), title=f"A ({a.value})"), tooltip=["window", "A", "B"])
    mo.vstack([
        mo.md(f"**{metric.value}: A minus B = {_f(_cmp['mean_diff'])}**, 95% CI [{_f(_lo)}, {_f(_hi)}] over "
              f"{_cmp['n_windows']} windows. {_verdict}. Points above the dashed line are windows where A wins."),
        _diag + _pts])
    return


@app.cell
def _(mo, wins_df):
    mo.md("### Calibration: do 0.8-confidence groups turn out right about 80% of the time?")
    cal_run = mo.ui.dropdown(sorted(wins_df.run.unique()), value=sorted(wins_df.run.unique())[0], label="Run")
    cal_run
    return (cal_run,)


@app.cell
def _(HERE, alt, cal_run, json, mo, pd):
    _cal = json.loads((HERE / "runs" / cal_run.value / "scores.json").read_text())["calibration"]
    _bins = pd.DataFrame(_cal["bins"])
    if _bins.empty:
        _out = mo.md("No groups in this run.")
    else:
        _diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="y")
        _pts = alt.Chart(_bins).mark_line(point=True).encode(
            x=alt.X("mean_confidence:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1]), title="share of groups correct"),
            size=alt.Size("n:Q"), tooltip=["bin", "n", "mean_confidence", "accuracy"])
        _out = mo.vstack([mo.md(f"ECE {_cal['ece']:.3f}, Brier {_cal['brier']:.3f}. A group is correct at purity >= 0.8."),
                         _diag + _pts])
    _out
    return


@app.cell
def _(mo, wins_df):
    mo.md("### Cost against quality (runs with usage files)")
    _has_cost = wins_df.dropna(subset=["cost_usd"]) if "cost_usd" in wins_df else wins_df.iloc[0:0]
    if _has_cost.empty:
        _view = mo.md("_No cost data yet: the first measured run fills this in._")
    else:
        import altair as _alt
        _view = _alt.Chart(_has_cost).mark_circle(size=60).encode(
            x=_alt.X("cost_usd:Q", title="USD per window"), y="f1:Q", color="run:N", tooltip=["run", "window", "cost_usd", "f1"])
    _view
    return


@app.cell
def _(HERE, alt, json, mo, pd):
    f = HERE / "runs" / "cost_estimate.json"
    if not f.exists():
        _out = mo.md("Run `python estimate_cost.py --json runs/cost_estimate.json` for the budget chart.")
    else:
        _est = json.loads(f.read_text())
        _rows = [{"scenario": _s, "condition": c, "usd": _v["total"]}
                for _s, e in _est.items() for c, _v in e["conditions"].items()]
        _df = pd.DataFrame(_rows)
        _chart = alt.Chart(_df).mark_bar().encode(
            x=alt.X("scenario:N", sort=["low", "base", "high"], title=None), y=alt.Y("usd:Q", title="USD"),
            color="condition:N", tooltip=["scenario", "condition", "usd"])
        _out = mo.vstack([mo.md("### Estimated spend by condition (assumption-based)"), _chart])
    _out
    return


@app.cell
def _(mo, wins_df):
    mo.md("### Window view: what the truth looks like next to what a run predicted")
    wsel = mo.ui.dropdown(sorted(wins_df.window.unique()), value=sorted(wins_df.window.unique())[0], label="Window")
    rsel = mo.ui.dropdown(sorted(wins_df.run.unique()), value=sorted(wins_df.run.unique())[0], label="Run")
    mo.hstack([wsel, rsel], justify="start")
    return rsel, wsel


@app.cell
def _(DATA_DIR, HERE, alt, json, mo, pd, read_window, rsel, wsel):
    _w = wsel.value
    _split = _w.split("-")[0]
    _truth = json.loads((DATA_DIR / "truth" / _split / f"{_w}.json").read_text())["labels"]
    _pred_f = HERE / "runs" / rsel.value / "predictions" / f"{_w}.json"
    if not _pred_f.exists():
        _out = mo.md(f"Run `{rsel.value}` has no prediction for `{_w}`.")
    else:
        _pred = json.loads(_pred_f.read_text())
        _gid = {e: _g["group_id"] for _g in _pred["groups"] for e in _g["event_ids"]}
        _df = pd.DataFrame(read_window(_w))
        _df["t"] = pd.to_datetime(_df.ts)
        _df["truth"] = _df.event_id.map(_truth)
        _df["predicted"] = _df.event_id.map(_gid).fillna("unassigned")
        _df["entity"] = _df.src_ip.fillna(_df.host).fillna("n/a")
        _enc = dict(x=alt.X("t:T", title="time"), y=alt.Y("entity:N", title=None),
                   tooltip=["event_id", "detector", "rule_desc", "truth", "predicted"])
        _top = alt.Chart(_df).mark_circle(size=45).encode(color=alt.Color("truth:N"), **_enc).properties(
            title="Ground truth (evaluation only)", height=220, width=620)
        _bot = alt.Chart(_df).mark_circle(size=45).encode(color=alt.Color("predicted:N"), **_enc).properties(
            title=f"Predicted by {rsel.value}", height=220, width=620)
        _out = alt.vconcat(_top, _bot).resolve_scale(x="shared")
    _out
    return


@app.cell
def _(HERE, alt, json, mo, pd, wins_df):
    mo.md("### Human-on-the-loop: send low-confidence groups to an analyst")
    _names = sorted(wins_df.run.unique())
    _rows = []
    for _n in _names:
        _sc = json.loads((HERE / "runs" / _n / "scores.json").read_text())
        for _d in _sc.get("deferral", []):
            if _d["purity_kept"] is not None:
                _rows.append({"run": _n, **_d})
    if not _rows:
        _out = mo.md("_No deferral data yet._")
    else:
        _df = pd.DataFrame(_rows)
        _out = alt.Chart(_df).mark_line(point=True).encode(
            x=alt.X("deferred:Q", title="share of groups sent to a human", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("purity_kept:Q", title="purity of what is auto-accepted", scale=alt.Scale(domain=[0, 1])),
            color="run:N", tooltip=["run", "threshold", "deferred", "purity_kept"])
    _out
    return


if __name__ == "__main__":
    app.run()
