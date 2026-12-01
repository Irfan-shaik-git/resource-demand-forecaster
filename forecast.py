"""Academic resource demand forecasting: backtest, 90-day forecast, shortfall report.

Usage:
    python forecast.py                                   # defaults: history in data/, 90-day horizon
    python forecast.py --horizon 120 --enrolment-growth 0.04 --growth-from 2027-01-06
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from calendar_features import ENDSEM, MIDSEM, build_calendar, to_model_frame
from generate_data import RESOURCES

# colours: one categorical hue for the forecast, neutrals for history/capacity, status reds for risk
C_FC, C_BAND, C_HIST, C_CAP, C_RISK = "#2a6fdb", "#a9c6f2", "#7d8590", "#1f2328", "#d1242f"

ACTIONS = {
    "classrooms": "Hold overflow rooms / use exam halls, stagger sessions, confirm timetable clashes.",
    "computer_labs": "Extend lab hours, add evening/weekend slots, stagger assignment deadlines.",
    "science_labs": "Split practical batches across more days, add sessions, pre-book technicians.",
    "library_seats": "Extend opening hours, open reading halls / classrooms as study space.",
    "textbook_copies": "Shorten loan periods on exam titles, buy/borrow extra copies, push e-book access.",
    "equipment_kits": "Pre-assemble and service kits, schedule batches, borrow from sister departments.",
}


# ----------------------------------------------------------------------------- models
def gbm(loss="squared_error", q=None) -> HistGradientBoostingRegressor:
    kw = dict(loss=loss, learning_rate=0.05, max_iter=300, max_depth=5, min_samples_leaf=15,
              l2_regularization=1.0, categorical_features="from_dtype", random_state=0)
    if q is not None:
        kw["quantile"] = q
    return HistGradientBoostingRegressor(**kw)


def fit_predict(train_cal, train_rate, test_cal):
    """Models the demand *per enrolled student* so enrolment scenarios extrapolate linearly."""
    Xtr, Xte = to_model_frame(train_cal), to_model_frame(test_cal)
    r50 = np.maximum(gbm().fit(Xtr, train_rate).predict(Xte), 0)
    return r50 * test_cal["students"].values


def profile_baseline(train_cal, train_rate, test_cal):
    """Calendar-profile mean: average rate by phase x weekday x holiday."""
    keys = ["phase", "dow", "is_holiday"]
    prof = train_cal[keys].assign(r=train_rate).groupby(keys)["r"].mean()
    r = test_cal[keys].merge(prof.reset_index(), on=keys, how="left")["r"].values
    return np.nan_to_num(r) * test_cal["students"].values


def seasonal_naive(hist_rate_by_date: pd.Series, test_cal):
    """Same weekday last year (364 days back), rescaled to current enrolment."""
    prev = test_cal["date"] - pd.Timedelta(days=364)
    return hist_rate_by_date.reindex(prev).values * test_cal["students"].values


# ----------------------------------------------------------------------------- backtest
def backtest(hist: pd.DataFrame, cal: pd.DataFrame, horizon: int) -> pd.DataFrame:
    origins = pd.date_range("2025-06-01", periods=6, freq="92D")
    recs = []
    for o in origins:
        end = o + pd.Timedelta(days=horizon - 1)
        if end > hist["date"].max():
            continue
        tr_c = cal[cal["date"] < o]
        te_c = cal[(cal["date"] >= o) & (cal["date"] <= end)]
        for res in RESOURCES:
            h = hist[hist.resource == res].set_index("date")
            tr_rate = (h.loc[tr_c["date"], "requested"].values / tr_c["students"].values)
            act = h.loc[te_c["date"], "requested"].values
            cap = h["capacity"].iloc[0]
            rate_series = pd.Series(tr_rate, index=tr_c["date"])
            p50 = fit_predict(tr_c, tr_rate, te_c)
            prof = profile_baseline(tr_c, tr_rate, te_c)
            snaive = seasonal_naive(rate_series, te_c)
            recs.append(pd.DataFrame({
                "origin": o, "resource": res, "date": te_c["date"].values, "actual": act, "capacity": cap,
                "gbm_p50": p50, "profile": prof, "seasonal_naive": snaive}))
    return add_calibrated_p90(pd.concat(recs, ignore_index=True))


def p90_factors(bt: pd.DataFrame) -> dict:
    """90th percentile of actual / median-forecast, per resource (the safety multiplier)."""
    r = bt[bt.gbm_p50 > 0].assign(ratio=lambda d: d.actual / d.gbm_p50)
    return r.groupby("resource")["ratio"].quantile(0.9).to_dict()


def add_calibrated_p90(bt: pd.DataFrame) -> pd.DataFrame:
    """P90 = P50 x safety factor learned ONLY from earlier folds (no leakage). Fold 1 has none."""
    bt = bt.copy()
    bt["gbm_p90"] = np.nan
    origins = sorted(bt.origin.unique())
    for i, o in enumerate(origins[1:], start=1):
        fac = p90_factors(bt[bt.origin.isin(origins[:i])])
        m = bt.origin == o
        bt.loc[m, "gbm_p90"] = bt.loc[m, "gbm_p50"] * bt.loc[m, "resource"].map(fac)
    return bt


def score(bt: pd.DataFrame):
    bt = bt[bt.gbm_p90.notna()]  # same days for every model
    rows, flag_rows = [], []
    for res, g in bt.groupby("resource"):
        for m in ["seasonal_naive", "profile", "gbm_p50"]:
            ok = g[m].notna()
            e = (g.loc[ok, m] - g.loc[ok, "actual"]).abs()
            rows.append(dict(resource=res, model=m, WAPE=e.sum() / g.loc[ok, "actual"].sum(),
                             MAE=e.mean(), n=ok.sum()))
        rows.append(dict(resource=res, model="gbm_p90 coverage", WAPE=(g.actual <= g.gbm_p90).mean(),
                         MAE=np.nan, n=len(g)))
        truth = g.actual > g.capacity
        for m, flag in [("seasonal_naive", g.seasonal_naive > g.capacity), ("profile", g.profile > g.capacity),
                        ("gbm_p50", g.gbm_p50 > g.capacity), ("gbm_p90", g.gbm_p90 > g.capacity)]:
            flag_rows.append(dict(resource=res, model=m, tp=int((flag & truth).sum()),
                                  fp=int((flag & ~truth).sum()), fn=int((~flag & truth).sum())))
    acc = pd.DataFrame(rows)
    fl = pd.DataFrame(flag_rows)
    tot = fl.groupby("model")[["tp", "fp", "fn"]].sum()
    tot["precision"] = tot.tp / (tot.tp + tot.fp).replace(0, np.nan)
    tot["recall"] = tot.tp / (tot.tp + tot.fn).replace(0, np.nan)
    tot["f1"] = 2 * tot.precision * tot.recall / (tot.precision + tot.recall)
    return acc, tot


# ----------------------------------------------------------------------------- forecast
def risk_label(p50, p90, cap):
    if p50 > cap:
        return "SHORTFALL"
    if p90 > cap:
        return "AT RISK"
    if p90 > 0.9 * cap:
        return "TIGHT"
    return "OK"


def make_forecast(hist, cal_all, origin, horizon, growth, growth_from, factors):
    cal_f = build_calendar(str(origin.date()), str((origin + pd.Timedelta(days=horizon - 1)).date()),
                           growth, growth_from)
    tr_c = cal_all[cal_all["date"] < origin]
    out = []
    for res, r in RESOURCES.items():
        h = hist[hist.resource == res].set_index("date")
        tr_rate = h.loc[tr_c["date"], "requested"].values / tr_c["students"].values
        p50 = fit_predict(tr_c, tr_rate, cal_f)
        p90 = p50 * factors[res]
        d = pd.DataFrame({"date": cal_f["date"], "resource": res, "label": r["label"], "unit": r["unit"],
                          "students": cal_f["students"].round(0), "phase": cal_f["phase"],
                          "forecast_p50": p50.round(1), "forecast_p90": p90.round(1), "capacity": r["cap"]})
        d["util_p50"] = (d.forecast_p50 / d.capacity).round(3)
        d["util_p90"] = (d.forecast_p90 / d.capacity).round(3)
        d["risk"] = [risk_label(a, b, c) for a, b, c in zip(d.forecast_p50, d.forecast_p90, d.capacity)]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def risk_windows(fc: pd.DataFrame, gap_days: int = 3) -> pd.DataFrame:
    rows = []
    for res, g in fc.groupby("resource"):
        g = g.sort_values("date")
        flagged = g[g.risk.isin(["SHORTFALL", "AT RISK"])]
        if flagged.empty:
            continue
        grp = (flagged["date"].diff().dt.days.gt(gap_days)).cumsum()
        for _, w in flagged.groupby(grp):
            rows.append(dict(
                resource=res, label=w.label.iloc[0], start=w.date.min().date(), end=w.date.max().date(),
                flagged_days=len(w), shortfall_days=int((w.risk == "SHORTFALL").sum()),
                peak_p90=w.forecast_p90.max(), capacity=w.capacity.iloc[0], unit=w.unit.iloc[0],
                peak_gap=round(w.forecast_p90.max() - w.capacity.iloc[0], 1),
                peak_util_p90=round(w.util_p90.max(), 2), action=ACTIONS[res]))
    return pd.DataFrame(rows).sort_values(["start", "resource"]) if rows else pd.DataFrame()


# ----------------------------------------------------------------------------- outputs
def plot(hist, fc, cal_all, cal_f, origin, path):
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=False)
    for ax, (res, r) in zip(axes.ravel(), RESOURCES.items()):
        h = hist[(hist.resource == res) & (hist.date >= origin - pd.Timedelta(days=60))]
        f = fc[fc.resource == res]
        ax.plot(h.date, h.requested, color=C_HIST, lw=1.2, label="Actual demand")
        ax.fill_between(f.date, f.forecast_p50, f.forecast_p90, color=C_BAND, alpha=.7, lw=0, label="P50–P90 range")
        ax.plot(f.date, f.forecast_p50, color=C_FC, lw=1.6, label="Forecast (P50)")
        ax.axhline(r["cap"], color=C_CAP, ls="--", lw=1.1, label="Capacity")
        bad = f[f.risk.isin(["SHORTFALL", "AT RISK"])]
        ax.scatter(bad.date, bad.forecast_p90, s=14, color=C_RISK, zorder=5, label="P90 above capacity")
        ax.axvline(origin, color=C_HIST, lw=.8)
        ax.set_title(f"{r['label']} ({r['unit']})", loc="left", fontsize=11)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.set_ylim(0, max(r["cap"] * 1.25, f.forecast_p90.max() * 1.08))
        ax.grid(axis="y", color="#e5e7eb", lw=.7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle("", y=1)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_report(path, origin, horizon, growth, acc, flags, windows, fc):
    pivot = acc[acc.model != "gbm_p90 coverage"].pivot(index="resource", columns="model", values="WAPE")
    pivot = pivot[["seasonal_naive", "profile", "gbm_p50"]]
    cov = acc[acc.model == "gbm_p90 coverage"].set_index("resource")["WAPE"]
    L = [f"# Academic resource demand forecast",
         f"Forecast origin **{origin.date()}**, horizon **{horizon} days** (to {(origin + pd.Timedelta(days=horizon-1)).date()}). "
         f"Enrolment scenario: {'+%.0f%% from growth date' % (growth*100) if growth else 'admissions plan as-is'}.\n",
         "## Backtest (rolling origin, 90-day horizon, expanding window; scored on folds 2-6)",
         "Error = WAPE (sum of absolute errors / sum of actual demand); lower is better.\n",
         "| Resource | Seasonal naive | Calendar profile | GBM (P50) | P90 coverage (target 90%) |", "|---|---|---|---|---|"]
    for res in pivot.index:
        p = pivot.loc[res]
        L.append(f"| {RESOURCES[res]['label']} | {p.seasonal_naive:.1%} | {p.profile:.1%} | {p.gbm_p50:.1%} | {cov[res]:.0%} |")
    L += ["", "Detecting days when demand exceeds capacity (all resources, folds 2-6 pooled; gbm_p90 = P50 x calibrated safety factor):\n",
          "| Model | Hits | False alarms | Misses | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for m, r in flags.iterrows():
        f = lambda x: "n/a" if pd.isna(x) else f"{x:.2f}"
        L.append(f"| {m} | {int(r.tp)} | {int(r.fp)} | {int(r.fn)} | {f(r.precision)} | {f(r.recall)} | {f(r.f1)} |")
    L += ["", "## Capacity risk windows in the forecast horizon"]
    if windows.empty:
        L.append("No resource is forecast to exceed capacity (P90) in the horizon.")
    else:
        L += ["", "| Resource | Window | Flagged days | Peak P90 demand | Capacity | Peak gap | Suggested action |",
              "|---|---|---|---|---|---|---|"]
        for _, w in windows.iterrows():
            L.append(f"| {w.label} | {w.start} → {w.end} | {w.flagged_days} ({w.shortfall_days} at P50) | "
                     f"{w.peak_p90:,.0f} | {w.capacity:,} | +{w.peak_gap:,.0f} {w.unit} | {w.action} |")
    tight = fc[fc.risk == "TIGHT"].groupby("label").size()
    if len(tight):
        L += ["", "Resources with TIGHT days (P90 above 90% of capacity, still within it): " +
              ", ".join(f"{k} ({v} days)" for k, v in tight.items()) + "."]
    L += ["", "Risk labels: SHORTFALL = median forecast above capacity; AT RISK = P90 above capacity; "
          "TIGHT = P90 above 90% of capacity."]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", default="data/utilization_history.csv")
    ap.add_argument("--origin", default=None, help="forecast start date (default: day after last history)")
    ap.add_argument("--horizon", type=int, default=90)
    ap.add_argument("--enrolment-growth", type=float, default=0.0, help="what-if, e.g. 0.05 = +5%% students")
    ap.add_argument("--growth-from", default=None, help="date the extra students arrive")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    hist = pd.read_csv(a.history, parse_dates=["date"])
    origin = pd.Timestamp(a.origin) if a.origin else hist["date"].max() + pd.Timedelta(days=1)
    cal_all = build_calendar(str(hist["date"].min().date()), str(hist["date"].max().date()))
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    print("Backtesting...")
    bt = backtest(hist, cal_all, a.horizon)
    acc, flags = score(bt)
    bt.to_csv(out / "backtest_predictions.csv", index=False)
    acc.to_csv(out / "backtest_accuracy.csv", index=False)
    print(acc.pivot(index="resource", columns="model", values="WAPE").round(3))
    print(flags.round(2))

    print("Forecasting...")
    fac = p90_factors(bt)
    print("P90 safety factors:", {k: round(v, 3) for k, v in fac.items()})
    fc = make_forecast(hist, cal_all, origin, a.horizon, a.enrolment_growth, a.growth_from, fac)
    fc.to_csv(out / "forecast.csv", index=False)
    win = risk_windows(fc)
    win.to_csv(out / "risk_windows.csv", index=False)
    cal_f = build_calendar(str(origin.date()), str((origin + pd.Timedelta(days=a.horizon - 1)).date()))
    plot(hist, fc, cal_all, cal_f, origin, out / "forecast.png")
    write_report(out / "report.md", origin, a.horizon, a.enrolment_growth, acc, flags, win, fc)
    print(win[["label", "start", "end", "flagged_days", "peak_p90", "capacity"]].to_string(index=False)
          if len(win) else "no risk windows")


if __name__ == "__main__":
    main()
