"""Build the presentation website from the forecast outputs.

    python build_site.py                      # writes docs/index.html
    python build_site.py --repo https://github.com/you/resource-forecast

Run `python forecast.py` first. The page is one self-contained HTML file (data embedded),
so it works when opened by double-click and when served by GitHub Pages (Settings > Pages >
main branch, /docs folder).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import ACTIONS
from generate_data import RESOURCES

ROOT = Path(__file__).parent
GROWTH_FROM = "2027-01-06"  # first teaching day of the even semester (what-if slider starts here)
HIST_DAYS = 120


def build_data() -> dict:
    fc = pd.read_csv(ROOT / "outputs/forecast.csv", parse_dates=["date"])
    hist = pd.read_csv(ROOT / "data/utilization_history.csv", parse_dates=["date"])
    cal = pd.read_csv(ROOT / "data/calendar_history.csv", parse_dates=["date"])[["date", "phase"]]
    origin = fc["date"].min()
    d = lambda s: s.dt.strftime("%Y-%m-%d")

    resources = {}
    for key, r in RESOURCES.items():
        f = fc[fc.resource == key]
        h = hist[(hist.resource == key) & (hist.date >= origin - pd.Timedelta(days=HIST_DAYS))].merge(cal, on="date")
        ok = f.forecast_p50 > 0
        factor = float((f.forecast_p90[ok] / f.forecast_p50[ok]).median())
        resources[key] = dict(
            label=r["label"], unit=r["unit"], cap=r["cap"], factor=round(factor, 3), action=ACTIONS[key],
            hist=[[a, float(b), int(c)] for a, b, c in zip(d(h.date), h.requested, h.phase)],
            fc=[[a, float(b), float(c), int(p)] for a, b, c, p in zip(d(f.date), f.forecast_p50, f.forecast_p90, f.phase)],
        )

    # backtest tables
    acc = pd.read_csv(ROOT / "outputs/backtest_accuracy.csv")
    rows = []
    for key, r in RESOURCES.items():
        a = acc[acc.resource == key].set_index("model")["WAPE"]
        rows.append([r["label"], float(a["seasonal_naive"]), float(a["profile"]), float(a["gbm_p50"]),
                     float(a["gbm_p90 coverage"])])
    bt = pd.read_csv(ROOT / "outputs/backtest_predictions.csv")
    bt = bt[bt.gbm_p90.notna()]
    truth = bt.actual > bt.capacity
    flags = {"events": int(truth.sum()), "days": int(len(bt))}
    for name, col in [("naive", "seasonal_naive"), ("profile", "profile"), ("p50", "gbm_p50"), ("p90", "gbm_p90")]:
        fl = bt[col] > bt.capacity
        flags[name] = dict(tp=int((fl & truth).sum()), fp=int((fl & ~truth).sum()), fn=int((~fl & truth).sum()))

    return dict(
        origin=origin.strftime("%Y-%m-%d"), end=fc["date"].max().strftime("%Y-%m-%d"), growthFrom=GROWTH_FROM,
        students=int(fc["students"].iloc[0]), resources=resources,
        backtest=dict(rows=rows, flags=flags, folds=int(bt.origin.nunique()), horizon=90),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="", help="optional GitHub URL shown in the footer")
    ap.add_argument("--out", default="docs/index.html")
    ap.add_argument("--fragment", default="", help="also write the head/body-less variant used for publishing")
    a = ap.parse_args()

    tpl = (ROOT / "site_template.html").read_text(encoding="utf-8")
    data = json.dumps(build_data(), separators=(",", ":"))
    tpl = tpl.replace("/*DATA*/null", data).replace("/*REPO*/", a.repo)
    head, body = tpl.split("<!--BODY-->")
    full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            f"{head}</head>\n<body>\n{body}</body>\n</html>\n")
    out = ROOT / a.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(full, encoding="utf-8")
    print(f"wrote {out} ({len(full) / 1024:.0f} KB)")
    if a.fragment:
        Path(a.fragment).write_text(head + body, encoding="utf-8")
        print("wrote", a.fragment)


if __name__ == "__main__":
    main()
