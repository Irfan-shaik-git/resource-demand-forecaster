"""Academic calendar, enrolment plan and calendar-driven features.

Everything here is *known in advance* (registrar calendar + admissions plan), which is
what makes a 90-day-ahead forecast possible without peeking at future demand.

The dates below are an illustrative Indian-university calendar (odd semester Aug-Dec,
even semester Jan-May, summer term Jun-Jul). Replace `build_calendar()` with the
registrar's real calendar (a CSV with date / phase / semester / academic-year columns)
and `ENROLMENT` with real admission numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Phase codes
TEACHING, MIDSEM, ENDSEM, BREAK, SUMMER = 0, 1, 2, 3, 4
PHASE_NAMES = {0: "teaching", 1: "mid-sem exams", 2: "end-sem exams", 3: "break", 4: "summer term"}

# Students on roll in the odd semester of each academic year (AY starts in August).
# Even semester = odd * EVEN_SEM_RETENTION. 2027 is the admissions plan (a forecast input).
ENROLMENT = {2022: 8500, 2023: 9000, 2024: 9600, 2025: 10300, 2026: 11000, 2027: 11500}
EVEN_SEM_RETENTION = 0.97

# Approximate festival dates (lunar calendar -> varies yearly). Replace with the official list.
DIWALI = ["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08", "2027-10-29"]
DUSSEHRA = ["2022-10-05", "2023-10-24", "2024-10-12", "2025-10-02", "2026-10-20", "2027-10-09"]
GURPURB = ["2022-11-08", "2023-11-27", "2024-11-15", "2025-11-05", "2026-11-24", "2027-11-14"]
HOLI = ["2023-03-08", "2024-03-25", "2025-03-14", "2026-03-04", "2027-03-22"]
FIXED_HOLIDAYS = [(8, 15), (10, 2), (12, 25), (1, 1), (1, 13), (1, 26), (4, 14)]  # month, day


def _blocks_for_year(y: int) -> list[tuple[pd.Timestamp, int, int]]:
    """(start_date, phase, semester_is_even) blocks for academic year starting Aug `y`."""
    rng = np.random.default_rng(y)  # registrar shifts exam dates a little every year
    j = lambda: int(rng.integers(-3, 4))
    mid1 = pd.Timestamp(y, 9, 21) + pd.Timedelta(days=j())
    end1 = pd.Timestamp(y, 11, 21) + pd.Timedelta(days=j())
    mid2 = pd.Timestamp(y + 1, 3, 11) + pd.Timedelta(days=j())
    end2 = pd.Timestamp(y + 1, 4, 26) + pd.Timedelta(days=j())
    d = lambda n: pd.Timedelta(days=n)
    return [
        (pd.Timestamp(y, 8, 1), TEACHING, 0),
        (mid1, MIDSEM, 0),
        (mid1 + d(10), TEACHING, 0),
        (end1, ENDSEM, 0),
        (end1 + d(25), BREAK, 0),
        (pd.Timestamp(y + 1, 1, 6), TEACHING, 1),
        (mid2, MIDSEM, 1),
        (mid2 + d(10), TEACHING, 1),
        (end2, ENDSEM, 1),
        (end2 + d(25), BREAK, 1),
        (pd.Timestamp(y + 1, 6, 11), SUMMER, 1),
    ]


def build_calendar(start: str, end: str, enrolment_growth: float = 0.0,
                   growth_from: str | None = None) -> pd.DataFrame:
    """Daily calendar with phase, semester, holiday flag and enrolment.

    enrolment_growth / growth_from: what-if scenario (+x% students from a given date).
    """
    blocks = []
    for y in range(2022, 2028):
        for s, ph, ev in _blocks_for_year(y):
            blocks.append((s, ph, ev, y))
    b = pd.DataFrame(blocks, columns=["start", "phase", "even", "ay"]).sort_values("start").reset_index(drop=True)
    b["end"] = b["start"].shift(-1) - pd.Timedelta(days=1)
    b = b.iloc[:-1]

    days = pd.DataFrame({"date": pd.date_range(start, end)})
    idx = np.searchsorted(b["start"].values, days["date"].values, side="right") - 1
    days["block_id"] = idx
    for c in ["phase", "even", "ay"]:
        days[c] = b[c].values[idx]
    days["block_start"] = b["start"].values[idx]

    # holidays
    hol = set()
    for y in range(2022, 2029):
        for m, dd in FIXED_HOLIDAYS:
            hol.add(pd.Timestamp(y, m, dd))
    for t in DIWALI:
        hol |= {pd.Timestamp(t) + pd.Timedelta(days=k) for k in range(-2, 3)}
    for t in DUSSEHRA + GURPURB + HOLI:
        hol.add(pd.Timestamp(t))
    days["is_holiday"] = days["date"].isin(hol).astype(int)

    # enrolment
    base = days["ay"].map(ENROLMENT).astype(float)
    days["students"] = base * np.where(days["even"] == 1, EVEN_SEM_RETENTION, 1.0)
    if enrolment_growth and growth_from:
        days.loc[days["date"] >= pd.Timestamp(growth_from), "students"] *= 1 + enrolment_growth

    # ---- exam-aware features ----
    ex = b[b["phase"].isin([MIDSEM, ENDSEM])]
    ex_start, ex_end, ex_type = ex["start"].values, ex["end"].values, ex["phase"].values
    dts = np.full(len(days), 60.0)
    dse = np.full(len(days), 60.0)
    nxt_type = np.zeros(len(days), dtype=int)
    dv = days["date"].values
    for i, t in enumerate(dv):
        # next exam start >= t
        k = np.searchsorted(ex_start, t, side="left")
        inside = (days["phase"].iat[i] in (MIDSEM, ENDSEM))
        if inside:
            dts[i] = 0
            nxt_type[i] = days["phase"].iat[i]
        elif k < len(ex_start):
            dts[i] = min(60, (ex_start[k] - t) / np.timedelta64(1, "D"))
            nxt_type[i] = ex_type[k]
        # last exam end < t
        k2 = np.searchsorted(ex_end, t, side="left") - 1
        if inside:
            dse[i] = 0
        elif k2 >= 0:
            dse[i] = min(60, (t - ex_end[k2]) / np.timedelta64(1, "D"))
    days["days_to_exam"] = dts
    days["days_since_exam"] = dse
    days["next_exam_type"] = nxt_type

    # semester progress: days since the semester's first teaching day (0 in breaks)
    sem_start = np.where(days["even"] == 1,
                         pd.to_datetime(days["ay"].add(1).astype(str) + "-01-06"),
                         pd.to_datetime(days["ay"].astype(str) + "-08-01"))
    days["days_into_sem"] = np.clip((days["date"].values - sem_start) / np.timedelta64(1, "D"), 0, 150)
    days["days_into_phase"] = (days["date"] - days["block_start"]).dt.days.clip(0, 120)
    # days until teaching restarts (ramp-up after a break)
    ts = b[b["phase"] == TEACHING]["start"].values
    k = np.searchsorted(ts, dv, side="left")
    k = np.minimum(k, len(ts) - 1)
    days["days_to_teaching"] = np.where(days["phase"] == TEACHING, 0,
                                        np.clip((ts[k] - dv) / np.timedelta64(1, "D"), 0, 60))

    # holiday adjacency
    h = days["is_holiday"].values
    days["near_holiday"] = (pd.Series(h).rolling(5, center=True, min_periods=1).max().values).astype(int)
    days["dow"] = days["date"].dt.dayofweek
    days["is_weekend"] = (days["dow"] >= 5).astype(int)
    doy = days["date"].dt.dayofyear
    days["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    days["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return days.drop(columns=["block_id", "block_start"])


FEATURES = ["dow", "is_weekend", "is_holiday", "near_holiday", "phase", "even",
            "days_to_exam", "days_since_exam", "next_exam_type", "days_into_sem",
            "days_into_phase", "days_to_teaching", "doy_sin", "doy_cos"]
CATEGORICAL = ["dow", "phase", "next_exam_type"]


def to_model_frame(cal: pd.DataFrame) -> pd.DataFrame:
    X = cal[FEATURES].copy()
    X["dow"] = pd.Categorical(X["dow"], categories=range(7))
    X["phase"] = pd.Categorical(X["phase"], categories=range(5))
    X["next_exam_type"] = pd.Categorical(X["next_exam_type"], categories=[0, 1, 2])
    return X
