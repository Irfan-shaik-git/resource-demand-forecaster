"""Generate a SYNTHETIC utilisation history so the pipeline can be run end to end.

Replace data/utilization_history.csv with your real booking / timetable / library logs.
Required columns: date, resource, requested, capacity   (utilised is optional)

`requested` = demand (room-hours asked for, seat-hours, concurrent loans, ...).
Use booking requests / waitlists if you have them: if you only log *utilised* units,
demand above capacity is censored (you can never observe it) and the model will
under-forecast exactly the peaks you care about.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calendar_features import TEACHING, MIDSEM, ENDSEM, BREAK, SUMMER, build_calendar

# per_student: units per enrolled student on a normal teaching weekday
RESOURCES = {
    "classrooms": dict(label="Lecture classrooms", unit="room-hours/day", cap=480, per_student=0.040,
                       phase={TEACHING: 1.0, MIDSEM: 1.05, ENDSEM: 1.12, BREAK: 0.04, SUMMER: 0.20},
                       dow=[1, 1, 1, 1, .95, .35, .04], hol=0.03, ramp=0.0, exam_boost=(0, 0)),
    "computer_labs": dict(label="Computer labs", unit="lab-hours/day", cap=96, per_student=0.0075,
                          phase={TEACHING: 1.0, MIDSEM: 0.6, ENDSEM: 0.85, BREAK: 0.03, SUMMER: 0.15},
                          dow=[1, 1, 1, 1, .9, .3, .02], hol=0.03, ramp=0.22, exam_boost=(0, 0)),
    "science_labs": dict(label="Science labs", unit="lab-hours/day", cap=160, per_student=0.0125,
                         phase={TEACHING: 1.0, MIDSEM: 0.3, ENDSEM: 1.25, BREAK: 0.02, SUMMER: 0.10},
                         dow=[1, 1, 1, 1, 1, .5, .02], hol=0.03, ramp=0.05, exam_boost=(0, 0)),
    "library_seats": dict(label="Library reading seats", unit="seat-hours/day", cap=7200, per_student=0.38,
                          phase={TEACHING: 1.0, MIDSEM: 1.0, ENDSEM: 1.0, BREAK: 0.25, SUMMER: 0.35},
                          dow=[1, 1, 1, 1, .95, .85, .7], hol=0.5, ramp=0.0, exam_boost=(0.35, 0.80)),
    "textbook_copies": dict(label="Textbook copies on loan", unit="concurrent loans", cap=5600, per_student=0.30,
                            phase={TEACHING: 1.0, MIDSEM: 1.0, ENDSEM: 1.0, BREAK: 0.55, SUMMER: 0.40},
                            dow=[1, 1, 1, 1, 1, .92, .85], hol=0.85, ramp=0.0, exam_boost=(0.30, 0.70)),
    "equipment_kits": dict(label="Lab equipment kits", unit="kit-days in use", cap=400, per_student=0.028,
                           phase={TEACHING: 1.0, MIDSEM: 0.5, ENDSEM: 1.30, BREAK: 0.02, SUMMER: 0.10},
                           dow=[1, 1, 1, 1, 1, .4, .02], hol=0.03, ramp=0.10, exam_boost=(0, 0)),
}


def exam_pressure(days_to_exam: np.ndarray) -> np.ndarray:
    """0 far from an exam, rising linearly to 1 on the first exam day (3-week run-up)."""
    return np.clip(1 - days_to_exam / 21.0, 0, 1)


def simulate(cal: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    # semester progress 0..1 during teaching (project / assignment season builds up)
    progress = np.clip(cal["days_into_sem"].values / 100.0, 0, 1)
    pressure = exam_pressure(cal["days_to_exam"].values)
    for key, r in RESOURCES.items():
        phase_f = cal["phase"].map(r["phase"]).values
        dow_f = np.array(r["dow"])[cal["dow"].values]
        hol_f = np.where(cal["is_holiday"].values == 1, r["hol"], 1.0)
        a_mid, a_end = r["exam_boost"]
        amp = np.where(cal["next_exam_type"].values == ENDSEM, a_end,
                       np.where(cal["next_exam_type"].values == MIDSEM, a_mid, 0.0))
        boost = 1 + amp * pressure
        ramp = np.where(cal["phase"].values == TEACHING, 1 + r["ramp"] * progress, 1.0)
        mu = cal["students"].values * r["per_student"] * phase_f * dow_f * hol_f * boost * ramp
        noise = rng.lognormal(0, 0.05, len(cal))
        event = np.where(rng.random(len(cal)) < 0.02, rng.uniform(0.85, 1.20, len(cal)), 1.0)
        req = mu * noise * event
        rows.append(pd.DataFrame({
            "date": cal["date"], "resource": key, "requested": req.round(1),
            "capacity": r["cap"], "utilised": np.minimum(req, r["cap"]).round(1)}))
    return pd.concat(rows, ignore_index=True)


def main(out_dir: str = "data", last_day: str = "2026-11-28") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    cal = build_calendar("2023-07-01", last_day)
    hist = simulate(cal)
    hist.to_csv(out / "utilization_history.csv", index=False)
    cal.to_csv(out / "calendar_history.csv", index=False)
    print(f"wrote {len(hist):,} rows ({hist.date.min().date()} -> {hist.date.max().date()}) to {out}/")


if __name__ == "__main__":
    main()
