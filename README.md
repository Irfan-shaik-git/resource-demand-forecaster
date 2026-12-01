# Academic Resource Demand Forecasting System

Forecasts daily demand for shared academic resources (classrooms, labs, library seats,
textbook copies, equipment kits) up to 90+ days ahead and flags **when and by how much**
demand is expected to exceed capacity, so planning happens before the crunch.

## Quick start

```bash
pip install -r requirements.txt
python generate_data.py          # SYNTHETIC history (skip when you have real data)
python forecast.py               # backtest + 90-day forecast + report
python forecast.py --horizon 120 --enrolment-growth 0.05 --growth-from 2027-01-06 --out outputs_plus5
```

Outputs (`outputs/`): `report.md` (backtest + risk windows + actions), `forecast.csv`
(daily P50/P90, utilisation, risk label), `risk_windows.csv`, `forecast.png`,
`backtest_predictions.csv`, `backtest_accuracy.csv`.

## Website

`python build_site.py` turns the forecast outputs into `docs/index.html`, one self-contained page (data embedded).
Open it by double-click, or publish it free with GitHub Pages: repository Settings > Pages > Branch `main`, folder `/docs`.
Add `--repo https://github.com/<you>/<repo>` to show a source link in the footer.

## How it works

| Piece | What it does |
|---|---|
| `calendar_features.py` | Academic calendar -> features: weekday, holidays, phase (teaching / mid-sem / end-sem / break / summer), days to next exam, days since last exam, semester progress, days until teaching restarts, seasonality. Also the enrolment plan. |
| Model | Gradient boosting (scikit-learn `HistGradientBoostingRegressor`), one per resource, predicting demand **per enrolled student**, then multiplying by planned students. This keeps enrolment what-ifs working beyond the range seen in training (trees cannot extrapolate raw counts). |
| Uncertainty | P90 = P50 x a safety factor, taken from the 90th percentile of actual/forecast in earlier backtest folds only (no leakage). A direct quantile model under-covered (80-88%), the calibrated version gets about 84-91%. |
| Risk labels | `SHORTFALL` median > capacity, `AT RISK` P90 > capacity, `TIGHT` P90 > 90% of capacity, else `OK`. Consecutive flagged days merge into windows with a suggested action. |
| Backtest | Rolling-origin, 90-day horizon, expanding window, 6 folds, compared with a 364-day seasonal naive baseline and a calendar-profile mean (phase x weekday x holiday). |

## Using your own data

1. `data/utilization_history.csv`: columns `date, resource, requested, capacity`.
   Resource names must match the keys in `RESOURCES` (`generate_data.py`) or edit `forecast.py` to read them from your file.
2. Replace `build_calendar()` / `ENROLMENT` in `calendar_features.py` with the registrar's calendar and admissions plan.
3. Use **requested** demand (bookings, waitlists, timetable requests), not only *utilised*. Utilisation is capped at capacity, so the very peaks you want to predict would be invisible and the model would under-forecast them.

## Honest limitations

- The bundled data is synthetic (about 5% noise built in), so the accuracy figures describe the pipeline, not your university. Re-run the backtest on real data first.
- On this synthetic data the calendar-profile baseline is as good as or slightly better than the GBM for classrooms, science labs and equipment kits. The GBM clearly wins where demand ramps up before exams (library seats, textbooks) and for computer labs. Check the same comparison on your data before trusting the more complex model.
- P90 flags are an early-warning net: in the backtest they caught 92% of over-capacity days but with many false alarms (precision about 0.16). Median flags are more precise but miss most events. Choose the threshold by the cost of each mistake.
- Assumes stable per-student behaviour. Policy changes (e-books, hybrid classes, new curricula) shift it, so retrain monthly and compare forecast vs actual.
- Holiday dates are approximate, and one-off events (fests, conferences, strikes) are not modelled unless added as features.
- Next steps: per-building / per-lab granularity, hourly slots, a booking-system feed, and drift alerts.
