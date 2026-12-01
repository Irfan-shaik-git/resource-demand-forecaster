# Academic resource demand forecast
Forecast origin **2026-11-29**, horizon **90 days** (to 2027-02-26). Enrolment scenario: admissions plan as-is.

## Backtest (rolling origin, 90-day horizon, expanding window; scored on folds 2-6)
Error = WAPE (sum of absolute errors / sum of actual demand); lower is better.

| Resource | Seasonal naive | Calendar profile | GBM (P50) | P90 coverage (target 90%) |
|---|---|---|---|---|
| Lecture classrooms | 17.7% | 3.8% | 4.4% | 91% |
| Computer labs | 22.0% | 6.8% | 5.1% | 86% |
| Lab equipment kits | 22.5% | 4.9% | 5.1% | 87% |
| Library reading seats | 13.5% | 10.0% | 4.7% | 90% |
| Science labs | 23.5% | 3.9% | 4.6% | 84% |
| Textbook copies on loan | 9.7% | 9.5% | 5.0% | 90% |

Detecting days when demand exceeds capacity (all resources, folds 2-6 pooled; gbm_p90 = P50 x calibrated safety factor):

| Model | Hits | False alarms | Misses | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| gbm_p50 | 9 | 8 | 30 | 0.53 | 0.23 | 0.32 |
| gbm_p90 | 36 | 186 | 3 | 0.16 | 0.92 | 0.28 |
| profile | 8 | 6 | 31 | 0.57 | 0.21 | 0.30 |
| seasonal_naive | 8 | 28 | 31 | 0.22 | 0.21 | 0.21 |

## Capacity risk windows in the forecast horizon

| Resource | Window | Flagged days | Peak P90 demand | Capacity | Peak gap | Suggested action |
|---|---|---|---|---|---|---|
| Lecture classrooms | 2026-11-30 → 2026-12-11 | 10 (7 at P50) | 549 | 480 | +69 room-hours/day | Hold overflow rooms / use exam halls, stagger sessions, confirm timetable clashes. |
| Lab equipment kits | 2026-11-30 → 2026-12-11 | 10 (7 at P50) | 463 | 400 | +63 kit-days in use | Pre-assemble and service kits, schedule batches, borrow from sister departments. |
| Library reading seats | 2026-11-30 → 2026-12-11 | 10 (8 at P50) | 8,436 | 7,200 | +1,236 seat-hours/day | Extend opening hours, open reading halls / classrooms as study space. |
| Science labs | 2026-11-30 → 2026-12-11 | 10 (10 at P50) | 194 | 160 | +34 lab-hours/day | Split practical batches across more days, add sessions, pre-book technicians. |
| Textbook copies on loan | 2026-11-30 → 2026-12-11 | 10 (5 at P50) | 6,114 | 5,600 | +514 concurrent loans | Shorten loan periods on exam titles, buy/borrow extra copies, push e-book access. |
| Lecture classrooms | 2027-01-27 → 2027-01-28 | 2 (0 at P50) | 484 | 480 | +4 room-hours/day | Hold overflow rooms / use exam halls, stagger sessions, confirm timetable clashes. |
| Computer labs | 2027-02-15 → 2027-02-15 | 1 (0 at P50) | 96 | 96 | +0 lab-hours/day | Extend lab hours, add evening/weekend slots, stagger assignment deadlines. |
| Computer labs | 2027-02-22 → 2027-02-25 | 4 (0 at P50) | 99 | 96 | +3 lab-hours/day | Extend lab hours, add evening/weekend slots, stagger assignment deadlines. |

Resources with TIGHT days (P90 above 90% of capacity, still within it): Computer labs (25 days), Lecture classrooms (34 days), Library reading seats (2 days), Science labs (36 days), Textbook copies on loan (5 days).

Risk labels: SHORTFALL = median forecast above capacity; AT RISK = P90 above capacity; TIGHT = P90 above 90% of capacity.