# Model card: StrengthNet

What it does: gives every car in a Grand Prix a strength score, a retirement risk and a qualifying strength.
Those numbers drive every prediction, projection and simulated race in Pit Wall: Season Sim.

## Data

- **Jolpica-F1 API** (Ergast compatible), seasons 2010-2026: 352 races with results, grids, qualifying, sprints,
  pit stops and official standings. Points recomputed from finishing positions match the official driver and
  constructor totals in every season, using each era's rules (2014 double points, Spa 2021 half points,
  2021 and 2022+ sprint tables, the 2019-24 fastest-lap point, Racing Point's 2020 deduction).
- **FastF1 mirror**, 2021 and 2022 only: tyre stints, weather, safety cars, track outlines. Formula 1's own timing
  archive now asks for an account, which this project does not use, so other years are missing.
- Individual lap times are supported (`pitwall data fetch --laps`) but were not downloaded: at the API's polite rate
  that takes most of a day, and no feature needs them.

## Features

49 numbers per car, all computed by one forward pass through history, so a race can only see earlier races
(tested by rewriting the future and checking that nothing changes):

- driver: weighted form in races and qualifying, gap to pole, points, retirements, team-mate comparisons, Elo,
  experience, age, record at this circuit;
- team: the same kind of form, Elo, last season's rank, new team, driver has just moved;
- context: season progress, regulation era and reset years, sprint weekend, street circuit, length, corners, and how
  much passing, attrition, rain and safety cars this circuit has seen *before*;
- race-day mode only: grid slot, qualifying gap, grid penalties, pit-lane start.

Actual race-day weather is not used: a reliable pre-race source was not available, and tyre choice during the race would leak.

## Architecture

Embeddings for driver (8), team lineage (6) and circuit (4), joined with the standardised numbers, into an MLP of
128-64 units (layer norm, GELU, 0.3 dropout) plus a direct linear path, with three heads. Five networks are averaged.
Identities are hidden 25% of the time in training, so a rookie or a new team falls back on a shared "unknown" entry.

Loss: Plackett-Luce ranking over classified finishers with extra weight on the front (race), Plackett-Luce over
qualifying, and cross-entropy for retirements. Recent seasons count more (half-life four years). AdamW, 25 epochs.
There are two separate models: **race day** (grid known) and **pre-weekend**.

Calibration uses only out-of-sample predictions of earlier seasons: a temperature, a stretch for the front half of the
field, and a logistic correction for retirements.

## How choices were made

All tuning used 2018-2021. 2022-2026 are test seasons.

| Tried on 2018-2021 | Outcome |
| --- | --- |
| 256-128-64 at learning rate 0.0015 for 60 epochs (the starting point) | overfitted: order loss 1.621 v 1.574 after gentler training |
| 128-64 network | slightly better than 256-128-64 and half the size: kept |
| 3x weight on the front of the order | better winner odds, same order loss: kept |
| Attention across the field | no gain in order loss (1.575 v 1.574): dropped |
| Pit-stop, tyre-degradation and pit-crew features | no measurable gain: dropped, used in the race engine instead |
| Averaging with LightGBM | order loss 0.004 better, winner log loss 0.066 worse: not used |
| Stretching the front half in calibration | winner log loss 0.018 better, order loss 0.004 worse: kept |

Disclosure: the test seasons were scored more than once. The first run (race-day winner log loss 1.307) showed that
favourites were under-rated. The stretch was added after the same pattern was confirmed on 2018-2021 alone. Before the
second run (1.282) three disqualified cars were also re-labelled and an unused wet-race flag was removed. The final
figure, 1.278, additionally includes the 2022 mirror data, which had not finished downloading. The last re-run, from
retrained models, reproduced it exactly. The stretch is the only change that a look at the test results prompted.

## Backtest

115 races, 2022-2026. One model per season, trained only on earlier seasons; form features update race by race.
Higher is better for the first three columns, lower for the rest. Bold marks the best.

**Race day**

| Model | Winner | Top 3 | Spearman | Win log loss | Win Brier | Podium log loss | Podium Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **StrengthNet** | 56.5% | 64.9% | **0.806** | **1.278** | **0.603** | **0.217** | **0.068** |
| LightGBM | **60.0%** | 63.5% | 0.798 | 1.425 | 0.671 | 0.218 | 0.069 |
| Grid order | 57.4% | **66.1%** | 0.742 | 1.465 | 0.622 | 0.242 | 0.071 |
| Driver + team Elo | 41.7% | 49.3% | 0.733 | 1.739 | 0.760 | 0.266 | 0.086 |
| Driver Elo | 47.0% | 47.5% | 0.674 | 1.930 | 0.796 | 0.298 | 0.096 |
| Previous race | 38.3% | 50.7% | 0.550 | 2.160 | 0.831 | 0.320 | 0.095 |

**Before the weekend**

| Model | Winner | Top 3 | Spearman | Win log loss | Win Brier | Podium log loss | Podium Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **StrengthNet** | 46.1% | **56.2%** | **0.740** | **1.595** | **0.707** | 0.259 | **0.083** |
| LightGBM | **47.0%** | 53.3% | 0.735 | 1.684 | 0.752 | **0.258** | 0.084 |
| Driver + team Elo | 41.7% | 49.3% | 0.733 | 1.739 | 0.760 | 0.266 | 0.086 |
| Driver Elo | **47.0%** | 47.5% | 0.674 | 1.930 | 0.796 | 0.298 | 0.096 |
| Previous race | 38.3% | 50.7% | 0.550 | 2.160 | 0.831 | 0.320 | 0.095 |

In plain words:

- **Against the grid:** clearly better at ordering the whole field (+0.063 rank correlation, 95% interval +0.042 to
  +0.085) and at winner odds (0.187 lower log loss, +0.025 to +0.356). It is **not** better at naming the winner (56.5% v
  57.4%) or the podium trio (64.9% v 66.1%). Those gaps are one race in 115 and four podium places in 345.
- **Against Elo:** better on every race-day measure. Before the weekend it is clearly better at winner odds, but its
  overall order is not conclusively better than a combined driver and team Elo (+0.007, -0.004 to +0.017).
- **Against LightGBM:** clearly better odds, slightly better order, slightly fewer winners named.
- **Retirements** are close to unpredictable: log loss 0.359 against 0.369 for always guessing the average.

**Whole seasons**, projected before round 1. Rank correlation with the real final table; "last" repeats the previous year's table.

| Season | Drivers | last | Teams | last | Chance given to the eventual champion |
| --- | --- | --- | --- | --- | --- |
| 2022 | 0.84 | 0.79 | 0.81 | 0.79 | Verstappen 49% |
| 2023 | 0.87 | 0.78 | 0.87 | 0.84 | Verstappen 69% |
| 2024 | 0.90 | 0.85 | 0.88 | 0.81 | Verstappen 96% |
| 2025 | 0.80 | 0.70 | 0.83 | 0.70 | Norris 39% |
| 2026 | 0.71 | 0.69 | 0.64 | 0.74 | Antonelli 0.2% |

The full tables and calibration charts are in `src/pitwall/data/f1/` and on the in-game Model screen.

## The race engine bridge

Watched races use the full Pit Wall simulation. Strengths become seconds per lap and retirement risks become hazards.
Over 13 races from 2022-2026, played 60 times each, engine results matched the fast sampler to within 3 percentage points on win
chances, 5 on podiums and 0.7 of a place on average finish (root mean square, sampling noise included). At half distance the
figures are 4, 6 and 1.0. A test repeats a smaller version of this check. Winning margins are somewhat larger than in
reality: a median of about 10 seconds against 6.

## Known weaknesses

- **Rule changes.** The model gave 2026's champion almost no chance before that season and did worse than last year's
  constructors' table. Data from before the test seasons did not show consistently bigger shake-ups in reset years, so
  no extra uncertainty was added after the fact. Treat projections for a new era with suspicion.
- **Favourites are still a little under-rated in single races**: cars given 41% won 56% of the time, 60% won 77%.
- **Season odds can be too sure of themselves**, as 2026 showed. Five seasons are too few to check them properly.
- It knows nothing about practice pace, upgrades, injuries, weather forecasts or contract news.
- Pre-weekend predictions use the real list of starters, which in reality can change on the day.
- Season projections assume the round 1 line-up lasts all year.
- Replays of 2011-2018 use the final model, which has seen those seasons; the game says so.
- The coming season's line-up and calendar are copies of the latest ones until real ones are published. Edit them in the game.
