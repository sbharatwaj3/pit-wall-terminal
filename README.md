# Pit Wall: Season Sim

A full-screen motorsport strategy game for the terminal, in two parts:

- **Season Sim**: real Formula 1 seasons from 2010 to 2026. A neural network trained on real results predicts every race,
  10,000 simulated seasons show the title odds, and you can watch any race or take over a team's pit wall.
- **The Meridian Open Series**: the original game, with invented teams, drivers and circuits, a career mode and challenges.

You are not the driver. You are the person who decides when to stop, which tyres to fit and when to pray for rain.

Unofficial fan project, not associated with Formula 1. Race data comes from the
[Jolpica-F1 API](https://github.com/jolpica/jolpica-f1); check its terms before any commercial use.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
pitwall
```

Needs Python 3.11+ and a terminal of at least 80x24 with colour. It gets better with space:
from 118 columns you see map, predictor, weather and radio at once.
New here? Choose **Tutorial** in the main menu.

Saves, settings, replays, exports and statistics live in `~/.pitwall` (set `PITWALL_HOME` to move them).
The race data and trained models are included, so everything runs offline. Only `pitwall data fetch` and
`pitwall update` use the network.

## Season Sim

Open it from the main menu or with `pitwall season`.

1. **Project the coming season**, or **replay a past one** from any round. Pick the team you want to run.
2. The **hub** shows title odds, standings, calendar with favourites, records, and in a replay how your season compares
   with reality.
3. Before each race a **prediction card** shows win, podium, points and retirement chances. Then choose:

| Key | |
| --- | --- |
| `Q` | Quick sim: an instant result |
| `W` | Watch the race on the Pit Wall screen |
| `P` | Take the pit wall for your team |
| `R` | Use what really happened (replays) |
| `L` | Race distance for watching: 100%, 50% or 25% |

4. Afterwards: result against prediction, the biggest surprises, how the odds moved and, if you ran the pit wall, how many
   points your calls were worth compared with an AI in the same race.

**What if…** swaps drivers (`S` twice), brings in reserves (`H`), and changes strength (arrows) or retirement risk (`-` `+`).
`E` and `I` write and read a JSON file with the whole line-up and calendar. In the hub, `F` simulates the rest of
the season and `X` exports CSV and HTML.

### How good are the predictions?

Tested on 115 races from 2022 to 2026, each predicted by a model trained only on earlier seasons:

| Race day | Picks the winner | Order (Spearman) | Winner log loss |
| --- | --- | --- | --- |
| **StrengthNet** | 56.5% | **0.806** | **1.278** |
| LightGBM | **60.0%** | 0.798 | 1.425 |
| Starting grid | 57.4% | 0.742 | 1.465 |
| Driver + team Elo | 41.7% | 0.733 | 1.739 |

It is clearly better than the grid at ordering the field and at honest odds, and no better at simply naming the winner.
It badly misjudged 2026, the year the rules changed. [MODEL_CARD.md](MODEL_CARD.md) has everything, including what
did not work.

### Commands

```bash
pitwall season --headless                             # print the projection
pitwall season --headless --year 2021 --from-round 15 # replay from any round
pitwall season --write-lineup grid.json               # edit it, then use --lineup grid.json
pitwall update                                        # pull the newest race and refresh the projection
pitwall data check                                    # row counts and the points audit
pip install -e ".[ml]"                                # PyTorch and LightGBM, only for the next two
pitwall train                                         # retrain every model (about a minute)
pitwall backtest                                      # rerun the exam, write tables and charts
pitwall data fetch                                    # download everything again, politely (10 minutes or more)
```

## What it looks like

The race screen at 80x24: timing tower on the left, braille circuit map, your two drivers,
team radio, live commentary and the key bar.

```
 LAP 3/34  GREEN  Caldera Free Port          ACH: instruct push  DRY 38°C   16x
 P  CAR     GAP    INT TYR S                    ⢀⡤⠴⠒⠒⠒⠲⠤⡀               ⢀⣀
 1 ▌OKO  LEADER        M 2 0                   ⡰⠁       ⠘⡄          ⢀⠖⠉⠉⠉ ⠉⠉⠑⢦⡀
 2 ▌VLK    +0.4   +0.4‹H 2 0                   ⡇         ⠙⣄        ⡰⠃         ⢣
 3 ▌ARV    +1.5   +1.0 H 2 0                   ⣹          ⠈⠒⠤⠤⠤⠤⠤⠴⠚⠁          ⢸
 4 ▌CAS    +1.8   +0.3‹M 2 0           ⣀⣀⡀  ⢀⣠⠴⠁                              ⡼
 5 ▌TOL    +2.3   +0.5‹S 2 0         ⢠⠏  ⠈⠉⠉⠉                       ●⣀⣀⣀⣀⣀⣀⣀⣠⠜⠁
 6 ▌ROU    +2.8   +0.5‹S 2 0         ⡏                            ●●
 7 ▌DRZ    +3.3   +0.5‹M 2 0         ⡇                            B
 8 ▌QUI    +3.6   +0.3‹S 2 0         ⠱⣄                          ●⠃
 9 ▌MRX    +4.1   +0.5‹S 2 0          ⠈⠓⠲⠤⠤⠤⠤⠤⠤⠖⠒⠒⠒⠒⠒A⠒⠒⠒⠒●●⠤⠤●⠔●●
10 ▌HDN    +4.9   +0.8‹M 2 0         A Tomas Verrilhao  P20 ▼9
11►▌ACHB   +5.8   +0.9‹S 2 0         H 0L wear                  0%  72°C COLD
12 ▌FEN    +8.0   +2.2 S 2 0         Fuel 45.3kg +1.0L Bat ▮▮▮▮▯ Eng STD NORM
13 ▌DEV    +8.4   +0.4‹S 2 0         NEUTRAL  ↑NKE 1.8              ▁█ 1:32.923
14 ▌BRV    +9.0   +0.6‹M 2 0         B Wren Achterdal  P11 ▲1
15 ▌STV    +9.5   +0.5‹S 2 0         S 2L wear ▊                6% 110°C HOT
16 ▌MKV   +10.0   +0.5‹S 2 0         Fuel 45.2kg +0.9L Bat ▮▮▯▯▯ Eng STD NORM
17 ▌PEL   +11.1   +1.0 M 2 0         PUSH  ↑HDN 0.9  ↓FEN 2.2       █▁ 1:25.550
18 ▌WHI   +12.2   +1.1 M 2 0        L2 ACH: Push. Got it.
19 ▌NKE   +13.0   +0.8‹H 2 0        L2 ENG: Box this lap, box, box. hard tyres
20 ▌VERA  +14.8   +1.8 H 0 1          are ready.
 LIVE  L2 In comes Verrilhao for hard tyres.  · L2 Roukemoor takes Drezmir into…
 P pit E engine F fuel U/D/N/T orders R radar V view TAB car 1-4 speed ? help
```

Other screens, in words:

- **Strategy predictor** (press V): one row per option (stay out, box now, 1 stop, 2 stops) with the
  average finish, the likely range, the chance of points and a podium, and the planned stops.
- **Race report**: result table, a lap chart drawn with coloured lines, tyre stints as coloured blocks
  with a letter at each stop, fastest laps, places gained and lost, key moments and race facts.
- **Career headquarters**: car ratings as bars with your rank out of ten, driver moods, news, and menus
  for standings, calendar, development tree, parts, finance and sponsors.

## Controls

| Key | Race |
| --- | --- |
| `P` then `S` `M` `H` `I` `W` | Call the selected car in for soft, medium, hard, inter or wet |
| `P` then `X` | Cancel the call |
| `E` / `F` | Cycle engine mode / fuel mode |
| `U` `D` `N` `T` | Orders: push, defend, neutral, let the team-mate by |
| `TAB` | Switch car |
| `R` | Fresh weather radar (once a minute) |
| `V` | Cycle the main view: map, predictor, weather, radio |
| `A` | Give the car to an AI strategist, or take it back |
| `1` `2` `3` `4` / `SPACE` | 1x, 2x, 4x, 16x / pause |
| `END` | Simulate to the flag |
| `?` / `ESC` | Help / leave |

| Mode | Keys |
| --- | --- |
| Hot seat, player 1 | `Q` car, `W` pick tyre, `S` box or cancel, `E` engine, `D` fuel, `F` orders |
| Hot seat, player 2 | `U` car, `I` pick tyre, `K` box or cancel, `O` engine, `L` fuel, `P` orders |
| Hot seat, shared | `SPACE` pause, `1`-`4` speed, `TAB` view, `Z` radar |
| Replay | arrows 30 s, `[` `]` lap, `<` `>` event, `HOME` `END`, plus pause, speed and view |
| Menus | arrows, `ENTER`, `ESC`; `X` exports CSV and HTML from a report or headquarters |

## Meridian Open Series modes

- **Quick Race**: any circuit, team, distance and weather, or a preset.
- **Career**: practice, three-round knockout qualifying and race, twelve times a season. Budget cap,
  18-step development tree, engine and gearbox allocation, sponsors, morale, contracts, a winter driver
  market and changing regulations. Saved as versioned JSON after every session.
- **Challenges**: ten scenarios with bronze, silver and gold. Doing nothing never wins gold; the tests check it.
- **Hot Seat**: two strategists, one keyboard.
- **Replays**: every finished race, rebuilt from its seed and your decisions, with free scrubbing.
- **Circuits**: browse, or generate and keep new ones.

**Accessibility** (Settings): a high-contrast palette, position numbers instead of coloured dots on the map,
letters instead of blocks in the tyre chart, and shapes for overtake zones.

## Command line tools

```bash
pitwall sim --track samaar --seed 7 --weather storm --export out/   # headless race, CSV + HTML
pitwall generate-track --seed 12 --style mountain                    # print a new circuit as TOML
pitwall check                                                        # validate your custom files
```

## Add a circuit

Put a `.toml` file in `~/.pitwall/tracks/`. Copy one from `src/pitwall/data/tracks/`, or start from
`pitwall generate-track`. The parts that matter most:

```toml
id = "my_track"            # unique, lower case
name = "My Track"
location = "Somewhere"
style = "street"
length_km = 5.2
laps = 58
pit_loss_s = 21.0          # what a normal stop costs
abrasion = 1.0             # tyre wear multiplier
grip = 1.0                 # cornering grip; street circuits are around 0.6
overtaking = 0.6           # 0 = procession, 1 = slipstream festival
evolution = 0.4            # how much grip rubber adds during a race
sector_splits = [0.33, 0.66]

[climate]
air_temp = 22
track_temp = 31
rain_chance = 0.2

[[overtake_zones]]         # lap fractions; may wrap past the line
start = 0.93
end = 0.08

[layout]                   # a closed loop, x right, y down, any scale; the first point is the start line
points = [[40, 44], [68, 44], [80, 40], [88, 28], [60, 10], [20, 8], [8, 30]]
corner_names = ["First", "Second"]
```

You draw the shape; lap time, corners, straights and braking zones are worked out from it.
Run `pitwall check` to see whether it is raceable.

## Add a team or driver

Copy `src/pitwall/data/grid.toml` to `~/.pitwall/grid.toml` and edit it. It replaces the built-in grid.
Every `[[teams]]` entry needs exactly two `[[drivers]]` whose `team` matches its `id`; driver ids, codes and
numbers must be unique. Career mode expects ten teams.

## How it works

```
sim/       pure Python + numpy, no UI, strict typing
  specs, loader    validated TOML data            track      spline, speed profile, 24 mini-sectors
  tyres, fuel      wear, heat, cliff, modes       weather    rain fronts, water, drying line, forecasts
  engine           the race                       overtake   passing and contact odds
  strategy         planner + AI strategists       predictor  vectorised Monte Carlo
  sessions         practice, qualifying           trackgen   procedural circuits
f1/        Season Sim
  client, store    polite cached download, SQLite, validation    lineage   which team became which
  points           scoring rules of each era                     features  what was known before each race
  train, net       StrengthNet in PyTorch, inference in numpy     calibrate honest probabilities
  backtest         walk-forward exam and baselines                pl        ranking maths
  seasonsim        10,000 championships at once                   game      saves, races, what-ifs
  bridge           model strengths into engine races and back     bundle    shipped data and models
career/    seasons, development tree, market, saves with migrations
stats/     SQLite records, CSV and HTML exports
story.py   radio and commentary, generated from race events
replay.py  replay files and random access
ui/        Textual screens; render.py and report.py are pure "state in, text out" functions
```

- **The clock** ticks in 0.25 s steps and decisions take effect on ticks. Between ticks each car carries the
  exact time it reaches its next mini-sector, and all modelling happens at those crossings. Watching live,
  skipping ahead and replaying therefore give bit-identical races, and a full race takes about 0.3 s.
- **Randomness** comes from separate seeded streams for weather, race control, each car and each AI
  strategist, so your decisions never change the weather.
- **The predictor** copies a small snapshot of the race and simulates the remaining laps 160 times per
  strategy in a background thread.
- **Replays** store only the race configuration and your decisions. A fingerprint proves the re-run matches.

## Development

```bash
pip install -e ".[dev]"
pytest -n 4                                      # everything
PITWALL_FULL_DISTANCE=1 pytest tests/test_seasons.py   # 100 seasons over full race distance
ruff check . && ruff format --check . && mypy
```
