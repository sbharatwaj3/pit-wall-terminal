"""Long-run sanity: many seasons, played headless.

By default 100 full 12-race seasons are simulated over short race distances, spread over the
CPU cores. Set PITWALL_FULL_DISTANCE=1 to run them over 100% distance instead.
"""

import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest

from pitwall.career import season as rules
from pitwall.sim.engine import Race
from pitwall.sim.loader import load_grid

from .conftest import make_config

SEASONS = 100
DISTANCE = 1.0 if os.environ.get("PITWALL_FULL_DISTANCE") else 0.15


def play_season(seed: int) -> dict:
    """One fresh career, one full season. Runs in a worker process."""
    career = rules.new_career("bulk", load_grid().teams[seed % 10].id, seed)
    strength = {t.id: t.power + t.aero for t in career.teams}
    wins = dict.fromkeys(strength, 0)
    retired = 0
    winners = set()
    while not career.season_over:
        race = rules.simulate_round(career, DISTANCE)
        rows = race.classification()
        assert sorted(r.position for r in rows) == list(range(1, 21))
        wins[rows[0].team_id] += 1
        winners.add(rows[0].driver_id)
        retired += sum(r.time is None for r in rows)
    points = {s.id: s.points for s in rules.team_standings(career)}
    champion = rules.driver_standings(career)[0].id
    rules.close_season(career)
    rules.start_next_season(career)
    assert career.season == 2
    return {
        "strength": strength, "wins": wins, "points": points, "retired": retired / 12,
        "winners": len(winners), "champion": champion,
    }  # fmt: skip


@pytest.fixture(scope="module")
def seasons() -> list[dict]:
    workers = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(play_season, range(SEASONS), chunksize=5))


@pytest.mark.slow
def test_faster_teams_win_more(seasons):
    strength = seasons[0]["strength"]
    order = sorted(strength, key=lambda t: -strength[t])
    wins = {t: sum(s["wins"][t] for s in seasons) for t in order}
    points = [statistics.mean(s["points"][t] for s in seasons) for t in order]
    assert sum(wins.values()) == SEASONS * 12
    assert sum(wins[t] for t in order[:3]) > 0.6 * SEASONS * 12
    assert sum(wins[t] for t in order[-3:]) < 0.05 * SEASONS * 12
    assert statistics.correlation([strength[t] for t in order], points) > 0.85


@pytest.mark.slow
def test_seasons_stay_interesting(seasons):
    assert statistics.mean(s["winners"] for s in seasons) >= 3, "several different winners per season"
    assert len({s["champion"] for s in seasons}) >= 4, "the title is not a foregone conclusion"
    top = max(max(s["wins"].values()) for s in seasons)
    assert top <= 12


@pytest.mark.slow
def test_retirements_are_plausible(seasons):
    assert 0.5 < statistics.mean(s["retired"] for s in seasons) < 5


def test_a_full_race_simulates_in_under_a_second():
    config = make_config("loch_verrin", seed=1, laps=60, weather="changeable")
    Race(config)  # warm the track cache
    best = 99.0
    for _ in range(3):
        start = time.perf_counter()
        Race(config).run()
        best = min(best, time.perf_counter() - start)
    assert best < 1.0
