import itertools
import urllib.error
from email.message import Message

import numpy as np
import pytest

from pitwall.f1 import pl
from pitwall.f1.client import FetchError, JolpicaClient
from pitwall.f1.features import ALL_NUMERIC, GRID_NUMERIC, History, build
from pitwall.f1.lineage import lineage
from pitwall.f1.net import StrengthNet
from pitwall.f1.points import rules_for
from pitwall.f1.store import Store, fetch_season, outcome_of, parse_time, validate

from .league import FakeApi, season_races


@pytest.fixture
def api():
    return FakeApi({y: season_races(y, sprint_rounds=(2,) if y >= 2021 else ()) for y in (2014, 2019, 2021, 2022)})


@pytest.fixture
def store(api, tmp_path):
    client = JolpicaClient(tmp_path / "cache", fetch=api, sleep=lambda _: None)
    with Store(":memory:") as s:
        for y in api.seasons:
            assert fetch_season(s, client, y)
        yield s


# -- points --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "season,round_,last,position,fastest,expected",
    [
        (2010, 1, 19, 1, True, 25), (2018, 5, 21, 1, True, 25), (2019, 1, 21, 1, True, 26), (2024, 3, 24, 10, True, 2),
        (2023, 3, 22, 11, True, 0), (2025, 1, 24, 1, True, 25), (2014, 19, 19, 1, False, 50),
        (2014, 18, 19, 1, False, 25),
        (2014, 19, 19, 10, False, 2), (2021, 12, 22, 1, True, 12.5), (2021, 12, 22, 10, False, 0.5),
        (2012, 1, 20, None, False, 0),
    ],
)  # fmt: skip
def test_race_points_by_era(season, round_, last, position, fastest, expected):
    assert rules_for(season, round_, last).race_points(position, fastest) == expected


@pytest.mark.parametrize("season,expected", [(2020, []), (2021, [3, 2, 1, 0]), (2022, [8, 7, 6, 5, 4, 3, 2, 1, 0])])
def test_sprint_points_by_era(season, expected):
    rules = rules_for(season)
    assert [rules.sprint_points(i + 1) for i in range(len(expected))] == expected
    assert rules.sprint_points(None) == 0


def test_no_rules_before_2010():
    with pytest.raises(ValueError):
        rules_for(2009)


# -- client --------------------------------------------------------------------------------------


def test_cache_means_no_second_request(api, tmp_path):
    client = JolpicaClient(tmp_path, fetch=api, sleep=lambda _: None)
    first = list(client.pages("2014/results"))
    calls = len(api.calls)
    offline = JolpicaClient(tmp_path, offline=True, fetch=api)
    assert list(offline.pages("2014/results")) == first and len(api.calls) == calls
    with pytest.raises(FetchError, match="offline"):
        offline.page("2015/results")


def http_error(code, **headers):
    message = Message()
    for k, v in headers.items():
        message[k.replace("_", "-")] = v
    return urllib.error.HTTPError("u", code, "x", message, None)


def test_retries_with_backoff_and_honours_retry_after(tmp_path):
    answers = [
        http_error(429, Retry_After="9"),
        http_error(503),
        b"<html>",
        b'{"MRData": {"total": "0", "limit": "100"}}',
    ]
    waits = []

    def fetch(url):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    client = JolpicaClient(tmp_path, fetch=fetch, sleep=waits.append, clock=lambda: 0.0)
    assert client.page("2020/races")["total"] == "0"
    assert 9.0 in waits and 18.0 in waits and client.requests == 4


def test_permanent_errors_are_not_retried(tmp_path):
    def fetch(url):
        raise http_error(404)

    client = JolpicaClient(tmp_path, fetch=fetch, sleep=lambda _: None)
    with pytest.raises(FetchError, match="404"):
        client.page("1800/races")
    assert client.requests == 1


def test_throttle_spacing(tmp_path):
    now = [0.0]
    client = JolpicaClient(
        tmp_path,
        fetch=lambda u: b'{"MRData": {}}',
        clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
    )
    for i in range(500):
        client.page(f"x{i}")
    assert now[0] > 3500, "the hourly limit must force a long pause"


# -- parsing and validation ------------------------------------------------------------------------


@pytest.mark.parametrize("text,ms", [("1:23.456", 83456), ("23.4", 23400), ("", None), (None, None), ("abc", None)])
def test_parse_time(text, ms):
    assert parse_time(text) == ms


@pytest.mark.parametrize(
    "text,status,expected",
    [
        ("1", "Finished", "finished"), ("12", "+1 Lap", "finished"), ("R", "Gearbox", "retired"),
        ("D", "Disqualified", "disqualified"), ("19", "Disqualified", "disqualified"),
        ("W", "Withdrew", "did not start"), ("R", "Did not start", "did not start"), ("N", "Not classified", "retired"),
    ],
)  # fmt: skip
def test_outcomes(text, status, expected):
    assert outcome_of(text, status) == expected


def test_lineage_joins_renamed_teams():
    assert lineage("force_india") == lineage("racing_point") == lineage("aston_martin")
    assert lineage("toro_rosso") == lineage("rb") and lineage("sauber") == lineage("audi")
    assert lineage("brand_new") == "brand_new"


def test_store_validates_clean_data(store):
    checks = validate(store)
    assert [c.season for c in checks] == [2014, 2019, 2021, 2022]
    assert all(c.problems == () for c in checks), [c.problems for c in checks]
    assert all(c.events == 4 and c.results == 40 and c.quali == 40 and c.pit_stops == 40 for c in checks)
    assert checks[2].sprints == 10 and checks[0].sprints == 0


def test_validation_catches_tampering(store):
    store.conn.execute("UPDATE results SET points = points + 1 WHERE event_id = 201901 AND classified = 3")
    store.conn.execute(
        "UPDATE standings SET points = 1 WHERE season = 2022 AND kind = 'constructors' AND id = 'ferrari'"
    )
    checks = {c.season: c for c in validate(store)}
    assert any("points recorded" in p for p in checks[2019].problems)
    assert any("constructors ferrari" in p for p in checks[2022].problems)


def test_loading_twice_changes_nothing(store, api, tmp_path):
    before = list(store.conn.iterdump())
    client = JolpicaClient(tmp_path / "cache", offline=True)
    for y in api.seasons:
        fetch_season(store, client, y)
    assert list(store.conn.iterdump()) == before


# -- leakage ------------------------------------------------------------------------------------------


def test_features_never_see_the_race_itself_or_the_future(store):
    events = store.events()
    clean, _ = build(events, store.drivers(), use_grid=True)
    cut = 9
    for e in events[cut:]:  # rewrite the results of race `cut` and everything after it
        names = [x.driver for x in e.entrants]
        for x, new in zip(e.entrants, reversed(range(len(names))), strict=True):
            x.position = new + 1
            x.classified = new + 1
            x.outcome, x.points, x.fastest_lap = "finished", 99.0, False
            x.sprint_position, x.sprint_points = None, 0.0
    dirty, _ = build(events, store.drivers(), use_grid=True)
    for a, b in zip(clean[: cut + 1], dirty[: cut + 1], strict=True):
        assert np.array_equal(a.matrix(), b.matrix())
    assert not np.array_equal(clean[cut + 1].matrix(), dirty[cut + 1].matrix())


def test_row_order_does_not_reveal_the_result(store):
    for race in build(store.events(), store.drivers(), use_grid=True)[0]:
        names = [r.driver for r in race.rows]
        assert names == sorted(names) == [e.driver for e in race.entrants]


def test_pre_weekend_mode_hides_the_weekend(store):
    events = store.events()
    before, _ = build(events, store.drivers(), use_grid=False)
    for e in events[-1:]:
        for x in e.entrants:
            x.grid, x.quali, x.quali_gap = 1, 1, 0.0
        e.wet = True
    after, _ = build(events, store.drivers(), use_grid=False)
    assert np.array_equal(before[-1].matrix(), after[-1].matrix())
    columns = [ALL_NUMERIC.index(c) for c in GRID_NUMERIC]
    assert all((r.matrix()[:, columns] == 0).all() for r in after)


def test_reading_features_does_not_change_history(store):
    events = store.events()
    h = History(store.drivers())
    h.update(events[0])
    a = h.rows(events[1], True).matrix()
    assert np.array_equal(a, h.rows(events[1], True).matrix())


# -- Plackett-Luce --------------------------------------------------------------------------------------


def test_likelihood_is_a_distribution_over_orders():
    s = np.array([0.3, -1.0, 0.8, 0.0])
    total = sum(np.exp(pl.log_likelihood(s, list(p))) for p in itertools.permutations(range(4)))
    assert total == pytest.approx(1.0)


def test_sampler_matches_the_formula():
    s = np.array([1.0, 0.2, -0.5])
    place, _ = pl.sample_positions(s, np.zeros(3), 200_000, np.random.default_rng(0))
    for p in itertools.permutations(range(3)):
        want = np.exp(pl.log_likelihood(s, list(p)))
        got = np.mean(np.all(place[:, list(p)] == [1, 2, 3], axis=1))
        assert got == pytest.approx(want, abs=0.005)


def test_positions_are_permutations_and_retirements_last():
    place, out = pl.sample_positions(np.zeros(8), np.full(8, 0.4), 500, np.random.default_rng(1))
    assert (np.sort(place, axis=1) == np.arange(1, 9)).all()
    worst_finisher = np.where(out, 0, place).max(axis=1)
    best_retired = np.where(out, place, 99).min(axis=1)
    assert (worst_finisher < best_retired).all()


def test_odds():
    o = pl.odds(np.array([2.0, 1.0, 0.0, -1.0]), np.array([0.5, 0.0, 0.0, 0.0]), 20_000)
    assert o.win.sum() == pytest.approx(1.0) and o.podium.sum() == pytest.approx(3.0)
    exact = 0.5 * np.exp(2) / np.exp([2.0, 1, 0, -1]).sum()
    assert o.win[0] == pytest.approx(exact, abs=0.01)
    assert (pl.odds(np.zeros(4), np.zeros(4)).win == pl.odds(np.zeros(4), np.zeros(4)).win).all()


# -- network -----------------------------------------------------------------------------------------------


def test_loss_matches_the_exact_likelihood():
    torch = pytest.importorskip("torch")
    from pitwall.f1.train import plackett_luce_loss

    rng = np.random.default_rng(0)
    s = rng.normal(size=(3, 6))
    orders = np.stack([rng.permutation(6) for _ in range(3)])
    counts = np.array([6, 4, 1])
    got = plackett_luce_loss(torch.tensor(s), torch.tensor(orders), torch.tensor(counts)).numpy()
    for i in range(3):
        want = -pl.log_likelihood(s[i], list(orders[i][: counts[i]])) / counts[i]
        assert got[i] == pytest.approx(want)


def test_training_learns_is_repeatable_and_numpy_agrees(store, tmp_path):
    torch = pytest.importorskip("torch")
    from pitwall.f1.train import Config, to_numpy, train, train_member

    torch.set_num_threads(1)
    races, _ = build(store.events(), store.drivers(), use_grid=True)
    cfg = Config(hidden=(32, 16), epochs=30, members=2)
    model = train(races, cfg, seed=3)
    again = train(races, cfg, seed=3)
    a, b = model.predict(races[-1]), again.predict(races[-1])
    assert np.array_equal(a.strength, b.strength)
    rank = {r.driver: s for r, s in zip(races[-1].rows, a.strength, strict=True)}
    assert rank["d0"] > rank["d9"]
    path = tmp_path / "m.npz"
    model.save(path)
    loaded = StrengthNet.load(path)
    assert loaded.predict(races[-1]).strength == pytest.approx(a.strength, abs=3e-3)  # saved in half precision
    net, vocab, mean, std = train_member(races, cfg, 5)
    weights = to_numpy(net, vocab, mean, std)
    race = races[4]
    x = torch.tensor(np.clip((race.matrix() - mean) / std, -5, 5)[None], dtype=torch.float32)
    ids = torch.tensor(
        [[[vocab[k].get(getattr(r, k), 0) for k in ("driver", "lineage", "circuit")] for r in race.rows]]
    )
    with torch.no_grad():
        want = net(x, ids, torch.ones(1, len(race.rows), dtype=torch.bool))[0].numpy()
    assert np.stack(weights.forward(race), axis=1) == pytest.approx(want, abs=1e-4)


def test_unknown_names_share_one_embedding(store):
    pytest.importorskip("torch")
    from pitwall.f1.train import Config, train

    races, _ = build(store.events(), store.drivers(), use_grid=False)
    model = train(races, Config(hidden=(16,), epochs=3, members=1))
    race = races[-1]
    race.rows[0].driver = "nobody"
    first = model.predict(race).strength.copy()
    race.rows[0].driver = "somebody_else"
    assert np.array_equal(first, model.predict(race).strength)
