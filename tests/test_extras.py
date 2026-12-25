import csv
import io
import tomllib
from datetime import datetime
from html.parser import HTMLParser

import pytest

from pitwall import cli
from pitwall.career import season as rules
from pitwall.challenges import (
    MEDALS,
    challenge_config,
    judge,
    load_challenges,
    load_medals,
    store_medal,
)
from pitwall.sim.engine import Race
from pitwall.sim.loader import load_grid, track_specs, user_dir
from pitwall.sim.models import CommandKind, Decision
from pitwall.sim.specs import TrackSpec
from pitwall.sim.track import Track
from pitwall.sim.trackgen import STYLES, GenerationError, generate_track, problems, to_toml
from pitwall.sim.tyres import Compound
from pitwall.stats.db import StatsDB
from pitwall.stats.export import export_race, export_standings, race_csv, race_html, standings_csv, standings_html
from pitwall.tutorial import STEPS, tutorial_config

from .conftest import make_config

NOW = datetime(2030, 1, 2, 3, 4, 5)
CHALLENGES = {c.id: c for c in load_challenges()}

# One winning idea per challenge: (lap to box, compound) for car 1, car 2 a lap later, plus standing orders.
GOLD = {
    "dark_clouds": (8, "wet", ["push"]),
    "last_set": (5, "soft", ["push"]),
    "long_way": (None, "", ["push"]),
    "fumes": (None, "", ["save"]),
    "drying_line": (7, "soft", ["push"]),
    "undercut": (6, "soft", ["push"]),
    "double_stack": (6, "soft", ["push"]),
    "thunder": (7, "wet", ["push"]),
    "giant": (7, "hard", ["push"]),
    "false_alarm": (None, "", ["push"]),
}


# -- challenges --------------------------------------------------------------------------------


def test_there_are_ten_different_challenges():
    assert len(CHALLENGES) == 10 and set(GOLD) == set(CHALLENGES)
    assert len({c.track for c in CHALLENGES.values()}) == 10
    for c in CHALLENGES.values():
        assert c.medals[0] <= c.medals[1] <= c.medals[2]


@pytest.mark.parametrize("key", list(CHALLENGES))
def test_challenge_starts_as_described(key):
    c = CHALLENGES[key]
    config = challenge_config(c)
    race = Race(config)
    mine = [i + 1 for i, e in enumerate(config.entries) if e.team_id == c.team]
    assert tuple(mine) == tuple(sorted(c.positions))
    race.run_until(5)
    for i in config.controlled:
        assert race.cars[i].tyre.compound is c.compound
        assert race.cars[i].tyre.wear >= c.wear


@pytest.mark.parametrize("key", list(CHALLENGES))
def test_doing_nothing_never_wins_gold(key):
    c = CHALLENGES[key]
    medal, _ = judge(c, Race(challenge_config(c)).run())
    assert medal != "gold"


@pytest.mark.parametrize("key", list(CHALLENGES))
def test_gold_is_possible(key):
    c = CHALLENGES[key]
    config = challenge_config(c)
    lap, compound, orders = GOLD[key]
    ticks = Race(config).track.base_lap * 4
    script = []
    for n, car in enumerate(config.controlled):
        if "push" in orders:
            script.append(Decision(0, car, CommandKind.INSTRUCT, "push"))
        if "save" in orders:
            script.append(Decision(0, car, CommandKind.FUEL, "save"))
        if lap is not None:
            script.append(Decision(int((lap + n) * ticks) + 1, car, CommandKind.PIT, compound))
    medal, place = judge(c, Race(config, script).run())
    assert medal == "gold", f"finished P{place}"


def test_challenges_ignore_a_custom_grid():
    from pitwall.sim.loader import DATA_DIR

    text = (DATA_DIR / "grid.toml").read_text().replace('"solenne"', '"renamed"')
    user_dir().mkdir(parents=True)
    (user_dir() / "grid.toml").write_text(text)
    assert load_grid().team("renamed")
    assert len(challenge_config(CHALLENGES["dark_clouds"]).controlled) == 2
    assert len(tutorial_config().controlled) == 2


def test_medals_only_improve():
    assert load_medals() == {}
    store_medal("giant", "silver")
    store_medal("giant", "bronze")
    assert load_medals() == {"giant": "silver"}
    store_medal("giant", "gold")
    assert load_medals() == {"giant": "gold"}
    (user_dir() / "challenges.json").write_text("[1]")
    assert load_medals() == {}
    assert MEDALS == ("gold", "silver", "bronze")


def test_tutorial_race_is_calm():
    race = Race(tutorial_config()).run()
    assert len(race.config.controlled) == 2 and race.neutralised == 0
    assert len(STEPS) >= 10


# -- track generator -----------------------------------------------------------------------------


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", range(4))
def test_generated_tracks_are_valid_and_raceable(style, seed):
    track = generate_track(seed, style)
    assert problems(track) == [] and track.spec.style == style
    config = make_config(laps=5).model_copy(update={"track": track.spec})
    assert Race(config).run().finished


def test_generator_is_deterministic():
    assert generate_track(5).spec == generate_track(5).spec
    assert generate_track(5).spec != generate_track(6).spec
    with pytest.raises(GenerationError):
        generate_track(1, "underwater")


def test_validation_spots_a_crossing():
    raw = generate_track(1).spec.model_dump()
    raw["layout"]["points"] = [(0, 0), (40, 30), (80, 30), (80, 0), (40, 0), (0, 30), (-10, 15)]
    assert "the track crosses itself" in problems(Track(TrackSpec.model_validate(raw)))


def test_toml_round_trip():
    spec = generate_track(9).spec
    assert TrackSpec.model_validate(tomllib.loads(to_toml(spec))) == spec
    tricky = spec.model_copy(update={"name": 'The "Loop" \\ Bend'})
    assert tomllib.loads(to_toml(tricky))["name"] == tricky.name


# -- statistics ------------------------------------------------------------------------------------


@pytest.fixture
def db():
    with StatsDB(":memory:") as database:
        yield database


def test_database_records(db):
    races = [Race(make_config("samaar", seed=s, laps=6)).run() for s in range(4)]
    races.append(Race(make_config("highmoor", seed=1, laps=6)).run())
    for r in races:
        db.add_race(r, "quick", NOW)
    assert db.race_count() == 5
    records = {r.driver: r for r in db.driver_records()}
    assert len(records) == 20
    assert sum(r.wins for r in records.values()) == 5 and sum(r.podiums for r in records.values()) == 15
    assert sum(r.poles for r in records.values()) == 5
    tracks = {t.track: t for t in db.track_records()}
    samaar = tracks["Samaar Dunes Night Circuit"]
    assert samaar.races == 4
    assert samaar.lap_time == min(c.best_lap for r in races[:4] for c in r.cars)
    assert db.recent(2)[0][2] == "Highmoor Aerodrome"
    assert sum(t[2] for t in db.team_records()) == 5


def test_head_to_head(db):
    races = [Race(make_config(seed=s, laps=5)).run() for s in range(3)]
    for r in races:
        db.add_race(r, "quick", NOW)
    a, b = "idris", "jory"
    h = db.head_to_head(a, b)
    expected = 0
    for r in races:
        place = {row.driver_id: row.position for row in r.classification()}
        expected += place[a] < place[b]
    assert h.races == 3 and h.ahead_a == expected and h.ahead_a + h.ahead_b == 3
    assert db.head_to_head("nobody", b).races == 0


def test_database_file_persists_and_rejects_the_future():
    race = Race(make_config(laps=4)).run()
    with StatsDB() as first:
        first.add_race(race, "quick", NOW)
    with StatsDB() as second:
        assert second.race_count() == 1
        second.conn.execute("PRAGMA user_version = 99")
    with pytest.raises(OSError, match="newer version"):
        StatsDB()


def test_corrupt_database_is_reported():
    path = user_dir() / "stats.sqlite3"
    path.parent.mkdir(parents=True)
    path.write_text("this is not a database, sorry" * 50)
    with pytest.raises(OSError, match="unusable"):
        StatsDB()


# -- exports ----------------------------------------------------------------------------------------


class Checker(HTMLParser):
    VOID = {"meta", "link", "br", "img", "rect", "polyline"}

    def __init__(self):
        super().__init__()
        self.open, self.tags, self.text = [], [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text.append(data)


def parse(html: str) -> Checker:
    checker = Checker()
    checker.feed(html)
    assert checker.open == [] and "script" not in checker.tags
    return checker


def test_race_csv(full_race):
    rows = list(csv.DictReader(io.StringIO(race_csv(full_race))))
    assert [int(r["position"]) for r in rows] == list(range(1, 21))
    assert float(rows[0]["time_s"]) > 3000 and float(rows[0]["points"]) >= 20


def test_race_html(full_race):
    page = parse(race_html(full_race))
    assert page.tags.count("tr") == 21 and page.tags.count("polyline") == 20
    assert any("Samaar" in t for t in page.text)


def test_exports_defuse_hostile_names():
    config = make_config(laps=4)
    nasty = [
        e.model_copy(update={"driver": "=HYPERLINK(1)", "team": "<script>alert(1)</script>"}) if i == 0 else e
        for i, e in enumerate(config.entries)
    ]
    race = Race(config.model_copy(update={"entries": nasty})).run()
    assert "<script>" not in race_html(race)
    assert any(r["driver"] == "'=HYPERLINK(1)" for r in csv.DictReader(io.StringIO(race_csv(race))))


def test_standings_export(tmp_path):
    career = rules.new_career("My <b>Team</b>", "kestrel", 2)
    rules.simulate_round(career, 0.12)
    parse(standings_html(career))
    assert "<b>" not in standings_html(career)
    rows = list(csv.DictReader(io.StringIO(standings_csv(career))))
    assert sum(r["championship"] == "teams" for r in rows) == 10
    assert all(p.exists() and p.parent == tmp_path for p in export_standings(career, tmp_path))


def test_export_files(full_race, tmp_path):
    assert {p.suffix for p in export_race(full_race, tmp_path)} == {".csv", ".html"}


# -- command line -------------------------------------------------------------------------------------


def test_cli_sim(capsys, tmp_path):
    assert cli.main(["sim", "--track", "samaar", "--laps", "5", "--seed", "3", "--export", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Samaar" in out and out.count("stops") == 20 and "wrote" in out


@pytest.mark.parametrize("args", [["--track", "x"], ["--weather", "frogs"], ["--laps", "1"]])
def test_cli_sim_errors(args, capsys):
    assert cli.main(["sim", *args]) == 2
    assert capsys.readouterr().err


def test_cli_generate_and_check(capsys):
    assert cli.main(["check"]) == 0
    assert cli.main(["generate-track", "--seed", "4"]) == 0
    text = capsys.readouterr().out.split("\n", 1)[1]
    folder = user_dir() / "tracks"
    folder.mkdir(parents=True)
    (folder / "new.toml").write_text(text)
    assert cli.main(["check"]) == 0
    assert "new.toml: ok" in capsys.readouterr().out
    assert "gen_4" in track_specs()
    (folder / "bad.toml").write_text("laps = 3")
    (user_dir() / "grid.toml").write_text("teams = 3")
    assert cli.main(["check"]) == 1
    assert "bad track file" in capsys.readouterr().out
    assert cli.main(["generate-track", "--style", "soup"]) == 1


def test_weather_front_challenges_really_get_wet():
    for key in ("dark_clouds", "thunder"):
        race = Race(challenge_config(CHALLENGES[key])).run()
        assert any(c in (Compound.INTER, Compound.WET) for car in race.cars for c in car.used)
