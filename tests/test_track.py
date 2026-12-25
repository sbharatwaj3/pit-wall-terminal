import itertools
import math

import pytest
from pydantic import ValidationError

from pitwall.sim.loader import DataError, load_grid, load_track, parse_track, track_specs, user_dir
from pitwall.sim.specs import GridSpec, TrackSpec
from pitwall.sim.track import N_SEGS, in_zone, self_intersections

from .conftest import TRACK_IDS


def test_enough_tracks_and_styles():
    specs = track_specs(include_user=False)
    assert len(specs) >= 8
    assert {"street", "oval", "mountain", "desert"} <= {s.style for s in specs.values()}
    assert len({s.name for s in specs.values()}) == len(specs)
    assert [s.round for s in specs.values()] == sorted(s.round for s in specs.values())


@pytest.mark.parametrize("track_id", TRACK_IDS)
class TestEveryTrack:
    def test_segments_tile_the_lap(self, track_id):
        t = load_track(track_id)
        assert len(t.segments) == N_SEGS
        assert t.segments[0].start == 0.0 and t.segments[-1].end == pytest.approx(1.0)
        for a, b in zip(t.segments, t.segments[1:], strict=False):
            assert a.end == pytest.approx(b.start)
        assert sum(s.base for s in t.segments) == pytest.approx(t.base_lap)
        assert sum(s.share for s in t.segments) == pytest.approx(1.0)
        assert [s.sector for s in t.segments] == [0] * 8 + [1] * 8 + [2] * 8

    def test_plausible_circuit(self, track_id):
        t = load_track(track_id)
        assert 60 < t.base_lap < 120
        assert self_intersections(t.xs, t.ys) == 0
        assert t.straights and len(t.corners) >= 3
        assert 250 < t.spec.length_km * t.laps < 330

    def test_overtake_zones_sit_on_straights(self, track_id):
        t = load_track(track_id)
        for zone in t.spec.overtake_zones:
            middle = (zone.start + ((zone.end - zone.start) % 1.0) / 2) % 1.0
            assert any(in_zone(s.start, s.end, middle) for s in t.straights)
        assert any(s.zone for s in t.segments)

    def test_corner_names_unique(self, track_id):
        names = [c.name for c in load_track(track_id).corners]
        assert len(set(names)) == len(names)

    def test_position_is_continuous_and_closed(self, track_id):
        t = load_track(track_id)
        pts = [t.position(i / 200) for i in range(201)]
        steps = [math.dist(a, b) for a, b in itertools.pairwise(pts)]
        assert max(steps) < 3 * (sum(steps) / len(steps))
        assert math.dist(pts[0], pts[-1]) < 1e-6


def test_lap_fraction_is_monotonic():
    t = load_track("kesselhorn")
    values = [t.lap_fraction(s, f / 4) for s in range(N_SEGS) for f in range(5)]
    assert values == sorted(values)
    assert values[-1] < 1.0


def test_corners_are_slower_than_straights():
    t = load_track("samaar")
    assert min(c.speed for c in t.corners) < 45 < 80 < t.top_speed


def test_zone_wrapping():
    assert in_zone(0.9, 0.1, 0.95) and in_zone(0.9, 0.1, 0.05) and not in_zone(0.9, 0.1, 0.5)


def test_grid_has_ten_teams_and_twenty_drivers():
    grid = load_grid()
    assert len(grid.teams) == 10 and len(grid.drivers) == 20 and len(grid.reserves) >= 4
    assert all(len(grid.team_drivers(t.id)) == 2 for t in grid.teams)


def test_grid_rejects_wrong_seat_count():
    raw = load_grid().model_dump()
    raw["drivers"] = raw["drivers"][:-1]
    with pytest.raises(ValidationError, match="exactly 2 drivers"):
        GridSpec.model_validate(raw)


def test_grid_rejects_duplicate_numbers():
    raw = load_grid().model_dump()
    raw["drivers"][0]["number"] = raw["drivers"][1]["number"]
    with pytest.raises(ValidationError, match="duplicate driver number"):
        GridSpec.model_validate(raw)


@pytest.mark.parametrize(
    "field,value", [("laps", 1), ("abrasion", 9), ("sector_splits", (0.7, 0.3)), ("overtaking", 2)]
)
def test_track_validation(field, value):
    raw = track_specs(include_user=False)["samaar"].model_dump()
    raw[field] = value
    with pytest.raises(ValidationError):
        TrackSpec.model_validate(raw)


def test_custom_track_is_picked_up_and_broken_one_ignored():
    folder = user_dir() / "tracks"
    folder.mkdir(parents=True)
    from pitwall.sim.loader import DATA_DIR

    text = (DATA_DIR / "tracks" / "samaar.toml").read_text().replace('id = "samaar"', 'id = "my_track"')
    (folder / "mine.toml").write_text(text)
    (folder / "broken.toml").write_text("laps = [")
    assert "my_track" in track_specs()
    with pytest.raises(DataError):
        parse_track(folder / "broken.toml")


def test_unknown_track():
    with pytest.raises(DataError):
        load_track("nowhere")
