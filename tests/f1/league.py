"""A tiny made-up league in Jolpica's response format, for unit tests only (never for evaluation)."""

from __future__ import annotations

import json
import re

import numpy as np

from pitwall.f1.points import rules_for

CIRCUITS = ["monza", "monaco", "spa", "silverstone"]
TEAMS = ["ferrari", "mercedes", "williams", "haas", "sauber"]


def driver(i: int) -> dict:
    return {
        "driverId": f"d{i}", "code": f"D{i:02d}", "permanentNumber": str(i + 1), "givenName": "Test",
        "familyName": f"Driver{i}", "dateOfBirth": f"199{i % 10}-01-01", "nationality": "None",
    }  # fmt: skip


def season_races(season: int, rounds: int = 4, seed: int = 0, sprint_rounds: tuple[int, ...] = ()) -> list[dict]:
    """Ten cars whose strength falls with their number."""
    rng = np.random.default_rng([season, seed])
    races = []
    for n in range(1, rounds + 1):
        circuit = CIRCUITS[(n - 1) % len(CIRCUITS)]
        rules = rules_for(season, n, rounds)
        skill = -0.6 * np.arange(10.0)
        quali = np.argsort(-(skill + rng.gumbel(size=10)))
        race = np.argsort(-(skill + rng.gumbel(size=10)))
        out = {int(i) for i in np.flatnonzero(rng.random(10) < 0.15)}
        order = [int(i) for i in race if int(i) not in out] + sorted(out)
        fastest = order[0]

        def result(
            place: int, i: int, table: str, order=order, out=out, quali=quali, fastest=fastest, rules=rules
        ) -> dict:
            text = "R" if i in out else str(place)
            position = None if i in out else place
            points = rules.race_points(position, i == fastest) if table == "race" else rules.sprint_points(position)
            return {
                "number": str(i + 1), "position": str(place), "positionText": text, "points": str(points),
                "Driver": driver(i), "Constructor": {"constructorId": TEAMS[i // 2], "name": TEAMS[i // 2].title()},
                "grid": str(int(np.flatnonzero(quali == i)[0]) + 1), "laps": "50",
                "status": "Engine" if i in out else "Finished",
                "FastestLap": {"rank": "1" if i == fastest else "5", "Time": {"time": "1:20.500"}},
            }  # fmt: skip

        base = {
            "season": str(season), "round": str(n), "raceName": f"{circuit.title()} Grand Prix",
            "date": f"{season}-0{n + 2}-15",
            "Circuit": {"circuitId": circuit, "circuitName": circuit.title(), "Location": {"country": "X"}},
        }  # fmt: skip
        if n in sprint_rounds:
            base["Sprint"] = {"date": base["date"]}
        races.append(
            {
                **base,
                "Results": [result(p, i, "race") for p, i in enumerate(order, 1)],
                "QualifyingResults": [
                    {"position": str(p), "Driver": driver(int(i)), "Q1": f"1:2{p // 2}.{p}00",
                     "Constructor": {"constructorId": TEAMS[int(i) // 2], "name": TEAMS[int(i) // 2].title()}}
                    for p, i in enumerate(quali, 1)
                ],
                "PitStops": [{"driverId": f"d{i}", "stop": "1", "lap": "20", "duration": "23.5"} for i in range(10)],
                "SprintResults": [result(p, i, "sprint") for p, i in enumerate(order, 1)] if n in sprint_rounds else [],
            }
        )  # fmt: skip
    return races


def standings(races: list[dict], kind: str) -> list[dict]:
    points: dict[str, float] = {}
    wins: dict[str, int] = {}
    for race in races:
        for key in ("Results", "SprintResults"):
            for r in race[key]:
                k = r["Driver"]["driverId"] if kind == "Driver" else r["Constructor"]["constructorId"]
                points[k] = points.get(k, 0.0) + float(r["points"])
                wins[k] = wins.get(k, 0) + (key == "Results" and r["position"] == "1")
    ident = "driverId" if kind == "Driver" else "constructorId"
    ranked = sorted(points, key=lambda k: -points[k])
    return [
        {"position": str(i), "points": str(points[k]), "wins": str(wins[k]), kind: {ident: k}}
        for i, k in enumerate(ranked, 1)
    ]


class FakeApi:
    """Answers the URLs that the real API would, with paging."""

    def __init__(self, seasons: dict[int, list[dict]]) -> None:
        self.seasons = seasons
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        match = re.search(r"/f1/(\d{4})(?:/(\d+))?/(\w+)\.json\?limit=(\d+)&offset=(\d+)", url)
        assert match, url
        season, round_, what, limit, offset = match.groups()
        races = [r for r in self.seasons.get(int(season), []) if round_ is None or r["round"] == round_]
        size, start = int(limit), int(offset)
        key = {
            "results": "Results",
            "qualifying": "QualifyingResults",
            "sprint": "SprintResults",
            "pitstops": "PitStops",
        }
        body: dict = {"limit": limit, "offset": offset}
        head = lambda r: {k: r[k] for k in ("season", "round", "raceName", "date", "Circuit", "Sprint") if k in r}
        if what == "races":
            body |= {"total": str(len(races)), "RaceTable": {"Races": [head(r) for r in races]}}
        elif what.endswith("standings"):
            kind = "Driver" if what.startswith("driver") else "Constructor"
            body |= {"total": "1", "StandingsTable": {"StandingsLists": [{f"{kind}Standings": standings(races, kind)}]}}
        else:
            flat = [(r, x) for r in races for x in r[key[what]]]
            pages: list[dict] = []
            for r, x in flat[start : start + size]:
                if not pages or pages[-1]["round"] != r["round"]:
                    pages.append({**head(r), key[what]: []})
                pages[-1][key[what]].append(x)
            body |= {"total": str(len(flat)), "RaceTable": {"Races": pages}}
        return json.dumps({"MRData": body}).encode()
