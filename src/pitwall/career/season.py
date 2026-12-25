"""Career rules: weekends, money, development, morale, the driver market and new seasons."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..sim.engine import Race
from ..sim.loader import build_track, load_grid, track_specs
from ..sim.models import Entry, RaceConfig
from ..sim.sessions import PracticeResult, Programme, Qualifying, run_practice
from ..sim.tyres import DRY, Compound
from .development import TREE, Upgrade, available
from .models import (
    PARTS,
    RATINGS,
    Career,
    DriverState,
    PartState,
    Project,
    ResultLine,
    RoundResult,
    Rules,
    SeasonSummary,
    Sponsor,
    TeamState,
    Weekend,
)

RACE_PRIZE = (
    3.0,
    2.6,
    2.3,
    2.0,
    1.8,
    1.6,
    1.45,
    1.3,
    1.15,
    1.0,
    0.85,
    0.75,
    0.65,
    0.55,
    0.5,
    0.45,
    0.4,
    0.35,
    0.3,
    0.25,
)
OPERATIONS = 1.7  # fixed running costs per race; bigger teams pay more on top
PART_COST = 0.6
PART_GRID_PENALTY = 5
PART_LIFE = 4  # weekends before a unit starts to get fragile
MAX_PROJECTS = 2
MAX_NEWS = 30

SPONSORS = (
    "Nimbus Kettles", "Oat & Anvil", "Glowworm Batteries", "Fernway Rail", "Copperleaf Tea", "Tidewell Pumps",
    "Marrow Bridge Bank", "Pocket Atlas", "Quillon Paints", "Saltbox Radio", "Hexagon Honey", "Umber Tools",
)  # fmt: skip
FIRST = (
    "Tavi", "Runa", "Emeric", "Sanne", "Ode", "Mirela", "Jaspar", "Ximo", "Linnea", "Bako", "Yuki", "Corin", "Zofi",
    "Imre", "Pilar", "Dov", "Anouk", "Teo", "Hedda", "Rafi",
)  # fmt: skip
LAST_A = ("Var", "Hol", "Mer", "Tas", "Kel", "Bran", "Osk", "Dal", "Fir", "Lun", "Quen", "Stor", "Wex", "Zan")
LAST_B = ("denholt", "mirov", "ettiq", "ashi", "quist", "abello", "oranye", "wickley", "undsen", "ettara", "omondiz")


class CareerError(Exception):
    """The requested action is against the rules (message is fit for display)."""


def _rng(career: Career, *key: object) -> random.Random:
    return random.Random(":".join(map(str, (career.seed, career.season, *key))))


# -- creation ---------------------------------------------------------------------------------


def salary_for(d: DriverState) -> float:
    """Market value in millions per season."""
    return round(max(0.4, 0.5 + ((d.rating - 74.0) / 5.0) ** 2 * 0.75), 1) if d.rating > 74 else 0.5


def new_career(name: str, team_id: str, seed: int, difficulty: float = 0.7) -> Career:
    grid = load_grid()
    rng = random.Random(f"new:{seed}")
    teams = [TeamState(**t.model_dump(exclude={"motto"}), cash=round(t.budget * 0.42, 1)) for t in grid.teams]
    drivers = []
    for spec in [*grid.drivers, *grid.reserves]:
        data = spec.model_dump()
        potential = min(99.0, max(spec.pace, spec.pace + (30 - spec.age) * rng.uniform(0.3, 1.1)))
        d = DriverState(**data, potential=round(potential, 1), contract=rng.randint(1, 3) if spec.team else 0)
        d.salary = salary_for(d)
        drivers.append(d)
    career = Career(
        name=name,
        seed=seed,
        team=team_id,
        teams=teams,
        drivers=drivers,
        calendar=list(track_specs(include_user=False))[:12],
        difficulty=difficulty,
        news=[f"Welcome to {grid.team(team_id).name}. The factory is yours."],
    )
    career.player.sponsor = sponsor_offers(career)[1]
    return career


def sponsor_offers(career: Career) -> list[Sponsor]:
    """Three title sponsors: safe, balanced and ambitious."""
    rng = _rng(career, "sponsor")
    names = rng.sample(SPONSORS, 3)
    order = sorted(career.teams, key=lambda t: -(t.power + t.aero))
    expected = 2 * order.index(career.player) + 1  # best car's natural position
    muscle = 0.7 + career.player.budget / 120
    return [
        Sponsor(name=names[0], target=min(18, expected + 5), base=round(2.0 * muscle, 1), bonus=round(0.6 * muscle, 1)),
        Sponsor(name=names[1], target=max(1, expected), base=round(1.4 * muscle, 1), bonus=round(1.9 * muscle, 1)),
        Sponsor(name=names[2], target=max(1, expected - 4), base=round(0.7 * muscle, 1), bonus=round(4.4 * muscle, 1)),
    ]


# -- standings --------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Standing:
    id: str
    points: float
    wins: int
    podiums: int


def _standings(career: Career, attr: str, ids: list[str]) -> list[Standing]:
    points = dict.fromkeys(ids, 0.0)
    counts: dict[str, list[int]] = {i: [0] * 40 for i in ids}
    for result in career.results:
        for line in result.lines:
            key = getattr(line, attr)
            if key in points:
                points[key] += line.points
                counts[key][min(line.position, 39)] += 1
    # ties are split on countback: most wins, then most seconds, and so on
    ranked = sorted(ids, key=lambda i: (-points[i], [-n for n in counts[i]], i))
    return [Standing(i, points[i], counts[i][1], sum(counts[i][1:4])) for i in ranked]


def driver_standings(career: Career) -> list[Standing]:
    raced = {line.driver for r in career.results for line in r.lines}
    return _standings(career, "driver", [d.id for d in career.drivers if d.team or d.id in raced])


def team_standings(career: Career) -> list[Standing]:
    return _standings(career, "team", [t.id for t in career.teams])


# -- development and parts ----------------------------------------------------------------------


def start_upgrade(career: Career, upgrade_id: str) -> Upgrade:
    team = career.player
    upgrade = TREE[upgrade_id]
    active = [p.upgrade for p in team.projects]
    if upgrade_id in team.upgrades or upgrade_id in active:
        raise CareerError("Already done or under way.")
    if upgrade not in available(team.upgrades, active):
        needs = ", ".join(TREE[n].name for n in upgrade.needs if n not in team.upgrades)
        raise CareerError(f"Needs first: {needs}.")
    if len(team.projects) >= MAX_PROJECTS:
        raise CareerError(f"The factory can only run {MAX_PROJECTS} projects at once.")
    if team.spent + upgrade.cost > career.rules.budget_cap + 1e-9:
        raise CareerError(f"That would break the {career.rules.budget_cap:.0f}M budget cap.")
    if upgrade.cost > team.cash:
        raise CareerError("Not enough cash.")
    team.cash = round(team.cash - upgrade.cost, 3)
    team.spent = round(team.spent + upgrade.cost, 3)
    team.projects.append(Project(upgrade=upgrade_id, races_left=upgrade.races))
    return upgrade


def _apply_upgrade(team: TeamState, upgrade: Upgrade) -> None:
    for attr in ("power", "aero", "reliability", "pit_crew"):
        setattr(team, attr, round(min(99.0, max(30.0, getattr(team, attr) + getattr(upgrade, attr))), 2))
    team.upgrades.append(upgrade.id)


def _advance_projects(career: Career) -> None:
    team = career.player
    for project in list(team.projects):
        project.races_left -= 1
        if project.races_left <= 0:
            team.projects.remove(project)
            _apply_upgrade(team, TREE[project.upgrade])
            add_news(career, f"{TREE[project.upgrade].name} is on the car ({TREE[project.upgrade].effect()}).")


def fit_part(career: Career, driver_id: str, part: str) -> int:
    """Fit a fresh engine or gearbox before qualifying ends. Returns the grid penalty it causes."""
    if part not in PARTS:
        raise CareerError(f"Unknown part {part!r}.")
    team = career.player
    slot = [d.id for d in career.team_drivers(team.id)].index(driver_id)
    key = f"{driver_id}:{part}"
    if key in career.weekend.fresh_parts:
        raise CareerError("Already changed this weekend.")
    if career.weekend.stage == "race":
        raise CareerError("Cars are sealed after qualifying.")
    if team.cash < PART_COST:
        raise CareerError("Not enough cash.")
    state = team.parts[slot].get(part)
    team.cash = round(team.cash - PART_COST, 3)
    state.used += 1
    state.age = 0
    career.weekend.fresh_parts.append(key)
    return PART_GRID_PENALTY if state.used > career.rules.allocation else 0


def part_penalty(age: int) -> float:
    """Reliability points lost to an old component."""
    return 1.0 * age + 4.0 * max(0, age - PART_LIFE + 1)


def grid_penalties(career: Career) -> dict[str, int]:
    """Places to drop, by driver id, for parts beyond the allocation fitted this weekend."""
    out: dict[str, int] = {}
    ids = [d.id for d in career.team_drivers(career.team)]
    for key in career.weekend.fresh_parts:
        driver_id, part = key.split(":")
        if driver_id in ids:
            state = career.player.parts[ids.index(driver_id)].get(part)
            if state.used > career.rules.allocation:
                out[driver_id] = out.get(driver_id, 0) + PART_GRID_PENALTY
    return out


# -- the race weekend ---------------------------------------------------------------------------


def weekend_seed(career: Career, session: str) -> int:
    return _rng(career, "weekend", career.round, session).getrandbits(31)


def current_track_id(career: Career) -> str:
    return career.calendar[min(career.round, len(career.calendar) - 1)]


def build_entries(career: Career) -> list[Entry]:
    """All twenty cars with development, parts, morale and setup folded into their ratings."""
    colors = {t.id: t for t in career.teams}
    entries = []
    for team in career.teams:
        for slot, d in enumerate(career.team_drivers(team.id)):
            parts = team.parts[slot]
            fragile = sum(part_penalty(parts.get(name).age) for name in PARTS)
            mood = (d.morale - 60.0) / 40.0
            entries.append(
                Entry(
                    driver_id=d.id,
                    driver=d.name,
                    code=d.code,
                    number=d.number,
                    team_id=team.id,
                    team=team.name,
                    color=colors[team.id].color,
                    power=team.power,
                    aero=team.aero,
                    reliability=max(20.0, team.reliability - fragile),
                    pit_crew=team.pit_crew,
                    pace=min(100.0, d.pace + 1.3 * mood),
                    consistency=min(100.0, max(20.0, d.consistency + 3.0 * mood)),
                    tyre_management=d.tyre_management,
                    aggression=d.aggression,
                    wet_skill=d.wet_skill,
                    racecraft=d.racecraft,
                    setup=career.weekend.setup_gain.get(d.id, 0.0 if team.id == career.team else 0.10),
                )
            )
    return entries


def practice(career: Career, plan: dict[str, list[Programme]]) -> PracticeResult:
    """Run the player's practice programme and move on to qualifying."""
    track = build_track(track_specs()[current_track_id(career)])
    result = run_practice(track, plan, build_entries(career), weekend_seed(career, "practice"))
    w = career.weekend
    w.knowledge = {c.value: k for c, k in result.knowledge.items()}
    w.measured_life = {c.value: v for c, v in result.measured_life.items()}
    w.setup_gain = result.setup_gain
    w.quali_gain = result.quali_gain
    w.log = result.log
    w.stage = "qualifying"
    return result


def tyre_bias(career: Career) -> dict[Compound, float]:
    known = PracticeResult(knowledge={c: career.weekend.knowledge.get(c.value, 0.0) for c in DRY})
    return known.tyre_bias(weekend_seed(career, "bias"))


def make_qualifying(career: Career) -> Qualifying:
    track = build_track(track_specs()[current_track_id(career)])
    rivals = {d.id: 0.10 for d in career.drivers if d.team and d.team != career.team}
    return Qualifying(
        track,
        build_entries(career),
        weekend_seed(career, "qualifying"),
        bonus={**rivals, **career.weekend.quali_gain},
        difficulty=career.difficulty,
    )


def finish_qualifying(career: Career, session: Qualifying) -> None:
    career.weekend.grid = [session.entries[i].driver_id for i in session.grid]
    career.weekend.stage = "race"


def starting_grid(career: Career) -> list[str]:
    """Qualifying order with part penalties applied."""
    grid = list(career.weekend.grid)
    for driver_id, drop in grid_penalties(career).items():
        i = grid.index(driver_id)
        grid.insert(min(len(grid) - 1, i + drop), grid.pop(i))
    return grid


def race_config(
    career: Career, distance: float = 1.0, compounds: dict[str, Compound] | None = None, human: bool = True
) -> RaceConfig:
    """Race setup from the career state. ``compounds`` are the player's starting tyres by driver id."""
    spec = track_specs()[current_track_id(career)]
    entries = {e.driver_id: e for e in build_entries(career)}
    order = starting_grid(career) or list(entries)
    cars = []
    for driver_id in order:
        e = entries[driver_id]
        if compounds and driver_id in compounds:
            e = e.model_copy(update={"compound": compounds[driver_id]})
        cars.append(e)
    laps = max(8, round(spec.laps * distance))
    return RaceConfig(
        track=spec,
        entries=cars,
        seed=weekend_seed(career, "race"),
        laps=laps,
        controlled=[i for i, e in enumerate(cars) if e.team_id == career.team] if human else [],
        difficulty=career.difficulty,
        title=f"Season {career.season}, round {career.round + 1}",
    )


def add_news(career: Career, text: str) -> None:
    career.news.insert(0, f"R{min(career.round + 1, len(career.calendar))}: {text}")
    del career.news[MAX_NEWS:]


def apply_race(career: Career, race: Race) -> dict[str, float]:
    """Bank the result: points, money, morale, wear, development. Returns the player's income lines."""
    if career.season_over:
        raise CareerError("The season is over.")
    rows = race.classification()
    result = RoundResult(
        track=race.track.id,
        lines=[
            ResultLine(
                driver=r.driver_id, team=r.team_id, position=r.position, grid=r.grid, points=r.points, status=r.status
            )
            for r in rows
        ],
        fastest=race.cars[race.fastest[1]].entry.driver_id if race.fastest else None,
    )
    career.results.append(result)
    career.driver(rows[0].driver_id).wins += 1
    add_news(career, f"{rows[0].driver} wins at {race.track.name}.")

    money = _pay_teams(career, result)
    _update_morale(career, result)
    for team in career.teams:
        for parts in team.parts:
            for name in PARTS:
                parts.get(name).age += 1
        if team.id != career.team:
            _run_rival(career, team)
    _advance_projects(career)
    career.round += 1
    career.weekend = Weekend()
    return money


def running_costs(team: TeamState) -> float:
    return round(OPERATIONS + 0.026 * team.budget, 2)


def _pay_teams(career: Career, result: RoundResult) -> dict[str, float]:
    ledger: dict[str, float] = {}
    for team in career.teams:
        lines = [x for x in result.lines if x.team == team.id]
        prize = sum(RACE_PRIZE[min(x.position, len(RACE_PRIZE)) - 1] for x in lines)
        salaries = sum(d.salary for d in career.team_drivers(team.id)) / len(career.calendar)
        items = {
            "Prize money": prize,
            "Television": team.budget * 0.018,
            "Salaries": -salaries,
            "Running costs": -running_costs(team),
        }
        if team.sponsor:
            hit = min(x.position for x in lines) <= team.sponsor.target if lines else False
            items[f"{team.sponsor.name}"] = team.sponsor.base + (team.sponsor.bonus if hit else 0.0)
        else:
            items["Sponsors"] = 1.2 + team.budget / 60
        team.cash = round(team.cash + sum(items.values()), 3)
        if team.id == career.team:
            ledger = {k: round(v, 2) for k, v in items.items()}
    return ledger


def _update_morale(career: Career, result: RoundResult) -> None:
    order = sorted(career.teams, key=lambda t: -(t.power + t.aero))
    for line in result.lines:
        d = career.driver(line.driver)
        expected = 2 * [t.id for t in order].index(line.team) + 1.5
        if line.status != "Finished":
            change = -4.0
        else:
            change = max(-5.0, min(7.0, (expected - line.position) * 0.8))
            if line.position <= 3:
                change += 3.0
        d.morale = round(min(100.0, max(5.0, d.morale + change + (62.0 - d.morale) * 0.08)), 1)


def _run_rival(career: Career, team: TeamState) -> None:
    """AI teams develop in the background and look after their parts."""
    rng = _rng(career, "rival", career.round, team.id)
    if rng.random() < 0.52:
        gain = rng.uniform(0.3, 1.1) * (0.55 + team.budget / 160) * (0.65 + 0.6 * career.difficulty)
        attr = rng.choices(("power", "aero", "reliability"), (4, 4, 2))[0]
        setattr(team, attr, round(min(99.0, getattr(team, attr) + gain), 2))
    for parts in team.parts:
        for name in PARTS:
            state = parts.get(name)
            if state.age >= PART_LIFE and state.used < career.rules.allocation:
                state.used += 1
                state.age = 0


# -- between seasons ----------------------------------------------------------------------------

RULE_CHANGES = (
    ("Aero reset", "Wings are simplified: aerodynamic advantages are halved.", "aero"),
    ("New engine formula", "Everybody starts again on power: engine advantages are halved.", "power"),
    ("Cost squeeze", "The budget cap drops by 8M.", "cap"),
    ("Parts directive", "One engine and one gearbox fewer per car.", "parts"),
    ("Spending freedom", "The budget cap rises by 8M.", "raise"),
    ("Stable rules", "Nothing changes. Everybody complains anyway.", "none"),
)


def close_season(career: Career) -> SeasonSummary:
    """Crown champions, pay prize money and open the driver market."""
    if not career.season_over:
        raise CareerError("There are still races to run.")
    if career.offers_open:
        raise CareerError("The season is already closed.")
    drivers, teams = driver_standings(career), team_standings(career)
    position = [t.id for t in teams].index(career.team) + 1
    for place, standing in enumerate(teams, 1):
        team = career.team_state(standing.id)
        team.cash = round(team.cash + max(4.0, 30.0 - 2.8 * (place - 1)), 3)
    champion = career.driver(drivers[0].id)
    champion.titles += 1
    champion.morale = min(100.0, champion.morale + 15)
    summary = SeasonSummary(
        season=career.season,
        driver_champion=champion.name,
        team_champion=career.team_state(teams[0].id).name,
        player_team_position=position,
        player_points=next(s.points for s in teams if s.id == career.team),
    )
    career.history.append(summary)
    _age_drivers(career)
    for d in career.drivers:
        if d.team:
            d.contract -= 1
            if d.contract <= 0:
                _release(career, d)
    career.offers_open = True
    return summary


def _release(career: Career, d: DriverState) -> None:
    career.news.insert(0, f"{d.name} is out of contract at {career.team_state(d.team).name}.")
    d.team, d.contract = "", 0


def _age_drivers(career: Career) -> None:
    rng = _rng(career, "aging")
    for d in list(career.drivers):
        d.age += 1
        if d.age >= 36 and rng.random() < (d.age - 34) * 0.14 and d.team != career.team:
            career.news.insert(0, f"{d.name} retires from racing at {d.age}.")
            career.drivers.remove(d)
            continue
        for attr in RATINGS:
            value = getattr(d, attr)
            if attr == "aggression":
                value += rng.gauss(-0.4, 1.0)
            elif d.age <= 28:
                value += max(0.0, rng.gauss(0.22, 0.12) * (d.potential - value)) if value < d.potential else 0.0
            elif d.age >= 33:
                value -= max(0.0, rng.gauss(0.5 + 0.25 * (d.age - 33), 0.4))
            else:
                value += rng.gauss(0.1, 0.4)
            setattr(d, attr, round(min(99.0, max(35.0, value)), 1))
    free = sum(not d.team for d in career.drivers)
    for _ in range(max(2, 8 - free)):
        career.drivers.append(_rookie(career, rng))


def _rookie(career: Career, rng: random.Random) -> DriverState:
    names = {d.name for d in career.drivers}
    codes = {d.code for d in career.drivers}
    numbers = {d.number for d in career.drivers}
    while True:
        last = rng.choice(LAST_A) + rng.choice(LAST_B)
        name = f"{rng.choice(FIRST)} {last}"
        letters = [last[0], *[c for c in last[1:] if c not in "aeiou"], *last[1:]]
        options = [(letters[0] + a + b).upper() for i, a in enumerate(letters[1:], 1) for b in letters[i + 1 :]]
        code = next((c for c in options if c not in codes), "")
        if name not in names and code:
            break
    pace = rng.uniform(71, 82)
    return DriverState(
        id=f"rookie_{career.season}_{code.lower()}_{rng.randrange(10**4)}",
        name=name,
        code=code,
        number=rng.choice([n for n in range(2, 100) if n not in numbers]),
        pace=round(pace, 1),
        consistency=round(rng.uniform(65, 82), 1),
        tyre_management=round(rng.uniform(62, 84), 1),
        aggression=round(rng.uniform(35, 90), 1),
        wet_skill=round(rng.uniform(62, 90), 1),
        racecraft=round(rng.uniform(66, 82), 1),
        age=rng.randint(18, 22),
        potential=round(min(99.0, pace + rng.uniform(4, 18)), 1),
        salary=0.5,
        contract=0,
    )


def signing_chance(career: Career, d: DriverState, salary: float) -> float:
    """Would this free agent join us? Money, team strength and mood all count."""
    order = [t.id for t in sorted(career.teams, key=lambda t: -(t.power + t.aero))]
    standing = 1.0 - order.index(career.team) / 9.0
    ambition = min(1.0, max(0.0, (d.rating - 74.0) / 18.0))
    pay = salary / salary_for(d) - 1.0
    return min(1.0, max(0.0, 0.62 + 1.1 * pay + 0.55 * (standing - ambition)))


def sign_driver(career: Career, driver_id: str, salary: float, years: int) -> bool:
    """Make one offer per driver per winter. Returns whether it was accepted."""
    if not career.offers_open:
        raise CareerError("The driver market opens after the last race.")
    d = career.driver(driver_id)
    if d.team:
        raise CareerError(f"{d.name} is under contract.")
    if len(career.team_drivers(career.team)) >= 2:
        raise CareerError("Both seats are taken. Release somebody first.")
    if not 1 <= years <= 3:
        raise CareerError("Contracts run for one to three seasons.")
    if career.player.cash < salary / 12:
        raise CareerError("Not enough cash to back that offer.")
    key = f"no:{driver_id}"
    if key in career.weekend.log:
        raise CareerError(f"{d.name} has already turned you down.")
    if _rng(career, "offer", driver_id).random() < signing_chance(career, d, salary):
        d.team, d.salary, d.contract = career.team, salary, years
        d.morale = min(100.0, max(d.morale, 60.0) + 5.0)
        career.news.insert(0, f"{d.name} signs for {career.player.name} until season {career.season + years}.")
        return True
    career.weekend.log.append(key)
    return False


def release_driver(career: Career, driver_id: str) -> float:
    """Buy out a contract between seasons. Returns the cost."""
    d = career.driver(driver_id)
    if not career.offers_open or d.team != career.team:
        raise CareerError("Drivers can only be released between seasons.")
    cost = round(d.salary * 0.5 * d.contract, 1)
    if career.player.cash < cost:
        raise CareerError(f"The pay-off would cost {cost:.1f}M.")
    career.player.cash = round(career.player.cash - cost, 3)
    _release(career, d)
    return cost


def _fill_seats(career: Career) -> None:
    """Teams pick from the free agents, richest and fastest first; the player's gaps are filled last."""
    rng = _rng(career, "market")
    order = sorted(career.teams, key=lambda t: (t.id == career.team, -(t.power + t.aero + 0.3 * t.budget)))
    for team in order:
        while len(career.team_drivers(team.id)) < 2:
            free = [d for d in career.drivers if not d.team]
            pick = max(free, key=lambda d: d.rating + 0.25 * max(0.0, d.potential - d.pace) + rng.gauss(0, 1.5))
            pick.team = team.id
            pick.salary = salary_for(pick)
            pick.contract = rng.randint(1, 3)
            pick.morale = max(60.0, pick.morale)
            career.news.insert(0, f"{pick.name} joins {team.name}.")


def start_next_season(career: Career) -> Rules:
    """Settle the market, apply regulation changes and set up a new calendar."""
    if not career.offers_open:
        raise CareerError("Close the season first.")
    _fill_seats(career)
    career.season += 1
    career.round = 0
    career.results = []
    career.offers_open = False
    career.weekend = Weekend()
    rng = _rng(career, "rules")
    title, text, kind = rng.choice(RULE_CHANGES)
    cap, allocation = career.rules.budget_cap, 3
    if kind == "cap":
        cap = max(29.0, cap - 8.0)
    elif kind == "raise":
        cap = min(61.0, cap + 8.0)
    elif kind == "parts":
        allocation = 2
    career.rules = Rules(title=title, text=text, budget_cap=cap, allocation=allocation)
    for attr, spec_mean in (("power", 82.0), ("aero", 82.0), ("reliability", 83.0), ("pit_crew", 82.0)):
        mean = sum(getattr(t, attr) for t in career.teams) / len(career.teams)
        keep = 0.5 if kind == attr else 0.86
        for team in career.teams:
            # new cars: advantages shrink, and the whole field drifts back to a common baseline
            value = spec_mean + (getattr(team, attr) - mean) * keep + rng.gauss(0.0, 1.1)
            setattr(team, attr, round(min(97.0, max(55.0, value)), 2))
    for team in career.teams:
        team.upgrades, team.projects, team.spent = [], [], 0.0
        for parts in team.parts:
            parts.engine, parts.gearbox = PartState(), PartState()
        team.cash = round(min(team.cash, 70.0), 3)
    career.player.sponsor = sponsor_offers(career)[1]
    career.news.insert(0, f"Season {career.season}: {title}. {text}")
    del career.news[MAX_NEWS:]
    return career.rules


# -- autopilot (headless simulation and tests) ----------------------------------------------------


def auto_develop(career: Career) -> None:
    """A sensible default manager for the player's team."""
    team = career.player
    while True:
        options = available(team.upgrades, [p.upgrade for p in team.projects])
        options = [u for u in options if u.cost <= team.cash - 3.0 and team.spent + u.cost <= career.rules.budget_cap]
        if not options or len(team.projects) >= MAX_PROJECTS:
            break
        start_upgrade(career, max(options, key=lambda u: (u.power + u.aero + 0.3 * u.reliability) / u.cost).id)
    for d, parts in zip(career.team_drivers(career.team), team.parts, strict=True):
        for name in PARTS:
            state = parts.get(name)
            if state.age >= PART_LIFE and state.used < career.rules.allocation and team.cash > 2 * PART_COST:
                fit_part(career, d.id, name)


def simulate_round(career: Career, distance: float = 1.0) -> Race:
    """Run a whole weekend without a human."""
    auto_develop(career)
    ids = [d.id for d in career.team_drivers(career.team)]
    practice(career, {i: [Programme.LONG_MEDIUM, Programme.SETUP, Programme.QUALI_SIM] for i in ids})
    session = make_qualifying(career)
    session.run_all()
    finish_qualifying(career, session)
    race = Race(race_config(career, distance, human=False)).run()
    apply_race(career, race)
    return race


def simulate_season(career: Career, distance: float = 1.0) -> SeasonSummary:
    """Run all remaining races, close the season and start the next one."""
    while not career.season_over:
        simulate_round(career, distance)
    summary = close_season(career)
    start_next_season(career)
    return summary
