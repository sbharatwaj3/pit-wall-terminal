"""Words: team radio and the commentary ticker, generated from race events.

Both are pure functions of the event list, so a replay tells exactly the same story.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .sim.engine import Race
from .sim.models import EventKind, RaceEvent, fmt_time

K = EventKind


@dataclass(slots=True, frozen=True)
class Message:
    time: float
    lap: int
    speaker: str  # driver code, "ENG" or "RACE"
    text: str
    car: int | None = None
    urgent: bool = False


DRIVER: dict[EventKind, tuple[str, ...]] = {
    K.TYRE_CLIFF: (
        "These tyres are finished. I'm driving on memories.",
        "No grip at all now, she slides everywhere.",
        "Rears have gone. Properly gone.",
        "I'm losing the car in every corner, think about a stop.",
        "The rubber is on strike back here.",
        "It feels like marbles on glass, what's the plan?",
    ),
    K.SPIN: (
        "Lost it at {where}. I'm going again, I'm going.",
        "Spun. My mistake. Sorry, everyone.",
        "Whoa! Big moment at {where}. Car feels okay.",
        "That was not in the brochure. Carrying on.",
    ),
    K.DAMAGE: (
        "Contact! Something is hanging off the front.",
        "I've got damage, the steering is pulling.",
        "Took a knock there. Check the car please.",
        "There is a piece missing and I liked that piece.",
    ),
    K.PUNCTURE: (
        "Puncture! Puncture! Coming in.",
        "Tyre's let go, I'm nursing it back.",
        "I'm on three wheels here!",
    ),
    K.FAILURE: (
        "I've lost drive. Nothing. That's it.",
        "Something broke. I can smell it from here.",
        "No, no, no. She's dying on me. Pulling over.",
        "It just switched off. I'm parking it.",
    ),
    K.CRASH: (
        "I'm in the wall. I'm okay. The car isn't.",
        "That's a big one. I'm fine. Sorry, team.",
        "I'm out. Give me a minute.",
    ),
    K.NO_FUEL: ("It's coughing... and that's the tank empty.", "We're out of fuel. Did anybody count?"),
    K.WARNING: (
        "Yeah, I know, I ran wide at {where}.",
        "Track limits? There was a whole ant's width in it.",
        "Copy. I'll tidy up {where}.",
    ),
    K.PIT_OUT: (
        "Good stop. Tell me who I'm racing.",
        "Out. New tyres feel nice, let me have a lap.",
        "Okay, head down now.",
        "Thanks, crew. Let's go hunting.",
        "Copy, I'm out. Bringing them in gently.",
    ),
    K.RAIN: (
        "Drops on the visor.",
        "It's starting to spit at this end of the track.",
        "Rain! Are you seeing this?",
        "Getting greasy out here. Keep an eye on it.",
    ),
    K.TRACK_DRY: ("Dry line is there now, all the way round.", "I think it's slick time."),
    K.OVERTAKE: (
        "Got {other}! Who's next?",
        "Past {other} at {where}. Lovely.",
        "Done. {other} left the door open.",
        "That's how you do it into {where}.",
        "{other} is behind me now, tell me the next gap.",
    ),
    K.FINISH: (
        "That's P{value}. Thanks everyone, great effort.",
        "P{value}! We take that home with us.",
        "Chequered flag, P{value}. Somebody find me some water.",
    ),
    K.LEAD: ("We're leading! Don't talk to me in the corners.", "P1! Keep it calm, everybody."),
}
PASSED = (
    "{other} got me at {where}. I had nothing.",
    "Lost one to {other}. Working on it.",
    "They're quicker on the straights, I can't hold {other}.",
    "Okay, {other} is through. Long race.",
)
ENGINEER: dict[EventKind, tuple[str, ...]] = {
    K.PIT_IN: (
        "Box this lap, box, box. {tyre} tyres are ready.",
        "In this time please. We're going to the {tyre}.",
        "Pit now, pit now. {tyre} set is on the blankets.",
        "Bring it in. Mind the white line. {tyre} next.",
    ),
    K.PIT_OUT: (
        "Stationary for {value}. Clear road, push now.",
        "{value} on the stop. Bring the tyres in gently.",
        "Away in {value}. Watch your out lap.",
    ),
    K.SAFETY_CAR: (
        "Safety car, safety car. Close up and keep the tyres warm.",
        "Safety car is out. We're looking at the stop window.",
        "Neutralised. No overtaking. Cheap stop if we want it.",
    ),
    K.SC_ENDING: ("Safety car in this lap. Get some heat into the tyres.", "Going green next time by. Be ready."),
    K.VSC: ("Virtual safety car. Hold the delta.", "VSC, VSC. Lift and follow the numbers."),
    K.GREEN: ("Green, green, green!", "And we're racing. Go, go."),
    K.RED_FLAG: ("Red flag. Slow down, back to the pit lane. Free tyre change for everyone.",),
    K.RESTART: ("Restart is on. Cold tyres, cool head.",),
    K.LOW_FUEL: (
        "We're {value} laps short on fuel. Need some lift and coast.",
        "Fuel target missed. Think about save mode, {value} laps light.",
    ),
    K.PENALTY: (
        "Bad news: {seconds} seconds for {why}.",
        "Stewards have given us {seconds} seconds, {why}.",
    ),
    K.WARNING: (
        "Track limits warning number {count}. Four is a penalty.",
        "That's strike {count} for track limits. Careful at {where}.",
    ),
    K.FASTEST_LAP: ("Fastest lap of the race, {time}. Very nice.", "Purple everywhere. {time}."),
    K.RAIN: ("Radar shows rain at the circuit now.", "Rain on track. Inters are ready if you want them."),
    K.RAIN_STOPS: ("Rain has stopped. Now we wait for the dry line.",),
    K.TRACK_DRY: ("Track is dry enough for slicks, we think.",),
    K.FORECAST: ("New radar picture is on your screen.", "Fresh forecast in. Have a look at the weather page."),
    K.TYRE_CLIFF: ("Tyre data agrees, that set is over the cliff.",),
    K.PENALTY_SERVED: ("Penalty served. That's behind us.",),
}
ACK = (
    "Copy, {note}.",
    "Understood. {Note}.",
    "Okay, {note}.",
    "{Note}. Got it.",
    "Yep. {Note}.",
)
GRUMPY = ("{Note}? If you insist.", "Fine. {Note}.", "I was about to ask for that. {Note}.")

URGENT = {K.CRASH, K.FAILURE, K.PUNCTURE, K.SAFETY_CAR, K.RED_FLAG, K.PENALTY, K.RAIN, K.DAMAGE, K.LOW_FUEL}
BROADCAST = {
    K.SAFETY_CAR, K.SC_ENDING, K.VSC, K.GREEN, K.RED_FLAG, K.RESTART, K.RAIN, K.RAIN_STOPS, K.TRACK_DRY,
}  # fmt: skip


def _pick(rng: random.Random, options: tuple[str, ...]) -> str:
    return options[rng.randrange(len(options))]


class Radio:
    """Turns race events into messages for one team's cars."""

    def __init__(self, race: Race, cars: list[int]) -> None:
        self.cars = cars
        self.seed = race.config.seed
        self.read = 0
        self.messages: list[Message] = []

    def update(self, race: Race) -> list[Message]:
        """Consume events that have happened by now; returns the new messages."""
        new: list[Message] = []
        events = race.events
        while self.read < len(events) and events[self.read].time <= race.time:
            new += self._translate(race, events[self.read], self.read)
            self.read += 1
        self.messages += new
        return new

    def _translate(self, race: Race, e: RaceEvent, index: int) -> list[Message]:
        rng = random.Random(f"radio:{self.seed}:{index}")
        out: list[Message] = []

        def say(speaker: str, template: str, car: int | None) -> None:
            other = race.cars[e.other].entry.code if e.other is not None else ""
            if e.kind is K.OVERTAKE and car == e.other and e.car is not None:
                other = race.cars[e.car].entry.code
            text = template.format(
                where=e.text or "that corner",
                other=other,
                tyre=e.text,
                value=f"{e.value:.0f}" if e.kind is K.FINISH else f"{e.value:.1f}",
                why=e.text,
                seconds=f"{e.value:.0f}",
                count=f"{e.value:.0f}",
                time=fmt_time(e.value),
                note=e.text,
                Note=e.text[:1].upper() + e.text[1:],
            )
            out.append(Message(e.time, e.lap, speaker, text, car, e.kind in URGENT))

        if e.kind in BROADCAST:
            say("ENG", _pick(rng, ENGINEER[e.kind]), None)
            if e.kind in DRIVER and self.cars:
                car = race.cars[rng.choice(self.cars)]
                if car.active:
                    say(car.entry.code, _pick(rng, DRIVER[e.kind]), car.index)
            return out
        if e.kind is K.FORECAST:
            say("ENG", _pick(rng, ENGINEER[e.kind]), None)
            return out
        if e.kind is K.OVERTAKE and e.other in self.cars and e.car not in self.cars:
            if e.other is not None and race.cars[e.other].lap == (race.cars[e.car].lap if e.car is not None else 0):
                say(race.cars[e.other].entry.code, _pick(rng, PASSED), e.other)
            return out
        if e.car not in self.cars or e.car is None:
            return out
        code = race.cars[e.car].entry.code
        if e.kind is K.COMMAND:
            moody = race.cars[e.car].entry.aggression > 75 and rng.random() < 0.4
            say(code, _pick(rng, GRUMPY if moody else ACK), e.car)
            return out
        if e.kind in ENGINEER:
            say("ENG", _pick(rng, ENGINEER[e.kind]), e.car)
        if e.kind in DRIVER and (e.kind not in ENGINEER or rng.random() < 0.55):
            say(code, _pick(rng, DRIVER[e.kind]), e.car)
        return out


COMMENTARY: dict[EventKind, tuple[str, ...]] = {
    K.START: ("Lights out at {track}!", "And away they go at {track}!"),
    K.OVERTAKE: (
        "{car} dives past {other} at {where}.",
        "{car} takes {other} into {where}, and makes it stick.",
        "Side by side at {where}... {car} comes out ahead of {other}.",
        "{other} can only watch as {car} sweeps by.",
    ),
    K.LEAD: ("New leader! {car} hits the front.", "{car} leads the race, {other} demoted."),
    K.PIT_IN: ("{car} peels into the pits.", "In comes {car} for {tyre} tyres."),
    K.FASTEST_LAP: ("Fastest lap for {car}: {time}.", "{car} lights up the timing screen, {time}."),
    K.SAFETY_CAR: ("Safety car! The pit walls are doing sums at top speed.", "Out comes the safety car."),
    K.VSC: ("Virtual safety car deployed.",),
    K.GREEN: ("Green flag, racing resumes.", "And they're racing again!"),
    K.RED_FLAG: ("Red flag! The race is stopped.",),
    K.RESTART: ("They're rolling again after the red flag.",),
    K.FAILURE: (
        "Heartbreak for {car}: {why} trouble, out of the race.",
        "{car} slows... and stops. It looks like the {why}.",
    ),
    K.CRASH: ("Big accident for {car} at {where}!", "{car} is in the barriers at {where}!"),
    K.SPIN: ("{car} goes round at {where} but keeps going.",),
    K.DAMAGE: ("Bits flying: {car} is carrying damage.",),
    K.PUNCTURE: ("{car} has a puncture!",),
    K.NO_FUEL: ("{car} has run out of fuel. Oh dear.",),
    K.PENALTY: ("Penalty for {car}: {seconds}s, {why}.",),
    K.RAIN: ("Here comes the rain!", "Umbrellas up at {track}."),
    K.RAIN_STOPS: ("The rain has stopped. For now.",),
    K.TRACK_DRY: ("A dry line all the way round now.",),
    K.CHEQUERED: ("{car} wins at {track}!", "Chequered flag! Victory for {car}!"),
}


class Commentary:
    """The ticker along the bottom of the race screen, covering the whole field."""

    def __init__(self, race: Race) -> None:
        self.read = 0
        self.seed = race.config.seed
        self.lines: list[Message] = []

    def update(self, race: Race) -> list[Message]:
        new = []
        while self.read < len(race.events) and race.events[self.read].time <= race.time:
            text = describe(race, race.events[self.read], random.Random(f"tv:{self.seed}:{self.read}"))
            if text:
                e = race.events[self.read]
                new.append(Message(e.time, e.lap, "TV", text, e.car, e.kind in URGENT or e.kind is K.LEAD))
            self.read += 1
        self.lines += new
        return new


def describe(race: Race, e: RaceEvent, rng: random.Random | None = None) -> str:
    """One-line description of an event (empty for events not worth a sentence)."""
    options = COMMENTARY.get(e.kind)
    if not options:
        return ""
    template = _pick(rng, options) if rng else options[0]

    def name(i: int | None) -> str:
        return race.cars[i].entry.driver.split()[-1] if i is not None else ""

    return template.format(
        car=name(e.car),
        other=name(e.other),
        where=e.text or "the last corner",
        why=e.text,
        tyre=e.text,
        track=race.track.name,
        time=fmt_time(e.value),
        seconds=f"{e.value:.0f}",
    )
