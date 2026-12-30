"""Dollar screens for ordinary veteran transactions. None means insufficient evidence."""

import csv
from pathlib import Path
from dataclasses import dataclass, replace


def read_scales():
    with Path(__file__).with_name("scales.csv").open() as f:
        table = {
            int(r["year"]): {k: int(v) if v else None for k, v in r.items()}
            for r in csv.DictReader(f)
        }
    with Path("pipeline/expansion/league_caps.csv").open() as f:
        for r in csv.DictReader(f):
            table[int(r["end_year"])].update(
                cap=int(r["salary_cap_usd"]), tax=int(r["tax_threshold_usd"])
            )
    return table


S = read_scales()


def match(
    year,
    outgoing,
    post,
    *,
    aggregated=False,
    cash=False,
    prior_tpe=False,
    sign_trade=False,
    hard=None,
    aggregation_ok=True,
):
    """Single simultaneous matching group. post is the applicable post-trade salary.
    Returns (incoming limit, resulting hard ceiling), or a blocked/unknown result.
    """
    r = S[year]
    if post is None or outgoing is None:
        return None, hard
    if min(post, outgoing) < 0:
        raise ValueError("Negative salary")
    if aggregated and not aggregation_ok:
        return -1, hard

    def ceiling(bound):
        return min(hard, bound) if hard is not None else bound

    if sign_trade:
        hard = ceiling(r["first"])
    if year >= 2025:
        if prior_tpe:
            hard = ceiling(r["first"])
        if aggregated or cash:
            hard = ceiling(r["second"])
    if hard is not None and post > hard:
        return -1, hard
    if outgoing == 0:
        return 0, hard
    if year < 2024:
        limit = outgoing * 125 // 100 + 100000
        if post <= r["tax"]:
            pct = 150 if year <= 2017 else 175
            limit = max(limit, min(outgoing * pct // 100 + 100000, outgoing + 5000000))
        return limit, hard
    if post > r["first"]:
        return (outgoing * 110 // 100 if year == 2024 else outgoing), hard
    increment = 7500000 * r["cap"] // S[2024]["cap"]
    return max(
        min(2 * outgoing + 250000, outgoing + increment), outgoing * 125 // 100 + 250000
    ), hard


def trade(year, outgoing, incoming, post, **flags):
    """Choose the least restrictive supported matching route for this group."""
    limit, hard = match(year, outgoing, post, **flags)
    if limit is None or incoming is None:
        return None, hard
    if incoming < 0:
        raise ValueError("Negative salary")
    if incoming > limit:
        return False, hard
    if (
        year >= 2024
        and incoming > outgoing * (110 if year == 2024 else 100) // 100 + 250000
    ):
        hard = min(hard, S[year]["first"]) if hard is not None else S[year]["first"]
    return True, hard


def bird_limit(year, rights, previous, minimum, maximum, average=None, qualifying=0):
    if maximum is None:
        return None
    if rights == "bird":
        return maximum
    if previous is None:
        return None
    if rights == "early_bird" and average is not None:
        factor = 1045 if year <= 2017 else 1050
        return min(maximum, max(previous * 175 // 100, average * factor // 1000))
    if rights == "non_bird" and minimum is not None:
        return min(
            maximum, max(previous * 120 // 100, minimum * 120 // 100, qualifying)
        )
    return None


@dataclass(frozen=True)
class Ledger:
    year: int
    salary: int
    apron_salary: int
    room_team: bool
    bae_last: bool
    hard: int | None = None
    spent: tuple = ()
    retained: tuple = ()
    signed: tuple = ()

    def __post_init__(self):
        if (
            self.year not in S
            or min(self.salary, self.apron_salary) < 0
            or len({h[0] for h in self.retained}) != len(self.retained)
        ):
            raise ValueError("Invalid ledger")
        if any(h[2] < 0 for h in self.retained) or sum(
            h[2] for h in self.retained
        ) > min(self.salary, self.apron_salary):
            raise ValueError("Invalid retained amounts")


def sign(
    book,
    pid,
    route,
    amount,
    years,
    *,
    minimum,
    maximum,
    slots_ok,
    eligible,
    previous=None,
    average=None,
    qualifying=0,
):
    """Preseason, flat salaries, ordinary fully cleared contracts. Book includes holds.
    retained is a tuple of (player id, rights class, hold). Renounced rights must be removed.
    """
    if (
        pid in book.signed
        or not eligible
        or not slots_ok
        or not minimum <= amount <= maximum
        or years < 1
    ):
        raise ValueError("Ineligible player, terms or roster")
    r = S[book.year]
    later = book.year >= 2024
    spent = dict(book.spent)
    hard = book.hard
    rights, hold = next(((a, b) for i, a, b in book.retained if i == pid), (None, 0))
    if not 0 <= hold <= book.salary:
        raise ValueError("Invalid hold")
    salary = book.salary - hold + amount
    apron = book.apron_salary - hold + amount
    if route in ("bird", "early_bird", "non_bird"):
        limit = bird_limit(
            book.year, rights, previous, minimum, maximum, average, qualifying
        )
        if (
            rights != route
            or limit is None
            or amount > limit
            or (route == "early_bird" and years < 2)
        ):
            raise ValueError("Rights or amount")
        duration = 5 if route == "bird" else 4
    elif route == "minimum":
        if amount != minimum:
            raise ValueError("Minimum only")
        duration = 2
    elif route == "space":
        if not book.room_team or salary > r["cap"] or spent.get("room"):
            raise ValueError("No room")
        duration = 4
    elif route in ("ntmle", "tmle", "bae", "room"):
        if (route == "room") != book.room_team or (route == "bae" and book.bae_last):
            raise ValueError("Unavailable exception")
        if (route == "tmle" and ("ntmle" in spent or "bae" in spent)) or (
            route in ("ntmle", "bae") and "tmle" in spent
        ):
            raise ValueError("Incompatible exceptions")
        if spent.get(route, 0) + amount > r[route]:
            raise ValueError("Exception exhausted")
        spent[route] = spent.get(route, 0) + amount
        duration = {
            "ntmle": 4,
            "tmle": 2 if later else 3,
            "bae": 2,
            "room": 3 if later else 2,
        }[route]
        level = (
            r["first"]
            if route in ("ntmle", "bae")
            else r["second"]
            if route == "tmle"
            else None
        )
        if level:
            hard = min(hard, level) if hard is not None else level
    else:
        raise ValueError("Unsupported route")
    if years > duration or (hard is not None and apron > hard):
        raise ValueError("Term or hard cap")
    return replace(
        book,
        signed=book.signed + (pid,),
        salary=salary,
        apron_salary=apron,
        hard=hard,
        spent=tuple(spent.items()),
        retained=tuple(t for t in book.retained if t[0] != pid),
    )


def hold_amount(
    year,
    rights,
    prior,
    average,
    minimum_charge,
    maximum,
    *,
    rookie_completed=False,
    prior_minimum=False,
    qualifying=0,
):
    """Standard veteran free-agent amount. Pass the applicable unreimbursed minimum."""
    if rights not in ("bird", "early_bird", "non_bird") or None in (
        prior,
        minimum_charge,
        maximum,
    ):
        return None
    if prior_minimum:
        amount = minimum_charge
    elif rights == "bird":
        if average is None:
            return None
        pct = 150 if prior >= average else 190
        if rookie_completed:
            pct = (200 if year <= 2018 else 250) + (50 if prior < average else 0)
        amount = (prior * pct + 50) // 100
    else:
        amount = (prior * (130 if rights == "early_bird" else 120) + 50) // 100
    return min(maximum, max(amount, minimum_charge, qualifying))


def renounce(book, pid):
    """Remove a retained hold and extinguish the modeled re-signing exception."""
    items = [t for t in book.retained if t[0] == pid]
    if len(items) != 1:
        raise ValueError("Unknown or duplicate hold")
    cost = items[0][2]
    return replace(
        book,
        salary=book.salary - cost,
        apron_salary=book.apron_salary - cost,
        retained=tuple(t for t in book.retained if t[0] != pid),
    )
