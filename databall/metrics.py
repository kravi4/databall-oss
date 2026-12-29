"""Auditable directional metrics from one terminal event per possession."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from functools import cached_property
from scipy.spatial.distance import jensenshannon

from .lineups import COLUMNS, LINEUPS, validate

EXTRA = ["actor", "kind", "passer", "fta"]
ZONES = ["rim", "midrange", "three", "dunk"]
BASE = {
    "team": "All offensive points",
    "player": "Recipient points",
    "source": "Source points (zero when absent)",
    "others": "Points excluding both players",
    "rest": "Points excluding the recipient",
    "scoring": "Recipient scoring possessions",
    "empty": "Scoreless team possessions",
}
DETAIL = {
    "attempts": "Recipient field attempts",
    "makes": "Recipient made field goals",
    "rim": "Non-dunk attempts at the rim",
    "midrange": "Other two-point attempts",
    "three": "Three-point attempts",
    "dunk": "Dunk attempts",
    "paint": "Dunks and non-dunk rim attempts",
    "assisted": "Recipient makes with a credited assist",
    "direct": "Recipient makes assisted by the source (structural zero off)",
    "created": "Field points assisted by the source for this recipient",
    "turnovers": "Recipient turnovers",
    "team_losses": "Team turnovers",
    "fta": "Recipient free throws attempted",
    "free_points": "Recipient free throw points",
    "field_points": "Recipient field goal points",
    "quality": "Expected field points from zone mix and volume",
    "finishing": "Field points above the reference zone expectation",
}
SEARCH = ["player", "team", "attempts", *ZONES, "assisted", "turnovers"]
KEYS = ["game", "possession"]


@dataclass
class Pair:
    keys: np.ndarray
    on: np.ndarray
    events: np.ndarray
    games: np.ndarray
    counts: np.ndarray
    totals: np.ndarray
    names: list

    @property
    def mass(self):
        return self.counts.min(axis=1)

    @property
    def rates(self):
        return 100 * self.totals / self.counts[:, :, None]

    @property
    def change(self):
        return self.rates[:, 1] - self.rates[:, 0]

    def summary(self):
        return np.average(self.change, weights=self.mass, axis=0)


class Panel:
    def __init__(self, frame):
        self.rich = list(frame.columns) == COLUMNS + EXTRA
        validate(frame[COLUMNS] if self.rich else frame)
        f = frame.sort_values(KEYS).reset_index(drop=True)
        self.data = f
        self.line = f[LINEUPS[:5]].to_numpy()
        self.names = list(BASE)
        if not self.rich:
            return
        if f[EXTRA].isna().any().any() or any(
            t.kind not in "iu" for t in f[EXTRA].dtypes
        ):
            raise ValueError("Event columns require complete integer codes")

        def inside(s):
            return (self.line == s.to_numpy()[:, None]).any(axis=1)

        shot = f.kind.between(1, 4)
        valid = (
            inside(f.actor)
            & (f.scorer.eq(0) | f.actor.eq(f.scorer))
            & (
                f.passer.eq(0)
                | (inside(f.passer) & f.passer.ne(f.actor) & shot & f.pts.gt(0))
            )
            & (
                (
                    shot
                    & f.fta.eq(0)
                    & (f.pts.eq(0) | f.pts.eq(2 + f.kind.eq(3).astype(int)))
                )
                | (f.kind.eq(5) & f.fta.between(1, 3) & f.pts.le(f.fta))
                | (f.kind.eq(6) & f.fta.eq(0) & f.pts.eq(0))
            )
        )
        if not valid.all():
            raise ValueError("Invalid event, actor, assist, or points")
        self.names.extend(DETAIL)

        # Use only other games to estimate the zone mean. Fixed prior = one point.
        def group(keys):
            return f.groupby(keys).pts

        self.expected = (
            (
                group("kind").transform("sum")
                - group(["game", "kind"]).transform("sum")
                + 20
            )
            / (
                group("kind").transform("size")
                - group(["game", "kind"]).transform("size")
                + 20
            )
        ).to_numpy()

    @cached_property
    def appearances(self):
        flat = self.line.ravel()
        order = np.argsort(flat, kind="stable")
        players, starts = np.unique(flat[order], return_index=True)
        return dict(zip(players, np.split(order // 5, starts[1:])))

    def candidates(self):
        return sorted(
            {
                (int(a), int(b))
                for line in np.unique(np.sort(self.line), axis=0)
                for a, b in permutations(line, 2)
            }
        )

    def pair(self, source, target, min_games=2, min_mass=1):
        if source == target or min_games < 2 or min_mass < 1:
            raise ValueError(
                "Require distinct players, at least two games and positive mass"
            )
        mask = self.appearances.get(target)
        if mask is None:
            return None
        f = self.data.iloc[mask]
        on = (self.line[mask] == source).any(axis=1)
        games, ix = np.unique(f.game, return_inverse=True)
        ix = ix.ravel()
        slot = 2 * ix + on
        counts = np.bincount(slot, minlength=2 * len(games)).reshape(-1, 2)
        keep = counts.min(axis=1) > 0
        if keep.sum() < min_games or counts[keep].min(axis=1).sum() < min_mass:
            return None
        pts = f.pts.to_numpy(dtype=float)
        player = pts * (f.scorer.to_numpy() == target)
        src = pts * (f.scorer.to_numpy() == source)
        values = [
            pts,
            player,
            src,
            pts - player - src,
            pts - player,
            player > 0,
            pts == 0,
        ]
        if self.rich:
            kind = f.kind.to_numpy()
            me = f.actor.to_numpy() == target
            attempt = me & (kind <= 4)
            made = attempt & (pts > 0)
            direct = made & (f.passer.to_numpy() == source)
            expected = self.expected[mask] * attempt
            values += [
                attempt,
                made,
                *[me & (kind == i) for i in range(1, 5)],
                me & np.isin(kind, [1, 4]),
                made & (f.passer.to_numpy() != 0),
                direct,
                pts * direct,
                me & (kind == 6),
                kind == 6,
                me * f.fta.to_numpy(),
                player * (kind == 5),
                player * attempt,
                expected,
                player * attempt - expected,
            ]
        events = np.column_stack(values)
        totals = np.zeros((len(games) * 2, len(self.names)))
        np.add.at(totals, slot, events)
        return Pair(
            f[KEYS].to_numpy()[keep[ix]],
            on[keep[ix]],
            events[keep[ix]],
            games[keep],
            counts[keep],
            totals.reshape(len(games), 2, -1)[keep],
            self.names,
        )


def shooting(rates):
    """Ratio of matched rates. An empty denominator is never a zero percentage."""

    def ratio(a, b):
        return None if b == 0 else float(a / b)

    attempts = rates["attempts"]
    return dict(
        efg=ratio(rates["field_points"], 2 * attempts),
        ts=ratio(rates["player"], 2 * (attempts + 0.44 * rates["fta"])),
        assisted_share=ratio(rates["assisted"], rates["makes"]),
        points_per_attempt=ratio(rates["field_points"], attempts),
    )


def mix(off, on):
    """Collapse dunks into near-rim attempts for ordered zone transport."""

    def profile(a):
        p = np.array([a["paint"], a["midrange"], a["three"]])
        return p / p.sum() if p.sum() > 0 else None

    p, q = profile(off), profile(on)
    if p is None or q is None:
        return None
    return {
        "js_bits": float(jensenshannon(p, q, base=2) ** 2),
        "zone_steps": float(abs(np.cumsum(p - q)[:-1]).sum()),
    }


def network(panel):
    """Directed assist edges among all recorded assisted field goals."""
    if not panel.rich:
        raise ValueError("A passing network needs event records")
    links = panel.data[panel.data.passer > 0]
    if links.empty:
        return []
    edges = (
        links.groupby(["passer", "actor"])
        .agg(credits=("pts", "size"), points=("pts", "sum"), games=("game", "nunique"))
        .reset_index()
    )
    edges["share"] = edges.credits / edges.groupby("passer").credits.transform("sum")
    edges["entropy"] = -edges.share * np.log2(edges.share)
    edges["entropy"] = edges.groupby("passer").entropy.transform("sum")
    edges["lift"] = edges.share / (
        edges.groupby("actor").credits.transform("sum") / len(links)
    )
    if edges.credits.sum() != len(links) or edges.points.sum() != links.pts.sum():
        raise ArithmeticError("Assist edge totals disagree")
    return edges.to_dict("records")
