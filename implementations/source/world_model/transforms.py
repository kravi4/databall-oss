"""WM00-B. Reversible provider frames, fixed physical axes and separate time domains."""

from fractions import Fraction
from math import isfinite

SPORT = "SportVU"
PULSE = "Game Pulse"
OFFSETS = {SPORT: (0, 0), PULSE: (47, 25)}
ANCHORS = {
    "near_rim": (5.25, 25),
    "far_rim": (88.75, 25),
    "center": (47, 25),
    "origin": (0, 0),
    "opposite": (94, 50),
    "sideline": (47, 50),
}


def scalar(x):
    if x is not None and (type(x) not in (int, float) or not isfinite(x)):
        raise ValueError("non-finite or non-numeric measurement")
    return x


def court(provider, xyz, inverse=False, attack=None, units="feet"):
    """attack=-1 rotates through pi. Never infer attack from home or period."""
    if (
        provider not in OFFSETS
        or units != "feet"
        or (attack is not None and (type(attack) is not int or attack not in (-1, 1)))
    ):
        raise ValueError("unknown provider, units or direction")
    if xyz is None:
        return None
    if not isinstance(xyz, (list, tuple)) or len(xyz) not in (2, 3):
        raise ValueError("invalid point")
    result = list(map(scalar, xyz))
    for i, (offset, span) in enumerate(zip(OFFSETS[provider], (94, 50))):
        if result[i] is None:
            continue
        if not inverse:
            result[i] += offset
        if attack == -1:
            result[i] = span - result[i]
        if inverse:
            result[i] -= offset
    return result


def period_start(period):
    if type(period) is not int or period < 1:
        raise ValueError("invalid period")
    return 720 * min(period - 1, 4) + 300 * max(0, period - 5)


def clocks(provider, period, timestamp_ms, game, shot, *, pts=None, timebase=None):
    if provider not in OFFSETS:
        raise ValueError("provider")
    if timestamp_ms is not None and type(timestamp_ms) is not int:
        raise ValueError("timestamp")
    if provider == PULSE and any(
        x is not None and type(x) is not int for x in (game, shot)
    ):
        raise ValueError("expected integer milliseconds")
    if (pts is None) != (timebase is None):
        raise ValueError("partial PTS")
    if pts is not None and (type(pts) is not int or Fraction(timebase) <= 0):
        raise ValueError("PTS")
    flags = []
    factor = 1000 if provider == PULSE else 1
    g = None if game is None else scalar(game) / factor
    s = None if shot is None else scalar(shot) / factor
    if timestamp_ms is None:
        flags.append("missing_physical")
    if g is None:
        flags.append("missing_game_clock")
    if s is not None and not 0 <= s <= 24:
        flags.append("shot_range")
    elapsed = None
    if period is None:
        flags.append("missing_period")
    else:
        start = period_start(period)
        limit = 720 if period <= 4 else 300
        if g is not None:
            if 0 <= g <= limit:
                elapsed = start + limit - g
            else:
                flags.append("game_range")
    return dict(
        period=period,
        physical_s=None if timestamp_ms is None else timestamp_ms / 1000,
        remaining_s=g,
        shot_s=s,
        elapsed_s=elapsed,
        pts=pts,
        timebase=timebase,
        presentation_s=None if pts is None else float(pts * Fraction(timebase)),
        flags=flags,
    )


def native_clock(provider, c):
    if provider not in OFFSETS:
        raise ValueError("provider")

    def convert(x, ms):
        if x is None:
            return None
        return round(x * 1000) if ms else x

    return (
        c["period"],
        convert(c["physical_s"], True),
        convert(c["remaining_s"], provider == PULSE),
        convert(c["shot_s"], provider == PULSE),
    )


def canonical(provider, raw, *, game_id, revision, index, event=None, attack=None):
    """Index is a zero-based native stream ordinal, not a game-clock join key."""
    if (
        not isinstance(game_id, str)
        or len(game_id) != 10
        or not game_id.isdigit()
        or not revision
        or type(index) is not int
        or index < 0
    ):
        raise ValueError("frame identity")
    points = []
    flags = []
    phase = "period"
    if provider == SPORT:
        if len(raw) != 6:
            raise ValueError("moment")
        c = clocks(provider, *raw[:4])
        for team, pid, x, y, z in raw[5]:
            points.append(
                (
                    team,
                    pid,
                    "ball" if (team, pid) == (-1, -1) else "player",
                    [x, y, z],
                    None,
                )
            )
    elif provider == PULSE:
        if (
            raw["game_id"] != game_id
            or raw["units"] != "feet"
            or raw["schema_version"] != "nba-gamepulse-tracking/1.0"
        ):
            raise ValueError("schema or game mismatch")
        phase = raw["phase"]
        c = clocks(
            provider,
            raw["period"],
            raw["timestamp_ms"],
            raw["game_clock_ms"],
            raw["shot_clock_ms"],
        )
        for key in ("home_players", "away_players", "other_players"):
            for p in raw[key]:
                points.append(
                    (
                        p.get("team_id"),
                        p.get("player_id"),
                        key,
                        p.get("xyz"),
                        p.get("on_court"),
                    )
                )
        points.append((None, None, "ball", (raw["ball"] or {}).get("xyz"), None))
        if phase != "period":
            flags.append("outside_period")
        for k in ("clock_interpolated", "source_interpolated"):
            if raw.get("quality", {}).get(k):
                flags.append(k)
        if raw.get("source", {}).get("source_period") not in (None, c["period"]):
            flags.append("period_conflict")
    else:
        raise ValueError("provider")
    transformed = []
    for team, pid, role, point, on in points:
        xy = court(provider, point, attack=attack)
        missing = xy is None or None in xy[:2]
        outside = not missing and not (0 <= xy[0] <= 94 and 0 <= xy[1] <= 50)
        transformed.append(
            dict(
                team=team,
                id=pid,
                role=role,
                on_court=on,
                xyz=xy,
                missing=missing,
                outside=outside,
            )
        )
    return dict(
        key=[provider, game_id, revision, index],
        event=event,
        phase=phase,
        clock=c,
        points=transformed,
        attack=attack,
        flags=c["flags"] + flags,
    )


def inverse(frame):
    """Reconstruct native timing and ordered coordinate payload. Metadata stays in source."""
    p = frame["key"][0]
    return native_clock(p, frame["clock"]), [
        court(p, x["xyz"], inverse=True, attack=frame["attack"])
        for x in frame["points"]
    ]


def five_hz(frames):
    """First observed physical instant per half-open 200 ms bin, per game/revision.
    Materialize references only. Output becomes available at bin close on ordered streams.
    """
    bins = {}
    for f in frames:
        if f["flags"]:
            continue
        p, g, r, i = f["key"]
        period, t, _, _ = native_clock(p, f["clock"])
        key = (p, g, r, period, t // 200)
        bins[key] = min(bins.get(key, (t, i)), (t, i))
    return sorted((*k, *v) for k, v in bins.items())
