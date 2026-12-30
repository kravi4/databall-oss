"""Exercise identity and prelude alignment in synthetic provider records only."""

from identity21 import *
from providers20 import SPORT, PULSE, records, sportvu, gamepulse


def align(prev, cur, roster, query, game, priorgame, end, start):
    if (
        game != priorgame
        or start - end != 200
        or len(set(roster)) != 10
        or sorted(roster) != sorted(query)
    ):
        raise ValueError("identity or continuity")
    return prev[-8:, [roster.index(pid) for pid in query] + [10]]


results = []
for provider, adapter in [(SPORT, sportvu), (PULSE, gamepulse)]:
    game = "9999999999"
    lineup = [(i // 5, i) for i in range(10)]
    prev = list(records(provider, game, 1))
    cur = list(records(provider, game, 1))
    for z in cur:
        if provider == SPORT:
            z[1] += 8000
            z[2] -= 8
            z[3] -= 8
            z[5].reverse()
            for pt in z[5]:
                pt[2] += 8
        else:
            z["timestamp_ms"] += 8000
            z["game_clock_ms"] -= 8000
            z["shot_clock_ms"] -= 8000
            z["home_players"].reverse()
            for pt in z["home_players"] + z["away_players"] + [z["ball"]]:
                pt["xyz"][0] += 8
    a, c = adapter(prev, game, "fixture", 1, lineup)
    b, d = adapter(cur, game, "fixture", 1, lineup)
    anchor = align(a, b, lineup, lineup, game, game, c[-1, 0], d[0, 0])
    assert np.allclose(anchor[-1] + [0.2, 0], b[0])
    for team, g, start in [
        (lineup, "a", 8000),
        (lineup, game, 8600),
        (lineup[:-1] + [lineup[0]], game, 8000),
    ]:
        try:
            align(a, b, team, lineup, game, g, 7800, start)
        except ValueError:
            pass
        else:
            raise AssertionError("scope")
    s = t.tensor([[0, 2]])
    y = t.tensor(b[None], dtype=t.float32)
    y[:, :, [0, 2]] = 0
    results.append(propose(y, s, t.tensor(anchor[None], dtype=t.float32))[0])
assert t.allclose(*results)
save("fixtures", dict(real=0, providers=[SPORT, PULSE], negativeChecks=6, matched=True))
