"""In-memory interfaces only. No provider files, network access or clearance claims."""

import sys, json, numpy as np
from pathlib import Path

sys.path.insert(0, "../..")
from world_model.transforms import SPORT, PULSE, canonical, five_hz, court


def normalize(kind, records, game, revision, direction, lineup):
    if direction not in (-1, 1) or len(set(lineup)) != 10:
        raise ValueError("scope")
    frames = [
        canonical(kind, row, game_id=game, revision=revision, index=i, attack=direction)
        for i, row in enumerate(records)
    ]
    bins = five_hz(frames)
    if (
        len(bins) != 40
        or len({k[3] for k in bins}) != 1
        or any(f["flags"] for f in frames)
    ):
        raise ValueError("clock or phase")
    x = []
    clocks = []
    for *_, ms, i in bins:
        pts = frames[i]["points"]
        if len(pts) != 11 or any(
            p["missing"] or p["outside"] or p["on_court"] is False for p in pts
        ):
            raise ValueError("quality")
        lookup = {
            (p["team"], p["id"]) if p["role"] != "ball" else "ball": p["xyz"][:2]
            for p in pts
        }
        if set(lookup) != set(lineup) | {"ball"}:
            raise ValueError("identity")
        x.append([lookup[v] for v in [*lineup, "ball"]])
        c = frames[i]["clock"]
        clocks.append([ms, c["remaining_s"], c["shot_s"]])
    clocks = np.array(clocks)
    if np.any(abs(np.diff(clocks[:, 0]) - 200) > 40) or np.any(
        abs(np.diff(clocks[:, 1]) + 0.2) > 0.06
    ):
        raise ValueError("drift")
    return np.asarray(x), clocks


def sportvu(rows, *args):
    return normalize(SPORT, rows, *args)


def gamepulse(rows, *args):
    return normalize(PULSE, rows, *args)


def observation(x, j):
    # always-visible ball is the camera anchor. Pair overlap mask uses observed players only.
    y = x.copy()
    y[:, j] = np.nan
    mask = abs(y[:, :10, 0] - y[:, 10:, 0]) > 21
    distance = np.linalg.norm(y[:, :10, None] - y[:, None, :10], axis=-1)
    occlusion = np.any((distance < 2) & np.triu(np.ones((10, 10), bool), 1), axis=2)
    y[:, :10][mask | occlusion] = np.nan
    return y


def bootstrap(rows):
    # (game, squared distance mean, continuity) per matched equal length window
    groups = {}
    for g, u, h in rows:
        groups.setdefault(g, []).append([u, h])
    if len(groups) < 2:
        raise ValueError("insufficient games")
    games = np.array([np.mean(v, 0) for v in groups.values()])
    rng = np.random.default_rng(720)
    samples = games[rng.integers(len(games), size=(10000, len(games)))].mean(1)
    samples[:, 0] = np.sqrt(samples[:, 0])
    return np.quantile(samples, [0.025, 0.975], axis=0).tolist()


def records(kind, game, direction):
    for i in range(200 if kind == SPORT else 40):
        ms = i * (40 if kind == SPORT else 200)
        pts = [
            court(
                kind,
                [float(20 + 5 * k + ms / 1000), float(8 + 3 * k), 0.0],
                inverse=True,
                attack=direction,
            )
            for k in range(11)
        ]
        if kind == SPORT:
            yield [
                1,
                ms,
                720 - ms / 1000,
                24 - ms / 1000,
                None,
                [[-1, -1, *pts[10]]] + [[k // 5, k, *pts[k]] for k in range(10)],
            ]
        else:
            players = [
                dict(team_id=k // 5, player_id=k, xyz=pts[k], on_court=True)
                for k in range(10)
            ]
            yield dict(
                game_id=game,
                units="feet",
                schema_version="nba-gamepulse-tracking/1.0",
                phase="period",
                period=1,
                timestamp_ms=ms,
                game_clock_ms=720000 - ms,
                shot_clock_ms=24000 - ms,
                home_players=players[:5],
                away_players=players[5:],
                other_players=[],
                ball={"xyz": pts[10]},
            )


if __name__ == "__main__":
    game = "9999999999"
    lineup = [(k // 5, k) for k in range(10)]
    for direction in [-1, 1]:
        args = (game, "fixture", direction, lineup)
        x, c = sportvu(records(SPORT, game, direction), *args)
        rows = list(records(PULSE, game, direction))
        z, d = gamepulse(rows, *args)
        assert np.allclose(x, z) and np.allclose(c, d)
        y = observation(x, 2)
        z[:, 2] = 333
        assert np.allclose(y, observation(z, 2), equal_nan=True)
        for field, val in [
            ("game_clock_ms", 1000),
            ("timestamp_ms", 0),
            ("game_id", "0000000000"),
        ]:
            bad = rows.copy()
            bad[10] = dict(rows[10], **{field: val})
            try:
                gamepulse(bad, *args)
            except ValueError:
                pass
            else:
                raise AssertionError(field)
    result = bootstrap([(1, 1, 1), (1, 1, 1), (2, 9, 0)])
    assert result == [[1.0, 0.0], [3.0, 1.0]]
    Path("evidence/providers.json").write_text(
        json.dumps(
            dict(
                syntheticOnly=True,
                realGames=0,
                directions=2,
                bins=40,
                bootstrapControl=result,
            )
        )
    )
    print(
        "Both synthetic interfaces, alignment, hidden perturbation, clock and game rejection and cluster bootstrap passed."
    )
