"""Synthetic validation runner. No provider loader or permission delegation."""

from providers20 import *
from route20 import controls, predict, t


def evaluate(windows):
    rows = []
    excluded = 0
    for game, x, j in windows:
        obs = observation(x, j)
        visible = np.delete(obs, j, axis=1)
        if not np.isfinite(visible).all():
            excluded += 1
            continue
        y = t.tensor(np.nan_to_num(obs)[None], dtype=t.float32)
        slot = t.tensor([j])
        p = predict(y, slot, *controls(y, slot))[0]["all"][0].numpy()
        d = np.linalg.norm(p - x[:, j], axis=-1)
        rows.append((game, float((d * d).mean()), float(d.max() <= 5)))
    return dict(
        included=len(rows), excluded=excluded, syntheticInterval=bootstrap(rows)
    )


if __name__ == "__main__":
    results = {}
    for kind, adapter in [(SPORT, sportvu), (PULSE, gamepulse)]:
        windows = []
        for n in range(3):
            game = str(9999999990 + n)
            x, _ = adapter(
                records(kind, game, 1),
                game,
                "fixture",
                1,
                [(i // 5, i) for i in range(10)],
            )
            if n < 2:
                x[:, 10, 0] = x[:, 5, 0]
                x[:, 0, 0] = x[:, 5, 0] - 19
                x[:, 0, 1] = x[:, 0, 1] + 3 + n
            windows.append((game, x, n))
        results[kind] = evaluate(windows)
        assert results[kind]["included"] == 2 and results[kind]["excluded"] == 1
    assert results[SPORT] == results[PULSE]
    print(results)
    Path("evidence/interface.json").write_text(json.dumps(results))
