"""Build signed features for a scheduled fixture from paired released sides."""

import numpy as np
from .base import pd
from .strength import state


def materialize(sides, event):
    cutoff = pd.Timestamp(event["start"])
    if cutoff.tzinfo is None:
        raise ValueError("timezone")
    day = (cutoff.tz_convert("UTC") - pd.Timedelta(minutes=30)).floor("D")
    s = sides.copy()
    for k in ["closed", "ingested", "event_time"]:
        if any(pd.Timestamp(x).tzinfo is None for x in s[k]):
            raise ValueError("timezone")
        s[k] = pd.to_datetime(s[k], utc=True, format="mixed")
    if not ((s.event_time <= s.closed) & (s.closed <= s.ingested)).all():
        raise ValueError("source clocks")
    s = s[s.ingested < day].sort_values(["game_id", "team"]).reset_index(drop=True)
    if (
        len(s) == 0
        or not s.groupby("game_id").size().eq(2).all()
        or s.duplicated(["game_id", "team"]).any()
    ):
        raise ValueError("unpaired")
    if not (
        s.n.gt(0).all()
        and s.groupby("game_id").home.sum().eq(1).all()
        and s.arm.nunique() == 1
    ):
        raise ValueError("invalid sides")
    if event["event_id"] in s.game_id.values:
        raise ValueError("already played")
    teams = np.sort(s.team.unique())
    first, second = sorted([event["home"], event["away"]])
    if len(teams) != 30 or not set([first, second]).issubset(teams):
        raise ValueError("team support")
    delta = np.eye(30)[np.searchsorted(teams, s.team)]
    X = delta[1::2] - delta[::2]
    net = 100 * (s.rate.values[1::2] - s.rate.values[::2])
    y = net - 2.5 * (s.home.values[1::2].astype(float) * 2 - 1)
    w = 2 ** (-(day - s.closed.iloc[1::2]).dt.total_seconds().values / 86400 / 60)
    r = np.linalg.solve((X.T * w) @ X + 8 * np.eye(30), (X.T * w) @ y)
    home = 1 if second == event["home"] else -1
    features = {
        "home": home,
        "schedule": float(
            home * 2.5 + np.diff(r[np.searchsorted(teams, [first, second])])[0]
        ),
    }
    s["net"] = 100 * (2 * s.rate - s.groupby("game_id").rate.transform("sum"))
    for window in [10, 82]:
        features["net" + str(window)] = float(
            np.diff(
                [
                    s[s.team == i].sort_values("closed").net.tail(window).mean()
                    for i in [first, second]
                ]
            )[0]
        )
    # Zero information placeholder, closed after cutoff. Its score cannot affect the filter.
    mock = s.iloc[:2].copy()
    mock["team"] = [first, second]
    mock["home"] = mock.team == event["home"]
    mock["game_id"] = event["event_id"]
    mock["closed"] = day + pd.Timedelta(hours=40)
    mock["rate"] = 0
    z = state(pd.concat([s, mock], ignore_index=True))
    q = z[z.game_id == event["event_id"]].sort_values("team")
    features["ou"] = float(2.5 * home + np.diff(q.O + q.D)[0])
    return dict(
        features=features,
        event_time=s.event_time.max().isoformat(),
        latest=s.closed.max().isoformat(),
        ingested=s.ingested.max().isoformat(),
    )
