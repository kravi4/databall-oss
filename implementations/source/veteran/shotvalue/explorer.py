"""Export a local player and directional pair explorer with no remote assets."""

import json
import pandas as pd
from . import CACHE, PRIOR, OUT
from ..court.pairs import ROLES
from .profiles import EFFECT


def build():
    reference = (
        pd.read_csv(
            PRIOR / "statrapm/results/player_cards.csv",
            usecols=["display_name", "player_id", "season"],
        )
        .dropna()
        .sort_values("season")
    )
    names = (
        reference.drop_duplicates("player_id", keep="last")
        .set_index("player_id")
        .display_name.to_dict()
    )

    def name(i):
        return names.get(i, str(i))

    f = pd.read_parquet(CACHE / "profiles.parquet")
    f = f[f.snapshot.dt.month == 8].copy()
    f["display_name"] = f.player_id.map(name)
    f["style"] = f.role.map(dict(enumerate(ROLES)))
    f.to_csv(OUT / "cards.csv", index=False, float_format="%.7f")
    g = pd.read_csv(OUT / "attention.csv")
    g["display_name"] = g.player_id.map(name)
    g.to_csv(OUT / "measured_gravity.csv", index=False, float_format="%.7f")
    s = pd.read_parquet(CACHE / "directions.parquet")
    s = s[(s.after_min >= 6) & s.covered].sort_values("move_date")
    s = s.drop_duplicates(["arm", "season", "peer", "shooter"], keep="last")
    s = (
        s.sort_values("after_min", ascending=False)
        .groupby(["arm", "season", "peer"])
        .head(10)
    )
    pcols = [
        "expected_per_shot",
        "quality",
        "finishing",
        "creation",
        "shot_choice",
        "line_gain",
        "turnover_loss",
        "realization",
        "peer_early",
        "peer_other",
        "peer_repeat",
        "inferred_attention",
    ]
    cards = []
    for r in f[(f.attempts >= 100) & (f.involvements >= 100)].itertuples():
        cards.append(
            [
                int(r.player_id),
                r.season,
                int(r.arm == "strict"),
                r.display_name,
                r.style,
                int(r.attempts),
                int(r.involvements),
                *[round(float(getattr(r, col)), 4) for col in pcols],
            ]
        )
    zones = pd.read_csv(CACHE / "zones.csv")
    zones["display_name"] = zones.player_id.map(name)
    zones.to_csv(OUT / "gravity_zones.csv", index=False, float_format="%.7f")
    g = pd.concat([g.assign(zone="All distances"), zones], ignore_index=True)
    locations = [
        [
            int(z.player_id),
            int(z.arm == "strict"),
            z.display_name,
            int(z.n),
            round(z.attention * 100, 2),
            round(z.pull, 2),
            round(z.tight * 100, 2),
            z.zone,
        ]
        for z in g[g.n >= 3000].itertuples()
    ]
    pairs = [
        [
            int(z.peer),
            z.season,
            int(z.arm == "strict"),
            name(z.shooter),
            z.move_date.strftime("%Y-%m-%d"),
            round(z.after_min, 1),
            int(z.shared_early + z.shared_other + z.shared_repeat),
            *[round(getattr(z, c), 2) for c in EFFECT],
        ]
        for z in s.itertuples()
    ]
    template = (OUT.parent / "explorer.html").read_text()
    output = json.dumps(
        [cards, locations, pairs], allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    (OUT / "explore.html").write_text(template.replace("/*data*/", output))


if __name__ == "__main__":
    build()
