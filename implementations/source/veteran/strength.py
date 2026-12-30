"""Schedule adjustment from completed games, plus a separate calendar sensitivity."""

import numpy as np
import pandas as pd

CONTEXT = ["venue", "b2b", "rest", "travel"]


def fit_strength(past):
    teams, idx = np.unique(
        past[["team_id", "opponent_id"]].to_numpy().ravel(), return_inverse=True
    )
    home, away = idx.reshape(-1, 2).T
    n = len(teams)
    design = np.zeros((len(past), n + 4))
    row = np.arange(len(past))
    design[row, home] = 1
    design[row, away] = -1
    design[:, n:] = past[CONTEXT]
    # Center team strengths at league average and shrink sparse context coefficients.
    beta = np.linalg.solve(
        design.T @ design + np.diag([8.0] * n + [200.0] * 4),
        design.T @ past.margin.to_numpy(),
    )
    return pd.Series(beta[:n], index=teams), beta[n:]


def schedule_effect(games, team, strength, context):
    home = games.team_id == team
    opp = games.opponent_id.where(home, games.team_id)
    venue = games[CONTEXT].to_numpy() @ context * np.where(home, 1.0, -1.0)
    return venue - opp.map(strength).fillna(0).to_numpy()


def schedule(sample, calendar):
    rows = []
    for (year, date, arm), group in sample.groupby(["season", "move_date", "arm"]):
        cutoff = group.cutoff.min()
        season = calendar[calendar.season == year].sort_values(["game_date", "game_id"])
        past = season[(season.game_date < date) & (season.available_at < cutoff)]
        if arm == "strict":
            past = past[past.trusted]
        strength, context = fit_strength(past)
        for r in group.itertuples():
            mask = (past.team_id == r.team_id) | (past.opponent_id == r.team_id)
            team_games = past[mask]
            raw = (
                np.where(team_games.team_id == r.team_id, 1.0, -1.0)
                @ team_games.margin.to_numpy()
                / (len(team_games) + 8.0)
            )
            recent = team_games.tail(25)
            # Same 25-calendar-game window as rolling_net. No strict backfill.
            recent = recent.tail(int(r.team_n))
            if len(recent) != r.team_n:
                raise ValueError("Calendar coverage mismatch")
            adjustment = schedule_effect(recent, r.team_id, strength, context).mean()
            # Only the diagnostic sees the eventual opponents, dates and venues.
            fixtures = season.loc[
                (season.game_date > date)
                & ((season.team_id == r.team_id) | (season.opponent_id == r.team_id)),
                ["team_id", "opponent_id", *CONTEXT],
            ].head(25)
            if len(fixtures) != 25:
                raise ValueError("Missing diagnostic fixtures")
            rows.append(
                dict(
                    move_date=date,
                    season=year,
                    arm=arm,
                    team_id=r.team_id,
                    schedule_at=past.available_at.max(),
                    history_games=len(past),
                    strength=strength[r.team_id],
                    raw_gap=raw - r.rolling_net,
                    past_edge=adjustment,
                    neutral_rating=r.rolling_net - adjustment,
                    strength_gap=strength[r.team_id] - r.rolling_net,
                    fixture_edge=schedule_effect(
                        fixtures, r.team_id, strength, context
                    ).mean(),
                    **dict(zip(CONTEXT, context)),
                )
            )
    return pd.DataFrame(rows)
