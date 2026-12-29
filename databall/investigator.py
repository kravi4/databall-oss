"""A deterministic, offline analyst. Only typed local operations are allowed."""

import re
import numpy as np

from .analyst import compare
from .lineups import COLUMNS
from .metrics import Panel, shooting, mix
from .research import discover, rank, digest, POLICIES


def investigate(panel, source, target, metric="player"):
    if metric not in panel.names:
        raise ValueError("Metric unavailable for this schema")
    pair = panel.pair(source, target, 4, 30)
    if pair is None:
        raise ValueError("Need four matched games and 30 matched possessions per arm")
    index = pair.names.index(metric)
    mass = pair.mass
    weighted = pair.change * mass[:, None]
    point = pair.summary()
    game_draws = np.random.default_rng(2222)
    samples = []
    for _ in range(40):
        draw = game_draws.multinomial(len(mass), np.full(len(mass), 1 / len(mass)), 50)
        samples.append((draw @ weighted) / (draw @ mass)[:, None])
    low, high = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    off, on = np.average(pair.rates, axis=0, weights=mass)
    rates = {
        name: dict(
            off=float(off[i]),
            on=float(on[i]),
            change=float(point[i]),
            low=float(low[i]),
            high=float(high[i]),
        )
        for i, name in enumerate(pair.names)
    }
    # Recompute from possession rows independently of the game table.
    games, ix = np.unique(pair.keys[:, 0], return_inverse=True)
    ix = ix.ravel()
    w = mass[ix] / pair.counts[ix, pair.on.astype(int)]
    check = 100 * ((w * np.where(pair.on, 1, -1)) @ pair.events) / mass.sum()
    if not np.allclose(check, point, atol=1e-8):
        raise ArithmeticError("Possession evidence disagrees with reported rates")
    parent = compare(panel.data[COLUMNS], source, target)
    if any(
        abs(rates[k]["change"] - parent[k]["change"]) > 0.00006
        for k in ("team", "player")
    ):
        raise ArithmeticError("Matched scoring does not reproduce")
    contribution = weighted[:, index]
    loo = (contribution.sum() - contribution) / (mass.sum() - mass)
    contrary = int(np.argmin(contribution * np.sign(point[index])))
    game_rows = [
        dict(
            game=int(g),
            off=int(n[0]),
            on=int(n[1]),
            delta=float(val),
            without=float(drop),
        )
        for g, n, val, drop in zip(games, pair.counts, pair.change[:, index], loo)
    ]

    def witness(game):
        loc = pair.keys[:, 0] == game
        return [
            dict(possession=int(p), on=bool(a), value=float(b))
            for p, a, b in zip(pair.keys[loc, 1], pair.on[loc], pair.events[loc, index])
        ]

    # Probe a frequent co-player, selected by exposure only.
    lineup = panel.line[(panel.line == target).any(axis=1)]
    others, counts = np.unique(
        lineup[~np.isin(lineup, [target, source])], return_counts=True
    )
    peer = int(others[np.argmax(counts)])
    subset = panel.data[(panel.line == peer).any(axis=1)]
    adjusted = Panel(subset).pair(source, target, 4, 30)
    peer_change = float(adjusted.summary()[index]) if adjusted is not None else None
    change = point[index]
    story = [
        f"With {source} present, {metric} changed by {change:+.2f} per 100 matched possessions for the selected comparison.",
        f"Player {target} scoring changed by {rates['player']['change']:+.2f}, the rest of the offense by {rates['rest']['change']:+.2f}, and team scoring by {rates['team']['change']:+.2f}.",
        f"Game {games[contrary]} contributes least in the observed direction. Excluding it gives {loo[contrary]:+.2f}.",
    ]
    if low[index] <= 0 <= high[index]:
        story.append("The descriptive interval includes zero.")
    if np.any(loo * change < 0):
        story.append("Removing one game can reverse the sign.")
    if peer_change is None:
        story.append(f"Insufficient overlap with player {peer} also present.")
    else:
        story.append(
            f"Restricting to lineups with player {peer} gives {peer_change:+.2f}. This changes the sample."
        )
    result = dict(
        source=source,
        target=target,
        metric=metric,
        games=len(mass),
        mass=int(mass.sum()),
        effective_games=float(mass.sum() ** 2 / (mass @ mass)),
        rates=rates,
        game_evidence=game_rows,
        challenge_game=int(games[contrary]),
        possessions=witness(games[contrary]),
        peer=peer,
        peer_change=peer_change,
        narrative=story,
    )
    # Allocate each matched point exactly once to the actual scorer.
    matched = panel.data.set_index(["game", "possession"]).loc[
        list(map(tuple, pair.keys))
    ]
    signed = 100 * w * np.where(pair.on, 1, -1) / mass.sum()
    impact = (matched.pts * signed).groupby(matched.scorer).sum()
    breakdown = {str(int(pid)): float(delta) for pid, delta in impact.items() if pid}
    if not np.isclose(sum(breakdown.values()), rates["team"]["change"]):
        raise ArithmeticError("Scorer decomposition failed")
    result["points_by_scorer"] = breakdown
    others = {
        pid: x for pid, x in breakdown.items() if pid not in (str(source), str(target))
    }
    if others:
        loser = min(others, key=others.get)
        if others[loser] < 0:
            story.append(
                f"Among the remaining scorers, player {loser} had the largest decline ({others[loser]:+.2f}). This includes changes in time on court."
            )
    if panel.rich:
        a, b = [dict(zip(pair.names, x)) for x in (off, on)]
        result["shooting"] = {"off": shooting(a), "on": shooting(b), "mix": mix(a, b)}
        result["credits"] = [
            list(map(int, key))
            for key in pair.keys[pair.events[:, pair.names.index("direct")] > 0]
        ]
        story.append(
            f"{len(result['credits'])} made baskets by {target} directly credit {source}. Attempt rate changed by {rates['attempts']['change']:+.2f}."
        )
        story.append(
            f"Field points split into {rates['quality']['change']:+.2f} expected from volume and shot mix and {rates['finishing']['change']:+.2f} above expectation."
        )
    story.append(
        "Exploratory association. Selection, opponents and substitutions may explain it. These records cannot establish intent, gravity or a causal effect."
    )
    return result


def ask(frame, question):
    panel = Panel(frame)
    query = " ".join(question.lower().split())
    match = re.fullmatch(r"(?:compare )?(\d+) (?:to|->) (\d+)(?: ([a-z_]+))?", query)
    top = re.fullmatch(r"top ([a-z_]+)(?: ([a-z]+))?", query)
    try:
        if match:
            a, b, k = match.groups()
            report = investigate(panel, int(a), int(b), k or "player")
        elif top:
            k, policy = top.groups()
            policy = policy or "stability"
            if policy not in POLICIES:
                raise ValueError("Unknown policy")
            rows = discover(panel)
            order = rank(rows, policy)
            lead = next(
                (rows[i] for i in order if k == "all" or rows[i]["metric"] == k), None
            )
            if lead is None:
                raise ValueError(
                    "No supported positive lead for this channel and policy"
                )
            report = investigate(panel, lead["source"], lead["target"], lead["metric"])
            report["policy"] = policy
            report["narrative"].insert(
                0, "Selected on these games. Intervals do not correct for selection."
            )
        else:
            raise ValueError(
                "Use 'compare 1 to 2 dunk' or 'top all balanced'. Unsupported questions are declined."
            )
    except ValueError as err:
        return {"status": "abstain", "reason": str(err)}
    return {"status": "exploratory", "data_sha256": digest(frame), **report}


def markdown(report):
    if report["status"] == "abstain":
        return "# Abstained\n\n" + report["reason"]
    lines = [
        f"# Player {report['source']} → {report['target']} · {report['metric']}",
        f"{report['games']} matched games, {report['mass']} weighted possessions per arm.",
        *report["narrative"],
        "## Rates per 100",
        "| Metric | Off | On | Change | 95% game bootstrap |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {name} | {r['off']:.2f} | {r['on']:.2f} | {r['change']:+.2f} | [{r['low']:+.2f}, {r['high']:+.2f}] |"
            for name, r in report["rates"].items()
        ),
        "## Game evidence",
        "| Game | Off count | On count | Change | Without game |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {g['game']} | {g['off']} | {g['on']} | {g['delta']:+.2f} | {g['without']:+.2f} |"
            for g in report["game_evidence"]
        ),
        "Input SHA-256 · " + report["data_sha256"],
    ]
    return "\n\n".join(lines)
