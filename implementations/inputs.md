# Use your own data

[Implementation index](INDEX.md) · [Runner](run.py) · [Example generators](examples.py) · [Checks](test_public.py)

Use one CSV with a header and no missing fields. The schemas below apply to the portable entry points. The archived pipelines use richer study-specific tables. These commands accept already authorized, prepared records. Keep inputs and outputs outside the checkout.

```bash
python implementations/examples.py shots > ../example-shots.csv
python implementations/run.py shots ../example-shots.csv > ../offsets.csv
```

Replace `shots` in both commands with any method below. Pass `-` to read standard input. CSV output goes to standard output. Keep the same units, ordering conventions and inclusion rule when comparing results.

## forecast · Chronological residual learning

[Original learner](source/veteran/skills_v2/learner.py) · [Study 001 model](source/veteran/skills_v5/model.py)

One row per forecast. Supply numeric `season,actual,base,x`, ISO timestamps `cutoff,label_at` and a binary `released` flag. Here 1 **excludes** the record from updates under the historical rule. Use 0 for an ordinary eligible example. Supply a baseline prediction and a feature available by cutoff. Timestamps without an offset are treated as UTC.

The demo uses one feature, minimum training count 3 and ridge regularization 0.1. Only prior seasons with labels available strictly before the earliest target-season cutoff can update predictions. Check `updated` and `latest_train_label`. Unsupported rows retain the baseline. Change the plan and feature list in a new experiment before applying it at scale.

## history · Study 038 paired rescoring

[Original comparison](source/warehouse/history_ab/bench.py)

Supply one row per common case with numeric `season,w,actual,control,candidate`. Both predictions must target the same outcome. Use positive weights and 2–15 distinct seasons. Exact sign enumeration doubles in size per additional season. Output includes weighted RMSEs, candidate minus control, relative gain, a season bootstrap interval, sign-flip probability and detectable effect. Relative gain is undefined for zero control loss.

## shots · Study 064 conversion offsets

[Original shot model](source/basketball_intelligence/bi19/shooting.py) · [Upstream shot design](source/basketball_intelligence/bi18/shots.py)

Each row is a training attempt with player key `j`, integer zone `z` from 0 to 6, binary `hit` and a strictly interior pre-shot make probability `prior`. Use a consistent zone definition. Supply only past shots. For an unseen attempt by a known player, add `global_offset` and its zone offset to the prior log odds, then apply the logistic function. These are regularized log-odds shifts. Testing them on the fitting rows overstates performance.

## collective · Study 069 teammate displacement

[Original game aggregation](source/basketball_intelligence/bi22/collective.py) · [Team accounting](source/basketball_intelligence/bi22/team.py)

One row per ordered pair and game. Group by `id` using a different ID for each team, season, competition and pairing. Provide `game_id,opp,mass` and nine **signed contrasts** in the following columns.

| Field | Meaning |
|---|---|
| total, shots, throws, losses | Team points, field-goal attempts, free-throw points and possession losses |
| src, rec, credited | Source points, recipient points and all attributed points |
| fta, fga | Recipient free-throw and field-goal attempts |

For each matched block with positive on/off exposure, use the same weight m for each arm. For a count X and arm exposure n, sum m × (X_on/n_on − X_off/n_off) across blocks within the game. Enter that signed sum, **before** multiplying by 100. Enter the sum of m once as mass. Exclude blocks without overlap. Use at least two unique games per ID. The CLI cannot verify the upstream matching design.

The runner divides each summed contrast by total mass and multiplies by 100. It reports game-clustered standard errors. Peers include the source. Others exclude both players and unattributed scoring. Check total = source + recipient + others + residual. A positive recipient rate with a nonpositive total sets `offset`. This describes redistribution and does not identify causation.

## tracking · Study 070 fixed-identity evaluation

[Original harness](source/foundation/sprint35/harness.py) · [Coordinate transforms](source/world_model/transforms.py)

Use a complete aligned span per `possession` with 40 consecutive `frame` values 0–39, ten distinct roster `slot` values 0–9 per frame, reference `x,y` and prediction `px,py` in feet on the same court axes. Choose slots 0 and 1 as the focal pair before evaluation. Keep identity fixed. The output checks whether every error stays within five feet for the pair and all ten players separately.

The CSV interface requires complete finite tracks. Record rejected or incomplete possessions separately to avoid silently changing the denominator. For partial forecasts, multiple spans or explicit exclusions, use the original harness's `ledger` function.
