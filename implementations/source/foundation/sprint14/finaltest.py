from score14 import *
import longfit

n = "follow"
q, g, x, j = prepare_case(n, 0)
policy = t.load(T / "route.pt")[False][0][groups]
q["primary"] = apply(q, g, groups, policy)
y = observed(x, j, 0)[0]
q["extended"] = longfit.expert(y, j)
a = 0.5 * (q["extended"] + q["local"])
b = 0.5 * a + 0.25 * shift(a, -1) + 0.25 * shift(a, 1)
q["noBall"] = clip(b)
q["candidate"] = clip(snap(b, y, j))
out = {}
rows = {}
for k in [
    "integrated",
    "smooth",
    "final",
    "primary",
    "fusion",
    "local",
    "extended",
    "noBall",
    "candidate",
]:
    rows[k] = score(q[k], x, j)
    out[k] = agg(rows[k][None])
out["ci"] = {k: paired(rows["candidate"], rows[k]) for k in ["final", "primary"]}
np.savez_compressed(T / "predfollow", **{k: q[k] for k in rows})
np.savez_compressed(T / "statsfollow", **rows)
z = y[:2].clone()
z[t.arange(2), :, j[:2]] = t.nan


def vis(k):
    a = z.clone()
    a[t.arange(2), :, j[:2]] = q[k][:2]
    return a


np.savez(T / "visfollow", x=x[:2], obs=z, old=vis("final"), new=vis("candidate"))
dump("follow", out)
print(out)
