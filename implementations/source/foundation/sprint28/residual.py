from prepare import *

z = np.load(O / "groups.npz")
T = np.load(O / "O.npy", mmap_mode="r")[:, 50:]
i = z["ids"]
e = np.linalg.norm(
    np.load(R / "complete.npy")
    - np.take_along_axis(T[:, grid], i[:, None, :, None], 2),
    axis=3,
)
a = []
for r in np.where(e.max((1, 2)) > 5)[0]:
    t, l = np.argwhere(e[r] > 5)[0]
    state = np.load(R / f"g{r}.npz")["state"][:, i[r, l]]
    seen = np.where(state == 2)[0]
    a.append(
        [
            int(r),
            int(t),
            int(l),
            int(state[0]),
            int(state[grid[t] // 2]),
            int(seen[0]) if len(seen) else -1,
            int(seen[-1]) if len(seen) else -1,
            float(e[r, t, l]),
        ]
    )
np.savetxt(
    R / "remaining.csv",
    a,
    delimiter=",",
    header="roster,index,slot,initial_state,prev_state,first_visible,last_visible,first_error",
)
v = np.array(a)
q = dict(
    initial_fail=int((v[:, 1] == 0).sum()),
    invisible_start=int((v[:, 3] != 2).sum()),
    unseen_initial_window=int(((v[:, 5] > 25) | (v[:, 5] < 0)).sum()),
    absent_previous=int((v[:, 4] != 2).sum()),
    never=int((v[:, 5] == -1).sum()),
)
print(q)
Path("evidence/residual.json").write_text(json.dumps(q))
