from assoc import *

if __name__ == "__main__":
    for n in ["val", "valB"]:
        x, j, h = read14(n)
        for l in (0, 1):
            p = T / f"case{n}{l}.pt"
            if not p.exists():
                continue
            print(n, l)
            for k, q in t.load(p).items():
                d = (q - at(x, j)).norm(dim=-1)
                print(
                    k,
                    round(d.square().mean().sqrt().item(), 2),
                    round((d.amax(1) <= 5).float().mean().item(), 3),
                )
