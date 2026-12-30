from scene import *
from PIL import Image
import subprocess

paper = Path("../../papers/066-selection-t")
z = np.load(R / "groups.npz")
truth = np.load(R / "T.npy", mmap_mode="r")
q = np.load(R / "panel.npz")
p = q["Full"]
old = q["BCDEF"]
target = np.take_along_axis(truth[:, 50:][:, grid], z["ids"][:, None, :, None], 2)
hits = lambda v: (((v - target) ** 2).sum(-1) <= 25).sum((1, 2))
gap = hits(p) - hits(old)


def label(im, text):
    cv.rectangle(im, (0, 0), (480, 25), (40, 29, 20), -1)
    cv.putText(im, text, (10, 17), 0, 0.48, (240, 250, 255), 1, cv.LINE_AA)
    return im


def panel(pos, s):
    im = np.full((288, 480, 3), (52, 40, 27), np.uint8)

    def pt(x):
        return tuple(np.rint((np.asarray(x) - [47, 0]) * [8, 5] + [52, 30]).astype(int))

    cv.rectangle(im, pt([47, 0]), pt([94, 50]), (120, 115, 108), 1)
    cv.rectangle(im, pt([75, 17]), pt([94, 33]), (120, 115, 108), 1)
    cv.ellipse(im, pt([88.75, 25]), (182, 114), 0, 98, 262, (106, 101, 94), 1)
    for j, (x, k) in enumerate(zip(pos, s)):
        c = (64, 202, 254) if j == 0 else (201, 235, 44)
        a, b = pt(x)
        cv.circle(im, (a, b), 10, c, -1, cv.LINE_AA)
        cv.putText(
            im, str(k % 5 + 1), (a - 5, b + 5), 0, 0.46, (20, 24, 28), 2, cv.LINE_AA
        )
    return im


for name, ids, page in [
    ("Contrast", [gap.argmax(), gap.argmin()], "forest"),
    ("LongGaps", np.flatnonzero(np.load(R / "strata.npz")["long"])[:2], "diagnostic"),
]:
    print(name, ids)
    pipe = subprocess.Popen(
        "ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 960x576 -r 5 -i - -c:v libx264 -pix_fmt yuv420p -r 25".split()
        + ["evidence/" + name + ".mp4"],
        stdin=subprocess.PIPE,
    )
    for i in ids:
        s = z["ids"][i, :2]
        for j, tick in enumerate(grid):
            pos = truth[i, tick + 50]
            im = cv.imdecode(np.frombuffer(render(pos, int(i), tick / 25), np.uint8), 1)
            frame = np.vstack(
                [
                    np.hstack(
                        [
                            label(
                                im,
                                f"T {i}   /   {tick/50:.2f} s   /   withheld illustration",
                            ),
                            label(panel(old[i, j], s), "Sprint 32 BCDEF"),
                        ]
                    ),
                    np.hstack(
                        [
                            label(panel(p[i, j], s), "Sprint 33   /   visual only"),
                            label(
                                panel(pos[s], s),
                                "Truth   /   " + ("Blue" if s[0] < 5 else "Red"),
                            ),
                        ]
                    ),
                ]
            )
            pipe.stdin.write(frame.tobytes())
            if j == 20 and i == ids[0]:
                img = Image.fromarray(frame[:, :, ::-1])
                img.save(paper / "materials" / (name + ".png"))
                img.save(paper / (page + ".pdf"), quality=96)
    pipe.stdin.close()
    assert pipe.wait() == 0
from PIL import ImageDraw, ImageFont

a = json.loads(Path("evidence/results.json").read_text())
keys = "BCDEF Direct Rank Selective Interior Boundary Full".split()
h = np.array([a[k]["first"] for k in keys]).T
im = Image.new("RGB", (1350, 790), "white")
draw = ImageDraw.Draw(im)


def txt(x, y, s, size=29, c="#163C50"):
    draw.text(
        (x, y),
        s,
        c,
        font=ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", size
        ),
    )


txt(35, 20, "When does each tracker first miss?", 41)
txt(
    35,
    84,
    "Simulator T   /   Share of 1,200 possessions first lost in each second",
    26,
)
for j, n in enumerate(a["BCDEF"]["first"]):
    x = 300 + j * 129
    txt(x, 155, f"{j}–{j+1} s", 26)
    txt(x, 193, "time bin", 22)
    for k, label in enumerate(keys):
        y = 240 + k * 65
        if not j:
            txt(36, y + 14, label)
        rate = h[j, k] / 1200
        r = min(rate * 5, 1)
        draw.rectangle(
            [x - 5, y, x + 118, y + 61],
            fill=tuple(
                np.rint(
                    np.array([237, 245, 245]) * (1 - r) + np.array([0, 95, 94]) * r
                ).astype(int)
            ),
        )
        txt(
            x + 4,
            y + 16,
            f"{rate:.1%}",
            26,
            "white" if r > 0.52 else "#163C50",
        )
im.save("evidence/heatmap.png")
im.save(paper / "diagnostic.pdf", quality=98)
