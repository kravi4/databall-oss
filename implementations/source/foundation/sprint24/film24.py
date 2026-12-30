import os, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import subprocess

paper = Path("../../papers/053-observability")


def font(size):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", size)


root = Path(os.environ["Z"])
case = np.load(root / "L.npz")
pred = np.load(root / "pred.npz")
rows = np.load(root / "rows.npz")


def paths(tag):
    return dict(paths=pred[tag][:, None])


delta = rows["u8"][1, :, 1] - rows["u4"][1, :, 1]
rot = np.flatnonzero(case["call"] == 3)
for name, ids, fig in [
    ("Extremes", [delta.argmax(), delta.argmin()], "forest"),
    ("Rotations", rot[:2], "diagnostic"),
]:
    truth = case["x"][ids]
    slots = case["ids"][ids, :2]

    def view(tag):
        v = truth.copy()
        for b, sel in enumerate(slots):
            v[b][:, sel] = np.nan if tag is None else paths(tag)["paths"][ids[b], 0]
        return v

    title = "Named pair  /  " + name
    z = dict(indices=ids, x=truth, obs=view(None), old=view("u4"), new=view("u8"))
    pipe = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x872",
            "-r",
            "10",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "faststart",
            "-r",
            "25",
            f"evidence/{name}.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    for n in range(2):
        obs = z["obs"][n]
        truth = z["x"][n]
        for t in range(80):
            im = Image.new("RGB", (1280, 872), "#091523")
            d = ImageDraw.Draw(im)

            def text(a, b, msg, s=19, c="white"):
                d.text((a, b), msg, font=font(s), fill=c)

            text(32, 16, "DATABALL   /   24     " + title.upper(), 25, "#57dbce")
            text(
                818,
                21,
                f"Episode  {z['indices'][n]:04d}      {(t+1)*.1:04.1f} s  /  8.0 s",
                20,
            )
            d.rectangle((32, 55, 1248, 58), "#28445a")
            d.rectangle((32, 55, 32 + 1216 * (t + 1) / 80, 58), "#57dbce")
            for panel, (label, track) in enumerate(
                [
                    ("Ground truth", truth),
                    ("Available observations", obs),
                    ("One fix every 2 seconds", z["old"][n]),
                    ("One fix per second", z["new"][n]),
                ]
            ):
                l = 38 + 640 * (panel % 2)
                top = 112 + 378 * (panel // 2)
                text(
                    l,
                    top - 36,
                    label
                    + (
                        "    /    FIX"
                        if panel >= 2 and (t + 1) % (20 if panel == 2 else 10) == 0
                        else ""
                    ),
                    21,
                )

                def xy(x, y):
                    return (l + x * 6, top + y * 6)

                line = "#42677c"
                d.rectangle([xy(0, 0), xy(94, 50)], "#132c40", line, 2)
                d.line([xy(47, 0), xy(47, 50)], line, 2)
                d.ellipse([xy(41, 19), xy(53, 31)], outline=line, width=2)
                for side in (0, 1):
                    a = 5.25 if not side else 88.75
                    d.rectangle(
                        [xy(side * 75, 17), xy(side * 75 + 19, 33)],
                        outline=line,
                        width=2,
                    )
                    d.ellipse(
                        [xy(a - 1, 24), xy(a + 1, 26)], outline="#db9248", width=2
                    )
                    d.arc(
                        [xy(a - 23.75, 1.25), xy(a + 23.75, 48.75)],
                        -68 + side * 180,
                        68 + side * 180,
                        line,
                        2,
                    )
                    for b in [3, 47]:
                        d.line([xy(side * 80, b), xy(side * 80 + 14, b)], line, 2)
                for j, (x, y) in enumerate(track[t]):
                    if not np.isfinite(x):
                        continue
                    a, b = xy(x, y)
                    col = ["#4be4d0", "#85acff", "#ffb142"][j // 5]
                    for u in range(max(1, t - 5), t + 1):
                        if np.isfinite(track[u - 1 : u + 1, j]).all():
                            d.line([xy(*q) for q in track[u - 1 : u + 1, j]], col, 2)
                    if panel > 1 and np.isnan(obs[t, j, 0]):
                        d.line([xy(*truth[t, j]), (a, b)], "#ff7586", 2)
                        d.ellipse(
                            (a - 12, b - 12, a + 12, b + 12), outline="#ff7586", width=2
                        )
                    r = 6 if j == 10 else 9
                    d.ellipse((a - r, b - r, a + r, b + r), col, "#091523")
                    if j < 10:
                        d.text(
                            (a, b),
                            str(j % 5 + 1),
                            font=font(12),
                            anchor="mm",
                            fill="#091523",
                        )
            for x, msg, c in [
                (38, "Offense", "#4be4d0"),
                (180, "Defense", "#85acff"),
                (325, "Ball", "#ffb142"),
                (430, "Ring = estimate     /     Line = error to truth", "#ff7586"),
            ]:
                text(x, 822, msg, 17, c)
            if n == 0 and t == 44:
                im.save(paper / (fig + ".pdf"), resolution=150)
                im.save(paper / "materials" / (name + ".png"))
            pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
