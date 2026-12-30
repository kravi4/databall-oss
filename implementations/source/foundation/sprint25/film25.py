from vision25 import *
import subprocess
from PIL import Image

paper = Path("../../papers/054-fusion")
z = np.load(D / "M.npz")
o = np.load(D / "observations.npz")
p = np.load(D / "pred.npz")["full"]
w = np.load(D / "rows.npz")
gap = w["full"][:, 1] - w["sync"][:, 1]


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
    ("Rotations", np.where(z["call"] == 3)[0][:2], "diagnostic"),
]:
    print(name, ids)
    pipe = subprocess.Popen(
        "ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 960x576 -r 2 -i - -c:v libx264 -pix_fmt yuv420p -r 25".split()
        + ["evidence/" + name + ".mp4"],
        stdin=subprocess.PIPE,
    )
    for i in ids:
        s = z["ids"][i, :2]
        for j, raw in enumerate(list(records(D / f"m{i}.bin"))[2:]):
            t = 5 * j + 4
            im = image(raw)
            det = im.copy()
            for k, row in enumerate(o["raw"][i, j + 2]):
                if not np.isfinite(row[0]):
                    continue
                a, b = row[1:3].astype(int)
                post = o["post"][i, j + 2, k]
                id = post.argmax()
                c = (60, 239, 250) if id in s else (235, 255, 225)
                cv.rectangle(det, (a - 9, b - 36), (a + 9, b), c, 1)
                cv.putText(
                    det,
                    f"{id%5+1} {post.max():.2f}",
                    (a - 10, b + 12),
                    0,
                    0.35,
                    (30, 20, 17),
                    1,
                    cv.LINE_AA,
                )
            frame = np.vstack(
                [
                    np.hstack(
                        [
                            label(im, f"Synthetic M   /   {i}   /   {(t+1)/10:.1f} s"),
                            label(
                                det, "Detections   /   roster number and probability"
                            ),
                        ]
                    ),
                    np.hstack(
                        [
                            label(
                                panel(p[i, t], s),
                                "Offline estimate   /   "
                                + ("Blue" if s[0] < 5 else "Red"),
                            ),
                            label(
                                panel(z["x"][i, t, s], s),
                                "Ground truth   /   same names",
                            ),
                        ]
                    ),
                ]
            )
            pipe.stdin.write(frame.tobytes())
            if j == 8 and i == ids[0]:
                img = Image.fromarray(frame[:, :, ::-1])
                img.save(paper / "materials" / (name + ".png"))
                img.save(paper / (page + ".pdf"), quality=96)
    pipe.stdin.close()
    assert pipe.wait() == 0
