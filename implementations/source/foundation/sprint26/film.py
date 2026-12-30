from sim26 import *
from PIL import Image
import subprocess

paper = Path("../../papers/055-reacquisition")
z = np.load(D / "group.npz")
truth = np.load(D / "N.npy", mmap_mode="r")
p = np.load(D / "rate25-pred.npy")
old = np.load(D / "XXV-pred.npy")
v = np.load(D / "rows.npz")
gap = v["rate25"][:, 1] - v["XXV"][:, 1]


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
        "ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 960x576 -r 5 -i - -c:v libx264 -pix_fmt yuv420p -r 25".split()
        + ["evidence/" + name + ".mp4"],
        stdin=subprocess.PIPE,
    )
    for i in ids:
        s = z["ids"][i, :2]
        for j, tick in enumerate(grid):
            pos = truth[i, tick]
            im = cv.imdecode(np.frombuffer(render(pos, int(i), tick / 25), np.uint8), 1)
            frame = np.vstack(
                [
                    np.hstack(
                        [
                            label(
                                im,
                                f"N {i}   /   {tick/50:.2f} s   /   withheld illustration",
                            ),
                            label(panel(old[i, j], s), "Sprint 25   /   2 Hz"),
                        ]
                    ),
                    np.hstack(
                        [
                            label(panel(p[i, j], s), "Sprint 26   /   25 Hz"),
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
