from stress import *
import cv2 as cv, subprocess, sys, os
from PIL import Image

sys.path.insert(0, "../sprint34")
os.environ.update(D27="../../var/foundation27", D34=str(R))
from scene import render

paper = Path("../../papers/070-ten")
ticks = get("groups")["grid"]
truth = np.load(R / "U.npy", mmap_mode="r")[0, ticks + 50]
u = get("u0")
ball = project(
    u["camBC"][:, ticks // 2],
    np.stack([get("p" + str(i))["a"][ticks // 2, 0, 14:16] for i in range(30)]),
)[0]


def title(im, text):
    cv.rectangle(im, (0, 0), (479, 28), (38, 29, 18), -1)
    cv.putText(im, text, (12, 19), 0, 0.53, (243, 247, 251), 1, cv.LINE_AA)
    return im


def draw(x, b, label):
    im = np.full((288, 480, 3), (52, 39, 25), np.uint8)

    def pos(q):
        return tuple(np.rint((np.asarray(q) - [47, 0]) * [8, 4.8] + [52, 37]).astype(int))

    for a, c in [([47, 0], [94, 50]), ([75, 17], [94, 33])]:
        cv.rectangle(im, pos(a), pos(c), (130, 125, 100))
    cv.ellipse(im, pos([88.75, 25]), (184, 110), 0, 82, 278, (125, 117, 100), 1)
    for i, p in enumerate(x):
        a, c = pos(p)
        cv.circle(
            im, (a, c), 10, [(225, 207, 80), (90, 156, 255)][i // 5], -1, cv.LINE_AA
        )
        cv.putText(im, str(i), (a - 5, c + 5), 0, 0.45, (30, 22, 15), 1, cv.LINE_AA)
    if np.isfinite(b).all():
        cv.circle(im, pos(b), 4, (255, 255, 255), -1)
    return title(im, label)


pipe = subprocess.Popen(
    "ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 960x576 -r 5 -i - -c:v libx264 -pix_fmt yuv420p -r 25 evidence/synthetic.mp4".split(),
    stdin=subprocess.PIPE,
)
for i, t in enumerate(ticks):
    frame = title(
        cv.imdecode(np.frombuffer(render(truth[i], 0, t / 25), np.uint8), 1),
        f"Synthetic U / 0    {t/50:.2f} s   withheld render",
    )
    panels = [frame, draw(truth[i, :10], truth[i, 10], "Reference   /   names 0-9")]
    for key in ["BCD", "Full"]:
        p = u[key][0, i]
        panels.append(
            draw(
                p,
                ball[i],
                f"{key}    /    maximum error {norm(p-truth[i,:10]).max():.2f} ft",
            )
        )
    im = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    pipe.stdin.write(im.tobytes())
    if i == 20:
        Image.fromarray(im[:, :, ::-1]).save(paper / "forest.pdf")
pipe.stdin.close()
assert pipe.wait() == 0
im = np.full((350, 1260, 3), 255, np.uint8)


def label(x, y, s):
    cv.putText(im, s, (x, y), 0, 0.75, (60, 42, 25), 2, cv.LINE_AA)


label(
    24,
    43,
    "First ten-player failure by second   /   counts across 1,200 synthetic windows",
)
for j, name in enumerate(["Sprint 33", "BCD", "Full"]):
    y = 110 + j * 76
    label(24, y + 40, name)
    for k, n in enumerate(json.load(open(E / "stress.json"))["first_bins"][j]):
        x = 184 + 118 * k
        if not j:
            label(x, 91, str(k) + "-" + str(k + 1) if k < 8 else "Pass")
        cv.rectangle(
            im,
            (x, y),
            (x + 110, y + 64),
            (
                (210, 240 - min(120, n // 2), 230 - min(130, n // 2))
                if k < 8
                else (180, 225, 164)
            ),
            -1,
        )
        label(x + 24, y + 40, str(n))
cv.imwrite("evidence/failure.png", im)
Image.fromarray(im[:, :, ::-1]).save(paper / "diagnostic.pdf")
