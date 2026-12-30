import sys, os, time

sys.path.insert(0, "../sprint29")
from visual import *
import lens

R = lens.R


def extract(i):
    while not (R / f"t{i}.npz").exists():
        time.sleep(1)
    obs = []
    f = R / f"f{i}"
    with f.open("rb") as fp:
        lines = []
        shift = []
        prev = None
        for j in range(201):
            im = cv.imdecode(
                np.frombuffer(fp.read(int.from_bytes(fp.read(4), "little")), np.uint8),
                1,
            )
            l = white(im)
            lines.append(l)
            obs.append(lens.borders(l))
            speed = 0
            if j:
                pts = cv.goodFeaturesToTrack(prev, 28, 0.05, 16)
                if pts is not None:
                    end, ok, err = cv.calcOpticalFlowPyrLK(
                        prev, l, pts, None, winSize=(17, 17), maxLevel=1
                    )
                    valid = (ok[:, 0] > 0) & (err[:, 0] < 26)
                    if valid.sum() > 2:
                        speed = np.median((end - pts)[valid, 0, 0])
            shift.append(speed)
            prev = l
    np.save(R / f"lens{i}", lens.solve(np.stack(obs)))
    np.save(R / f"v{i}", np.c_[solve(np.stack(lines)), shift])


if __name__ == "__main__":
    with Pool(3) as pool:
        pool.map(extract, range(1200), chunksize=1)
