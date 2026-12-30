from lines import *


def marks(im):
    b = im[91:181:2, 191:368]
    # Free throw stripe separates warm parquet and dark paint
    g = b[:, :, 1].astype("f")
    blur = cv.blur(g, (5, 1))
    score = (
        g[:, 7:-7]
        + 0.35 * g[:, 6:-8]
        + 0.35 * g[:, 8:-6]
        - 1.3 * blur[:, 12:-2]
        - 0.4 * blur[:, 2:-12]
    )
    valid = (
        (blur[:, 2:-12] > 126)
        & (blur[:, 12:-2] > 72)
        & (blur[:, 12:-2] < 154)
        & (blur[:, 2:-12] - blur[:, 12:-2] > 27)
        & (g[:, 7:-7] > 158)
    )
    score[~valid] = 0
    ix = score.argmax(1)
    lane = np.where(score.max(1) > 80, ix + 198, np.nan)
    # test if the broadcast includes dark surround before accepting a sideline
    edge = np.stack([im[row, :5, 1], im[row, -5:, 1]])
    return np.r_[lane, (edge.min(2) < 70).ravel()]


def run(i):
    while not (R / f"t{i}.npz").exists():
        time.sleep(1)
    with (R / f"f{i}").open("rb") as f:
        data = [
            marks(
                cv.imdecode(
                    np.frombuffer(
                        f.read(int.from_bytes(f.read(4), "little")), np.uint8
                    ),
                    1,
                )
            )
            for _ in times
        ]
    np.save(R / f"key{i}", np.stack(data))


if __name__ == "__main__":
    with Pool(2) as pool:
        pool.map(run, range(1200), chunksize=1)
