from factor import *

if __name__ == "__main__":
    # These batches began loading before renderer correction finished.
    with mp.get_context("spawn").Pool(3, initializer=boot) as pool:
        pool.map(run, [0, 200, 300, 400, 500, 600, 100], chunksize=1)
