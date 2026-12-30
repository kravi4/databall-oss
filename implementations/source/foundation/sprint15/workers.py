# one CPU thread per independent fit
import train15, sys

train15.t.set_num_threads(1)
train15.seeds = [int(sys.argv[1])]
train15.fit()
