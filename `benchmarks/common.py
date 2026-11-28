import math
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGE / path) for path in ("code", "code/external/tools", "code/external")]

def weights(times,order):
    times=np.asarray(times,float);scale=times[0]-times[1]
    if scale<=0 or not np.all(np.diff(times)<0):raise ValueError('INVALID_ACTUAL_TIME_NODES')
    nodes=(times-times[0])/scale;V=np.array([nodes**k for k in range(len(times))]);r=np.zeros(len(times));r[order]=math.factorial(order)
    return np.linalg.solve(V,r)/scale**order
