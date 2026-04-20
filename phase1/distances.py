import math
import numpy as np
import pandas as pd

def euclidean(x, y):
    result = math.sqrt(np.sum((x - y) ** 2))
    return result

def heom(row1, row2, numeric_idx=None, categorical_idx=None, ranges=None):
    if numeric_idx is None:
        numeric_idx = []
    if categorical_idx is None:
        categorical_idx = []
    if ranges is None:
        ranges = {}

    dist = 0.0
    for i in range(len(row1)):
        x = row1[i]
        y = row2[i]
        if pd.isna(x) or pd.isna(y):
            d = 1.0
        elif i in numeric_idx:
            d = abs(x - y) / ranges.get(i, 1.0)
        else:
            d = 0.0 if x == y else 1.0

        dist += d ** 2

    return np.sqrt(dist)