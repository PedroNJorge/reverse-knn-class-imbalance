import math

def euclidean(X, Y):
    # X and Y are numpy arrays
    result = math.sqrt((X - Y) ** 2)
    return result