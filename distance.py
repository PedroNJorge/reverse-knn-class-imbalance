import math
import numpy as np


def euclidean(x, y):
    result = math.sqrt(np.sum((x - y) ** 2))
    return result


if __name__ == "__main__":
    test_x = np.array([1, 2])
    test_y = np.array([0, 0])

    print(euclidean(test_x, test_y))
