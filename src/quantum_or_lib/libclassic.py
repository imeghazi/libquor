from math import sin, cos, sqrt, atan2
import seaborn as sns
import numpy as np


def dict_to_arr(result):
    names = ["index", "occur"]
    formats = ["U64", "int"]
    dtype = dict(names=names, formats=formats)
    array = np.fromiter(result.items(), dtype=dtype, count=len(result))
    return array


def random_color_generator(n: int):
    palette = sns.color_palette("bright", n)
    return palette


def get_distance_from_lat_long(city1, city2):
    R = 6371.0

    lat1 = city1[0]
    lon1 = city1[1]

    lat2 = city2[0]
    lon2 = city2[1]

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    distance = R * c

    return distance


def get_cartesian_from_spheric(lat, lon):
    R = 6371.0
    x = R * cos(lat) * cos(lon)

    y = R * cos(lat) * sin(lon)

    return x, y


def complement(b, n):
    m = len(b)
    for i in range(abs(n - m)):
        b.insert(0, "0")


def get_moving_average(x, n):
    values = np.zeros(len(x))
    for i in range(len(x)):
        if i == 0:
            for j in range(i + 1, i + n + 1):
                values[i] += abs(x[i] - x[j])
            values[i] = values[i] / n
        elif i == len(x) - 1:
            for j in range(i - 1, i - n - 1, -1):
                values[i] += abs(x[i] - x[j])
            values[i] = values[i] / n
        else:
            for j in range(i + 1, i + n + 1):
                values[i] += abs(x[i] - x[j])
            for j in range(i - 1, i - n - 1, -1):
                values[i] += abs(x[i] - x[j])
            values[i] = values[i] / (2 * n)
    return values


################################################################
################################################################
################################################################


def inverse_result(counts):
    return {k[::-1]: v for k, v in counts.items()}


def find_max(counts):
    max = 0
    for k, v in counts.items():
        if v > max:
            max = v
            k_max = k
    return k_max
