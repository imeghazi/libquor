import numpy as np

################################################################
####################### SPLIT PROCEDURE ########################
################################################################


def split(sol_tsp: list, distance: list, demand: list, cap: int) -> list:
    """_summary_

    Args:
        sol_tsp (list): _description_
        distance (list): _description_
        demand (list): _description_
        cap (int): _description_

    Returns:
        list: _description_
    """
    V = np.full(len(sol_tsp), 1000000)
    V[0] = 0
    P = np.full(len(sol_tsp), -1)
    firstround = False

    for i in range(1, len(sol_tsp)):
        j = i
        load = 0
        cost = 0
        while (j < len(sol_tsp) and load <= cap) or not firstround:
            previous_j = sol_tsp[j - 1]
            current_j = sol_tsp[j]

            load = load + demand[current_j]
            if i == j:
                cost = cost + distance[0][current_j] * 2
            else:
                cost = cost - distance[previous_j][0]
                cost = distance[previous_j][current_j] + distance[current_j][0]

            if load <= cap:
                if V[i - 1] + cost < V[j]:
                    V[j] = V[i - 1] + cost
                    P[j] = i - 1
                j = j + 1

            firstround = True

    return list(reversed(extract(sol_tsp, P)[:-1]))


def extract(sol_tsp: list, P: list) -> list:
    """_summary_

    Args:
        sol_tsp (list): _description_
        P (list): _description_

    Returns:
        list: _description_
    """
    trip = []
    trip.append([])

    t = 0
    j = len(sol_tsp) - 1
    i = P[j]

    while i != 0:
        i = P[j]
        for k in range(i + 1, j + 1):
            trip[t].append(sol_tsp[k])
        j = i
        t = t + 1
        trip.append([])

    return trip
