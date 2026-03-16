import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


def inverse_result(counts):
    return {k[::-1]: v for k, v in counts.items()}


# int -> bitfield
def bitfield(n):
    return [1 if digit == "1" else 0 for digit in bin(n)[2:]]


# ajouter des 0 pour que la liste soit de taille n
def complement(b, n):
    m = len(b)
    for i in range(abs(n - m)):
        b.append(0)


def find_max(counts):
    max = 0
    for k, v in counts.items():
        if v > max:
            max = v
            k_max = k
    return k_max


def dict_to_arr(result):
    names = ["bitstring", "occur"]
    formats = ["U64", "int"]
    dtype = dict(names=names, formats=formats)
    array = np.fromiter(result.items(), dtype=dtype, count=len(result))
    return array


def get_euclidean_distance(graph, source, dest):
    x1, y1 = graph.nodes[source]["coords"]
    x2, y2 = graph.nodes[dest]["coords"]

    return int(np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2))


def random_graph(number_of_nodes: int, min_coord: int, max_coord: int) -> np.ndarray:
    """Creates a random generated graph of number_of_nodes nodes with coords between min and max

    Args:
        number_of_nodes (int): _description_
        min_dist (int): _description_
        max_dist (int): _description_

    Returns:
        : The networkx object of the graph and the distance matrix
    """
    distance = np.zeros([number_of_nodes, number_of_nodes], dtype=int)
    G = nx.Graph()
    for i in range(number_of_nodes):
        G.add_node(i)

    for n in G.nodes:
        G.nodes[n]["coords"] = np.random.randint(low=min_coord, high=max_coord, size=2)
    for i in range(number_of_nodes):
        for j in range(i + 1, number_of_nodes):
            distance[i][j] = get_euclidean_distance(G, i, j)
            distance[j][i] = get_euclidean_distance(G, i, j)
            G.add_edge(i, j, weight=distance[i][j])

    return G, distance


def random_weighted_graph(
    n_city: int,
    time_windows,
    node_load,
    min_coord: int,
    max_coord: int,
    distance=None,
    cost=None,
) -> np.ndarray:
    """_summary_

    Args:
        n_city (int): _description_
        min_dist (int): _description_
        max_dist (int): _description_

    Returns:
        : _description_
    """
    n_city += 1
    # rng = np.random.default_rng()
    if distance is None:
        create_d = True
        distance = np.zeros([n_city, n_city], dtype=int)
    if cost is None:
        create_c = True
        cost = np.zeros([n_city, n_city], dtype=int)

    G = nx.Graph()
    for i in range(n_city):
        G.add_node(i)

    for n in range(len(G.nodes)):
        G.nodes[n]["coords"] = np.random.randint(low=min_coord, high=max_coord, size=2)
        if n != 0:
            G.nodes[n]["time_windows"] = time_windows[n - 1]
            G.nodes[n]["demand"] = node_load[n - 1]

    for i in range(n_city):
        for j in range(i + 1, n_city):
            if create_d:
                distance[i][j] = get_euclidean_distance(G, i, j)
                distance[j][i] = get_euclidean_distance(G, i, j)
            if create_c:
                cost[i][j] = distance[i][j]  # * rng.normal(1, 0.25)
                cost[j][i] = cost[i][j]
            G.add_edge(i, j, time=distance[i][j], cost=cost[i][j])

    return G, distance, cost


def draw_graph_tsp(G: nx.graph, filepath="./img/", i=0, soluce=None):
    """Draw graph of the problem with the solution found

    Args:
        G (nx.graph): _description_
        soluce (list): _description_
    """
    pos = {}
    for n in G.nodes:
        pos[n] = G.nodes[n]["coords"]

    nx.draw_networkx_nodes(G, pos, node_size=500)
    nx.draw_networkx_labels(G, pos, font_size=20, font_color="whitesmoke")
    for e in G.edges():
        G[e[0]][e[1]]["color"] = "black"
    if soluce is not None:
        for i in range(len(soluce) - 1):
            G[soluce[i]][soluce[i + 1]]["color"] = "red"
        G[soluce[len(soluce) - 1]][soluce[0]]["color"] = "red"

    edge_color_list = [G[e[0]][e[1]]["color"] for e in G.edges()]
    edges_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edges(G, pos, edge_color=edge_color_list, width=3)
    nx.draw_networkx_edge_labels(G, pos, edges_labels)

    plt.savefig(f"{filepath}graph-{i}.png")
    plt.clf()
    plt.close()
