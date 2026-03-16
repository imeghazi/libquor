import numpy as np
import networkx as nx
import seaborn as sns
import matplotlib.pyplot as plt


def random_color_generator(n: int):
    palette = sns.color_palette("bright", n)
    return palette


def generate_graph(n_city, cities=None, min_coord=0, max_coord=50):
    """_summary_

    Args:
        n_city (int): _description_
        cities (list, optional): List of cities, [("Name", (x, y))], randomly generated if None
        is given. Defaults to None.

    Returns:
        _type_: _description_
    """
    distance = np.zeros((n_city, n_city), dtype=int)

    G = nx.Graph()

    for a in range(n_city):
        if cities is None:
            x, y = np.random.randint(low=min_coord, high=max_coord, size=2)
            name = str(a)
        else:
            (x, y) = cities[a][1]
            name = cities[a][0]
        G.add_node(a, name=name, coords=(x, y))

    for i in range(n_city):
        for j in range(i + 1, n_city):
            distance[i][j] = get_euclidean_distance(G, i, j)
            distance[j][i] = get_euclidean_distance(G, i, j)
            G.add_edge(i, j, weight=distance[i][j])

    return G, distance


def get_euclidean_distance(graph, source, dest):
    x1, y1 = graph.nodes[source]["coords"]
    x2, y2 = graph.nodes[dest]["coords"]

    return int(np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2))


def draw_graph(G: nx.graph, filepath, soluces=None):
    """Draw graph of the problem with the solution found

    Args:
        G (nx.graph): _description_
        soluce (list): _description_
    """
    pos = {}
    names = {}
    for node in G.nodes(data=True):
        names[node[0]] = node[1]["name"]
        pos[node[0]] = node[1]["coords"]
    nx.draw_networkx_nodes(G, pos, node_size=200)
    nx.draw_networkx_labels(G, pos, names, font_size=10, font_color="black")

    if soluces is not None:
        colors = random_color_generator(len(soluces))
        for i in range(len(soluces)):
            path_edges = [
                (soluces[i][j], soluces[i][j + 1]) for j in range(len(soluces[i]) - 1)
            ]
            path_edges.append((soluces[i][-1], soluces[i][0]))
            nx.draw_networkx_edges(
                G, pos, edgelist=path_edges, edge_color=colors[i], width=2
            )

    # edges_labels = nx.get_edge_attributes(G, "weight")
    # nx.draw_networkx_edge_labels(G, pos, edges_labels)
    f = plt.figure()
    f.set_figwidth(10)
    f.set_figheight(10)
    plt.savefig(f"{filepath}.png")
    plt.clf()
    plt.close()
