import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import os
import math

import mylib.S4_representation as repre
import mylib.D4inS4_representation as repre_v2

import mylib.libgraph as libgraph
import mylib.libplot as libplot
import mylib.libclassic as mcl


names = ["index", "value"]
formats = ["U64", "float64"]
dt = dict(names=names, formats=formats)

################################################################
###################### LEHMER ENCODING #########################
################################################################


def get_lehmer_code(permu: np.array):
    """Encodage de Lehmer, pour chaque valeur, on décrémente toutes les valeurs supérieures à sa droite

    Args:
        permu (np.array): une permutation

    Returns:
        np.array: le code de lehmer associé
    """
    size = len(permu)
    code = permu.copy()
    for i in range(size):
        for j in range(i + 1, size):
            if code[j] > code[i]:
                code[j] -= 1
    return code


def lehmer_decode(code: np.array):
    """Transforme un code de lehmer en permutation

    Args:
        code (np.array): code de lehmer

    Returns:
        np.array: la permutation associée
    """
    size = len(code)
    taken = [False] * size
    permu = np.full(size, 0)
    for i in range(0, size):
        pos = 1
        j = 0
        while taken[j]:
            j += 1
        while pos != code[i] or taken[j]:
            if not taken[j]:
                pos += 1
            j += 1
        permu[i] = j
        taken[j] = True
    return permu


def lehmer_to_rank(code: np.array):
    """Donne le rang associé au code de Lehmer, code est la ième permutation dans l'ordre lexicographique
    Ce rang est obtenu en voyant le code comme un nombre en base factorielle

    Args:
        code (np.array): code de Lehmer associé à une permutation

    Returns:
        int: rang du code
    """
    rank = 0
    size = len(code)
    for i in range(size):
        code[i] -= 1
    r_code = code[::-1]
    for i in range(size):
        rank = rank + r_code[i] * math.factorial(i)
    return rank + 1


def rank_to_lehmer(rank: int, size: int):
    """Division

    Args:
        rank (int): entier associé au code de lehmer
        size (int): taille de la permutation

    Returns:
        list: code de lehmer
    """
    rank -= 1
    code = []
    for i in range(size - 1, -1, -1):
        j = 0
        fact = math.factorial(i)
        while rank >= fact:
            rank = rank - fact
            j += 1
        code.append(j)
    for i in range(size):
        code[i] += 1
    return code


def permu_to_rank_Lehmer(permu):
    return lehmer_to_rank(get_lehmer_code(permu))


def rank_to_permu_Lehmer(rank, size):
    return lehmer_decode(rank_to_lehmer(rank, size))


def test_lehmer_decode(n, k):
    i = 0
    ind = 0
    m = k
    permuted = np.zeros(n, dtype=int)
    elems = np.zeros(n, dtype=int)

    for i in range(n):
        elems[i] = i

    for i in range(n):
        ind = m % (n - i)
        m = int(m / (n - i))
        permuted[i] = elems[ind] + 1
        elems[ind] = elems[n - i - 1]

    return permuted


################################################################
##################### TROTTER ENCODING #########################
################################################################


def ESJT_algorithm(k, size):
    """Algorithme de Evan-Steinhaus–Johnson–Trotter
    Génère la permutation de rang k
    Chaque permutation est à une inversion des permutations voisines.

    Returns:
        list: la kème permutation
    """
    permu = np.full(size, [i + 1 for i in range(size)])
    direction = np.full(size, -1)
    direction[0] = 0
    j = 1
    while j < k:
        hasDirection = False
        for i in range(size):
            if direction[i] != 0:
                hasDirection = True

        if not hasDirection:
            break

        pos_max = 0
        max = 0
        for i in range(size):  # trouve le plus grand élément avec une direction != 0
            if permu[i] > max and direction[permu[i] - 1] != 0:
                pos_max = i
                max = permu[i]
        if direction[permu[pos_max] - 1] > 0:  # swap dans la direction donnée
            permu[pos_max], permu[pos_max + 1] = permu[pos_max + 1], permu[pos_max]
            pos_max += 1
            if pos_max == size - 1:
                direction[permu[pos_max] - 1] = 0
            elif permu[pos_max + 1] > permu[pos_max]:
                direction[permu[pos_max] - 1] = 0
        elif direction[permu[pos_max] - 1] < 0:
            permu[pos_max], permu[pos_max - 1] = permu[pos_max - 1], permu[pos_max]
            pos_max -= 1
            if pos_max == 0:
                direction[permu[pos_max] - 1] = 0
            elif permu[pos_max - 1] > permu[pos_max]:
                direction[permu[pos_max] - 1] = 0

        for i in range(size):
            if permu[i] > max:
                if i < pos_max:
                    direction[permu[i] - 1] = 1
                elif i > pos_max:
                    direction[permu[i] - 1] = -1
        j += 1
    return permu


def rank_to_permu_Trotter(rank: int, size: int) -> np.array:
    """Quadratic Evan-Steinhaus–Johnson–Trotter algorithm
    Get permutation from rank of Johnson-Trotter algorithm O(n²) instead of O(n!)

    Args:
        rank (int): rank of the permutation
        size (int): size of the permutation

    Returns:
        np.array: the permutation
    """
    dt = np.dtype([("pos", "int"), ("sens", "bool")])
    permu = np.zeros(size, dtype=int)
    pos = np.zeros(size, dtype=dt)

    # rank -= 1
    for i in range(size, 0, -1):
        q = rank // i
        pos[i - 1]["pos"] = rank - (q * i)
        pos[i - 1]["sens"] = q % 2 == 0
        rank = q

    for i in range(size - 1, -1, -1):
        if pos[i]["sens"]:
            real_pos = size - 1
            j = 0
            sens = -1
        else:
            real_pos = 0
            j = 0
            sens = 1
        while j != pos[i]["pos"] or permu[real_pos] != 0:
            if permu[real_pos] != 0:
                real_pos += sens
            else:
                real_pos += sens
                j += 1
        permu[real_pos] = i
    return permu


################################################################
#################### BIERWIRTH ENCODING ########################
################################################################


def bierwirth_encode(permu, n_process):
    """Transforme une permutation en vecteur de bierwirth (représentation par répétitions)

    Args:
        permu (list): une permutation
        n_process(int): nombre de machine par job
    """
    size = len(permu)
    code = []
    for i in range(size):
        code.append(math.ceil(permu[i] / n_process))
    return code


def bierwirth_to_rank(b_vector, n_process, jobs):
    """Donne l'entier associé à un vecteur de bierwirth

    Args:
        b_vector (list): vecteur de bierwirth
        n_process (int): nombre de machine
        jobs (int): nombre de tâches à réaliser

    Returns:
        int: entier associé au vecteur
    """
    size = n_process * jobs
    assert size == len(b_vector), "La taille du vecteur ne correspond pas aux variables"

    mem = [n_process] * jobs
    rank = 0

    for i in range(size - 1):
        s_previous_split = 0
        for j in range(1, b_vector[i]):
            item_left = size - i - 1
            tmp = 1
            if mem[j - 1] > 0:
                mem[j - 1] -= 1
                for k in range(jobs):
                    tmp *= math.comb(item_left, mem[k])
                    item_left -= mem[k]
                s_previous_split += tmp
                mem[j - 1] += 1
        mem[b_vector[i] - 1] -= 1
        rank += s_previous_split
    return rank + 1


def rank_to_bierwirth(rank, n_process, jobs):
    """Donne le vecteur de bierwirth associé à l'entier rank

    Args:
        rank (int): entier représentant le vecteur
        n_process (int): nombre de machine
        jobs (int): nombre de tâches à réaliser

    Returns:
        list: vecteur de bierwirth
    """
    size = n_process * jobs
    assert_v = 1
    for i in range(jobs):
        assert_v *= math.comb(size - (i * n_process), n_process)
    assert rank > 0 and rank <= assert_v, "Le rang ne correspond pas aux variables"

    mem = [n_process] * jobs
    b_vector = []
    item_left = size

    last_rank = 0
    for i in range(1, size + 1):
        for j in range(1, jobs + 1):
            if mem[j - 1] > 0:
                item_left = size - i
                # compte le nombre de rang si j prochaine valeur
                mem[j - 1] -= 1
                n_comb = 1
                for k in range(jobs):
                    n_comb *= math.comb(item_left, mem[k])
                    item_left -= mem[k]
                mem[j - 1] += 1

                if last_rank + n_comb >= rank:
                    break
                else:
                    last_rank += n_comb

        mem[j - 1] -= 1
        b_vector.append(j)

    return b_vector


##########################################################################


def gray_to_int(gray: str):
    binary = int(gray, 2)
    gray = int(gray, 2)
    while True:
        gray >>= 1
        if not gray:
            break
        binary ^= gray

    return binary


##############################################################################
def is_valid_permu(sol: str) -> bool:
    n = len(sol)
    occur = np.zeros(n)
    for i in range(len(sol)):
        if sol[i] >= n:
            return False
        occur[sol[i]] += 1

    for i in range(len(occur)):
        if occur[i] != 1:
            return False

    return True


def get_cost_from_soluce_TSP(
    G: nx.graph, soluce: list, mode="EUCL", matrix=None
) -> int:
    """_summary_

    Args:
        G (nx.graph): _description_
        soluce (list): _description_

    Returns:
        int: _description_
    """
    cost = 0

    if not is_valid_permu(soluce):
        return max(G.edges(data=True), key=lambda x: x["weight"]) * G.number_of_nodes()

    """if MODE == "EUCL":
        for i in range(len(soluce) - 1):
            cost += get_euclidean_distance(G, soluce[i], soluce[i + 1])
        cost += get_euclidean_distance(G, soluce[len(soluce) - 1], soluce[0])
    elif MODE == "MATRIX":"""

    for i in range(len(soluce) - 1):
        cost += G.get_edge_data(soluce[i], soluce[i + 1])["weight"]
    cost += G.get_edge_data(soluce[-1], soluce[0])["weight"]

    return int(cost)


def binary_to_path(G: nx.graph, s: str) -> np.array:
    """Transforms a binary string result to the corresponding path

    Args:
        soluce (list): _description_
        size (int): _description_

    Returns:
        list: _description_
    """
    nb_qubits = math.ceil(math.log2(G.number_of_nodes())) * G.number_of_nodes()
    chunck_size = nb_qubits // G.number_of_nodes()
    res = [int(s[i : i + chunck_size], 2) for i in range(0, nb_qubits, chunck_size)]
    return np.array(res)


def get_sol_thr_lehmer(G: nx.graph, s: str) -> np.array:
    """Decode binary solution to a path using Lehmer encoding

    Args:
        G (nx.graph): _description_
        s (str): binary

    Returns:
        np.array: a path
    """
    nb_soluce = math.factorial(G.number_of_nodes())
    sol = int(s, 2)
    sol = rank_to_permu_Lehmer((sol % nb_soluce), G.number_of_nodes())  # Trotter
    return sol


def get_sol_thr_trotter(G: nx.graph, s: str) -> np.array:
    """Decode binary solution to a path using Trotter encoding

    Args:
        G (nx.graph): _description_
        s (str): binary

    Returns:
        np.array: a path
    """
    nb_soluce = math.factorial(G.number_of_nodes())
    sol = int(s, 2)
    sol = rank_to_permu_Trotter((sol % nb_soluce), G.number_of_nodes())  # Trotter
    return sol


def get_sol_thr_graytrotter(G: nx.graph, s: str) -> np.array:
    """Decode binary solution to a path using Gray code then Trotter's encoding

    Args:
        G (nx.graph): _description_
        s (str): binary

    Returns:
        np.array: a path
    """
    nb_soluce = math.factorial(G.number_of_nodes())
    sol = gray_to_int(s)
    sol = rank_to_permu_Trotter((sol % nb_soluce), G.number_of_nodes())  # Trotter
    return sol


def get_sol_thr_lorenzo_v1(s: str) -> np.array:
    seq = []
    for i in range(len(s)):
        seq.append(int(s[i]))

    initial_point = [0, 0, 0]

    hamming_weight_tab = [0] * len(initial_point)

    for i in range(len(initial_point)):
        hamming_weight_tab[i] = seq[i] ^ initial_point[i]
    hamming_weight = sum(hamming_weight_tab)
    j = 0
    for i in range(len(hamming_weight_tab) - 1, -1, -1):
        if i == 2:
            if hamming_weight_tab[i]:
                if j % 2 == 0:
                    j = j + 1
                else:
                    j = j - 1
                hamming_weight -= 1
                if hamming_weight == 0:
                    return repre.S4_representation_Q1()[j]
        elif i == 1:
            if hamming_weight_tab[i]:
                j = 7 - j
                hamming_weight -= 1
                if hamming_weight == 0:
                    return repre.S4_representation_Q2()[j]
        elif i == 0:
            if hamming_weight_tab[i]:
                if j % 4 == 0:
                    j = j + 3
                elif j % 4 == 1:
                    j = j + 1
                elif j % 4 == 2:
                    j = j - 1
                elif j % 4 == 3:
                    j = j - 3
                hamming_weight -= 1
                if hamming_weight == 0:
                    return repre.S4_representation_Q3()[j]


def get_sol_thr_lorenzo(G, s: str) -> np.array:
    if s[:2] == "00":
        s = "11" + s[2:]
    dict = {
        "11000": [1, 2, 3, 4],
        "11001": [1, 3, 2, 4],
        "11101": [3, 1, 4, 2],
        "11100": [3, 4, 1, 2],
        "11110": [4, 3, 2, 1],
        "11111": [4, 2, 3, 1],
        "11011": [2, 4, 1, 3],
        "11010": [2, 1, 4, 3],
        "10010": [1, 2, 4, 3],
        "10011": [1, 4, 2, 3],
        "10111": [4, 1, 3, 2],
        "10110": [4, 3, 1, 2],
        "10100": [3, 4, 2, 1],
        "10101": [3, 2, 4, 1],
        "10001": [2, 3, 1, 4],
        "10000": [2, 1, 3, 4],
        "01000": [1, 4, 3, 2],
        "01001": [1, 3, 4, 2],
        "01101": [3, 1, 2, 4],
        "01100": [3, 2, 1, 4],
        "01110": [2, 3, 4, 1],
        "01111": [2, 4, 3, 1],
        "01011": [4, 2, 1, 3],
        "01010": [4, 1, 2, 3],
    }
    res = dict.get(s)
    if res is None:
        raise ValueError(f"State {s} doesn't exists")
    res = list(map(lambda x: x - 1, res))
    return res


def get_index_lorenzo(val) -> np.array:
    dict = {
        "11000": [1, 2, 3, 4],
        "11001": [1, 3, 2, 4],
        "11101": [3, 1, 4, 2],
        "11100": [3, 4, 1, 2],
        "11110": [4, 3, 2, 1],
        "11111": [4, 2, 3, 1],
        "11011": [2, 4, 1, 3],
        "11010": [2, 1, 4, 3],
        "10010": [1, 2, 4, 3],
        "10011": [1, 4, 2, 3],
        "10111": [4, 1, 3, 2],
        "10110": [4, 3, 1, 2],
        "10100": [3, 4, 2, 1],
        "10101": [3, 2, 4, 1],
        "10001": [2, 3, 1, 4],
        "10000": [2, 1, 3, 4],
        "01000": [1, 4, 3, 2],
        "01001": [1, 3, 4, 2],
        "01101": [3, 1, 2, 4],
        "01100": [3, 2, 1, 4],
        "01110": [2, 3, 4, 1],
        "01111": [2, 4, 3, 1],
        "01011": [4, 2, 1, 3],
        "01010": [4, 1, 2, 3],
    }
    val = list(dict.values())
    for i in range(len(val)):
        if val[i] == val:
            return i
    raise ValueError(f"State {val} doesn't exists")


##############################################################################


def encoding_analysis(number_of_cities, encodings):
    G, distance = libgraph.generate_graph(number_of_cities)
    print(distance)
    nb_soluce = math.factorial(G.number_of_nodes())

    landscape = np.zeros((len(encodings), nb_soluce), dtype=dt)
    moving_avg = np.zeros((len(encodings), nb_soluce))

    for k, (name_encoding, function) in enumerate(encodings):
        if name_encoding == "lorenzo":
            nb_qubits = 5

            def index_function(binary_string):
                get_index_lorenzo(binary_string)
        elif name_encoding == "gray_trotter":
            nb_qubits = math.ceil(math.log2(nb_soluce))

            def index_function(binary_string):
                return gray_to_int(binary_string)
        elif name_encoding == "lehmer":
            nb_qubits = math.ceil(math.log2(nb_soluce))

            def index_function(binary_string):
                return int(binary_string, 2)
        else:
            nb_qubits = 0
            raise ValueError(f"Encoding {name_encoding} not known")

        for i in range(nb_soluce):
            bin_string = list(str(bin(i))[2:])

            mcl.complement(bin_string, nb_qubits)
            bin_string = "".join(bin_string)
            # print(f"{i} - {bin_string} - {index_function(bin_string)}")
            landscape[k][index_function(bin_string) % nb_soluce]["index"] = bin_string
            landscape[k][index_function(bin_string) % nb_soluce]["value"] = (
                get_cost_from_soluce_TSP(G, function(G, bin_string))
            )

        moving_avg[k] = mcl.get_moving_average(landscape[k]["value"], 1)
    os.makedirs("../output/tsp/analysis")

    df = pd.DataFrame(
        {
            name_encoding: landscape[k]["value"]
            for k, (name_encoding, function) in enumerate(encodings)
        }
    )
    df.plot()
    plt.savefig("../output/tsp/analysis/landscape.png")

    df = pd.DataFrame(
        {
            name_encoding: moving_avg[k]
            for k, (name_encoding, function) in enumerate(encodings)
        }
    )
    print(df)
    df.plot()
    plt.savefig("../output/tsp/analysis/moving_avg.png")


"""
ENCODINGS = [
    ("lehmer", get_sol_thr_lehmer),
    ("gray_trotter", get_sol_thr_graytrotter),
    # ("lorenzo", get_sol_thr_lorenzo),
]
encoding_analysis(4, ENCODINGS)"""
