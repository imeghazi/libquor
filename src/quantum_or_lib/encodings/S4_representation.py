import numpy as np


def apply_permutation(point, permutation):
    return np.dot(permutation, point)


def generate_permutations_list(initial_point, matrix_sequence):
    permutations = []
    current_point = np.array(initial_point)

    for permutation_matrix in matrix_sequence:
        current_point = apply_permutation(current_point, permutation_matrix)
        if tuple(current_point) not in permutations:
            permutations.append(tuple(current_point))
        else:
            print("Duplicate found:", tuple(current_point), "at", len(permutations))
            break
    return permutations


def swap_neg1_to_0(permutations):
    return [tuple(0 if x == -1 else x for x in perm) for perm in permutations]


def C3_representation():
    # Define the initial point
    initial_point = np.array([-1, 1, -1])

    # Matrice de permutation pour (12)
    T_12 = np.array(
        [
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ]
    )

    # Matrice de permutation pour (23)

    T_23 = np.array(
        [
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, 1],
        ]
    )

    # Matrice de permutation pour (34)
    T_34 = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, -1],
        ]
    )

    matrix_names = {"T_12": T_12, "T_23": T_23, "T_34": T_34}

    permuthaedron_pattern_list_names = [
        ["T_23", "T_34", "T_12", "T_34", "T_23", "T_34", "T_12", "T_34"]
    ]

    permuthaedron_pattern_list = [
        [matrix_names[name] for name in pattern]
        for pattern in permuthaedron_pattern_list_names
    ]
    permutations_list = generate_permutations_list(
        initial_point, permuthaedron_pattern_list[0]
    )

    permutations_list_swapped = swap_neg1_to_0(permutations_list)

    full_list = (
        permutations_list_swapped
        + permutations_list_swapped[::-1]
        + permutations_list_swapped
    )
    return full_list


def S4_representation_Q1():
    initial_point = np.array([4, 3, 1, 2])

    # Define permutation matrices
    T_12 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    T_4123 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])

    T_3142 = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]])

    T_312 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])

    T_4132 = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    T_12_34 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])

    T_4312 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0]])

    T_4321 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]])

    permuthaedron_pattern_list_names = [
        [
            "T_4312",
            "T_12",
            "T_12_34",
            "T_12",
            "T_3142",
            "T_12",
            "T_12_34",
            "T_12",
            "T_4123",
            "T_12",
            "T_12_34",
            "T_12",
            "T_4321",
            "T_12",
            "T_12_34",
            "T_12",
            "T_312",
            "T_12",
            "T_12_34",
            "T_12",
            "T_4132",
            "T_12",
            "T_12_34",
            "T_12",
        ]
    ]

    matrix_names = {
        "T_12": T_12,
        "T_4123": T_4123,
        "T_3142": T_3142,
        "T_312": T_312,
        "T_12_34": T_12_34,
        "T_4312": T_4312,
        "T_4321": T_4321,
        "T_4132": T_4132,
    }

    permuthaedron_pattern_list = [
        [matrix_names[name] for name in pattern]
        for pattern in permuthaedron_pattern_list_names
    ]
    permutations_list = generate_permutations_list(
        initial_point, permuthaedron_pattern_list[0]
    )

    return permutations_list


def S4_representation_Q2():
    initial_point = np.array([2, 4, 1, 3])

    # Define permutation matrices
    T_12 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    T_4123 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])

    T_3142 = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]])

    T_3241 = np.array([[0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])

    T_4132 = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    T_12_34 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])

    T_34_12 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])

    T_3421 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
    permuthaedron_pattern_list_names = [
        [
            "T_3421",
            "T_12",
            "T_12_34",
            "T_12",
            "T_4132",
            "T_12",
            "T_12_34",
            "T_12",
            "T_3241",
            "T_12",
            "T_12_34",
            "T_12",
            "T_34_12",
            "T_12",
            "T_12_34",
            "T_12",
            "T_4123",
            "T_12",
            "T_12_34",
            "T_12",
            "T_3142",
            "T_12",
            "T_12_34",
            "T_12",
        ]
    ]

    matrix_names = {
        "T_12": T_12,
        "T_4123": T_4123,
        "T_3142": T_3142,
        "T_12_34": T_12_34,
        "T_34_12": T_34_12,
        "T_4132": T_4132,
        "T_3421": T_3421,
        "T_3241": T_3241,
    }

    #    permuthaedron_pattern_list_names = [3*['T_4123','T_23','T_12','T_23', 'T_34', 'T_23', 'T_34', 'T_23',]]

    permuthaedron_pattern_list = [
        [matrix_names[name] for name in pattern]
        for pattern in permuthaedron_pattern_list_names
    ]
    permutations_list = generate_permutations_list(
        initial_point, permuthaedron_pattern_list[0]
    )

    return permutations_list


def S4_representation_Q3():
    initial_point = np.array([3, 2, 4, 1])

    # Define permutation matrices
    T_123 = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])

    T_34_12 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])

    T_4123 = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])

    T_3142 = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]])

    T_4312 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0]])

    T_4321 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]])

    T_3421 = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]])

    T_3241 = np.array([[0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])

    permuthaedron_pattern_list_names = [
        [
            "T_4123",
            "T_123",
            "T_34_12",
            "T_123",
            "T_3142",
            "T_123",
            "T_34_12",
            "T_123",
            "T_3421",
            "T_123",
            "T_34_12",
            "T_123",
            "T_4321",
            "T_123",
            "T_34_12",
            "T_123",
            "T_3241",
            "T_123",
            "T_34_12",
            "T_123",
            "T_4312",
            "T_123",
            "T_34_12",
            "T_123",
        ]
    ]

    matrix_names = {
        "T_123": T_123,
        "T_34_12": T_34_12,
        "T_4123": T_4123,
        "T_3142": T_3142,
        "T_4312": T_4312,
        "T_4321": T_4321,
        "T_3421": T_3421,
        "T_3241": T_3241,
    }

    permuthaedron_pattern_list = [
        [matrix_names[name] for name in pattern]
        for pattern in permuthaedron_pattern_list_names
    ]
    permutations_list = generate_permutations_list(
        initial_point, permuthaedron_pattern_list[0]
    )

    return permutations_list


def C2_representation():
    qdit1 = np.array([1, 1])
    qdit2 = np.array([1, -1])
    qdit3 = np.array([-1, 1])

    sequence = 8 * [qdit1] + 8 * [qdit2] + 8 * [qdit3]
    sequence = swap_neg1_to_0(sequence)
    sequence = [tuple(map(int, point)) for point in sequence]
    return sequence


def write_points_to_file(filename):
    # Obtenir les points de chaque représentation
    C2_points = C2_representation()  # Qdit
    C3_points = C3_representation()  # Qbit (Q3,Q2,Q1)
    S4_hamming_1_points = S4_representation_Q1()
    S4_hamming_2_points = S4_representation_Q2()
    S4_hamming_3_points = S4_representation_Q3()

    # Vérifier que les points ne sont pas None
    if (
        C2_points is None
        or C3_points is None
        or S4_hamming_1_points is None
        or S4_hamming_2_points is None
        or S4_hamming_3_points is None
    ):
        raise ValueError("Une des représentations a retourné None")

    # Trouver la longueur maximale parmi les représentations pour aligner les points
    max_length = max(
        len(C2_points),
        len(C3_points),
        len(S4_hamming_1_points),
        len(S4_hamming_2_points),
        len(S4_hamming_3_points),
    )

    # Écrire les points dans un fichier texte
    with open(filename, "w") as file:
        for i in range(max_length):
            if i < len(C2_points):
                file.write(f"{tuple(map(int, C2_points[i]))}\t")
            else:
                file.write("\t")

            if i < len(C3_points):
                file.write(f"{tuple(map(int, C3_points[i]))}\t")
            else:
                file.write("\t")

            if i < len(S4_hamming_1_points):
                file.write(f"{tuple(map(int, S4_hamming_1_points[i]))}\t")
            else:
                file.write("\t")

            if i < len(S4_hamming_2_points):
                file.write(f"{tuple(map(int, S4_hamming_2_points[i]))}\t")
            else:
                file.write("\t")

            if i < len(S4_hamming_3_points):
                file.write(f"{tuple(map(int, S4_hamming_3_points[i]))}\t")
            else:
                file.write("\t")

            file.write("\n")
