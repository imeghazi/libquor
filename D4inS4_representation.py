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
    initial_point = np.array([2, 1, 4, 3])

    T_12_34 = np.array(
        [
            [0, 1, 0, 0],  # 1 goes to position 2
            [1, 0, 0, 0],  # 2 goes to position 1
            [0, 0, 0, 1],  # 3 goes to position 4
            [0, 0, 1, 0],  # 4 goes to position 3
        ]
    )

    T_23 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    permuthaedron_pattern_list_names = [
        ["T_12_34", "T_23", "T_12_34", "T_23", "T_12_34", "T_23", "T_12_34", "T_23"]
    ]

    matrix_names = {"T_23": T_23, "T_12_34": T_12_34}

    permuthaedron_pattern_list = [
        [matrix_names[name] for name in pattern]
        for pattern in permuthaedron_pattern_list_names
    ]
    permutations_list = generate_permutations_list(
        initial_point, permuthaedron_pattern_list[0]
    )

    return permutations_list


def S4_representation_Q2():
    initial_point = np.array([2, 1, 3, 4])
    T_12_34 = np.array(
        [
            [0, 1, 0, 0],  # 1 goes to position 2
            [1, 0, 0, 0],  # 2 goes to position 1
            [0, 0, 0, 1],  # 3 goes to position 4
            [0, 0, 1, 0],  # 4 goes to position 3
        ]
    )

    T_23 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    permuthaedron_pattern_list_names = [
        ["T_12_34", "T_23", "T_12_34", "T_23", "T_12_34", "T_23", "T_12_34", "T_23"]
    ]

    matrix_names = {"T_23": T_23, "T_12_34": T_12_34}

    permuthaedron_pattern_list = [
        [matrix_names[name] for name in pattern]
        for pattern in permuthaedron_pattern_list_names
    ]
    permutations_list = generate_permutations_list(
        initial_point, permuthaedron_pattern_list[0]
    )

    return permutations_list


def S4_representation_Q3():
    initial_point = np.array([4, 1, 2, 3])

    T_12_34 = np.array(
        [
            [0, 1, 0, 0],  # 1 goes to position 2
            [1, 0, 0, 0],  # 2 goes to position 1
            [0, 0, 0, 1],  # 3 goes to position 4
            [0, 0, 1, 0],  # 4 goes to position 3
        ]
    )

    T_23 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    permuthaedron_pattern_list_names = [
        ["T_12_34", "T_23", "T_12_34", "T_23", "T_12_34", "T_23", "T_12_34", "T_23"]
    ]

    matrix_names = {"T_23": T_23, "T_12_34": T_12_34}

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

    S4_full = S4_hamming_1_points + S4_hamming_2_points + S4_hamming_3_points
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

            if i < len(S4_full):
                file.write(f"{tuple(map(int, S4_full[i]))}\t")
            else:
                file.write("\t")
            file.write("\n")
