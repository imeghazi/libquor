import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from scipy.spatial.distance import cdist
import seaborn as sns


def random_color_generator(n: int):
    palette = sns.color_palette("Paired", n)
    return palette


"""

# Coordonnées approximatives de 16 villes françaises (latitude, longitude)
cities = {
    "Paris": (48.8566, 2.3522),
    "Lille": (50.6292, 3.0573),
    "Rouen": (49.441, 1.0935),
    "Strasbourg": (48.5734, 7.7521),
    "Rennes": (48.1173, -1.6778),
    "Nantes": (47.2186, -1.5536),
    "Orléans": (47.8735, 1.9173),
    "Dijon": (47.3228, 5.0374),
    "Bordeaux": (44.8378, -0.5792),
    "Clermont": (45.7859, 3.1153),
    "Lyon": (45.75, 4.85),
    "Toulouse": (43.6047, 1.4442),
    "Montpellier": (43.6117, 3.8777),
    "Marseille": (43.2965, 5.3698),
    "Ajaccio": (41.9347, 8.7009),
    "Tours": (47.3984, 0.6961),
}

france = [
    ("PARIS", (19, 39)),
    ("LILLE", (22, 50)),
    ("ROUEN", (13, 43)),
    ("STRASBOURG", (45, 38)),
    ("RENNES", (0, 35)),
    ("NANTES", (0, 30)),
    ("ORLEANS", (17, 34)),
    ("DIJON", (32, 30)),
    ("BORDEAUX", (5, 16)),
    ("CLERMONT-FERRAND", (23, 22)),
    ("LYON", (31, 21)),
    ("TOULOUSE", (14, 9)),
    ("MONTPELLIER", (26, 9)),
    ("MARSEILLE", (34, 7)),
    ("AJACCIO", (50, 0)),
    ("TOURS", (11, 31)),
]

sol = [0, 1, 7, 3, 9, 12, 13, 14, 10, 11, 8, 5, 4, 15, 2, 6]

G, distance = tsp_vqe.generate_graph(france)
demand = [0, 12, 5, 8, 4, 9, 8, 16, 5, 4, 6, 5, 7, 10, 15, 11]

print(distance)
set = mcl.split(sol, distance, demand, 17)


print(set)
# Extraire les noms et coordonnées
city_names = list(cities.keys())
coordinates = np.array(list(cities.values()))
print(coordinates)
# Calculer la matrice de distances entre toutes les villes
distances = cdist(coordinates, coordinates, "euclidean")

# Charger la carte de la France (shapefile des départements) à partir d'un fichier JSON local
# Remplacez ce chemin par le chemin d'accès à votre fichier local
file_path = "data/tsp/france/fr.json"
france = gpd.read_file(file_path)

# Visualisation du graphe
fig, ax = plt.subplots(figsize=(10, 8))

# Tracer la carte de la France
# france.plot(ax=ax, color="red")

colors = random_color_generator(len(set))
france.plot(ax=ax, color=colors[0], edgecolor="black", alpha=0.5)

# Ajouter les points des villes
ax.scatter(coordinates[:, 1], coordinates[:, 0], color=colors[3], marker="o", zorder=5)

# Afficher les villes avec leurs noms
for i, city in enumerate(city_names):
    ax.text(
        coordinates[i, 1] + 0.02,
        coordinates[i, 0] + 0.02,
        f"{city} - [{demand[i]}]",
        fontsize=9,
        zorder=10,
    )

# Relier les villes entre elles (pour visualiser les connexions possibles)
for j in range(len(set)):
    path = set[j]
    ax.plot(
        [coordinates[0, 1], coordinates[path[0], 1]],
        [coordinates[0, 0], coordinates[path[0], 0]],
        color=colors[j],
        linestyle="-",
        alpha=1,
        zorder=1,
    )
    for i in range(len(path) - 1):
        ax.plot(
            [coordinates[path[i], 1], coordinates[path[i + 1], 1]],
            [coordinates[path[i], 0], coordinates[path[i + 1], 0]],
            color=colors[j],
            linestyle="-",
            alpha=1,
            zorder=1,
        )
    ax.plot(
        [coordinates[path[-1], 1], coordinates[0, 1]],
        [coordinates[path[-1], 0], coordinates[0, 0]],
        color=colors[j],
        linestyle="solid",
        alpha=1,
        zorder=1,
    )

# Ajouter des labels et un titre
# ax.set_xlabel("Longitude")
# ax.set_ylabel("Latitude")
# ax.set_title("Graph of TSP Problem between 16 French Cities")

# Afficher la grille
ax.grid(False)
plt.axis("off")
plt.savefig("test.png")
# Affichage du graphique
plt.show()
"""


def plot_courbe(datas, x_value, x: str, y: str, path: str):
    colors = random_color_generator(len(datas))
    if len(datas) == 2:
        legend = ["Lehmer", "New Encoding"]
    else:
        legend = ["Binary", "Lehmer", "New Encoding"]
    fig1, ax1 = plt.subplots()
    for i in range(len(datas)):
        ax1.plot(
            x_value,
            datas[i],
            color=colors[i],
            label=legend[i],
        )

    ax1.set(xlabel=x, ylabel=y)
    ax1.legend(loc="upper right")
    plt.savefig(f"./output/tsp/{path}.png")
    plt.clf()
    plt.close()


def plot_bar(x_values, y_values, filename, xmin=None, xmax=None, ymin=None, ymax=None):
    fig, ax = plt.subplots()

    if xmin is not None:
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(xmin, xmax)

    ax.bar(x_values, y_values)
    ax.set(xlabel="cost", ylabel="frequence")

    plt.xticks(rotation=90)
    plt.savefig(f"./output/tsp/{filename}.png")
    plt.clf()
    plt.close()


def plot_landscape(x_values, y_values, filename, title):
    fig, ax = plt.subplots()

    ax.plot(x_values, y_values)
    plt.title(title)
    plt.savefig(f"./output/tsp/{filename}.png")
    plt.clf()
    plt.close()
