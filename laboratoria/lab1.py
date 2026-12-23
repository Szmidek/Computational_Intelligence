
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dane"
RESULTS_DIR = BASE_DIR / "wyniki" / "laboratoria"


def load_distances(filename):
    df = pd.read_excel(DATA_DIR / filename, index_col=0)

    d = df.to_numpy(dtype=float)

    if d.shape[0] != d.shape[1]:
        raise ValueError(f"Macierz w {filename} nie jest kwadratowa")

    np.fill_diagonal(d, 0)

    if not np.isfinite(d).all():
        raise ValueError(f"Brakujące dane poza przekątną w {filename}")

    return d


def tour_length(tour, d):
    tour = np.asarray(tour, dtype=int) - 1
    return float(d[tour, np.roll(tour, -1)].sum())


def nearest_neighbor(d, start=1):
    n = len(d)

    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=int)

    current = start - 1

    tour[0] = current
    visited[current] = True

    for i in range(1, n):
        distances = np.where(visited, np.inf, d[current])

        current = np.argmin(distances)

        tour[i] = current
        visited[current] = True

    return tour + 1


files = {
    29: "Przykład_TSP_29.xlsx",
    48: "Dane_TSP_48.xlsx",
    76: "Dane_TSP_76.xlsx",
    127: "Dane_TSP_127.xlsx"
}

summary = []
all_results = []
best_routes = {}


for n, filename in files.items():

    d = load_distances(filename)

    if d.shape != (n, n):
        raise ValueError(f"Nieprawidłowy rozmiar macierzy w {filename}")

    starts = [1] if n == 29 else range(1, n + 1)

    lengths = []
    best_length = np.inf
    best_start = None
    best_tour = None

    start_time = perf_counter()

    for start in starts:

        tour = nearest_neighbor(d, start)
        length = tour_length(tour, d)

        lengths.append(length)

        all_results.append({
            "Instancja": n,
            "Miasto startowe": start,
            "Długość trasy": length
        })

        if length < best_length:
            best_length = length
            best_start = start
            best_tour = tour.copy()

    elapsed_time = perf_counter() - start_time

    summary.append({
        "Instancja": n,
        "Liczba uruchomień": len(lengths),
        "Min": np.min(lengths),
        "Średnia": np.mean(lengths),
        "Max": np.max(lengths),
        "Czas [s]": elapsed_time,
        "Najlepsze miasto startowe": best_start
    })

    best_routes[f"TSP_{n}"] = pd.Series(
        best_tour, dtype="Int64"
    )

    print(f"\n===== TSP {n} =====")
    print(f"Minimum: {np.min(lengths):.2f}")
    print(f"Średnia: {np.mean(lengths):.2f}")
    print(f"Maksimum: {np.max(lengths):.2f}")
    print(f"Czas: {elapsed_time:.6f} s")
    print(f"Najlepsze miasto startowe: {best_start}")

    closed_tour = np.append(best_tour, best_tour[0])

    print("Najlepsza trasa:")
    print(" -> ".join(map(str, closed_tour)))


summary_df = pd.DataFrame(summary)
all_results_df = pd.DataFrame(all_results)
best_routes_df = pd.DataFrame(best_routes)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
output_file = RESULTS_DIR / "Wyniki_NN.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

    summary_df.to_excel(
        writer,
        sheet_name="Podsumowanie",
        index=False
    )

    all_results_df.to_excel(
        writer,
        sheet_name="Wszystkie wyniki",
        index=False
    )

    best_routes_df.to_excel(
        writer,
        sheet_name="Najlepsze trasy",
        index=False
    )

print("\nWyniki zapisano w pliku:")
print(output_file)
