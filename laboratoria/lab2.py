
from pathlib import Path
from time import perf_counter
from collections import deque
from functools import lru_cache
from itertools import combinations
import argparse
import math
import random

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dane"
RESULTS_DIR = BASE_DIR / "wyniki" / "laboratoria"

FILES = {
    29: "Przykład_TSP_29.xlsx",
    48: "Dane_TSP_48.xlsx",
    76: "Dane_TSP_76.xlsx",
    127: "Dane_TSP_127.xlsx"
}

MOVES = ("swap", "insert", "invert")
EPS = 1e-8


def load_distances(filename):
    df = pd.read_excel(DATA_DIR / filename, index_col=0)
    d = df.to_numpy(dtype=float, copy=True)

    if d.shape[0] != d.shape[1]:
        raise ValueError(f"Macierz nie jest kwadratowa: {filename}")

    expected = list(range(1, len(d) + 1))

    if list(df.index) != expected or list(df.columns) != expected:
        raise ValueError(f"Niepoprawna numeracja miast: {filename}")

    np.fill_diagonal(d, 0)

    if not np.isfinite(d).all():
        raise ValueError(f"Brak danych poza przekątną: {filename}")

    return d


def tour_length(tour, d):
    t = np.asarray(tour, dtype=int) - 1
    return float(d[t, np.roll(t, -1)].sum())


def swap(s, i, j):
    t = list(s)
    t[i], t[j] = t[j], t[i]
    return t


def insert(s, i, j):
    t = list(s)
    city = t.pop(i)
    t.insert(j, city)
    return t


def invert(s, i, j):
    t = list(s)
    i, j = sorted((i, j))
    t[i:j + 1] = reversed(t[i:j + 1])
    return t


OPERATORS = {
    "swap": swap,
    "insert": insert,
    "invert": invert
}


@lru_cache(maxsize=None)
def move_pairs(n, move, fixed_first=False):
    positions = range(1 if fixed_first else 0, n)

    if move == "insert":
        pairs = [
            (i, j)
            for i in positions
            for j in positions
            if i != j
        ]

    elif move in ("swap", "invert"):
        pairs = list(combinations(positions, 2))

        if fixed_first and move == "invert":
            pairs = [
                p for p in pairs
                if p != (1, n - 1)
            ]

    else:
        raise ValueError(f"Nieznany ruch: {move}")

    return tuple(pairs)


def neighborhood(s, move, fixed_first=False):
    for i, j in move_pairs(len(s), move, fixed_first):
        yield (i, j), OPERATORS[move](s, i, j)


def random_tour(n, rng):
    return rng.sample(range(1, n + 1), n)


def _cost(s, d):
    t = np.asarray(s, dtype=int)
    return float(d[t, np.roll(t, -1)].sum())


def _delta(s, d, move, i, j, symmetric):
    n = len(s)

    if move == "invert" and not symmetric:
        t = invert(s, i, j)

        return sum(
            d[t[k]][t[(k + 1) % n]]
            - d[s[k]][s[(k + 1) % n]]
            for k in range(n)
        )

    if move == "invert":

        if i == 0 and j == n - 1:
            return 0.0

        a = s[(i - 1) % n]
        b = s[i]
        c = s[j]
        e = s[(j + 1) % n]

        return (
            d[a][c] + d[b][e]
            - d[a][b] - d[c][e]
        )

    if move == "insert":

        if (i == 0 and j == n - 1) or (j == 0 and i == n - 1):
            return 0.0

        a = s[(i - 1) % n]
        x = s[i]
        b = s[(i + 1) % n]

        if i < j:
            p, q = s[j], s[(j + 1) % n]
        else:
            p, q = s[(j - 1) % n], s[j]

        return (
            d[a][b] + d[p][x] + d[x][q]
            - d[a][x] - d[x][b] - d[p][q]
        )

    def city(k):
        return s[j] if k == i else s[i] if k == j else s[k]

    return sum(
        d[city(k)][city((k + 1) % n)]
        - d[s[k]][s[(k + 1) % n]]
        for k in {(i - 1) % n, i, (j - 1) % n, j}
    )


def _deltas(s, d, move, pairs, symmetric):

    if not len(pairs):
        return np.empty(0)

    t = np.asarray(s, dtype=int)
    n = len(t)

    i = pairs[:, 0]
    j = pairs[:, 1]

    if move == "invert" and symmetric:

        a = t[(i - 1) % n]
        b = t[i]
        c = t[j]
        e = t[(j + 1) % n]

        out = d[a, c] + d[b, e] - d[a, b] - d[c, e]
        out[(i == 0) & (j == n - 1)] = 0

        return out

    if move == "invert":

        old = _cost(s, d)

        return np.array([
            _cost(invert(s, int(a), int(b)), d) - old
            for a, b in pairs
        ])

    if move == "insert":

        a = t[(i - 1) % n]
        x = t[i]
        b = t[(i + 1) % n]

        p = t[np.where(i < j, j, (j - 1) % n)]
        q = t[np.where(i < j, (j + 1) % n, j)]

        out = (
            d[a, b] + d[p, x] + d[x, q]
            - d[a, x] - d[x, b] - d[p, q]
        )

        out[
            ((i == 0) & (j == n - 1))
            | ((j == 0) & (i == n - 1))
        ] = 0

        return out

    ks = [(i - 1) % n, i, (j - 1) % n, j]
    out = np.zeros(len(i))

    def city(k):
        return t[np.where(k == i, j, np.where(k == j, i, k))]

    for idx, k in enumerate(ks):

        nxt = (k + 1) % n
        valid = np.ones(len(i), dtype=bool)

        for prev in ks[:idx]:
            valid &= k != prev

        out += np.where(
            valid,
            d[city(k), city(nxt)] - d[t[k], t[nxt]],
            0
        )

    return out


def _hc(s, d, move, fixed_first=False):

    pairs = move_pairs(len(s), move, fixed_first)
    symmetric = np.array_equal(d, d.T)
    dd = d.tolist()

    evaluations = 0
    steps = 0

    while True:

        for i, j in pairs:

            delta = _delta(s, dd, move, i, j, symmetric)
            evaluations += 1

            if delta < -EPS:

                s = OPERATORS[move](s, i, j)
                steps += 1
                break

        else:
            return s, evaluations, steps


def hc(s, d, move="invert", fixed_first=False):

    t, evaluations, _ = _hc(
        [int(x) - 1 for x in s],
        d,
        move,
        fixed_first
    )

    return [x + 1 for x in t], evaluations


def ihc(d, k, move="invert", seed=1):

    rng = random.Random(seed)

    best = None
    best_length = math.inf
    evaluations = 0

    for _ in range(k):

        s = random_tour(len(d), rng)

        t, count = hc(s, d, move)

        length = tour_length(t, d)
        evaluations += count

        if length < best_length:

            best = t
            best_length = length

    return best, evaluations


def initial_temperature(d, move="invert", seed=1, samples=100):

    rng = random.Random(seed)
    pairs = move_pairs(len(d), move)

    losses = []

    for _ in range(samples):

        s = random_tour(len(d), rng)
        i, j = rng.choice(pairs)

        delta = (
            tour_length(OPERATORS[move](s, i, j), d)
            - tour_length(s, d)
        )

        if delta > EPS:
            losses.append(delta)

    if losses:
        return -float(np.mean(losses)) / math.log(0.8)

    return 1.0


def sa(
    s,
    d,
    T0,
    alpha=0.99,
    L=200,
    Tmin=0.001,
    move="invert",
    seed=1
):

    if not (0 < alpha < 1 and T0 > 0 and Tmin > 0 and L > 0):
        raise ValueError("Niepoprawne parametry SA")

    rng = random.Random(seed)

    s = [int(x) - 1 for x in s]

    best = s.copy()
    current_length = best_length = _cost(s, d)

    pairs = move_pairs(len(s), move)
    symmetric = np.array_equal(d, d.T)

    dd = d.tolist()

    T = T0
    evaluations = 0

    while T > Tmin:

        for _ in range(L):

            i, j = rng.choice(pairs)

            delta = _delta(
                s, dd, move, i, j, symmetric
            )

            evaluations += 1

            if delta <= 0 or rng.random() < math.exp(-delta / T):

                s = OPERATORS[move](s, i, j)
                current_length += delta

                if current_length < best_length - EPS:

                    current_length = _cost(s, d)

                    if current_length < best_length - EPS:

                        best = s.copy()
                        best_length = current_length

        current_length = _cost(s, d)

        T *= alpha

    return [x + 1 for x in best], evaluations


def tabu_search(
    s,
    d,
    iterations=200,
    tabu_length=10,
    move="invert",
    sample_size=None,
    seed=1
):

    rng = random.Random(seed)

    s = [int(x) - 1 for x in s]

    best = s.copy()
    current_length = best_length = _cost(s, d)

    tabu = deque(maxlen=tabu_length)

    pairs = np.asarray(
        move_pairs(len(s), move),
        dtype=int
    ).reshape(-1, 2)

    symmetric = np.array_equal(d, d.T)

    evaluations = 0

    for _ in range(iterations):

        candidates = pairs

        if sample_size is not None and sample_size < len(pairs):

            candidates = pairs[
                rng.sample(range(len(pairs)), sample_size)
            ]

        values = current_length + _deltas(
            s, d, move, candidates, symmetric
        )

        evaluations += len(candidates)

        allowed = np.ones(len(candidates), dtype=bool)

        for a, b in tabu:

            blocked = (
                (candidates[:, 0] == a)
                & (candidates[:, 1] == b)
            )

            if move == "insert":

                blocked |= (
                    (candidates[:, 0] == b)
                    & (candidates[:, 1] == a)
                )

            allowed &= ~blocked

        allowed |= values < best_length - EPS

        if not allowed.any():
            continue

        idx = int(
            np.argmin(
                np.where(allowed, values, np.inf)
            )
        )

        i, j = map(int, candidates[idx])

        s = OPERATORS[move](s, i, j)

        current_length = _cost(s, d)

        tabu.append((min(i, j), max(i, j)))

        if current_length < best_length - EPS:

            best = s.copy()
            best_length = current_length

    return [x + 1 for x in best], evaluations


def b0_example():

    d = np.array([
        [0, 107, 241, 190, 124],
        [107, 0, 148, 137, 88],
        [241, 148, 0, 374, 171],
        [190, 137, 374, 0, 202],
        [124, 88, 171, 202, 0]
    ], dtype=float)

    s = [1, 2, 5, 3, 4]

    history = [(s, tour_length(s, d), None)]

    while True:

        for (i, j), t in neighborhood(
            s, "invert", fixed_first=True
        ):

            if tour_length(t, d) < tour_length(s, d) - EPS:

                s = t

                history.append((
                    s,
                    tour_length(s, d),
                    (i + 1, j + 1)
                ))

                break

        else:
            break

    assert hc(
        [1, 2, 5, 3, 4], d, "invert", True
    )[0] == s

    return history


def experiments(stage, repeats):

    details = []
    summaries = []
    routes = {}
    best_by_algorithm = {}

    nn_min = {}

    if (RESULTS_DIR / "Wyniki_NN.xlsx").exists():

        nn = pd.read_excel(
            RESULTS_DIR / "Wyniki_NN.xlsx",
            sheet_name="Podsumowanie"
        )

        nn_min = dict(zip(nn["Instancja"], nn["Min"]))

    def run_config(
        n, d, section, alg, move,
        param, value, settings, reps
    ):

        label = f"{section}_{n}_{alg}_{move}_{param}_{value}"

        lengths = []
        times = []
        counts = []

        best = None
        best_len = math.inf

        for seed in range(1, reps + 1):

            s = random_tour(n, random.Random(seed))

            start = perf_counter()

            if alg == "HC":

                tour, count = hc(s, d, move)

            elif alg == "IHC":

                tour, count = ihc(
                    d,
                    move=move,
                    seed=seed,
                    **settings
                )

            elif alg == "SA":

                tour, count = sa(
                    s, d,
                    move=move,
                    seed=seed + 10000,
                    **settings
                )

            else:

                tour, count = tabu_search(
                    s, d,
                    move=move,
                    seed=seed + 10000,
                    **settings
                )

            elapsed = perf_counter() - start

            if sorted(tour) != list(range(1, n + 1)):
                raise ValueError(
                    f"Trasa nie jest permutacją: {label}"
                )

            length = tour_length(tour, d)

            lengths.append(length)
            times.append(elapsed)
            counts.append(count)

            details.append({
                "Sekcja": section,
                "Instancja": n,
                "Algorytm": alg,
                "Ruch": move,
                "Parametr": param,
                "Wartosc": value,
                "Seed startu": seed,
                "Dlugosc": length,
                "Czas [s]": elapsed,
                "Oceny ruchow": count,
                **settings
            })

            if length < best_len:

                best = tour.copy()
                best_len = length

        baseline = nn_min.get(n)

        row = {
            "Sekcja": section,
            "Instancja": n,
            "Algorytm": alg,
            "Ruch": move,
            "Parametr": param,
            "Wartosc": value,
            "Powtorzenia": reps,
            "Min": min(lengths),
            "Srednia": float(np.mean(lengths)),
            "Max": max(lengths),
            "Sredni czas [s]": float(np.mean(times)),
            "Srednia ocen ruchow": float(np.mean(counts)),
            "NN min": baseline,
            "Poprawa vs NN [%]": (
                100 * (baseline - best_len) / baseline
                if baseline else None
            ),
            "Solver min": None,
            **settings
        }

        summaries.append(row)

        routes[label] = pd.Series(
            best, dtype="Int64"
        )

        key = (n, alg)

        if (
            key not in best_by_algorithm
            or best_len < best_by_algorithm[key][0]
        ):

            best_by_algorithm[key] = (
                best_len,
                best.copy(),
                label
            )

        print(
            f"{label}: "
            f"min={best_len:.2f}, "
            f"srednia={row['Srednia']:.2f}, "
            f"czas={row['Sredni czas [s]']:.4f}s",
            flush=True
        )

    for n, filename in FILES.items():

        if stage == "a" and n != 29:
            continue

        d = load_distances(filename)

        if d.shape != (n, n):
            raise ValueError(f"Niepoprawny rozmiar: {filename}")

        if n == 29 and stage in ("a", "all"):

            for move in MOVES:

                run_config(
                    n, d, "A2", "HC", move,
                    "ruch", move, {}, repeats
                )

                run_config(
                    n, d, "A2", "IHC", move,
                    "k", 10, {"k": 10}, repeats
                )

            run_config(
                n, d, "A3", "SA", "invert",
                "T0", 580,
                {
                    "T0": 580,
                    "alpha": 0.99,
                    "L": 200,
                    "Tmin": 0.001
                },
                3
            )

        if stage not in ("b", "all"):
            continue

        temps = {
            m: initial_temperature(d, m)
            for m in MOVES
        }

        if n in (29, 48):

            for alpha in (0.9, 0.95, 0.99, 0.995):

                run_config(
                    n, d, "B1", "SA", "invert",
                    "alpha", alpha,
                    {
                        "T0": temps["invert"],
                        "alpha": alpha,
                        "L": 200,
                        "Tmin": 0.001
                    },
                    repeats
                )

        sample = 300 if n == 127 else None

        if n == 29:

            for tenure in (5, 10, 20, 50):

                run_config(
                    n, d, "B2", "TS", "invert",
                    "tabu", tenure,
                    {
                        "iterations": 200,
                        "tabu_length": tenure,
                        "sample_size": sample
                    },
                    repeats
                )

                

            for move in ("swap", "insert"):

                run_config(
                    n, d, "B1", "SA", move,
                    "ruch", move,
                    {
                        "T0": temps[move],
                        "alpha": 0.99,
                        "L": 200,
                        "Tmin": 0.001
                    },
                    repeats
                )

                run_config(
                    n, d, "B2", "TS", move,
                    "ruch", move,
                    {
                        "iterations": 200,
                        "tabu_length": 10,
                        "sample_size": sample
                    },
                    repeats
                )

            continue

        for k in (1, 5, 10, 20):

            run_config(
                n, d, "B3", "IHC", "invert",
                "k", k,
                {"k": k},
                repeats
            )

        for alpha in (0.9, 0.95, 0.99, 0.995):

            run_config(
                n, d, "B3", "SA", "invert",
                "alpha", alpha,
                {
                    "T0": temps["invert"],
                    "alpha": alpha,
                    "L": 200,
                    "Tmin": 0.001
                },
                repeats
            )

        for L in (50, 100, 200, 500):

            run_config(
                n, d, "B3", "SA", "invert",
                "L", L,
                {
                    "T0": temps["invert"],
                    "alpha": 0.99,
                    "L": L,
                    "Tmin": 0.001
                },
                repeats
            )

        for tenure in (5, 10, 20, 50):

            run_config(
                n, d, "B3", "TS", "invert",
                "tabu", tenure,
                {
                    "iterations": 200,
                    "tabu_length": tenure,
                    "sample_size": sample
                },
                repeats
            )

        for move in ("swap", "insert"):

            run_config(
                n, d, "B3", "IHC", move,
                "ruch", move,
                {"k": 10},
                repeats
            )

            run_config(
                n, d, "B3", "SA", move,
                "ruch", move,
                {
                    "T0": temps[move],
                    "alpha": 0.99,
                    "L": 200,
                    "Tmin": 0.001
                },
                repeats
            )

            run_config(
                n, d, "B3", "TS", move,
                "ruch", move,
                {
                    "iterations": 200,
                    "tabu_length": 10,
                    "sample_size": sample
                },
                repeats
            )

    best_routes = {
        f"TSP_{n}_{alg}": pd.Series(t, dtype="Int64")
        for (n, alg), (_, t, _) in best_by_algorithm.items()
    }

    best_summary = [
        {
            "Instancja": n,
            "Algorytm": alg,
            "Min": length,
            "Konfiguracja": label
        }
        for (n, alg), (length, _, label)
        in best_by_algorithm.items()
    ]

    b0 = [
        {
            "Krok": i,
            "Ruch": str(move),
            "Trasa": " -> ".join(map(str, s)),
            "Dlugosc": length
        }
        for i, (s, length, move)
        in enumerate(b0_example())
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"Wyniki_Lab2_{stage.upper()}.xlsx"

    with pd.ExcelWriter(out, engine="openpyxl") as writer:

        sheets = [
            ("Podsumowanie", pd.DataFrame(summaries)),
            ("Wszystkie wyniki", pd.DataFrame(details)),
            ("Trasy konfiguracji", pd.DataFrame(routes)),
            ("Najlepsze trasy", pd.DataFrame(best_routes)),
            ("Najlepsze podsumowanie", pd.DataFrame(best_summary)),
            ("B0", pd.DataFrame(b0))
        ]

        for name, df in sheets:

            df.to_excel(
                writer,
                sheet_name=name,
                index=False
            )

    print(f"\nZapisano: {out}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("a", "b", "all"),
        default="a"
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if args.repeats < 2:
        parser.error("Podaj co najmniej 2 powtórzenia")

    print("B0:", b0_example(), flush=True)

    experiments(args.stage, args.repeats)
