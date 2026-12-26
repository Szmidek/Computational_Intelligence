import numpy as np
import random

from projekt1.main import losowa, ruch, proba_par
from numba import njit
from itertools import combinations

# ===================== LOSOWE DANE =====================

def losowe_dane(liczba_zadan, liczba_maszyn, ziarno):
    rng = np.random.default_rng(ziarno)
    return rng.integers(1, 100, size=(liczba_zadan, liczba_maszyn))


# ===================== MAKESPAN =====================

@njit
def cmax(kolejnosc, P):
    liczba_maszyn = P.shape[1]
    czasy = np.zeros(liczba_maszyn, dtype=np.int64)

    for zadanie in kolejnosc:
        czasy[0] += P[zadanie, 0]

        for m in range(1, liczba_maszyn):
            czasy[m] = max(czasy[m], czasy[m-1]) + P[zadanie, m]

    return czasy[-1]


@njit
def cmax_all(kolejnosci, P):
    wyniki = np.zeros(len(kolejnosci), dtype=np.int64)

    for i in range(len(kolejnosci)):
        wyniki[i] = cmax(kolejnosci[i], P)

    return wyniki

# ===================== WALIDACJA =====================

def sprawdz(kolejnosc, P):
    t = np.asarray(kolejnosc)

    if t.ndim != 1:
        raise ValueError("Rozwiazanie musi byc jednowymiarowe.")

    if not np.issubdtype(t.dtype, np.integer):
        raise ValueError("Numery zadan musza byc calkowite.")

    if sorted(t) != list(range(len(P))):
        raise ValueError("Kazde zadanie musi wystepowac dokladnie raz.")

    return cmax(t, P)

# ===================== SASIEDZTWA =====================

def pary(n, rodzaj):

    if rodzaj == "insert":
        P = [(i, j) for i in range(n) 
             for j in range(n) if i != j]

    elif rodzaj in ("swap", "invert"):
        P = list(combinations(range(n), 2))

    else:
        raise ValueError("Nieznany rodzaj ruchu.")

    return np.array(P, dtype=int).reshape(-1, 2)

def ocen_sasiadow(kolejnosc, P, rodzaj, Q):
    kolejnosc = list(kolejnosc)

    sasiedzi = np.empty(
        (len(Q), len(kolejnosc)), dtype=int
    )

    for k, (i, j) in enumerate(Q):
        sasiedzi[k] = ruch(kolejnosc, i, j, rodzaj)

    return cmax_all(sasiedzi, P)

# ===================== WSTAWIANIE =====================

def wstaw_najlepiej(kolejnosc, zadanie, P):
    kolejnosc = list(kolejnosc)
    warianty = []

    for i in range(len(kolejnosc) + 1):
        nowa = kolejnosc.copy()
        nowa.insert(i, zadanie)
        warianty.append(nowa)

    wyniki = cmax_all(np.array(warianty), P)
    najlepszy = np.argmin(wyniki)

    return warianty[najlepszy]

# ===================== WSPINACZKA =====================

def hc(kolejnosc, P, rodzaj, limit_krokow=200, probka=0, rng=None):
    if rng is None:
        rng = random.Random(1)

    t = list(kolejnosc)
    koszt = cmax(np.array(t), P)
    R = pary(len(t), rodzaj)

    for _ in range(limit_krokow):
        Q = proba_par(R, probka, rng)

        if len(Q) == 0:
            break

        wyniki = ocen_sasiadow(t, P, rodzaj, Q)
        k = int(np.argmin(wyniki))

        if wyniki[k] >= koszt:
            break

        i, j = Q[k]
        t = ruch(t, i, j, rodzaj)
        koszt = wyniki[k]

    return t

# ===================== TESTY =====================

if __name__ == "__main__":

    P = losowe_dane(5, 3, 1)
    print(P)

    P = np.array([
        [3, 2],
        [1, 4],
        [2, 1]
    ])

    print(cmax(np.array([0, 1, 2]), P))
    print(cmax(np.array([1, 0, 2]), P))

    kolejnosci = np.array([
        [0, 1, 2],
        [1, 0, 2]
    ])

    print(cmax_all(kolejnosci, P))

    print(sprawdz([1, 0, 2], P))

    print(len(pary(5, "swap")))
    print(len(pary(5, "insert")))
    print(len(pary(5, "invert")))

    Q = pary(3, "swap")

    print(ocen_sasiadow([0, 1, 2], P, "swap", Q))

    print(wstaw_najlepiej([0, 2], 1, P))

    wynik = hc([0, 1, 2], P, "swap")
    print(wynik)
    print(sprawdz(wynik, P))