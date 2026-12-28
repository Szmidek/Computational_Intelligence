import numpy as np
import random
import math

from projekt2.pfsp import wstaw_najlepiej, sprawdz, losowa, hc, cmax, ruch, losowe_dane

# ===================== NEH =====================

def neh(P, rng=None, sortowanie="suma_malejaco"):

    zadania = list(range(len(P)))
    sumy = P.sum(axis=1)

    if sortowanie == "suma_malejaco":
        zadania.sort(key=lambda i: sumy[i], reverse=True)

    elif sortowanie == "suma_rosnaco":
        zadania.sort(key=lambda i: sumy[i])

    elif sortowanie == "najdluzsza_operacja":
        zadania.sort(key=lambda i: P[i].max(), reverse=True)

    elif sortowanie == "losowo":
        if rng is None:
            rng = random.Random(1)
        rng.shuffle(zadania)

    else:
        raise ValueError("Nieznana metoda sortowania.")

    kolejnosc = []

    for zadanie in zadania:
        kolejnosc = wstaw_najlepiej(kolejnosc, zadanie, P)

    return kolejnosc

# ===================== IHC =====================

def ihc(P, rng, rodzaj="invert", restarty=5,
        limit_krokow=100, probka=0):

    best = None
    koszt = float("inf")

    for _ in range(restarty):

        t = losowa(len(P), rng)
        t = hc(t, P, rodzaj, limit_krokow, probka, rng)

        f = cmax(np.array(t), P)

        if f < koszt:
            best = t
            koszt = f

    return best

# ===================== TEMPERATURA POCZATKOWA =====================

def temperatura_poczatkowa(P, rng, rodzaj, p0=0.8):
    pogorszenia = []

    for _ in range(100):
        t = losowa(len(P), rng)

        i, j = rng.sample(range(len(P)), 2)
        nowa = ruch(t, i, j, rodzaj)

        delta = cmax(np.array(nowa), P) - cmax(np.array(t), P)

        if delta > 0:
            pogorszenia.append(delta)

    if not pogorszenia:
        return 1.0

    return -np.mean(pogorszenia) / math.log(p0)

# ===================== SA =====================

def sa(P, rng, rodzaj="invert", p0=0.8,
       alpha=0.97, L=100, epoki=150, start=None):

    n = len(P)

    if n < 2:
        return list(range(n))

    T = temperatura_poczatkowa(P, rng, rodzaj, p0)

    if start is None:
        t = losowa(n, rng)
    else:
        t = list(start)
        sprawdz(t,P)

    f = cmax(np.array(t), P)

    best = t.copy()
    bf = f

    for _ in range(epoki):

        for _ in range(L):

            i, j = rng.sample(range(n), 2)
            nowa = ruch(t, i, j, rodzaj)

            nowy_koszt = cmax(np.array(nowa), P)
            delta = nowy_koszt - f

            if delta <= 0 or rng.random() < math.exp(
                -delta / max(T, 1e-12)
            ):
                t = nowa
                f = nowy_koszt

                if f < bf:
                    best = t.copy()
                    bf = f

        T *= alpha

    return best

# ===================== USPRAWNIENIE NEH + HC =====================

def neh_hc(P, rng=None, sortowanie="suma_malejaco",
           rodzaj="invert", limit_krokow=100, probka=0):

    if rng is None:
        rng = random.Random(1)

    t = neh(P, rng, sortowanie)

    t = hc(t, P, rodzaj, limit_krokow, probka, rng)

    return t

# ===================== TESTY =====================

if __name__ == "__main__":

    P = np.array([
        [3, 2],
        [1, 4],
        [2, 1]
    ])

    print("NEH:")
    wynik = neh(P)
    print(wynik)
    print(sprawdz(wynik, P))

    print("\nIHC:")
    rng = random.Random(1)
    wynik = ihc(P, rng, rodzaj="swap")
    print(wynik)
    print(sprawdz(wynik, P))

    print("\nSA:")
    rng = random.Random(1)
    wynik = sa(P, rng, rodzaj="swap")
    print(wynik)
    print(sprawdz(wynik, P))

    print("\nNEH + HC:")
    wynik = neh_hc(P, rodzaj="swap")
    print(wynik)
    print(sprawdz(wynik, P))

    for n in [50, 100, 200]:

        P = losowe_dane(n, 5, 1)

        print("\nLiczba zadan:", n)

        wynik = neh(P)
        print("NEH:", sprawdz(wynik, P))

        rng = random.Random(1)
        wynik = ihc(P, rng, restarty=2,
                    limit_krokow=5, probka=100)
        print("IHC:", sprawdz(wynik, P))

        rng = random.Random(1)
        wynik = sa(P, rng, L=30, epoki=20)
        print("SA:", sprawdz(wynik, P))

        wynik = neh_hc(P, limit_krokow=10, probka=100)
        print("NEH + HC:", sprawdz(wynik, P))


    print("\nSA ze startem od NEH:")

    P = losowe_dane(50, 5, 1)
    rng = random.Random(1)

    start = neh(P)
    kopia = start.copy()

    wynik = sa(P, rng, start=start)

    print("Makespan NEH:", sprawdz(start, P))
    print("Makespan SA:", sprawdz(wynik, P))
    print("Wynik nie gorszy:", cmax(np.array(wynik), P)
    <= cmax(np.array(kopia), P))
    print("Start bez zmian:", start == kopia)

        