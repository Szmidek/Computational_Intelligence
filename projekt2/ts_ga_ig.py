import math
import random
import numpy as np

from projekt2.pfsp import (losowe_dane,cmax, cmax_all,
                           sprawdz,pary,ocen_sasiadow,wstaw_najlepiej,hc)
from projekt1.main import losowa, ruch, mutuj, proba_par,krzyzuj, rodzice


def poczatek(P, rng, start):
    if start is None:
        return losowa(len(P), rng)
    return list(start)

def ts(P, rng, start=None, rodzaj = "insert",iteracje = 200, tabu=10, probka = 500):
    n = len(P)
    t = poczatek(P, rng, start)
    best , bf = t.copy(), cmax(np.array(t), P)
    ruchy = pary(n, rodzaj)
    zakaz_do = np.zeros((n,n),dtype=int)
    
    for k in range(1,iteracje+1):
        Q = proba_par(ruchy, probka, rng)
        koszty = ocen_sasiadow(t, P, rodzaj, Q)
        dozwolone = zakaz_do[Q[:,0], Q[:,1]] < k
        
        rekord = koszty < bf
        ok = dozwolone | rekord
        if not ok.any():
            continue
        nr = int(np.argmin(np.where(ok, koszty, np.inf)))
        i,j = int(Q[nr,0]), int(Q[nr,1])
        t = ruch(t,i,j,rodzaj)
        zakaz_do[i,j] = zakaz_do[j,i] = k + tabu
        
        if koszty[nr] < bf:
            best, bf = t.copy(), int(koszty[nr])
    return best


if __name__ == "__main__":
    maly = np.array([[3, 2], [1, 4], [2, 1]])
    print("TS:", sprawdz(ts(maly, random.Random(1)), maly))

    P = losowe_dane(7, 4, 1)
    print("TS:", sprawdz(ts(P, random.Random(1)), P))