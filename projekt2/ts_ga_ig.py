import math
import random
import numpy as np

from projekt2.pfsp import (losowe_dane,cmax, cmax_all,
                           sprawdz,pary,ocen_sasiadow,wstaw_najlepiej,hc)
from projekt1.main import losowa, ruch, mutuj, proba_par,krzyzuj, rodzice
from projekt2.heurystyki import neh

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




def ig(P, rng, start=None, rodzaj = "insert",usun = 4, cykle = 100, probka = 200):
    t = poczatek(P,rng,start)
    f = cmax(np.array(t), P)
    best, bf = t.copy(), f
    for _ in range(cykle):
        wyjete = rng.sample(t,usun)
        nowa = [z for z in t if z not in wyjete]
        for z in wyjete:
            nowa = wstaw_najlepiej(nowa, z , P)
        nowa = hc(nowa, P, rodzaj, 5, probka, rng)
        g = cmax(np.array(nowa),P)
        if g < f:
            t,f = nowa,g
        if g < bf:
            best, bf = nowa.copy(), g
    return best


if __name__ == "__main__":
    maly = np.array([[3, 2], [1, 4], [2, 1]])
    print("TS:", sprawdz(ts(maly, random.Random(1)), maly))
    print("IG:", sprawdz(ig(maly, random.Random(1), usun=1), maly))

    P = losowe_dane(7, 4, 1)
    print("TS:", sprawdz(ts(P, random.Random(1)), P))
    print("IG:", sprawdz(ig(P, random.Random(1)), P))

    P = losowe_dane(50, 10, 1)
    h = neh(P)
    print("NEH:", sprawdz(h, P))
    print("IG od NEH:", sprawdz(ig(P, random.Random(1), start=h), P))