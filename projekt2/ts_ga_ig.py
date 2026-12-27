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
        if g <= f:
            t,f = nowa,g
        if g < bf:
            best, bf = nowa.copy(), g
    return best

def ga(P, rng, start= None, rodzaj = "insert", selekcja = "turniej", krzyzowanie = "OX",
       pm = 0.2, pc = 0.9, populacja = 60, pokolenie = 120, elita =2):
    n = len(P)
    pop = [losowa(n,rng) for _ in range(populacja)]
    if start is not None:
        pop[0] = list(start)
    best, bf = None, math.inf
    for nr in range(pokolenie + 1):
        koszty = cmax_all(np.array(pop), P)
        kolejnosc = np.argsort(koszty,kind = "stable")
        pop = [pop[i] for i in kolejnosc]
        koszty = koszty[kolejnosc].tolist()
        if koszty[0] < bf:
            best, bf = pop[0],koszty[0]
        if nr == pokolenie:
            break
        nowa = pop[:elita]
        r = rodzice(pop, koszty, selekcja, rng, 2 * (populacja - elita))
        
        for i in range(0, len(r),2):
            dziecko = r[i].copy()
            if rng.random() < pc and r[i] != r[i+1]:
                dziecko = krzyzuj(r[i],r[i+1], krzyzowanie,rng)
            if rng.random() < pm:
                dziecko = mutuj(dziecko, rodzaj, rng)
            nowa.append(dziecko)
        pop = nowa
    return best
        
        
        

if __name__ == "__main__":
    maly = np.array([[3, 2], [1, 4], [2, 1]])
    print("TS:", sprawdz(ts(maly, random.Random(1)), maly))
    print("IG:", sprawdz(ig(maly, random.Random(1), usun=1), maly))
    print("GA:", sprawdz(ga(maly, random.Random(1)), maly))

    P = losowe_dane(7, 4, 1)
    print("TS:", sprawdz(ts(P, random.Random(1)), P))
    print("IG:", sprawdz(ig(P, random.Random(1)), P))
    print("GA:", sprawdz(ga(P, random.Random(1)), P))

    P = losowe_dane(50, 10, 1)
    h = neh(P)
    print("NEH:", sprawdz(h, P))
    print("IG od NEH:", sprawdz(ig(P, random.Random(1), start=h), P))
    print("GA losowo:", sprawdz(ga(P, random.Random(1)), P))
    print("GA od NEH:", sprawdz(ga(P, random.Random(1), start=h), P))

    for s in ("turniej", "ruletka", "ruletka2", "ranking"):
        for k in ("OX", "PMX", "CX"):
            t = ga(P, random.Random(1), selekcja=s, krzyzowanie=k)
            print(s, k, sprawdz(t, P))