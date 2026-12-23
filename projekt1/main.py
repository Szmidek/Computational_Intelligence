from datetime import datetime
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter
import math
import random
import re
import statistics as stat
import sys

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ========================= USTAWIENIA =========================
MIASTA = [48, 76, 127, 29]  
POWTORZENIA = 20          
FINAL = 50                
PIERWSZE_ZIARNO = 1       
CYKLE_ILS = 1000
OPTUNA = True            
USPRAWNIENIA = ("NN+HC", "ILS+zastój")  

KOD = Path(__file__).resolve().parent
ROOT = KOD.parent
WYNIKI = ROOT / "wyniki" / "projekt1"
RUCHY = ("swap", "insert", "invert")
EPS = 1e-8



def znajdz(nazwa, *foldery):
    for folder in foldery:
        plik = ROOT / folder / nazwa
        if plik.is_file():
            return plik
    return None


def wczytaj(n):
    nazwa = "Przykład_TSP_29.xlsx" if n == 29 else f"Dane_TSP_{n}.xlsx"
    plik = znajdz(nazwa, "dane")
    if n == 29 and not plik:
        plik = znajdz("Przyklad_TSP_29.xlsx", "dane")
    if not plik:
        raise FileNotFoundError(f"Umieść {nazwa} w folderze {ROOT / 'dane'}.")
    wb = load_workbook(plik, data_only=True, read_only=True)
    try:
       
        for arkusz in wb:
            w = list(arkusz.iter_rows(max_row=n+1, max_col=n+1, values_only=True))
            numery = list(range(1, n+1))
            if len(w) != n+1 or list(w[0][1:]) != numery or [r[0] for r in w[1:]] != numery:
                continue
            D = np.array([r[1:] for r in w[1:]], dtype=float)
            np.fill_diagonal(D, 0)
            if not np.isfinite(D).all() or (D < 0).any() or not np.array_equal(D, D.T):
                raise ValueError(f"{nazwa}: wymagana kompletna symetryczna macierz odległości.")
            return D
    finally:
        wb.close()
    raise ValueError(f"{nazwa}: sprawdź numery miast i macierz od B2.")


def sprawdz(t, D):
    if sorted(t) != list(range(len(D))):
        raise ValueError("Trasa musi zawierać każde miasto dokładnie raz.")
    f = dlugosc(t, D)
    suma = math.fsum(D[t[i-1], t[i]] for i in range(len(t)))
    if abs(f - suma) > 1e-6:
        raise ValueError("Błąd kosztu cyklu.")
    return f


def dlugosc(t, D):
    t = np.asarray(t, dtype=int)
    return float(D[t, np.roll(t, -1)].sum())  


def losowa(n, rng):
    return rng.sample(range(n), n)


def nn(D, start=0):
    t = [start]
    wolne = set(range(len(D))) - {start}
    while wolne:
        miasto = min(wolne, key=lambda x: (D[t[-1], x], x))
        t.append(miasto)
        wolne.remove(miasto)
    return t


def ruch(t, i, j, rodzaj):
    u = t.copy()
    if rodzaj == 'swap':
        u[i], u[j] = u[j], u[i]
    elif rodzaj == 'insert':
        u.insert(j, u.pop(i))
    elif rodzaj == 'invert':
        i, j = sorted((i, j))
        u[i:j+1] = reversed(u[i:j+1])
    else:
        raise ValueError(rodzaj)
    return u


@lru_cache(maxsize=None)
def pary(n, rodzaj):
   
    if rodzaj == "insert":
        return np.array([(i, j) for i in range(n) for j in range(n)
                         if 0 < abs(i - j) < n - 1], dtype=int)
    P = list(combinations(range(n), 2))
    if rodzaj == "invert":
        P = [(i, j) for i, j in P if j - i < n - 2]
    return np.array(P, dtype=int)


def delty(t, D, rodzaj, P):
    """Zmiana kosztu po ruchu: dodawane minus usuwane krawędzie.
    Wersja wektorowa z lab2: jednocześnie oblicza wartość dla wszystkich par.
    """
    t = np.asarray(t)
    n = len(t)
    i, j = P[:, 0], P[:, 1]
    if rodzaj == 'invert':
        a, b, c, e = t[(i-1)%n], t[i], t[j], t[(j+1)%n]
        v = D[a,c] + D[b,e] - D[a,b] - D[c,e]
        return v
    if rodzaj == 'insert':
        a, x, b = t[(i-1)%n], t[i], t[(i+1)%n]
        p = t[np.where(i < j, j, (j-1)%n)]
        q = t[np.where(i < j, (j+1)%n, j)]
        v = D[a,b]+D[p,x]+D[x,q]-D[a,x]-D[x,b]-D[p,q]
        return v
   
    ks = [(i-1)%n, i, (j-1)%n, j]
    v = np.zeros(len(P))

    def po_zamianie(k):
        return t[np.where(k == i, j, np.where(k == j, i, k))]

    for z, k in enumerate(ks):
        nxt = (k+1)%n
        ok = np.ones(len(P), dtype=bool)
        for prev in ks[:z]:
            ok &= (k != prev)  # nie liczymy tej samej krawędzi dwa razy
        v += np.where(ok, D[po_zamianie(k), po_zamianie(nxt)] - D[t[k], t[nxt]], 0)
    return v


def proba_par(P, limit, rng):
    if limit <= 0 or limit >= len(P):
        return P
    return P[rng.sample(range(len(P)), limit)]


def mutuj(t, rodzaj, rng):
    i, j = rng.sample(range(len(t)), 2)
    return ruch(t, i, j, rodzaj)


# ================ WSPINACZKA I MULTISTART ==================
def hc(t, D, rodzaj, limit_krokow=200, probka=0, rng=None):
    """Najlepszy dopuszczalny ruch poprawiający (best improvement)."""
    P = pary(len(t), rodzaj)
    for _ in range(limit_krokow):
        Q = proba_par(P, probka, rng)
        v = delty(t, D, rodzaj, Q)
        k = int(v.argmin())
        if v[k] >= -EPS:
            break
        i, j = map(int, Q[k])
        t = ruch(t, i, j, rodzaj)
    return t


def ihc(D, rng, rodzaj='invert', restarty=5, limit_krokow=100, probka=0):
    best = None
    koszt = math.inf
    for _ in range(restarty):
        t = hc(losowa(len(D), rng), D, rodzaj, limit_krokow, probka, rng)
        f = dlugosc(t, D)
        if f < koszt:
            best, koszt = t, f
    return best


# ===================== SYMULOWANE WYŻARZANIE =====================
def sa(D, rng, rodzaj="invert", T0=0.25, alpha=0.97, L=100, epoki=150):
    n = len(D)
    T = T0 * D.sum() / (n * (n-1))  
    t = losowa(n, rng)
    f = dlugosc(t, D)
    best, bf = t.copy(), f
    for _ in range(epoki):
        for _ in range(L):
            i, j = rng.sample(range(n), 2)
            if rodzaj == "invert":
                i, j = sorted((i, j))
                if j - i >= n - 2:  
                    continue
                a, b, c, d = t[i-1], t[i], t[j], t[(j+1) % n]
                delta = D[a,c] + D[b,d] - D[a,b] - D[c,d]
            else:
                u = ruch(t, i, j, rodzaj)
                delta = dlugosc(u, D) - f
            if delta <= 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
                t = ruch(t, i, j, rodzaj) if rodzaj == "invert" else u
                f += delta
                if f < bf - EPS:
                    best, bf = t.copy(), f
        T *= alpha
    return best


# ========================= TABU SEARCH =========================
def ts(D, rng, rodzaj="invert", iteracje=200, tabu=10, probka=0):
    t = losowa(len(D), rng)
    best, bf = t.copy(), dlugosc(t, D)
    P = pary(len(t), rodzaj)
    zakaz_do = np.zeros((len(t), len(t)), dtype=int)
    for k in range(1, iteracje + 1):
        Q = proba_par(P, probka, rng)
        i, j = Q[:, 0], Q[:, 1]
        koszty = dlugosc(t, D) + delty(t, D, rodzaj, Q)
        
        ok = (zakaz_do[i, j] < k) | (koszty < bf - EPS)
        if not ok.any():
            continue
        z = np.argmin(np.where(ok, koszty, np.inf))
        a, b = map(int, Q[z])
        t = ruch(t, a, b, rodzaj)
        zakaz_do[a, b] = zakaz_do[b, a] = k + tabu
        f = dlugosc(t, D)
        if f < bf - EPS:
            best, bf = t.copy(), f
    return best


# ======================= ALGORYTM GENETYCZNY ======================
def ox(p1, p2, a, b):
    
    dziecko = [None] * len(p1)
    dziecko[a:b+1] = p1[a:b+1]
    zajete = set(p1[a:b+1])
    i = (b+1) % len(p1)
    for x in p2[b+1:] + p2[:b+1]:
        if x not in zajete:
            dziecko[i] = x
            i = (i+1) % len(p1)
    return dziecko


def pmx(p1, p2, a, b):
    
    dziecko = p2.copy()
    dziecko[a:b+1] = p1[a:b+1]
    mapa = dict(zip(p1[a:b+1], p2[a:b+1]))
    for i in range(len(dziecko)):
        if not a <= i <= b:
            while dziecko[i] in mapa:
                dziecko[i] = mapa[dziecko[i]]
    return dziecko


def cx(p1, p2):

    dziecko = p2.copy()
    pozycja = {x: i for i, x in enumerate(p1)}
    i = 0
    while True:
        dziecko[i] = p1[i]
        i = pozycja[p2[i]]
        if i == 0:
            return dziecko


def krzyzuj(p1, p2, metoda, rng):
    if metoda == "brak":  
        return p1.copy()
    if metoda == "CX":
        return cx(p1, p2)
    a, b = sorted(rng.sample(range(len(p1)), 2))
    return {"OX": ox, "PMX": pmx}[metoda](p1, p2, a, b)


def rodzice(pop, koszty, selekcja, rng, ile):
    n = len(pop)

    if n < 2 or ile % 2:
        raise ValueError("Potrzeba co najmniej 2 osobników i parzystej liczby rodziców.")

    indeksy = list(range(n))

    if selekcja == "turniej":
        wagi = None

    elif selekcja == "ruletka":
        wagi = [1 / max(x, EPS) for x in koszty]

    elif selekcja == "ruletka2":
        wagi = [koszty[-1] - x + EPS for x in koszty]

    elif selekcja == "ranking":
        wagi = list(range(n, 0, -1))

    else:
        raise ValueError(selekcja)

    def wybierz(kandydaci):

        if selekcja == "turniej":
            grupa = rng.sample(kandydaci, min(3, len(kandydaci)))
            return min(grupa)

        w = [wagi[j] for j in kandydaci]

        return rng.choices(kandydaci, weights=w, k=1)[0]

    wynik = []

    for _ in range(ile // 2):

    
        i = wybierz(indeksy)

   
        inni = [j for j in indeksy if pop[j] != pop[i]]

        if not inni:
            inni = [j for j in indeksy if j != i]

        j = wybierz(inni)

        wynik.extend([pop[i], pop[j]])

    return wynik

def ga(D, rng, rodzaj="invert", selekcja="turniej", krzyzowanie="OX",
       pm=0.2, pc=0.9, populacja=60, pokolenia=120, elita=2, seed_nn=False):
    n = len(D)
    pop = [losowa(n, rng) for _ in range(populacja)]
    if seed_nn:  
        for i in range(min(populacja // 4, n)):
            pop[i] = nn(D, i)
    best, bf = None, math.inf
    for gen in range(pokolenia + 1):
        a = np.array(pop)
        koszty = D[a, np.roll(a, -1, axis=1)].sum(axis=1)
        idx = np.argsort(koszty, kind="stable")
        pop = [pop[i] for i in idx]
        koszty = koszty[idx].tolist()
        if koszty[0] < bf:
            best, bf = pop[0].copy(), koszty[0]
        if gen == pokolenia:
            break
        nowa = pop[:elita]
        r = rodzice(pop, koszty, selekcja, rng, 2 * (populacja - elita))
        for i in range(0, len(r), 2):
            dziecko = r[i].copy()
            if rng.random() < pc and r[i] != r[i+1]:
                dziecko = krzyzuj(r[i], r[i+1], krzyzowanie, rng)
            if rng.random() < pm:
                dziecko = mutuj(dziecko, rodzaj, rng)
            nowa.append(dziecko)
        pop = nowa
    return best


# ==================== ITERATED LOCAL SEARCH ====================
def ils(D, rng, rodzaj="invert", cykle=20, kick=3, limit_krokow=100, prog=0):
    """prog=0: zwykły ILS. prog>0: po zastoju zmieniamy sposób zaburzenia."""
    best = hc(losowa(len(D), rng), D, rodzaj, limit_krokow)
    bf = dlugosc(best, D)
    zastoj = 0
    for _ in range(cykle):
        if prog and zastoj >= prog:
           
            a, b, c, d = sorted(rng.sample(range(len(D)), 4))
            t = best[:a] + best[c:d] + best[b:c] + best[a:b] + best[d:]
        else:
            t = best.copy()
            for _ in range(kick):
                t = mutuj(t, "swap", rng)
        t = hc(t, D, rodzaj, limit_krokow)
        f = dlugosc(t, D)
        if f < bf - EPS:
            best, bf = t, f
            zastoj = 0
        else:
            zastoj += 1
    return best


# ========================== PLAN BADAŃ ==========================

BAZY = {
    "IHC": dict(rodzaj="invert", restarty=5, limit_krokow=100, probka=0),
    "SA": dict(rodzaj="invert", T0=0.25, alpha=0.97, L=100, epoki=150),
    "TS": dict(rodzaj="invert", iteracje=200, tabu=10, probka=0),
    "GA": dict(rodzaj="invert", selekcja="turniej", krzyzowanie="OX",
               pm=0.2, pc=0.9, populacja=60, pokolenia=120, elita=2, seed_nn=False),
    "ILS": dict(rodzaj="invert", cykle=20, kick=3, limit_krokow=100, prog=0)
}

PLANY = {
    "IHC": dict(rodzaj=RUCHY, restarty=[1, 3, 5, 10], limit_krokow=[10, 30, 60, 100],
                probka=[100, 300, 1000, 0]),
    "SA": dict(rodzaj=RUCHY, T0=[0.05, 0.1, 0.25, 0.5], alpha=[0.90, 0.95, 0.97, 0.99],
               L=[50, 100, 200, 400], epoki=[50, 100, 150, 300]),
    "TS": dict(rodzaj=RUCHY, iteracje=[50, 100, 200, 400], tabu=[5, 10, 20, 50],
               probka=[100, 300, 1000, 0]),
    "GA": dict(rodzaj=RUCHY, selekcja=["turniej", "ruletka", "ruletka2", "ranking"],
               krzyzowanie=["OX", "PMX", "CX", "brak"], pm=[0.05, 0.2, 0.5, 0.9],
               pc=[0.4, 0.7, 0.9, 1.0], populacja=[30, 60, 90, 120],
               elita=[0, 1, 2, 5], pokolenia=[60, 120, 180, 240]),
    "ILS": dict(rodzaj=RUCHY, cykle=[5, 10, 20, 50], kick=[1, 2, 3, 5],
                limit_krokow=[10, 30, 60, 100])
}
ALGORYTMY = {"IHC": ihc, "SA": sa, "TS": ts, "GA": ga, "GA+NN": ga,
             "ILS": ils, "ILS+zastój": ils}


def podsumuj(n, alg, etap, ustawienia, proby):
   
    najlepsza = min(proby, key=lambda x: x[1])
    koszty = [x[1] for x in proby]
    return dict(n=n, alg=alg, etap=etap, ustawienia=ustawienia, proby=proby,
                minimum=najlepsza[1], srednia=stat.mean(koszty), maksimum=max(koszty),
                odchylenie=stat.stdev(koszty) if len(koszty) > 1 else None,
                czas=stat.mean(x[2] for x in proby), numer=najlepsza[0], trasa=najlepsza[3])


def zbadaj(D, alg, etap, ustawienia, numery):
    proby = []
    for numer in numery:
        rng = random.Random(numer)
        start = perf_counter()
        if alg in ("NN", "NN+HC"):
            t = nn(D, numer-1)
            if alg == "NN+HC":
                t = hc(t, D, **ustawienia)
        else:
            t = ALGORYTMY[alg](D, rng, **ustawienia)
        sekundy = perf_counter() - start
        koszt = sprawdz(t, D)
        proby.append((numer, koszt, sekundy, [x+1 for x in t]))
    wynik = podsumuj(len(D), alg, etap, ustawienia, proby)
    etykieta = ustawienia["rodzaj"] if alg == "NN+HC" else etap
    print(f"TSP {len(D):3} | {alg:11} | {etykieta:24} | prób: {len(proby):3} | "
          f"min {wynik['minimum']:.2f} | średnia {wynik['srednia']:.2f}", flush=True)
    return wynik


def raporty_solvera(D):

    n = len(D)
    plik = znajdz(f"Dane_TSP_{n}_solver.xlsx", "solver")
    if not plik:
        print(f"TSP {n}: brak raportów Solvera. Porównanie z Solverem zostanie puste.")
        return None
    proby = []
    wb = load_workbook(plik, data_only=True, read_only=True)
    try:
        for s in wb:
            if not s.title.lower().startswith(("raport wynik", "answer report")):
                continue
            dane = list(s.iter_rows(max_row=20+n, max_col=5, values_only=True))
            czas = re.search(r":\s*([0-9.,]+)", str(dane[6][1]))
            if not czas:
                raise ValueError(f"{plik.name} / {s.title}: sprawdź czas w B7.")
            sek = float(czas.group(1).replace(",", "."))
            miasta = [float(r[4]) for r in dane[20:20+n]]
            if any(abs(x - round(x)) > EPS for x in miasta):
                raise ValueError(f"{s.title}: niecałkowite numery miast.")
            t = [round(x) for x in miasta]
            koszt = sprawdz([x-1 for x in t], D)
            if abs(koszt - float(dane[15][4])) > 1e-6:
                raise ValueError(f"{plik.name} / {s.title}: koszt trasy różni się od E16.")
            proby.append((s.title, koszt, sek, t))
    finally:
        wb.close()
    if not proby:
        raise ValueError(f"W {plik.name} nie znaleziono arkuszy z raportami wyników.")
    return podsumuj(n, "Solver", "Raporty Excel", {"plik": plik.name}, proby)


def eksperymenty(D):
    """Jedna seria na unikalne ustawienia. Wariant bazowy liczymy jeden raz."""
    starty = range(1, len(D)+1)
    ziarna = range(PIERWSZE_ZIARNO, PIERWSZE_ZIARNO + POWTORZENIA)
    final = range(PIERWSZE_ZIARNO + 300, PIERWSZE_ZIARNO + 300 + FINAL)
    yield zbadaj(D, "NN", "Wszystkie starty", {}, starty)
    for ruch_nn in RUCHY:
        yield zbadaj(D, "NN+HC", "Wszystkie starty", {"rodzaj": ruch_nn}, starty)

    for alg, plan in PLANY.items():
        baza = BAZY[alg]
        wzorzec = zbadaj(D, alg, "Baza", baza, ziarna)
        yield wzorzec
        najlepsze = baza.copy()
        for parametr, poziomy in plan.items():
            porownanie = [wzorzec]
            for wartosc in poziomy:
                if wartosc == baza[parametr]:
                    continue
                ust = baza | {parametr: wartosc}
                seria = zbadaj(D, alg, f"{parametr}={wartosc}", ust, ziarna)
                porownanie.append(seria)
                yield seria
            # Poziomy dobieramy według średniej, nie pojedynczego rekordu.
            zwyciezca = min(porownanie, key=lambda s: s["srednia"])
            najlepsze[parametr] = zwyciezca["ustawienia"][parametr]

        if alg == "GA":
            yield zbadaj(D, "GA+NN", "Baza", baza | {"seed_nn": True}, ziarna)
        # Nowe ziarna i większy budżet do szukania krótkich tras.
        if alg == "ILS":
            najlepsze = dict(rodzaj="invert", cykle=CYKLE_ILS, kick=5, limit_krokow=200, prog=0)
        elif alg == "GA":
            najlepsze["pokolenia"] = 400
        elif alg == "IHC":
            najlepsze.update(restarty=15, limit_krokow=200)
        elif alg == "TS":
            najlepsze["iteracje"] = 500
        elif alg == "SA":
            najlepsze.update(epoki=350, L=400)
        yield zbadaj(D, alg, "Finał", najlepsze, final)
        if alg == "GA":
            yield zbadaj(D, "GA+NN", "Finał", najlepsze | {"seed_nn": True}, final)
        if alg == "ILS":
            yield zbadaj(D, "ILS+zastój", "Finał", najlepsze | {"prog": 5}, final)


def strojenie_sa(D):
    """Opcjonalny bonus. Optuna ocenia 20 zestawów, potem sprawdza jeden na nowych ziarnach."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=PIERWSZE_ZIARNO)
    badanie = optuna.create_study(direction="minimize", sampler=sampler)
    ziarna = range(PIERWSZE_ZIARNO, PIERWSZE_ZIARNO + POWTORZENIA)
    for k in range(20):
        test = badanie.ask()
        p = dict(T0=test.suggest_float("T0", 0.05, 0.5, log=True),
                 alpha=test.suggest_float("alpha", 0.90, 0.995),
                 L=test.suggest_categorical("L", [50, 100, 200, 400]),
                 epoki=test.suggest_categorical("epoki", [100, 150, 200, 300]))
        s = zbadaj(D, "SA", f"Optuna {k+1}", BAZY["SA"] | p, ziarna)
        badanie.tell(test, s["srednia"])
        yield s
    final = range(PIERWSZE_ZIARNO + 300, PIERWSZE_ZIARNO + 300 + FINAL)
    yield zbadaj(D, "SA", "Optuna finał", BAZY["SA"] | badanie.best_params, final)


# ========================== RAPORTY EXCEL ==========================
def tabela(wb, nazwa, tytul, naglowki, wiersze):
    """Jednakowy wygląd arkuszy. Liczby w Excelu pozostają liczbami."""
    ws = wb.create_sheet(nazwa)
    ws.sheet_view.showGridLines = False
    ranking = nazwa in ("Ranking", "Rekordy")
    ws.sheet_properties.tabColor = "177568" if ranking else "466B82"
    ws.column_dimensions["A"].width = 2
    ws["B2"] = tytul
    ws["B2"].font = Font(name="Helvetica Neue", size=14, bold=True, color="183D56")
    ws["B3"] = nazwa
    ws["B3"].font = Font(name="Helvetica Neue", size=10, color="25677C")
    ws.freeze_panes = "D6"
    ws.row_dimensions[2].height = 23
    ws.row_dimensions[5].height = 29
    linia = Border(bottom=Side(style="thin", color="A7BFCC"))
    naglowek = Font(name="Helvetica Neue", size=10, bold=True, color="183D56")
    zwykla = Font(name="Helvetica Neue", size=10, color="203341")
    szary = PatternFill("solid", fgColor="F2F2F2")
    pas = PatternFill("solid", fgColor="F1F7FA")
    for j, nazwa_kol in enumerate(naglowki, 2):
        ws.cell(2, j).border = linia
        c = ws.cell(5, j, nazwa_kol)
        c.font, c.fill = naglowek, szary
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        szer = max([len(nazwa_kol), 10] + [len(str(r[j-2])) for r in wiersze
                   if isinstance(r[j-2], str)])
        ws.column_dimensions[get_column_letter(j)].width = min(95, max(15, szer + 4))
    najlepszy = PatternFill("solid", fgColor="D9F0E7")
    minima = {}
    for i, wiersz in enumerate(wiersze, 6):
        if ranking:
            minima.setdefault(wiersz[0], wiersz[2])
        rekord = ranking and abs(wiersz[2] - minima[wiersz[0]]) < EPS
        wysokosc = 14
        for j, wartosc in enumerate(wiersz, 2):
            c = ws.cell(i, j, wartosc)
            c.font = zwykla
            if rekord:
                c.fill = najlepszy
            elif i % 2:
                c.fill = pas
            dlugi = isinstance(wartosc, str) and len(wartosc) > 85
            c.alignment = Alignment(vertical="center", wrap_text=dlugi)
            if dlugi:
                wysokosc = max(wysokosc, 15 * math.ceil(len(wartosc) / 80))
            if isinstance(wartosc, float):
                pole = naglowki[j-2]
                if "%" in pole:
                    c.number_format = "0.00%"
                elif "[s]" in pole:
                    c.number_format = "0.000000"
                else:
                    c.number_format = "#,##0.0000"
        ws.row_dimensions[i].height = wysokosc
    if wiersze and not nazwa.startswith("TSP"):
        ws.auto_filter.ref = f"B5:{get_column_letter(len(naglowki)+1)}{len(wiersze)+5}"
    ws.print_title_rows = "1:5"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def nowy_excel():
    wb = Workbook()
    wb.remove(wb.active)
    return wb


def zapisz(wb, sciezka):
    # Podmiana dopiero po zakończonym zapisie. Otwarte pliki w Windows bywają zablokowane.
    tmp = sciezka.with_name("zapis_" + sciezka.name)
    wb.save(tmp)
    wb.close()
    try:
        tmp.replace(sciezka)
        return sciezka
    except PermissionError:
        kopia = sciezka.with_stem(sciezka.stem + datetime.now().strftime("_%H%M%S_%f"))
        tmp.replace(kopia)
        print(f"Plik otwarty w Excelu. Aktualne wyniki zapisano w {kopia}.")
        return kopia


def opis(s):
    return ", ".join(f"{k}={v}" for k, v in s["ustawienia"].items()) or "wszystkie starty"


def porownaj(serie):
    """Różnice liczymy dla dokładnie tych samych startów lub ziaren."""
    wiersze = []
    for s in serie:
        if s["alg"] not in ("NN+HC", "GA+NN", "ILS+zastój"):
            continue
        alg = {"NN+HC": "NN", "GA+NN": "GA", "ILS+zastój": "ILS"}[s["alg"]]
        baza = next(x for x in serie if x["n"] == s["n"] and x["alg"] == alg
                    and x["etap"] == s["etap"])
        if [p[0] for p in baza["proby"]] != [p[0] for p in s["proby"]]:
            raise ValueError("Różne ziarna lub starty w porównaniu usprawnień.")
        zysk = 1 - s["srednia"]/baza["srednia"] if baza["srednia"] else None
        wygrane = sum(b[1] < a[1] - EPS for a, b in zip(baza["proby"], s["proby"]))
        nazwa = s["alg"]
        if nazwa == "NN+HC":
            nazwa += " " + s["ustawienia"]["rodzaj"]
        wiersze.append([s["n"], alg, nazwa, s["etap"], len(s["proby"]), wygrane,
                        baza["minimum"], s["minimum"], baza["srednia"], s["srednia"],
                        zysk, baza["czas"], s["czas"]])
    return wiersze


def eksport(serie, folder):
    """Dwa skoroszyty. Każda seria ma jeden identyfikator wspólny dla obu plików."""
    if not serie:
        return
    wb, trasy = nowy_excel(), nowy_excel()
    rekordy, konfiguracje, pomiary, parametry = [], [], [], []
    solver = {s["n"]: s["minimum"] for s in serie if s["alg"] == "Solver"}
    najlepsze = {}
    for nr, s in enumerate(serie, 1):
        s["id"] = f"K{nr:03d}"
        klucz = s["n"], s["alg"]
        if klucz not in najlepsze or s["minimum"] < najlepsze[klucz]["minimum"] - EPS:
            najlepsze[klucz] = s
        konfiguracje.append([s["n"], s["alg"], s["id"], s["etap"], len(s["proby"]),
                             s["minimum"], s["srednia"], s["maksimum"], s["odchylenie"],
                             s["czas"], s["numer"], opis(s)])
        for numer, koszt, sek, t in s["proby"]:
            cykl = " ".join(map(str, t + [t[0]]))
            pomiary.append([s["n"], s["alg"], s["id"], s["etap"], numer, koszt, sek, cykl])

    for s in najlepsze.values():
        ref = solver.get(s["n"])
        luka = (s["minimum"]/ref - 1) if ref else None
        rekordy.append([s["n"], s["alg"], s["minimum"], s["srednia"], s["czas"],
                        len(s["proby"]), ref, luka, s["id"], s["numer"], s["etap"],
                        s["ustawienia"].get("rodzaj")])
    rekordy.sort(key=lambda r: (r[0], r[2]))


    for s in serie:
        alg = s["alg"]
        if alg == "NN+HC":
            parametry.append([s["n"], alg, "rodzaj", s["ustawienia"]["rodzaj"],
                              s["minimum"], s["srednia"], s["czas"], len(s["proby"]), s["id"]])
        if alg not in PLANY:
            continue
        for nazwa in PLANY[alg]:
            if s["etap"] == "Baza" or s["etap"].startswith(nazwa + "="):
                poziom = s["ustawienia"][nazwa]
                if nazwa == "probka" and poziom == 0:
                    poziom = "pełna"
                parametry.append([s["n"], alg, nazwa, poziom, s["minimum"], s["srednia"],
                                  s["czas"], len(s["proby"]), s["id"]])
    parametry.sort(key=lambda r: (r[0], r[1], r[2], r[5]))
    nag = ["Miasta", "Algorytm", "Minimum", "Średnia", "Czas śr. [s]", "Liczba prób",
           "Min. Solver", "Luka [%]", "ID", "Ziarno / start / raport", "Etap", "Ruch"]
    tabela(wb, "Ranking", "Najlepsze serie według minimum • ujemna luka oznacza krótszą trasę od Solvera",
           nag, rekordy)
    tabela(wb, "Usprawnienia", "Porównanie tych samych startów lub ziaren • dodatnia poprawa oznacza korzyść",
           ["Miasta", "Baza", "Wariant", "Etap", "Liczba par", "Wygrane wariantu",
            "Min. bazy", "Min. wariantu", "Średnia bazy", "Średnia wariantu",
            "Poprawa [%]", "Czas bazy [s]", "Czas wariantu [s]"], porownaj(serie))
    tabela(wb, "Parametry", "Wpływ pojedynczego parametru • ustawienia od najlepszej średniej",
           ["Miasta", "Algorytm", "Parametr", "Poziom", "Minimum", "Średnia",
            "Czas śr. [s]", "Liczba prób", "ID"], parametry)
    tabela(wb, "Konfiguracje", "Ustawienia i wyniki wszystkich serii • próbka 0 oznacza pełne sąsiedztwo",
           ["Miasta", "Algorytm", "ID", "Etap", "Liczba prób", "Minimum", "Średnia",
            "Maksimum", "Odch. std.", "Czas śr. [s]", "Najlepsze ziarno / start / raport", "Ustawienia"],
           konfiguracje)
    tabela(wb, "Próby", "Pojedyncze uruchomienia • trasa zawiera powrót do pierwszego miasta",
           ["Miasta", "Algorytm", "ID", "Etap", "Ziarno / start / raport", "Długość",
            "Czas [s]", "Zamknięta trasa"], pomiary)
    tabela(trasy, "Rekordy", "Najkrótsze trasy z bieżącego uruchomienia", nag, rekordy)
    for n in sorted({s["n"] for s in serie}):
        lista = sorted([s for s in najlepsze.values() if s["n"] == n], key=lambda s: s["minimum"])
        wiersze = [["Długość"] + [s["minimum"] for s in lista],
                   ["ID"] + [s["id"] for s in lista]]
        for k in range(n):
            wiersze.append([k+1] + [s["trasa"][k] for s in lista])
        wiersze.append(["Powrót"] + [s["trasa"][0] for s in lista])
        tabela(trasy, f"TSP{n}", f"TSP {n} • kolejność miast i powrót do początku",
               ["Pozycja"] + [s["alg"] for s in lista], wiersze)
    zapisz(wb, folder / "Wyniki_TSP.xlsx")
    return zapisz(trasy, folder / "Najlepsze_trasy.xlsx")


# ====================== SZABLON ======================
def wypelnij_szablon(plik_tras):
    """Przenosi wyniki z Najlepsze_trasy.xlsx. Nie uruchamia algorytmów."""
    wzor = znajdz("Najlepsze wyniki.xlsx", "projekt1")
    if not wzor:
        print("Brak szablonu. Umieść Najlepsze wyniki.xlsx w folderze projekt1 obok main.py "
              "i uruchom skrypt z opcją --szablon.")
        return
    if not plik_tras.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku tras: {plik_tras}")


    if len(set(USPRAWNIENIA)) != 2 or not set(USPRAWNIENIA) <= {"NN+HC", "GA+NN", "ILS+zastój"}:
        raise ValueError("Wybierz dwa różne warianty usprawnień zdefiniowane w skrypcie.")
    algorytmy = ("IHC", "SA", "TS", "GA", "NN", "Solver", "ILS", *USPRAWNIENIA)
    naglowki = ("Iteracyjna wspinaczka", "Symulowane wyżarzanie", "Tabu Search",
                "Algorytmy Genetyczne", "NN", "Solver", "Wybrana heurystyka",
                "Usprawnienie 1", "Usprawnienie 2")
    trasy = load_workbook(plik_tras, read_only=True, data_only=True)
    wynik = load_workbook(wzor)
    licznik = 0
    try:
        for n in (29, 48, 76, 127):
            if f"TSP{n}" not in trasy.sheetnames:
                print(f"TSP {n}: brak tej instancji w pliku tras, pomijam.")
                continue
            ark = wynik[f"TSP {n}"]
            if tuple(ark.cell(2, j).value for j in range(1, 10)) != naglowki:
                raise ValueError(f"TSP {n}: sprawdź nagłówki A2:I2 w szablonie.")
            D = wczytaj(n)
            dane = list(trasy[f"TSP{n}"].values)
      
            start = 7 if dane[5][1] == "Długość" else 5
            if len(dane) <= start + n or dane[start][1] != 1:
                raise ValueError(f"TSP {n}: nie rozpoznano układu pliku tras.")
            for j, alg in enumerate(algorytmy, 1):
                if alg not in dane[4]:
                    print(f"TSP {n}: brak wyniku {alg}. Kolumna {get_column_letter(j)} pozostaje pusta.")
                    continue
                kol = dane[4].index(alg)
                t = [r[kol] for r in dane[start:start+n]]
                if any(type(x) is not int for x in t) or dane[start+n][kol] != t[0]:
                    raise ValueError(f"TSP {n}, {alg}: nieprawidłowa trasa lub powrót.")
                koszt = sprawdz([x-1 for x in t], D)
                if start == 7 and abs(koszt - float(dane[5][kol])) > 1e-6:
                    raise ValueError(f"TSP {n}, {alg}: niezgodność kosztu z macierzą.")
                ark.cell(3, j).value = koszt
                ark.cell(3, j).number_format = "#,##0.0000"
               
                for i, miasto in enumerate(t, 4):
                    ark.cell(i, j).value = miasto
                    ark.cell(i, j).alignment = Alignment(horizontal="center")
                licznik += 1
        if not licznik:
            raise ValueError("Wybierz Najlepsze_trasy.xlsx utworzone przez ten skrypt.")
        cel = plik_tras.with_name("Najlepsze wyniki.xlsx")
        if cel.resolve() == wzor.resolve() or cel.resolve() == plik_tras.resolve() or cel.exists():
            cel = cel.with_stem("Najlepsze wyniki_" + datetime.now().strftime("%H%M%S_%f"))
        zapisz(wynik, cel)
        print(f"Zapisano {licznik} wyników z trasami. G = ILS, H = {algorytmy[7]}, I = {algorytmy[8]}.")
        print("Wypełniony szablon:", cel)
    finally:
        trasy.close()
        wynik.close()


def tylko_szablon():

    if len(sys.argv) > 2:
        plik = (KOD / sys.argv[2]).resolve()
    else:
        pliki = WYNIKI.glob("*/Najlepsze_trasy*.xlsx")
        plik = max(pliki, key=lambda p: p.stat().st_mtime_ns, default=None)
        if plik is None:
            raise SystemExit("Brak zapisanych tras w wyniki/projekt1. Najpierw uruchom obliczenia.")
    print("Odczytuję trasy z pliku:", plik)
    wypelnij_szablon(plik)


def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == "--szablon" and len(sys.argv) <= 3:
            tylko_szablon()
            return
        raise SystemExit("Uruchom bez argumentów lub z --szablon i opcjonalną ścieżką do pliku tras (względem projekt1/main.py).")
    if not (2 <= POWTORZENIA <= 300 and FINAL >= 2 and CYKLE_ILS >= 1):
        raise ValueError("Wybierz 2–300 powtórzeń, minimum 2 próby finałowe i dodatnią liczbę cykli.")
    uzyj_optuny = OPTUNA
    if uzyj_optuny:
        try:
            import optuna
        except ImportError:
            uzyj_optuny = False
            print("Brak pakietu optuna. Pomijam tylko strojenie SA. Instalacja: python -m pip install optuna")
 
    macierze = {}
    for n in MIASTA:
        try:
            macierze[n] = wczytaj(n)
        except FileNotFoundError:
            if n != 29 or len(MIASTA) == 1:
                raise
            print("Brak przykładu 29. Liczę właściwe instancje TSP.")

    raporty = {n: raporty_solvera(D) for n, D in macierze.items()}
    folder = WYNIKI / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    folder.mkdir(parents=True)
    print("Folder wyników:", folder, flush=True)
    serie = []
    try:
        for n, D in macierze.items():
            if raporty[n]:
                serie.append(raporty[n])
            for s in eksperymenty(D):
                serie.append(s)
                if s["etap"] == "Finał" and s["alg"] in ("IHC", "TS", "GA+NN"):
                    eksport(serie, folder)
            plik_tras = eksport(serie, folder)
            if uzyj_optuny:
                serie.extend(strojenie_sa(D))
                plik_tras = eksport(serie, folder)
    except KeyboardInterrupt:
        eksport(serie, folder)
        print("Przerwano. Zapisano wszystkie ukończone serie.")
        return
    except Exception:
        if serie:
            eksport(serie, folder)
        raise
    wypelnij_szablon(plik_tras)
    for n in macierze:
        wynik = min((s for s in serie if s["n"] == n and s["alg"] != "Solver"),
                    key=lambda s: s["minimum"])
        print(f"TSP {n}: {wynik['alg']}, minimum {wynik['minimum']:.4f}, seria {wynik['id']}")
    print("Gotowe. Pliki Excel:", folder)


if __name__ == "__main__":
    main()
