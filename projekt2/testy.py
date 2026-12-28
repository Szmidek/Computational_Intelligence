import random
from pathlib import Path
from time import perf_counter

from projekt2.pfsp import losowe_dane, sprawdz
from projekt2.ts_ga_ig import ts, ga, ig
from projekt2.heurystyki import neh, ihc, sa, neh_hc
from projekt1.main import podsumuj, tabela, nowy_excel, zapisz


POWTORZENIA = 3
FINAL = 5
ZIARNA = range(1, POWTORZENIA + 1)
ZIARNA_FINAL = range(301,301 + FINAL)
WYNIKI = Path(__file__).resolve().parent.parent / "wyniki" / "projekt2"
RUCHY = ["swap", "insert", "invert"]
SORTOWANIA = ["suma_malejaco", "suma_rosnaco", 
             "najdluzsza_operacja", "losowo"]

STARTY = ["losowo", "NEH"]

ALGORYTMY = {"NEH": neh, "IHC": ihc, "SA": sa, "TS": ts,
             "GA": ga, "IG": ig, "NEH+HC": neh_hc, "SA+NEH": sa}

BAZY = {
    "NEH": dict(sortowanie="suma_malejaco"),
    "IHC": dict(rodzaj="insert", restarty=5, limit_krokow=100, probka=300),
    "SA": dict(rodzaj="insert", p0=0.8, alpha=0.97, L=100, epoki=150, start="losowo"),
    "TS": dict(rodzaj="insert", iteracje=200, tabu=10, probka=500, start="losowo"),
    "GA": dict(rodzaj="insert", selekcja="turniej", krzyzowanie="OX", pm=0.2,
               populacja=60, pokolenie=120, start="losowo"),
    "IG": dict(rodzaj="insert", usun=4, cykle=100, probka=200, start="losowo"),
    "NEH+HC": dict(sortowanie="suma_malejaco", rodzaj="insert",
                   limit_krokow=100, probka=300),
}
PLANY = {
    "NEH": dict(sortowanie=SORTOWANIA),
    "IHC": dict(rodzaj=RUCHY, restarty=[1, 3, 5, 10],
                limit_krokow=[10, 30, 60, 100], probka=[100, 300, 500, 1000]),
     "SA": dict(rodzaj=RUCHY, p0=[0.05, 0.2, 0.5, 0.8],
               alpha=[0.90, 0.95, 0.97, 0.99], L=[50, 100, 200, 400],
               epoki=[50, 100, 150, 300], start=STARTY),
    "TS": dict(rodzaj=RUCHY, iteracje=[50, 100, 200, 400],
               tabu=[5, 10, 20, 50], probka=[100, 300, 500, 1000], start=STARTY),
    "GA": dict(rodzaj=RUCHY, selekcja=["turniej", "ruletka", "ruletka2", "ranking"],
               krzyzowanie=["OX", "PMX", "CX"], pm=[0.05, 0.2, 0.5, 0.9],
               populacja=[30, 60, 90, 120], pokolenie=[60, 120, 180, 240], start=STARTY),
    "IG": dict(rodzaj=RUCHY, usun=[2, 4, 6, 8],
               cykle=[25, 50, 100, 200], probka=[100, 200, 500, 1000], start=STARTY),
    "NEH+HC": dict(sortowanie=SORTOWANIA, rodzaj=RUCHY,
                   limit_krokow=[10, 30, 60, 100], probka=[100, 300, 500, 1000]),
}

BAZY["SA+NEH"] = BAZY["SA"] | dict(start="NEH", p0=0.05)
PLANY["SA+NEH"] = dict(p0=[0.05, 0.2, 0.5, 0.8])

DLUZEJ = {
    "IHC": dict(restarty=20),
    "SA": dict(L=400, epoki=350),
    "TS": dict(iteracje=800),
    "GA": dict(pokolenie=400),
    "IG": dict(cykle=400),
    "SA+NEH": dict(L=400, epoki=350),
}

def przygotuj(P, ustawienia):
    parametry = ustawienia.copy()
    if "start" in parametry:
        if parametry["start"] == "NEH":
            parametry["start"] = neh(P)
        else:
            parametry["start"] = None
    return parametry

def zbadaj(P, alg, etap, ustawienia, ziarna = ZIARNA):
    proby = []
    for ziarno in ziarna:
        rng = random.Random(ziarno)
        start = perf_counter()
        parametry = przygotuj(P, ustawienia)
        t = ALGORYTMY[alg](P, rng, **parametry)
        sekundy = perf_counter() - start
        makespan = sprawdz(t,P)
        proby.append((ziarno,makespan,sekundy, [int(z) + 1 for z in t]))
    s = podsumuj(len(P), alg, etap, ustawienia, proby)
    print(f"{len(P):3} | {alg:6} | {etap:30} | min {s['minimum']} | "
          f"średnia {s['srednia']:.1f} | czas {s['czas']:.3f} s", flush=True)
    return s

def eksperymenty(P):
    serie = []
    for alg, plan in PLANY.items():
        baza = BAZY[alg]
        wzorzec = zbadaj(P, alg, "baza", baza)
        serie.append(wzorzec)
        najlepsze = baza.copy()
        for parametr, wartosci in plan.items():
            porownanie = [wzorzec]
            for w in wartosci:
                if w != baza[parametr]:
                    ustawienia = baza | {parametr: w}
                    seria = zbadaj(P, alg, f"{parametr}={w}", ustawienia)
                    serie.append(seria)
                    porownanie.append(seria)
            zwyciezca = min(porownanie, key=lambda s: s["srednia"])
            najlepsze[parametr] = zwyciezca["ustawienia"][parametr]
        najlepsze = najlepsze | DLUZEJ.get(alg, {})
        serie.append(zbadaj(P, alg, "Finał", najlepsze, ZIARNA_FINAL))
    return serie
                
def eksport(serie,nazwa):
    wiersze = []
    for s in serie:
        kolejnosc = " ".join(str(z) for z in s ["trasa"])
        wiersze.append([s["n"], s["alg"], s["minimum"], s["srednia"], 
                        s["maksimum"], s["odchylenie"], s["czas"], 
                        s["etap"],str(s["ustawienia"]), kolejnosc])
    naglowki = ["Zadania", "Algorytm", "Minimum", "Średnia", "Maksimum",
                "Odch. std.", "Czas śr. [s]", "Etap", "Ustawienia", "Kolejność"]
    ranking = sorted(wiersze, key=lambda w: (w[0], w[2], w[3]))
    wb = nowy_excel()
    tabela(wb, "Ranking", "PFSP serie od najlepszego makespanu", naglowki, ranking)
    tabela(wb, "Parametry", "PFSP wpływ parametrów, kolejność jak w testach", naglowki, wiersze)
    WYNIKI.mkdir(parents=True, exist_ok=True)
    return zapisz(wb,WYNIKI / nazwa)







if __name__ == "__main__":
    P = losowe_dane(20, 5, 1)
    sprawdz(ts(P, random.Random(1)), P)

    start = perf_counter()
    serie = eksperymenty(P)
    print("Liczba serii:", len(serie))
    print("Czas całości:", round(perf_counter() - start, 1), "s")

    najlepsza = min(serie, key=lambda s: s["srednia"])
    print("Najlepsza średnia:", najlepsza["alg"], najlepsza["etap"], najlepsza["srednia"])
    print("Kolejność:", najlepsza["trasa"])
    for s in serie:
        if s["etap"] == "Finał":
            print(s["alg"], s["minimum"], s["srednia"], s["ustawienia"])
    plik = eksport(serie, "Proba_losowa_dane.xlsx")
    print("Zapisano do pliku:", plik)