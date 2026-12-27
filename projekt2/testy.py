import random
from pathlib import Path
from time import perf_counter

from projekt2.pfsp import losowe_dane, sprawdz
from projekt2.ts_ga_ig import ts, ga, ig
from projekt2.heurystyki import neh, ihc, sa, neh_hc
from projekt1.main import podsumuj, tabela, nowy_excel, zapisz


POWTORZENIA = 3
WYNIKI = Path(__file__).resolve().parent.parent / "wyniki" / "projekt2"
RUCHY = ["swap", "insert", "invert"]
SORTOWANIA = ["suma_malejaco", "suma_rosnaco", 
             "najdluzsza_operacja", "losowo"]

ALGORYTMY = {"NEH": neh, "IHC": ihc, "SA": sa,"TS": ts, 
             "GA": ga, "IG": ig, "NEH+HC": neh_hc}

BAZY = {
    "NEH": dict(sortowanie="suma_malejaco"),
    "IHC": dict(rodzaj="insert", restarty=5, limit_krokow=100, probka=300),
    "SA": dict(rodzaj="insert", p0=0.8, alpha=0.97, L=100, epoki=150),
    "TS": dict(rodzaj="insert", iteracje=200, tabu=10, probka=500),
    "GA": dict(rodzaj="insert", selekcja="turniej", krzyzowanie="OX", pm=0.2,
               populacja=60, pokolenie=120),
    "IG": dict(rodzaj="insert", usun=4, cykle=100, probka=200),
    "NEH+HC": dict(sortowanie="suma_malejaco", rodzaj="insert",
                   limit_krokow=100, probka=300),
}
PLANY = {
    "NEH": dict(sortowanie=SORTOWANIA),
    "IHC": dict(rodzaj=RUCHY, restarty=[1, 3, 5, 10],
                limit_krokow=[10, 30, 60, 100], probka=[100, 300, 500, 1000]),
    "SA": dict(rodzaj=RUCHY, p0=[0.5, 0.7, 0.8, 0.9],
               alpha=[0.90, 0.95, 0.97, 0.99], L=[50, 100, 200, 400],
               epoki=[50, 100, 150, 300]),
    "TS": dict(rodzaj=RUCHY, iteracje=[50, 100, 200, 400],
               tabu=[5, 10, 20, 50], probka=[100, 300, 500, 1000]),
    "GA": dict(rodzaj=RUCHY, selekcja=["turniej", "ruletka", "ruletka2", "ranking"],
               krzyzowanie=["OX", "PMX", "CX"], pm=[0.05, 0.2, 0.5, 0.9],
               populacja=[30, 60, 90, 120], pokolenie=[60, 120, 180, 240]),
    "IG": dict(rodzaj=RUCHY, usun=[2, 4, 6, 8],
               cykle=[25, 50, 100, 200], probka=[100, 200, 500, 1000]),
    "NEH+HC": dict(sortowanie=SORTOWANIA, rodzaj=RUCHY,
                   limit_krokow=[10, 30, 60, 100], probka=[100, 300, 500, 1000]),
}


if __name__ == "__main__":
    P = losowe_dane(20, 5, 1)
    for alg in ALGORYTMY:
        t = ALGORYTMY[alg](P, random.Random(1), **BAZY[alg])
        ile = 1
        for parametr, wartosci in PLANY[alg].items():
            if BAZY[alg][parametr] not in wartosci:
                print("BRAK WARTOŚCI BAZOWEJ:", alg, parametr)
            ile += len(wartosci) - 1
        print(alg, "makespan:", sprawdz(t, P), "| ustawień do sprawdzenia:", ile)