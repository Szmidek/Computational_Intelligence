import random
import statistics
import time
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill

MIASTA = [29, 48, 76, 127]
POWTORZENIA = 10
N = 100
G = 300
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dane"
RESULTS_DIR = BASE_DIR / "wyniki" / "laboratoria"


def wczytaj(n):
    nazwa = 'Przykład_TSP_29.xlsx' if n == 29 else f'Dane_TSP_{n}.xlsx'
    plik = DATA_DIR / nazwa
    if n == 29 and not plik.exists():
        plik = DATA_DIR / 'Przyklad_TSP_29.xlsx'
    if not plik.exists():
        raise FileNotFoundError(f'Brakuje {nazwa} w folderze {DATA_DIR}')

 
    skoroszyt = load_workbook(plik, data_only=True, read_only=True)
    try:
        for arkusz in skoroszyt:
            dane = list(arkusz.values)
            for r in range(len(dane) - n + 1):
                for c in range(len(dane[r]) - n + 1):
                    if dane[r][c] not in (0, None, '0', '-'):
                        continue
                    if dane[r][c+1] is None or dane[r+1][c] is None:
                        continue
                  
                    if list(dane[r][c+1:c+n+1]) == list(range(1, n+1)):
                        continue
                    D = []
                    for i in range(n):
                        wiersz = list(dane[r+i][c:c+n])
                        if len(wiersz) != n or wiersz[i] not in (0, None, '0', '-'):
                            break
                        wiersz[i] = 0
                        try:
                            liczby = [float(str(x).replace(',', '.')) for x in wiersz]
                        except ValueError:
                            break
                        if any(x <= 0 for j, x in enumerate(liczby) if j != i):
                            break
                        D.append(liczby)
                    if len(D) == n:
                        print(f'Wczytano {plik.name}, arkusz {arkusz.title}, '
                              f'początek {get_column_letter(c+1)}{r+1}', flush=True)
                        return D
    finally:
        skoroszyt.close()
    raise ValueError(f'{plik.name}: nie znaleziono pełnej macierzy {n} x {n}. '
                     'Sprawdź układ danych i czy formuły mają zapisane wyniki.')


def dlugosc(trasa, D):
    suma = 0
    for i in range(len(trasa) - 1):
        suma += D[trasa[i]][trasa[i+1]]
    suma += D[trasa[-1]][trasa[0]]  
    return suma


def ox(p1, p2, a, b):
    fragment = p1[a:b+1]
    dziecko = [None] * len(p1)
    dziecko[a:b+1] = fragment
    zajete = set(fragment)
    i = (b+1) % len(p1)
    for miasto in p2[b+1:] + p2[:b+1]:
        if miasto not in zajete:
            dziecko[i] = miasto
            i = (i+1) % len(p1)
    return dziecko


def pmx(p1, p2, a, b):
    dziecko = p2.copy()
    dziecko[a:b+1] = p1[a:b+1]
    mapa = {}
    for i in range(a, b+1):
        mapa[p1[i]] = p2[i]
    for i in range(len(p1)):
        if i < a or i > b:
            while dziecko[i] in mapa:
                dziecko[i] = mapa[dziecko[i]]
    return dziecko


def cx(p1, p2):
    dziecko = p2.copy()
    i = 0
    while True:
        dziecko[i] = p1[i]
        i = p1.index(p2[i])
        if i == 0:
            return dziecko


def mutacja(trasa, ruch):
    i, j = random.sample(range(len(trasa)), 2)
    if ruch == 'swap':
        trasa[i], trasa[j] = trasa[j], trasa[i]
    elif ruch == 'insert':
        trasa.insert(j, trasa.pop(i))
    else:  # invert
        a, b = sorted([i, j])
        trasa[a:b+1] = reversed(trasa[a:b+1])


def selekcja(populacja, koszty, metoda, k, s, ile):
 
    if metoda == 'turniej':
        rodzice = []
        for _ in range(ile):
            turniej = random.sample(range(N), k)
            rodzice.append(populacja[min(turniej)])
        return rodzice
    if metoda == 'ruletka':
        wagi = [1 / max(f, 0.000001) for f in koszty]
    elif metoda == 'ruletka2':
        najgorszy = max(koszty)
        epsilon = max(0.05 * (najgorszy - min(koszty)), 0.000001)
        wagi = [najgorszy - f + epsilon for f in koszty]
    else:  # ranking liniowy
        wagi = [(s - (2*s-2)*i/(N-1))/N for i in range(N)]
    return random.choices(populacja, weights=wagi, k=ile)


def ga(D, pm=0.2, pc=0.9, k=3, elita=2, metoda='turniej',
       krzyzowanie='OX', ruch='invert', s=1.5):
    miasta = list(range(len(D)))
    populacja = [random.sample(miasta, len(D)) for _ in range(N)]
    minimum = float('inf')

    for pokolenie in range(G+1):
        
        oceny = [(dlugosc(t, D), t) for t in populacja]
        oceny.sort(key=lambda para: para[0])
        if oceny[0][0] < minimum:
            minimum, najlepsza = oceny[0]
        if pokolenie == G:
            break

        populacja = [t for f, t in oceny]
        koszty = [f for f, t in oceny]
        nowa = populacja[:elita]
        rodzice = selekcja(populacja, koszty, metoda, k, s, 2*(N-elita))

        for i in range(0, len(rodzice), 2):
            p1, p2 = rodzice[i], rodzice[i+1]
            dziecko = p1.copy()
            if random.random() < pc:
                if krzyzowanie == 'CX':
                    dziecko = cx(p1, p2)
                else:
                    a, b = sorted(random.sample(range(len(D)), 2))
                    if krzyzowanie == 'OX':
                        dziecko = ox(p1, p2, a, b)
                    else:
                        dziecko = pmx(p1, p2, a, b)
            if random.random() < pm:
                mutacja(dziecko, ruch)
            assert sorted(dziecko) == miasta
            nowa.append(dziecko)
        populacja = nowa
    return minimum, najlepsza



def ils(D, adaptacja=False, mieszane=False):
    trasa = random.sample(range(len(D)), len(D))
    wynik = dlugosc(trasa, D)
    minimum, najlepsza = wynik, trasa
    zastoj = 0
    for _ in range(N*(G+1)-1):
        proba = trasa.copy()
        restart = zastoj >= 2*len(D)
        if restart:
            proba = najlepsza.copy()
            liczba = 2
            if adaptacja and wynik > minimum:
                liczba = 4
            for _ in range(liczba):
                mutacja(proba, 'swap')
        else:
            ruch = random.choice(['insert', 'invert']) if mieszane else 'invert'
            mutacja(proba, ruch)
        koszt = dlugosc(proba, D)
        if restart or koszt < wynik:
            trasa, wynik = proba, koszt
            zastoj = 0
        else:
            zastoj += 1
        if wynik < minimum:
            minimum, najlepsza = wynik, trasa
    return minimum, najlepsza


def eksperymenty(n, excel, D):

    plan = {
        'pm': [0.05, 0.2, 0.5, 0.9],
        'elita': [0, 1, 2, 5],
        'metoda': ['turniej', 'ruletka', 'ruletka2', 'ranking'],
        'krzyzowanie': ['brak', 'OX', 'PMX', 'CX']
    }
    if n != 29:
        plan['ILS'] = ['bazowy', 'adaptacja', 'mieszane', 'oba']

    tabela = excel['Podsumowanie']
    trasy = excel.create_sheet(f'TSP{n}')
    trasy.append(['Algorytm', 'Parametr', 'Wariant', 'Seed', 'Długość', 'Czas [s]']
                 + [f'Miasto {i}' for i in range(1, n+1)])
    trasy.freeze_panes = 'G2'
    naglowek(trasy)

    for parametr, wartosci in plan.items():
        for wartosc in wartosci:
            wyniki = []
            czasy = []
            alg = 'ILS' if parametr == 'ILS' else 'GA'
            for seed in range(1, POWTORZENIA+1):
                random.seed(seed)
                start = time.perf_counter()
                if parametr == 'ILS':
                    wynik, trasa = ils(D, wartosc in ['adaptacja', 'oba'],
                                       wartosc in ['mieszane', 'oba'])
                elif wartosc == 'brak':
                    wynik, trasa = ga(D, pc=0)
                else:
                    
                    wynik, trasa = ga(D, **{parametr: wartosc})
                czasy.append(time.perf_counter() - start)
                wyniki.append(wynik)
                miasta = [x+1 for x in trasa]
                assert sorted(miasta) == list(range(1, n+1))
                trasy.append([alg, parametr, wartosc, seed, wynik, czasy[-1]] + miasta)

            odch = statistics.stdev(wyniki) if len(wyniki) > 1 else None
            najlepszy_seed = wyniki.index(min(wyniki)) + 1
            tabela.append([n, alg, parametr, wartosc, min(wyniki), statistics.mean(wyniki),
                           max(wyniki), odch, statistics.mean(czasy), najlepszy_seed])
            print(n, parametr, wartosc, 'min =', min(wyniki), flush=True)

        
        tabela.auto_filter.ref = tabela.dimensions
        trasy.auto_filter.ref = trasy.dimensions
        excel.save(RESULTS_DIR / 'Lab3_wyniki.xlsx')


def naglowek(arkusz):
    for komorka in arkusz[1]:
        komorka.font = Font(bold=True, color='FFFFFF')
        komorka.fill = PatternFill('solid', fgColor='175269')
        arkusz.column_dimensions[komorka.column_letter].width = 17 if komorka.column <= 10 else 13


if __name__ == '__main__':
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    excel = Workbook()
    tabela = excel.active
    tabela.title = 'Podsumowanie'
    tabela.append(['TSP', 'Algorytm', 'Parametr', 'Wariant', 'Min', 'Średnia', 'Max',
                   'Odch. std', 'Czas śr. [s]', 'Najlepszy seed'])
    tabela.freeze_panes = 'E2'
    naglowek(tabela)
    macierze = {n: wczytaj(n) for n in MIASTA}
    for n in MIASTA:
        print('Zaczynam TSP', n, flush=True)
        eksperymenty(n, excel, macierze[n])
    print('Gotowe:', RESULTS_DIR / 'Lab3_wyniki.xlsx')
