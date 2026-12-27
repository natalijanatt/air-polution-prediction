# Predviđanje dnevne koncentracije PM2.5 u gradovima

Projekat iz mašinskog učenja. Postupak, rezultati i diskusija su u svesci [projekat.ipynb](projekat.ipynb).

## Pokretanje

1. Potreban je Python 3.12. Biblioteke sa verzijama su u `requirements.txt`.

   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Preuzeti skup [Urban Air Pollution Challenge](https://www.kaggle.com/datasets/alexandrelemercier/urban-air-pollution-challenge) i staviti `Train.csv` i `Test.csv` u folder `data/`.
3. Otvoriti svesku i izvršiti sve ćelije redom. Pretrage u delovima 5 i 6 traju najduže i koriste do 12 procesa (`SLOW_N_JOBS`). Ako nema dovoljno memorije, taj broj treba smanjiti.

Skripta `obuci_zavrsne_modele.py` obučava samo dva završna modela iz dela 7, bez ponavljanja pretraga, i čuva ih u `modeli/`. Sveska te datoteke ne učitava.

## Podešavanja za ponavljanje eksperimenta

| Podešavanje | Vrednost |
|---|---|
| Seme (`RANDOM_STATE`) | 42 |
| Podela na trening i test | 20% gradova za test, 272 i 68 gradova |
| Validacija | `GroupKFold`, 5 podela po gradovima |
| Interval poverenja (7.6) | klaster-bootstrap po gradovima, 10 000 ponavljanja |
| Permutaciona važnost (8.2) | 10 grupa atributa, 5 ponavljanja, mešanje svih redova i mešanje unutar grada |
| Lokalni SHAP (8.5) | 32 referentna reda iz treninga, svih 1 024 podskupa od 10 grupa |
| Dani za lokalno objašnjenje (8.4) | za svaki smer dan sa najvećom manjom od dve apsolutne greške; kod izjednačenja prvi po `Place_ID X Date` |
| Dani za poređenje članova stackinga (8.6) | dva najveća razmaka procena, najviše jedan po gradu |

Na laptopu sa 20 logičkih jezgara permutacije u 8.2 su trajale od 2,5 do 5 minuta, dopunska provera dve kolone u 8.6 od pola minuta do jednog minuta, a SHAP od 15 do 45 sekundi.
