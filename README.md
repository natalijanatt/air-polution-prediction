# Predviđanje dnevnog nivoa PM2.5 u gradovima

Projekat iz mašinskog učenja. Postupak, rezultati i diskusija su u svesci [projekat.ipynb](projekat.ipynb), a tekst zadatka u [zadatak.md](zadatak.md).

Koliko pouzdano možemo proceniti dnevni nivo PM2.5 u gradu bez merne stanice? Za svaki grad koristimo meteorološke i satelitske podatke za posmatrani dan i prethodne dane. Procena je moguća kada podaci za taj dan postanu dostupni.

## Rezultati

Na 6 011 primera iz 68 izdvojenih gradova najmanju srednju apsolutnu grešku (MAE) ima kombinacija četiri modela.

| Model | MAE na validaciji [AQI] | MAE na testu [AQI] |
|---|---:|---:|
| Medijana trening skupa | 34,24 | 30,93 |
| HistGradientBoosting (HGB) sa 81 atributom | 19,21 | 17,00 |
| Stacking (Extra Trees, HGB, MLP i KNN) | **18,21** | **15,80** |

Stacking smanjuje MAE za **7,1%** u odnosu na HGB. Razlika iznosi −1,20 AQI, uz 95% interval poverenja od −1,94 do −0,62. Oba modela propuštaju sva 23 ekstremna dana pri pragu od 199 AQI.

Izvor ne navodi jedinicu ciljne promenljive. Raspored vrednosti ukazuje na skalu AQI (deo 3.2). Iste izdvojene gradove analizirali smo i u prethodnoj verziji projekta, pa je za nezavisnu potvrdu potrebna provera na novim gradovima (deo 7.3).

Za pregled rezultata dovoljno je otvoriti svesku na GitHubu ili preuzeti [zbirne ocene finalnih modela (CSV)](rezultati-2026-12-28.csv). Za ponovno izvršavanje izaberi jedan od dva postupka ispod.

## Pokretanje

1. Za sačuvane modele potreban je Python **3.12.10**. Proveri verziju u aktivnom okruženju. Sve komande se pokreću iz korena projekta.

   **Windows (PowerShell)**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   $env:PYTHONUTF8 = "1"
   ```

   **Linux i macOS**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   **Instalacija**

   ```
   python --version
   python -m pip install -r requirements.txt
   ```

2. Stavi svoju kopiju fajlova `Train.csv` i `Test.csv` u `data/`. Skup potiče sa [takmičenja Urban Air Pollution Challenge](https://zindi.africa/competitions/zindiweekendz-learning-urban-air-pollution-challenge). [Verzija korišćena u projektu](https://www.kaggle.com/datasets/alexandrelemercier/urban-air-pollution-challenge) mora odgovarati sačuvanim rezultatima. Poštuj pravila pristupa i deljenja izvornog skupa. Ulazne podatke čuvaj privatno.

### Pokretanje sa sačuvanim rezultatima

Ako već imaš kompletan folder `modeli/istorija/2026-12-28/`, odmah otvori svesku. Na novom računaru tog foldera nema, pa prvo obuči modele (Pokretanje od početka).

Otvori `projekat.ipynb`, izaberi kernel iz `.venv` i klikni **Run All**. Oznaka `RUN_LABEL` u delu 0 je `"2026-12-28"`.

### Brza provera sveske

Otvori kopiju sveske, u delu 0 postavi `TRIAL_RUN = True` i izvrši sve ćelije redom. Proba koristi 30 gradova za obučavanje i osam za proveru, sve iz trening skupa. Služi samo za proveru koda, a rezultati opisani u tekstu odnose se na pun eksperiment.

### Pokretanje od početka

1. Obučiti sve modele. Probni prolaz radi na malom broju trening gradova i proverava ceo postupak za nekoliko minuta.

   ```
   python -m eksperimenti.provere
   python -m eksperimenti.nocni_prolaz proba --oznaka proba
   python -m eksperimenti.nocni_prolaz pun --oznaka 2026-12-28
   ```

2. Izvršiti svesku od prve ćelije. `RUN_LABEL` u delu 0 mora da bude ista oznaka.

   ```
   python -m eksperimenti.izvrsi_svesku projekat.ipynb projekat_izvrsen.ipynb
   ```

**Nastavak posle prekida.** Ista oznaka, režim `nastavak`. Završeni poslovi se preskaču, a nedovršeni i oštećeni računaju ponovo. Ako se promene podaci, `istorija.py`, podele ili verzije biblioteka, potrebna je nova oznaka.

```
python -m eksperimenti.nocni_prolaz nastavak --oznaka 2026-12-28
```

Opcija `--rok 6` ograničava trajanje na šest sati i po potrebi izostavlja dopunska poređenja. Broj procesa zavisi od slobodne memorije (najviše 3 procesa sa po 4 niti ili 5 procesa sa jednom).

Pun prolaz je na laptopu sa procesorom i7-13700H i 16 GB memorije trajao oko osam sati čistog rada. Najviše vremena traži SVR. Slobodna memorija i režim napajanja mnogo utiču na brzinu.

Rezultati, uključujući predikcije stackinga, čuvaju se u `modeli/istorija/<oznaka>/`. Pre izvršavanja cele sveske potreban je završen pun prolaz jer sveska čita već sačuvani izbor finalista iz `izbor.json`.

## Kod

| Datoteka | Sadržaj |
|---|---|
| [istorija.py](eksperimenti/istorija.py) | Atributi, podele, modeli, RFE i stacking |
| [ocene.py](eksperimenti/ocene.py) | Metrike, intervali, pragovi upozorenja i epizode |
| [prolaz.py](eksperimenti/prolaz.py), [nocni_prolaz.py](eksperimenti/nocni_prolaz.py) | Obučavanje svih kandidata, čuvanje rezultata i nastavak |
| [provere.py](eksperimenti/provere.py) | Provere na malim izmišljenim primerima |
| [izvrsi_svesku.py](eksperimenti/izvrsi_svesku.py) | Izvršavanje sveske u novom kernelu |

## Podešavanja za ponavljanje eksperimenta

| Podešavanje | Vrednost |
|---|---|
| Seme (`RANDOM_STATE`) | 42 |
| Podela na trening i test | 20% gradova za test, 272 i 68 gradova |
| Validacija | `GroupKFold`, 5 spoljašnjih i 25 unutrašnjih podela po gradovima |
| Istorijski prozori | 3 i 21 kalendarski dan, uključujući posmatrani |
| Pragovi upozorenja (7.6) | 3%, 5% i 10% lažnih alarma među danima ispod 100 AQI |
| Interval poverenja (7.3) | klaster-bootstrap po gradovima, 10 000 ponavljanja |
| Permutaciona važnost (8.2) | 10 grupa atributa, 5 ponavljanja, mešanje svih redova i mešanje unutar grada |
| Lokalni SHAP (8.5) | 32 referentna reda iz treninga, svih 1 024 podskupa od 10 grupa |
| Dani za lokalno objašnjenje (8.4) | za svaki smer dan sa najvećom manjom od dve apsolutne greške; kod izjednačenja prvi po `Place_ID X Date` |
| Dani za poređenje članova stackinga (8.6) | dva najveća razmaka procena, najviše jedan po gradu |

Kada postoje sačuvani rezultati, cela sveska se na istom laptopu izvršava za oko deset minuta. Od toga permutacije u 8.2 traju od 4,5 do 7 minuta, dopunske permutacije u 8.6 manje od jednog minuta, a SHAP oko pola minuta.
