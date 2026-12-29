# Predviđanje dnevnog nivoa PM2.5 u gradovima

Projekat iz mašinskog učenja. Postupak, rezultati i diskusija su u svesci [projekat.ipynb](projekat.ipynb).

Za pregled rezultata dovoljno je otvoriti svesku na GitHubu ili preuzeti [zbirne ocene finalnih modela (CSV)](rezultati-2026-12-28.csv). Za ponovno izvršavanje izaberi jedan od dva postupka ispod.

## Pokretanje

1. Za sačuvane modele potreban je Python **3.12.10**. Proveri verziju u aktivnom okruženju. Primer za Windows PowerShell je ispod.

   ```
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version
   python -m pip install -r requirements.txt nbclient==0.11.0
   ```

2. Stavi svoju kopiju fajlova `Train.csv` i `Test.csv` u `data/`. Skup potiče sa [takmičenja Urban Air Pollution Challenge](https://zindi.africa/competitions/zindiweekendz-learning-urban-air-pollution-challenge). [Verzija korišćena u projektu](https://www.kaggle.com/datasets/alexandrelemercier/urban-air-pollution-challenge) mora odgovarati sačuvanim rezultatima. Poštuj pravila pristupa i deljenja izvornog skupa. Ulazne podatke i paket modela čuvaj privatno.

### Pokretanje sa sačuvanim rezultatima

Ako već imaš kompletan folder `modeli/istorija/2026-12-28/`, odmah otvori svesku. Na novom računaru prvo uvezi paket koji si dobio od autora uz odobren pristup. Paket sadrži modele i predikcije, a ulazni CSV fajlovi se obezbeđuju zasebno.

* Za link koji zahteva prijavu, preuzmi originalni ZIP kroz pregledač, sačuvaj ga kao `modeli/rezultati-2026-12-28.zip` i pokreni `python -m eksperimenti.preuzmi_rezultate`. Za drugu lokaciju dodaj `--zip "putanja/do/paketa.zip"`.
* Ako imaš direktan privatni HTTPS link do ZIP fajla, pokreni `python -m eksperimenti.preuzmi_rezultate --preuzmi` i unesi link kada ga terminal zatraži.

Pokreni komandu iz korena projekta pre prvog izvršavanja sveske. Proverava se SHA-256 originalnog ZIP paketa, zatim podaci, kod, podele i verzije biblioteka. Postojeći folder ostaje netaknut. Učitavaj samo proverene modele jer `joblib` može izvršiti kod.

Otvori `projekat.ipynb`, izaberi kernel iz `.venv` i klikni **Run All**. Oznaka u delu 3.10 je `RUN_LABEL = "2026-12-28"`.

### Pokretanje od početka

1. Obučiti sve modele (na Windowsu prvo `set PYTHONUTF8=1`, a u PowerShellu `$env:PYTHONUTF8=1`). Probni prolaz radi na malom broju trening gradova i proverava ceo postupak za nekoliko minuta.

   ```
   python -m eksperimenti.provere
   python -m eksperimenti.nocni_prolaz proba --oznaka proba
   python -m eksperimenti.nocni_prolaz pun --oznaka 2026-12-28
   ```

2. Izvršiti svesku od prve ćelije. `RUN_LABEL` u delu 3.10 mora da bude ista oznaka.

   ```
   python -m eksperimenti.izvrsi_svesku projekat.ipynb projekat_izvrsen.ipynb
   ```

**Nastavak posle prekida.** Ista oznaka, režim `nastavak`. Završeni poslovi se preskaču, a nedovršeni i oštećeni računaju ponovo. Ako se promene podaci, `istorija.py`, podele ili verzije biblioteka, potrebna je nova oznaka.

```
python -m eksperimenti.nocni_prolaz nastavak --oznaka 2026-12-28
```

Opcija `--rok 6` ograničava trajanje na šest sati i po potrebi izostavlja dopunska poređenja. Broj procesa zavisi od slobodne memorije (najviše 3 procesa sa po 4 niti ili 5 procesa sa jednom).

Pun prolaz je na laptopu sa procesorom i7-13700H i 16 GB memorije trajao oko osam sati čistog rada. Najviše vremena traži SVR. Slobodna memorija i režim napajanja mnogo utiču na brzinu.

Rezultati, uključujući predikcije stackinga, čuvaju se u `modeli/istorija/<oznaka>/`. Pre izvršavanja cele sveske potreban je završen pun prolaz ili uvezen paket jer sveska čita već sačuvani izbor finalista iz `izbor.json`.

## Kod

| Datoteka | Sadržaj |
|---|---|
| [istorija.py](eksperimenti/istorija.py) | Atributi, podele, modeli, RFE i stacking |
| [ocene.py](eksperimenti/ocene.py) | Metrike, intervali, pragovi upozorenja i epizode |
| [prolaz.py](eksperimenti/prolaz.py), [nocni_prolaz.py](eksperimenti/nocni_prolaz.py) | Obučavanje svih kandidata, čuvanje rezultata i nastavak |
| [provere.py](eksperimenti/provere.py) | Provere na malim izmišljenim primerima |
| [izvrsi_svesku.py](eksperimenti/izvrsi_svesku.py) | Izvršavanje sveske u novom kernelu |

`osnova.py`, `obucavanje.py`, `rezultati.py` i [REZULTATI.md](eksperimenti/REZULTATI.md) pripadaju **prethodnom eksperimentu** sa istorijom, koji je rađen na Linuxu. Sveska ih ne koristi.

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
