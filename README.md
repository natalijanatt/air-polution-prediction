# Predviđanje dnevnog nivoa PM2.5 u gradovima

[**Jupyter sveska sa rezultatima**](projekat.ipynb) · [Tekst zadatka](zadatak.md)

Koliko pouzdano možemo proceniti dnevni nivo PM2.5 u gradu bez merne stanice? Za svaki grad koristimo meteorološke i satelitske podatke za posmatrani dan i prethodne dane. Procena je moguća kada podaci za taj dan postanu dostupni.

## Rezultati

Na 6 011 primera iz 68 izdvojenih gradova najmanju srednju apsolutnu grešku (MAE) ima kombinacija četiri modela.

| Model | MAE na validaciji | MAE na testu |
|---|---:|---:|
| Medijana trening skupa | 34,24 | 30,93 |
| HistGradientBoosting (HGB) sa 81 atributom | 19,21 | 17,00 |
| Stacking (Extra Trees, HGB, MLP i KNN) | **18,21** | **15,80** |

Stacking smanjuje MAE za **7,1%** u odnosu na HGB. Razlika iznosi −1,20, uz 95% interval poverenja od −1,94 do −0,62. Oba modela propuštaju sva 23 ekstremna dana pri pragu 199.

Greške su izražene u jedinicama kolone `target`. Skala AQI je pretpostavka (deo 3.2). Iste izdvojene gradove analizirali smo i u prethodnoj verziji projekta, pa je za nezavisnu potvrdu potrebna provera na novim gradovima (deo 7.1).

## Pokretanje

Koristite Python 3.12. Preuzmite [Urban Air Pollution Challenge](https://www.kaggle.com/datasets/alexandrelemercier/urban-air-pollution-challenge) i smestite `Train.csv` i `Test.csv` u direktorijum `data/`. Sve komande pokreću se iz korena projekta.

**Linux i macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
```

**Instalacija i provere**

```bash
python -m pip install -r requirements.txt
python -m eksperimenti.provere
```

### Brza provera sveske

Pokrenite `jupyter lab`, otvorite kopiju sveske i u delu 0 postavite `TRIAL_RUN = True`. Izvršite sve ćelije redom. Proba koristi 30 gradova za obučavanje i osam za proveru, sve iz trening skupa. Služi za proveru koda. Rezultati opisani u tekstu odnose se na pun eksperiment.

### Ponavljanje punog eksperimenta

Sa podrazumevanim podešavanjem `TRIAL_RUN = False` pokrenite obuku, a zatim izvršite svesku u novom kernelu. Druga komanda upisuje rezultate u zasebnu datoteku.

```bash
python -m eksperimenti.nocni_prolaz pun --oznaka 2026-12-28
python -m eksperimenti.izvrsi_svesku projekat.ipynb projekat_izvrsen.ipynb
```

Obuka je na računaru sa procesorom i7-13700H i 16 GB memorije trajala oko osam sati. Sa sačuvanim rezultatima izvršavanje sveske trajalo je oko deset minuta. Sveska može i sama da obuči modele čiji rezultati nedostaju.

Rezultati se čuvaju lokalno u `modeli/istorija/<oznaka>/`. Oznaka mora odgovarati promenljivoj `RUN_LABEL` u delu 0. Posle prekida nastavite sa istom oznakom.

```bash
python -m eksperimenti.nocni_prolaz nastavak --oznaka 2026-12-28
```

Ako se promene podaci, `istorija.py`, podele ili verzije biblioteka, izaberite novu oznaku u komandi i u svesci.

## Podešavanja eksperimenta

| Korak | Podešavanje |
|---|---|
| Podela po gradovima | Seme 42, 272 grada za obuku i 68 za test |
| Validacija | `GroupKFold`, pet spoljašnjih podela i po pet unutrašnjih |
| Pokretni proseci | 3 i 21 kalendarski dan, uključujući posmatrani dan |
| Interval poverenja | Upareni klaster-bootstrap po gradovima, 10 000 ponavljanja |
| Prijava visokih vrednosti | Ciljne stope lažnih alarma od 3%, 5% i 10% među danima ispod 100 |
| Permutaciona važnost | 10 grupa atributa, pet ponavljanja, mešanje svih redova i mešanje unutar grada |
| Shapleyjeve vrednosti | 32 referentna reda iz trening skupa, svih 1 024 podskupa grupa |

[Priprema podataka i modeli](eksperimenti/istorija.py) · [Obučavanje i izbor modela](eksperimenti/prolaz.py) · [Metrike i intervali](eksperimenti/ocene.py) · [Provere](eksperimenti/provere.py)
