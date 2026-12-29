# Analiza projekta o dnevnim vrednostima PM2.5

> **Ovaj dokument se odnosi na prethodnu verziju projekta**, u kojoj su završni modeli koristili 76 atributa posmatranog dana. Brojevi delova i rezultati ne odgovaraju sadašnjoj svesci. Aktuelni rezultati su u [projekat.ipynb](projekat.ipynb), a uputstvo za pokretanje u [README.md](README.md).
>
> Skripte `provera_optimizacije.py` i `obuci_zavrsne_modele.py` su u međuvremenu obrisane. Mogu se naći u Git istoriji, u commit-ima `0a8ede1` i `27c2b3b`.

## Zaključak za predaju

Sveska [projekat.ipynb](projekat.ipynb) pokriva glavne zahteve iz [zadatka](zadatak.md). Najvažnije dopune su preciznije tumačenje skale cilja, provera efekta uklanjanja četiri reda i dokumentovano izvršavanje sveske od početka do kraja. Za poboljšanje modela najveći izmereni dobitak donose vremenski prozori nad dostupnim ulazima iz istog grada.

## Šta je dobro rešeno

| Zahtev | Gde je obrađen | Ocena |
|---|---|---|
| Izvor, primer, cilj i namena | 1 | Jasan je scenario procene za grad bez stanice. Dopuniti izvor i proveru jedinice. |
| Izdvajanje testa | 2 | Podela po gradovima odgovara cilju. Test obuhvata 68 gradova i 6 011 redova. |
| Analiza podataka i curenje | 3 | Analiza koristi trening. Izbačene su četiri nedostupne kolone stanice, identifikatori i sirov datum. Pravilo filtriranja cilja zaslužuje proveru osetljivosti. |
| MAE, referentni model, pojedinačni algoritmi i boosting | 4–5 | Metrika je izabrana pre poređenja i ima dobro obrazloženje. SVR, KNN i MLP obrađeni su i posle početnog poređenja. |
| Validacija i stacking | 4.9, 5.7, 6.8 | Unutrašnje predikcije za metamodel čuvaju granice gradova. Izbor hiperparametara i sastava ansambla koristi rezultate istih spoljašnjih podela. |
| Redukcija | 6 | Poređenje na istim podelama obuhvata broj atributa, grešku, stabilnost i interpretabilnost. Najveća korist je kod KNN-a. |
| Završna evaluacija | 7 | Upareni klaster-bootstrap po gradovima čuva zavisnost dana u gradu. Zaključak o intervalu koji uključuje nulu je ispravan. |
| Interpretacija i diskusija | 8 | Grupne permutacije i lokalni Shapleyjevi doprinosi obuhvataju oba modela. Posebno je korisno razdvajanje greške nivoa od greške promene. |
| Ponovljivost | README, requirements, skripta | Postoje uputstvo i fiksirani parametri. Sačuvani izlazi ne potvrđuju jedan neprekinut prolaz kroz sve ćelije. |

## Šta bih ispravio pre predaje

### 1. Razjasniti šta predstavlja jedna jedinica greške

[Zindi opis skupa](https://zindi.world/competitions/zindiweekendz-learning-urban-air-pollution-challenge/data) predstavlja cilj kao dnevnu srednju koncentraciju. [WAQI dokumentacija dnevnih podataka](https://aqicn.org/data-platform/covid19/) opisuje medijanu vrednosti indeksa AQI i navodi da su podaci preračunati na američku skalu. To je razlog za proveru porekla konkretne [Kaggle verzije](https://www.kaggle.com/datasets/alexandrelemercier/urban-air-pollution-challenge). Sama sličnost kolona ne potvrđuje da je taj izvoz identičan skupu WAQI.

Postoji i direktna provera u lokalnom trening skupu, pre uklanjanja četiri reda. Ako su minimum, maksimum i broj merenja tačni i odnose se na iste vrednosti, najmanji mogući prosek dobija se kada su sva merenja osim jednog jednaka minimumu, a preostalo maksimumu. Analogno važi za najveći prosek.

```python
lo, hi, n = train["target_min"], train["target_max"], train["target_count"]
y = train["target"]
two = (n == 2) & (lo < hi)
outside = (y < lo + (hi - lo) / n - 0.5) | (y > hi - (hi - lo) / n + 0.5)
print(two.sum(), (two & (y == lo)).sum(), outside.sum())  # 11, 11, 85
```

U svih 11 slučajeva sa dva različita merenja cilj je manja vrednost. Na primer, za 117 i 123 upisano je 117, dok je prosek 120. Čak i uz toleranciju od pola jedinice za zaokruživanje cilja, 85 redova izlazi iz mogućeg raspona proseka. Ova provera ne utvrđuje jedinicu niti dokazuje kvar senzora.

Predlog za deo 1.2 dok se ne potvrdi izvorna skala

> Procenjujemo dnevnu vrednost PM2.5 iz kolone `target` za grad bez dostupnih merenja sa stanice. Koristimo meteorološke i satelitske podatke za posmatrani dan kada oni postanu dostupni. Način agregacije i fizička jedinica nisu nezavisno potvrđeni za ovaj izvoz, pa greške izražavamo u jedinicama ciljne promenljive. Pragovi 100 i 199 služe za analizu ovog skupa.

Ovo uskladiti u tekstu, tabelama i oznakama osa. Ne pretvarati `target` u drugu skalu bez potvrde. Promena oznake ne menja izračunate MAE vrednosti. Promena same skale zahtevala bi novu evaluaciju. Korisno je dodati i da je procena namenjena okvirnom poređenju nivoa u gradovima bez stanica nakon dostupnosti podataka za dan.

### 2. Proveriti osetljivost na filtriranje cilja

U delu 3.3 se pre validacije uklanjaju četiri dana iz grada `426FKUG`. Zato nijedna validaciona procena nije ocenjena na njima, dok je završni test ostao celovit. Pravilo koristi cilj i `target_max`, ali te kolone ne ulaze u model. Ovo utiče na populaciju za ocenjivanje, a ne znači da je model dobio nedostupnu informaciju kao atribut.

U dopunskoj proveri sačuvao sam isti raspored gradova po podelama i vratio sva četiri reda u pripadajuću validaciju. Poredio sam isti HGB sa 400 iteracija iz narednog eksperimenta, sa filtriranjem trening dela podele i bez njega.

| Redovi na kojima je model ocenjen | Filtriran trening | Svi trening redovi |
|---|---:|---:|
| Sva 24 546 reda | 22,1366 | 22,1489 |
| 24 542 reda bez četiri sumnjiva | 22,0134 | 22,0257 |

Na istim primerima filtriranje treninga smanjuje MAE za svega 0,0123. Samo izostavljanje četiri teška primera iz ocenjivanja smanjuje MAE za oko 0,123. Razlika je važna pri obrazlaganju čišćenja. Isti efekat nije izmeren za završni stacking. Preporuka je zadržati sve validacione redove, a u tekstu i ispisima koristiti izraz „sumnjiva merenja“. Za poređenje atributa u nastavku zadržano je originalno filtriranje iz sveske.

### 3. Razdvojiti izbor modela od nepristrasne ocene

Svih pet spoljašnjih i 25 unutrašnjih podela prošlo je proveru razdvojenosti gradova. Metamodel dobija predikcije modela koji nisu obučavani na odgovarajućem gradu. Imputacija, skaliranje i RFE su u toku obučavanja unutar podele.

Parametri, transformacija cilja, izbor atributa i sastav stackinga ipak su izabrani na istih pet podela na kojima su prikazani validacioni rezultati. Provere u 5.6 i 6.7 mere stabilnost izbora. Za procenu kompletnog postupka izbora, sve te odluke treba doneti ponovo unutar trening dela svake spoljašnje podele. To bi bilo skupo za ceo projekat. Za nastavak je dovoljno unapred ograničiti poređenje na nekoliko kandidata.

Prvobitno završno poređenje ima odvojen test. Pošto je test već analiziran u delovima 7 i 8, poboljšanja osmišljena posle te analize treba prikazati kao naknadne validacione eksperimente. Za novu nezavisnu potvrdu potreban je dodatni označen skup gradova ili perioda. Zvanični `Test.csv` nema cilj.

### 4. Pripremiti svesku za ponavljanje

- Svih 101 kodnih ćelija prolazi Python sintaksnu proveru. Obe ćelije u 3.9 imaju izlaze bez broja izvršavanja. Posle broja 52 dolazi 55. To samo po sebi ne dokazuje grešku, ali pred predaju treba sačuvati čist prolaz kroz celu svesku.
- U 5.5 je `best_of_30` ručno upisan, a u 6.8 i 7.2 provere očekuju konkretne pobednike. Ako se poredak promeni, izvršavanje može stati. Za ponavljanje postojećeg rada korisno je da se odstupanje vidi. Za nove eksperimente izdvojiti pretragu i sačuvati izabrane parametre zajedno sa verzijama paketa i rasporedom gradova.
- `obuci_zavrsne_modele.py` čita definicije iz sveske preko AST-a i ručno ponavlja pobedničke parametre. Posle promene modela proveriti i skriptu. Vredi u README dodati verzije `joblib` i `threadpoolctl` korišćene pri reprodukciji, parametre paralelizacije i očekivano trajanje celog postupka.
- `make_xy` radi sa označenim podacima. Poziv sa zvaničnim `Test.csv` daje `KeyError` za pet kolona stanice. Za primenu izdvojiti funkciju `make_X` koja proverava prisustvo svih potrebnih ulaza i bira ih po imenima u redosledu treninga. Čitanje cilja ostaviti za označene skupove. Predikcije za zvanični test nisu zahtev zadatka.

## Koliko je ubedljiva prednost stackinga

Ponovno računanje iz dva sačuvana modela daje iste završne rezultate kao deo 7. Validacione vrednosti u prvoj koloni preuzete su iz sveske. Test i prosek po gradovima računati su iz predikcija nad 6 011 redova.

| Model | Validacioni MAE | Test MAE | MAE uz jednaku težinu gradova | Medijana apsolutne greške | P95 apsolutne greške | R² na testu |
|---|---:|---:|---:|---:|---:|---:|
| Medijana treninga | 34,24 | 30,93 | — | — | — | — |
| HGB, log, RFE 40 | 21,51 | 19,27 | 19,36 | 12,63 | 62,37 | 0,498 |
| Stacking | 20,85 | 18,93 | 18,89 | 13,11 | 57,81 | 0,553 |

Razlika MAE (stacking − HGB) iznosi −0,338. Upareni bootstrap sa 10 000 ponavljanja daje 95% interval [−1,606, 0,858]. Oba modela znatno poboljšavaju stalnu procenu. Nema dovoljno dokaza da je jedan ukupno bolji. HGB ima manju grešku u 35 gradova, a stacking u 33. Razlika u korist stackinga poraste na 0,467 kada svi gradovi imaju jednaku težinu.

**Osetljivost na izbor gradova.** Iz obračuna sam redom izostavljao po jedan od 68 gradova, bez ponovne obuke. Razlika ostaje negativna u svih 68 provera, ali je raspon od −0,496 do −0,044. Kada izostavimo `NJ1G8AW`, prednost stackinga je samo 0,044. U tom gradu stacking smanjuje MAE za 18,85 tokom 94 dana. Grad treba zadržati. Provera otkriva koliko na ukupnu prednost utiče jedna lokacija.

Provera se može ponoviti posle dela 7.6

```python
by_city = difference.groupby(groups_test).agg(["sum", "size", "mean"])
without_one = (difference.sum() - by_city["sum"]) / (len(difference) - by_city["size"])
print(without_one.min(), without_one.max(), without_one.idxmax())
print(city_table[["MAE HGB", "MAE Stacking"]].mean())
```

**Praktičan izbor.** Za procenu tipičnog dana HGB ima manju medijanu apsolutne greške i jednostavnije obučavanje. U kratkom merenju posle zagrevanja, prosečno vreme tri poziva `predict` za jedan pripremljeni red bilo je oko 30 ms za HGB i 149 ms za stacking. Za paket od 100 redova iznosilo je oko 55 i 159 ms ukupno. Merenje uključuje korake sačuvanog modela, bez čitanja CSV-a. Zbog malog broja ponavljanja i drugih aktivnih procesa vremena su orijentaciona.

**Visoke vrednosti.** Za prag 100 stacking ima 111 pogodaka više uz 96 dodatnih lažnih alarma. Prag 199 oba modela propuštaju u svih 23 slučaja. Čak 17 slučajeva dolazi iz istog grada. Za odluke o prekoračenju korisnije bi bilo uporediti odziv uz isti dozvoljen broj lažnih alarma. Prag za prijavu birati na unutrašnjim validacionim predikcijama i oceniti na drugim gradovima. Prag na stvarnom ishodu ostaje 100.

**Dnevna promena.** Predviđanje promene jednake nuli ima MAE 14,6, a izračunate promene HGB-a i stackinga 18,1 i 17,9. To je poređenje promena. Ne opravdava unošenje prethodnog PM2.5 u model za lokaciju bez stanice. U delu 3.4 korelacija 0,85 odnosi se na prethodni raspoloživi zapis. Postoji 125 razmaka dužih od dana u nekorigovanom treningu. Kada se zadrže samo susedni datumi, korelacija je 0,847, pa zaključak ostaje isti.

## Eksperiment sa istorijom vremenskih i satelitskih podataka

Skripta `provera_optimizacije.py` (obrisana, vidi napomenu na početku) koristi samo trening gradove za obuku, biranje ulaza i računanje metrika. Pokreće se iz korena projekta u Python okruženju iz README-a.

```powershell
python provera_optimizacije.py
python provera_optimizacije.py --filter
```

Poređenje koristi fiksni HGB sa 400 iteracija, najviše 63 lista, stopom učenja 0,1, najmanje 20 primera u listu, L2 kaznom 10 i udelom atributa 0,3. Transformacija cilja je `log1p` i standardizacija. Imputacija medijanom uči se posebno na trening delu svake podele. Nema RFE ni ranog zaustavljanja. Manji broj stabala olakšava kontrolisano poređenje ulaza. Ovo nije konfiguracija završnog HGB-a iz sveske.

1. **Tekući dan** koristi postojećih 76 atributa.
2. **Brzina vetra** dodaje dužinu vektora vetra iz komponenti u i v, ukupno 77 atributa.
3. **Istorija** za šest meteoroloških veličina, brzinu vetra i sedam glavnih satelitskih merenja bez CH4 dodaje 3-dnevni i 21-dnevni prosek i odstupanje tekućeg dana od 21-dnevnog proseka. Ukupno ima 119 atributa.
4. **Izglađivanje** dodatno proverava efekat zamene dnevne procene prosekom raspoloživih procena za tekući i prethodna dva dana istog grada.

Prozori koriste kalendarske dane do posmatranog datuma uključujući taj datum. Ne koriste buduće vrednosti, druga mesta, prethodni PM2.5 ni podatke sa stanice. Ako nema celog prozora, koristi se dostupni deo. Proseci ulaza nastaju pre izbacivanja četiri reda da odluka zasnovana na cilju ne određuje dostupnost njihovih ulaza narednih dana. Pošto svi redovi jednog grada idu u istu podelu, podaci iz validacionog grada ne prelaze u trening. Ova varijanta zahteva arhivu meteoroloških i satelitskih podataka za grad. Ako je dostupan samo jedan red, dobitak iz istorije ne može se očekivati.

### Rezultati na originalnim podelama

Glavni rezultat je aritmetička sredina pet validacionih MAE kao u svesci. Ostale metrike koriste objedinjene predikcije za gradove izostavljene iz obučavanja. Odziv i lažni alarmi odnose se na prag 100. U 24 542 reda ima 4 168 takvih stvarnih slučajeva.

| Ulazi i obrada procene | MAE | MAE promene | MAE za cilj ≥ 100 | Odziv | Lažni alarmi |
|---|---:|---:|---:|---:|---:|
| Tekući dan | 22,013 | 18,647 | 50,685 | 46,1% | 578 |
| Tekući dan i izglađivanje | 21,574 | 15,267 | 50,039 | 46,0% | 455 |
| Dodata brzina vetra | 21,984 | 18,776 | 50,787 | 46,4% | 586 |
| Brzina vetra i izglađivanje | 21,538 | 15,300 | 50,072 | 45,9% | 456 |
| **Brzina vetra i istorija** | **19,607** | **15,206** | **43,161** | **56,7%** | **640** |
| Brzina vetra, istorija i izglađivanje | 20,612 | 15,233 | 44,547 | 54,4% | 688 |

| Model | Podela 1 | Podela 2 | Podela 3 | Podela 4 | Podela 5 |
|---|---:|---:|---:|---:|---:|
| Tekući dan | 22,263 | 21,551 | 22,926 | 22,404 | 20,924 |
| Brzina vetra i istorija | 19,274 | 19,474 | 20,904 | 20,053 | 18,331 |

**Efekat atributa.** MAE pada za 2,41 jedinicu, oko 10,9% u odnosu na isti model sa 76 atributa. Sama brzina vetra doprinosi svega 0,03. Sa istorijom je rezultat bolji u svakoj podeli i pri jednakoj težini gradova (21,94 prema 19,59). Tokom prvih sedam kalendarskih dana od prvog zabeleženog dana svakog grada MAE se smanjuje sa 25,53 na 24,00, a kasnije sa 21,72 na 19,24. Ova razlika može zavisiti i od različite težine dana na početku perioda.

**Visoke vrednosti i promene.** Odziv za prag 100 raste za 10,6 procentnih poena uz 62 dodatna lažna alarma. Za promene između susednih dana referentna nulta promena ima MAE 15,37 na ovom trening skupu. Model sa istorijom postiže 15,21, pa je njegova prednost u praćenju promena još mala. Dodatno izglađivanje pogoršava ukupni MAE za oko 1,00.

**Poređenje sa sveskom.** Dobijenih 19,61 je za oko 1,24 jedinice ispod validacionih 20,85 izabranog stackinga. Poređenje sa istim HGB-om od 400 iteracija daje jasniju procenu efekta novih ulaza. Novi model nema rezultat na izdvojenom testu. Njegovih 19,61 i testnih 18,93 stackinga izračunati su na različitim gradovima.

### Da li rezultat zavisi od rasporeda gradova

U dodatnom poređenju korišćen je `GroupKFold(5, shuffle=True, random_state=17)` nad istih 272 grada. Hiperparametri i način računanja atributa ostali su isti.

| Model | Podela 1 | Podela 2 | Podela 3 | Podela 4 | Podela 5 | MAE |
|---|---:|---:|---:|---:|---:|---:|
| Tekući dan | 21,456 | 20,549 | 19,028 | 24,289 | 25,767 | 22,218 |
| Brzina vetra i istorija | 18,281 | 17,782 | 16,553 | 21,676 | 24,429 | 19,744 |

I na ovom rasporedu istorija pomaže u svih pet podela. Dve serije podela koriste iste podatke, pa ih ne treba tretirati kao deset nezavisnih eksperimenata niti iz njih izvoditi tvrdnju o statističkoj značajnosti.

### Redosled daljih eksperimenata

1. **Proveriti minimalan skup istorijskih atributa.** Odvojeno ispitati 3-dnevni prosek, 21-dnevni prosek i odstupanja. Uz isti model uporediti istoriju samo meteoroloških podataka sa dodatkom istorije gasova. Na osnovu sadašnjih rezultata znamo da kombinacija pomaže, ali ne znamo koji deo najviše doprinosi.
2. **Proveriti jednostavniji HGB.** Uz istoriju ispitati 400 i 800 iteracija, 31 i 63 lista, sa medijanskom imputacijom i sa ugrađenom obradom nedostajućih vrednosti. Tek onda proceniti korist RFE. U svesci je smanjenje MAE od RFE za HGB svega 0,13, a izbor atributa se ponavlja u svakoj podeli.
3. **Ponovo uporediti ansambl tek na poboljšanim ulazima.** Za isti skup osnovnih predikcija uporediti postojeću nenegativnu linearnu regresiju sa medijanskom regresijom (`QuantileRegressor` sa kvantilom 0,5). Pravila izbora i dalje primenjivati unutar trening dela spoljašnje podele. Uključiti i rezultat najboljeg pojedinačnog člana uz iste ulaze.
4. **Ako je cilj upozorenje**, izmeriti koliko dana sa stvarnim ciljem ≥ 100 model pronalazi uz unapred zadat budžet lažnih alarma. Porediti i broj pogođenih epizoda, jer više susednih dana može pripadati istom događaju.

### Ponovljivost i granice provere

Koristio sam Python 3.12.10 i za glavno poređenje verzije NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 i scikit-learn 1.9.1 iz projekta. U tom okruženju svih 272 grada pripadaju istim validacionim grupama kao u objektu `cv` sačuvanog stackinga. U drugom lokalnom okruženju (NumPy 2.2.1, pandas 2.2.3, scikit-learn 1.7.0) čak 202 grada dobijaju drugi broj podele, uz iste veličine grupa. I tamo je MAE sa istorijom manji (21,95 prema 19,66). Skripta proverava potpis rasporeda gradova. Za trajnu reprodukciju preporučujem čuvanje eksplicitne mape gradova na podele uz eksperiment.

Izvršio sam prvih 26 kodnih ćelija redom, proverio razdvojenost podela, rezultate referentnog modela, završne metrike iz lokalnih modela i provere za bootstrap, permutacije, Shapleyjeve vrednosti i nizove potcenjivanja. Nema potpuno istih kombinacija svih 74 sirova ulaza između treninga i testa. Proverio sam na jednom gradu da menjanje ulaza drugih gradova i budućih dana ne menja ranije izračunate atribute.

Nisam ponovio sva obučavanja, pretrage, permutacije i lokalna objašnjenja iz sveske u jednom prolazu. Sam zbir vremena upisanih u izlazima delova 4–6 iznosi oko 158 minuta, bez koraka za koje trajanje nije ispisano. To je orijentir za planiranje vremena pred predaju.
