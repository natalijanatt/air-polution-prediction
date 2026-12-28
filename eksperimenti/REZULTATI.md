# Eksperimenti sa podacima iz prethodnih dana

Dopuna sveske [projekat.ipynb](../projekat.ipynb). Sveska ove rezultate još ne koristi.

Sve je računato na 272 trening grada, na istih pet podela kao u svesci. Test skup nije korišćen. MAE je u AQI jedinicama i ne treba ga porediti sa MAE na testu iz dela 7.

**Novi atributi.** Na 76 atributa tekućeg dana dodajemo brzinu vetra, a za šest vremenskih veličina, brzinu vetra i sedam glavnih satelitskih merenja i prosek za poslednja 3 i 21 dan, kao i odstupanje od 21-dnevnog proseka. Ukupno ih je 119. Koristimo samo tekući i prethodne dane istog grada, bez ranijih vrednosti PM2.5.

**Modeli.** Hiperparametri su iz dela 5 i podešeni su na 76 atributa. Za 119 atributa nismo ih ponovo podešavali.

## 1. Pomaže li istorija?

| Model | Samo tekući dan | Sa istorijom | Razlika (95% interval) |
|---|---|---|---|
| HGB | 21,51 | 19,43 | −2,07 (−2,59 do −1,54) |
| Stacking (ET + HGB + MLP + KNN) | 20,84 | 18,50 | −2,34 (−2,92 do −1,78) |

Oba modela su bolja u svih pet podela. Stacking je i sa istorijom bolji od HGB-a, za 0,94 (interval od −1,58 do −0,36). Greška dnevne promene kod stackinga pada sa 17,7 na 14,1, a kad pretpostavimo da promene nema iznosi 15,4.

## 2. Može li jednostavniji HGB?

- RFE sa 119 na 81 atribut smanjuje MAE sa 19,43 na 19,25.
- HGB sa 400 iteracija, 63 lista i 81 atributom ima MAE 19,57, a obučava se znatno brže.
- Ugrađena obrada nedostajućih vrednosti ne donosi jasnu korist u odnosu na medijanu.

Isprobali smo 16 varijanti na istim podelama, pa male razlike među njima ne treba tumačiti kao pouzdane.

## 3. Drugačiji metamodel

Medijanska regresija umesto linearne smanjuje MAE stackinga sa istorijom sa 18,50 na 18,36. Interval (−0,29 do 0,01) sadrži nulu, a greška za dane od najmanje 100 AQI raste sa 34,9 na 35,8.

## 4. Upozorenja na visoke vrednosti

Prag procene biramo na unutrašnjim predikcijama, tako da lažnih alarma bude oko 5% dana ispod 100 AQI.

| Model | Otkrivenih dana | Otkrivenih epizoda |
|---|---|---|
| Stacking, samo tekući dan | 60,5% | 55,9% |
| Stacking, sa istorijom | 68,2% | 56,3% |

Epizoda je niz uzastopnih dana od najmanje 100 AQI u istom gradu, a otkrivena je ako je prijavljen bar jedan njen dan. Istorija pomaže da se epizoda bolje isprati, ali skoro ne povećava broj otkrivenih.

## Pokretanje

```
python eksperimenti/obucavanje.py 12     # broj procesa, oko 65 minuta
python eksperimenti/rezultati.py         # oko dva minuta
```

Paralelno obučavanje radi na Linux-u i u WSL-u. Predikcije se čuvaju u `eksperimenti/predikcije/`, koji nije na GitHub-u. Sve tabele su u [rezultati.txt](rezultati.txt).
