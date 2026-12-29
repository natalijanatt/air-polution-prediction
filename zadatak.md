# Projektni zadatak

1. **Definisanje problema.** Potrebno je navesti izvor podataka i objasniti šta predstavlja jedan primer, šta se predviđa i zašto je to predviđanje korisno. Navode se ciljna promenljiva, tip problema i ulazni atributi koji bi bili dostupni u trenutku predviđanja. Ako je ciljna promenljiva izvedena iz postojećih kolona, opisuje se postupak njenog formiranja i proverava se da li neka od tih kolona neposredno otkriva ishod.

2. **Podela podataka.** Na početku se izdvaja test skup za završnu evaluaciju. Način podele treba da odgovara načinu na koji bi se model koristio.

3. **Eksplorativna analiza i priprema podataka.** Na trening skupu analiziraju se raspodela ciljne promenljive, odnosi između atributa i kvalitet podataka. Primenjeni postupci pripreme obrazlažu se konkretnim nalazima analize. U zavisnosti od skupa, oni mogu obuhvatiti obradu nedostajućih i netipičnih vrednosti, kodiranje kategoričkih atributa i skaliranje. Posebno se proveravaju mogući izvori curenja podataka (data leakage).

4. **Izbor modela i glavne metrike.** Pre poređenja bira se glavna metrika i objašnjava njeno značenje u kontekstu problema. Na primer, kod prepoznavanja retke klase može biti posebno važan odziv (recall), dok se kod regresije srednja apsolutna greška (MAE) može izraziti u jedinicama ciljne promenljive. Obavezna poređenja obuhvataju sledeće modele.

5. **Referentni model (baseline).** Primer je model koji predviđa najčešću klasu ili medijanu ciljne promenljive iz trening skupa.

6. **Pojedinačni modeli.** Treba proveriti različite algoritme mašinskog učenja i odabrati za dalju analizu najmanje dva pojedinačna modela zasnovana na različitim algoritmima koji daju najbolje rezultate, uz kratko obrazloženje izbora.

7. **Ansambli**
   - Najmanje jedan boosting model, na primer AdaBoost ili Gradient Boosting.
   - Jedan stacking ansambl, u kome se predikcije najmanje dva različita osnovna modela koriste kao ulazni atributi za obučavanje metamodela (meta-learner). Potrebno je obrazložiti izbor osnovnih modela i metamodela.

8. **Obučavanje, validacija i podešavanje hiperparametara.** Modeli se porede na istim validacionim podelama trening skupa, uz primenu iste glavne metrike. Za izabrane modele ispituje se nekoliko kombinacija hiperparametara i prikazuje rezultat pre i posle podešavanja. Postupci koji uče iz podataka, poput imputacije i skaliranja, uključuju se u Pipeline. Kod stackinga, unutar trening dela svake validacione podele, metamodel se obučava na out-of-fold predikcijama. To znači da za svaki primer predikciju daje osnovni model koji taj primer nije koristio pri obučavanju.

9. **Redukcija dimenzionalnosti.** Obavezno se primenjuje najmanje jedan postupak redukcije, na primer selekcija atributa ili analiza glavnih komponenti (PCA). Za najmanje jedan algoritam porede se varijante sa redukcijom i bez nje, uz iste validacione podele i istu metriku. Postupak redukcije uključuje se u Pipeline. Navode se početni i konačni broj atributa ili komponenti, način njihovog izbora i efekat redukcije na uspešnost i interpretabilnost modela. Na osnovu rezultata obrazlaže se da li je redukcija opravdana za izabrani problem.

10. **Završna evaluacija i statistička značajnost.** Na osnovu validacionih rezultata, pre korišćenja test skupa, biraju se dva modela za završno poređenje. Na primer, mogu se izabrati najuspešniji pojedinačni model i najuspešniji ansambl. Oba modela zatim se obučavaju na celom trening skupu i ocenjuju na istim primerima iz test skupa. Prikazuju se rezultat oba modela, razlika u glavnoj metrici i 95% interval poverenja za tu razliku.

11. **Interpretacija, analiza grešaka i diskusija.** Za izabrane modele primenjuje se najmanje jedna odgovarajuća metoda interpretacije, na primer analiza koeficijenata, prikaz stabla odlučivanja, permutaciona važnost atributa, LIME ili SHAP. Kod klasifikacije se prikazuje matrica konfuzije i ispituje kod kojih klasa model najčešće greši. Kod regresije se analiziraju reziduali i izdvajaju primeri kod kojih model znatno precenjuje ili potcenjuje ciljnu vrednost. U završnoj diskusiji rezultati se povezuju sa početnim pitanjem. Posebno se razmatra koliko je poboljšanje praktično važno, da li opravdava složenost ansambla i koja ograničenja podataka utiču na zaključke.

Za izradu projekta koriste se Python i biblioteka scikit-learn. Prema potrebi mogu se koristiti pandas, NumPy, SciPy, Matplotlib, Seaborn i druge biblioteke za obradu podataka, statističku analizu i interpretaciju modela.
Rezultati se predstavljaju u obliku Jupyter sveske u repozitorijumu na GitHubu. Sveska treba da sadrži izvor podataka, opis postupka, izvršiv kod, preglednu tabelu rezultata i diskusiju. Uz svesku se navode kratko uputstvo za pokretanje i podešavanja potrebna za ponavljanje eksperimenta. Potrebno je proveriti da li se sve ćelije mogu izvršiti redom.
