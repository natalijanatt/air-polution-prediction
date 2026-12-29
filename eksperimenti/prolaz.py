"""Jedno označeno izvršavanje: potpisani rezultati, nastavak posle prekida i izbor modela bez ručnog prepisivanja."""
import dataclasses
import datetime as dt
import functools
import hashlib
import json
import platform
import time
import traceback

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
from joblib.externals.loky.process_executor import BrokenProcessPool, TerminatedWorkerError
from sklearn.base import clone

from . import istorija as core
from . import ocene
from .istorija import FINAL, META_MODELS, ROOT, Candidate, CityStacking, candidate, save_atomically

RUNS = ROOT / "modeli" / "istorija"
FREE_GB, WORKER_GB = 2.0, 0.8     # uvek ostaje bar 2 GB slobodno
MAX_WORKERS = {core.THREADS: 3, 1: 5}     # najviše 12 niti za HGB i šume, odnosno 5 za ostale modele
START_SECONDS = {"HGB": 60, "Extra Trees": 30, "Random Forest": 20, "Gradient Boosting": 120, "SVR": 100, "MLP": 40, "rangiranje": 150}


def sha256_of_file(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()     # Git može da promeni završetke redova


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def environment():
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}


@functools.lru_cache(maxsize=1)
def worker_inputs(folder):
    return joblib.load(f"{folder}/ulazi.joblib")


def run_job(folder, spec, part, path, signature):
    """Izvršava se u posebnom procesu. Grešku vraća kao tekst, da ostali poslovi nastave."""
    start = time.time()
    try:
        data, parts = worker_inputs(folder)
        cache_dir = f"{folder}/rangiranja"
        if part == FINAL:
            model, seconds, caught = core.fit_on_rows(spec, data, np.arange(len(data.y)), cache_dir)
            if spec.reducer and spec.reducer[0] == "RFE":
                model.named_steps["reduce"].cache_dir = None
            result = {"model": model, "sekundi": seconds, "upozorenja": caught}
        elif spec.algorithm == "rangiranje":
            train_idx = parts[part][0]
            selector = core.RankedRFE(core.RankedRFE.smallest, spec.rfe_trees, cache_dir)
            selector.fit(data.X[data.sets[spec.inputs]].iloc[train_idx], data.y.iloc[train_idx])
            result = {"sekundi": selector.seconds_}
        else:
            result = core.evaluate_part(spec, data, parts[part], cache_dir, train_error=part[1] == -1)
        save_atomically(result | {"potpis": signature}, path, compress=3)
        return spec, part, time.time() - start, None
    except Exception:
        return spec, part, time.time() - start, traceback.format_exc()


class Run:
    def __init__(self, label, setup=core.FULL, deadline=None):
        self.folder, self.setup, self.deadline = RUNS / label, setup, deadline
        self.data = core.load_training(setup)
        self.parts = core.make_parts(self.data.cities, setup.n_splits)
        self.splits = [self.parts[fold, -1] for fold in range(setup.n_splits)]
        self.worker_cap = max(MAX_WORKERS.values())
        self.durations = {}
        self.failures = {}
        self._verified, self._oof, self._inner, self._stacks = set(), {}, {}, {}
        self.identity = {
            "podaci": sha256_of_file(ROOT / "data" / "Train.csv"), "kod": sha256_of_file(ROOT / "eksperimenti" / "istorija.py"),
            "verzije": environment(), "obim": dataclasses.asdict(setup), "atributi": list(self.data.X.columns),
            "podele": digest([(str(key), hashlib.sha256(np.concatenate(rows).tobytes()).hexdigest()) for key, rows in self.parts.items()]),
        }
        self.signature = digest(self.identity)
        self.open_folder()

    def open_folder(self):
        """Isti naziv izvršavanja sme da nastavi samo isti kod nad istim podacima, podelama i verzijama biblioteka."""
        record = self.folder / "zapis.json"
        if record.exists():
            saved = json.loads(record.read_text(encoding="utf-8"))
            changed = [name for name, value in self.identity.items() if saved.get(name) != json.loads(json.dumps(value))]
            if changed:
                raise RuntimeError(f"Izvršavanje {self.folder.name} ima drugačije: {', '.join(changed)}. Potrebna je nova oznaka.")
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            record.write_text(json.dumps(self.identity | {"početak": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}, ensure_ascii=False, indent=1),
                              encoding="utf-8")
            self.city_folds().to_csv(self.folder / "podele.csv")
        if not (self.folder / "ulazi.joblib").exists():
            save_atomically((self.data, self.parts), self.folder / "ulazi.joblib")

    def city_folds(self):
        """Mapa gradova: spoljašnja podela i unutrašnja podela u svakoj od njih."""
        table = pd.DataFrame(index=pd.Index(sorted(self.data.cities.unique()), name="grad"))
        for (fold, k), (_, val_idx) in self.parts.items():
            column = "spoljašnja" if k == -1 else f"unutrašnja u podeli {fold + 1}"
            table.loc[self.data.cities.iloc[val_idx].unique(), column] = fold + 1 if k == -1 else k + 1
        return table.astype("Int64")

    def log(self, message, **details):
        now = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
        print(f"{now[11:]}  {message}", flush=True)
        with open(self.folder / "dnevnik.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps({"vreme": now, "poruka": message, **details}, ensure_ascii=False, default=str) + "\n")

    # ---------- Poslovi ----------

    def job_signature(self, spec, part):
        return digest([self.signature, dataclasses.asdict(spec), str(part)])

    def path(self, spec, part):
        name = part if part == FINAL else f"{part[0]}_{part[1]}"
        return self.folder / "poslovi" / spec.key / f"{name}.joblib"

    def load(self, spec, part):
        """Vraća sačuvan rezultat samo ako su potpis, oblik, ID-jevi i vrednosti ispravni."""
        path = self.path(spec, part)
        if not path.exists():
            return None
        try:
            result = joblib.load(path)
            if result["potpis"] != self.job_signature(spec, part):
                return None
            if part != FINAL and spec.algorithm != "rangiranje":
                expected = self.data.ids.iloc[self.parts[part][1]].to_numpy()
                predicted = result["predikcije"]
                if predicted.shape != expected.shape or not np.array_equal(result["ids"], expected) or not np.isfinite(predicted).all():
                    return None
            return result
        except Exception as error:
            self.log(f"Neispravan rezultat {path.name} iz {path.parent.name} računa se ponovo: {error}")
            return None

    def is_done(self, job):
        """Svaki rezultat proveravamo jednom u toku procesa."""
        if job not in self._verified and self.load(*job) is not None:
            self._verified.add(job)
        return job in self._verified

    def workers(self, threads):
        free = psutil.virtual_memory().available / 2 ** 30
        return max(1, min(MAX_WORKERS[threads], self.worker_cap, int((free - FREE_GB) / WORKER_GB)))

    def predicted_seconds(self, spec):
        known = self.durations.get(spec.key) or self.durations.get(spec.algorithm)
        return np.mean(known) if known else START_SECONDS.get(spec.algorithm, 5)

    def forecast_minutes(self, jobs):
        jobs = [job for job in dict.fromkeys(jobs) if not self.path(*job).exists()]
        return sum(self.predicted_seconds(spec) / self.workers(spec.threads) for spec, _ in jobs) / 60

    def minutes_left(self):
        return np.inf if self.deadline is None else (self.deadline - time.time()) / 60

    def execute(self, jobs, title):
        """Izvršava samo poslove bez ispravnog sačuvanog rezultata. Rangiranja za RFE idu pre modela koji ih koriste."""
        jobs = list(dict.fromkeys(jobs))
        missing = [job for job in jobs if not self.is_done(job)]
        rankings = [(Candidate("rangiranje", inputs=spec.inputs, rfe_trees=spec.rfe_trees), part) for spec, part in missing
                    if spec.reducer and spec.reducer[0] == "RFE" and part != FINAL]
        rankings = [job for job in dict.fromkeys(rankings) if not self.is_done(job)]
        if not missing:
            return
        self.log(f"{title}: {len(jobs)} poslova, već gotovo {len(jobs) - len(missing)}", rangiranja=len(rankings))
        start = time.time()
        for group in (rankings, [job for job in missing if job[0].threads > 1], [job for job in missing if job[0].threads == 1]):
            self.execute_group(group, core.THREADS if group is rankings else group[0][0].threads if group else 1)
        failed = [job for job in missing if not self.is_done(job)]
        self.log(f"{title}: završeno za {(time.time() - start) / 60:.1f} min" + (f", neuspešno {len(failed)}" if failed else ""))

    def execute_group(self, jobs, threads):
        attempts = dict.fromkeys(jobs, 0)
        last_report = time.time()
        while pending := [job for job in jobs if attempts[job] < 2 and not self.is_done(job)]:
            # Broj procesa biramo ponovo na svakih nekoliko poslova, prema trenutno slobodnoj memoriji
            n_jobs = min(self.workers(threads), len(pending))
            remaining, pending = len(pending), pending[:max(6, 5 * n_jobs)]
            tasks = (joblib.delayed(run_job)(str(self.folder), spec, part, self.path(spec, part), self.job_signature(spec, part))
                     for spec, part in pending)
            done = 0
            try:
                for spec, part, seconds, error in joblib.Parallel(n_jobs, backend="loky", return_as="generator_unordered", batch_size=1)(tasks):
                    done += 1
                    attempts[spec, part] += 1
                    if error:
                        self.failures[spec, part] = error
                        self.log(f"Greška: {spec.algorithm}, {part}", konfiguracija=dataclasses.asdict(spec), trag=error)
                    else:
                        self.durations.setdefault(spec.key, []).append(seconds)
                        self.durations.setdefault(spec.algorithm, []).append(seconds)
                        self.log_job(spec, part, seconds)
                    if time.time() - last_report > 300:
                        last_report = time.time()
                        self.log(f"  još {remaining - done} od {len(jobs)} poslova, procesa {n_jobs}, slobodno {psutil.virtual_memory().available / 2 ** 30:.1f} GB, "
                                 f"oko {self.predicted_seconds(spec) * (remaining - done) / n_jobs / 60:.0f} min")
            except (TerminatedWorkerError, BrokenProcessPool, MemoryError) as error:
                self.log(f"Radni proces je pao ({type(error).__name__}). Nastavljam sa manje procesa.")
                if n_jobs == 1:
                    for job in pending[:1]:
                        attempts[job] += 1
                self.worker_cap = max(1, n_jobs // 2)

    def log_job(self, spec, part, seconds):
        with open(self.folder / "poslovi.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps({"kraj": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", "model": spec.key, "podela": str(part),
                                   "trajanje [s]": round(seconds, 2)}, ensure_ascii=False) + "\n")

    # ---------- Predikcije ----------

    def outer_jobs(self, specs):
        return [(spec, (fold, -1)) for spec in specs for fold in range(self.setup.n_splits)]

    def inner_jobs(self, specs):
        return [(spec, (fold, k)) for spec in specs for fold in range(self.setup.n_splits) for k in range(self.setup.n_splits)]

    def outer(self, spec):
        """Predikcija za svaki red, od modela koji nije učio na tom gradu."""
        if spec not in self._oof:
            self.execute(self.outer_jobs([spec]), f"{spec.algorithm}, spoljašnje podele")
            table = np.full(len(self.data.y), np.nan)
            for _, part in self.outer_jobs([spec]):
                table[self.parts[part][1]] = self.load(spec, part)["predikcije"]
            assert np.isfinite(table).all()
            self._oof[spec] = table
        return self._oof[spec]

    def inner(self, spec):
        """Kolona podele: predikcije za njen trening deo, iz unutrašnjih podela po gradovima."""
        if spec not in self._inner:
            self.execute(self.inner_jobs([spec]), f"{spec.algorithm}, unutrašnje podele")
            table = np.full((len(self.data.y), self.setup.n_splits), np.nan)
            for _, part in self.inner_jobs([spec]):
                table[self.parts[part][1], part[0]] = self.load(spec, part)["predikcije"]
            for fold, (train_idx, val_idx) in enumerate(self.splits):
                assert np.isfinite(table[train_idx, fold]).all() and np.isnan(table[val_idx, fold]).all()
            self._inner[spec] = table
        return self._inner[spec]

    def is_complete(self, spec):
        return all(self.is_done(job) for job in self.outer_jobs([spec]))

    def fold_mae(self, spec):
        return ocene.mae_by_fold(self.outer(spec), self.data.y, self.splits)

    def mae(self, spec):
        return self.fold_mae(spec).mean()

    def best(self, specs):
        """Najmanji prosečan MAE. Kod jednakog rezultata pobeđuje raniji, jednostavniji kandidat. Nepotpuni ne učestvuju."""
        return min((spec for spec in specs if self.is_complete(spec)), key=self.mae)

    def details(self, spec):
        """Trajanje, broj kolona i MAE na treningu, u proseku za spoljašnje podele."""
        results = [self.load(*job) for job in self.outer_jobs([spec])]
        return {"MAE na treningu": np.mean([r["MAE na treningu"] for r in results]), "obučavanje [s]": np.mean([r["sekundi"] for r in results]),
                "atributa": np.mean([len(r["kolone"]) for r in results])}

    def selected(self, spec):
        """Izabrane kolone po spoljašnjim podelama."""
        columns = self.data.sets[spec.inputs]
        return pd.DataFrame([np.isin(columns, self.load(*job)["kolone"]) for job in self.outer_jobs([spec])], columns=columns)

    def stack(self, members, meta):
        """Predikcije stackinga: spoljašnje, unutrašnje po podelama i koeficijenti metamodela."""
        key = tuple(members.items()), meta
        if key not in self._stacks:
            self._stacks[key] = self.load_stack(members, meta) or self.fit_stack(members, meta)
        return self._stacks[key]

    def stack_path(self, members, meta):
        """Naziv datoteke je potpis: isti članovi, metamodel, podaci, podele i kod."""
        signature = digest([self.signature, [(name, dataclasses.asdict(spec)) for name, spec in members.items()], meta])
        return self.folder / "stacking" / f"{signature}.joblib"

    def load_stack(self, members, meta):
        path = self.stack_path(members, meta)
        if not path.exists():
            return None
        try:
            result = joblib.load(path)
            outer, inner_table = result["spoljašnje"], result["unutrašnje"]
            complete = outer.shape == (len(self.data.y),) and np.isfinite(outer).all() and list(result["težine"].columns) == list(members)
            complete = complete and all(np.isfinite(inner_table[train_idx, fold]).all() for fold, (train_idx, _) in enumerate(self.splits))
            return result if complete else None
        except Exception as error:
            self.log(f"Neispravan stacking {path.name} računa se ponovo: {error}")
            return None

    def fit_stack(self, members, meta):
        y, inner_table = self.data.y.to_numpy(), np.full((len(self.data.y), self.setup.n_splits), np.nan)
        outer, weights = np.full(len(y), np.nan), []
        for fold, (train_idx, val_idx) in enumerate(self.splits):
            meta_train = np.column_stack([self.inner(spec)[train_idx, fold] for spec in members.values()])
            meta_val = np.column_stack([self.outer(spec)[val_idx] for spec in members.values()])
            meta_model = clone(META_MODELS[meta]).fit(meta_train, y[train_idx])
            inner_table[train_idx, fold], outer[val_idx] = meta_model.predict(meta_train), meta_model.predict(meta_val)
            weights.append(meta_model.coef_)
        result = {"spoljašnje": outer, "unutrašnje": inner_table, "težine": pd.DataFrame(weights, columns=list(members))}
        path = self.stack_path(members, meta)
        save_atomically(result, path, compress=3)
        return result

    # ---------- Kandidati ----------

    def hgb(self, iterations, leaves, log, **changes):
        return candidate("HGB", log=log, learning_rate=0.1, max_iter=iterations, max_leaf_nodes=leaves, min_samples_leaf=20,
                         l2_regularization=10, max_features=0.3, early_stopping=False).replace(**changes)

    def forest(self, min_samples_leaf=1, max_features=1.0, **changes):
        return candidate("Extra Trees", n_estimators=self.setup.trees, min_samples_leaf=min_samples_leaf, max_features=max_features).replace(**changes)

    def network(self, layers=(200, 100, 50), alpha=0.3, seed=core.RANDOM_STATE, **changes):
        return candidate("MLP", hidden_layer_sizes=layers, alpha=alpha, max_iter=self.setup.mlp_epochs, random_state=seed).replace(**changes)

    def neighbors(self, n_neighbors=5, p=1, **changes):
        return candidate("KNN", n_neighbors=n_neighbors, p=p, weights="distance").replace(**changes)

    def with_rfe(self, spec, size):
        return spec.replace(reducer=("RFE", size), rfe_trees=self.setup.rfe_trees)

    def input_candidates(self):
        return {name: self.hgb(self.setup.hgb_iterations[0], 63, True, inputs=name) for name in self.data.sets}

    def initial_candidates(self):
        """Podrazumevani parametri iz dela 4, uz trećinu atributa po grananju za Random Forest."""
        small = {"Random Forest": {"n_estimators": self.setup.trees}, "Extra Trees": {"n_estimators": self.setup.trees}}
        if self.setup.n_cities:
            small |= {"MLP": {"max_iter": self.setup.mlp_epochs}, "Gradient Boosting": {"n_estimators": 5}, "AdaBoost": {"n_estimators": 5}}
        return {name: [candidate(name, log=log, **small.get(name, {})) for log in ((False,) if name == core.BASELINE else (False, True))]
                for name in core.ESTIMATORS}

    def control_members(self, inputs):
        """Postavke iz ranijeg eksperimenta, podešene na 76 atributa."""
        members = {"ET": self.forest(), "HGB": self.hgb(self.setup.hgb_iterations[-1], 63, False), "MLP": self.network(),
                   "KNN": self.with_rfe(self.neighbors(), 30)}
        return {name: spec.replace(inputs=inputs) for name, spec in members.items()}

    def fixed_models(self, inputs):
        return self.control_members(inputs) | {"KNN": self.neighbors(inputs=inputs)}

    def tuning_grids(self):
        """Prva pretraga, od jednostavnijih ka složenijim konfiguracijama."""
        return {
            "HGB": [self.hgb(n, leaves, log) for n in self.setup.hgb_iterations for leaves in (63, 127) for log in (False, True)],
            "Extra Trees": [self.forest(leaf, share, scaled=scaled) for leaf in (3, 1) for share in (1 / 3, 1.0) for scaled in (False, True)],
            "MLP": [self.network(layers, alpha) for layers in ((100, 50), (200, 100, 50)) for alpha in (1, 0.3)],
            "KNN": [self.neighbors(k, p) for k in (10, 5) for p in (2, 1)],
        }

    def core_grids(self):
        """Skraćeni obim: samo HGB i Extra Trees dobijaju punu pretragu, a MLP i KNN ostaju na ranijim postavkama."""
        grids = self.tuning_grids()
        return grids | {"MLP": [self.network()], "KNN": [self.neighbors()]}

    # ---------- Faze ----------

    def tuned(self):
        """Sve isprobane konfiguracije po algoritmu i najbolja na svakoj skali cilja."""
        grids = self.core_grids() if self.is_shortened() else self.tuning_grids()
        self.execute(self.outer_jobs(spec for grid in grids.values() for spec in grid), "Podešavanje, prva pretraga")
        for name in ("Extra Trees", "MLP", "KNN"):
            grids[name] = [*grids[name], self.best(grids[name]).replace(log=True)]
        if "SVR" in self.top_single_algorithms():
            grids["SVR"] = [candidate("SVR", log=log, C=C) for log in (False, True) for C in (1, 3, 10)]
        self.execute(self.outer_jobs(spec for grid in grids.values() for spec in grid), "Podešavanje, log cilj")
        return grids

    def top_single_algorithms(self, names=("Ridge", "KNN", "Stablo odlučivanja", "SVR", "MLP")):
        initial = self.initial_candidates()
        self.execute(self.outer_jobs(spec for specs in initial.values() for spec in specs), "Početno poređenje")
        return sorted(names, key=lambda name: min(self.mae(spec) for spec in initial[name] if self.is_complete(spec)))[:2]

    def best_by_scale(self, grid):
        return {log: self.best([spec for spec in grid if spec.log == log]) for log in (False, True)}

    def reduction_candidates(self):
        """Najbolji HGB i KNN na obe skale, sa svim atributima i posle RFE."""
        grids = self.tuned()
        sizes = {"HGB": (81,), "KNN": (30,)} if self.is_shortened() else {"HGB": (41, 61, 81), "KNN": (30, 61)}
        candidates = {name: [spec for best in self.best_by_scale(grids[name]).values()
                             for spec in (*(self.with_rfe(best, size) for size in sizes[name]), best)] for name in sizes}
        self.execute(self.outer_jobs(spec for specs in candidates.values() for spec in specs), "Redukcija sa RFE")
        return candidates

    def stacking_members(self):
        """Najbolja varijanta svakog člana, posebno za originalni i za log cilj."""
        grids, reduced = self.tuned(), self.reduction_candidates()
        return {log: {short: self.best_by_scale(grids[name] + reduced.get(name, []))[log]
                      for short, name in {"ET": "Extra Trees", "HGB": "HGB", "MLP": "MLP", "KNN": "KNN"}.items()} for log in (False, True)}

    def stacking_candidates(self):
        """Redosled od jednostavnijih ka složenijim, jer kod jednakog MAE biramo prvi."""
        members = self.stacking_members()
        scales = (False,) if self.is_shortened() else (False, True)
        self.execute(self.inner_jobs(spec for log in scales for spec in members[log].values()), "Unutrašnje predikcije članova stackinga")
        candidates = {}
        for log in scales:
            for names in (["ET", "HGB", "MLP"], ["ET", "HGB", "MLP", "KNN"]):
                for meta in META_MODELS:
                    label = f"{' + '.join(names)}, {meta}{', log' if log else ''}"
                    candidates[label] = {name: members[log][name] for name in names}, meta
        return candidates

    def single_candidates(self):
        return [spec for specs in (*self.tuned().values(), *self.reduction_candidates().values()) for spec in specs]

    def is_shortened(self):
        return (self.folder / "skraceno.json").exists()

    def shorten(self, reason):
        (self.folder / "skraceno.json").write_text(json.dumps({"razlog": reason}, ensure_ascii=False), encoding="utf-8")
        self.log(f"Prelazim na skraćeni obim: {reason}")

    # ---------- Izbor i završni modeli ----------

    def choose(self):
        """Bira finaliste i pragove samo iz validacije i zaključava ih u izbor.json."""
        path = self.folder / "izbor.json"
        single = self.best(self.single_candidates())
        stackings = self.stacking_candidates()
        results = {label: self.stack(*spec) for label, spec in stackings.items()}
        stack_mae = {label: ocene.mae_by_fold(r["spoljašnje"], self.data.y, self.splits).mean() for label, r in results.items()}
        chosen = min(stackings, key=stack_mae.get)
        members, meta = stackings[chosen]
        predictions = {"Samostalni": self.outer(single), "Stacking": results[chosen]["spoljašnje"]}
        choice = {
            "kriterijum": "najmanji prosek pet validacionih MAE, kod jednakog rezultata jednostavniji kandidat",
            "samostalni": dataclasses.asdict(single), "stacking": {"naziv": chosen, "metamodel": meta,
                                                                    "članovi": {name: dataclasses.asdict(spec) for name, spec in members.items()}},
            "validacioni MAE": {"Samostalni": self.mae(single), "Stacking": stack_mae[chosen]},
            "pragovi": {name: {f"{budget:.0%}": ocene.alarm_threshold(p, self.data.y, budget) for budget in ocene.ALARM_BUDGETS}
                        for name, p in predictions.items()},
            "fiksna procena za upozorenje": ocene.HIGH_THRESHOLD, "seme": core.RANDOM_STATE, "kolone": list(self.data.X.columns),
            "potpis izvršavanja": self.signature,
        }
        text = json.dumps(choice, ensure_ascii=False, indent=1)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert json.loads(text) == {key: value for key, value in saved.items() if key != "zaključano"}, "Izbor je već zaključan i razlikuje se"
        else:
            locked = json.loads(text) | {"zaključano": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}
            path.write_text(json.dumps(locked, ensure_ascii=False, indent=1), encoding="utf-8")
            self.log("Izbor modela i pragova je zaključan", samostalni=single.key, stacking=chosen)
        return single, members, meta

    def final_models(self):
        """Obučava oba finalista na celom treningu. Metamodel uči na spoljašnjim predikcijama članova."""
        single, members, meta = self.choose()
        self.execute([(spec, FINAL) for spec in (single, *members.values())], "Završna obuka")
        fitted = {name: self.load(spec, FINAL) for name, spec in members.items()}
        alone = self.load(single, FINAL)
        start = time.time()
        meta_model = clone(META_MODELS[meta]).fit(np.column_stack([self.outer(spec) for spec in members.values()]), self.data.y.to_numpy())
        meta_seconds = time.time() - start
        stacking = CityStacking({name: result["model"] for name, result in fitted.items()}, meta_model)
        cross_seconds = sum(self.load(*job)["sekundi"] for job in self.outer_jobs(members.values()))
        seconds = {"Samostalni": alone["sekundi"], "Stacking": cross_seconds + meta_seconds + sum(r["sekundi"] for r in fitted.values())}
        return {"Samostalni": alone["model"], "Stacking": stacking}, seconds

    def held_out_results(self):
        """Predikcije za izdvojene gradove, tek kada je izbor zaključan. Računaju se jednom i čuvaju sa ID-jevima."""
        assert (self.folder / "izbor.json").exists() or self.choose()
        held_out, path = core.load_held_out(self.setup), self.folder / "izdvojeni_gradovi.joblib"
        assert not set(held_out.cities) & set(self.data.cities), "Isti grad u treningu i među izdvojenim gradovima"
        assert list(held_out.X.columns) == list(self.data.X.columns)
        models, seconds = self.final_models()
        expected = digest([self.signature, (self.folder / "izbor.json").read_text(encoding="utf-8")])
        saved = joblib.load(path) if path.exists() else None
        if saved is None or saved["potpis"] != expected or not np.array_equal(saved["ids"], held_out.ids):
            saved = {"potpis": expected, "ids": held_out.ids.to_numpy(),
                     "predikcije": pd.DataFrame({name: model.predict(held_out.X) for name, model in models.items()}, index=held_out.X.index)}
            save_atomically(saved, path)
        sample = np.random.default_rng(core.RANDOM_STATE).choice(len(held_out.y), min(300, len(held_out.y)), replace=False)
        for name, model in models.items():
            assert np.allclose(model.predict(held_out.X.iloc[sample]), saved["predikcije"][name].iloc[sample]), f"{name} ne daje sačuvane predikcije"
        return held_out, models, seconds, saved["predikcije"]

    # ---------- Dopunska poređenja ----------

    def extra_reductions(self):
        """PCA i Lasso za najbolje varijante KNN-a i HGB-a. Ne učestvuju u izboru finalista."""
        grids = self.tuned()
        return {name: [self.best(grids[name]).replace(reducer=reducer) for reducer in
                       [("PCA", 30), ("PCA", 60), ("PCA", 90), ("Lasso", 1), ("Lasso", 0.3), ("Lasso", 0.1), ("Lasso", 0.03)]]
                for name in ("KNN", "HGB")}

    def other_seeds(self, spec, seeds=(1, 2)):
        """Ista konfiguracija sa drugim slučajnim brojevima, da vidimo koliki je šum u MAE."""
        return {seed: spec.replace(params=tuple(sorted((dict(spec.params) | {"random_state": seed}).items()))) for seed in seeds}

    def locked_choice(self):
        choice = json.loads((self.folder / "izbor.json").read_text(encoding="utf-8"))
        members = {name: spec_from_dict(values) for name, values in choice["stacking"]["članovi"].items()}
        return spec_from_dict(choice["samostalni"]), members, choice["stacking"]["metamodel"]


def spec_from_dict(values):
    """Konfiguracija iz izbor.json, gde su torke zapisane kao liste."""
    def as_tuple(value):
        return tuple(map(as_tuple, value)) if isinstance(value, list) else value
    return Candidate(**{name: as_tuple(value) for name, value in values.items()})
