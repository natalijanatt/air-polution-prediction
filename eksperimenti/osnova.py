"""Zajednički deo eksperimenata: podaci iz sveske, istorijski atributi, modeli i pomoćne funkcije.

Podaci, podele i funkcije uzimaju se iz projekat.ipynb. Koriste se samo trening gradovi.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"     # svaki proces koristi jedno jezgro

import ast
import json
import multiprocessing
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import RFE

warnings.filterwarnings("ignore", message="Stochastic Optimizer")

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "predikcije"
NOTEBOOK_VALUES = {
    "DATA_DIR", "RANDOM_STATE", "TEST_SIZE", "ID_COL", "GROUP_COL", "DATE_COL", "TARGET", "LEAKY_COLS", "NON_FEATURE_COLS",
    "WEATHER_COLS", "SATELLITE_PRODUCTS", "MAIN_MEASUREMENT", "STUCK_SENSOR_MIN_VALUE", "BASELINE", "N_SPLITS", "TREE_N_JOBS",
    "PLAIN_TARGET", "LOG_TARGET", "LOG", "TUNED", "REDUCED", "raw", "train", "train_eda", "base_features", "CH4_COLUMNS",
    "train_clean", "X_train", "city_cv", "CV_SPLITS",
}


def is_needed(node):
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
        return True
    if not isinstance(node, ast.Assign):
        return False
    names = {name.id for target in node.targets for name in ast.walk(target) if isinstance(name, ast.Name)}
    return bool(names & NOTEBOOK_VALUES)


def load_from_notebook():
    """Izvršava samo uvoze, definicije i pripremu podataka iz sveske."""
    namespace = {}
    for cell in json.loads((ROOT / "projekat.ipynb").read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            needed = [node for node in ast.parse("".join(cell["source"])).body if is_needed(node)]
            exec(compile(ast.Module(needed, []), cell["id"], "exec"), namespace)
    return namespace


def rolling_mean(values, cities, dates, days):
    """Prosek od dana t-(days-1) do dana t, posebno za svaki grad."""
    keys = pd.MultiIndex.from_arrays([cities, dates], names=["city", "date"])
    assert keys.is_unique
    ordered = values.set_axis(keys).sort_index().reset_index(level="city")
    means = ordered.groupby("city").rolling(f"{days}D", min_periods=1).mean()
    return means.reindex(keys).set_axis(values.index)


def add_history(nb):
    """76 atributa tekućeg dana, brzina vetra i proseci za 3 i 21 dan sa odstupanjem od 21-dnevnog proseka."""
    # Pre uklanjanja sumnjivih redova, da ciljna promenljiva ne bi odlučivala koja su merenja dostupna narednih dana.
    train = nb["train"]
    X, _, cities = nb["make_xy"](train)
    dates = train[nb["DATE_COL"]]
    columns = nb["WEATHER_COLS"] + [column for product, column in nb["MAIN_MEASUREMENT"].items() if product != "CH4"]
    signals = X[columns].copy()
    signals["wind_speed"] = np.hypot(X["u_component_of_wind_10m_above_ground"], X["v_component_of_wind_10m_above_ground"])
    blocks = [X, signals[["wind_speed"]]]
    for days in (3, 21):
        means = rolling_mean(signals, cities, dates, days)
        blocks.append(means.add_suffix(f"_{days}d"))
        if days == 21:
            blocks.append((signals - means).add_suffix("_odstupanje"))
    keep = ~nb["is_stuck_sensor_day"](train)
    result = pd.concat(blocks, axis=1).loc[keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(result[X.columns], nb["X_train"])
    return result


def load():
    os.chdir(ROOT)
    nb = load_from_notebook()
    features, cities = add_history(nb), nb["groups_train"]
    # (podela, -1) je ceo trening deo podele, a (podela, k) njena unutrašnja podela k
    parts = {}
    for fold, (train_idx, val_idx) in enumerate(nb["CV_SPLITS"]):
        parts[fold, -1] = (train_idx, val_idx)
        for k, (inner_train, inner_val) in enumerate(nb["city_cv"].split(nb["X_train"].iloc[train_idx])):
            rows_train, rows_val = train_idx[inner_train], train_idx[inner_val]
            assert not set(cities.iloc[rows_train]) & (set(cities.iloc[rows_val]) | set(cities.iloc[val_idx]))
            parts[fold, k] = (rows_train, rows_val)
    nb.update(features=features, parts=parts, dates=nb["train_clean"][nb["DATE_COL"]].reset_index(drop=True),
              SETS={"dan": list(nb["X_train"].columns), "ist": list(features.columns)})
    return nb


def make_hgb(nb, iterations, leaves):
    return nb["HistGradientBoostingRegressor"](
        learning_rate=0.1, max_iter=iterations, max_leaf_nodes=leaves, min_samples_leaf=20, l2_regularization=10,
        max_features=0.3, early_stopping=False, random_state=nb["RANDOM_STATE"])


def make_models(nb):
    """Podešeni modeli iz delova 5 i 6. Drugi član je broj atributa posle RFE, a None znači bez RFE."""
    make_model, log, seed = nb["make_model"], nb["with_log_target"], nb["RANDOM_STATE"]
    mlp = nb["MLPRegressor"](hidden_layer_sizes=(200, 100, 50), alpha=0.3, max_iter=80, random_state=seed)
    return {
        "ET": (make_model(ExtraTreesRegressor(n_jobs=1, random_state=seed), scale=False), None),
        "HGB": (make_model(make_hgb(nb, 1600, 63), scale=False), None),
        "MLP": (make_model(mlp, scale=True), None),
        "KNN30": (make_model(nb["KNeighborsRegressor"](n_neighbors=5, p=1, weights="distance"), scale=True), 30),
        "HGBlog": (log(make_model(make_hgb(nb, 1600, 127), scale=False)), None),
        "HGBlog40": (log(make_model(make_hgb(nb, 1600, 127), scale=True)), 40),
    }


def rfe_ranking(X, y, preprocessor, seed):
    """Isti RFE kao u delu 6, do 30 atributa. Rang čuva ceo redosled izbacivanja."""
    ranking_model = ExtraTreesRegressor(max_features=1 / 3, min_samples_leaf=5, random_state=seed)
    return RFE(ranking_model, n_features_to_select=30, step=2).fit(preprocessor.fit_transform(X), y).ranking_


def pick(ranking, size):
    """Najmanji skup iz RFE niza koji ima bar `size` atributa."""
    for rank in range(1, ranking.max() + 1):
        if (ranking <= rank).sum() >= size:
            return np.flatnonzero(ranking <= rank)


def fit_predict(model, X_fit, y_fit, X_new):
    start = time.time()
    return clone(model).fit(X_fit, y_fit).predict(X_new), time.time() - start


def _call(task):
    return task[0](*task[1])


def run(function, arguments, n_jobs):
    """Paralelno izvršavanje. Procesi nasleđuju već učitane podatke (fork, radi na Linux-u i u WSL-u)."""
    with multiprocessing.get_context("fork").Pool(n_jobs, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_call, [(function, args) for args in arguments], chunksize=1):
            pass
