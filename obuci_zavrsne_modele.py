"""Obučava dva završna modela iz dela 7 bez ponavljanja pretraga iz delova 4-6 i čuva ih u folder modeli/.

    python obuci_zavrsne_modele.py               oba modela
    python obuci_zavrsne_modele.py hgb           samo HGB
    python obuci_zavrsne_modele.py stacking      samo stacking

Funkcije i pripremu podataka uzima iz sveske, a izabrani hiperparametri (5.8, 6.7 i 6.8) navedeni su ispod.
"""
import ast
import json
import sys
import time
from pathlib import Path

import joblib

NOTEBOOK = Path("projekat.ipynb")
MODELS_DIR = Path("modeli")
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
    """Izvršava samo uvoze, definicije i pripremu podataka, bez ijednog obučavanja iz sveske."""
    namespace = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            needed = [node for node in ast.parse("".join(cell["source"])).body if is_needed(node)]
            exec(compile(ast.Module(needed, []), cell["id"], "exec"), namespace)
    return namespace


def hgb(nb, max_leaf_nodes):
    regressor = nb["HistGradientBoostingRegressor"](
        learning_rate=0.1, max_iter=1600, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=20, l2_regularization=10,
        max_features=0.3, early_stopping=False, random_state=nb["RANDOM_STATE"])
    return nb["make_model"](regressor, scale=False)


def final_hgb(nb):
    return nb["unfitted_copy"](nb["with_reduction"](nb["with_log_target"](hgb(nb, max_leaf_nodes=127)), nb["rfe"](40)))


def final_stacking(nb):
    make_model, seed, tuned = nb["make_model"], nb["RANDOM_STATE"], nb["TUNED"]
    extra_trees = nb["ExtraTreesRegressor"](n_jobs=nb["TREE_N_JOBS"], random_state=seed)
    mlp = nb["MLPRegressor"](hidden_layer_sizes=(200, 100, 50), alpha=0.3, max_iter=80, random_state=seed)
    knn = nb["KNeighborsRegressor"](n_neighbors=5, p=1, weights="distance")
    base_models = {
        "Extra Trees" + tuned: make_model(extra_trees, scale=False),
        "HistGradientBoosting" + tuned: hgb(nb, max_leaf_nodes=63),
        "MLP" + tuned: make_model(mlp, scale=True),
        "KNN" + tuned + nb["REDUCED"]: nb["with_reduction"](make_model(knn, scale=True), nb["rfe"](30)),
    }
    return nb["make_stacking"]({name: nb["unfitted_copy"](model) for name, model in base_models.items()}, cv=nb["CV_SPLITS"])


BUILDERS = {"hgb": final_hgb, "stacking": final_stacking}


def main(names):
    unknown = set(names) - set(BUILDERS)
    if unknown:
        sys.exit(f"Nepoznat model: {', '.join(sorted(unknown))}. Izbor: {', '.join(BUILDERS)}")
    nb = load_from_notebook()
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Trening skup: {nb['X_train'].shape[0]} redova, {nb['X_train'].shape[1]} atributa", flush=True)
    for name in names:
        start = time.time()
        model = BUILDERS[name](nb).fit(nb["X_train"], nb["y_train"])
        path = MODELS_DIR / f"zavrsni_{name}.joblib"
        joblib.dump(model, path, compress=3)
        print(f"{name}: {(time.time() - start) / 60:.1f} min, sačuvan u {path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(BUILDERS))
