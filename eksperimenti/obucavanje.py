"""Obučava modele za sve eksperimente i čuva predikcije u predikcije/. Već sačuvane preskače.

python eksperimenti/obucavanje.py [broj procesa]     # oko 65 minuta sa 12 procesa
"""
import itertools
import sys

from osnova import OUT, fit_predict, joblib, load, make_hgb, make_models, pick, rfe_ranking, run, time


def rank_job(columns_set, part):
    path = OUT / f"rank_{columns_set}_{part[0]}_{part[1]}.pkl"
    if not path.exists():
        rows = nb["parts"][part][0]
        joblib.dump(rfe_ranking(features[nb["SETS"][columns_set]].iloc[rows], y.iloc[rows], nb["build_preprocessor"](),
                                nb["RANDOM_STATE"]), path)


def model_job(columns_set, name, part):
    path = OUT / f"pred_{columns_set}_{name}_{part[0]}_{part[1]}.pkl"
    if path.exists():
        return
    (model, size), columns, (train_idx, val_idx) = models[name], nb["SETS"][columns_set], nb["parts"][part]
    if size:
        columns = [columns[i] for i in pick(joblib.load(OUT / f"rank_{columns_set}_{part[0]}_{part[1]}.pkl"), size)]
    predicted, seconds = fit_predict(model, features[columns].iloc[train_idx], y.iloc[train_idx], features[columns].iloc[val_idx])
    joblib.dump((predicted, seconds, len(columns)), path)


def hgb_job(kind, iterations, leaves, missing, size, fold):
    """Eksperiment 2, samo spoljašnje podele."""
    path = OUT / f"hgb_{kind}_{iterations}_{leaves}_{missing}_{size}_{fold}.pkl"
    if path.exists():
        return
    columns, (train_idx, val_idx) = nb["SETS"]["ist"], nb["parts"][fold, -1]
    if size:
        columns = [columns[i] for i in pick(joblib.load(OUT / f"rank_ist_{fold}_-1.pkl"), size)]
    model = nb["with_log_target"](nb["make_model"](make_hgb(nb, iterations, leaves), scale=False))
    if missing == "nan":
        model.set_params(preprocess="passthrough")     # HGB sam obrađuje nedostajuće vrednosti
    predicted, seconds = fit_predict(model, features[columns].iloc[train_idx], y.iloc[train_idx], features[columns].iloc[val_idx])
    joblib.dump((predicted, seconds, len(columns)), path)


if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    OUT.mkdir(exist_ok=True)
    nb = load()
    models, y, features, parts, start = make_models(nb), nb["y_train"], nb["features"], nb["parts"], time.time()

    def step(label, function, arguments):
        run(function, arguments, n_jobs)
        print(f"{(time.time() - start) / 60:5.1f} min  {label}", flush=True)

    for name, columns_set in itertools.product(("HGB", "ET", "MLP"), ("dan", "ist")):
        step(f"{name}, {columns_set}", model_job, [(columns_set, name, part) for part in parts])
    for columns_set in ("dan", "ist"):
        step(f"RFE, {columns_set}", rank_job, [(columns_set, part) for part in parts])
        step(f"KNN30, {columns_set}", model_job, [(columns_set, "KNN30", part) for part in parts])
    for columns_set, name in (("dan", "HGBlog40"), ("ist", "HGBlog")):
        step(f"{name}, {columns_set}", model_job, [(columns_set, name, part) for part in parts])

    grid = [("grid", *config, 0) for config in itertools.product((400, 800), (31, 63), ("med", "nan"))]
    grid += [("grid", 1600, 127, missing, 0) for missing in ("med", "nan")]
    grid += [("rfe", *config, "med", size) for config in ((400, 63), (1600, 127)) for size in (40, 60, 80)]
    step("Veličina HGB-a i RFE", hgb_job, [(*config, fold) for config in sorted(grid, key=lambda c: -c[1]) for fold in range(5)])
