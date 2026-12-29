"""Računa rezultate svih eksperimenata iz sačuvanih predikcija.

python eksperimenti/rezultati.py > eksperimenti/rezultati.txt     # oko dva minuta, posle obucavanje.py
"""
import re

from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.metrics import r2_score

from osnova import OUT, joblib, load, np, pd

N_BOOT = 10_000
THREE, FOUR = ["ET", "HGB", "MLP"], ["ET", "HGB", "MLP", "KNN30"]
META = {"linearni": lambda: LinearRegression(positive=True),
        "medijanski": lambda: QuantileRegressor(quantile=0.5, alpha=0, solver="highs")}
FOLDS = [f"P{i}" for i in range(1, 6)]


def prediction_table(columns_set, name):
    """Kolone 0-4 su unutrašnje predikcije za trening deo podele, a kolona 5 spoljašnja predikcija."""
    table = np.full((n, 6), np.nan)
    for (fold, k), (_, val_idx) in nb["parts"].items():
        table[val_idx, 5 if k < 0 else fold] = joblib.load(OUT / f"pred_{columns_set}_{name}_{fold}_{k}.pkl")[0]
    assert np.isfinite(table[:, 5]).all()
    return table


def stack(columns_set, names, meta):
    table, weights = np.full((n, 6), np.nan), []
    for fold, (train_idx, val_idx) in enumerate(splits):
        inner = np.column_stack([tables[columns_set, name][train_idx, fold] for name in names])
        meta_model = META[meta]().fit(inner, y.iloc[train_idx])
        table[train_idx, fold] = meta_model.predict(inner)
        table[val_idx, 5] = meta_model.predict(np.column_stack([tables[columns_set, name][val_idx, 5] for name in names]))
        weights.append(meta_model.coef_)
    return table, np.mean(weights, axis=0).round(2)


def daily_change_mae(predicted):
    rows = pd.DataFrame({"grad": cities, "datum": dates, "p": predicted, "y": y}).sort_values(["grad", "datum"])
    change = rows.groupby("grad")[["datum", "p", "y"]].diff()
    one_day = change["datum"] == pd.Timedelta(days=1)
    return (change["p"] - change["y"]).abs()[one_day].mean(), change["y"].abs()[one_day].mean()


def summary(predicted):
    errors = (predicted - y).abs()
    folds = [errors.iloc[val_idx].mean() for _, val_idx in splits]
    return {"MAE": np.mean(folds), **dict(zip(FOLDS, folds)),
            "R2": np.mean([r2_score(y.iloc[val_idx], predicted[val_idx]) for _, val_idx in splits]),
            "medijana |e|": errors.median(), "MAE promene": daily_change_mae(predicted)[0],
            "MAE >= 100": errors[high].mean(), "odziv %": 100 * (predicted[high] >= 100).mean(),
            "lažni alarmi": ((predicted >= 100) & ~high).sum()}


def difference(a, b):
    """Razlika MAE sa 95% intervalom iz klaster-bootstrapa po gradovima, kao u 7.6."""
    gap = (results[a][:, 5] - y).abs() - (results[b][:, 5] - y).abs()
    totals = gap.groupby(cities).agg(["sum", "size"]).to_numpy()
    sampled = totals[np.random.default_rng(42).integers(0, len(totals), (N_BOOT, len(totals)))].sum(axis=1)
    low, up = np.percentile(sampled[:, 0] / sampled[:, 1], [2.5, 97.5])
    return {"razlika": gap.mean(), "donja": low, "gornja": up,
            "bolje podela": sum(gap.iloc[val_idx].mean() < 0 for _, val_idx in splits),
            "bolje gradova": (gap.groupby(cities).mean() < 0).sum()}


def hgb_sizes():
    rows = {}
    for path in sorted(OUT.glob("hgb_*.pkl")):
        iterations, leaves, missing, fold = re.match(r"hgb_\w+?_(\d+)_(\d+)_(med|nan)_\d+_(\d)$", path.stem).groups()
        predicted, seconds, n_columns = joblib.load(path)
        row = rows.setdefault((int(iterations), int(leaves), {"med": "medijana", "nan": "ugrađena"}[missing], n_columns), {})
        row[FOLDS[int(fold)]] = (predicted - y.iloc[splits[int(fold)][1]]).abs().mean()
        row["obučavanje [s]"] = row.get("obučavanje [s]", 0) + seconds / len(splits)
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis(["iteracija", "listova", "nedostajuće", "atributa"])
    table.insert(0, "MAE", table[FOLDS].mean(axis=1))
    return table[["MAE", *FOLDS, "obučavanje [s]"]].sort_values("MAE")


def warnings_table():
    """Prag procene biramo na unutrašnjim predikcijama tako da lažnih alarma bude najviše zadati udeo."""
    ordered = pd.DataFrame({"grad": cities, "datum": dates, "visok": high}).sort_values(["grad", "datum"])
    starts = ((ordered["grad"] != ordered["grad"].shift()) | (ordered["datum"].diff() != pd.Timedelta(days=1))
              | (ordered["visok"] != ordered["visok"].shift()))
    episode, rows = starts.cumsum().reindex(range(n)).to_numpy(), {}
    for budget in (0.03, 0.05, 0.10):
        for key in [("dan", "HGBlog"), ("ist", "HGBlog"), ("dan", "ET+HGB+MLP+KNN30, linearni"), ("ist", "ET+HGB+MLP+KNN30, linearni")]:
            table, flagged = results[key], np.zeros(n, dtype=bool)
            for fold, (train_idx, val_idx) in enumerate(splits):
                threshold = np.quantile(table[train_idx, fold][~high[train_idx]], 1 - budget)
                flagged[val_idx] = table[val_idx, 5] > threshold
            hits = pd.Series(flagged[high]).groupby(episode[high]).any()
            rows[f"{budget:.0%}", *key] = {"lažnih alarma": (flagged & ~high).sum(), "udeo lažnih %": 100 * flagged[~high].mean(),
                                          "odziv %": 100 * flagged[high].mean(), "preciznost %": 100 * high[flagged].mean(),
                                          "otkrivenih epizoda %": 100 * hits.mean()}
    print(f"Epizoda (uzastopni dani od najmanje 100 AQI u istom gradu): {len(hits)}")
    return pd.DataFrame.from_dict(rows, orient="index")


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30)
    nb = load()
    y, cities, dates, splits = nb["y_train"], nb["groups_train"], nb["dates"], nb["CV_SPLITS"]
    n, high = len(y), (y >= 100).to_numpy()
    tables = {(s, name): prediction_table(s, name) for s in ("dan", "ist") for name in FOUR}
    results, stack_weights = dict(tables), {}
    results["dan", "HGBlog"], results["ist", "HGBlog"] = prediction_table("dan", "HGBlog40"), prediction_table("ist", "HGBlog")
    for s in ("dan", "ist"):
        for names in (THREE, FOUR):
            for meta in META:
                key = s, f"{'+'.join(names)}, {meta}"
                results[key], stack_weights[key] = stack(s, names, meta)
    linear, median = "ET+HGB+MLP+KNN30, linearni", "ET+HGB+MLP+KNN30, medijanski"

    print("Validacija na trening gradovima. dan = 76 atributa tekućeg dana, ist = 119 atributa sa istorijom.")
    print("HGBlog je završni HGB: za dan sa RFE 40, za ist bez RFE.\n\n1. i 3. Modeli i stacking")
    print(pd.DataFrame({key: summary(table[:, 5]) for key, table in results.items()}).T.round(2).to_string())
    print(f"\nMAE promene kada pretpostavimo da promene nema: {daily_change_mae(y)[1]:.2f}\n\nTežine metamodela")
    for key, weights in stack_weights.items():
        print(*key, weights)
    pairs = [(("ist", "HGBlog"), ("dan", "HGBlog")), (("ist", linear), ("dan", linear)), (("dan", linear), ("dan", "HGBlog")),
             (("ist", linear), ("ist", "HGBlog")), (("dan", median), ("dan", linear)), (("ist", median), ("ist", linear))]
    print("\nRazlike MAE sa 95% intervalom")
    print(pd.DataFrame({f"{' '.join(a)} - {' '.join(b)}": difference(a, b) for a, b in pairs}).T.round(2).to_string())
    print("\n2. Veličina HGB-a, nedostajuće vrednosti i RFE, sa istorijom")
    print(hgb_sizes().round(2).to_string())
    print("\n4. Upozorenja uz ograničen udeo lažnih alarma")
    print(warnings_table().round(1).to_string())
