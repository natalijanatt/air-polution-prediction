"""Ocene i poređenja iz sačuvanih predikcija. Ništa ovde ne menja ulaze, podele ni obučavanje."""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .istorija import RANDOM_STATE

HIGH_THRESHOLD = 100
ALARM_BUDGETS = (0.03, 0.05, 0.10)
ONE_DAY = pd.Timedelta(days=1)


def fold_names(n_splits):
    return [f"P{fold}" for fold in range(1, n_splits + 1)]


def mae_by_fold(predicted, y, splits):
    errors = np.abs(predicted - y.to_numpy())
    return pd.Series([errors[val_idx].mean() for _, val_idx in splits], index=fold_names(len(splits)))


def daily_changes(y, predictions, cities, dates):
    """Razlike između dva uzastopna kalendarska dana u istom gradu."""
    rows = predictions.assign(stvarno=y, grad=cities, datum=dates).sort_values(["grad", "datum"])
    by_city = rows.groupby("grad")
    one_day_apart = by_city["datum"].diff() == ONE_DAY
    return by_city[["stvarno", *predictions]].diff().assign(grad=rows["grad"])[one_day_apart]


def daily_change_mae(changes, names):
    errors = {name: (changes[name] - changes["stvarno"]).abs().mean() for name in names}
    return pd.Series({**errors, "pretpostavka da promene nema": changes["stvarno"].abs().mean()})


def validation_table(predictions, data, splits):
    """Glavna mera je prosek pet MAE po podelama, a „MAE svih redova“ daje svakom redu istu težinu."""
    y, high = data.y.to_numpy(), (data.y >= HIGH_THRESHOLD).to_numpy()
    changes = daily_changes(data.y, pd.DataFrame(predictions, index=data.y.index), data.cities, data.dates)
    change_mae, rows = daily_change_mae(changes, list(predictions)), {}
    for name, predicted in predictions.items():
        errors, folds = np.abs(predicted - y), mae_by_fold(predicted, data.y, splits)
        rows[name] = {"MAE": folds.mean(), **folds, "MAE svih redova": errors.mean(),
                      "R2": np.mean([r2_score(y[val_idx], predicted[val_idx]) for _, val_idx in splits]),
                      "medijana |e|": np.median(errors), "MAE promene": change_mae[name],
                      f"MAE ≥ {HIGH_THRESHOLD}": errors[high].mean()}
    return pd.DataFrame.from_dict(rows, orient="index")


def paired_city_ci(d, groups, n_boot=10_000, seed=RANDOM_STATE):
    """95% interval za prosek razlika d. U svakom ponavljanju biramo gradove sa vraćanjem, uz sve njihove dane."""
    assert d.index.equals(groups.index) and d.index.is_unique
    assert np.isfinite(d).all() and groups.notna().all()
    city = d.groupby(groups, sort=True, observed=True).agg(["sum", "size"])
    assert len(city) >= 2
    totals, counts = city["sum"].to_numpy(), city["size"].to_numpy()
    draws = np.random.default_rng(seed).integers(len(city), size=(n_boot, len(city)))
    deltas = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(deltas, [0.025, 0.975])


def compare_pair(new, reference, data, splits):
    """Razlika je uvek novi model minus referentni, pa negativna vrednost ide u prilog novom."""
    gap = pd.Series(np.abs(new - data.y.to_numpy()) - np.abs(reference - data.y.to_numpy()), index=data.y.index)
    folds = pd.Series([gap.iloc[val_idx].mean() for _, val_idx in splits])
    low, high = paired_city_ci(gap, data.cities)
    return {"razlika (prosek podela)": folds.mean(), "razlika (svi redovi)": gap.mean(), "donja granica": low, "gornja granica": high,
            "pobede po podelama": f"{(folds < 0).sum()} od {len(folds)}", "broj gradova sa manjim MAE": int((gap.groupby(data.cities).mean() < 0).sum())}


# ---------- Upozorenja i epizode ----------

def alarm_threshold(predicted, y, budget):
    """Prag koji najviše zadati udeo dana ispod 100 prijavljuje kao visoke."""
    low_days = np.asarray(y) < HIGH_THRESHOLD
    return float(np.quantile(np.asarray(predicted)[low_days], 1 - budget))


def find_episodes(y, cities, dates):
    """Epizoda je neprekinut niz kalendarskih dana istog grada sa ciljem od najmanje 100."""
    days = pd.DataFrame({"grad": cities, "datum": dates, "visok": y >= HIGH_THRESHOLD}).sort_values(["grad", "datum"])
    same_city = days["grad"].eq(days["grad"].shift())
    continues = same_city & days["datum"].diff().eq(ONE_DAY) & days["visok"].eq(days["visok"].shift())
    days["epizoda"] = (~continues).cumsum()
    days["prvi raspoloživi dan"] = ~same_city
    return days[days["visok"]].drop(columns="visok")


def episode_results(episodes, flagged):
    """Jedan red po epizodi: trajanje, da li je otkrivena i posle koliko dana."""
    rows = episodes.assign(prijavljen=np.asarray(flagged, dtype=bool)[episodes.index])
    rows["dan epizode"] = rows.groupby("epizoda").cumcount()
    table = rows.groupby("epizoda").agg(grad=("grad", "first"), od=("datum", "min"), dana=("datum", "size"),
                                        otkrivena=("prijavljen", "any"), **{"počinje prvog dana podataka": ("prvi raspoloživi dan", "any")})
    table["kašnjenje"] = rows[rows["prijavljen"]].groupby("epizoda")["dan epizode"].min().reindex(table.index)
    return table


def episode_summary(table):
    found = table["otkrivena"]
    return {"epizoda": len(table), "otkrivenih [%]": 100 * found.mean() if len(table) else np.nan,
            "već prvog dana [%]": 100 * (table["kašnjenje"] == 0).mean() if len(table) else np.nan,
            "prosečno kašnjenje [dana]": table.loc[found, "kašnjenje"].mean(), "propuštenih": int((~found).sum())}


def alarm_summary(flagged, y):
    flagged, high = np.asarray(flagged, dtype=bool), (np.asarray(y) >= HIGH_THRESHOLD)
    hits = (flagged & high).sum()
    return {"prijavljenih dana": int(flagged.sum()), "lažnih alarma": int((flagged & ~high).sum()),
            "lažnih među danima ispod 100 [%]": 100 * flagged[~high].mean(), "odziv [%]": 100 * hits / high.sum() if high.any() else np.nan,
            "preciznost [%]": 100 * hits / flagged.sum() if flagged.any() else np.nan}
