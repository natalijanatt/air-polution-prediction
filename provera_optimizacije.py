"""Poređenje na trening gradovima. Opcija --filter proverava četiri sumnjiva reda."""
import argparse
import hashlib
import json
import os

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from obuci_zavrsne_modele import hgb, load_from_notebook


# Potpis rasporeda gradova iz cv sačuvanog modela zavrsni_stacking.joblib.
REFERENCE_SPLITS = "ab1a8bbd3236f577df36aac4707c204e2fb4b5965447b1b4d19021a5a5ae9af6"


def report_splits(groups, splits):
    assignment = {str(g): i for i, (_, va) in enumerate(splits) for g in groups.iloc[va].unique()}
    assert len(assignment) == groups.nunique()
    assert np.array_equal(np.sort(np.concatenate([va for _, va in splits])), np.arange(len(groups)))
    signature = hashlib.sha256(json.dumps(assignment, sort_keys=True).encode()).hexdigest()
    if signature == REFERENCE_SPLITS:
        print("Raspored gradova odgovara sačuvanom stackingu.")
    else:
        print("Upozorenje: raspored gradova se razlikuje od sačuvanog stackinga. Proverite verzije paketa.")


def rolling_mean(values, cities, dates, days):
    """Od početka dana t-(days-1) do kraja dana t, posebno za svaki grad."""
    keys = pd.MultiIndex.from_arrays([cities, dates], names=["city", "date"])
    assert keys.is_unique
    ordered = values.set_axis(keys).sort_index().reset_index(level="city")
    means = ordered.groupby("city").rolling(f"{days}D", min_periods=1).mean()
    return means.reindex(keys).set_axis(values.index)


def add_history(nb):
    # Pre filtriranja po ciljnoj promenljivoj da ona ne bi odlučivala
    # koja su meteorološka i satelitska merenja dostupna narednih dana.
    train = nb["train"]
    X, _, cities = nb["make_xy"](train)
    dates = train[nb["DATE_COL"]]
    columns = nb["WEATHER_COLS"] + [v for k, v in nb["MAIN_MEASUREMENT"].items() if k != "CH4"]
    signals = X[columns].copy()
    signals["wind_speed"] = np.hypot(X["u_component_of_wind_10m_above_ground"],
                                     X["v_component_of_wind_10m_above_ground"])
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


def evaluate(model, X, y, groups, dates, splits):
    pred = pd.Series(np.nan, index=X.index)
    for tr, va in splits:
        assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
        fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred.iloc[va] = fitted.predict(X.iloc[va])
    assert np.isfinite(pred).all()
    # U istom gradu su sve predikcije iz iste validacione podele.
    smooth = rolling_mean(pred.to_frame("p"), groups, dates, 3)["p"]
    return {"bez": pred, "3d": smooth}


def metrics(p, y, groups, dates, splits):
    ae = (p - y).abs()
    folds = [ae.iloc[v].mean() for _, v in splits]
    data = pd.DataFrame(dict(city=groups, date=dates, p=p, y=y)).sort_values(["city", "date"])
    changes = data.groupby("city")[["date", "p", "y"]].diff()
    consecutive = changes["date"] == pd.Timedelta(days=1)
    high = y >= 100
    first_week = (dates - dates.groupby(groups).transform("min")) < pd.Timedelta(days=7)
    return [*folds, np.mean(folds), ae.groupby(groups).mean().mean(),
            (changes.p - changes.y).abs()[consecutive].mean(),
            ae[high].mean(), 100 * (p[high] >= 100).mean(), int(((p >= 100) & ~high).sum()),
            ae[first_week].mean(), ae[~first_week].mean()]


def check_filter(nb, model):
    """Sačuvaj pripadnost gradova podelama i oceni sva 24 546 reda."""
    X, y, groups = nb["make_xy"](nb["train"])
    suspect = nb["is_stuck_sensor_day"](nb["train"]).to_numpy()
    keep = np.flatnonzero(~suspect)
    pd.testing.assert_frame_equal(X.iloc[keep].reset_index(drop=True), nb["X_train"])
    errors = pd.DataFrame(index=X.index, columns=["filtriran", "svi"], dtype=float)
    fold_id = pd.Series(-1, index=X.index)
    for i, (_, va) in enumerate(nb["CV_SPLITS"], 1):
        in_val = groups.isin(nb["groups_train"].iloc[va]).to_numpy()
        assert np.array_equal(np.flatnonzero(in_val & ~suspect), keep[va])
        fold_id.loc[in_val] = i
        for name, mask in [("filtriran", ~in_val & ~suspect), ("svi", ~in_val)]:
            if name == "svi" and not (suspect & mask).any():
                errors.loc[in_val, name] = errors.loc[in_val, "filtriran"]
                continue
            fitted = clone(model).fit(X.loc[mask], y.loc[mask])
            errors.loc[in_val, name] = (fitted.predict(X.loc[in_val]) - y.loc[in_val]).abs()
    assert (fold_id > 0).all() and errors.notna().all(axis=None)
    print("MAE po podelama na svim redovima")
    print(errors.groupby(fold_id).mean().round(4))
    print("Prosek MAE na svim redovima", errors.groupby(fold_id).mean().mean().round(4))
    print("Prosek MAE bez sumnjivih redova", errors.loc[~suspect].groupby(fold_id).mean().mean().round(4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", action="store_true", help="Pokreni samo proveru filtriranja cilja")
    args = parser.parse_args()
    nb = load_from_notebook()
    X, y, groups = nb["X_train"], nb["y_train"], nb["groups_train"]
    dates = nb["train_clean"][nb["DATE_COL"]]
    print(f"sklearn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}")
    report_splits(groups, nb["CV_SPLITS"])
    model = nb["with_log_target"](hgb(nb, 63)).set_params(model__regressor__max_iter=400)
    if args.filter:
        check_filter(nb, model)
        return
    expanded = add_history(nb)
    print(f"{len(y)} redova, {groups.nunique()} gradova, {X.shape[1]} ili {expanded.shape[1]} atributa")
    alternate = GroupKFold(5, shuffle=True, random_state=17)
    for label, splits in [("Iz sveske", nb["CV_SPLITS"]), ("Dodatna podela", list(alternate.split(X, y, groups)))]:
        print(label, [len(va) for _, va in splits], flush=True)
        table = {}
        for name, data in [("dan", X), ("vetar", X.assign(wind_speed=expanded.wind_speed)), ("istorija", expanded)]:
            preds = evaluate(model, data, y, groups, dates, splits)
            for smoothing, pred in preds.items():
                table[name + " / " + smoothing] = metrics(pred, y, groups, dates, splits)
            print(f"Završeno: {name}", flush=True)
        columns = ["P1", "P2", "P3", "P4", "P5", "MAE", "grad", "promena", "MAE>=100", "odziv%", "FP",
                   "prvih7", "kasnije"]
        print(pd.DataFrame.from_dict(table, orient="index", columns=columns).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
