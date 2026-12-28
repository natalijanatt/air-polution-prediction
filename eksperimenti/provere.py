"""Provere pripreme podataka, selektora, stackinga i mera na malim primerima. Ne koriste izdvojene gradove.

python -m eksperimenti.provere [deo naziva provere]
"""
import functools
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

from . import istorija as core
from . import ocene


def example_signals(days, value=None):
    """Izmišljen grad sa zadatim danima u januaru 2020. Sve veličine imaju istu vrednost, jednaku broju dana."""
    dates = pd.Series(pd.to_datetime([f"2020-01-{day:02d}" for day in days]))
    numbers = pd.Series(days if value is None else value, dtype=float)
    return pd.DataFrame({column: numbers for column in core.HISTORY_SIGNALS if column != "wind_speed"}), dates


def check_calendar_windows():
    X, dates = example_signals([1, 2, 3, 10, 21, 22])
    column = core.WEATHER_COLS[0]
    result = core.add_history(X, pd.Series(["A"] * 6), dates)
    assert result[f"{column}_3d"].to_list() == [1, 1.5, 2, 10, 21, 21.5]     # posle pauze nema prethodnih dana u prozoru
    assert np.allclose(result[f"{column}_21d"], [1, 1.5, 2, 4, np.mean([1, 2, 3, 10, 21]), np.mean([2, 3, 10, 21, 22])])     # 1. januar ispada 22.
    assert np.allclose(result[f"{column}_odstupanje"], X[column] - result[f"{column}_21d"])
    assert np.allclose(result["wind_speed"], np.sqrt(2) * X[column])


def check_missing_measurements():
    X, dates = example_signals([1, 2, 3, 4], [np.nan, 4, np.nan, 8])
    column = core.MAIN_MEASUREMENT["NO2"]
    result = core.add_history(X, pd.Series(["A"] * 4), dates)
    assert np.allclose(result[f"{column}_3d"], [np.nan, 4, 4, 6], equal_nan=True)     # prosek dostupnih, bez njih ostaje prazno
    assert np.isnan(result[f"{column}_odstupanje"].iloc[[0, 2]]).all()


def check_no_leakage():
    """Budući dani, drugi grad i kolone stanice ne smeju da promene ranije atribute."""
    train, _ = core.read_split(core.TRIAL)
    reference = core.make_data(train)
    city, day = train[core.GROUP_COL].iloc[0], train[core.DATE_COL].iloc[40]
    earlier = (train[core.GROUP_COL] == city) & (train[core.DATE_COL] <= day)
    changed = train.copy()
    numeric = [c for c in train.columns if c.startswith("L3_") or c in core.WEATHER_COLS]
    changed.loc[~earlier, numeric] = changed.loc[~earlier, numeric] * 3 + 1
    station = [core.TARGET, "target_min", "target_max", "target_variance", "target_count"]
    changed[station] = -1
    pd.testing.assert_frame_equal(core.make_data(changed).X[earlier], reference.X[earlier])
    shuffled = train.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(core.make_data(shuffled).X.sort_index(), reference.X)
    without_station = train.drop(columns=station)
    pd.testing.assert_frame_equal(core.day_features(without_station), core.day_features(train))


def check_input_sets():
    sets = core.input_sets(small_sample().X.columns)
    assert {name: len(set(names)) for name, names in sets.items()} == {"dan": 76, "vetar": 77, "3d": 91, "21d": 91, "oba": 105, "ist": 119}


@functools.cache
def small_sample(n_cities=12):
    data = core.load_training(core.TRIAL)
    return data.rows(data.cities.isin(data.cities.unique()[:n_cities]))


def check_ranked_rfe():
    """Jedno rangiranje do 30 atributa daje iste skupove kao poseban RFE za svaku veličinu."""
    data = small_sample()
    prepared = core.build_preprocessor(scale=True).fit_transform(data.X)
    for size in (61, 41, 30):
        model = ExtraTreesRegressor(4, max_features=1 / 3, min_samples_leaf=5, random_state=core.RANDOM_STATE)
        expected = RFE(model, n_features_to_select=size, step=2).fit(prepared, data.y).get_support()
        assert core.RankedRFE(size, trees=4).fit(data.X, data.y).columns_ == list(data.X.columns[expected])


def check_stacking():
    """Ručni metamodel nad unutrašnjim predikcijama daje isto što i StackingRegressor."""
    data, specs = small_sample(), {"Ridge": core.candidate("Ridge"), "KNN": core.candidate("KNN")}
    splits = [part for (_, k), part in core.make_parts(data.cities, 3).items() if k == -1]
    expected = StackingRegressor([(name, core.build_model(spec)) for name, spec in specs.items()], LinearRegression(positive=True), cv=splits)
    expected.fit(data.X, data.y)
    meta_inputs = np.full((len(data.y), len(specs)), np.nan)
    for column, spec in enumerate(specs.values()):
        for part in splits:
            meta_inputs[part[1], column] = core.evaluate_part(spec, data, part)["predikcije"]
    everything = np.arange(len(data.y))
    members = {name: core.fit_on_rows(spec, data, everything)[0] for name, spec in specs.items()}
    stacking = core.CityStacking(members, LinearRegression(positive=True).fit(meta_inputs, data.y))
    assert np.allclose(stacking.predict(data.X), expected.predict(data.X))


def check_bootstrap():
    def interval(differences, cities, sign=1):
        return ocene.paired_city_ci(sign * pd.Series(differences, dtype=float), pd.Series(list(cities)))

    assert np.allclose(interval([-1, -1, -1], "AAB"), [-1, -1])
    assert np.allclose(interval([-2, -2, 1], "AAB"), [-2, 1])     # izvučeni su samo A ili samo B
    low, high = interval([-3, -1, 2, 0, 1, -2], "AABBBC")
    assert np.allclose(interval([-3, -1, 2, 0, 1, -2], "AABBBC", sign=-1), [-high, -low])


def check_episodes():
    y = pd.Series([120, 100, 99, 150, 160, 170, 130, 200.0])
    cities = pd.Series(list("AAAAAABB"))
    dates = pd.Series(pd.to_datetime([f"2020-01-{day:02d}" for day in [1, 2, 3, 4, 5, 7, 8, 9]]))
    flagged = np.array([False, True, True, False, False, False, True, True])
    table = ocene.episode_results(ocene.find_episodes(y, cities, dates), flagged)
    assert table["dana"].to_list() == [2, 2, 1, 2]     # pauza 6. januara i promena grada prekidaju epizodu
    assert table["otkrivena"].to_list() == [True, False, False, True]
    assert table["kašnjenje"].fillna(-1).to_list() == [1, -1, -1, 0]
    assert table["počinje prvog dana podataka"].to_list() == [True, False, False, True]
    summary = ocene.episode_summary(table)
    assert summary["otkrivenih [%]"] == 50 and summary["već prvog dana [%]"] == 25 and summary["propuštenih"] == 2
    alarms = ocene.alarm_summary(flagged, y)
    assert alarms["lažnih alarma"] == 1 and alarms["odziv [%]"] == 100 * 3 / 7 and alarms["preciznost [%]"] == 75


def check_alarm_threshold():
    y, predicted = np.r_[np.zeros(100), np.full(10, 150)], np.r_[np.arange(100), np.full(10, 200)]
    threshold = ocene.alarm_threshold(predicted, y, 0.05)
    assert (predicted[y < 100] > threshold).mean() == 0.05


CHECKS = [check_calendar_windows, check_missing_measurements, check_no_leakage, check_ranked_rfe, check_stacking,
          check_input_sets, check_bootstrap, check_episodes, check_alarm_threshold]


def run_checks(name=""):
    chosen = [check for check in CHECKS if name in check.__name__]
    for check in chosen:
        check()
    print(f"Prošlo provera: {len(chosen)}")


if __name__ == "__main__":
    run_checks(*sys.argv[1:2])
