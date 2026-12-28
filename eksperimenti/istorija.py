"""Podaci, istorijski atributi, podele i modeli. Koriste ih i pokretač i sveska.

Ova datoteka određuje ulaze, podele i obučavanje, pa njena kontrolna suma ulazi u potpis svakog rezultata.
"""
import dataclasses
import hashlib
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, QuantileRegressor, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
RANDOM_STATE = 42
TEST_SIZE = 0.20

ID_COL, GROUP_COL, DATE_COL, TARGET = "Place_ID X Date", "Place_ID", "Date", "target"
WEATHER_COLS = [
    "precipitable_water_entire_atmosphere",
    "relative_humidity_2m_above_ground",
    "specific_humidity_2m_above_ground",
    "temperature_2m_above_ground",
    "u_component_of_wind_10m_above_ground",
    "v_component_of_wind_10m_above_ground",
]
MAIN_MEASUREMENT = {
    "NO2": "L3_NO2_tropospheric_NO2_column_number_density",
    "O3": "L3_O3_O3_column_number_density",
    "CO": "L3_CO_CO_column_number_density",
    "HCHO": "L3_HCHO_tropospheric_HCHO_column_number_density",
    "CLOUD": "L3_CLOUD_cloud_fraction",
    "AER_AI": "L3_AER_AI_absorbing_aerosol_index",
    "SO2": "L3_SO2_SO2_column_number_density",
    "CH4": "L3_CH4_CH4_column_volume_mixing_ratio_dry_air",
}
STUCK_SENSOR_MIN_VALUE = 500

SHORT_WINDOW, LONG_WINDOW = 3, 21     # kalendarski dani, uključujući posmatrani
HISTORY_SIGNALS = [*WEATHER_COLS, *(column for product, column in MAIN_MEASUREMENT.items() if product != "CH4"), "wind_speed"]


# ---------- Priprema podataka ----------

def split_by_city(df):
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, groups=df[GROUP_COL]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def is_stuck_sensor_day(df):
    return (df[TARGET] == df["target_max"]) & (df[TARGET] >= STUCK_SENSOR_MIN_VALUE)


def all_zeros_to_nan(df):
    df = df.copy()
    for product in MAIN_MEASUREMENT:
        columns = [column for column in df.columns if column.startswith(f"L3_{product}_")]
        df.loc[(df[columns] == 0).all(axis=1), columns] = np.nan
    return df


def day_features(df):
    """76 atributa posmatranog dana, isti kao u delu 3.10. Kolone sa stanice nisu potrebne."""
    df = all_zeros_to_nan(df)
    columns = [column for column in df.columns
               if column in WEATHER_COLS or (column.startswith("L3_") and not column.startswith("L3_CH4_"))]
    flags = {f"missing_{product}": df[column].isna().astype(int) for product, column in MAIN_MEASUREMENT.items()}
    return df[columns].assign(**flags, day_of_year=df[DATE_COL].dt.day_of_year)


def rolling_mean(values, cities, dates, days):
    """Prosek dostupnih merenja od dana t-(days-1) do dana t, posebno za svaki grad."""
    keys = pd.MultiIndex.from_arrays([cities, dates], names=["city", "date"])
    assert keys.is_unique, "Isti grad i datum se ponavljaju"
    ordered = values.set_axis(keys).sort_index().reset_index(level="city")
    means = ordered.groupby("city").rolling(f"{days}D", min_periods=1).mean()
    return means.reindex(keys).set_axis(values.index)


def add_history(X, cities, dates):
    """Brzina vetra, proseci za 3 i 21 dan i odstupanje dana t od 21-dnevnog proseka."""
    wind_speed = np.hypot(X["u_component_of_wind_10m_above_ground"], X["v_component_of_wind_10m_above_ground"])
    X = X.assign(wind_speed=wind_speed)
    signals = X[HISTORY_SIGNALS]
    short, long = (rolling_mean(signals, cities, dates, days) for days in (SHORT_WINDOW, LONG_WINDOW))
    return pd.concat([X, short.add_suffix(f"_{SHORT_WINDOW}d"), long.add_suffix(f"_{LONG_WINDOW}d"),
                      (signals - long).add_suffix("_odstupanje")], axis=1)


def input_sets(columns):
    """Skupovi ulaza za kontrolisano poređenje iz dela 4."""
    history = {kind: [c for c in columns if c.endswith(kind)] for kind in (f"_{SHORT_WINDOW}d", f"_{LONG_WINDOW}d", "_odstupanje")}
    short, long, deviation = history.values()
    derived = {*short, *long, *deviation, "wind_speed"}
    day = [c for c in columns if c not in derived]
    wind = [*day, "wind_speed"]
    return {"dan": day, "vetar": wind, "3d": [*wind, *short], "21d": [*wind, *long], "oba": [*wind, *short, *long],
            "ist": list(columns)}


@dataclass
class Data:
    X: pd.DataFrame
    y: pd.Series
    cities: pd.Series
    dates: pd.Series
    ids: pd.Series

    @property
    def sets(self):
        return input_sets(self.X.columns)

    def rows(self, mask):
        return Data(*(getattr(self, field.name).loc[mask].reset_index(drop=True) for field in dataclasses.fields(self)))


def make_data(df):
    X = add_history(day_features(df), df[GROUP_COL], df[DATE_COL])
    return Data(X, df[TARGET], df[GROUP_COL], df[DATE_COL], df[ID_COL])


@dataclass(frozen=True)
class Setup:
    """Obim izvršavanja. Proba koristi samo trening gradove i mnogo manje modele."""
    name: str = "pun"
    n_splits: int = 5
    hgb_iterations: tuple = (400, 800, 1600)
    trees: int = 100
    mlp_epochs: int = 80
    rfe_trees: int = 100
    n_cities: int | None = None


FULL = Setup()
TRIAL = Setup("proba", n_splits=3, hgb_iterations=(5, 10, 20), trees=8, mlp_epochs=4, rfe_trees=4, n_cities=30)


def read_split(setup=FULL, data_dir=ROOT / "data"):
    """Trening i izdvojeni gradovi. U probi su i „izdvojeni“ gradovi deo treninga."""
    train, held_out = split_by_city(pd.read_csv(data_dir / "Train.csv", parse_dates=[DATE_COL]))
    if setup.n_cities:
        chosen = np.random.default_rng(RANDOM_STATE).choice(train[GROUP_COL].unique(), setup.n_cities + 8, replace=False)
        held_out = train[train[GROUP_COL].isin(chosen[setup.n_cities:])].reset_index(drop=True)
        train = train[train[GROUP_COL].isin(chosen[:setup.n_cities])].reset_index(drop=True)
    return train, held_out


def load_training(setup=FULL):
    """Proseci se računaju pre uklanjanja sumnjivih redova, da cilj ne bi odlučivao koja su merenja dostupna narednih dana."""
    train, _ = read_split(setup)
    return make_data(train).rows(~is_stuck_sensor_day(train))


def load_held_out(setup=FULL):
    return make_data(read_split(setup)[1])


# ---------- Podele po gradovima ----------

FINAL = "ceo trening"


def make_parts(cities, n_splits):
    """(podela, -1) je spoljašnja podela, a (podela, k) njena unutrašnja podela k."""
    def folds(rows):
        for train, val in GroupKFold(n_splits).split(rows, groups=cities.iloc[rows]):
            yield rows[train], rows[val]

    parts = {}
    for fold, (train_idx, val_idx) in enumerate(folds(np.arange(len(cities)))):
        parts[fold, -1] = train_idx, val_idx
        for k, inner in enumerate(folds(train_idx)):
            parts[fold, k] = inner
    check_parts(parts, cities, n_splits)
    return parts


def check_parts(parts, cities, n_splits):
    def city_set(rows):
        return set(cities.iloc[rows])

    everything = np.arange(len(cities))
    assert np.array_equal(np.sort(np.concatenate([parts[fold, -1][1] for fold in range(n_splits)])), everything)
    for fold in range(n_splits):
        train_idx, val_idx = parts[fold, -1]
        assert not city_set(train_idx) & city_set(val_idx), f"Podela {fold + 1}: isti grad u treningu i validaciji"
        inner = [parts[fold, k] for k in range(n_splits)]
        assert np.array_equal(np.sort(np.concatenate([val for _, val in inner])), np.sort(train_idx))
        for rows_train, rows_val in inner:
            assert not city_set(rows_train) & (city_set(rows_val) | city_set(val_idx)), "Isti grad u unutrašnjoj podeli"


# ---------- Modeli ----------

THREADS = 4     # HGB, šume i KNN dele posao na niti, ostali modeli koriste jednu
PLAIN_TARGET = StandardScaler()
LOG_TARGET = make_pipeline(FunctionTransformer(np.log1p, np.expm1), StandardScaler())

BASELINE = "Baseline (medijana)"
ESTIMATORS = {
    BASELINE: DummyRegressor(strategy="median"),
    "Ridge": Ridge(),
    "KNN": KNeighborsRegressor(),
    "Stablo odlučivanja": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "SVR": SVR(cache_size=200),
    "MLP": MLPRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(max_features=1 / 3, random_state=RANDOM_STATE),
    "Extra Trees": ExtraTreesRegressor(random_state=RANDOM_STATE),
    "AdaBoost": AdaBoostRegressor(random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    "HGB": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
}
NEEDS_SCALING = {"Ridge", "KNN", "SVR", "MLP"}
MULTITHREADED = {"HGB", "Extra Trees", "Random Forest", "KNN"}


@dataclass(frozen=True)
class Candidate:
    """Jedna konfiguracija: algoritam, parametri, transformacija cilja, skup ulaza i redukcija."""
    algorithm: str
    params: tuple = ()
    log: bool = False
    inputs: str = "ist"
    reducer: tuple | None = None     # ("RFE", broj atributa), ("PCA", broj komponenti) ili ("Lasso", alpha)
    rfe_trees: int = 100
    scaled: bool = False     # samo za modele kojima skaliranje inače ne treba

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    @property
    def threads(self):
        return THREADS if self.algorithm in MULTITHREADED else 1

    @property
    def key(self):
        digest = hashlib.sha256(repr(self).encode()).hexdigest()[:10]
        name = "".join(c for c in self.algorithm if c.isascii() and c.isalnum())
        return f"{name}_{self.inputs}_{digest}"


def candidate(algorithm, log=False, inputs="ist", **params):
    return Candidate(algorithm, tuple(sorted(params.items())), log, inputs)


def build_preprocessor(scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


class RankedRFE(TransformerMixin, BaseEstimator):
    """RFE sa Extra Trees koji pamti ceo redosled izbacivanja, pa jedno rangiranje važi za sve veličine.

    Rangiranje se deli samo ako su trening redovi, cilj i parametri selektora potpuno isti.
    """
    smallest, step = 30, 2

    def __init__(self, n_features, trees=100, cache_dir=None):
        self.n_features = n_features
        self.trees = trees
        self.cache_dir = cache_dir

    def cache_path(self, X, y):
        content = hashlib.sha256(repr((list(X.columns), self.trees, self.smallest, self.step, RANDOM_STATE)).encode())
        content.update(X.to_numpy(float).tobytes())
        content.update(np.asarray(y, dtype=float).tobytes())
        return Path(self.cache_dir) / f"rang_{content.hexdigest()[:24]}.joblib"

    def rank(self, X, y):
        path = self.cache_path(X, y) if self.cache_dir else None
        self.from_cache_ = path is not None and path.exists()
        if self.from_cache_:
            return joblib.load(path)
        start = time.time()
        ranking_model = ExtraTreesRegressor(self.trees, max_features=1 / 3, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=THREADS)
        selector = RFE(ranking_model, n_features_to_select=self.smallest, step=self.step)
        result = selector.fit(build_preprocessor(scale=True).fit_transform(X), y).ranking_, time.time() - start
        if path:
            save_atomically(result, path)
        return result

    def fit(self, X, y):
        self.ranking_, self.seconds_ = self.rank(X, y)
        last_kept = next(rank for rank in range(1, self.ranking_.max() + 1) if (self.ranking_ <= rank).sum() >= self.n_features)
        self.columns_ = list(X.columns[self.ranking_ <= last_kept])
        assert len(self.columns_) == self.n_features, f"RFE ne prolazi kroz {self.n_features} atributa"
        return self

    def transform(self, X):
        return X[self.columns_]


def save_atomically(value, path, **options):
    """Upis u privremenu datoteku pa preimenovanje, da prekid ne ostavi delimičan rezultat."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    joblib.dump(value, temporary, **options)
    os.replace(temporary, path)


def build_model(candidate, cache_dir=None):
    """Pipeline u kojem se imputacija, skaliranje, redukcija i transformacija cilja uče samo na trening delu."""
    estimator = ESTIMATORS[candidate.algorithm]
    params = dict(candidate.params) | ({"n_jobs": THREADS} if "n_jobs" in estimator.get_params() else {})
    target = LOG_TARGET if candidate.log else PLAIN_TARGET
    model = ("model", TransformedTargetRegressor(clone(estimator).set_params(**params), transformer=target))
    kind, size = candidate.reducer or (None, None)
    scale = candidate.scaled or candidate.algorithm in NEEDS_SCALING or kind in ("PCA", "Lasso")
    preprocess = ("preprocess", build_preprocessor(scale))
    if kind == "RFE":
        return Pipeline([("reduce", RankedRFE(size, candidate.rfe_trees, cache_dir)), preprocess, model])
    if kind == "PCA":
        return Pipeline([preprocess, ("reduce", PCA(size, random_state=RANDOM_STATE)), model])
    if kind == "Lasso":
        return Pipeline([preprocess, ("reduce", SelectFromModel(Lasso(alpha=size, max_iter=20_000))), model])
    return Pipeline([preprocess, model])


def selected_columns(model, columns):
    """Izvorni atributi koje model dobija. PCA pravi nove komponente, pa za nju ostaju svi."""
    reducer = model.named_steps.get("reduce")
    if isinstance(reducer, RankedRFE):
        return reducer.columns_
    if isinstance(reducer, SelectFromModel):
        return list(np.array(columns)[reducer.get_support()])
    return list(columns)


def fit_on_rows(candidate, data, train_idx, cache_dir=None):
    """Obučen model, trajanje svih koraka u sekundama i upozorenja iz obučavanja."""
    X = data.X[data.sets[candidate.inputs]].iloc[train_idx]
    model = build_model(candidate, cache_dir)
    with threadpool_limits(candidate.threads), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.time()
        model.fit(X, data.y.iloc[train_idx])
        seconds = time.time() - start
    reducer = model.named_steps.get("reduce")
    if getattr(reducer, "from_cache_", False):
        seconds += reducer.seconds_     # trajanje uključuje i rangiranje koje je ranije izračunato
    return model, seconds, sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught})


def evaluate_part(candidate, data, part, cache_dir=None, train_error=False):
    train_idx, val_idx = part
    model, seconds, caught = fit_on_rows(candidate, data, train_idx, cache_dir)
    X = data.X[data.sets[candidate.inputs]]
    with threadpool_limits(candidate.threads):
        result = {
            "ids": data.ids.iloc[val_idx].to_numpy(), "predikcije": np.asarray(model.predict(X.iloc[val_idx]), dtype=float),
            "sekundi": seconds, "upozorenja": caught, "kolone": selected_columns(model, X.columns),
        }
        if train_error:
            result["MAE na treningu"] = mean_absolute_error(data.y.iloc[train_idx], model.predict(X.iloc[train_idx]))
    return result


META_MODELS = {
    "linearni": LinearRegression(positive=True),
    "medijanski": QuantileRegressor(quantile=0.5, alpha=0, solver="highs"),
}


class CityStacking(RegressorMixin, BaseEstimator):
    """Obučeni članovi i metamodel. Metamodel uči na predikcijama članova za gradove koje nisu videli."""

    def __init__(self, members, meta_model):
        self.members = members
        self.meta_model = meta_model

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        return np.column_stack([member.predict(X) for member in self.members.values()])

    def predict(self, X):
        return self.meta_model.predict(self.transform(X))
