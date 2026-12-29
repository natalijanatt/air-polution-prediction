"""Pokreće sve faze eksperimenta sa istorijom, bez ručnog biranja pobednika.

python -m eksperimenti.nocni_prolaz proba      --oznaka proba
python -m eksperimenti.nocni_prolaz pun        --oznaka 2026-12-28
python -m eksperimenti.nocni_prolaz nastavak   --oznaka 2026-12-28
"""
import argparse
import ctypes
import sys
import time

import psutil

from . import istorija as core
from .prolaz import RUNS, Run

RESERVE_MINUTES = 20     # za izbor modela, završnu obuku i predikcije


def keep_awake():
    """Važi samo dok ovaj proces radi. Sistemske postavke ostaju iste."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def check_machine(folder_name, require_power):
    battery, free_disk = psutil.sensors_battery(), psutil.disk_usage(str(core.ROOT)).free / 2 ** 30
    if require_power and battery and not battery.power_plugged:
        sys.exit(f"Laptop je na bateriji ({battery.percent}%). Priključiti punjač pa ponovo pokrenuti.")
    if free_disk < 3:
        sys.exit(f"Na disku je slobodno samo {free_disk:.1f} GB.")
    print(f"Slobodno: {psutil.virtual_memory().available / 2 ** 30:.1f} GB memorije i {free_disk:.0f} GB na disku", flush=True)


def required_phases(run):
    """Osnovni plan. Svaka faza sama bira ulaze iz rezultata prethodne."""
    control = [spec for inputs in ("dan", "ist") for spec in run.control_members(inputs).values()]
    fixed = [spec for inputs in ("dan", "ist") for spec in run.fixed_models(inputs).values()]
    run.execute(run.outer_jobs(run.input_candidates().values()), "Doprinos istorijskih atributa")
    run.top_single_algorithms()
    run.execute(run.outer_jobs([*control, *fixed]), "Modeli sa istim parametrima, 76 i 119 atributa")
    grid_jobs = run.outer_jobs(spec for grid in run.tuning_grids().values() for spec in grid)
    # Unutrašnje predikcije: kontrolni članovi, izabrani članovi na dve skale i samostalni model
    planned = run.forecast_minutes(grid_jobs) + 2 * run.forecast_minutes(run.inner_jobs(control)) + RESERVE_MINUTES
    run.log(f"Procena preostalog osnovnog plana: {planned:.0f} min, do roka {run.minutes_left():.0f} min")
    if planned > run.minutes_left() and not run.is_shortened():
        run.shorten(f"procena {planned:.0f} min je duža od preostalih {run.minutes_left():.0f} min")
    run.reduction_candidates()
    run.execute(run.inner_jobs(control), "Unutrašnje predikcije kontrolnog stackinga")
    run.stacking_candidates()
    single, _, _ = run.choose()
    run.execute(run.inner_jobs([single]), "Unutrašnje predikcije samostalnog modela, za pragove upozorenja")
    run.held_out_results()
    run.log("Osnovni plan je završen")


def optional_phases(run):
    """Dopunske provere. Ne utiču na izbor i izostaju ako nema vremena."""
    single, members, _ = run.locked_choice()
    networks = list(run.other_seeds(members["MLP"]).values())
    phases = {
        "Druga semena samostalnog modela": run.outer_jobs(run.other_seeds(single).values()) if "random_state" in core.ESTIMATORS[single.algorithm].get_params() else [],
        "PCA i Lasso": run.outer_jobs(spec for specs in run.extra_reductions().values() for spec in specs),
        "Druga semena za MLP": run.outer_jobs(networks) + run.inner_jobs(networks),
    }
    for title, jobs in phases.items():
        needed = run.forecast_minutes(jobs)
        if needed > run.minutes_left():
            run.log(f"Izostavljeno: {title}, potrebno oko {needed:.0f} min, do roka {run.minutes_left():.0f} min")
        else:
            run.execute(jobs, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rezim", choices=["proba", "pun", "nastavak"])
    parser.add_argument("--oznaka", required=True, help="naziv direktorijuma u modeli/istorija/")
    parser.add_argument("--rok", type=float, help="planirano trajanje u satima, uz moguće skraćivanje pretrage i dopunskih provera")
    parser.add_argument("--na-bateriji", action="store_true", help="dozvoljava rad bez punjača")
    arguments = parser.parse_args()
    exists = (RUNS / arguments.oznaka / "zapis.json").exists()
    if arguments.rezim == "pun" and exists:
        sys.exit("Izvršavanje sa tom oznakom postoji. Koristiti režim nastavak ili novu oznaku.")
    if arguments.rezim == "nastavak" and not exists:
        sys.exit("Nema započetog izvršavanja sa tom oznakom.")
    check_machine(arguments.oznaka, require_power=arguments.rezim != "proba" and not arguments.na_bateriji)
    keep_awake()
    deadline = time.time() + arguments.rok * 3600 if arguments.rok else None
    run = Run(arguments.oznaka, core.TRIAL if arguments.rezim == "proba" else core.FULL, deadline)
    run.log(f"Režim {arguments.rezim}: {run.data.cities.nunique()} gradova, {len(run.data.y)} redova, {run.data.X.shape[1]} atributa")
    required_phases(run)
    optional_phases(run)
    run.log("Kraj")


if __name__ == "__main__":
    main()
