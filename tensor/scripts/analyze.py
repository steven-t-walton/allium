#!/usr/bin/env python3
"""Summarize tensor_green runs made by run_case.sh and compare them to a dense run.

    analyze.py <reference run dir> <run dir> [<run dir> ...]

The reference is normally the dense run of the same problem. For each run this
prints the per run totals (solve and sweep wall time without diagnostics, peak
memory, TT storage) and, at every field dump time common to the reference and
the run, the relative L2 and max errors of T, E and the group energy
densities E_g over the element averages. It ends with one table row per run
(tolerance, cost, memory, storage, errors at the last common time), e.g. for a
tolerance scan. Only numpy is required.
"""
import csv
import os
import sys

import numpy as np


def read_csv(path):
    """Columns of a CSV file with a header row, as {column name: float array}.

    Used for the diagnostics files of tensor_green (steps.csv, sweeps.csv,
    fields.csv). Returns {} for a file with a header but no data rows."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else {}


def field_path(d, i):
    """Path of field dump i in diagnostics directory d: fields_<i>.csv, or its gzipped
    copy fields_<i>.csv.gz (the run archives compress the dumps losslessly)."""
    path = os.path.join(d, f"fields_{i}.csv")
    return path if os.path.exists(path) else path + ".gz"


def fields(run):
    """Field dumps of a run: {time: {column: element values}} (x, y, T, E, E_<g>).

    Reads out/diagnostics/fields_<i>.csv or fields_<i>.csv.gz for every entry of
    fields.csv; np.loadtxt and gzip.open read either form.
    """
    import gzip
    d = os.path.join(run, "out", "diagnostics")
    index = read_csv(os.path.join(d, "fields.csv"))
    out = {}
    for i, t in zip(index["id"].astype(int), index["time"]):
        path = field_path(d, i)
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
            header = f.readline().strip().split(",")
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        out[round(t, 20)] = dict(zip(header, data.T))
    return out


def rel(a, b):
    """Relative l2 difference ||a - b|| / ||b|| of two arrays (the absolute
    difference if b is zero). Over element averages on a uniform mesh this equals
    the area weighted L2 error."""
    n = np.linalg.norm(b)
    return np.linalg.norm(a - b) / n if n > 0 else np.linalg.norm(a - b)


def tolerance(run):
    """TT truncation tolerance of a run, read from its log.yaml ("cross tolerance:"),
    or NaN for a dense run (no tensor sweep section in the log)."""
    with open(os.path.join(run, "log.yaml")) as f:
        for line in f:
            if line.strip().startswith("cross tolerance:"):
                return float(line.split(":")[1])
    return float("nan")


def summary(run):
    """Print the per run totals of a run and return its steps.csv columns.

    Totals: number of steps and final time; solve time (excluding diagnostics) and
    per step; number of sweeps and time per sweep; peak memory (largest rank, and the
    sum over ranks, largest over the steps); for tensor runs the TT storage fraction
    (TT entries / dense entries: min, mean, max over steps) and the maximum TT rank,
    and the tensor vs dense sweep error if the run compared them (cmp mode); the
    largest energy balance error."""
    s = read_csv(os.path.join(run, "out", "diagnostics", "steps.csv"))
    gb = 1e-9
    print(f"{os.path.basename(run.rstrip('/'))}:")
    print(f"  cycles {len(s['cycle'])}, final time {s['time'][-1]:.4e}")
    print(f"  solve time {s['solve_time'].sum():.2f} s ({s['solve_time'].mean():.3f} s/step), "
          f"diagnostics {s['diag_time'].sum():.2f} s")
    nsweeps = s["sweeps"].sum()
    print(f"  sweeps {int(nsweeps)}, sweep time {s['sweep_time'].sum():.2f} s "
          f"({s['sweep_time'].sum() / max(nsweeps, 1):.3f} s/sweep)")
    print(f"  peak rss max over ranks {s['run_peak_rss_max'][-1] * gb:.3f} GB, "
          f"sum over ranks (max over steps) {s['peak_rss_sum'].max() * gb:.3f} GB")
    if s["tt_entries"].max() > 0:
        frac = s["tt_entries"] / s["dense_entries"]
        print(f"  tt storage fraction min/mean/max {frac.min():.4f}/{frac.mean():.4f}/{frac.max():.4f}, "
              f"max rank {int(s['tt_max_rank'].max())}")
    if s["tt_max_error"].max() >= 0:
        print(f"  max tensor vs dense sweep error {s['tt_max_error'].max():.3e}")
    print(f"  max energy balance {s['energy_balance'].max():.3e}")
    return s


def main():
    """Summarise the reference run and every other run, print the errors against the
    reference at every common field dump time, and finish with one table row per run
    (see the module docstring)."""
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    ref_run, runs = sys.argv[1], sys.argv[2:]
    # the reference: its totals, its field dumps, and its row of the final table
    # (no tolerance, storage or errors)
    s = summary(ref_run)
    ref = fields(ref_run)
    gb = 1e-9
    table = [(os.path.basename(ref_run.rstrip("/")), float("nan"), s["solve_time"].mean(),
              s["sweep_time"].sum() / max(s["sweeps"].sum(), 1), s["run_peak_rss_max"][-1] * gb,
              float("nan"), float("nan"), float("nan"), float("nan"))]
    # every other run: totals, then the errors against the reference at each field dump
    # time both have; the table row keeps the errors at the last common time
    for run in runs:
        print()
        s = summary(run)
        f = fields(run)
        common = sorted(set(ref) & set(f))
        frac = (s["tt_entries"] / s["dense_entries"]).mean() if s["tt_entries"].max() > 0 else float("nan")
        row = [os.path.basename(run.rstrip("/")), tolerance(run), s["solve_time"].mean(),
               s["sweep_time"].sum() / max(s["sweeps"].sum(), 1), s["run_peak_rss_max"][-1] * gb,
               frac, float("nan"), float("nan"), float("nan")]
        table.append(row)
        if not common:
            print("  no field dumps at common times")
            continue
        print(f"  {'time':>11} {'T rel L2':>10} {'T max rel':>10} {'E rel L2':>10} {'Eg max rel L2':>14}")
        for t in common:
            a, b = f[t], ref[t]
            # worst group energy density error over the groups E_<g>
            groups = [k for k in b if k.startswith("E_")]
            eg = max(rel(a[k], b[k]) for k in groups) if groups else float("nan")
            tmax = np.max(np.abs(a["T"] - b["T"]) / np.abs(b["T"]))
            print(f"  {t:11.4e} {rel(a['T'], b['T']):10.3e} {tmax:10.3e} {rel(a['E'], b['E']):10.3e} {eg:14.3e}")
        row[6:9] = [rel(a["T"], b["T"]), rel(a["E"], b["E"]), eg]

    # final table: one row per run (cost, memory, storage, errors at the last common time)
    print()
    print(f"errors vs {table[0][0]} at the last common field time")
    print(f"{'run':>28} {'tol':>8} {'s/step':>8} {'s/sweep':>8} {'peak GB':>8} "
          f"{'storage':>8} {'T rel L2':>9} {'E rel L2':>9} {'Eg max':>9}")
    for r in table:
        print(f"{r[0]:>28} {r[1]:8.0e} {r[2]:8.3f} {r[3]:8.3f} {r[4]:8.3f} "
              f"{r[5]:8.4f} {r[6]:9.2e} {r[7]:9.2e} {r[8]:9.2e}")


if __name__ == "__main__":
    main()
