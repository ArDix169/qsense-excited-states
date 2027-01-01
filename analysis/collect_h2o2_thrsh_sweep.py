"""H2O2 delta_ext sweep table (revision memo section 3).

One row per pair-selection threshold delta_ext at a fixed geometry, with
everything else held at the production values.  Columns, in the memo's words:
worst-root error, per-sector basis sizes, candidate diagonalizations, classical
time and memory, matrix elements requiring shots, maximum CNOTs.  Generators,
eps^2 M and the quantum-only CNOT average are added because they show where
the work goes.

Sources, per threshold directory  <SWEEPROOT>/dext_<delta_ext>/ :
  h2o2_..._UCSF_<n>_<irrep>_<ratio>_S0_T1e-06_C3_for_Arjun_<r>.json
        Q-SENSE energies and n_ucsf          (run_h2o2_thrsh_sweep.sh)
  run_<irrep>_n<n>.log
        candidate diagonalizations ([PARALLEL] ... dispatching N ... evals)
        and selection time ([TIMING] CSF...: TOTAL ...s)
  time_<irrep>_n<n>.txt
        wall time and peak memory (/usr/bin/time -v)
  h2o2_VO_<irrep><n>_<r>.json
        eps^2 M, CNOT/depth, elements requiring shots
                                             (run_meas_h2o2_thrsh_sweep.sh)
and the FCI reference from the baseline pickle
  <BASEROOT>/h2o2_<r>_gen_T2.pkl  (fci_targets)

Missing pieces print as '--', so the script can be run while jobs finish.

Usage (from the repository root):
    python3 analysis/collect_h2o2_thrsh_sweep.py
    SWEEPROOT=/scratch/.../QSENSE_ES_dump/h2o2_thrsh_sweep \\
        python3 analysis/collect_h2o2_thrsh_sweep.py --csv sweep.csv
"""
import argparse
import csv
import glob
import json
import os
import pickle
import re

SWEEPROOT = os.environ.get('SWEEPROOT', 'qsense/QSENSE_ES_dump/h2o2_thrsh_sweep')
BASEROOT = os.environ.get('BASEROOT', 'data/QSENSE_paper_release/Baselines')
RDIST = os.environ.get('RDIST', '3.0')
ETHRSH = 1e-7                                   # held fixed in the sweep
RATIOS = (os.environ.get('RATIO_GRID') or '0.1 1 10 100 1000').split()
SECTORS = [('A', 3), ('B', 2)]

RE_DISPATCH = re.compile(r'\[PARALLEL\] CSF\d+: dispatching (\d+) (?:ia_pair|combo) evals')
RE_SELTIME = re.compile(r'\[TIMING\] CSF\d+: TOTAL ([0-9.]+)s')
RE_WALL = re.compile(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)')
RE_WALL_S = re.compile(r'Elapsed \(wall clock\) seconds: (\d+)')
RE_RSS = re.compile(r'Maximum resident set size \(kbytes\): (\d+)')


def fci_by_irrep(r):
    hits = glob.glob(os.path.join(BASEROOT, f'h2o2_{r}_gen_T2.pkl'))
    if not hits:
        return None
    D = pickle.load(open(hits[0], 'rb'))
    out = {}
    for E, nm, _ in D['fci_targets']:
        out.setdefault(nm, []).append(E)
    return out


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def parse_log(path):
    """(candidate diagonalizations, selection seconds) from a qsense log."""
    if not os.path.exists(path):
        return None, None
    txt = open(path, errors='replace').read()
    ncand = sum(int(m) for m in RE_DISPATCH.findall(txt))
    tsel = sum(float(m) for m in RE_SELTIME.findall(txt))
    return (ncand or None), (tsel or None)


def parse_time(path):
    """(wall seconds, peak memory GiB) from /usr/bin/time -v output."""
    if not os.path.exists(path):
        return None, None
    txt = open(path, errors='replace').read()
    wall = None
    m = RE_WALL.search(txt)
    if m:
        parts = [float(p) for p in m.group(1).split(':')]
        wall = sum(p * 60 ** k for k, p in enumerate(reversed(parts)))
    else:
        m = RE_WALL_S.search(txt)
        wall = float(m.group(1)) if m else None
    m = RE_RSS.search(txt)
    mem = int(m.group(1)) / 1024 ** 2 if m else None
    return wall, mem


def fmt(v, spec, width):
    return f'{v:{width}{spec}}' if v is not None else f'{"--":>{width}}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', help='also write the table to this CSV file')
    ap.add_argument('--classical-ratio', default=None,
                    help='ratio of the classical row (CLASSICAL=1 run), '
                         'e.g. 0.1 for the production basis; adds that row')
    args = ap.parse_args()

    fci = fci_by_irrep(RDIST)
    if fci is None:
        print(f'WARNING: no FCI reference h2o2_{RDIST}_gen_T2.pkl under {BASEROOT}')

    runs = [(r, '') for r in RATIOS]
    if args.classical_ratio:
        runs.append((args.classical_ratio, '_classical'))
    rows = []
    for ratio, suffix in runs:
        dext = float(ratio) * ETHRSH
        d = os.path.join(SWEEPROOT, f'dext_{dext:.0e}{suffix}')
        ratio_tag = str(float(ratio))
        row = {'delta_ext': dext, 'ratio': float(ratio),
               'label': f'{dext:.0e} cl.' if suffix else f'{dext:.0e}'}
        worst = None
        nb = {}
        gens = ncand = 0
        shots = 0
        have_shots = True
        tsel = wall = mem = None
        eps2m = 0.0
        cxmax = dpmax = 0
        have_vo = have_q = True
        for irrep, n in SECTORS:
            q = load_json(os.path.join(
                d, f'h2o2_sto3g_12o18e_UCSF_{n}_{irrep}_{ratio_tag}'
                   f'_S0_T1e-06_C3_for_Arjun_{RDIST}.json'))
            if q is None:
                have_q = False
            else:
                nb[irrep] = q['n_ucsf']
                if fci is not None:
                    for k in range(min(n, len(fci.get(irrep, [])))):
                        err = (q['output_energy'][k] - fci[irrep][k]) * 1e3
                        worst = err if worst is None else max(worst, err)

            c, t = parse_log(os.path.join(d, f'run_{irrep}_n{n}.log'))
            ncand = ncand + c if c is not None else ncand
            tsel = (tsel or 0) + t if t is not None else tsel
            w, m = parse_time(os.path.join(d, f'time_{irrep}_n{n}.txt'))
            wall = max(wall or 0, w) if w is not None else wall   # sectors ran side by side
            mem = max(mem or 0, m) if m is not None else mem

            vo = load_json(os.path.join(d, f'h2o2_VO_{irrep}{n}_{RDIST}.json'))
            if vo is None:
                have_vo = False
                continue
            gens += vo['generators']['total']
            eps2m += vo['sampling_cost']
            cxmax = max(cxmax, vo['cx_counts']['max'])
            dpmax = max(dpmax, vo['depth']['max'])
            if 'n_elements_requiring_shots' in vo:
                shots += vo['n_elements_requiring_shots']
            else:                       # output from before the field existed
                have_shots = False

        row.update({
            'worst_err_mHa': worst,
            'N_A': nb.get('A'), 'N_B': nb.get('B'),
            'N_total': sum(nb.values()) if have_q else None,
            'generators': gens if have_vo else None,
            'candidate_diag': ncand or None,
            'selection_s': tsel,
            'wall_s': wall, 'peak_mem_GiB': mem,
            'elements_requiring_shots': shots if (have_vo and have_shots) else None,
            'eps2M': eps2m if have_vo else None,
            'cx_max': cxmax if have_vo else None,
            'depth_max': dpmax if have_vo else None,
        })
        rows.append(row)

    print(f'\nH2O2 rOO = {RDIST} A, five lowest singlets (A:3 + B:2), '
          f'delta_CSF 1e-6, l_max 3, Ethrsh 1e-7 fixed\n')
    hdr = (f"{'d_ext':>9} {'worst dE':>9} {'N_A':>6} {'N_B':>6} {'N':>6} "
           f"{'gens':>6} {'cand.diag':>10} {'sel.(h)':>8} {'wall(h)':>8} "
           f"{'mem(GiB)':>9} {'shot elts':>10} {'eps^2M':>10} {'maxCX':>6}")
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        h = lambda s: s / 3600 if s is not None else None
        print(f"{r['label']:>9} {fmt(r['worst_err_mHa'], '.3f', 9)} "
              f"{fmt(r['N_A'], 'd', 6)} {fmt(r['N_B'], 'd', 6)} {fmt(r['N_total'], 'd', 6)} "
              f"{fmt(r['generators'], 'd', 6)} {fmt(r['candidate_diag'], 'd', 10)} "
              f"{fmt(h(r['selection_s']), '.2f', 8)} {fmt(h(r['wall_s']), '.2f', 8)} "
              f"{fmt(r['peak_mem_GiB'], '.1f', 9)} {fmt(r['elements_requiring_shots'], 'd', 10)} "
              f"{fmt(r['eps2M'], '.3e', 10)} {fmt(r['cx_max'], 'd', 6)}")
    print('\ncl. = classical control: the same selected basis with every angle '
          'held at zero and the orbitals fixed (no circuits, so no measurement run).')
    print('worst dE = max over the five roots of E - E_FCI (mHa); wall and memory '
          'are the larger of the two sector jobs, which ran side by side.')

    if args.csv:
        with open(args.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f'wrote {args.csv}')


if __name__ == '__main__':
    main()
