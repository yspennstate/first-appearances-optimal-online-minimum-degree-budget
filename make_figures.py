#!/usr/bin/env python3
"""Run all three verification suites and generate three pure-vector PDFs.

Run from any directory: python3 make_figures.py
No smoothing, fabricated samples, or successful-path filtering.
"""
from pathlib import Path
import importlib.util
import json
import math
import random
import re
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import mpmath as mp
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
mp.mp.dps = 90
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.6,
    'savefig.bbox': 'tight', 'savefig.pad_inches': .05,
})
TEAL, ORANGE, BLUE, GREY = '#00796B', '#C65D18', '#355FA2', '#737373'


def save(fig, name):
    fig.savefig(OUT / name, metadata={
        'Title': name.removesuffix('.pdf'),
        'Author': 'Yitzchak Shmalo',
        'Creator': 'make_figures.py / Matplotlib',
        'CreationDate': None, 'ModDate': None,
    })
    plt.close(fig)


def constants():
    rows = []
    for k in range(2, 11):
        a = mp.fsum((j - k + 1) * mp.gammainc(j + 1, 0, 1) / mp.factorial(j)
                    for j in range(k, k + 100))
        greedy = mp.mpf(k) / 2 + mp.fsum(mp.binomial(2 * j, j) / 4 ** j
                                         for j in range(k)) / 4
        rows.append(dict(k=k, offline=mp.mpf(k) / 2, unavoidable=a / 2,
                         optimum=mp.mpf(k) / 2 + a / 2,
                         prior=mp.mpf(k) / 2 + mp.mpf(2) ** (-k), greedy=greedy))
    return rows


def fig1(rows):
    ks = np.array([r['k'] for r in rows])
    field = lambda key: np.array([float(r[key]) for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.05), layout='constrained')
    ax = axs[0]
    ax.plot(ks, field('greedy'), 's-', color=GREY, ms=3.5, label='Ordinary greedy')
    ax.plot(ks, field('prior'), '^--', color=BLUE, ms=3.5, label='Katsamaktsis–Letzter')
    ax.plot(ks, field('optimum'), 'o-', color=TEAL, ms=4, label=r'Optimal $c_k$')
    ax.plot(ks, field('offline'), ':', color='black', label=r'Degree-sum bound $k/2$')
    ax.fill_between(ks, field('offline'), field('optimum'), color=ORANGE, alpha=.35)
    ax.set(title='(a) Leading budget constants', xlabel=r'Fixed minimum degree $k$',
           ylabel='Accepted edges per vertex')
    ax.legend(loc='upper left', frameon=False, fontsize=7.5)
    ax = axs[1]
    ax.semilogy(ks, field('greedy') - ks / 2, 's-', color=GREY, ms=3.5)
    ax.semilogy(ks, field('prior') - ks / 2, '^--', color=BLUE, ms=3.5)
    ax.semilogy(ks, field('unavoidable'), 'o-', color=ORANGE, ms=4,
                label=r'Unavoidable first appearances: $a_k/2$')
    lo = np.array([float(1 / (2 * mp.e * mp.factorial(int(k) + 1))) for k in ks])
    hi = np.array([float(1 / (2 * mp.factorial(int(k) + 1))) for k in ks])
    ax.fill_between(ks, lo, hi, color=ORANGE, alpha=.13,
                    label=r'$[1/(2e(k+1)!),\;1/(2(k+1)!)]$')
    ax.set(title='(b) The positive excess above $k/2$', xlabel=r'Fixed minimum degree $k$',
           ylabel=r'Budget excess (log scale)')
    ax.legend(loc='lower left', frameon=False, fontsize=7)
    for ax in axs:
        ax.set_xticks(ks); ax.grid(axis='y', alpha=.2, lw=.5)
    save(fig, 'fig1_optimal_budget_comparison.pdf')


def trajectory(author):
    spec = importlib.util.spec_from_file_location('audited_explore', ROOT / 'explore.py')
    original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    row = next(r for r in author['simulations'] if r['k'] == 2 and r['seed'] == 310200)
    n, k, A, B, seed = [row[key] for key in ('n', 'k', 'A', 'B', 'seed')]
    exposed, built, first = [[0] * n for _ in range(3)]
    low_g = low_b = n
    deficit = k * n
    accepted = 0
    states = [(0, 0, n, n, deficit)]
    for step, (u, v) in enumerate(original.edge_order(n, random.Random(seed)), 1):
        new = exposed[u] == 0 or exposed[v] == 0
        if new:
            first[u] += 1; first[v] += 1
        take = (new if step <= int(A * n) else
                new or (built[u] < k and built[v] < k) if step <= int(B * n) else
                built[u] < k or built[v] < k)
        if take:
            accepted += 1
            for w in (u, v):
                if built[w] < k:
                    deficit -= 1
                if built[w] == k - 1:
                    low_b -= 1
                built[w] += 1
        for w in (u, v):
            if exposed[w] == k - 1:
                low_g -= 1
            exposed[w] += 1
        states.append((step, accepted, low_g, low_b, deficit))
        if low_g == 0:
            break
    assert step / n == row['tau_over_n']
    assert accepted / n == row['cost_over_n']
    assert (low_b == 0) == row['success']
    assert sum(max(x - k, 0) for x in first) / n == row['first_excess_over_n']
    assert 2 * accepted == k * n + sum(max(x - k, 0) for x in built) - deficit
    assert min(exposed) == k and min(built) < k
    arr = np.array(states, dtype=np.int64)
    info = dict(n=n, k=k, seed=seed, A=A, B=B, tau=step, accepted=accepted,
                exposed_low=low_g, purchased_low=low_b, remaining_deficit=deficit)
    return arr, info


def fig2(arr, info):
    n, tau = info['n'], info['tau']
    whole = np.unique(np.r_[np.linspace(0, tau, 1700, dtype=int),
                            int(info['A'] * n), int(info['B'] * n), tau])
    start = tau - n
    zoom = np.unique(np.r_[np.linspace(start, tau, 1000, dtype=int), tau])
    fig, axs = plt.subplots(3, 2, figsize=(7.1, 5.4), layout='constrained')
    for col, indices in enumerate((whole, zoom)):
        x = arr[indices, 0] / n
        ax = axs[0, col]
        ax.step(x, arr[indices, 1] / n, where='post', color=TEAL)
        ax.set_ylabel(r'Accepted edges $E_{\rm acc}/n$')
        ax.set_title('(a) Full edge stream' if col == 0 else '(b) Final $n$ exposures')
        ax = axs[1, col]
        ax.step(x, arr[indices, 3], where='post', color=ORANGE, label='Purchased graph')
        ax.step(x, arr[indices, 2], where='post', color=BLUE, label='Exposed graph')
        ax.set_ylabel('Vertices of degree < 2')
        ax.legend(frameon=False, fontsize=7, loc='upper right')
        if col == 0:
            ax.set_yscale('symlog', linthresh=1)
        ax = axs[2, col]
        ax.step(x, arr[indices, 4], where='post', color=ORANGE)
        ax.set_ylabel(r'Remaining deficit $\mathcal{D}_2$')
        ax.set_xlabel(r'Exposed edges per vertex $m/n$')
        if col == 0:
            ax.set_yscale('symlog', linthresh=1)
        for ax in axs[:, col]:
            ax.axvline(tau / n, color='black', ls=':', lw=.9)
            ax.set_xlim(x[0], x[-1] + .025)
            ax.grid(axis='y', alpha=.2, lw=.5)
            if col == 0:
                for phase, color in ((info['A'], GREY), (info['B'], BLUE)):
                    ax.axvline(phase, color=color, ls='--', lw=.7)
            else:
                ax.ticklabel_format(axis='y', useOffset=False, style='plain')
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axs[0, 0].text(.25, .18, r'$A=1.5$     $B=5$', transform=axs[0, 0].transAxes, fontsize=8)
    axs[2, 1].text(.04, .12, f"At $\\tau_2$: {info['remaining_deficit']} unfilled units",
                   transform=axs[2, 1].transAxes, fontsize=8, color=ORANGE)
    save(fig, 'fig2_delayed_deficit_dynamics.pdf')


def fig3(author, audit, referee, ref_log, rows):
    summary = []
    for k in (2, 3, 4):
        for n in (200, 500, 1000, 2000, 60000):
            if n == 60000:
                runs = [r for r in author['simulations'] if r['k'] == k]
                costs = np.array([r['cost_over_n'] for r in runs])
                proxy = np.array([k / 2 + r['first_excess_over_n'] / 2 for r in runs])
            else:
                runs = [r for r in referee['records'] if r['n'] == n and r['k'] == k
                        and r['policy'] == 'paper_A1.5_B5']
                costs = np.array([r['cost'] for r in runs])
                proxy = np.array([k / 2 + r['first_excess'] / 2 for r in runs])
            count = len(runs)
            half = student_t.ppf(.975, count - 1) * costs.std(ddof=1) / math.sqrt(count)
            phalf = student_t.ppf(.975, count - 1) * proxy.std(ddof=1) / math.sqrt(count)
            summary.append(dict(n=n, k=k, orders=count, successes=sum(r['success'] for r in runs),
                                mean_cost=float(costs.mean()), cost_t95_halfwidth=float(half),
                                mean_first_excess_proxy=float(proxy.mean()), proxy_t95_halfwidth=float(phalf)))
    fig = plt.figure(figsize=(7.1, 5.45), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.04])
    for col, k in enumerate((2, 3, 4)):
        ax = fig.add_subplot(grid[0, col])
        rs = [r for r in summary if r['k'] == k]
        ns = [r['n'] for r in rs]
        ax.errorbar(ns, [r['mean_cost'] for r in rs],
                    yerr=[r['cost_t95_halfwidth'] for r in rs], color=ORANGE,
                    marker='o', ms=3.5, capsize=2, lw=1.2, label='Acceptance cost')
        ax.errorbar(ns, [r['mean_first_excess_proxy'] for r in rs],
                    yerr=[r['proxy_t95_halfwidth'] for r in rs], color=BLUE,
                    marker='s', ms=3, ls='--', capsize=2, lw=1,
                    label=r'$k/2+\mathcal{E}_k(F)/(2n)$')
        c = float(next(r['optimum'] for r in rows if r['k'] == k))
        ax.axhline(c, color=TEAL, lw=1.3, label=r'Exact $c_k$')
        ax.set_xscale('log'); ax.set_xticks([200, 2000, 60000], ['200', '2,000', '60,000'])
        ax.set_title(f'({chr(97 + col)}) $k={k}$')
        ax.set_xlabel('Number of vertices $n$')
        ax.set_ylabel('Edges per vertex' if col == 0 else '')
        ax.grid(axis='y', alpha=.2, lw=.5)
        ax.ticklabel_format(axis='y', useOffset=False, style='plain')
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if col == 0:
            ax.legend(frameon=False, fontsize=6.8, loc='lower right')
    ax = fig.add_subplot(grid[1, :]); ax.axis('off')
    histories = sum(map(int, re.findall(r'OBSTRUCTION .*?histories=(\d+)', ref_log)))
    exact_bellman = len(re.findall(r'^OPTIMAL_FULL_HISTORY ', ref_log, flags=re.M))
    no_repeat, filling = map(int, re.search(
        r'EXACT_BOUNDS: (\d+) no-reappearance probabilities, (\d+) filling/variance parameter cases PASS', ref_log).groups())
    assert histories == 120285 and exact_bellman == 5
    table_rows = [
        ['Constants checked', f"k = 1–{len(author['constants'])}", f"k = 1–{len(referee['constants'])}"],
        ['Obstruction history / k cases', f"{sum(r['histories'] for r in audit['obstruction']):,}", f'{histories:,}'],
        ['Complete edge orders on $K_4$', f"{audit['first_graph']['orders']:,}", '720'],
        ['Exact Bellman budget cases', str(len(author['exact_dp'])), str(exact_bellman)],
        ['Degree-accounting transitions', f"{audit['accounting']['edge_transitions']:,}", '—'],
        ['Filling / variance cases', str(audit['filling_constants']['cases']), str(filling)],
        ['No-reappearance checks', '—', str(no_repeat)],
        ['Delayed successes ($A=1.5,B=5$)', f"{sum(r['success'] for r in author['simulations'])}/{len(author['simulations'])}",
         f"{sum(r['success'] for r in referee['records'] if r['policy'] == 'paper_A1.5_B5')}/1,200"],
        ['All simulated policy-runs', str(len(author['simulations'])), f"{len(referee['records']):,} (1,200 orders)"],
    ]
    ax.set_title('(d) Replayed quantitative checks: all implemented exact assertions pass', loc='left', fontsize=9)
    table = ax.table(cellText=table_rows, colLabels=['Calculation', 'Primary suite', 'Separate suite'],
                     colWidths=[.49, .22, .29], cellLoc='left', loc='center', bbox=[0, 0, 1, .96])
    table.auto_set_font_size(False); table.set_fontsize(8)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#DDDDDD'); cell.set_linewidth(.35)
        if r == 0:
            cell.set_facecolor('#EDF3F2'); cell.set_text_props(weight='bold')
    save(fig, 'fig3_finite_n_scaling_and_audit.pdf')


def main():
    subprocess.run([sys.executable, str(ROOT / 'explore.py'), '--all'], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'audit.py')], cwd=ROOT, check=True)
    proc = subprocess.run([sys.executable, str(ROOT / 'independent_audit.py'), '--trials', '100',
                           '--output-json', 'independent_audit.json'],
                          cwd=ROOT, capture_output=True, text=True, check=True)
    author = json.loads((ROOT / 'checks.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT / 'audit.json').read_text(encoding='utf-8'))
    referee = json.loads((ROOT / 'independent_audit.json').read_text(encoding='utf-8'))
    rows = constants(); fig1(rows)
    arr, info = trajectory(author); fig2(arr, info)
    fig3(author, audit, referee, proc.stdout, rows)
    print(json.dumps(info, indent=2))
    print('Wrote three clean vector figures in', OUT)


if __name__ == '__main__':
    main()
