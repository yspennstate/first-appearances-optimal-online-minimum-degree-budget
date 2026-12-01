#!/usr/bin/env python3
"""Independent online-mindegree-budget referee audit. Never imports or writes anything in online-mindegree-budget.

Requires NumPy for simulation; exact checks use fractions only. Run:
    python3 independent_audit.py --trials 100 > independent_audit.txt
All decisions in simulations precede updating exposed degrees, including at tau_k.
An observed finite success below c_k is not an asymptotic counterexample.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import time

import numpy as np


def exact_constants():
    # Rigorous rational enclosure of e, with a geometric bound on the tail.
    cutoff = 160
    elo = sum((Q(1, math.factorial(i)) for i in range(cutoff + 1)), Q())
    ehi = elo + Q(1, cutoff * math.factorial(cutoff))
    values = {}
    for k in range(1, 31):
        r = Q(k*k - 3*k + 3, 2)
        s = sum((Q(k-d) * sum((Q(1, math.factorial(j)) for j in range(d)), Q())
                 for d in range(1, k)), Q())
        alo, ahi = r-s/elo, r-s/ehi
        assert Q(1, math.factorial(k+1))/elo <= alo
        assert ahi <= Q(1, math.factorial(k+1))
        assert 0 < alo <= ahi
        assert ahi/2 < Q(1, 2**k)
        # Independently integrate e^-u's alternating power series in the
        # positive Poisson sum. Truncate both series with rigorous bounds.
        positive_lo = positive_hi = Q()
        for j in range(k, k+55):
            integ_lo = sum((Q((-1)**h, math.factorial(h)*(j+h+1))
                            for h in range(62)), Q())  # last h=61, lower
            integ_hi = integ_lo + Q(1, math.factorial(62)*(j+63))
            weight = Q(j-k+1, math.factorial(j))
            positive_lo += weight * integ_lo
            positive_hi += weight * integ_hi
        # For j >= J, (j-k+1)/j! <= 1/(j-1)!; tail <= 2/(J-1)!.
        positive_hi += Q(2, math.factorial(k+54))
        assert positive_lo <= ahi and alo <= positive_hi
        assert positive_hi-positive_lo < Q(1, 10**60)
        clo, chi = Q(k, 2)+alo/2, Q(k, 2)+ahi/2
        values[k] = float((clo+chi)/2)
        if k <= 10:
            print(f"CONSTANT k={k:2} c={values[k]:.15f} "
                  f"a_interval_width={float(ahi-alo):.3g} "
                  f"positive_series_width={float(positive_hi-positive_lo):.3g} "
                  f"prior={(.75 if k==1 else k/2+2**(-k)):.12f}")
    print("EXACT_CONSTANTS: 30 rigorous rational enclosures; factorial and prior-bound inequalities PASS")
    return values


def graphs(n):
    edges = list(itertools.combinations(range(n), 2))
    ds = []
    for mask in range(1 << len(edges)):
        d = [0]*n
        for j, (u,v) in enumerate(edges):
            if mask & (1 << j):
                d[u] += 1
                d[v] += 1
        ds.append(d)
    return edges, ds


def exact_obstruction(n, k):
    """Every (exposed,kept) pair; optimal continuation buys ALL future edges.

    Compute its exact failure probability by recurrence, independently of the
    witness construction. Budget is unlimited, making this a strong attack.
    """
    edges, ds = graphs(n)
    M = len(edges)
    full = (1 << M)-1
    mins = [min(d) for d in ds]
    q = Q()
    for seen, d in enumerate(ds):
        if sum(x < k for x in d) != 1:
            continue
        for j in range(M):
            bit = 1 << j
            if not seen & bit and mins[seen | bit] >= k:
                m = seen.bit_count()
                q += Q(1, math.comb(M,m)*(M-m))

    @lru_cache(None)
    def failure(seen, kept):
        if mins[seen] >= k:
            return Q(mins[kept] < k)
        unseen = full ^ seen
        total = Q()
        while unseen:
            bit = unseen & -unseen
            unseen ^= bit
            total += failure(seen | bit, kept | bit)
        return total / (M-seen.bit_count())

    cases = positive = 0
    smallest = Q(1)
    for seen, d in enumerate(ds):
        kept = seen
        while True:
            y = sum(x > 0 and ds[kept][v] == 0 for v,x in enumerate(d))
            lower = q * Q(n-k, n-1) * Q(y, n)
            p = failure(seen,kept)
            assert p >= lower, (n,k,seen,kept,p,lower)
            cases += 1
            if y:
                positive += 1
                smallest = min(smallest, p-lower)
            if kept == 0:
                break
            kept = (kept-1) & seen
    assert cases == 3**M
    print(f"OBSTRUCTION n={n} k={k} histories={cases} Y_positive={positive} "
          f"q={q} min_positive_Y_slack={smallest} PASS", flush=True)


def exact_optimum(n,k,budget):
    """Unrestricted full-history online optimisation, exact rational Bellman DP.

    Past order is irrelevant conditional on seen/kept: future order is uniform,
    so no history-dependent/randomised policy can improve this recurrence.
    """
    edges, ds = graphs(n)
    M = len(edges)
    mins = [min(d) for d in ds]
    full = (1 << M)-1

    @lru_cache(None)
    def win(seen,kept):
        if mins[seen] >= k:
            return Q(mins[kept] >= k)
        remaining = full ^ seen
        total = Q()
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            after = seen | bit
            best = win(after,kept)
            if kept.bit_count() < budget:
                best = max(best, win(after,kept | bit))
            total += best
        return total / (M-seen.bit_count())
    p = win(0,0)
    print(f"OPTIMAL_FULL_HISTORY n={n} k={k} budget={budget} success={p} "
          f"states={win.cache_info().currsize}", flush=True)
    return p


def exact_first_choices():
    edges, ds = graphs(4)
    counts = Counter()
    moments = [0,0]
    for order in itertools.permutations(range(6)):
        exposed = first = 0
        for j in order:
            u,v = edges[j]
            if ds[exposed][u] == 0 or ds[exposed][v] == 0:
                first |= 1 << j
            exposed |= 1 << j
        counts[ds[first][0]] += 1
        x = ds[first][0]-1
        moments[0] += x
        moments[1] += x*(x-1)
    assert Q(moments[0],720) == Q(2,5)
    assert Q(moments[1],720) == Q(2,15)
    # Sorted exponential integral independently evaluated by successive gaps.
    for n in (4,5,10,100,10000):
        for r in range(1,min(6,n-1)):
            rates = [Q(n-r+j-1,n) for j in range(1,r+1)]
            value = Q(math.factorial(r))
            for j in range(r):
                value /= sum(rates[j:])
            value *= Q(math.prod(range(n-r-1,n-1)), n**r)
            root_rate = Q(n-1,n)
            value *= root_rate / (root_rate+sum(rates)-Q(r,n))
            if n == 4 and r <= 2:
                assert value == Q(moments[r-1],720)
            if n == 10000:
                assert abs(float(value)-1/(r+1)) < .001
    print(f"FIRST_CHOICES K4_root_degrees={dict(sorted(counts.items()))} "
          "root_factorial_moments=2/5,2/15; finite-n clock integrals PASS")


def excess(degrees,k):
    return sum(max(x-k,0) for x in degrees)


def exact_threshold_checks():
    print('EXACT_THRESHOLD: n k C n*P(future_degree<=k-2 | prefix_degree=floor(log n)) '
          'E[number_degree_(k-1)_at_m+t]; no finite-n success inferred')
    for n in (200,2000):
        N = n*(n-1)//2
        for k in (2,3,4):
            t = math.floor(n/2*(math.log(n)+(k-1.5)*math.log(math.log(n))))
            for C in (.25,1.5,5.):
                m = math.floor(C*n)
                population = N-m
                marked = n-1-math.floor(math.log(n))
                bad = sum((Q(math.comb(marked,r)*math.comb(population-marked,t-r),
                             math.comb(population,t)) for r in range(k-1)),Q())
                end = m+t
                expected = n*Q(math.comb(n-1,k-1)*math.comb(N-n+1,end-k+1),
                               math.comb(N,end))
                print(f'THRESHOLD {n} {k} {C:g} {float(n*bad):.6g} {float(expected):.6g}')
    # Check the exact probability of no subsequent appearance, with independent
    # product and binomial evaluations. Its large-n log is -2(m-i)/n+o(1).
    for n in (100,200,500):
        N=n*(n-1)//2
        for A in (Q(1,2),Q(3,2),Q(3)):
            m=int(A*n)
            for i in (1,m//2,m):
                p=Q(math.comb(N-i-(n-2),m-i),math.comb(N-i,m-i))
                product=Q(1)
                for j in range(m-i):
                    product *= Q(N-i-(n-2)-j,N-i-j)
                assert p == product
    cases=0
    for k in range(2,11):
        for eps in (Q(1,3),Q(1,7),Q(1,20)):
            A=Q(3,2)
            B=A+4*k/eps**2
            n=math.ceil(16*(B+1)/eps**2)
            size=math.ceil(eps*n)
            probability=Q(size*(size-1)//2-math.floor(B*n),n*(n-1)//2)
            assert probability >= eps**2/2
            assert (B-A)*eps**2/2 == 2*k
            assert Q(1,2)*Q(n*(n-1),2)*64*Q(4,n-1) == 64*n
            cases+=1
    print(f'EXACT_BOUNDS: 27 no-reappearance probabilities, {cases} filling/variance parameter cases PASS')


def policies(k):
    # The first uses precisely PAPER's conservative formula, fixed epsilon=.75.
    # The other two run the same algorithm with shorter fixed phase lengths.
    return [dict(name="paper_prescribed",kind="paper",A=1.5,B=1.5+4*k/.75**2),
            dict(name="paper_A1.5_B5",kind="paper",A=1.5,B=5.),
            dict(name="paper_A.25_B1.5",kind="paper",A=.25,B=1.5),
            dict(name="ordinary_greedy",kind="greedy"),
            *[dict(name=f"adaptive_gamble_{p}",kind="gamble",p=p)
              for p in (.001,.005,.05,.2,.5)],
            *[dict(name=f"history_risk_{beta}",kind="risk",beta=beta)
              for beta in (.1,1.,10.,100.,1000.)]]


def poisson_cdf(r,lam):
    if r < 0:
        return 0.
    term = math.exp(-lam)
    total = term
    for j in range(1,r+1):
        term *= lam/j
        total += term
    return total


def simulate(n,k,trial,constant):
    seed = 202612010000 + 100000*n + 1000*k + trial
    rng = np.random.default_rng(seed)
    # Explicit uniform permutation of the edges of K_n, no replacement.
    us,vs = np.triu_indices(n,1)
    order = rng.permutation(len(us))
    exposed = [0]*n
    first = [0]*n
    deficient = n
    ps = policies(k)
    for p in ps:
        p.update(d=[0]*n, edges=0, rejected_first=0, switch=None,
                 phase_A=None, phase_B=None)
    target_lambda = math.log(n)+(k-1)*math.log(math.log(n))
    for step,idx in enumerate(order,1):
        u,v = int(us[idx]),int(vs[idx])
        new = exposed[u] == 0 or exposed[v] == 0
        if new:
            first[u] += 1
            first[v] += 1
        for p in ps:
            d = p['d']
            low_u,low_v = d[u] < k,d[v] < k
            efficient = low_u and low_v
            if p['kind'] == 'paper':
                if step <= math.floor(p['A']*n):
                    take = new
                elif step <= math.floor(p['B']*n):
                    take = new or efficient
                else:
                    take = low_u or low_v
            elif p['kind'] == 'greedy':
                take = low_u or low_v
            elif p['kind'] == 'gamble':
                # Uses ALL exposed history, not just the purchased graph.
                if p['switch'] is None and deficient <= p['p']*n:
                    p['switch'] = step
                take = (low_u or low_v) if p['switch'] is not None else efficient
            else:
                # Reject an inefficient edge if estimated chance of an
                # endpoint being unfillable after rejection is <= beta/n.
                # This is an online heuristic, not a rigorous risk estimate.
                lam = max(.001,target_lambda-2*step/n)
                risk = max(poisson_cdf(k-d[u]-1,lam) if low_u else 0.,
                           poisson_cdf(k-d[v]-1,lam) if low_v else 0.)
                take = efficient or risk > p['beta']/n
            if take:
                d[u] += 1
                d[v] += 1
                p['edges'] += 1
            elif new:
                p['rejected_first'] += 1
        for w in (u,v):
            exposed[w] += 1
            if exposed[w] == k:
                deficient -= 1
        for p in ps:
            if p['kind'] == 'paper':
                if step == math.floor(p['A']*n):
                    p['phase_A'] = (excess(p['d'],k),exposed.count(0))
                if step == math.floor(p['B']*n):
                    p['phase_B'] = (excess(p['d'],k),
                                    sum(max(k-x,0) for x in p['d']))
                    p['exposed_B'] = exposed.copy()
        if deficient == 0:
            break
    assert min(exposed) == k
    records = []
    # Strictly smaller deterministic linear cap; no ceil ambiguity in records.
    margin = min(.01,(constant-k/2)/2)
    cap = math.floor((constant-margin)*n)
    for p in ps:
        d = p['d']
        assert sum(d) == 2*p['edges']
        E = excess(d,k)
        D = sum(max(k-x,0) for x in d)
        assert 2*p['edges'] == k*n+E-D
        if p['kind'] == 'paper':
            assert p['rejected_first'] == 0
            assert all(x >= y for x,y in zip(d,first))
            if p['phase_B'] is not None:
                Ea,Za = p['phase_A']
                Eb,Db = p['phase_B']
                assert Eb <= Ea+Za
                assert 2*p['edges'] <= k*n+Eb+Db
        success = min(d) >= k
        future_violations = None
        if 'exposed_B' in p:
            future_violations = sum(exposed[w]-x < k-1
                                    for w,x in enumerate(p['exposed_B']))
            if future_violations == 0:
                assert success
        if p['kind'] == 'greedy':
            assert success
        records.append(dict(n=n,k=k,trial=trial,seed=seed,policy=p['name'],
                            A=p.get('A'),B=p.get('B'),tau=step,edges=p['edges'],
                            success=success,under_vertices=sum(x<k for x in d),
                            deficit=D,rejected_first=p['rejected_first'],
                            cost=p['edges']/n,subcritical_cap=cap,subcritical_gap=margin,
                            capped_subcritical_success=success and p['edges']<=cap,
                            first_excess=excess(first,k)/n,
                            future_lemma_violations=future_violations))
    return records


def wilson(wins,trials):
    z = 1.959963984540054
    p = wins/trials
    centre = (p+z*z/(2*trials))/(1+z*z/trials)
    half = z*math.sqrt(p*(1-p)/trials+z*z/(4*trials**2))/(1+z*z/trials)
    return [centre-half,centre+half]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials',type=int,default=100)
    ap.add_argument('--output-json',default='independent_audit.json')
    args = ap.parse_args()
    assert args.trials > 0
    start = time.monotonic()
    print('INDEPENDENT AUDIT; slug=independent_audit_online_mindegree_budget')
    print(f'Python={platform.python_version()} numpy={np.__version__} trials={args.trials}')
    print('Finite simulations test exact tau_k. They neither prove nor refute a fixed-k n->infinity theorem.')
    constants = exact_constants()
    exact_first_choices()
    exact_threshold_checks()
    for n,k in [(4,1),(4,2),(4,3),(5,2),(5,3)]:
        exact_obstruction(n,k)
    assert exact_optimum(4,2,4) == Q(8,15)
    assert exact_optimum(4,2,5) == 1
    assert exact_optimum(5,2,5) == Q(53,189)
    assert exact_optimum(5,2,6) == Q(256,315)
    assert exact_optimum(5,3,8) == Q(179,252)
    rows, summaries = [],[]
    print('SIMULATION columns: n k policy successes/trials mean_edges/n mean_missing_vertices '
          'mean_rejected_first/n successes_with_cap_floor((c_k-delta_k)n)/trials; '
          'delta_k=min(.01,(c_k-k/2)/2); 95% Wilson intervals in JSON',flush=True)
    for n in (200,500,1000,2000):
        for k in (2,3,4):
            group=[]
            for trial in range(args.trials):
                group.extend(simulate(n,k,trial,constants[k]))
            rows.extend(group)
            for policy in policies(k):
                rs=[r for r in group if r['policy']==policy['name']]
                wins=sum(r['success'] for r in rs)
                capped=sum(r['capped_subcritical_success'] for r in rs)
                mean=lambda key: sum(r[key] for r in rs)/len(rs)
                summary=dict(n=n,k=k,policy=policy['name'],trials=len(rs),successes=wins,
                             success_interval_95=wilson(wins,len(rs)),mean_cost=mean('cost'),
                             mean_missing_vertices=mean('under_vertices'),
                             mean_rejected_first_per_n=mean('rejected_first')/n,
                             capped_subcritical_successes=capped,
                             capped_interval_95=wilson(capped,len(rs)))
                summaries.append(summary)
                print(f"SIM {n:4} {k} {policy['name']:24} {wins:3}/{len(rs)} "
                      f"{mean('cost'):.6f} {mean('under_vertices'):.2f} "
                      f"{mean('rejected_first')/n:.5f} {capped:3}/{len(rs)}",flush=True)
    output=dict(slug='independent_audit_online_mindegree_budget',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                python=platform.python_version(),numpy=np.__version__,trials=args.trials,
                constants=constants,summaries=summaries,records=rows,
                elapsed_seconds=time.monotonic()-start,
                limitation='Heuristic search is not exhaustive at large n; no asymptotic inference from these samples.')
    Path(args.output_json).write_text(json.dumps(output,indent=2)+'\n')
    print(f'ALL ASSERTIONS PASS. {len(rows)} policy-runs; elapsed={output["elapsed_seconds"]:.2f}s; JSON={args.output_json}')


if __name__ == '__main__':
    main()
