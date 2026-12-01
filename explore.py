#!/usr/bin/env python3
"""Reproducible checks for online-mindegree-budget. No simulation is used as a proof.

Run: python3 explore.py --all
Outputs: checks.json and checks.txt. Seeds and parameters are included.
"""
from __future__ import annotations
import argparse
import functools
import itertools
import json
import math
import random
import time
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np

mp.mp.dps = 70


def a_series(k):
    # Positive terms: integral_0^1 e^-u u^m/m! du = gammainc(m+1,0,1)/m!
    return mp.fsum((m-k+1)*mp.gammainc(m+1,0,1)/mp.factorial(m)
                   for m in range(k, k+100))


def a_integral(k):
    # Independent Poisson tail formula, no use of the series above.
    def f(u):
        tail_kminus1 = 1 - mp.exp(-u)*mp.fsum(u**j/mp.factorial(j) for j in range(k-1))
        tail_k = 1 - mp.exp(-u)*mp.fsum(u**j/mp.factorial(j) for j in range(k))
        return u*tail_kminus1 - (k-1)*tail_k
    return mp.quad(f, [0,1])


def a_closed(k):
    rational = Fraction(k*k-3*k+3, 2)
    ecoeff = sum((Fraction(k-d)*sum((Fraction(1, math.factorial(j)) for j in range(d)), Fraction())
                  for d in range(1,k)), Fraction())
    value = mp.mpf(rational.numerator)/rational.denominator - mp.mpf(ecoeff.numerator)/ecoeff.denominator/mp.e
    return value, str(rational), str(ecoeff)


def constants():
    out = []
    for k in range(1,21):
        a = a_series(k)
        assert 2/mp.factorial(k+100) < mp.mpf('1e-150')
        b = a_integral(k)
        d, r, s = a_closed(k)
        assert abs(a-b) < mp.mpf('1e-55')
        assert abs(a-d) < mp.mpf('1e-55')
        assert a > 0
        assert a/2 < mp.mpf(2)**(-k)
        lower = 1/(mp.e*mp.factorial(k+1))
        upper = 1/mp.factorial(k+1)
        assert lower <= a <= upper
        c = mp.mpf(k)/2 + a/2
        greedy = mp.mpf(k)/2 + sum(mp.mpf(math.comb(2*j,j))/4**j for j in range(k))/4
        # Independently count overlaps of the two endpoint first-k choices.
        overlap = sum(mp.mpf(math.comb(i+j,i))/2**(i+j)
                      for i in range(k) for j in range(k))
        assert abs(greedy - (k-overlap/4)) < mp.mpf('1e-60')
        out.append(dict(k=k, a=mp.nstr(a,30), c=mp.nstr(c,30),
                        a_rational=r, a_exp_coefficient=s,
                        prior=mp.nstr(mp.mpf('0.75') if k==1 else mp.mpf(k)/2+mp.mpf(2)**(-k),20),
                        greedy=mp.nstr(greedy,20)))
    assert abs(mp.mpf(out[1]['c'])-(mp.mpf(5)/4-1/(2*mp.e))) < mp.mpf('1e-29')
    return out


def edge_order(n, rng):
    """Uniform order without materializing K_n: reject repeated iid pairs."""
    used = set()
    while len(used) < n*(n-1)//2:
        u = rng.randrange(n)
        v = rng.randrange(n-1)
        if v >= u:
            v += 1
        if u > v:
            u,v = v,u
        key = u*n+v
        if key not in used:
            used.add(key)
            yield u,v


def simulate(n, k, seed, A=1.5, B=5.0):
    rng = random.Random(seed)
    exposed = np.zeros(n, dtype=np.int32)
    first = np.zeros(n, dtype=np.int32)
    built = np.zeros(n, dtype=np.int32)
    under = n
    built_edges = 0
    zerosA = None
    excessA = None
    phase2_excess = None
    phase2_deficit = None
    for step,(u,v) in enumerate(edge_order(n,rng),1):
        new = exposed[u] == 0 or exposed[v] == 0
        if new:
            first[u] += 1
            first[v] += 1
        if step <= int(A*n):
            take = new
        elif step <= int(B*n):
            take = new or (built[u] < k and built[v] < k)
        else:
            take = built[u] < k or built[v] < k
        if take:
            built[u] += 1
            built[v] += 1
            built_edges += 1
        for w in (u,v):
            if exposed[w] == k-1:
                under -= 1
            exposed[w] += 1
        if step == int(A*n):
            zerosA = int(np.count_nonzero(exposed == 0))
            excessA = int(np.maximum(built-k,0).sum())
        if step == int(B*n):
            phase2_excess = int(np.maximum(built-k,0).sum())
            phase2_deficit = int(np.maximum(k-built,0).sum())
        if under == 0:
            break
    assert built.sum() == 2*built_edges
    assert first.sum() % 2 == 0
    assert np.all(built >= first)  # every first-appearance edge was bought
    if phase2_excess is not None:
        assert phase2_excess <= excessA + zerosA
        assert built_edges <= (k*n + phase2_excess + phase2_deficit)/2
    return dict(n=n,k=k,seed=seed,A=A,B=B,tau_over_n=step/n,
                cost_over_n=built_edges/n,success=bool(np.all(built>=k)),
                first_edges_over_n=float(first.sum()/(2*n)),
                first_excess_over_n=float(np.maximum(first-k,0).sum()/n),
                first_degree_frequencies=[float(np.mean(first==d)) for d in range(1,7)],
                unseen_phase1=None if zerosA is None else zerosA/n,
                phase2_deficit=None if phase2_deficit is None else phase2_deficit/n,
                warning='Fixed finite A,B; these runs do not certify asymptotic success.')


def exact_dp(n,k,budget):
    edges = list(itertools.combinations(range(n),2))
    M = len(edges)
    degrees = []
    for mask in range(1<<M):
        d = [0]*n
        for i,(u,v) in enumerate(edges):
            if mask>>i&1:
                d[u] += 1
                d[v] += 1
        degrees.append(min(d))
    @functools.lru_cache(None)
    def value(seen, kept):
        if degrees[seen] >= k:
            return Fraction(int(degrees[kept] >= k))
        vals = []
        for i in range(M):
            bit = 1<<i
            if not seen&bit:
                reject = value(seen|bit, kept)
                accept = value(seen|bit,kept|bit) if kept.bit_count() < budget else Fraction(-1)
                vals.append(max(reject,accept))
        return sum(vals, Fraction()) / len(vals)
    ans = value(0,0)
    # Independently enumerate all orders for K4 using the extracted optimal policy.
    if n == 4:
        wins = 0
        for perm in itertools.permutations(range(M)):
            seen = kept = 0
            for i in perm:
                bit = 1<<i
                newseen = seen|bit
                vr = value(newseen, kept)
                va = value(newseen,kept|bit) if kept.bit_count()<budget else Fraction(-1)
                if va > vr:
                    kept |= bit
                seen = newseen
                if degrees[seen] >= k:
                    wins += degrees[kept] >= k
                    break
        assert Fraction(wins,math.factorial(M)) == ans
    return dict(n=n,k=k,budget=budget,optimal_success=str(ans),
                decimal=float(ans),states=value.cache_info().currsize)


def witness_checks(n, k, seed):
    """Exact logical check of the fresh-process witness on sampled histories.

    F is an arbitrary fixed prefix; no strategy simulation or asymptotic
    approximation is needed for the implication being asserted.
    """
    rng = random.Random(seed)
    perm = list(itertools.combinations(range(n),2))
    rng.shuffle(perm)
    F = set(perm[:n])
    Fd = [0]*n
    for u,v in F:
        Fd[u] += 1; Fd[v] += 1
    Y = {v for v in range(n) if Fd[v]>0 and rng.random()<0.5}
    fresh = perm.copy()
    rng.shuffle(fresh)
    fd = [0]*n
    H = set()
    for e in fresh:
        u,v=e
        if min(fd) < k:
            before = fd.copy()
            Hbefore = H.copy()
        fd[u] += 1; fd[v] += 1; H.add(e)
        if min(fd) >= k:
            low = [w for w in range(n) if before[w]<k]
            if len(low)==1:
                w=low[0]
                assert before[w]==k-1
                if w in Y and any(w in f and f not in Hbefore for f in F):
                    uniond=[0]*n
                    newd=[0]*n
                    for a,b in F|Hbefore:
                        uniond[a]+=1; uniond[b]+=1
                    for a,b in Hbefore-F:
                        newd[a]+=1; newd[b]+=1
                    assert min(uniond)>=k
                    assert newd[w] <= k-1
                    return 1
            return 0
    raise AssertionError('hitting time not reached')


def finite_counterexample():
    # A first-appearance edge can be rejected on an individual successful path.
    edges=[(0,1),(0,2),(1,2),(0,3),(1,3),(2,3)]
    kept=[(0,2),(1,2),(0,3),(1,3)]
    deg=[0]*4
    for u,v in kept:
        deg[u]+=1
        deg[v]+=1
    assert min(deg)==2
    assert all(e in edges[:5] for e in kept)
    exposed=[0]*4
    for i,(u,v) in enumerate(edges,1):
        exposed[u]+=1
        exposed[v]+=1
        if min(exposed)>=2:
            assert i==5
            break
    return dict(order=edges,accepted=kept,k=2,tau=5,
                refutes='Every successful history must contain every first-appearance edge.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    start=time.time()
    results={'constants':constants(),'exact_dp':[], 'simulations':[],
             'counterexample':finite_counterexample()}
    for n,k,b in [(4,2,4),(4,2,5),(4,2,6),(5,2,5),(5,2,6),(5,2,7),(5,3,8),(5,3,9)]:
        if args.quick and n==5:
            continue
        results['exact_dp'].append(exact_dp(n,k,b))
    n=10000 if args.quick else 60000
    seeds=range(2) if args.quick else range(6)
    for k in (2,3,4):
        for seed in seeds:
            results['simulations'].append(simulate(n,k,310000+100*k+seed))
    tested=100 if args.quick else 2000
    hits=sum(witness_checks(30,2,470000+s) for s in range(tested))
    results['fresh_witness']={'histories_tested':tested,'witness_events':hits,
                               'all_logical_implications_passed':True}
    # Independent sample directly from the proposed mixed-Poisson law.
    rng=np.random.default_rng(20261201)
    d=1+rng.poisson(rng.random(1000000))
    results['mixed_poisson_sample']={'seed':20261201,'samples':len(d),
             'mean_degree':float(d.mean()),
             'excesses':{str(k):float(np.maximum(d-k,0).mean()) for k in range(1,7)}}
    results['elapsed_seconds']=time.time()-start
    Path('checks.json').write_text(json.dumps(results,indent=2)+'\n')
    lines=['All implemented assertions passed. This is evidence, not a proof.',
           'k       candidate c_k                     prior upper bound']
    lines += [f"{r['k']:2d}  {r['c']:34s} {r['prior']}" for r in results['constants'][:10]]
    lines+=['Exact small-n optimal success probabilities:']
    lines += [str(r) for r in results['exact_dp']]
    lines += ['Simulations (fixed finite phase lengths; not asymptotic certification):']
    lines += [str(r) for r in results['simulations']]
    lines += [str(results['fresh_witness']),str(results['mixed_poisson_sample'])]
    Path('checks.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':
    main()
