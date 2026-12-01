#!/usr/bin/env python3
"""Independent finite exhaustive audit. Uses only the standard library.
Does not import explore.py or reuse its numerical formulas.
"""
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


def graph_data(n):
    edges=list(itertools.combinations(range(n),2))
    deg=[]
    for mask in range(1<<len(edges)):
        d=[0]*n
        for j,(u,v) in enumerate(edges):
            if mask>>j&1:
                d[u]+=1;d[v]+=1
        deg.append(d)
    return edges,deg


def unique_probability(n,k):
    edges,deg=graph_data(n)
    M=len(edges)
    ans=Fraction()
    by_vertex=[Fraction() for _ in range(n)]
    for mask,d in enumerate(deg):
        if min(d)>=k:
            continue
        low=[v for v in range(n) if d[v]<k]
        if len(low)!=1:
            continue
        for j,e in enumerate(edges):
            bit=1<<j
            if not mask&bit and min(deg[mask|bit])>=k:
                m=mask.bit_count()
                prob=Fraction(1,math.comb(M,m)*(M-m))
                ans+=prob
                by_vertex[low[0]]+=prob
    assert all(p==ans/n for p in by_vertex)
    return ans


def obstruction_exhaustive(n,k):
    edges,deg=graph_data(n)
    M=len(edges)
    full=(1<<M)-1
    q=unique_probability(n,k)
    count=0
    worst_slack=Fraction(1)
    for F in range(1<<M):
        rest=[j for j in range(M) if not F>>j&1]
        B=F
        while True:
            Y=sum(deg[F][v]>0 and deg[B][v]==0 for v in range(n))
            failures=0
            orders=0
            for perm in itertools.permutations(rest):
                G=F
                H=B
                if min(deg[G])<k:
                    for j in perm:
                        G|=1<<j
                        H|=1<<j  # strongest continuation: buy every future edge
                        if min(deg[G])>=k:
                            break
                failures+=min(deg[H])<k
                orders+=1
            p=Fraction(failures,orders)
            bound=q*Fraction(n-k,n-1)*Fraction(Y,n)
            assert p>=bound,(n,k,F,B,p,bound)
            if Y:
                worst_slack=min(worst_slack,p-bound)
            count+=1
            if B==0:
                break
            B=(B-1)&F
    return dict(n=n,k=k,histories=count,unique_probability=str(q),
                worst_positive_Y_slack=str(worst_slack),passed=True)


def first_graph_exhaustive():
    n=4
    edges,deg=graph_data(n)
    M=len(edges)
    sums=[0]*4
    root_moments=[0,0,0]
    max_move_difference=0
    def graph(order):
        seen=0
        first=0
        for j in order:
            u,v=edges[j]
            if deg[seen][u]==0 or deg[seen][v]==0:
                first|=1<<j
            seen|=1<<j
        return first
    for perm in itertools.permutations(range(M)):
        F=graph(perm)
        x=deg[F][0]-1
        root_moments[1]+=x
        root_moments[2]+=x*(x-1)
        for k in range(1,4):
            sums[k]+=sum(max(d-k,0) for d in deg[F])
        sums[0]+=F.bit_count()
        for j in range(M):
            rest=list(perm)
            moved=rest.pop(j)
            for dest in range(M):
                changed=rest[:dest]+[moved]+rest[dest:]
                Fnew=graph(changed)
                assert (F^Fnew).bit_count()<=4
                for k in range(1,4):
                    difference=abs(sum(max(d-k,0) for d in deg[F])-sum(max(d-k,0) for d in deg[Fnew]))
                    assert difference<=8
                    max_move_difference=max(max_move_difference,difference)
    mean=Fraction(sums[0],math.factorial(M))
    # Independent exact count: n directed choices, subtract mutual choices.
    predicted=Fraction(n)-Fraction(n*(n-1),2*(2*n-3))
    assert mean==predicted
    exact_moments={}
    for r in (1,2):
        # Integrate the clock formula by sorting s_1,...,s_r and
        # changing to successive gaps. All factors are rational.
        rates=[Fraction(n-r+j-1,n) for j in range(1,r+1)]
        integral=Fraction(math.factorial(r))
        for j in range(r):
            integral/=sum(rates[j:],Fraction())
        prefactor=Fraction(math.prod(range(n-2-r+1,n-1)),n**r)
        root_rate=Fraction(n-1,n)
        theoretical=prefactor*integral*root_rate/(root_rate+sum(rates)-Fraction(r,n))
        enumerated=Fraction(root_moments[r],math.factorial(M))
        assert enumerated==theoretical
        exact_moments[str(r)]=str(enumerated)
    return dict(n=n,orders=math.factorial(M),mean_first_edges=str(mean),
                mean_degree=str(2*mean/n),root_factorial_moments=exact_moments,max_resampling_excess_difference=max_move_difference,
                mean_excess_per_vertex={str(k):str(Fraction(sums[k],n*math.factorial(M))) for k in range(1,4)},
                passed=True)


def accounting_exhaustive(n=5):
    edges,deg=graph_data(n)
    count=0
    for mask,d in enumerate(deg):
        for k in range(1,n):
            E=sum(max(x-k,0) for x in d)
            D=sum(max(k-x,0) for x in d)
            assert 2*mask.bit_count()==k*n+E-D
            for j,(u,v) in enumerate(edges):
                bit=1<<j
                if mask&bit:
                    continue
                new=deg[mask|bit]
                En=sum(max(x-k,0) for x in new)
                Dn=sum(max(k-x,0) for x in new)
                if d[u]<k and d[v]<k:
                    assert En==E and Dn==D-2
                if d[u]==0 or d[v]==0:
                    assert En-E<=1
                count+=1
    return dict(n=n,edge_transitions=count,passed=True)


def filling_constants():
    cases=0
    for k in range(2,7):
        for A in (1,4):
            for eps in (Fraction(1,2),Fraction(1,5),Fraction(1,20),Fraction(1,100)):
                B=A+4*k/eps**2
                threshold=math.ceil(16*(B+1)/eps**2)
                for n in (threshold,2*threshold):
                    size=math.ceil(eps*n)
                    prefix=math.floor(B*n)
                    numerator=Fraction(size*(size-1),2)-prefix
                    denominator=Fraction(n*(n-1),2)
                    assert numerator/denominator>=eps**2/2
                    assert (B-A)*eps**2/2==2*k
                    assert Fraction(1,2)*denominator*64*Fraction(4,n-1)==64*n
                    cases+=1
    return dict(cases=cases,passed=True)


def main():
    out={'obstruction':[obstruction_exhaustive(4,k) for k in (1,2,3)],
         'first_graph':first_graph_exhaustive(),
         'accounting':accounting_exhaustive(),
         'filling_constants':filling_constants(),
         'unique_probabilities':{f'{n},{k}':str(unique_probability(n,k)) for n in (4,5,6) for k in range(1,min(n,5))}}
    Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
