# First appearances and the optimal online minimum-degree budget

Zenodo: [doi:10.5281/zenodo.24718989](https://doi.org/10.5281/zenodo.24718989) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible verification suites for *First appearances and the optimal online minimum-degree budget*.

In the uniformly random edge process on $K_n$, Builder must accept or reject each arriving edge irrevocably to achieve minimum degree $k$ by the exact hitting time $\tau_k = \min\{m : \delta(G_m) \ge k\}$. Answering the open question of Katsamaktsis and Letzter (2024/2025; also noted by Espuny D\'iaz, Garbe, Naia, and Smith, 2026), we determine the exact leading budget constant for every fixed integer $k \ge 2$:
$$c_k = \frac{k}{2} + \frac{a_k}{2}, \qquad a_k = \mathbb{E}\bigl[(1 + \operatorname{Poisson}(U) - k)_+\bigr], \quad U \sim \operatorname{Uniform}[0, 1].$$
In particular, $c_2 = \frac{5}{4} - \frac{1}{2e}$ and $c_3 = \frac{9}{4} - \frac{2}{e}$, with $1/(2e(k+1)!) \le c_k - k/2 \le 1/(2(k+1)!) < 2^{-k}$ for all $k \ge 2$.

## Repository contents

- `main.tex` / `main.pdf`: Manuscript source and compiled PDF.
- `figures/`: Clean pure-vector PDF figures (`fig1_optimal_budget_comparison.pdf`, `fig2_delayed_deficit_dynamics.pdf`, `fig3_finite_n_scaling_and_audit.pdf`).
- `explore.py`: High-precision constant evaluations ($1 \le k \le 20$), exact Bellman DP recurrences on $K_4$ and $K_5$, and large-$n$ ($n = 60,000$) diagnostic runs.
- `audit.py`: Standard-library exhaustive obstruction audit across all $3^6 = 729$ pairs on $K_4$ ($k = 1, 2, 3$), all 720 edge orders on $K_4$, and 20,480 degree-accounting transitions on $K_5$.
- `independent_audit.py`: Clean-room independent suite verifying rigorous rational enclosures for $1 \le k \le 30$, 120,285 exact obstruction history/parameter cases on $K_4$ and $K_5$, 5 Bellman optima, and 16,800 policy-runs across 1,200 random edge orders ($n \in \{200, 500, 1000, 2000\}$, $k \in \{2, 3, 4\}$).
- `make_figures.py`: Executes all three verification scripts and regenerates all three pure-vector PDF figures.

## Reproducibility

```bash
python3 make_figures.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
