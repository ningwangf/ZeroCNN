# Lessons Learned

1. Joint phase-defocus optimization is feasible but numerically delicate.
2. Defocus update stabilization (bounded parameterization + normalized objective) is important for stable convergence.
3. Peak best run and robust mean performance can favor different cases.
4. Gerchberg-Saxton post-refinement helps many runs, but improvements are not uniform across all metrics/cases.
5. Seed and initialization sensitivity must be reported with robust statistics, not only best-case values.
6. Longer fixed training budgets do not automatically improve robustness.
