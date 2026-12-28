# Exact CP-SAT solver on DMN instances

Solves: 144 | solved to proven optimality: 103 | found a solution: 144 | solution verified by the evaluator: 144
Proven optimal AND equal to the published optimum (|diff| < 1e-4): 103 of 103
Mean solver runtime: 16.3 s (max 30.0 s)

Metaheuristics: runs of results_pilot_large with a 5 s budget (columns <ALG>_best / <ALG>_mean = best / mean makespan over seeds).

| algorithm | instances compared | mean gap of the mean run (%) | mean gap of the best run (%) |
|---|---|---|---|
| ALNS | 144 | 1.675 | 0.949 |
| GA | 144 | 1.620 | 0.687 |
| HYBRID | 144 | 0.966 | 0.328 |
| LKH | 144 | 11.324 | 11.324 |
| TS | 144 | 1.711 | 1.128 |
| CP-SAT (exact, time-limited) | 144 | 0.456 | 0.456 |
