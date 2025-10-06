# Benchmarking Guide

## Quick Start

```bash
make clean && make
./benchmark_suite.sh
python3 analyze_benchmarks.py
```

## Tests Performed

### 1. Solver Comparison
Compares all 5 CG variants: Standard, Improved, Chronopoulos-Gear, Preconditioned, Pipelined

### 2. Weak Scaling
Constant work per processor: 1/2/4/8 procs with grid sizes 50/71/100/141

### 3. Strong Scaling
Fixed 100×100 grid across 1/2/4/8 processors

### 4. Communication Overhead
Measures Allreduce count impact: 2/iter (Standard) vs 1/iter (Chronopoulos-Gear) vs 0/iter (Pipelined)

### 5. Problem Size Sensitivity
Grid sizes: 30, 50, 70, 100, 150

## Output

**CSV files:** `benchmark_results/`
**Plots:** `plots/` (PNG images + summary.txt)

## Key Metrics

- **Solver comparison:** Time per iteration, total time
- **Weak scaling:** Parallel efficiency (target: >80%)
- **Strong scaling:** Speedup and efficiency
- **Communication:** Allreduces vs iteration time

## For Your Report

### Expected Findings
- Chronopoulos-Gear: ~1.5× faster than Standard CG (50% fewer Allreduces)
- Weak scaling efficiency: 85-95% on local, 75-90% on cluster
- Pipelined CG: Larger benefits on high-latency networks

### Key Figures
1. Solver comparison bar chart
2. Weak scaling efficiency curve
3. Strong scaling speedup plot
4. Communication overhead analysis

## Cluster Deployment

For CEMEF cluster, reduce artificial latency in TP_Project_1.cpp:61 and test up to 32+ processes.

## Custom Tests

```bash
# Specific solver
mpirun -np 4 ./TP_Project_1 -block 1 -n 100 -bsize 5 -solver 3 -r 10

# Block size sweep
for bsize in 3 5 7 10; do
    mpirun -np 4 ./TP_Project_1 -block 1 -n 50 -bsize $bsize -solver 3
done
```

## Troubleshooting

- Missing executable: Run `make`
- Python errors: Install `pip install pandas matplotlib numpy`
- MPI issues: Test with `mpirun -np 2 hostname`
