#!/usr/bin/env python3
"""
Benchmark Analysis and Visualization
Generates plots and summary statistics from benchmark CSV files
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os
from pathlib import Path

plt.style.use('seaborn-v0_8-darkgrid')
RESULTS_DIR = "benchmark_results"
PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)

def find_latest_csvs():
    """Find the most recent benchmark CSV files"""
    files = {}
    for pattern in ['solver_comparison', 'weak_scaling', 'strong_scaling',
                    'communication_comparison', 'problem_size_sensitivity']:
        matches = glob.glob(f"{RESULTS_DIR}/{pattern}_*.csv")
        if matches:
            files[pattern] = max(matches, key=os.path.getctime)
    return files

def plot_solver_comparison(csv_file):
    """Compare execution times across different solvers"""
    df = pd.read_csv(csv_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Time comparison
    solvers = df['solver_name'].values
    times = df['time_seconds'].values
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']

    ax1.bar(range(len(solvers)), times, color=colors[:len(solvers)])
    ax1.set_xlabel('Solver', fontsize=11)
    ax1.set_ylabel('Total Time (s)', fontsize=11)
    ax1.set_title('Solver Performance Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(len(solvers)))
    ax1.set_xticklabels([s.replace('_', ' ') for s in solvers], rotation=30, ha='right')
    ax1.grid(axis='y', alpha=0.3)

    # Time per iteration
    time_per_iter = df['time_per_iter'].values * 1000  # Convert to ms
    ax2.bar(range(len(solvers)), time_per_iter, color=colors[:len(solvers)])
    ax2.set_xlabel('Solver', fontsize=11)
    ax2.set_ylabel('Time per Iteration (ms)', fontsize=11)
    ax2.set_title('Per-Iteration Performance', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(len(solvers)))
    ax2.set_xticklabels([s.replace('_', ' ') for s in solvers], rotation=30, ha='right')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/solver_comparison.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {PLOTS_DIR}/solver_comparison.png")

def plot_weak_scaling(csv_file):
    """Plot weak scaling efficiency"""
    df = pd.read_csv(csv_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Execution time
    ax1.plot(df['np'], df['time_seconds'], 'o-', color='#2E86AB', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Processes', fontsize=11)
    ax1.set_ylabel('Execution Time (s)', fontsize=11)
    ax1.set_title('Weak Scaling: Time vs Processes', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(df['np'])

    # Ideal line would be flat for perfect weak scaling
    ax1.axhline(y=df['time_seconds'].iloc[0], color='red', linestyle='--',
                alpha=0.5, label='Ideal (constant time)')
    ax1.legend()

    # Efficiency
    ax2.plot(df['np'], df['efficiency'], 's-', color='#F18F01', linewidth=2, markersize=8)
    ax2.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='Ideal (100%)')
    ax2.set_xlabel('Number of Processes', fontsize=11)
    ax2.set_ylabel('Parallel Efficiency (%)', fontsize=11)
    ax2.set_title('Weak Scaling Efficiency', fontsize=12, fontweight='bold')
    ax2.set_ylim([0, 110])
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(df['np'])
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/weak_scaling.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {PLOTS_DIR}/weak_scaling.png")

def plot_strong_scaling(csv_file):
    """Plot strong scaling speedup and efficiency"""
    df = pd.read_csv(csv_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Speedup
    ax1.plot(df['np'], df['speedup'], 'o-', color='#2E86AB', linewidth=2,
             markersize=8, label='Actual Speedup')
    ax1.plot(df['np'], df['np'], '--', color='red', alpha=0.5, label='Ideal (linear)')
    ax1.set_xlabel('Number of Processes', fontsize=11)
    ax1.set_ylabel('Speedup', fontsize=11)
    ax1.set_title('Strong Scaling: Speedup', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(df['np'])
    ax1.legend()

    # Efficiency
    ax2.plot(df['np'], df['efficiency'], 's-', color='#F18F01', linewidth=2, markersize=8)
    ax2.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='Ideal (100%)')
    ax2.set_xlabel('Number of Processes', fontsize=11)
    ax2.set_ylabel('Parallel Efficiency (%)', fontsize=11)
    ax2.set_title('Strong Scaling: Efficiency', fontsize=12, fontweight='bold')
    ax2.set_ylim([0, 110])
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(df['np'])
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/strong_scaling.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {PLOTS_DIR}/strong_scaling.png")

def plot_communication_comparison(csv_file):
    """Compare communication overhead between solvers"""
    df = pd.read_csv(csv_file)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(df))
    width = 0.35

    solvers = [s.replace('_', ' ') for s in df['solver_name'].values]
    iter_times = df['avg_iter_time_ms'].values
    allreduces = df['allreduces_per_iter'].values

    ax.bar(x - width/2, iter_times, width, label='Avg Iteration Time (ms)',
           color='#2E86AB')
    ax2 = ax.twinx()
    ax2.bar(x + width/2, allreduces, width, label='Allreduces/iter',
            color='#F18F01', alpha=0.7)

    ax.set_xlabel('Solver', fontsize=11)
    ax.set_ylabel('Average Iteration Time (ms)', fontsize=11, color='#2E86AB')
    ax2.set_ylabel('Allreduces per Iteration', fontsize=11, color='#F18F01')
    ax.set_title('Communication Overhead Analysis', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(solvers, rotation=20, ha='right')
    ax.tick_params(axis='y', labelcolor='#2E86AB')
    ax2.tick_params(axis='y', labelcolor='#F18F01')

    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/communication_comparison.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {PLOTS_DIR}/communication_comparison.png")

def plot_problem_size_sensitivity(csv_file):
    """Plot performance scaling with problem size"""
    df = pd.read_csv(csv_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Total time vs problem size
    ax1.plot(df['total_dofs'], df['time_seconds'], 'o-', color='#2E86AB',
             linewidth=2, markersize=8)
    ax1.set_xlabel('Total DOFs', fontsize=11)
    ax1.set_ylabel('Execution Time (s)', fontsize=11)
    ax1.set_title('Time vs Problem Size', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Iterations vs problem size
    ax2.plot(df['total_dofs'], df['iterations'], 's-', color='#F18F01',
             linewidth=2, markersize=8)
    ax2.set_xlabel('Total DOFs', fontsize=11)
    ax2.set_ylabel('Iterations to Convergence', fontsize=11)
    ax2.set_title('Convergence vs Problem Size', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/problem_size_sensitivity.png", dpi=300, bbox_inches='tight')
    print(f"✓ Generated: {PLOTS_DIR}/problem_size_sensitivity.png")

def generate_summary_report(csv_files):
    """Generate a text summary of key findings"""
    report = []
    report.append("=" * 70)
    report.append("BENCHMARK ANALYSIS SUMMARY")
    report.append("=" * 70)
    report.append("")

    # Solver comparison
    if 'solver_comparison' in csv_files:
        df = pd.read_csv(csv_files['solver_comparison'])
        report.append("SOLVER COMPARISON:")
        report.append(f"  Fastest solver: {df.loc[df['time_seconds'].idxmin(), 'solver_name']}")
        report.append(f"  Best time: {df['time_seconds'].min():.4f} s")
        report.append(f"  Slowest solver: {df.loc[df['time_seconds'].idxmax(), 'solver_name']}")
        report.append(f"  Worst time: {df['time_seconds'].max():.4f} s")
        speedup = df['time_seconds'].max() / df['time_seconds'].min()
        report.append(f"  Speedup ratio: {speedup:.2f}x")
        report.append("")

    # Weak scaling
    if 'weak_scaling' in csv_files:
        df = pd.read_csv(csv_files['weak_scaling'])
        report.append("WEAK SCALING:")
        report.append(f"  Processes tested: {df['np'].min()} to {df['np'].max()}")
        report.append(f"  Efficiency at {df['np'].max()} procs: {df['efficiency'].iloc[-1]:.1f}%")
        report.append(f"  Time increase: {df['time_seconds'].iloc[-1] / df['time_seconds'].iloc[0]:.2f}x")
        report.append("")

    # Strong scaling
    if 'strong_scaling' in csv_files:
        df = pd.read_csv(csv_files['strong_scaling'])
        report.append("STRONG SCALING:")
        report.append(f"  Processes tested: {df['np'].min()} to {df['np'].max()}")
        report.append(f"  Maximum speedup: {df['speedup'].max():.2f}x on {df.loc[df['speedup'].idxmax(), 'np']} procs")
        report.append(f"  Efficiency at {df['np'].max()} procs: {df['efficiency'].iloc[-1]:.1f}%")
        report.append("")

    report.append("=" * 70)

    summary_text = "\n".join(report)
    print(summary_text)

    with open(f"{PLOTS_DIR}/summary.txt", 'w') as f:
        f.write(summary_text)
    print(f"\n✓ Summary saved to: {PLOTS_DIR}/summary.txt")

def main():
    print("=" * 70)
    print("BENCHMARK ANALYSIS & VISUALIZATION")
    print("=" * 70)
    print()

    csv_files = find_latest_csvs()

    if not csv_files:
        print("Error: No benchmark CSV files found in", RESULTS_DIR)
        print("Run benchmark_suite.sh first!")
        return

    print(f"Found {len(csv_files)} benchmark result files:")
    for name, path in csv_files.items():
        print(f"  • {name}: {path}")
    print()

    print("Generating plots...")
    print()

    if 'solver_comparison' in csv_files:
        plot_solver_comparison(csv_files['solver_comparison'])

    if 'weak_scaling' in csv_files:
        plot_weak_scaling(csv_files['weak_scaling'])

    if 'strong_scaling' in csv_files:
        plot_strong_scaling(csv_files['strong_scaling'])

    if 'communication_comparison' in csv_files:
        plot_communication_comparison(csv_files['communication_comparison'])

    if 'problem_size_sensitivity' in csv_files:
        plot_problem_size_sensitivity(csv_files['problem_size_sensitivity'])

    print()
    generate_summary_report(csv_files)
    print()
    print("=" * 70)
    print(f"All plots saved to: {PLOTS_DIR}/")
    print("=" * 70)

if __name__ == "__main__":
    main()
