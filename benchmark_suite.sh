#!/bin/bash
################################################################################
# Benchmark Suite for Communication-Optimized CG Solvers
# Project: Subject 1 - Communication Hiding and Avoiding Techniques
################################################################################

set -e

EXECUTABLE="./TP_Project_1"
RESULTS_DIR="benchmark_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p "$RESULTS_DIR"

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "========================================================================"
echo "  CG Solver Benchmarking Suite"
echo "========================================================================"
echo ""

if [ ! -f "$EXECUTABLE" ]; then
    echo "Error: $EXECUTABLE not found. Compile with: make"
    exit 1
fi

################################################################################
# Test 1: Solver Comparison
################################################################################
test_solver_comparison() {
    local outfile="$RESULTS_DIR/solver_comparison_${TIMESTAMP}.csv"
    echo -e "${BLUE}Test 1: Solver Comparison${NC}"
    echo "solver_id,solver_name,np,grid_size,block_size,total_dofs,iterations,time_seconds,time_per_iter" > "$outfile"

    local NP=4
    local GRID_N=50
    local BSIZE=5
    local REPS=3

    get_solver_name() {
        case $1 in
            0) echo "Standard_CG" ;;
            1) echo "Improved_CG" ;;
            2) echo "Chronopoulos_Gear" ;;
            3) echo "Precond_Chronopoulos_Gear" ;;
            4) echo "Ghysels_Vanroose_Pipelined" ;;
        esac
    }

    for solver in 0 1 2; do
        solver_name=$(get_solver_name $solver)
        echo "  Solver $solver ($solver_name)..."
        output=$(mpirun -np $NP $EXECUTABLE -solver $solver -sz 200 -maxiter 100 -r $REPS 2>&1)
        time=$(echo "$output" | grep "Elapsed time:" | awk '{print $3}')
        iters=$(echo "$output" | grep -E "^[[:space:]]*[0-9]+/" | tail -1 | cut -d'/' -f1 | xargs)

        if [ ! -z "$time" ] && [ ! -z "$iters" ]; then
            time_per_iter=$(echo "scale=6; $time / $iters / $REPS" | bc)
            echo "$solver,$solver_name,$NP,diagonal,N/A,800,${iters},$time,$time_per_iter" >> "$outfile"
        fi
    done

    for solver in 3 4; do
        solver_name=$(get_solver_name $solver)
        echo "  Solver $solver ($solver_name)..."
        output=$(mpirun -np $NP $EXECUTABLE -block 1 -n $GRID_N -bsize $BSIZE -solver $solver -maxiter 100 -r $REPS 2>&1)
        time=$(echo "$output" | grep "Elapsed time:" | awk '{print $3}')
        iters=$(echo "$output" | grep -E "^[[:space:]]*[0-9]+/" | tail -1 | cut -d'/' -f1 | xargs)
        total_dofs=$((GRID_N * GRID_N))

        if [ ! -z "$time" ] && [ ! -z "$iters" ]; then
            time_per_iter=$(echo "scale=6; $time / $iters / $REPS" | bc)
            echo "$solver,$solver_name,$NP,$GRID_N,$BSIZE,$total_dofs,${iters},$time,$time_per_iter" >> "$outfile"
        fi
    done

    echo -e "${GREEN}  → $outfile${NC}"
    echo ""
}

################################################################################
# Test 2: Weak Scaling
################################################################################
test_weak_scaling() {
    local outfile="$RESULTS_DIR/weak_scaling_${TIMESTAMP}.csv"
    echo -e "${BLUE}Test 2: Weak Scaling${NC}"
    echo "solver_id,solver_name,np,grid_n,total_dofs,dofs_per_proc,iterations,time_seconds,efficiency" > "$outfile"

    local SOLVER=3
    local BSIZE=5
    local REPS=5

    get_grid_size() {
        case $1 in
            1) echo 50 ;;
            2) echo 71 ;;
            4) echo 100 ;;
            8) echo 141 ;;
            16) echo 200 ;;
        esac
    }

    local baseline_time=""

    for np in 1 2 4 8; do
        local grid_n=$(get_grid_size $np)
        echo "  $np procs: $grid_n × $grid_n grid..."

        output=$(mpirun -np $np $EXECUTABLE -block 1 -n $grid_n -bsize $BSIZE -solver $SOLVER -maxiter 100 -r $REPS 2>&1)
        time=$(echo "$output" | grep "Elapsed time:" | awk '{print $3}')
        iters=$(echo "$output" | grep -E "^[[:space:]]*[0-9]+/" | tail -1 | cut -d'/' -f1 | xargs)
        total_dofs=$((grid_n * grid_n))
        dofs_per_proc=$((total_dofs / np))

        if [ ! -z "$time" ] && [ ! -z "$iters" ]; then
            if [ -z "$baseline_time" ]; then
                baseline_time=$time
                efficiency=100.0
            else
                efficiency=$(echo "scale=2; 100 * $baseline_time / $time" | bc)
            fi

            echo "$SOLVER,Precond_Chronopoulos_Gear,$np,$grid_n,$total_dofs,$dofs_per_proc,$iters,$time,$efficiency" >> "$outfile"
        fi
    done

    echo -e "${GREEN}  → $outfile${NC}"
    echo ""
}

################################################################################
# Test 3: Strong Scaling
################################################################################
test_strong_scaling() {
    local outfile="$RESULTS_DIR/strong_scaling_${TIMESTAMP}.csv"
    echo -e "${BLUE}Test 3: Strong Scaling${NC}"
    echo "solver_id,solver_name,np,grid_n,total_dofs,dofs_per_proc,iterations,time_seconds,speedup,efficiency" > "$outfile"

    local SOLVER=3
    local GRID_N=100
    local BSIZE=5
    local REPS=5
    local total_dofs=$((GRID_N * GRID_N))

    local baseline_time=""

    for np in 1 2 4 8; do
        echo "  $np procs: $GRID_N × $GRID_N grid..."

        output=$(mpirun -np $np $EXECUTABLE -block 1 -n $GRID_N -bsize $BSIZE -solver $SOLVER -maxiter 100 -r $REPS 2>&1)
        time=$(echo "$output" | grep "Elapsed time:" | awk '{print $3}')
        iters=$(echo "$output" | grep -E "^[[:space:]]*[0-9]+/" | tail -1 | cut -d'/' -f1 | xargs)
        dofs_per_proc=$((total_dofs / np))

        if [ ! -z "$time" ] && [ ! -z "$iters" ]; then
            if [ -z "$baseline_time" ]; then
                baseline_time=$time
                speedup=1.0
                efficiency=100.0
            else
                speedup=$(echo "scale=3; $baseline_time / $time" | bc)
                efficiency=$(echo "scale=2; 100 * $speedup / $np" | bc)
            fi

            echo "$SOLVER,Precond_Chronopoulos_Gear,$np,$GRID_N,$total_dofs,$dofs_per_proc,$iters,$time,$speedup,$efficiency" >> "$outfile"
        fi
    done

    echo -e "${GREEN}  → $outfile${NC}"
    echo ""
}

################################################################################
# Test 4: Communication Overhead
################################################################################
test_communication_reduction() {
    local outfile="$RESULTS_DIR/communication_comparison_${TIMESTAMP}.csv"
    echo -e "${BLUE}Test 4: Communication Analysis${NC}"
    echo "solver_id,solver_name,np,allreduces_per_iter,iterations,total_allreduces,time_seconds,avg_iter_time_ms" > "$outfile"

    local NP=4
    local GRID_N=50
    local BSIZE=5
    local REPS=3

    get_allreduce_count() {
        case $1 in
            0) echo 2 ;;
            1) echo 2 ;;
            2) echo 1 ;;
            3) echo 1 ;;
            4) echo 0 ;;
        esac
    }

    get_solver_name2() {
        case $1 in
            0) echo "Standard_CG" ;;
            1) echo "Improved_CG" ;;
            2) echo "Chronopoulos_Gear" ;;
            3) echo "Precond_Chronopoulos_Gear" ;;
            4) echo "Pipelined_CG" ;;
        esac
    }

    for solver in 3 4; do
        solver_name=$(get_solver_name2 $solver)
        echo "  Solver $solver ($solver_name)..."
        output=$(mpirun -np $NP $EXECUTABLE -block 1 -n $GRID_N -bsize $BSIZE -solver $solver -maxiter 100 -r $REPS 2>&1)
        time=$(echo "$output" | grep "Elapsed time:" | awk '{print $3}')
        iters=$(echo "$output" | grep -E "^[[:space:]]*[0-9]+/" | tail -1 | cut -d'/' -f1 | xargs)

        if [ ! -z "$time" ] && [ ! -z "$iters" ]; then
            allreduces_per_iter=$(get_allreduce_count $solver)
            total_allreduces=$((iters * allreduces_per_iter))
            avg_iter_time=$(echo "scale=3; 1000 * $time / $iters / $REPS" | bc)

            echo "$solver,$solver_name,$NP,$allreduces_per_iter,$iters,$total_allreduces,$time,$avg_iter_time" >> "$outfile"
        fi
    done

    echo -e "${GREEN}  → $outfile${NC}"
    echo ""
}

################################################################################
# Test 5: Scalability Analysis
################################################################################
test_problem_size_sensitivity() {
    local outfile="$RESULTS_DIR/problem_size_sensitivity_${TIMESTAMP}.csv"
    echo -e "${BLUE}Test 5: Problem Size Sensitivity${NC}"
    echo "grid_n,total_dofs,np,solver_id,iterations,time_seconds,time_per_dof_ms" > "$outfile"

    local NP=4
    local SOLVER=3
    local BSIZE=5
    local REPS=3

    for grid_n in 30 50 70 100 150; do
        echo "  Grid: $grid_n × $grid_n..."

        output=$(mpirun -np $NP $EXECUTABLE -block 1 -n $grid_n -bsize $BSIZE -solver $SOLVER -maxiter 150 -r $REPS 2>&1)
        time=$(echo "$output" | grep "Elapsed time:" | awk '{print $3}')
        iters=$(echo "$output" | grep -E "^[[:space:]]*[0-9]+/" | tail -1 | cut -d'/' -f1 | xargs)
        total_dofs=$((grid_n * grid_n))

        if [ ! -z "$time" ] && [ ! -z "$iters" ]; then
            time_per_dof=$(echo "scale=6; 1000 * $time / $total_dofs / $REPS" | bc)
            echo "$grid_n,$total_dofs,$NP,$SOLVER,$iters,$time,$time_per_dof" >> "$outfile"
        fi
    done

    echo -e "${GREEN}  → $outfile${NC}"
    echo ""
}

################################################################################
# Main
################################################################################

echo -e "${YELLOW}Running comprehensive benchmarks...${NC}"
echo ""

test_solver_comparison
test_weak_scaling
test_strong_scaling
test_communication_reduction
test_problem_size_sensitivity

echo "========================================================================"
echo "  Benchmarking Complete"
echo "========================================================================"
echo ""
echo "Results: $RESULTS_DIR/"
ls -lh "$RESULTS_DIR"/*${TIMESTAMP}.csv 2>/dev/null
echo ""
echo "Next: Analyze with analyze_benchmarks.py"
echo "========================================================================"
