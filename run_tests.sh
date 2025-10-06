#!/bin/bash
# Quick test script for all solvers

echo "========================================="
echo "Testing All CG Solvers"
echo "========================================="
echo ""

echo "1. Standard CG (diagonal matrix)"
mpirun -np 4 ./TP_Project_1 -solver 0 -sz 50 -maxiter 50
echo ""

echo "2. Improved CG (diagonal matrix)"
mpirun -np 4 ./TP_Project_1 -solver 1 -sz 50 -maxiter 50
echo ""

echo "3. Chronopoulos-Gear CG (diagonal matrix)"
mpirun -np 4 ./TP_Project_1 -solver 2 -sz 50 -maxiter 50
echo ""

echo "4. Preconditioned Chronopoulos-Gear (block diagonal)"
mpirun -np 4 ./TP_Project_1 -block 1 -n 20 -bsize 5 -solver 3 -maxiter 100
echo ""

echo "5. Ghysels-Vanroose Pipelined CG (block diagonal)"
mpirun -np 4 ./TP_Project_1 -block 1 -n 20 -bsize 5 -solver 4 -maxiter 100
echo ""

echo "All tests completed!"
