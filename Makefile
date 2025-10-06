# Makefile for TP_Project_1
# Usage: make, make clean, make run

CXX = mpic++
CXXFLAGS = -std=c++11 -O3 -Wall -Wextra
TARGET = TP_Project_1
SOURCE = TP_Project_1.cpp

# Try to find Eigen automatically
EIGEN_PATHS = /usr/local/include/eigen3 /usr/include/eigen3 /opt/homebrew/include/eigen3
EIGEN_PATH = $(firstword $(foreach path,$(EIGEN_PATHS),$(wildcard $(path))))

ifneq ($(EIGEN_PATH),)
    CXXFLAGS += -I$(EIGEN_PATH)
endif

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SOURCE)

clean:
	rm -f $(TARGET)

# Quick test run
run: $(TARGET)
	mpirun -np 4 ./$(TARGET) -solver 2 -sz 100

# Test all basic solvers
test: $(TARGET)
	@echo "Testing Standard CG..."
	@mpirun -np 4 ./$(TARGET) -solver 0 -sz 50 -maxiter 50
	@echo "\nTesting Chronopoulos-Gear CG..."
	@mpirun -np 4 ./$(TARGET) -solver 2 -sz 50 -maxiter 50

# Test block solvers
test-block: $(TARGET)
	@echo "Testing Preconditioned Chronopoulos-Gear..."
	@mpirun -np 4 ./$(TARGET) -block 1 -n 20 -bsize 5 -solver 3 -maxiter 50
	@echo "\nTesting Ghysels-Vanroose Pipelined CG..."
	@mpirun -np 4 ./$(TARGET) -block 1 -n 20 -bsize 5 -solver 4 -maxiter 50

help:
	@./$(TARGET) -help

.PHONY: all clean run test test-block help
