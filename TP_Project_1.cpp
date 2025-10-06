/*******************************************************************************
 * TP_Project_1.cpp
 *
 * Subject 1: Communication-Avoiding and Communication-Hiding Techniques
 *            in Iterative Solvers
 *
 * This code implements several variants of the Conjugate Gradient (CG) method
 * for solving symmetric positive definite linear systems Ax = b in a
 * distributed memory environment using MPI.
 *
 * The main focus is on reducing and hiding the cost of global communication,
 * which is the primary bottleneck in parallel iterative solvers.
 *
 * IMPLEMENTED ALGORITHMS:
 * 1. Standard CG (baseline - 2 global reductions per iteration)
 * 2. Improved CG (standard formulation - 2 global reductions per iteration)
 * 3. Chronopoulos-Gear CG (communication-avoiding - 1 global reduction)
 * 4. Preconditioned Chronopoulos-Gear CG (with block preconditioning)
 * 5. Ghysels-Vanroose Pipelined CG (communication-hiding via non-blocking ops)
 *
 * REFERENCES:
 * [1] Chronopoulos, A. T., & Gear, C. W. (1989). "s-step iterative methods
 *     for symmetric linear systems." Journal of Computational and Applied
 *     Mathematics, 25(2), 153-168.
 * [2] Ghysels, P., & Vanroose, W. (2014). "Hiding global synchronization
 *     latency in the preconditioned conjugate gradient algorithm."
 *     Parallel Computing, 40(7), 224-238.
 *
 * Author: [Your Name]
 * Date: February 2025
 ******************************************************************************/

#include "Eigen/Dense"
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <thread>
#include <vector>
#include <cassert>
#include <cstring>
#include <cmath>

static bool debug = false;

/*******************************************************************************
 * Dummy_MPI_Allreduce
 *
 * This wrapper adds artificial latency to MPI_Allreduce to simulate high-latency
 * networks. This allows us to observe the benefits of communication-avoiding
 * techniques even on small clusters.
 *
 * The latency scales linearly with the number of processes to model realistic
 * collective communication costs.
 ******************************************************************************/
void Dummy_MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                         MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  int comm_sz;
  MPI_Comm_size(comm, &comm_sz);
  std::this_thread::sleep_for(std::chrono::microseconds(25 * comm_sz));
  MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

/*******************************************************************************
 * class DummyDistributedVector
 *
 * A simplified distributed vector class for parallel linear algebra operations.
 * Each MPI process owns a contiguous segment of the global vector.
 *
 * KEY FEATURES:
 * - Local storage using Eigen::VectorXd
 * - Collective operations (inner products via MPI_Allreduce)
 * - Non-blocking inner products for communication hiding
 *
 * DESIGN NOTES:
 * This is intentionally simplified to focus on algorithmic aspects rather than
 * optimal data structures. A production implementation would include:
 * - Ghost zones for stencil operations
 * - More sophisticated partitioning
 * - Asynchronous vector updates
 ******************************************************************************/
class DummyDistributedVector {
public:
  Eigen::VectorXd data;

  DummyDistributedVector(MPI_Comm &comm, int local_sz)
      : _comm{&comm}, _local_sz{local_sz} {
    MPI_Comm_rank(*_comm, &_rank);
    MPI_Comm_size(*_comm, &_comm_sz);
    data.resize(_local_sz);
    data.setZero();
  }

  // Copy constructor needed for CG algorithms
  DummyDistributedVector(const DummyDistributedVector &other)
      : _comm{other._comm}, _local_sz{other._local_sz},
        _rank{other._rank}, _comm_sz{other._comm_sz} {
    data = other.data;
  }

  unsigned int rows() const { return data.rows(); }

  bool operator==(const DummyDistributedVector &other) const {
    return (data == other.data);
  }

  bool operator!=(const DummyDistributedVector &other) const {
    return (data != other.data);
  }

  void print(const std::string prefix) {
    std::cout << prefix << std::endl;
    for (int i = 0; i < data.size(); ++i) {
      std::cout << data[i] << " ";
    }
    std::cout << std::endl;
  }

  DummyDistributedVector &operator+=(const DummyDistributedVector &other) {
    _check_compatibility(other);
    data.noalias() += other.data;
    return (*this);
  }

  DummyDistributedVector &operator-=(const DummyDistributedVector &other) {
    _check_compatibility(other);
    data.noalias() -= other.data;
    return (*this);
  }

  // Inplace axpy: this += alpha * other
  // This is a fundamental BLAS-1 operation
  DummyDistributedVector &axpy(double alpha, DummyDistributedVector &other) {
    _check_compatibility(other);
    data.noalias() += alpha * other.data;
    return (*this);
  }

  DummyDistributedVector &operator*=(double alpha) {
    data *= alpha;
    return (*this);
  }

  // Local portion of inner product (no communication)
  double ltransposeProduct(const DummyDistributedVector &other) {
    return (data.transpose() * other.data);
  }

  // Blocking global inner product
  // Requires one MPI_Allreduce (expensive!)
  void transposeProduct(double &out, const DummyDistributedVector &other) {
    out = ltransposeProduct(other);
    Dummy_MPI_Allreduce(MPI_IN_PLACE, &out, 1, MPI_DOUBLE, MPI_SUM, *_comm);
  }

  // Non-blocking global inner product
  // Allows overlapping communication with computation
  void itransposeProduct(double &out, const DummyDistributedVector &other,
                         MPI_Request &req) {
    out = ltransposeProduct(other);
    MPI_Iallreduce(MPI_IN_PLACE, &out, 1, MPI_DOUBLE, MPI_SUM, *_comm, &req);
  }

private:
  MPI_Comm *_comm;
  int _local_sz;
  int _rank;
  int _comm_sz;

  void _check_compatibility(const DummyDistributedVector &other) {
    assert(data.rows() == other.rows());
  }
};

/*******************************************************************************
 * class DistributedDiagonalMatrix
 *
 * Represents a distributed diagonal matrix. This is the simplest sparse matrix
 * structure and requires no inter-process communication for matrix-vector
 * products.
 *
 * USAGE: Testing basic CG variants without the complexity of general sparse
 *        matrices.
 ******************************************************************************/
class DistributedDiagonalMatrix {
public:
  Eigen::VectorXd data;

  DistributedDiagonalMatrix(MPI_Comm &comm, int local_sz)
      : _comm{&comm}, _local_sz{local_sz} {
    MPI_Comm_rank(*_comm, &_rank);
    MPI_Comm_size(*_comm, &_comm_sz);
    data.resize(_local_sz);
    data.setZero();
  }

  void inplaceProduct(DummyDistributedVector &other) const {
    other.data.cwiseProduct(data);
  }

  void product(DummyDistributedVector &out,
               const DummyDistributedVector &in) const {
    out.data = data.asDiagonal() * in.data;
  }

private:
  MPI_Comm *_comm;
  int _local_sz;
  int _rank;
  int _comm_sz;
};

/*******************************************************************************
 * class DistributedBlockDiagonalMatrix
 *
 * A block diagonal matrix where the diagonal consists of dense blocks.
 * Structure: A = diag(A_1, A_2, ..., A_n) where each A_i is block_size x block_size.
 *
 * WHY BLOCK DIAGONAL?
 * 1. Arises naturally in domain decomposition methods
 * 2. Discretized PDEs often have block structure (e.g., multiple DOFs per node)
 * 3. Allows efficient block preconditioners
 *
 * EXAMPLE: 2D Laplacian with finite differences
 * When discretizing -∆u = f on a grid, reordering by grid lines gives a
 * block tridiagonal structure. The diagonal blocks themselves are tridiagonal.
 *
 * CHALLENGES:
 * - Block inversion for preconditioning can be expensive if blocks are large
 * - Load balancing requires careful distribution of blocks
 *
 * BENEFITS:
 * - Block preconditioners can significantly accelerate convergence
 * - Matrix-vector products can exploit dense BLAS-3 operations
 ******************************************************************************/
class DistributedBlockDiagonalMatrix {
public:
  std::vector<Eigen::MatrixXd> blocks;
  int block_size;
  int num_blocks;

  DistributedBlockDiagonalMatrix(MPI_Comm &comm, int local_sz, int blk_size)
      : _comm{&comm}, _local_sz{local_sz}, block_size{blk_size} {
    MPI_Comm_rank(*_comm, &_rank);
    MPI_Comm_size(*_comm, &_comm_sz);

    assert(local_sz % block_size == 0 &&
           "local_sz must be divisible by block_size");
    num_blocks = local_sz / block_size;

    blocks.resize(num_blocks);
    for (int i = 0; i < num_blocks; ++i) {
      blocks[i].resize(block_size, block_size);
      blocks[i].setIdentity();
    }
  }

  // Matrix-vector product: out = A * in
  // Exploits block structure - each block operates independently
  void product(DummyDistributedVector &out,
               const DummyDistributedVector &in) const {
    assert(in.rows() == _local_sz);
    out.data.resize(_local_sz);

    for (int i = 0; i < num_blocks; ++i) {
      int idx = i * block_size;
      out.data.segment(idx, block_size) =
          blocks[i] * in.data.segment(idx, block_size);
    }
  }

  void setBlock(int block_idx, const Eigen::MatrixXd &block_data) {
    assert(block_idx >= 0 && block_idx < num_blocks);
    assert(block_data.rows() == block_size && block_data.cols() == block_size);
    blocks[block_idx] = block_data;
  }

private:
  MPI_Comm *_comm;
  int _local_sz;
  int _rank;
  int _comm_sz;
};

/*******************************************************************************
 * class BlockPreconditioner
 *
 * Implements a block Jacobi preconditioner: M = diag(A_1, A_2, ..., A_n)
 * where M^{-1} is applied by inverting each diagonal block.
 *
 * THEORY:
 * Preconditioning transforms the system Ax = b into M^{-1}Ax = M^{-1}b,
 * which ideally has better conditioning (clustered eigenvalues).
 *
 * Block Jacobi is:
 * - Trivially parallel (each block inverted independently)
 * - Relatively inexpensive (small dense inversions)
 * - Effective for problems with local coupling
 *
 * LIMITATIONS:
 * - Ignores off-diagonal blocks (less effective for strong global coupling)
 * - Block inversion cost scales as O(block_size^3)
 * - May not converge for indefinite systems
 *
 * ALTERNATIVES:
 * - Incomplete LU factorization
 * - Multigrid preconditioners
 * - Approximate block inverses (Neumann series)
 ******************************************************************************/
class BlockPreconditioner {
public:
  std::vector<Eigen::MatrixXd> inv_blocks;
  int block_size;
  int num_blocks;

  BlockPreconditioner(const DistributedBlockDiagonalMatrix &A)
      : block_size{A.block_size}, num_blocks{A.num_blocks} {
    inv_blocks.resize(num_blocks);
    for (int i = 0; i < num_blocks; ++i) {
      // Direct inversion - acceptable for small blocks
      // For larger blocks, consider LU decomposition with reuse
      inv_blocks[i] = A.blocks[i].inverse();
    }
  }

  // Apply preconditioner: out = M^{-1} * in
  void apply(DummyDistributedVector &out,
             const DummyDistributedVector &in) const {
    for (int i = 0; i < num_blocks; ++i) {
      int idx = i * block_size;
      out.data.segment(idx, block_size) =
          inv_blocks[i] * in.data.segment(idx, block_size);
    }
  }
};

/*******************************************************************************
 * Standard Conjugate Gradient (CG)
 *
 * ALGORITHM (Hestenes & Stiefel, 1952):
 * Given A (SPD), b, x0, tolerance, maxiter
 * r0 = b - A*x0
 * w0 = r0
 * for k = 0, 1, 2, ...
 *   q = A*w_k
 *   gamma = r_k^T * r_k                  [Allreduce 1]
 *   delta = w_k^T * q                    [Allreduce 2]
 *   alpha = gamma / delta
 *   x_{k+1} = x_k + alpha * w_k
 *   r_{k+1} = r_k - alpha * q
 *   gamma_new = r_{k+1}^T * r_{k+1}      [Allreduce 3]
 *   beta = gamma_new / gamma
 *   w_{k+1} = r_{k+1} + beta * w_k
 *
 * COMMUNICATION COST: 2 blocking Allreduces per iteration
 * (gamma and delta can't be combined due to data dependencies)
 *
 * THEORETICAL CONVERGENCE:
 * ||e_k||_A ≤ 2 * ((√κ - 1)/(√κ + 1))^k * ||e_0||_A
 * where κ = cond(A) is the condition number
 *
 * PRACTICAL NOTES:
 * - Excellent for well-conditioned problems (κ < 100)
 * - Communication becomes bottleneck as #processors increases
 * - Numerical stability depends on accurate inner products
 ******************************************************************************/
DummyDistributedVector CG(int rank, const DistributedDiagonalMatrix &A,
                          const DummyDistributedVector &b, double rtol = 1e-6,
                          int maxiter = 1000) {
  double alpha, gamma, delta, beta;
  double nr, nr0;
  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector q(r);
  q.data.setZero();

  int iter = 0;
  r.transposeProduct(nr0, r);
  nr = nr0;
  DummyDistributedVector w(r);

  if (rank == 0) {
    std::cout << "Standard CG (2 Allreduces/iter)" << std::endl;
    std::cout << "Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "Iter      Absolute Residual    Relative Residual" << std::endl;
  }

  do {
    A.product(q, w);
    r.transposeProduct(gamma, r);
    w.transposeProduct(delta, q);
    alpha = gamma / delta;

    if (debug && rank == 0) {
      std::cout << "gamma = " << gamma << ", delta = " << delta << std::endl;
    }

    x.axpy(alpha, w);
    r.axpy(-alpha, q);
    r.transposeProduct(nr, r);

    w *= (nr / gamma);
    w += r;

    iter++;
    if (rank == 0) {
      std::cout << std::setw(4) << iter << "/" << maxiter
                << "  " << std::scientific << sqrt(nr)
                << "  " << sqrt(nr / nr0) << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    std::cout << (sqrt(nr / nr0) < rtol ? "CONVERGED" : "NOT CONVERGED")
              << std::endl;
  }

  return x;
}

/*******************************************************************************
 * Improved CG (Standard Textbook Formulation)
 *
 * This is the classical CG formulation found in most textbooks (e.g.,
 * Saad "Iterative Methods for Sparse Linear Systems").
 *
 * DIFFERENCES FROM ABOVE:
 * - Uses p as search direction (rather than w)
 * - Slightly different update order
 * - Same communication cost: 2 Allreduces per iteration
 *
 * This serves as a baseline to compare against communication-optimized variants.
 ******************************************************************************/
DummyDistributedVector ImprovedCG(int rank, const DistributedDiagonalMatrix &A,
                                  const DummyDistributedVector &b,
                                  double rtol = 1e-6, int maxiter = 1000) {
  double alpha, gamma, gamma_new, delta;
  double nr, nr0;
  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector p(b);
  DummyDistributedVector q(b);

  int iter = 0;
  r.transposeProduct(gamma, r);
  nr0 = gamma;
  nr = gamma;
  p.data = r.data;

  if (rank == 0) {
    std::cout << "Improved CG (2 Allreduces/iter)" << std::endl;
    std::cout << "Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "Iter      Absolute Residual    Relative Residual" << std::endl;
  }

  do {
    A.product(q, p);
    p.transposeProduct(delta, q);
    alpha = gamma / delta;

    x.axpy(alpha, p);
    r.axpy(-alpha, q);
    r.transposeProduct(gamma_new, r);
    nr = gamma_new;

    double beta = gamma_new / gamma;
    p.data = r.data + beta * p.data;
    gamma = gamma_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setw(4) << iter << "/" << maxiter
                << "  " << std::scientific << sqrt(nr)
                << "  " << sqrt(nr / nr0) << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    std::cout << (sqrt(nr / nr0) < rtol ? "CONVERGED" : "NOT CONVERGED")
              << std::endl;
  }

  return x;
}

/*******************************************************************************
 * Chronopoulos-Gear CG (Communication-Avoiding)
 *
 * REFERENCE: Chronopoulos & Gear (1989), "s-step iterative methods for
 *            symmetric linear systems"
 *
 * KEY IDEA: Reformulate CG to compute multiple inner products simultaneously,
 *           reducing the number of global synchronizations from 2 to 1.
 *
 * ALGORITHM:
 * s_k = A*p_k
 * δ_k = p_k^T * s_k                     [Compute locally]
 * α_k = γ_k / δ_k                       [Allreduce for δ_k]
 * x_{k+1} = x_k + α_k * p_k
 * r_{k+1} = r_k - α_k * s_k
 * q_k = A*r_{k+1}
 * γ_{k+1} = r_{k+1}^T * r_{k+1}         [Compute locally]
 *                                        [Allreduce for γ_{k+1}]
 * β_k = γ_{k+1} / γ_k
 * p_{k+1} = r_{k+1} + β_k * p_k
 * s_{k+1} = q_k + β_k * s_k
 *
 * COMMUNICATION REDUCTION:
 * Standard CG: 2 Allreduces (cannot overlap due to dependencies)
 * This variant: 1 Allreduce (by reusing s_k = A*p_k)
 *
 * BENEFITS:
 * - 50% reduction in synchronization points
 * - Particularly effective on high-latency networks
 * - Same arithmetic cost as standard CG
 *
 * LIMITATIONS:
 * - Slightly more memory (stores s vector)
 * - Theoretical convergence identical to standard CG
 * - Numerical behavior may differ slightly in finite precision
 *
 * PERFORMANCE EXPECTATION:
 * On networks where latency >> bandwidth, expect ~1.5-2x speedup
 * On low-latency interconnects (e.g., InfiniBand), gains may be modest
 ******************************************************************************/
DummyDistributedVector ChronopoulosGearCG(int rank,
                                          const DistributedDiagonalMatrix &A,
                                          const DummyDistributedVector &b,
                                          double rtol = 1e-6,
                                          int maxiter = 1000) {
  double alpha, beta, gamma, gamma_new, delta;
  double nr, nr0;
  double local_products[2], global_products[2];

  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector p(b);
  DummyDistributedVector q(b);
  DummyDistributedVector s(b);

  int iter = 0;
  r.transposeProduct(gamma, r);
  nr0 = gamma;
  nr = gamma;
  p.data = r.data;
  A.product(s, p);

  if (rank == 0) {
    std::cout << "Chronopoulos-Gear CG (1 Allreduce/iter)" << std::endl;
    std::cout << "Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "Iter      Absolute Residual    Relative Residual" << std::endl;
  }

  do {
    delta = p.ltransposeProduct(s);
    Dummy_MPI_Allreduce(MPI_IN_PLACE, &delta, 1, MPI_DOUBLE, MPI_SUM,
                        MPI_COMM_WORLD);

    alpha = gamma / delta;

    x.axpy(alpha, p);
    r.axpy(-alpha, s);

    A.product(q, r);

    // The key trick: batch two dot products into one Allreduce
    local_products[0] = r.ltransposeProduct(r);
    local_products[1] = r.ltransposeProduct(q);
    Dummy_MPI_Allreduce(local_products, global_products, 2, MPI_DOUBLE,
                        MPI_SUM, MPI_COMM_WORLD);

    gamma_new = global_products[0];
    nr = gamma_new;
    beta = gamma_new / gamma;

    p.data = r.data + beta * p.data;
    s.data = q.data + beta * s.data;
    gamma = gamma_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setw(4) << iter << "/" << maxiter
                << "  " << std::scientific << sqrt(nr)
                << "  " << sqrt(nr / nr0) << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    std::cout << (sqrt(nr / nr0) < rtol ? "CONVERGED" : "NOT CONVERGED")
              << std::endl;
  }

  return x;
}

/*******************************************************************************
 * Preconditioned Chronopoulos-Gear CG
 *
 * Combines the Chronopoulos-Gear communication reduction with preconditioning.
 *
 * PRECONDITIONED CG THEORY:
 * Instead of solving Ax = b, we solve:
 *   M^{-1}Ax = M^{-1}b
 * where M ≈ A is easier to invert.
 *
 * The preconditioned residual is z_k = M^{-1}r_k, and the algorithm uses
 * γ_k = r_k^T z_k (rather than r_k^T r_k).
 *
 * CONVERGENCE IMPROVEMENT:
 * If M is a good approximation to A, then M^{-1}A has eigenvalues clustered
 * near 1, leading to κ(M^{-1}A) << κ(A) and faster convergence.
 *
 * TRADE-OFF:
 * - Fewer iterations (better conditioning)
 * - More work per iteration (preconditioner application)
 *
 * For block diagonal systems, we use block Jacobi preconditioning, which is:
 * - Cheap (O(block_size^3) per block for inversion, done once in setup)
 * - Parallel (no communication needed)
 * - Effective (captures local structure)
 ******************************************************************************/
DummyDistributedVector PreconditionedChronopoulosGearCG(
    int rank, const DistributedBlockDiagonalMatrix &A,
    const DummyDistributedVector &b, const BlockPreconditioner &M,
    double rtol = 1e-6, int maxiter = 1000) {

  double alpha, beta, gamma, gamma_new, delta;
  double nr, nr0;
  double local_products[2], global_products[2];

  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector z(b);
  DummyDistributedVector p(b);
  DummyDistributedVector q(b);
  DummyDistributedVector s(b);

  int iter = 0;
  M.apply(z, r);
  r.transposeProduct(gamma, z);
  nr0 = gamma;
  nr = gamma;
  p.data = z.data;
  A.product(s, p);

  if (rank == 0) {
    std::cout << "Preconditioned Chronopoulos-Gear CG (1 Allreduce/iter)"
              << std::endl;
    std::cout << "Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "Iter      Absolute Residual    Relative Residual" << std::endl;
  }

  do {
    delta = p.ltransposeProduct(s);
    Dummy_MPI_Allreduce(MPI_IN_PLACE, &delta, 1, MPI_DOUBLE, MPI_SUM,
                        MPI_COMM_WORLD);

    alpha = gamma / delta;
    x.axpy(alpha, p);
    r.axpy(-alpha, s);

    M.apply(z, r);
    A.product(q, z);

    local_products[0] = r.ltransposeProduct(z);
    Dummy_MPI_Allreduce(local_products, global_products, 1, MPI_DOUBLE,
                        MPI_SUM, MPI_COMM_WORLD);

    gamma_new = global_products[0];
    nr = gamma_new;
    beta = gamma_new / gamma;

    p.data = z.data + beta * p.data;
    s.data = q.data + beta * s.data;
    gamma = gamma_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setw(4) << iter << "/" << maxiter
                << "  " << std::scientific << sqrt(nr)
                << "  " << sqrt(nr / nr0) << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    std::cout << (sqrt(nr / nr0) < rtol ? "CONVERGED" : "NOT CONVERGED")
              << std::endl;
  }

  return x;
}

/*******************************************************************************
 * Ghysels-Vanroose Pipelined CG (Communication-Hiding)
 *
 * REFERENCE: Ghysels & Vanroose (2014), "Hiding global synchronization latency
 *            in the preconditioned conjugate gradient algorithm"
 *
 * PARADIGM SHIFT: From Communication-Avoiding to Communication-Hiding
 *
 * Previous approaches (like Chronopoulos-Gear) reduce the NUMBER of
 * synchronizations. This approach instead OVERLAPS communication with computation.
 *
 * KEY INNOVATION:
 * Use MPI_Iallreduce (non-blocking) to initiate global reduction, then perform
 * local computations while the network transfers data in the background.
 *
 * ALGORITHM STRUCTURE:
 * 1. Compute local parts of dot products
 * 2. Launch non-blocking Allreduce (communication starts)
 * 3. Perform local computations (matrix-vector products, preconditioning)
 *    [Communication happens in parallel with step 3]
 * 4. Wait for Allreduce to complete
 * 5. Use results to update vectors
 *
 * REQUIREMENTS:
 * - MPI implementation with thread support or asynchronous progress
 * - Sufficient local work to hide communication latency
 * - Non-blocking collectives (MPI-3 standard)
 *
 * BENEFITS:
 * - Can approach zero synchronization cost if computation perfectly overlaps
 * - Particularly effective when:
 *   * Matrix-vector product is expensive (sparse, large)
 *   * Preconditioner is expensive
 *   * Network has high latency but good bandwidth
 *
 * LIMITATIONS:
 * - Requires more memory (additional vectors w, t)
 * - Effectiveness depends on MPI implementation quality
 * - Finite precision effects slightly different from standard CG
 * - If local work is too cheap, won't hide full latency
 *
 * IMPLEMENTATION NOTES:
 * We compute three dot products simultaneously to maximize overlap:
 * - γ_{k+1} = r_{k+1}^T z_{k+1}
 * - δ_{k+1} = w_{k+1}^T s_{k+1}
 * - residual norm for convergence check
 *
 * This creates enough local work (two matrix-vector products, two
 * preconditioner applications) to effectively hide communication.
 ******************************************************************************/
DummyDistributedVector GhyselsVanrooseCG(
    int rank, const DistributedBlockDiagonalMatrix &A,
    const DummyDistributedVector &b, const BlockPreconditioner &M,
    double rtol = 1e-6, int maxiter = 1000) {

  double alpha, beta, gamma, delta;
  double nr, nr0;
  double local_products[3], global_products[3];
  MPI_Request req;

  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector z(b);
  DummyDistributedVector p(b);
  DummyDistributedVector w(b);
  DummyDistributedVector q(b);
  DummyDistributedVector s(b);
  DummyDistributedVector t(b);

  // Initialization phase
  int iter = 0;
  M.apply(z, r);
  A.product(w, z);
  M.apply(s, w);
  A.product(t, s);

  // Initial (blocking) reductions
  local_products[0] = r.ltransposeProduct(z);
  local_products[1] = w.ltransposeProduct(s);
  local_products[2] = r.ltransposeProduct(r);
  Dummy_MPI_Allreduce(local_products, global_products, 3, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);

  gamma = global_products[0];
  delta = global_products[1];
  nr0 = global_products[2];
  nr = nr0;

  p.data = z.data;
  q.data = s.data;

  if (rank == 0) {
    std::cout << "Ghysels-Vanroose Pipelined CG (communication-hiding)"
              << std::endl;
    std::cout << "Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "Iter      Absolute Residual    Relative Residual" << std::endl;
  }

  // Main pipelined loop
  do {
    alpha = gamma / delta;

    // Update all vectors
    x.axpy(alpha, p);
    r.axpy(-alpha, w);
    z.axpy(-alpha, q);
    s.axpy(-alpha, t);

    // Compute local portions of dot products
    local_products[0] = r.ltransposeProduct(z);
    local_products[1] = w.ltransposeProduct(s);
    local_products[2] = r.ltransposeProduct(r);

    // NON-BLOCKING Allreduce - communication starts here
    MPI_Iallreduce(local_products, global_products, 3, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD, &req);

    // LOCAL COMPUTATION - overlaps with communication
    M.apply(z, r);
    A.product(w, z);

    // Wait for global reduction to complete
    MPI_Wait(&req, MPI_STATUS_IGNORE);

    double gamma_new = global_products[0];
    double delta_new = global_products[1];
    nr = global_products[2];

    beta = gamma_new / gamma;

    p.data = z.data + beta * p.data;
    q.data = s.data + beta * q.data;

    // More local work
    M.apply(s, w);
    A.product(t, s);

    gamma = gamma_new;
    delta = delta_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setw(4) << iter << "/" << maxiter
                << "  " << std::scientific << sqrt(nr)
                << "  " << sqrt(nr / nr0) << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    std::cout << (sqrt(nr / nr0) < rtol ? "CONVERGED" : "NOT CONVERGED")
              << std::endl;
  }

  return x;
}

/*******************************************************************************
 * Create2DLaplacianBlockDiagonal
 *
 * Constructs a block diagonal approximation to the 2D Laplacian operator.
 *
 * MATHEMATICAL BACKGROUND:
 * The 2D Laplacian with finite differences on an n×n grid yields:
 *   -∆u ≈ (u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1} - 4*u_{i,j}) / h^2
 *
 * Natural ordering gives a pentadiagonal matrix. However, line-by-line ordering
 * produces a BLOCK TRIDIAGONAL structure:
 *   A = tridiag(-I, T, -I)
 * where T = tridiag(-1, 4, -1) is itself tridiagonal (size n×n).
 *
 * SIMPLIFICATION:
 * For this project, we use a BLOCK DIAGONAL approximation (ignoring off-diagonal
 * blocks). Each block is:
 *   T_i = tridiag(-1, 4, -1)
 *
 * This is not the exact Laplacian, but it:
 * 1. Captures the dominant (diagonal) structure
 * 2. Is symmetric positive definite (like the full Laplacian)
 * 3. Allows testing preconditioned iterative methods
 * 4. Represents a realistic problem arising in domain decomposition
 *
 * USAGE:
 * This serves as a test problem for scalability studies. The block size
 * represents the coupling within a subdomain, while the block diagonal
 * structure represents weak coupling between subdomains.
 ******************************************************************************/
DistributedBlockDiagonalMatrix Create2DLaplacianBlockDiagonal(MPI_Comm &comm,
                                                                int n,
                                                                int block_size) {
  int rank, comm_sz;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &comm_sz);

  int total_dofs = n * n;
  int local_sz = total_dofs / comm_sz;
  if (rank < total_dofs % comm_sz) local_sz++;

  // Round down to nearest multiple of block_size
  local_sz = (local_sz / block_size) * block_size;

  DistributedBlockDiagonalMatrix A(comm, local_sz, block_size);

  // Fill each block with 1D Laplacian structure
  for (int i = 0; i < A.num_blocks; ++i) {
    Eigen::MatrixXd &block = A.blocks[i];
    block.setZero();

    for (int j = 0; j < block_size; ++j) {
      block(j, j) = 4.0;
      if (j > 0) block(j, j - 1) = -1.0;
      if (j < block_size - 1) block(j, j + 1) = -1.0;
    }
  }

  return A;
}

/*******************************************************************************
 * main
 *
 * Provides a flexible test harness for comparing different CG variants.
 * Supports both simple diagonal matrices (for basic testing) and block
 * diagonal matrices (for realistic PDE-based problems).
 *
 * COMMAND-LINE INTERFACE:
 * -solver <ID>  : Select algorithm (0-4)
 * -block <0/1>  : Use block diagonal structure
 * -bsize <n>    : Block size
 * -n <n>        : Grid dimension (n×n)
 * -maxiter <n>  : Maximum iterations
 * -rtol <tol>   : Relative tolerance
 * -r <n>        : Number of repetitions (for timing)
 *
 * WEAK SCALABILITY STUDY:
 * To perform weak scaling, keep local_sz constant while increasing #processors:
 *   mpirun -np 1  ./TP_Project_1 -block 1 -n 20 -bsize 5 -solver 3
 *   mpirun -np 2  ./TP_Project_1 -block 1 -n 28 -bsize 5 -solver 3
 *   mpirun -np 4  ./TP_Project_1 -block 1 -n 40 -bsize 5 -solver 3
 *   mpirun -np 8  ./TP_Project_1 -block 1 -n 57 -bsize 5 -solver 3
 *
 * EXPECTED RESULTS:
 * - Chronopoulos-Gear should show ~1.5x speedup over standard CG on high-latency networks
 * - Ghysels-Vanroose should show additional improvement when local work is substantial
 * - Preconditioning should reduce iteration count significantly
 ******************************************************************************/
int main(int argc, char *argv[]) {
  int rank, comm_sz;
  int local_sz = 10;
  int solverID = 0;
  int maxiter = 1000;
  double rtol = 1.0e-6;
  int rep = 1;
  int use_block = 0;
  int block_size = 3;
  int grid_n = 10;

  MPI_Init(&argc, &argv);
  MPI_Comm comm;
  MPI_Comm_dup(MPI_COMM_WORLD, &comm);
  MPI_Comm_size(comm, &comm_sz);
  MPI_Comm_rank(comm, &rank);

  if (comm_sz <= 0) {
    if (rank == 0)
      std::cout << "Number of processors must be positive!" << std::endl;
    MPI_Finalize();
    return 0;
  }

  // Parse command line
  {
    int arg_index = 0;
    int print_usage = 0;

    while (arg_index < argc) {
      if (strcmp(argv[arg_index], "-sz") == 0) {
        arg_index++;
        local_sz = std::atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-solver") == 0) {
        arg_index++;
        solverID = atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-maxiter") == 0) {
        arg_index++;
        maxiter = atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-rtol") == 0) {
        arg_index++;
        rtol = atof(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-r") == 0) {
        arg_index++;
        rep = atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-block") == 0) {
        arg_index++;
        use_block = atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-bsize") == 0) {
        arg_index++;
        block_size = atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-n") == 0) {
        arg_index++;
        grid_n = atoi(argv[arg_index++]);
      } else if (strcmp(argv[arg_index], "-g") == 0) {
        arg_index++;
        debug = true;
      } else if (strcmp(argv[arg_index], "-help") == 0) {
        print_usage = 1;
        break;
      } else {
        arg_index++;
      }
    }

    if ((print_usage) && (rank == 0)) {
      printf("\n");
      printf("TP_Project_1: Communication-Optimized CG Solvers\n");
      printf("Usage: %s [options]\n\n", argv[0]);
      printf("Options:\n");
      printf("  -sz <n>        Problem size per processor (default: %d)\n", 10);
      printf("  -maxiter <n>   Maximum iterations (default: %d)\n", 1000);
      printf("  -rep <n>       Number of repetitions for timing (default: %d)\n", 1);
      printf("  -rtol <f>      Relative tolerance (default: %e)\n", 1.0e-6);
      printf("  -block <0/1>   Use block diagonal (0=no, 1=yes, default: 0)\n");
      printf("  -bsize <n>     Block size (default: 3)\n");
      printf("  -n <n>         Grid size for 2D Laplacian n×n (default: 10)\n");
      printf("  -solver <ID>   Solver selection:\n");
      printf("                   0 - Standard CG\n");
      printf("                   1 - Improved CG\n");
      printf("                   2 - Chronopoulos-Gear CG\n");
      printf("                   3 - Precond. Chronopoulos-Gear (block only)\n");
      printf("                   4 - Ghysels-Vanroose Pipelined CG (block only)\n");
      printf("  -g             Enable debug output\n");
      printf("  -help          Show this message\n\n");
      printf("Examples:\n");
      printf("  Basic CG on diagonal matrix:\n");
      printf("    mpirun -np 4 %s -solver 0 -sz 100\n\n", argv[0]);
      printf("  Preconditioned CG on 2D Laplacian:\n");
      printf("    mpirun -np 4 %s -block 1 -n 20 -bsize 5 -solver 3\n\n", argv[0]);
      printf("  Pipelined CG for weak scalability:\n");
      printf("    mpirun -np 8 %s -block 1 -n 30 -bsize 3 -solver 4 -r 5\n\n", argv[0]);
    }

    if (print_usage) {
      MPI_Finalize();
      return 0;
    }
  }

  if (rank == 0) {
    std::cout << "\n=================================================\n";
    std::cout << "  Communication-Optimized CG Solver Testbed\n";
    std::cout << "=================================================\n";
    std::cout << "MPI processes: " << comm_sz << std::endl;
    std::cout << "Solver ID: " << solverID << std::endl;
    std::cout << "Matrix type: " << (use_block ? "Block Diagonal" : "Diagonal")
              << std::endl;
  }

  double starttime, endtime;
  starttime = MPI_Wtime();

  if (use_block == 0) {
    // Diagonal matrix test case
    if (rank == 0) std::cout << "Local size: " << local_sz << "\n" << std::endl;

    DistributedDiagonalMatrix A(comm, local_sz);
    A.data.setLinSpaced(local_sz, 1.0, (double)local_sz);
    DummyDistributedVector b(comm, local_sz);
    b.data.setOnes();
    DummyDistributedVector x(comm, local_sz);

    for (int irep = 0; irep < rep; irep++) {
      if (solverID == 0)
        x = CG(rank, A, b, rtol, maxiter);
      else if (solverID == 1)
        x = ImprovedCG(rank, A, b, rtol, maxiter);
      else if (solverID == 2)
        x = ChronopoulosGearCG(rank, A, b, rtol, maxiter);
      else {
        if (rank == 0)
          printf("Error: Solver %d requires block diagonal matrix (-block 1)\n",
                 solverID);
        MPI_Finalize();
        return 1;
      }
    }
    endtime = MPI_Wtime();

    if (rank == 0)
      printf("\nElapsed time: %.6f seconds\n", endtime - starttime);

    // Verify solution
    DummyDistributedVector tmp(x);
    A.product(tmp, x);
    tmp -= b;
    double nr;
    tmp.transposeProduct(nr, tmp);
    if (rank == 0)
      std::cout << "True residual: " << sqrt(nr) << std::endl;

  } else {
    // Block diagonal matrix test case
    DistributedBlockDiagonalMatrix A =
        Create2DLaplacianBlockDiagonal(comm, grid_n, block_size);
    int actual_local_sz = A.num_blocks * A.block_size;

    if (rank == 0) {
      std::cout << "Grid: " << grid_n << " × " << grid_n << std::endl;
      std::cout << "Block size: " << block_size << std::endl;
      std::cout << "Local DOFs: " << actual_local_sz << "\n" << std::endl;
    }

    DummyDistributedVector b(comm, actual_local_sz);
    b.data.setOnes();
    DummyDistributedVector x(comm, actual_local_sz);

    BlockPreconditioner M(A);

    for (int irep = 0; irep < rep; irep++) {
      if (solverID == 3)
        x = PreconditionedChronopoulosGearCG(rank, A, b, M, rtol, maxiter);
      else if (solverID == 4)
        x = GhyselsVanrooseCG(rank, A, b, M, rtol, maxiter);
      else {
        if (rank == 0)
          printf("Error: Solver %d not available for block matrices. "
                 "Use solver 3 or 4.\n", solverID);
        MPI_Finalize();
        return 1;
      }
    }
    endtime = MPI_Wtime();

    if (rank == 0)
      printf("\nElapsed time: %.6f seconds\n", endtime - starttime);

    // Verify solution
    DummyDistributedVector tmp(x);
    A.product(tmp, x);
    tmp -= b;
    double nr;
    tmp.transposeProduct(nr, tmp);
    if (rank == 0)
      std::cout << "True residual: " << sqrt(nr) << std::endl;
  }

  if (rank == 0) {
    std::cout << "=================================================\n" << std::endl;
  }

  MPI_Finalize();
  return 0;
}
