#include "Eigen/Dense"
#include <array>
#include <chrono> // std::chrono::seconds
#include <iomanip>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <thread> // std::this_thread::sleep_for
#include <vector>

static bool debug = false;

// This function is used to simulate a big network latency in order to be able
// to see the benefit of communication avoiding with a small number of cores
void Dummy_MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                         MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
  int comm_sz;
  MPI_Comm_size(comm, &comm_sz);
  std::this_thread::sleep_for (std::chrono::microseconds(25*comm_sz));
  MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

/**
 * @brief A really simplified DistributedVector
 */
class DummyDistributedVector {
public:
  /**
   * @brief Holds the local part of the sub-vector (e.g. the unkowns of this mpi
   * rank)
   */
  Eigen::VectorXd data;

  /**
   * @brief Construct a new Dummy Distributed Vector object
   *
   * @param comm : the current MPI_Communicator
   * @param local_sz : the number of rows of the local subvector
   */
  DummyDistributedVector(MPI_Comm &comm, int local_sz)
      : _comm{&comm}, _local_sz{local_sz} {
    MPI_Comm_rank(*_comm, &_rank);
    MPI_Comm_size(*_comm, &_comm_sz);
    data.resize(_local_sz);
    data.setZero();
  }

  /**
   * @brief Number of rows of the local subvector
   * @return unsigned int
   */
  unsigned int rows() const { return data.rows(); }

  bool operator==(const DummyDistributedVector &other) const {
    return (data == other.data);
  }

  bool operator!=(const DummyDistributedVector &other) const {
    return (data != other.data);
  }

  /**
   * @brief Print prefix, then the vectors (for debug)
   * @param prefix (a small text)
   */
  void print(const std::string prefix) {
    std::cout << prefix << std::endl;
    for (int i = 0; i < data.size(); ++i) {
      std::cout << data[i] << " ";
    }
    std::cout << std::endl;
  }

  DummyDistributedVector &operator+=(const DummyDistributedVector &other) {
    _start_of_binary_op(other);
    data.noalias() += other.data;
    return (*this);
  }

  DummyDistributedVector &operator-=(const DummyDistributedVector &other) {
    _start_of_binary_op(other);
    data.noalias() -= other.data;
    return (*this);
  }

  /**
   * @brief Inplace axpy method (this += alpha * other)
   *
   * @param alpha
   * @param other
   * @return DummyDistributedVector&
   */
  DummyDistributedVector &axpy(double alpha, DummyDistributedVector &other) {
    _start_of_binary_op(other);
    data.noalias() += alpha * other.data;
    return (*this);
  }

  DummyDistributedVector &operator*=(double alpha) {
    data *= alpha;
    return (*this);
  }

  /**
   * @brief Return the value of the transpose product of the local subvector
   */
  double ltransposeProduct(const DummyDistributedVector &other) {
    return (data.transpose() * other.data);
  }

  /**
   * @brief Transpose product of the DummyDistributedVector
   */
  void transposeProduct(double &out, const DummyDistributedVector &other) {
    out = ltransposeProduct(other);
    Dummy_MPI_Allreduce(MPI_IN_PLACE, &out, 1, MPI_DOUBLE, MPI_SUM, *_comm);
  }

  /**
   * @brief Non blocking transpose product of the DummyDistributedVector
   */
  void itransposeProduct(double &out, const DummyDistributedVector &other,
                         MPI_Request &req) {
    out = ltransposeProduct(other);
    MPI_Iallreduce(MPI_IN_PLACE, &out, 1, MPI_DOUBLE, MPI_SUM, *_comm, &req);
  }

private:
  MPI_Comm *_comm; // The current MPI communicator
  int _local_sz;   // Number of rows of the local subvector
  int _rank;       // MPI rank
  int _comm_sz;    // Size of the MPI communicator

  /**
   * @brief Basic check
   */
  void _start_of_binary_op(const DummyDistributedVector &other) {
    assert(data.rows() == other.rows());
  }
};

/**
 * @brief A really simplified DistributedMatrix
 */
class DistributedDiagonalMatrix {

public:
  Eigen::VectorXd
      data; // Holds the local data (only a vector since the matrix is Diagonal)

  /**
   * @brief Construct a new Distributed Diagonal Matrix object
   * @param comm : the current MPI_Communicator
   * @param local_sz : the number of rows of the local subvector
   */
  DistributedDiagonalMatrix(MPI_Comm &comm, int local_sz)
      : _comm{&comm}, _local_sz{local_sz} {
    MPI_Comm_rank(*_comm, &_rank);
    MPI_Comm_size(*_comm, &_comm_sz);
    data.resize(_local_sz);
    data.setZero();
  }

  /**
   * @brief Inplace sparse matrix vector product (other = (this) * other)
   */
  void inplaceProduct(DummyDistributedVector &other) const {
    other.data.cwiseProduct(data);
  }

  /**
   * @brief Sparse matrix vector product (out = (this) * in)
   */
  void product(DummyDistributedVector &out,
               const DummyDistributedVector &in) const {
    out.data = data.asDiagonal() * in.data;
  }

private:
  MPI_Comm *_comm; // The current MPI communicator
  int _local_sz;   // Number of rows of the local subvector
  int _rank;       // MPI rank
  int _comm_sz;    // Size of the MPI communicator

  /**
   * @brief Basic check
   */
  void _start_of_binary_op(const DummyDistributedVector &other) {
    assert(data.rows() == other.rows());
  }
};

/**
 * @brief Block Diagonal Matrix class
 * Each diagonal block is a dense block_size x block_size matrix
 */
class DistributedBlockDiagonalMatrix {

public:
  std::vector<Eigen::MatrixXd> blocks; // Holds the local diagonal blocks
  int block_size;  // Size of each block (e.g., 3 for 3x3 blocks)
  int num_blocks;  // Number of blocks on this processor

  /**
   * @brief Construct a new Distributed Block Diagonal Matrix object
   * @param comm : the current MPI_Communicator
   * @param local_sz : the number of rows of the local subvector
   * @param blk_size : the size of each diagonal block
   */
  DistributedBlockDiagonalMatrix(MPI_Comm &comm, int local_sz, int blk_size)
      : _comm{&comm}, _local_sz{local_sz}, block_size{blk_size} {
    MPI_Comm_rank(*_comm, &_rank);
    MPI_Comm_size(*_comm, &_comm_sz);

    assert(local_sz % block_size == 0 && "local_sz must be divisible by block_size");
    num_blocks = local_sz / block_size;

    blocks.resize(num_blocks);
    for (int i = 0; i < num_blocks; ++i) {
      blocks[i].resize(block_size, block_size);
      blocks[i].setIdentity(); // Initialize as identity by default
    }
  }

  /**
   * @brief Sparse matrix vector product (out = (this) * in)
   */
  void product(DummyDistributedVector &out,
               const DummyDistributedVector &in) const {
    assert(in.rows() == _local_sz);
    out.data.resize(_local_sz);

    for (int i = 0; i < num_blocks; ++i) {
      int start_idx = i * block_size;
      out.data.segment(start_idx, block_size) =
        blocks[i] * in.data.segment(start_idx, block_size);
    }
  }

  /**
   * @brief Set a specific block
   * @param block_idx : index of the block (0 to num_blocks-1)
   * @param block_data : the block_size x block_size matrix
   */
  void setBlock(int block_idx, const Eigen::MatrixXd &block_data) {
    assert(block_idx >= 0 && block_idx < num_blocks);
    assert(block_data.rows() == block_size && block_data.cols() == block_size);
    blocks[block_idx] = block_data;
  }

private:
  MPI_Comm *_comm; // The current MPI communicator
  int _local_sz;   // Number of rows of the local subvector
  int _rank;       // MPI rank
  int _comm_sz;    // Size of the MPI communicator
};

/**
 * @brief Block Preconditioner class
 * Stores the inverse of diagonal blocks for preconditioning
 */
class BlockPreconditioner {

public:
  std::vector<Eigen::MatrixXd> inv_blocks; // Inverse of each diagonal block
  int block_size;
  int num_blocks;

  /**
   * @brief Construct from a block diagonal matrix
   */
  BlockPreconditioner(const DistributedBlockDiagonalMatrix &A)
      : block_size{A.block_size}, num_blocks{A.num_blocks} {
    inv_blocks.resize(num_blocks);
    for (int i = 0; i < num_blocks; ++i) {
      // Compute inverse of each block
      inv_blocks[i] = A.blocks[i].inverse();
    }
  }

  /**
   * @brief Apply preconditioner: out = M^{-1} * in
   */
  void apply(DummyDistributedVector &out,
             const DummyDistributedVector &in) const {
    for (int i = 0; i < num_blocks; ++i) {
      int start_idx = i * block_size;
      out.data.segment(start_idx, block_size) =
        inv_blocks[i] * in.data.segment(start_idx, block_size);
    }
  }
};

/**
 * @brief First implementation of the CG solver
 * @param rank      : MPI rank (just to catch rank 0)
 * @param A         : operator
 * @param b         : rhs
 * @param rtol      : relative tolerance
 * @param maxiter   : maximal number of iteration
 * @return DummyDistributedVector : the solution
 */
DummyDistributedVector CG(int rank, const DistributedDiagonalMatrix &A,
                          const DummyDistributedVector &b, double rtol = 1e-6,
                          int maxiter = 1000) {
  // Allocation
  double alpha, gamma, delta, beta;
  double nr, nr0;
  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector q(r);
  q.data.setZero();

  // Initialization
  int iter = 0;
  r.transposeProduct(nr0, r);
  nr = nr0;
  DummyDistributedVector w(r);
  if (rank == 0) {
    std::cout << "Start CG" << std::endl;
    std::cout << "    Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "    Iteration,  Absolute residual,  Relative residual"
              << std::endl;
  }

  // CG-Loop
  do {
    A.product(q, w);
    r.transposeProduct(gamma, r);
    w.transposeProduct(delta, q);
    alpha = gamma / delta;

    if (debug && rank == 0) {
      std::cout << "gamma, delta: " << gamma << ", " << delta << std::endl;
    }

    x.axpy(alpha, w);
    r.axpy(-alpha, q);

    r.transposeProduct(nr, r);
    w *= (nr / gamma);
    w += r;

    iter++;
    if (rank == 0) {
      std::cout << std::setfill(' ') << std::setw(8);
      std::cout << iter << "/" << maxiter << "        ";
      std::cout << std::scientific << sqrt(nr) << "        " << sqrt(nr / nr0)
                << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    if (sqrt(nr / nr0) < rtol) {
      std::cout << "Converged solution" << std::endl;
    } else {
      std::cout << "Not converged solution" << std::endl;
    }
  }

  return x;
}


/**
 * @brief Second implementation of the CG solver - Improved CG with pipelined operations
 * @param rank      : MPI rank (just to catch rank 0)
 * @param A         : operator
 * @param b         : rhs
 * @param rtol      : relative tolerance
 * @param maxiter   : maximal number of iteration
 * @return DummyDistributedVector : the solution
 */
DummyDistributedVector ImprovedCG(int rank, const DistributedDiagonalMatrix &A,
                                  const DummyDistributedVector &b,
                                  double rtol = 1e-6, int maxiter = 1000) {
  // Allocation
  double alpha, gamma, gamma_new, delta;
  double nr, nr0;
  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector p(b);
  DummyDistributedVector q(b);

  // Initialization
  int iter = 0;
  r.transposeProduct(gamma, r);
  nr0 = gamma;
  nr = gamma;
  p.data = r.data;

  if (rank == 0) {
    std::cout << "Start ImprovedCG" << std::endl;
    std::cout << "    Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "    Iteration,  Absolute residual,  Relative residual"
              << std::endl;
  }

  // CG-Loop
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
      std::cout << std::setfill(' ') << std::setw(8);
      std::cout << iter << "/" << maxiter << "        ";
      std::cout << std::scientific << sqrt(nr) << "        " << sqrt(nr / nr0)
                << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    if (sqrt(nr / nr0) < rtol) {
      std::cout << "Converged solution" << std::endl;
    } else {
      std::cout << "Not converged solution" << std::endl;
    }
  }

  return x;
}



/**
 * @brief Chronopoulos & Gear version of the CG solver
 * This version reduces the number of global communications by overlapping them
 * @param rank      : MPI rank (just to catch rank 0)
 * @param A         : operator
 * @param b         : rhs
 * @param rtol      : relative tolerance
 * @param maxiter   : maximal number of iteration
 * @return DummyDistributedVector : the solution
 */
DummyDistributedVector ChronopoulosGearCG(int rank,
                                          const DistributedDiagonalMatrix &A,
                                          const DummyDistributedVector &b,
                                          double rtol = 1e-6,
                                          int maxiter = 1000) {
  // Allocation
  double alpha, beta, gamma, gamma_new, delta;
  double nr, nr0;
  double local_products[2], global_products[2];

  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector p(b);
  DummyDistributedVector q(b);
  DummyDistributedVector s(b);

  // Initialization
  int iter = 0;
  r.transposeProduct(gamma, r);
  nr0 = gamma;
  nr = gamma;
  p.data = r.data;
  A.product(s, p);

  if (rank == 0) {
    std::cout << "Start Chronopoulos-Gear CG" << std::endl;
    std::cout << "    Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "    Iteration,  Absolute residual,  Relative residual"
              << std::endl;
  }

  // CG-Loop
  do {
    // Compute delta = p^T * s locally
    delta = p.ltransposeProduct(s);

    // Single AllReduce for delta
    Dummy_MPI_Allreduce(MPI_IN_PLACE, &delta, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    alpha = gamma / delta;

    // Update x and r
    x.axpy(alpha, p);
    r.axpy(-alpha, s);

    // Compute q = A*r
    A.product(q, r);

    // Compute local parts of gamma_new and delta_new
    local_products[0] = r.ltransposeProduct(r);  // gamma_new
    local_products[1] = r.ltransposeProduct(q);  // for next delta calculation

    // Single AllReduce for both products
    Dummy_MPI_Allreduce(local_products, global_products, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    gamma_new = global_products[0];
    nr = gamma_new;

    beta = gamma_new / gamma;

    // Update p and s
    p.data = r.data + beta * p.data;
    s.data = q.data + beta * s.data;

    gamma = gamma_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setfill(' ') << std::setw(8);
      std::cout << iter << "/" << maxiter << "        ";
      std::cout << std::scientific << sqrt(nr) << "        " << sqrt(nr / nr0)
                << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    if (sqrt(nr / nr0) < rtol) {
      std::cout << "Converged solution" << std::endl;
    } else {
      std::cout << "Not converged solution" << std::endl;
    }
  }

  return x;
}


/**
 * @brief Preconditioned Chronopoulos & Gear CG solver for block diagonal systems
 * This version uses a block preconditioner and reduces communications
 * @param rank      : MPI rank (just to catch rank 0)
 * @param A         : block diagonal operator
 * @param b         : rhs
 * @param M         : block preconditioner
 * @param rtol      : relative tolerance
 * @param maxiter   : maximal number of iteration
 * @return DummyDistributedVector : the solution
 */
DummyDistributedVector PreconditionedChronopoulosGearCG(
    int rank, const DistributedBlockDiagonalMatrix &A,
    const DummyDistributedVector &b, const BlockPreconditioner &M,
    double rtol = 1e-6, int maxiter = 1000) {

  // Allocation
  double alpha, beta, gamma, gamma_new, delta;
  double nr, nr0;
  double local_products[2], global_products[2];

  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector z(b);  // preconditioned residual
  DummyDistributedVector p(b);
  DummyDistributedVector q(b);
  DummyDistributedVector s(b);

  // Initialization
  int iter = 0;
  M.apply(z, r);  // z = M^{-1} * r
  r.transposeProduct(gamma, z);  // gamma = r^T * z
  nr0 = gamma;
  nr = gamma;
  p.data = z.data;
  A.product(s, p);

  if (rank == 0) {
    std::cout << "Start Preconditioned Chronopoulos-Gear CG" << std::endl;
    std::cout << "    Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "    Iteration,  Absolute residual,  Relative residual"
              << std::endl;
  }

  // CG-Loop
  do {
    // Compute delta = p^T * s locally
    delta = p.ltransposeProduct(s);

    // Single AllReduce for delta
    Dummy_MPI_Allreduce(MPI_IN_PLACE, &delta, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    alpha = gamma / delta;

    // Update x and r
    x.axpy(alpha, p);
    r.axpy(-alpha, s);

    // Apply preconditioner: z = M^{-1} * r
    M.apply(z, r);

    // Compute q = A*z
    A.product(q, z);

    // Compute local parts of gamma_new
    local_products[0] = r.ltransposeProduct(z);  // gamma_new = r^T * z

    // Single AllReduce for gamma_new
    Dummy_MPI_Allreduce(local_products, global_products, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    gamma_new = global_products[0];
    nr = gamma_new;

    beta = gamma_new / gamma;

    // Update p and s
    p.data = z.data + beta * p.data;
    s.data = q.data + beta * s.data;

    gamma = gamma_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setfill(' ') << std::setw(8);
      std::cout << iter << "/" << maxiter << "        ";
      std::cout << std::scientific << sqrt(nr) << "        " << sqrt(nr / nr0)
                << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    if (sqrt(nr / nr0) < rtol) {
      std::cout << "Converged solution" << std::endl;
    } else {
      std::cout << "Not converged solution" << std::endl;
    }
  }

  return x;
}


/**
 * @brief Ghysels-Vanroose pipelined CG solver for block diagonal systems
 * This version further hides communication latency using non-blocking operations
 * Reference: Ghysels & Vanroose, "Hiding Global Synchronization Latency in the
 * Preconditioned Conjugate Gradient Algorithm", Parallel Computing 2014
 * @param rank      : MPI rank
 * @param A         : block diagonal operator
 * @param b         : rhs
 * @param M         : block preconditioner
 * @param rtol      : relative tolerance
 * @param maxiter   : maximal number of iteration
 * @return DummyDistributedVector : the solution
 */
DummyDistributedVector GhyselsVanrooseCG(
    int rank, const DistributedBlockDiagonalMatrix &A,
    const DummyDistributedVector &b, const BlockPreconditioner &M,
    double rtol = 1e-6, int maxiter = 1000) {

  // Allocation
  double alpha, beta, gamma, delta;
  double nr, nr0;
  double local_products[3], global_products[3];
  MPI_Request req;

  DummyDistributedVector r(b);
  DummyDistributedVector x(b);
  x.data.setZero();
  DummyDistributedVector z(b);  // preconditioned residual
  DummyDistributedVector p(b);
  DummyDistributedVector w(b);
  DummyDistributedVector q(b);
  DummyDistributedVector s(b);
  DummyDistributedVector t(b);

  // Initialization
  int iter = 0;
  M.apply(z, r);
  A.product(w, z);
  M.apply(s, w);
  A.product(t, s);

  // Initial reductions
  local_products[0] = r.ltransposeProduct(z);  // gamma = r^T * z
  local_products[1] = w.ltransposeProduct(s);  // delta = w^T * s
  local_products[2] = r.ltransposeProduct(r);  // for residual norm
  Dummy_MPI_Allreduce(local_products, global_products, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  gamma = global_products[0];
  delta = global_products[1];
  nr0 = global_products[2];
  nr = nr0;

  p.data = z.data;
  q.data = s.data;

  if (rank == 0) {
    std::cout << "Start Ghysels-Vanroose Pipelined CG" << std::endl;
    std::cout << "    Initial residual: " << sqrt(nr0) << std::endl;
    std::cout << "    Iteration,  Absolute residual,  Relative residual"
              << std::endl;
  }

  // CG-Loop with pipelined communication
  do {
    alpha = gamma / delta;

    // Update x and r
    x.axpy(alpha, p);
    r.axpy(-alpha, w);
    z.axpy(-alpha, q);
    s.axpy(-alpha, t);

    // Start non-blocking reduction while computing next iteration
    local_products[0] = r.ltransposeProduct(z);  // gamma_new
    local_products[1] = w.ltransposeProduct(s);  // delta_new
    local_products[2] = r.ltransposeProduct(r);  // residual norm

    // Non-blocking AllReduce - communication overlaps with computation
    MPI_Iallreduce(local_products, global_products, 3, MPI_DOUBLE, MPI_SUM,
                   MPI_COMM_WORLD, &req);

    // While communication happens, do local computations
    M.apply(z, r);
    A.product(w, z);

    // Wait for reduction to complete
    MPI_Wait(&req, MPI_STATUS_IGNORE);

    double gamma_new = global_products[0];
    double delta_new = global_products[1];
    nr = global_products[2];

    beta = gamma_new / gamma;

    // Update search directions
    p.data = z.data + beta * p.data;
    q.data = s.data + beta * q.data;

    // Continue with next computation
    M.apply(s, w);
    A.product(t, s);

    gamma = gamma_new;
    delta = delta_new;

    iter++;
    if (rank == 0) {
      std::cout << std::setfill(' ') << std::setw(8);
      std::cout << iter << "/" << maxiter << "        ";
      std::cout << std::scientific << sqrt(nr) << "        " << sqrt(nr / nr0)
                << std::endl;
    }

  } while ((sqrt(nr / nr0) > rtol) && (iter < maxiter));

  if (rank == 0) {
    if (sqrt(nr / nr0) < rtol) {
      std::cout << "Converged solution" << std::endl;
    } else {
      std::cout << "Not converged solution" << std::endl;
    }
  }

  return x;
}


/**
 * @brief Create a 2D Laplacian block diagonal matrix
 * For a 2D Laplacian discretized on an n x n grid, the matrix has block structure
 * Each block corresponds to one row of the 2D grid
 * @param comm : MPI communicator
 * @param n : grid size (n x n grid)
 * @param block_size : size of each diagonal block
 * @return DistributedBlockDiagonalMatrix
 */
DistributedBlockDiagonalMatrix Create2DLaplacianBlockDiagonal(MPI_Comm &comm,
                                                                int n,
                                                                int block_size) {
  int rank, comm_sz;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &comm_sz);

  // Total degrees of freedom
  int total_dofs = n * n;
  int local_sz = (total_dofs / comm_sz);
  if (rank < total_dofs % comm_sz) local_sz++;

  // Make local_sz divisible by block_size
  local_sz = (local_sz / block_size) * block_size;

  DistributedBlockDiagonalMatrix A(comm, local_sz, block_size);

  // Fill each block with a tridiagonal structure
  // This is a simplified 2D Laplacian where each block has structure:
  // diag(4, 4, ..., 4) + tridiag(-1, 0, -1)
  for (int i = 0; i < A.num_blocks; ++i) {
    Eigen::MatrixXd &block = A.blocks[i];
    block.setZero();

    for (int j = 0; j < block_size; ++j) {
      block(j, j) = 4.0;  // Main diagonal
      if (j > 0) block(j, j - 1) = -1.0;        // Lower diagonal
      if (j < block_size - 1) block(j, j + 1) = -1.0;  // Upper diagonal
    }
  }

  return A;
}


int main(int argc, char *argv[]) {
  int rank, comm_sz;
  int local_sz = 10;
  int solverID = 0;
  int maxiter = 1000;
  double rtol = 1.0e-6;
  int rep = 1;
  int use_block = 0;  // 0 = diagonal, 1 = block diagonal
  int block_size = 3;
  int grid_n = 10;    // For 2D Laplacian: n x n grid

  /* Initialize MPI */
  MPI_Init(&argc, &argv);
  MPI_Comm comm;
  MPI_Comm_dup(MPI_COMM_WORLD, &comm);
  MPI_Comm_size(comm, &comm_sz);
  MPI_Comm_rank(comm, &rank);

  if (comm_sz <= 0) {
    if (rank == 0)
      std::cout << "The number of processors must be positive!" << std::endl;
    MPI_Finalize();
    return (0);
  }

  /* Parse command line */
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
      printf("Usage: %s [<options>]\n", argv[0]);
      printf("\n");
      printf("  -sz <n>              : problem size per processor  (default: %d)\n", 10);
      printf("  -maxiter <n>         : maximum number of iteration (default: %d)\n", 1000);
      printf("  -rep     <n>         : number of repetitions (default: %d)\n", 1);
      printf("  -rtol    <f>         : relative tolerance (default: %f)\n", 1.0e-6);
      printf("  -block   <0/1>       : use block diagonal (0=no, 1=yes, default: 0)\n");
      printf("  -bsize   <n>         : block size for block diagonal (default: 3)\n");
      printf("  -n       <n>         : grid size for 2D Laplacian (n x n, default: 10)\n");
      printf("  -solver <ID>         : solver ID\n");
      printf("                         0 - CG (default)\n");
      printf("                         1 - ImprovedCG\n");
      printf("                         2 - Chronopoulos Gear-CG\n");
      printf("                         3 - Preconditioned Chronopoulos Gear-CG (block only)\n");
      printf("                         4 - Ghysels-Vanroose Pipelined CG (block only)\n");
      printf("\n");
    }

    if (print_usage) {
      MPI_Finalize();
      return (0);
    }
  }

  if (rank == 0) {
    std::cout << "Starting computation" << std::endl;
    std::cout << "Number of MPI processes: " << comm_sz << std::endl;
    std::cout << "Solver id: " << solverID << std::endl;
    std::cout << "Use block diagonal: " << (use_block ? "Yes" : "No") << std::endl;
  }

  double starttime, endtime;
  starttime = MPI_Wtime();

  if (use_block == 0) {
    // Original diagonal matrix case
    if (rank == 0) std::cout << "Local size: " << local_sz << std::endl;

    DistributedDiagonalMatrix A(comm, local_sz);
    A.data.setLinSpaced(local_sz, 1.0, (double) local_sz);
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
        printf("Unknown solver for diagonal matrix\n");
        MPI_Finalize();
        return (1);
      }
    }
    endtime = MPI_Wtime();
    if (rank == 0)
      printf("That took %f seconds\n", endtime - starttime);

    // Check solution
    DummyDistributedVector tmp(x);
    A.product(tmp, x);
    tmp -= b;
    double nr;
    tmp.transposeProduct(nr, tmp);
    if (rank == 0)
      std::cout << "Real residual " << sqrt(nr) << std::endl;

  } else {
    // Block diagonal matrix case (2D Laplacian)
    DistributedBlockDiagonalMatrix A = Create2DLaplacianBlockDiagonal(comm, grid_n, block_size);
    int actual_local_sz = A.num_blocks * A.block_size;

    if (rank == 0) {
      std::cout << "Grid size: " << grid_n << " x " << grid_n << std::endl;
      std::cout << "Block size: " << block_size << std::endl;
      std::cout << "Local size: " << actual_local_sz << std::endl;
    }

    DummyDistributedVector b(comm, actual_local_sz);
    b.data.setOnes();
    DummyDistributedVector x(comm, actual_local_sz);

    // Create preconditioner
    BlockPreconditioner M(A);

    for (int irep = 0; irep < rep; irep++) {
      if (solverID == 3)
        x = PreconditionedChronopoulosGearCG(rank, A, b, M, rtol, maxiter);
      else if (solverID == 4)
        x = GhyselsVanrooseCG(rank, A, b, M, rtol, maxiter);
      else {
        printf("Unknown solver for block diagonal matrix (use solver 3 or 4)\n");
        MPI_Finalize();
        return (1);
      }
    }
    endtime = MPI_Wtime();
    if (rank == 0)
      printf("That took %f seconds\n", endtime - starttime);

    // Check solution
    DummyDistributedVector tmp(x);
    A.product(tmp, x);
    tmp -= b;
    double nr;
    tmp.transposeProduct(nr, tmp);
    if (rank == 0)
      std::cout << "Real residual " << sqrt(nr) << std::endl;
  }

  if (rank == 0)
    std::cout << "Finish computation" << std::endl;
  MPI_Finalize();
  return 0;
}
