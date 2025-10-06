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
 * @brief Second implementation of the CG solver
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
  int n = b.size();
  DummyDistributedVector x(b);
  x.data.setZero();
  
  DummyDistributedVector r = b - A.product(x);
  DummyDistributedVector p = r;
  double rsold = r.transposeProduct(r);

  for (int i = 0; i < maxiter; i++) {
    DummyDistributedVector Ap = A.product(p);
    double alpha = rsold / p.transposeProduct(Ap);
    x = x + alpha * p;
    r = r - alpha * Ap;
    double rsnew = r.transposeProduct(r);
    
    if (sqrt(rsnew) < rtol) {
      if (rank == 0) {
        std::cout << "Converged after " << i + 1 << " iterations." << std::endl;
      }
      break;
    }
    
    p = r + (rsnew / rsold) * p;
    rsold = rsnew;
  }

  return x;
  // TODO:
  //assert(false);
  //DummyDistributedVector x(b);
  //x.data.setZero();
}



/**
 * @brief Chronopoulos & Gear version of the CG solver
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
  // TODO:
  assert(false);
  DummyDistributedVector x(b);
  x.data.setZero();
  return x;
}


int main(int argc, char *argv[]) {
  int rank, comm_sz;
  int local_sz = 10;
  int solverID = 0;
  int maxiter = 1000;
  double rtol = 1.0e-6;
  int rep = 1;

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
      printf("  -sz <n>              : problem size per processor  (default: "
             "%d)\n",
             10);
      printf("  -maxiter <n>         : maximum number of iteration (default: "
             "%d)\n",
             1000);
      printf("  -rep     <n>         : number of repetitions (default: %d)\n",
             1);
      printf("  -rtol    <f>         : relative tolerance (default: %f)\n",
             1.0e-6);
      printf("  -solver <ID>         : solver ID\n");
      printf("                        0 - CG (default)\n");
      printf("                        1 - ImprovedCG\n");
      printf("                        2 - Chronopoulos Gear-CG\n");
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
    std::cout << "Local size: " << local_sz << std::endl;
    std::cout << "Solver id: " << solverID << std::endl;
  }

  // Setup of the matrix and rhs
  DistributedDiagonalMatrix A(comm, local_sz);
  A.data.setLinSpaced(local_sz, 1.0, (double) local_sz);
  // A.data.array().pow(k);
  DummyDistributedVector b(comm, local_sz);
  b.data.setOnes();
  // b.data.setRandom();

  DummyDistributedVector x(comm, local_sz);

  double starttime, endtime;
  starttime = MPI_Wtime();

  for (int irep = 0; irep < rep; irep++) {
    if (solverID == 0)
      x = CG(rank, A, b, rtol, maxiter);
    else if (solverID == 1)
      x = ImprovedCG(rank, A, b, rtol, maxiter);
    else if (solverID == 2)
      x = ChronopoulosGearCG(rank, A, b, rtol, maxiter);
    else {
      printf("Unknown solver\n");
      return (1);
    }
  }
  endtime = MPI_Wtime();
  if (rank == 0)
    printf("That took %f seconds\n", endtime - starttime);

  // Just to check solution
  DummyDistributedVector tmp(x);
  A.product(tmp, x);
  tmp -= b;
  double nr;
  tmp.transposeProduct(nr, tmp);
  if (rank == 0)
    std::cout << "Real residual " << sqrt(nr) << std::endl;

  // To print the solution
  // if(rank==0) std::cout << x.data << std::endl;

  if (rank == 0)
    std::cout << "Finish computation" << std::endl;
  MPI_Finalize();
  return 0;
}