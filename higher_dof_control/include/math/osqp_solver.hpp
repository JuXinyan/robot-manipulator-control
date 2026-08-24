#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <OsqpEigen/OsqpEigen.h>

namespace math::qp {

class OsqpSolver {
public:
    explicit OsqpSolver(
        int max_iterations = 10000,
        double absolute_tolerance = 1e-7,
        double relative_tolerance = 1e-7
    );

    OsqpSolver(const OsqpSolver&) = delete;
    OsqpSolver& operator=(const OsqpSolver&) = delete;

    OsqpSolver(OsqpSolver&&) = delete;
    OsqpSolver& operator=(OsqpSolver&&) = delete;

    Eigen::VectorXd solve(
        const Eigen::Ref<const Eigen::MatrixXd>& hessian,
        const Eigen::Ref<const Eigen::VectorXd>& gradient,
        const Eigen::Ref<const Eigen::MatrixXd>& constraint_matrix,
        const Eigen::Ref<const Eigen::VectorXd>& lower_bound,
        const Eigen::Ref<const Eigen::VectorXd>& upper_bound
    );

    [[nodiscard]]
    bool isInitialized() const noexcept;

private:
    void initializeSolver();

    void updateSolver();

    Eigen::SparseMatrix<double> hessian_sparse_;
    Eigen::SparseMatrix<double> constraint_matrix_sparse_;

    Eigen::VectorXd gradient_;
    Eigen::VectorXd lower_bound_;
    Eigen::VectorXd upper_bound_;

    Eigen::Index variable_count_ = 0;
    Eigen::Index constraint_count_ = 0;

    bool initialized_ = false;

    // Declare this last so it is destroyed before the vectors and matrices
    // whose storage it may reference.
    OsqpEigen::Solver solver_;
};

} // namespace math::qp