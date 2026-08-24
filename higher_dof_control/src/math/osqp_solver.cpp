#include "math/osqp_solver.hpp"

#include <cmath>
#include <stdexcept>

namespace {

void validateProblem(
    const Eigen::Ref<const Eigen::MatrixXd>& hessian,
    const Eigen::Ref<const Eigen::VectorXd>& gradient,
    const Eigen::Ref<const Eigen::MatrixXd>& constraint_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& lower_bound,
    const Eigen::Ref<const Eigen::VectorXd>& upper_bound
) {
    const Eigen::Index variable_count = gradient.size();

    const Eigen::Index constraint_count = constraint_matrix.rows();

    if (variable_count <= 0) {
        throw std::invalid_argument("The QP must have at least one optimization variable.");
    }
    if (constraint_count <= 0) {
        throw std::invalid_argument("The QP must have at least one linear constraint.");
    }
    if (
        hessian.rows() != variable_count ||
        hessian.cols() != variable_count
    ) {
        throw std::invalid_argument("The Hessian must be an n-by-n matrix.");
    }

    if (constraint_matrix.cols() != variable_count) {
        throw std::invalid_argument("The constraint matrix must have n columns.");
    }

    if (
        lower_bound.size() != constraint_count ||
        upper_bound.size() != constraint_count
    ) {
        throw std::invalid_argument("Constraint bounds must have m elements.");
    }

    if (
        !hessian.allFinite() ||
        !gradient.allFinite() ||
        !constraint_matrix.allFinite()
    ) {
        throw std::invalid_argument("QP matrices and gradient must contain finite values.");
    }

    if (!hessian.isApprox(hessian.transpose(), 1e-10)) {
        throw std::invalid_argument("The Hessian must be symmetric.");
    }

    for (
        Eigen::Index index = 0;
        index < constraint_count;
        ++index
    ) {
        if (
            std::isnan(lower_bound(index)) ||
            std::isnan(upper_bound(index))
        ) {
            throw std::invalid_argument("Constraint bounds cannot contain NaN.");
        }

        if (lower_bound(index) > upper_bound(index)) {
            throw std::invalid_argument("A lower bound exceeds its upper bound.");
        }
    }
}

Eigen::SparseMatrix<double> createFixedPatternSparseMatrix(
    const Eigen::Ref<const Eigen::MatrixXd>& dense_matrix
) {
    Eigen::SparseMatrix<double> sparse_matrix(
        dense_matrix.rows(),
        dense_matrix.cols()
    );

    sparse_matrix.reserve(
        Eigen::VectorXi::Constant(
            dense_matrix.cols(),
            dense_matrix.rows()
        )
    );

    for (
        Eigen::Index column = 0;
        column < dense_matrix.cols();
        ++column
    ) {
        for (
            Eigen::Index row = 0;
            row < dense_matrix.rows();
            ++row
        ) {
            sparse_matrix.insert(row, column) =
                dense_matrix(row, column);
        }
    }

    sparse_matrix.makeCompressed();

    return sparse_matrix;
}

void updateSparseMatrixValues(
    const Eigen::Ref<const Eigen::MatrixXd>& dense_matrix,
    Eigen::SparseMatrix<double>& sparse_matrix
) {
    for (
        Eigen::Index column = 0;
        column < sparse_matrix.outerSize();
        ++column
    ) {
        for (
            Eigen::SparseMatrix<double>::InnerIterator entry(
                sparse_matrix,
                column
            );
            entry;
            ++entry
        ) {
            entry.valueRef() =
                dense_matrix(
                    entry.row(),
                    entry.col()
                );
        }
    }
}

} // namespace anoymous

namespace math::qp {

OsqpSolver::OsqpSolver(
    const int max_iterations,
    const double absolute_tolerance,
    const double relative_tolerance
) {
    if (max_iterations <= 0) {
        throw std::invalid_argument("The maximum iteration count must be positive.");
    }

    if (
        !std::isfinite(absolute_tolerance) ||
        absolute_tolerance <= 0.0
    ) {
        throw std::invalid_argument("The absolute tolerance must be finite and positive.");
    }

    if (
        !std::isfinite(relative_tolerance) ||
        relative_tolerance <= 0.0
    ) {
        throw std::invalid_argument("The relative tolerance must be finite and positive.");
    }

    solver_.settings()->setVerbosity(false);
    solver_.settings()->setWarmStart(true);
    solver_.settings()->setMaxIteration(max_iterations);
    solver_.settings()->setAbsoluteTolerance(absolute_tolerance);
    solver_.settings()->setRelativeTolerance(relative_tolerance);
}

Eigen::VectorXd OsqpSolver::solve(
    const Eigen::Ref<const Eigen::MatrixXd>& hessian,
    const Eigen::Ref<const Eigen::VectorXd>& gradient,
    const Eigen::Ref<const Eigen::MatrixXd>& constraint_matrix,
    const Eigen::Ref<const Eigen::VectorXd>& lower_bound,
    const Eigen::Ref<const Eigen::VectorXd>& upper_bound
) {
    validateProblem(
        hessian,
        gradient,
        constraint_matrix,
        lower_bound,
        upper_bound
    );

    const Eigen::Index current_variable_count =
        gradient.size();

    const Eigen::Index current_constraint_count =
        constraint_matrix.rows();

    if (!initialized_) {
        variable_count_ = current_variable_count;
        constraint_count_ = current_constraint_count;
        gradient_ = gradient;
        lower_bound_ = lower_bound;
        upper_bound_ = upper_bound;

        hessian_sparse_ = createFixedPatternSparseMatrix(hessian);
        constraint_matrix_sparse_ =
            createFixedPatternSparseMatrix(constraint_matrix);

        initializeSolver();

        initialized_ = true;
    } else {
        if (
            current_variable_count != variable_count_ ||
            current_constraint_count != constraint_count_
        ) {
            throw std::invalid_argument(
                "QP dimensions changed after solver initialization."
            );
        }

        gradient_ = gradient;
        lower_bound_ = lower_bound;
        upper_bound_ = upper_bound;
        updateSparseMatrixValues(
            hessian,
            hessian_sparse_
        );
        updateSparseMatrixValues(
            constraint_matrix,
            constraint_matrix_sparse_
        );
        updateSolver();
    }

    if (
        solver_.solveProblem()
        != OsqpEigen::ErrorExitFlag::NoError
    ) {
        throw std::runtime_error("OSQP failed while solving the quadratic program.");
    }

    const OsqpEigen::Status status =
        solver_.getStatus();

    if (
        status != OsqpEigen::Status::Solved &&
        status != OsqpEigen::Status::SolvedInaccurate
    ) {
        throw std::runtime_error("OSQP did not find an acceptable solution.");
    }

    return solver_.getSolution();
}

bool OsqpSolver::isInitialized() const noexcept {
    return initialized_;
}

void OsqpSolver::initializeSolver() {
    solver_.data()->setNumberOfVariables(
        static_cast<int>(variable_count_)
    );

    solver_.data()->setNumberOfConstraints(
        static_cast<int>(constraint_count_)
    );

    if (!solver_.data()->setHessianMatrix(hessian_sparse_) 
        || !solver_.data()->setGradient(gradient_) 
        || !solver_.data()->setLinearConstraintsMatrix(constraint_matrix_sparse_) 
        || !solver_.data()->setLowerBound(lower_bound_) 
        || !solver_.data()->setUpperBound(upper_bound_)) 
        {
        throw std::runtime_error("Failed to configure the initial OSQP problem.");
    }

    if (!solver_.initSolver()) {
        throw std::runtime_error("Failed to initialize the OSQP solver.");
    }
}

void OsqpSolver::updateSolver() {
    if (!solver_.updateHessianMatrix(hessian_sparse_)) {
        throw std::runtime_error("Failed to update the QP Hessian.");
    }
    if (
        !solver_.updateLinearConstraintsMatrix(constraint_matrix_sparse_)
    ) {
        throw std::runtime_error("Failed to update the QP constraint matrix.");
    }
    if (!solver_.updateGradient(gradient_)) {
        throw std::runtime_error("Failed to update the QP gradient.");
    }

    if (!solver_.updateBounds(lower_bound_, upper_bound_)) 
    {
        throw std::runtime_error("Failed to update the QP constraint bounds.");
    }
}

} // namespace math::qp