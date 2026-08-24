#pragma once
#include <Eigen/Dense>
#include <cassert>

namespace math::linalg{

inline Eigen::MatrixXd pseudoInverse(const Eigen::MatrixXd& matrix, const double moore_penrose_relative_tolerance){
    assert(moore_penrose_relative_tolerance >= 0.0);
    assert(matrix.size() > 0);

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        matrix, Eigen::ComputeThinU | Eigen::ComputeThinV
    );

    const auto& left_singular_vectors = svd.matrixU();
    const auto& singular_values = svd.singularValues();
    const auto& right_singular_vectors = svd.matrixV();

    double sigma_max = singular_values.maxCoeff();
    const double threshold = moore_penrose_relative_tolerance * sigma_max;

    Eigen::VectorXd inverse_singular_values = Eigen::VectorXd::Zero(singular_values.size());
    for(Eigen::Index i = 0; i < singular_values.size(); ++i){
        if (singular_values(i) > threshold){
            inverse_singular_values(i) = 1/singular_values(i);
        }
    }

    Eigen::MatrixXd inverse_singular_value_matrix = inverse_singular_values.asDiagonal();

    Eigen::MatrixXd pseudo_inverse_matrix = 
                right_singular_vectors * inverse_singular_value_matrix * left_singular_vectors.transpose();

    return pseudo_inverse_matrix;
}

inline Eigen::MatrixXd dampedPseudoInverse(const Eigen::MatrixXd& matrix, const double damped_least_squares_damping_factor){
    assert(damped_least_squares_damping_factor > 0.0);
    assert(matrix.size() > 0);

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        matrix, Eigen::ComputeThinU | Eigen::ComputeThinV
    );

    const auto& left_singular_vectors = svd.matrixU();
    const auto& singular_values = svd.singularValues();
    const auto& right_singular_vectors = svd.matrixV();

    Eigen::VectorXd damped_singular_gains = Eigen::VectorXd::Zero(singular_values.size());
    for(Eigen::Index i = 0; i < singular_values.size(); ++i){
        damped_singular_gains(i) = 
                singular_values(i) / (singular_values(i) * singular_values(i) + damped_least_squares_damping_factor*damped_least_squares_damping_factor);
    }

    Eigen::MatrixXd inverse_singular_value_matrix = damped_singular_gains.asDiagonal();

    Eigen::MatrixXd damped_pseudo_inverse_matrix = 
                right_singular_vectors * inverse_singular_value_matrix * left_singular_vectors.transpose();

    return damped_pseudo_inverse_matrix;
}

} // namespace math::linalg
