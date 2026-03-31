#include "pagerank.hpp"
#include <chrono>
#include <iostream>
#include <cmath>
#include <Eigen/SparseLU>

PageRankResult pagerank_power_iteration(
    const Graph& graph, double p, double tol, int max_iter)
{
    auto start = std::chrono::high_resolution_clock::now();

    int N = graph.num_nodes;
    Eigen::SparseMatrix<double> H = graph.build_hyperlink_matrix();

    Eigen::VectorXd r = Eigen::VectorXd::Constant(N, 1.0 / N);
    Eigen::VectorXd r_new(N);

    PageRankResult result;

    for (int iter = 0; iter < max_iter; iter++) {
        r_new = H * r;

        // dangling node correction
        double dangling_sum = 0.0;
        for (int d : graph.dangling_nodes) {
            dangling_sum += r[d];
        }
        r_new.array() += dangling_sum / N;

        // apply damping
        r_new = p * r_new + Eigen::VectorXd::Constant(N, (1.0 - p) / N);

        double residual = (r_new - r).cwiseAbs().sum();
        result.residuals.push_back(residual);

        r = r_new;

        if (residual < tol) {
            result.iterations = iter + 1;
            std::cout << "Power iteration converged in " << result.iterations
                      << " iterations (residual: " << residual << ")" << std::endl;
            break;
        }

        if (iter == max_iter - 1) {
            result.iterations = max_iter;
            std::cout << "Power iteration reached max iterations ("
                      << max_iter << "), residual: " << residual << std::endl;
        }
    }

    result.scores = r;

    auto end = std::chrono::high_resolution_clock::now();
    result.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    return result;
}

PageRankResult pagerank_closed_form(const Graph& graph, double p) {
    auto start = std::chrono::high_resolution_clock::now();

    int N = graph.num_nodes;

    Eigen::SparseMatrix<double> H_sparse = graph.build_hyperlink_matrix();

    // dangling node correction: H_bar = H + (1/N) * e * d^T
    typedef Eigen::Triplet<double> T;
    std::vector<T> triplets;
    for (int d_node : graph.dangling_nodes) {
        for (int j = 0; j < N; j++) {
            triplets.emplace_back(j, d_node, 1.0 / N);
        }
    }
    Eigen::SparseMatrix<double> D_correction(N, N);
    D_correction.setFromTriplets(triplets.begin(), triplets.end());

    Eigen::SparseMatrix<double> H_bar = H_sparse + D_correction;

    Eigen::SparseMatrix<double> I(N, N);
    I.setIdentity();
    Eigen::SparseMatrix<double> A = I - p * H_bar;

    // solve (I - p*H_bar) * r = (1-p)/N * e
    Eigen::VectorXd b = Eigen::VectorXd::Constant(N, (1.0 - p) / N);

    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    solver.compute(A);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU decomposition failed");
    }

    PageRankResult result;
    result.scores = solver.solve(b);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU solve failed");
    }

    auto end = std::chrono::high_resolution_clock::now();
    result.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "Closed-form solution computed via SparseLU" << std::endl;

    return result;
}
