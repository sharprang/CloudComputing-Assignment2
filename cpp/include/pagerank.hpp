#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "graph.hpp"
#include <vector>

struct PageRankResult {
    Eigen::VectorXd scores;
    int iterations = 0;
    double elapsed_ms = 0.0;
    std::vector<double> residuals;
};

PageRankResult pagerank_power_iteration(
    const Graph& graph, double p = 0.85, double tol = 1e-8, int max_iter = 200);

PageRankResult pagerank_closed_form(const Graph& graph, double p = 0.85);
