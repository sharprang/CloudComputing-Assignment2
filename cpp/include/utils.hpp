#pragma once
#include <string>
#include <Eigen/Dense>
#include "graph.hpp"

struct Config {
    std::string dataset_path;
    std::string output_path = "output.csv";
    double damping = 0.85;
    std::string method = "power";
    int top_k = 20;
};

Config parse_args(int argc, char* argv[]);
void print_usage(const char* program_name);
void save_scores_csv(const std::string& path,
                     const Eigen::VectorXd& scores,
                     const Graph& graph);
void print_top_k(const Eigen::VectorXd& scores, const Graph& graph, int k);
