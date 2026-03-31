#include "utils.hpp"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cstring>

Config parse_args(int argc, char* argv[]) {
    Config cfg;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) {
            cfg.dataset_path = argv[++i];
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (std::strcmp(argv[i], "--damping") == 0 && i + 1 < argc) {
            cfg.damping = std::stod(argv[++i]);
        } else if (std::strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
            cfg.method = argv[++i];
        } else if (std::strcmp(argv[i], "--topk") == 0 && i + 1 < argc) {
            cfg.top_k = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            std::exit(0);
        }
    }

    if (cfg.dataset_path.empty()) {
        std::cerr << "Error: --dataset is required\n";
        print_usage(argv[0]);
        std::exit(1);
    }

    return cfg;
}

void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [options]\n"
              << "Options:\n"
              << "  --dataset <path>    Path to edge-list file (required)\n"
              << "  --output <path>     Output CSV path (default: output.csv)\n"
              << "  --damping <float>   Damping factor p (default: 0.85)\n"
              << "  --method <str>      power, closed, or both (default: power)\n"
              << "  --topk <int>        Print top-k nodes (default: 20)\n"
              << "  -h, --help          Show this help\n";
}

void save_scores_csv(const std::string& path,
                     const Eigen::VectorXd& scores,
                     const Graph& graph) {
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open output file: " + path);
    }

    out << "node_id,pagerank\n";
    for (int i = 0; i < graph.num_nodes; i++) {
        out << graph.internal_to_original[i] << "," << scores[i] << "\n";
    }
    out.close();
    std::cout << "Scores saved to " << path << std::endl;
}

void print_top_k(const Eigen::VectorXd& scores, const Graph& graph, int k) {
    std::vector<int> indices(graph.num_nodes);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [&scores](int a, int b) { return scores[a] > scores[b]; });

    k = std::min(k, graph.num_nodes);
    std::cout << "\nTop " << k << " nodes by PageRank:\n";
    std::cout << "Rank\tNodeID\t\tPageRank\n";
    std::cout << "----\t------\t\t--------\n";
    for (int i = 0; i < k; i++) {
        int idx = indices[i];
        std::cout << (i + 1) << "\t"
                  << graph.internal_to_original[idx] << "\t\t"
                  << scores[idx] << "\n";
    }
}
