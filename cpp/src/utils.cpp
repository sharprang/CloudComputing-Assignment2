#include "utils.hpp"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cstring>

using namespace std;
using namespace Eigen;

Config parse_args(int argc, char* argv[]) {
    Config cfg;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) {
            cfg.dataset_path = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (strcmp(argv[i], "--damping") == 0 && i + 1 < argc) {
            cfg.damping = stod(argv[++i]);
        } else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) {
            cfg.method = argv[++i];
        } else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) {
            cfg.top_k = stoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            exit(0);
        }
    }

    if (cfg.dataset_path.empty()) {
        cerr << "Error: --dataset is required\n";
        print_usage(argv[0]);
        exit(1);
    }

    return cfg;
}

void print_usage(const char* program_name) {
    cout << "Usage: " << program_name << " [options]\n"
         << "Options:\n"
         << "  --dataset <path>    Path to edge-list file (required)\n"
         << "  --output <path>     Output CSV path (default: output.csv)\n"
         << "  --damping <float>   Damping factor p (default: 0.85)\n"
         << "  --method <str>      power, closed, or both (default: power)\n"
         << "  --topk <int>        Print top-k nodes (default: 20)\n"
         << "  -h, --help          Show this help\n";
}

void save_scores_csv(const string& path,
                     const VectorXd& scores,
                     const Graph& graph) {
    ofstream out(path);
    if (!out.is_open()) {
        throw runtime_error("Cannot open output file: " + path);
    }

    out << "node_id,pagerank\n";
    for (int i = 0; i < graph.num_nodes; i++) {
        out << graph.internal_to_original[i] << "," << scores[i] << "\n";
    }
    out.close();
    cout << "Scores saved to " << path << endl;
}

void print_top_k(const VectorXd& scores, const Graph& graph, int k) {
    vector<int> indices(graph.num_nodes);
    iota(indices.begin(), indices.end(), 0);
    sort(indices.begin(), indices.end(),
         [&scores](int a, int b) { return scores[a] > scores[b]; });

    k = min(k, graph.num_nodes);
    cout << "\nTop " << k << " nodes by PageRank:\n";
    cout << "Rank\tNodeID\t\tPageRank\n";
    cout << "----\t------\t\t--------\n";
    for (int i = 0; i < k; i++) {
        int idx = indices[i];
        cout << (i + 1) << "\t"
             << graph.internal_to_original[idx] << "\t\t"
             << scores[idx] << "\n";
    }
}
