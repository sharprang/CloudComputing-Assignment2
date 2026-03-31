#include "graph.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>

int Graph::get_or_create_id(int original_id) {
    auto it = original_to_internal.find(original_id);
    if (it != original_to_internal.end()) {
        return it->second;
    }
    int new_id = static_cast<int>(internal_to_original.size());
    original_to_internal[original_id] = new_id;
    internal_to_original.push_back(original_id);
    return new_id;
}

void Graph::load_from_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    std::vector<std::pair<int, int>> edges;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        int from_id, to_id;
        if (iss >> from_id >> to_id) {
            int u = get_or_create_id(from_id);
            int v = get_or_create_id(to_id);
            edges.emplace_back(u, v);
        }
    }

    num_nodes = static_cast<int>(internal_to_original.size());
    num_edges = static_cast<int>(edges.size());

    adj_list.resize(num_nodes);
    out_degree.resize(num_nodes, 0);
    for (auto& [u, v] : edges) {
        adj_list[u].push_back(v);
        out_degree[u]++;
    }

    for (int i = 0; i < num_nodes; i++) {
        if (out_degree[i] == 0) {
            dangling_nodes.push_back(i);
        }
    }

    std::cout << "Loaded graph: " << num_nodes << " nodes, "
              << num_edges << " edges, "
              << dangling_nodes.size() << " dangling nodes" << std::endl;
}

Eigen::SparseMatrix<double> Graph::build_hyperlink_matrix() const {
    // H[j][i] = 1/out_degree(i) if edge i->j exists
    typedef Eigen::Triplet<double> T;
    std::vector<T> triplets;
    triplets.reserve(num_edges);

    for (int i = 0; i < num_nodes; i++) {
        if (out_degree[i] == 0) continue;  // dangling node, skip
        double weight = 1.0 / out_degree[i];
        for (int j : adj_list[i]) {
            triplets.emplace_back(j, i, weight);  // H[j][i]
        }
    }

    Eigen::SparseMatrix<double> H(num_nodes, num_nodes);
    H.setFromTriplets(triplets.begin(), triplets.end());
    return H;
}
