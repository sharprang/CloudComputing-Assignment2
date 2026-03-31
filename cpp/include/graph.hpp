#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <Eigen/Sparse>

class Graph {
public:
    int num_nodes = 0;
    int num_edges = 0;

    std::vector<std::vector<int>> adj_list;
    std::vector<int> out_degree;
    std::vector<int> dangling_nodes;
    std::unordered_map<int, int> original_to_internal;
    std::vector<int> internal_to_original;

    void load_from_file(const std::string& path);
    Eigen::SparseMatrix<double> build_hyperlink_matrix() const;

private:
    int get_or_create_id(int original_id);
};
