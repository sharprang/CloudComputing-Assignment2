#include <iostream>
#include <fstream>
#include <cmath>
#include <numeric>
#include <algorithm>
#include "graph.hpp"
#include "pagerank.hpp"
#include "utils.hpp"

int main(int argc, char* argv[]) {
    Config cfg = parse_args(argc, argv);

    std::cout << "=== PageRank Calculator ===" << std::endl;
    std::cout << "Dataset:  " << cfg.dataset_path << std::endl;
    std::cout << "Damping:  " << cfg.damping << std::endl;
    std::cout << "Method:   " << cfg.method << std::endl;
    std::cout << std::endl;

    Graph graph;
    graph.load_from_file(cfg.dataset_path);

    PageRankResult power_result, closed_result;

    if (cfg.method == "power" || cfg.method == "both") {
        std::cout << "\n--- Power Iteration ---" << std::endl;
        power_result = pagerank_power_iteration(graph, cfg.damping);
        std::cout << "Time: " << power_result.elapsed_ms << " ms" << std::endl;
        std::cout << "Sum of scores: " << power_result.scores.sum() << std::endl;
        print_top_k(power_result.scores, graph, cfg.top_k);

        std::string out_path = cfg.output_path;
        if (cfg.method == "both") {
            size_t dot = out_path.rfind('.');
            if (dot != std::string::npos)
                out_path = out_path.substr(0, dot) + "_power" + out_path.substr(dot);
        }
        save_scores_csv(out_path, power_result.scores, graph);

        std::string res_path = out_path.substr(0, out_path.rfind('.')) + "_residuals.csv";
        std::ofstream res_file(res_path);
        res_file << "iteration,residual\n";
        for (size_t i = 0; i < power_result.residuals.size(); i++) {
            res_file << i + 1 << "," << power_result.residuals[i] << "\n";
        }
        res_file.close();
        std::cout << "Residuals saved to " << res_path << std::endl;
    }

    if (cfg.method == "closed" || cfg.method == "both") {
        std::cout << "\n--- Closed-Form Solution ---" << std::endl;
        closed_result = pagerank_closed_form(graph, cfg.damping);
        std::cout << "Time: " << closed_result.elapsed_ms << " ms" << std::endl;
        std::cout << "Sum of scores: " << closed_result.scores.sum() << std::endl;
        print_top_k(closed_result.scores, graph, cfg.top_k);

        std::string out_path = cfg.output_path;
        if (cfg.method == "both") {
            size_t dot = out_path.rfind('.');
            if (dot != std::string::npos)
                out_path = out_path.substr(0, dot) + "_closed" + out_path.substr(dot);
        }
        save_scores_csv(out_path, closed_result.scores, graph);
    }

    if (cfg.method == "both") {
        std::cout << "\n--- Comparison ---" << std::endl;
        Eigen::VectorXd diff = (power_result.scores - closed_result.scores).cwiseAbs();
        std::cout << "Max absolute error:  " << diff.maxCoeff() << std::endl;
        std::cout << "Mean absolute error: " << diff.mean() << std::endl;
        std::cout << "L2 norm error:       " << diff.norm() << std::endl;

        auto get_top = [](const Eigen::VectorXd& s, int k) {
            std::vector<int> idx(s.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(),
                      [&s](int a, int b) { return s[a] > s[b]; });
            idx.resize(k);
            return idx;
        };
        auto top_power = get_top(power_result.scores, 10);
        auto top_closed = get_top(closed_result.scores, 10);

        int agreement = 0;
        for (int i = 0; i < 10; i++) {
            if (top_power[i] == top_closed[i]) agreement++;
        }
        std::cout << "Top-10 rank agreement: " << agreement << "/10" << std::endl;
    }

    return 0;
}
