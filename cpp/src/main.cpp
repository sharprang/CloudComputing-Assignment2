#include <iostream>
#include <fstream>
#include <cmath>
#include <numeric>
#include <algorithm>
#include "graph.hpp"
#include "pagerank.hpp"
#include "utils.hpp"

using namespace std;
using namespace Eigen;

int main(int argc, char* argv[]) {
    Config cfg = parse_args(argc, argv);

    cout << "=== PageRank Calculator ===" << endl;
    cout << "Dataset:  " << cfg.dataset_path << endl;
    cout << "Damping:  " << cfg.damping << endl;
    cout << "Method:   " << cfg.method << endl;
    cout << endl;

    Graph graph;
    graph.load_from_file(cfg.dataset_path);

    PageRankResult power_result, closed_result;

    if (cfg.method == "power" || cfg.method == "both") {
        cout << "\n--- Power Iteration ---" << endl;
        power_result = pagerank_power_iteration(graph, cfg.damping);
        cout << "Time: " << power_result.elapsed_ms << " ms" << endl;
        cout << "Sum of scores: " << power_result.scores.sum() << endl;
        print_top_k(power_result.scores, graph, cfg.top_k);

        string out_path = cfg.output_path;
        if (cfg.method == "both") {
            size_t dot = out_path.rfind('.');
            if (dot != string::npos)
                out_path = out_path.substr(0, dot) + "_power" + out_path.substr(dot);
        }
        save_scores_csv(out_path, power_result.scores, graph);

        string res_path = out_path.substr(0, out_path.rfind('.')) + "_residuals.csv";
        ofstream res_file(res_path);
        res_file << "iteration,residual\n";
        for (size_t i = 0; i < power_result.residuals.size(); i++) {
            res_file << i + 1 << "," << power_result.residuals[i] << "\n";
        }
        res_file.close();
        cout << "Residuals saved to " << res_path << endl;
    }

    if (cfg.method == "closed" || cfg.method == "both") {
        cout << "\n--- Closed-Form Solution ---" << endl;
        closed_result = pagerank_closed_form(graph, cfg.damping);
        cout << "Time: " << closed_result.elapsed_ms << " ms" << endl;
        cout << "Sum of scores: " << closed_result.scores.sum() << endl;
        print_top_k(closed_result.scores, graph, cfg.top_k);

        string out_path = cfg.output_path;
        if (cfg.method == "both") {
            size_t dot = out_path.rfind('.');
            if (dot != string::npos)
                out_path = out_path.substr(0, dot) + "_closed" + out_path.substr(dot);
        }
        save_scores_csv(out_path, closed_result.scores, graph);
    }

    if (cfg.method == "both") {
        cout << "\n--- Comparison ---" << endl;
        VectorXd diff = (power_result.scores - closed_result.scores).cwiseAbs();
        cout << "Max absolute error:  " << diff.maxCoeff() << endl;
        cout << "Mean absolute error: " << diff.mean() << endl;
        cout << "L2 norm error:       " << diff.norm() << endl;

        auto get_top = [](const VectorXd& s, int k) {
            vector<int> idx(s.size());
            iota(idx.begin(), idx.end(), 0);
            sort(idx.begin(), idx.end(),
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
        cout << "Top-10 rank agreement: " << agreement << "/10" << endl;
    }

    return 0;
}
