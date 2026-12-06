#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

// Binary min-cut for one alpha-expansion move. The Python caller converts
// Potts pairwise terms into nonnegative unary terms and undirected edges.
class Dinic {
public:
    struct Arc { int to, reverse; double capacity; };
    explicit Dinic(int nodes) : graph(nodes), level(nodes), cursor(nodes) {}

    void add_arc(int from, int to, double capacity) {
        Arc a{to, static_cast<int>(graph[to].size()), capacity};
        Arc b{from, static_cast<int>(graph[from].size()), 0.0};
        graph[from].push_back(a);
        graph[to].push_back(b);
    }

    void add_undirected(int a, int b, double capacity) {
        add_arc(a, b, capacity);
        add_arc(b, a, capacity);
    }

    void max_flow(int source, int sink) {
        while (build_level(source, sink)) {
            std::fill(cursor.begin(), cursor.end(), 0);
            while (push(source, sink, std::numeric_limits<double>::infinity()) > 1e-10) {}
        }
    }

    std::vector<uint8_t> reachable(int source) const {
        std::vector<uint8_t> seen(graph.size(), 0);
        std::queue<int> queue;
        queue.push(source);
        seen[source] = 1;
        while (!queue.empty()) {
            int here = queue.front();
            queue.pop();
            for (const Arc& arc : graph[here]) {
                if (arc.capacity > 1e-10 && !seen[arc.to]) {
                    seen[arc.to] = 1;
                    queue.push(arc.to);
                }
            }
        }
        return seen;
    }

private:
    std::vector<std::vector<Arc>> graph;
    std::vector<int> level, cursor;

    bool build_level(int source, int sink) {
        std::fill(level.begin(), level.end(), -1);
        std::queue<int> queue;
        level[source] = 0;
        queue.push(source);
        while (!queue.empty()) {
            int here = queue.front();
            queue.pop();
            for (const Arc& arc : graph[here]) {
                if (arc.capacity > 1e-10 && level[arc.to] < 0) {
                    level[arc.to] = level[here] + 1;
                    queue.push(arc.to);
                }
            }
        }
        return level[sink] >= 0;
    }

    double push(int here, int sink, double available) {
        if (here == sink) return available;
        for (int& i = cursor[here]; i < static_cast<int>(graph[here].size()); ++i) {
            Arc& arc = graph[here][i];
            if (arc.capacity <= 1e-10 || level[arc.to] != level[here] + 1) continue;
            double sent = push(arc.to, sink, std::min(available, arc.capacity));
            if (sent > 1e-10) {
                arc.capacity -= sent;
                graph[arc.to][arc.reverse].capacity += sent;
                return sent;
            }
        }
        return 0.0;
    }
};

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

EXPORT int binary_cut(int nodes, int edges, const double* keep_cost,
                      const double* switch_cost, const int32_t* edge_from,
                      const int32_t* edge_to, const double* edge_weight,
                      uint8_t* switch_label) {
    if (nodes <= 0 || edges < 0 || !keep_cost || !switch_cost ||
        !edge_from || !edge_to || !edge_weight || !switch_label) return 1;
    int source = nodes, sink = nodes + 1;
    Dinic cut(nodes + 2);
    for (int i = 0; i < nodes; ++i) {
        if (keep_cost[i] < 0 || switch_cost[i] < 0) return 2;
        cut.add_arc(source, i, switch_cost[i]);
        cut.add_arc(i, sink, keep_cost[i]);
    }
    for (int k = 0; k < edges; ++k) {
        if (edge_from[k] < 0 || edge_from[k] >= nodes ||
            edge_to[k] < 0 || edge_to[k] >= nodes || edge_weight[k] < 0) return 3;
        if (edge_weight[k] > 0) cut.add_undirected(edge_from[k], edge_to[k], edge_weight[k]);
    }
    cut.max_flow(source, sink);
    auto on_source = cut.reachable(source);
    for (int i = 0; i < nodes; ++i) switch_label[i] = !on_source[i];
    return 0;
}
