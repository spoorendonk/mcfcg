#pragma once

// Dijkstra's label-setting method on a static_digraph with non-negative
// integer arc lengths, forward along out-arcs or backward along in-arcs, with
// an optional vertex potential that makes it A*.
//
// Written from the literature:
//   - D. B. Johnson, Priority queues with update and finding minimum spanning
//     trees, Information Processing Letters 4(3), 1975: the d-heap, with an
//     index from item to heap position for decrease-key;
//   - R. K. Ahuja, T. L. Magnanti, J. B. Orlin, Network Flows, Prentice Hall,
//     1993: sec. 2.3, the forward- and reverse-star representations; ch. 4,
//     Dijkstra's algorithm and its d-heap implementation;
//   - R. E. Tarjan, Data Structures and Network Algorithms, SIAM, 1983: the
//     labelling method, each vertex unlabelled, labelled or scanned (here
//     Unreached, InHeap, Settled).
//
// Heap ties are broken the same way throughout (strict `<` everywhere, the
// first least child on a sift down, the last item to the root on a pop), so a
// search over the same graph and lengths settles vertices in the same order
// and returns the same predecessor arcs: the pricers' columns depend on it.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "mcfcg/graph/static_digraph.h"
#include "mcfcg/graph/static_map.h"

namespace mcfcg {

// The largest distance; a sum of lengths that would pass it stops there.
inline constexpr int64_t DIST_MAX = std::numeric_limits<int64_t>::max();

// a + b, or DIST_MAX when that would overflow. Lengths, potentials and
// distances are all non-negative here.
constexpr int64_t add_saturating(int64_t a, int64_t b) noexcept {
    return (a > 0 && b > DIST_MAX - a) ? DIST_MAX : a + b;
}

template <bool Backward, typename Potential>
class shortest_path_search;

// Scratch space and result of a search, owned by the caller and reused
// across searches on one graph; one per thread. A search begins by returning
// only the vertices the previous one reached to Unreached, so a short search
// on a large graph costs what it visits, not the graph's size.
class dijkstra_workspace {
public:
    using vertex = uint32_t;
    using arc = uint32_t;
    using length_type = int64_t;

    // Tarjan's unlabelled, labelled and scanned.
    enum class Status : uint8_t { Unreached = 0, InHeap = 1, Settled = 2 };

    // The predecessor of a source.
    static constexpr arc NO_PRED = std::numeric_limits<arc>::max();

    dijkstra_workspace() = default;
    explicit dijkstra_workspace(uint32_t num_vertices) { prepare(num_vertices); }

    // Makes room for `num_vertices` vertices and clears what the last search
    // reached.
    void prepare(uint32_t num_vertices) {
        for (vertex v : _touched) {
            _status[v] = Status::Unreached;
        }
        _touched.clear();
        _heap.clear();
        if (_status.size() < num_vertices) {
            _status.resize(num_vertices, Status::Unreached);
            _dist.resize(num_vertices);
            _pred.resize(num_vertices);
            _pos.resize(num_vertices);
        }
    }

    [[nodiscard]] Status status(vertex v) const noexcept {
        assert(v < _status.size());
        return _status[v];
    }

    // The vertices the last search reached, in the order it reached them.
    [[nodiscard]] std::span<const vertex> touched() const noexcept { return _touched; }

private:
    template <bool Backward, typename Potential>
    friend class shortest_path_search;

    struct Item {
        length_type key;
        vertex v;
    };

    static constexpr std::size_t ARITY = 4;

    // Johnson's d-heap on `_heap`: item i's children are D*i+1 .. D*i+D and
    // its parent (i-1)/D, and no item's key is less than its parent's.
    // `_pos[v]` is v's index in `_heap` while v is InHeap. A sift moves a hole
    // instead of swapping, writing each displaced item once.
    void place(std::size_t i, Item item) noexcept {
        _heap[i] = item;
        _pos[item.v] = static_cast<uint32_t>(i);
    }

    void sift_up(std::size_t i, Item item) noexcept {
        while (i > 0) {
            const std::size_t parent = (i - 1) / ARITY;
            if (!(item.key < _heap[parent].key)) {
                break;
            }
            place(i, _heap[parent]);
            i = parent;
        }
        place(i, item);
    }

    void sift_down(std::size_t i, Item item) noexcept {
        const std::size_t size = _heap.size();
        for (;;) {
            const std::size_t first = (ARITY * i) + 1;
            if (first >= size) {
                break;
            }
            const std::size_t last = first + ARITY < size ? first + ARITY : size;
            std::size_t least = first;
            for (std::size_t c = first + 1; c < last; ++c) {
                if (_heap[c].key < _heap[least].key) {
                    least = c;
                }
            }
            if (!(_heap[least].key < item.key)) {
                break;
            }
            place(i, _heap[least]);
            i = least;
        }
        place(i, item);
    }

    void push(vertex v, length_type key) {
        const Item item{.key = key, .v = v};
        _heap.push_back(item);
        sift_up(_heap.size() - 1, item);
    }

    // `key` must be at most v's current key.
    void decrease(vertex v, length_type key) noexcept {
        assert(!(_heap[_pos[v]].key < key));
        sift_up(_pos[v], {.key = key, .v = v});
    }

    Item pop() noexcept {
        assert(!_heap.empty());
        const Item top = _heap.front();
        const Item last = _heap.back();
        _heap.pop_back();
        if (!_heap.empty()) {
            sift_down(0, last);
        }
        return top;
    }

    // Labels unreached vertex v with distance `dist` through `pred`.
    void reach(vertex v, length_type dist, arc pred) {
        assert(_status[v] == Status::Unreached);
        _status[v] = Status::InHeap;
        _touched.push_back(v);
        _dist[v] = dist;
        _pred[v] = pred;
    }

    std::vector<Status> _status;
    std::vector<length_type> _dist;
    std::vector<arc> _pred;
    std::vector<uint32_t> _pos;
    std::vector<vertex> _touched;
    std::vector<Item> _heap;
};

// The potential of plain Dijkstra: zero everywhere.
struct zero_potential {
    constexpr int64_t operator[](uint32_t /*v*/) const noexcept { return 0; }
};

// A vertex potential read from a map, e.g. an A* heuristic. Not owning, and
// not default-constructible, so an `astar` built without one does not compile.
class map_potential {
public:
    explicit map_potential(const static_map<uint32_t, int64_t>& values) noexcept
        : _values(&values) {}
    // It keeps a pointer, so a temporary map would dangle.
    explicit map_potential(static_map<uint32_t, int64_t>&& values) = delete;
    int64_t operator[](uint32_t v) const noexcept { return (*_values)[v]; }

private:
    const static_map<uint32_t, int64_t>* _values;
};

// One shortest-path search over `graph` by `length`, in `ws`. Forward
// (Backward = false) it follows arcs tail to head and dist(v) is the distance
// from the sources to v; backward it follows them head to tail and dist(v)
// is the distance from v to the sources.
//
// With a potential h, the heap key of a labelled vertex v is dist(v) + h(v):
// A*. h must be non-negative and consistent (h(u) <= length(a) + h(w) for
// every arc a from u to w in the search's direction); then each vertex
// settles at its exact distance and the settled keys never decrease. The
// relaxation compares distances, not keys, so a saturated key does not hide
// a shorter path.
template <bool Backward, typename Potential>
class shortest_path_search {
public:
    using vertex = uint32_t;
    using arc = uint32_t;
    using length_type = int64_t;
    using Status = dijkstra_workspace::Status;

    // Prepares `ws` for `graph`, discarding the result of its last search.
    shortest_path_search(const static_digraph& graph, const static_map<arc, length_type>& length,
                         dijkstra_workspace& ws, Potential potential = {})
        : _graph(&graph), _length(&length), _ws(&ws), _potential(potential) {
        _ws->prepare(graph.num_vertices());
    }
    // The search keeps pointers, so a temporary graph or length map would
    // dangle.
    shortest_path_search(static_digraph&& graph, const static_map<arc, length_type>& length,
                         dijkstra_workspace& ws, Potential potential = {}) = delete;
    shortest_path_search(const static_digraph& graph, static_map<arc, length_type>&& length,
                         dijkstra_workspace& ws, Potential potential = {}) = delete;

    // Starts the next search in the same workspace.
    void reset() { _ws->prepare(_graph->num_vertices()); }

    // Labels `s` with `dist`, as a source: as if one search ran from a super
    // source with an arc of that length to each (Ahuja, Magnanti, Orlin,
    // ch. 4). A source added twice keeps its smaller label.
    void add_source(vertex s, length_type dist = 0) {
        dijkstra_workspace& ws = *_ws;
        assert(ws._status[s] != Status::Settled);
        if (ws._status[s] == Status::Unreached) {
            ws.reach(s, dist, dijkstra_workspace::NO_PRED);
            ws.push(s, add_saturating(dist, _potential[s]));
        } else if (dist < ws._dist[s]) {
            ws._dist[s] = dist;
            ws._pred[s] = dijkstra_workspace::NO_PRED;
            ws.decrease(s, add_saturating(dist, _potential[s]));
        }
    }

    [[nodiscard]] bool finished() const noexcept { return _ws->_heap.empty(); }

    // The least key in the heap: the next vertex's distance in plain
    // Dijkstra, the least dist + h on the frontier in A*. With a consistent
    // potential it bounds from below the final key of every vertex not yet
    // settled, hence the distance of every one whose potential is 0.
    [[nodiscard]] length_type min_key() const noexcept {
        assert(!finished());
        return _ws->_heap.front().key;
    }

    // Settles the vertex of least key and relaxes the arcs it leaves (forward)
    // or enters (backward). Returns it and its distance.
    std::pair<vertex, length_type> settle_next() {
        dijkstra_workspace& ws = *_ws;
        const vertex u = ws.pop().v;
        ws._status[u] = Status::Settled;
        const length_type du = ws._dist[u];
        if constexpr (Backward) {
            for (arc a : _graph->in_arcs(u)) {
                relax(a, _graph->arc_source(a), du);
            }
        } else {
            for (arc a : _graph->out_arcs(u)) {
                relax(a, _graph->arc_target(a), du);
            }
        }
        return {u, du};
    }

    // Runs until every vertex reachable from the sources is settled.
    void run() {
        while (!finished()) {
            settle_next();
        }
    }

    // Runs until `remaining` of the vertices flagged in `is_target` are
    // settled, or none is left to settle. Each target settled is unflagged
    // and counted off `remaining`, so on return the flags left set are the
    // targets not settled and `remaining` is their number.
    void run_until_targets(static_map<vertex, uint8_t>& is_target, uint32_t& remaining) {
        while (remaining > 0 && !finished()) {
            const vertex v = settle_next().first;
            if (is_target[v] != 0) {
                is_target[v] = 0;
                --remaining;
            }
        }
    }

    [[nodiscard]] Status status(vertex v) const noexcept { return _ws->status(v); }
    [[nodiscard]] bool reached(vertex v) const noexcept { return status(v) != Status::Unreached; }
    [[nodiscard]] bool settled(vertex v) const noexcept { return status(v) == Status::Settled; }

    // v's distance; v must be settled.
    [[nodiscard]] length_type dist(vertex v) const noexcept {
        assert(settled(v));
        return _ws->_dist[v];
    }

    // Whether v's label came through an arc, i.e. v is reached and no source
    // whose own label stood.
    [[nodiscard]] bool has_pred(vertex v) const noexcept {
        return reached(v) && _ws->_pred[v] != dijkstra_workspace::NO_PRED;
    }

    // The arc v's label came through: into v forward, out of v backward.
    [[nodiscard]] arc pred_arc(vertex v) const noexcept {
        assert(has_pred(v));
        return _ws->_pred[v];
    }

private:
    // Offers w, at the other end of arc a from a vertex settled at distance
    // du, the distance du + length(a).
    void relax(arc a, vertex w, length_type du) {
        dijkstra_workspace& ws = *_ws;
        const Status sw = ws._status[w];
        if (sw == Status::Settled) {
            return;
        }
        const length_type dw = add_saturating(du, (*_length)[a]);
        if (sw == Status::InHeap) {
            if (dw < ws._dist[w]) {
                ws._dist[w] = dw;
                ws._pred[w] = a;
                ws.decrease(w, add_saturating(dw, _potential[w]));
            }
        } else {
            ws.reach(w, dw, a);
            ws.push(w, add_saturating(dw, _potential[w]));
        }
    }

    const static_digraph* _graph;
    const static_map<arc, length_type>* _length;
    dijkstra_workspace* _ws;
    Potential _potential;
};

// Plain Dijkstra from the sources along out-arcs.
using dijkstra = shortest_path_search<false, zero_potential>;
// Plain Dijkstra to the sources along in-arcs.
using reverse_dijkstra = shortest_path_search<true, zero_potential>;
// A* from the sources along out-arcs, keyed by dist + heuristic.
using astar = shortest_path_search<false, map_potential>;

}  // namespace mcfcg
