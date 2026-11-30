#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcfcg/instance.h"
#include "mcfcg/util/limits.h"

namespace mcfcg {

namespace {

// Breadth-first search from one source at a time, reusing its buffers: a vertex
// is reached in the current search iff its stamp equals the current round, so
// nothing is cleared between sources.
class ReachabilitySearch {
public:
    explicit ReachabilitySearch(const static_digraph& graph)
        : _graph(graph), _reached(graph.num_vertices(), 0), _pending(graph.num_vertices(), 0) {}

    // Search from `source` until every vertex of `sinks` is reached or nothing
    // is left to expand.
    void run(uint32_t source, std::span<const uint32_t> sinks) {
        ++_round;
        _queue.clear();
        uint32_t num_pending = 0;
        for (uint32_t sink : sinks) {
            if (_graph.is_valid_vertex(sink) && _pending[sink] != _round) {
                _pending[sink] = _round;
                ++num_pending;
            }
        }
        if (_graph.is_valid_vertex(source)) {
            num_pending -= visit(source);
        }
        for (size_t head = 0; head < _queue.size() && num_pending > 0; ++head) {
            for (uint32_t a : _graph.out_arcs(_queue[head])) {
                num_pending -= visit(_graph.arc_target(a));
            }
        }
    }

    [[nodiscard]] bool reached(uint32_t v) const {
        return _graph.is_valid_vertex(v) && _reached[v] == _round;
    }

private:
    // Mark `v`; returns 1 if that reached a sink for the first time, else 0.
    uint32_t visit(uint32_t v) {
        if (_reached[v] == _round) {
            return 0;
        }
        _reached[v] = _round;
        _queue.push_back(v);
        return _pending[v] == _round ? 1 : 0;
    }

    const static_digraph& _graph;
    std::vector<uint32_t> _reached;
    std::vector<uint32_t> _pending;
    std::vector<uint32_t> _queue;
    uint32_t _round = 0;
};

std::vector<uint32_t> all_sources(const Instance& inst) {
    std::vector<uint32_t> indices(inst.sources.size());
    for (uint32_t s = 0; s < indices.size(); ++s) {
        indices[s] = s;
    }
    return indices;
}

}  // namespace

std::vector<uint32_t> unreachable_commodities(const Instance& inst,
                                              std::span<const uint32_t> source_indices) {
    ReachabilitySearch search(inst.graph);
    std::vector<uint32_t> unreachable;
    std::vector<uint32_t> sinks;
    for (uint32_t s : source_indices) {
        const Source& src = inst.sources[s];
        sinks.clear();
        for (uint32_t k : src.commodity_indices) {
            sinks.push_back(inst.commodities[k].sink);
        }
        search.run(src.vertex, sinks);
        for (uint32_t k : src.commodity_indices) {
            if (!search.reached(inst.commodities[k].sink)) {
                unreachable.push_back(k);
            }
        }
    }
    std::ranges::sort(unreachable);
    return unreachable;
}

std::vector<uint32_t> unreachable_commodities(const Instance& inst) {
    return unreachable_commodities(inst, all_sources(inst));
}

void require_valid_endpoints(const Instance& inst) {
    for (size_t i = 0; i < inst.commodities.size(); ++i) {
        const Commodity& k = inst.commodities[i];
        if (!inst.graph.is_valid_vertex(k.source) || !inst.graph.is_valid_vertex(k.sink)) {
            // + 1U wraps: a file's vertex 0 was stored as 2^32 - 1 and reads as 0.
            const uint32_t bad = inst.graph.is_valid_vertex(k.source) ? k.sink : k.source;
            throw std::invalid_argument("invalid instance: commodity " + std::to_string(i + 1) +
                                        " names vertex " + std::to_string(bad + 1U) +
                                        ", but vertices are numbered from 1 to " +
                                        std::to_string(inst.graph.num_vertices()) + ".");
        }
    }
}

void require_valid_demands(const Instance& inst) {
    for (size_t i = 0; i < inst.commodities.size(); ++i) {
        const double demand = inst.commodities[i].demand;
        if (!std::isfinite(demand) || demand < 0.0) {
            // A stream, not to_string, which prints -1e-9 as -0.000000.
            std::ostringstream message;
            message << "invalid instance: commodity " << i + 1 << " has demand " << demand
                    << ", but a demand is finite and at least 0.";
            throw std::invalid_argument(message.str());
        }
    }
}

void require_connected(const Instance& inst) { require_connected(inst, all_sources(inst)); }

void require_connected(const Instance& inst, std::span<const uint32_t> source_indices) {
    uint32_t first = INF_U32;
    size_t count = 0;
    for (uint32_t k : unreachable_commodities(inst, source_indices)) {
        // No demand, nothing to route: such a commodity constrains nothing.
        if (inst.commodities[k].demand > 0.0) {
            first = std::min(first, k);
            ++count;
        }
    }
    if (count == 0) {
        return;
    }
    const Commodity& k = inst.commodities[first];
    throw std::invalid_argument(
        "infeasible instance: commodity " + std::to_string(uint64_t{first} + 1) + " (vertex " +
        std::to_string(uint64_t{k.source} + 1) + " to " + std::to_string(uint64_t{k.sink} + 1) +
        ", numbered from 1) has demand but no path from its source to its sink; " +
        std::to_string(count) + " of " + std::to_string(inst.commodities.size()) +
        " commodities are like that. mcfcg_clean writes a copy of a CommaLab instance without "
        "them.");
}

}  // namespace mcfcg
