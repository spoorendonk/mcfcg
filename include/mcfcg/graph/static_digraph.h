#pragma once

// A static directed graph in forward- and reverse-star form (Ahuja, Magnanti
// and Orlin, Network Flows, 1993, sec. 2.3). Arcs are numbered in order of
// their tail, so vertex u's out-arcs are the consecutive ids
// out_begin[u] .. out_begin[u+1]-1 and arc data needs no permutation. The
// reverse star lists, per vertex, the ids of the arcs entering it, ascending.

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <utility>

#include "mcfcg/graph/static_map.h"

namespace mcfcg {

class static_digraph {
public:
    using vertex = uint32_t;
    using arc = uint32_t;

    static_digraph() = default;

    // `n` vertices and one arc tails[a] -> heads[a] per index a. The tails
    // must be non-decreasing, as the forward star numbers arcs by tail.
    template <std::ranges::forward_range Tails, std::ranges::forward_range Heads>
        requires std::convertible_to<std::ranges::range_value_t<Tails>, vertex> &&
                     std::convertible_to<std::ranges::range_value_t<Heads>, vertex>
    static_digraph(std::size_t n, Tails&& tails, Heads&& heads)
        : _tail(std::forward<Tails>(tails)),
          _head(std::forward<Heads>(heads)),
          _out_begin(n + 1, arc{0}),
          _in_begin(n + 1, arc{0}),
          _in_arcs(_head.size()) {
        assert(_tail.size() == _head.size());
        assert(std::ranges::is_sorted(_tail));
        build_forward_star();
        build_reverse_star();
    }

    [[nodiscard]] uint32_t num_vertices() const noexcept {
        return _out_begin.size() == 0 ? 0 : static_cast<uint32_t>(_out_begin.size() - 1);
    }
    [[nodiscard]] uint32_t num_arcs() const noexcept { return static_cast<uint32_t>(_head.size()); }

    [[nodiscard]] bool is_valid_vertex(vertex u) const noexcept { return u < num_vertices(); }
    [[nodiscard]] bool is_valid_arc(arc a) const noexcept { return a < num_arcs(); }

    [[nodiscard]] auto vertices() const noexcept {
        return std::views::iota(vertex{0}, num_vertices());
    }
    [[nodiscard]] auto arcs() const noexcept { return std::views::iota(arc{0}, num_arcs()); }

    // The arcs leaving u, in increasing id.
    [[nodiscard]] auto out_arcs(vertex u) const noexcept {
        assert(is_valid_vertex(u));
        return std::views::iota(_out_begin[u], _out_begin[u + 1]);
    }

    // The arcs entering u, in increasing id.
    [[nodiscard]] std::span<const arc> in_arcs(vertex u) const noexcept {
        assert(is_valid_vertex(u));
        return {_in_arcs.data() + _in_begin[u], _in_arcs.data() + _in_begin[u + 1]};
    }

    [[nodiscard]] vertex arc_source(arc a) const noexcept {
        assert(is_valid_arc(a));
        return _tail[a];
    }
    [[nodiscard]] vertex arc_target(arc a) const noexcept {
        assert(is_valid_arc(a));
        return _head[a];
    }

    template <typename T>
    [[nodiscard]] static_map<vertex, T> create_vertex_map() const {
        return static_map<vertex, T>(num_vertices());
    }
    template <typename T>
    [[nodiscard]] static_map<vertex, T> create_vertex_map(const T& value) const {
        return static_map<vertex, T>(num_vertices(), value);
    }
    template <typename T>
    [[nodiscard]] static_map<arc, T> create_arc_map() const {
        return static_map<arc, T>(num_arcs());
    }
    template <typename T>
    [[nodiscard]] static_map<arc, T> create_arc_map(const T& value) const {
        return static_map<arc, T>(num_arcs(), value);
    }

private:
    // out_begin[u+1] counts the arcs with tail at most u: a count per tail,
    // then a running sum.
    void build_forward_star() {
        for (vertex t : _tail) {
            assert(is_valid_vertex(t));
            ++_out_begin[t + 1];
        }
        for (vertex u = 0; u < num_vertices(); ++u) {
            _out_begin[u + 1] += _out_begin[u];
        }
    }

    // A counting sort of the arc ids by head: count per head, running sum to
    // the start of each head's block, then place the arcs in increasing id,
    // each at the next free slot of its head's block.
    void build_reverse_star() {
        for (vertex h : _head) {
            assert(is_valid_vertex(h));
            ++_in_begin[h + 1];
        }
        for (vertex u = 0; u < num_vertices(); ++u) {
            _in_begin[u + 1] += _in_begin[u];
        }
        static_map<vertex, arc> next(_in_begin.begin(), _in_begin.end() - 1);
        for (arc a = 0; a < num_arcs(); ++a) {
            _in_arcs[next[_head[a]]++] = a;
        }
    }

    static_map<arc, vertex> _tail;
    static_map<arc, vertex> _head;
    static_map<vertex, arc> _out_begin;  // num_vertices() + 1 entries
    static_map<vertex, arc> _in_begin;   // num_vertices() + 1 entries
    static_map<arc, arc> _in_arcs;
};

}  // namespace mcfcg
