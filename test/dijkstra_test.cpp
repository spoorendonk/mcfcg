#include "mcfcg/graph/dijkstra.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <vector>

#include "mcfcg/graph/static_digraph_builder.h"

namespace {

using mcfcg::dijkstra_workspace;

// Diamond graph with costs: 0→1(1), 0→2(4), 1→3(6), 2→3(1)
// Shortest path 0→3: 0→2→3 with cost 5
class DijkstraTest : public ::testing::Test {
protected:
    mcfcg::static_digraph graph;
    mcfcg::static_map<uint32_t, int64_t> lengths;
    dijkstra_workspace ws;

    void SetUp() override {
        mcfcg::static_digraph_builder<int64_t> builder(4);
        builder.add_arc(0, 1, 1);
        builder.add_arc(0, 2, 4);
        builder.add_arc(1, 3, 6);
        builder.add_arc(2, 3, 1);
        auto [g, len] = builder.build();
        graph = std::move(g);
        lengths = std::move(len);
        ws = dijkstra_workspace(graph.num_vertices());
    }
};

TEST_F(DijkstraTest, ShortestDistances) {
    mcfcg::dijkstra d(graph, lengths, ws);
    d.add_source(0);
    d.run();

    for (uint32_t v = 0; v < 4; ++v) {
        EXPECT_TRUE(d.settled(v));
    }
    EXPECT_EQ(d.dist(0), 0);
    EXPECT_EQ(d.dist(1), 1);
    EXPECT_EQ(d.dist(2), 4);
    EXPECT_EQ(d.dist(3), 5);  // 0→2→3
}

TEST_F(DijkstraTest, ShortestPaths) {
    mcfcg::dijkstra d(graph, lengths, ws);
    d.add_source(0);
    d.run();

    std::vector<uint32_t> path;
    uint32_t v = 3;
    while (d.has_pred(v)) {
        uint32_t a = d.pred_arc(v);
        path.push_back(a);
        v = graph.arc_source(a);
    }
    EXPECT_EQ(v, 0U);
    ASSERT_EQ(path.size(), 2U);
    EXPECT_EQ(graph.arc_source(path[0]), 2U);  // 2→3, then 0→2
    EXPECT_EQ(graph.arc_source(path[1]), 0U);
}

TEST_F(DijkstraTest, SettlesInDistanceOrder) {
    mcfcg::dijkstra d(graph, lengths, ws);
    d.add_source(0);
    // (min_key before the settle, vertex settled, its distance)
    std::vector<std::tuple<int64_t, uint32_t, int64_t>> seen;
    while (!d.finished()) {
        const int64_t key = d.min_key();
        auto [u, du] = d.settle_next();
        seen.emplace_back(key, u, du);
    }
    const std::vector<std::tuple<int64_t, uint32_t, int64_t>> expected = {
        {0, 0, 0}, {1, 1, 1}, {4, 2, 4}, {5, 3, 5}};
    EXPECT_EQ(seen, expected);
}

TEST_F(DijkstraTest, ResetForgetsTheLastSearch) {
    mcfcg::dijkstra d(graph, lengths, ws);
    d.add_source(0);
    d.run();
    EXPECT_EQ(d.dist(3), 5);

    d.reset();
    d.add_source(1);
    d.run();
    EXPECT_EQ(d.dist(3), 6);
    EXPECT_FALSE(d.reached(0));
    EXPECT_FALSE(d.reached(2));

    // A new search in the same workspace starts clean as well.
    mcfcg::dijkstra fresh(graph, lengths, ws);
    EXPECT_FALSE(fresh.reached(1));
    EXPECT_FALSE(fresh.reached(3));
}

TEST_F(DijkstraTest, BackwardGivesDistancesToTheSource) {
    mcfcg::reverse_dijkstra d(graph, lengths, ws);
    d.add_source(3);
    d.run();
    EXPECT_EQ(d.dist(3), 0);
    EXPECT_EQ(d.dist(2), 1);
    EXPECT_EQ(d.dist(1), 6);
    EXPECT_EQ(d.dist(0), 5);  // 0→2→3
    // Backward, the predecessor arc leaves the vertex.
    EXPECT_EQ(graph.arc_source(d.pred_arc(0)), 0U);
    EXPECT_EQ(graph.arc_target(d.pred_arc(0)), 2U);
}

TEST_F(DijkstraTest, SeveralSourcesActAsOneSuperSource) {
    mcfcg::dijkstra d(graph, lengths, ws);
    d.add_source(1, 0);
    d.add_source(2, 3);
    d.add_source(2, 2);  // a second, smaller label for the same source wins
    d.run();
    EXPECT_FALSE(d.reached(0));
    EXPECT_EQ(d.dist(2), 2);
    EXPECT_EQ(d.dist(3), 3);  // via 2: 2 + 1 < 0 + 6
    EXPECT_FALSE(d.has_pred(1));
    EXPECT_FALSE(d.has_pred(2));
    EXPECT_EQ(graph.arc_source(d.pred_arc(3)), 2U);
}

TEST_F(DijkstraTest, RunUntilTargetsStopsAtTheLastOne) {
    mcfcg::dijkstra d(graph, lengths, ws);
    d.add_source(0);
    auto is_target = graph.create_vertex_map<bool>(false);
    is_target[2] = true;
    uint32_t remaining = 1;
    d.run_until_targets(is_target, remaining);
    EXPECT_EQ(remaining, 0U);
    EXPECT_FALSE(is_target[2]);
    EXPECT_TRUE(d.settled(2));
    EXPECT_FALSE(d.settled(3));  // dist 5 > 4: never reached the heap's top
}

TEST(Dijkstra, LengthsSaturateInsteadOfOverflowing) {
    mcfcg::static_digraph_builder<int64_t> builder(3);
    builder.add_arc(0, 1, mcfcg::DIST_MAX - 1);
    builder.add_arc(1, 2, 5);
    auto [g, len] = builder.build();
    dijkstra_workspace ws(g.num_vertices());
    mcfcg::dijkstra d(g, len, ws);
    d.add_source(0);
    d.run();
    EXPECT_EQ(d.dist(1), mcfcg::DIST_MAX - 1);
    EXPECT_EQ(d.dist(2), mcfcg::DIST_MAX);
}

TEST(Dijkstra, WorkspaceGrowsToALargerGraph) {
    mcfcg::static_digraph_builder<int64_t> small(2);
    small.add_arc(0, 1, 1);
    auto [g1, l1] = small.build();
    mcfcg::static_digraph_builder<int64_t> large(5);
    large.add_arc(0, 4, 7);
    auto [g2, l2] = large.build();

    dijkstra_workspace ws;
    mcfcg::dijkstra d1(g1, l1, ws);
    d1.add_source(0);
    d1.run();
    EXPECT_EQ(d1.dist(1), 1);
    mcfcg::dijkstra d2(g2, l2, ws);
    d2.add_source(0);
    d2.run();
    EXPECT_EQ(d2.dist(4), 7);
    EXPECT_FALSE(d2.reached(1));
}

// A pseudo-random graph with many equal lengths, so that the order in which
// equal keys leave the heap decides the predecessor arcs. Built without the
// builder, whose std::sort may order equal tails differently per standard
// library.
struct TieGraph {
    mcfcg::static_digraph graph;
    mcfcg::static_map<uint32_t, int64_t> length;
    mcfcg::static_digraph reversed;
    mcfcg::static_map<uint32_t, int64_t> reversed_length;
};

TieGraph make_tie_graph() {
    constexpr uint32_t num_vertices = 3000;
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    auto next = [&state]() {
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 33);
    };
    std::vector<uint32_t> tails;
    std::vector<uint32_t> heads;
    std::vector<int64_t> lengths;
    for (uint32_t u = 0; u < num_vertices; ++u) {
        const uint32_t degree = next() % 7;
        for (uint32_t j = 0; j < degree; ++j) {
            tails.push_back(u);
            heads.push_back(next() % num_vertices);
            lengths.push_back(next() % 4);
        }
    }
    std::vector<uint32_t> order(tails.size());
    std::ranges::iota(order, 0U);
    std::ranges::stable_sort(order, {}, [&heads](uint32_t a) { return heads[a]; });
    std::vector<uint32_t> rtails;
    std::vector<uint32_t> rheads;
    std::vector<int64_t> rlengths;
    for (uint32_t a : order) {
        rtails.push_back(heads[a]);
        rheads.push_back(tails[a]);
        rlengths.push_back(lengths[a]);
    }
    return {.graph = mcfcg::static_digraph(num_vertices, tails, heads),
            .length = mcfcg::static_map<uint32_t, int64_t>(lengths),
            .reversed = mcfcg::static_digraph(num_vertices, rtails, rheads),
            .reversed_length = mcfcg::static_map<uint32_t, int64_t>(rlengths)};
}

struct Fnv1a {
    uint64_t h = 0xcbf29ce484222325ULL;
    void add(uint64_t x) {
        for (int i = 0; i < 8; ++i) {
            h ^= (x >> (8 * i)) & 0xffU;
            h *= 0x100000001b3ULL;
        }
    }
};

// A consistent A* potential: each vertex's distance to vertex `target`,
// 2^40 where it has none.
mcfcg::static_map<uint32_t, int64_t> potential_to(const TieGraph& tg, uint32_t target) {
    dijkstra_workspace ws(tg.reversed.num_vertices());
    mcfcg::dijkstra d(tg.reversed, tg.reversed_length, ws);
    d.add_source(target);
    d.run();
    auto h = tg.graph.create_vertex_map<int64_t>(int64_t{1} << 40);
    for (uint32_t v : tg.graph.vertices()) {
        if (d.settled(v)) {
            h[v] = d.dist(v);
        }
    }
    return h;
}

// The settle order and the predecessor arcs, which equal keys make depend on
// the heap's tie-breaking, pinned against the implementation this one
// replaced (#52): the pricers' columns follow them, and the replacement had to
// leave every result unchanged. A change to the heap that fails this changes
// which of several equally short paths the pricers return.
TEST(DijkstraTies, SettleOrderGolden) {
    const TieGraph tg = make_tie_graph();
    dijkstra_workspace ws(tg.graph.num_vertices());

    Fnv1a plain;
    {
        mcfcg::dijkstra d(tg.graph, tg.length, ws);
        d.add_source(0);
        while (!d.finished()) {
            auto [v, dv] = d.settle_next();
            plain.add(v);
            plain.add(static_cast<uint64_t>(dv));
        }
        for (uint32_t v : tg.graph.vertices()) {
            plain.add(d.has_pred(v) ? d.pred_arc(v) : dijkstra_workspace::NO_PRED);
        }
    }

    const auto h = potential_to(tg, 17);
    Fnv1a astar;
    {
        mcfcg::astar d(tg.graph, tg.length, ws, mcfcg::map_potential{&h});
        d.add_source(0);
        while (!d.finished()) {
            astar.add(static_cast<uint64_t>(d.min_key()));
            auto [v, dv] = d.settle_next();
            astar.add(v);
            astar.add(static_cast<uint64_t>(dv));
        }
        for (uint32_t v : tg.graph.vertices()) {
            astar.add(d.has_pred(v) ? d.pred_arc(v) : dijkstra_workspace::NO_PRED);
        }
    }

    // Computed with the replaced implementation at 425f9cf (8910 arcs).
    EXPECT_EQ(tg.graph.num_arcs(), 8910U);
    EXPECT_EQ(plain.h, 0xffc84189544a005eULL);
    EXPECT_EQ(astar.h, 0xee12336160012a59ULL);
}

// Backward search equals forward search on the reversed graph.
TEST(DijkstraTies, BackwardAgreesWithForwardOnTheReversedGraph) {
    const TieGraph tg = make_tie_graph();
    const uint32_t n = tg.graph.num_vertices();
    dijkstra_workspace ws_a(n);
    dijkstra_workspace ws_b(n);

    mcfcg::reverse_dijkstra back(tg.graph, tg.length, ws_a);
    back.add_source(17);
    back.run();
    mcfcg::dijkstra fwd_rev(tg.reversed, tg.reversed_length, ws_b);
    fwd_rev.add_source(17);
    fwd_rev.run();
    // -1 for a vertex the search did not settle.
    auto distances = [n](const auto& search) {
        std::vector<int64_t> d(n, -1);
        for (uint32_t v = 0; v < n; ++v) {
            if (search.settled(v)) {
                d[v] = search.dist(v);
            }
        }
        return d;
    };
    EXPECT_EQ(distances(back), distances(fwd_rev));
}

// A* with a consistent potential settles every vertex at its plain-Dijkstra
// distance, with keys that never decrease.
TEST(DijkstraTies, AstarAgreesWithDijkstra) {
    const TieGraph tg = make_tie_graph();
    const uint32_t n = tg.graph.num_vertices();
    dijkstra_workspace ws_a(n);
    dijkstra_workspace ws_b(n);

    const auto h = potential_to(tg, 17);
    mcfcg::dijkstra plain(tg.graph, tg.length, ws_a);
    plain.add_source(0);
    plain.run();
    mcfcg::astar star(tg.graph, tg.length, ws_b, mcfcg::map_potential{&h});
    star.add_source(0);
    int64_t last_key = 0;
    uint32_t key_decreases = 0;
    uint32_t wrong_dist = 0;
    uint32_t num_settled = 0;
    while (!star.finished()) {
        key_decreases += star.min_key() < last_key ? 1 : 0;
        last_key = star.min_key();
        auto [v, dv] = star.settle_next();
        wrong_dist += dv != plain.dist(v) ? 1 : 0;
        ++num_settled;
    }
    EXPECT_EQ(key_decreases, 0U);
    EXPECT_EQ(wrong_dist, 0U);
    EXPECT_EQ(num_settled, static_cast<uint32_t>(ws_a.touched().size()));
}

}  // namespace
