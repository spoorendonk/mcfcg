#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mcfcg/cg/master_base.h"
#include "mcfcg/cg/path_cg.h"
#include "mcfcg/cg/tree_cg.h"
#include "mcfcg/instance.h"
#include "test_paths.h"

using mcfcg::test::write_instance;

// Four vertices, vertex 4 without arcs: commodity 1->4 is unreachable. Without
// it, 1->3 (3 units over 1->2->3) and 2->3 (2 units) cost 3 * 3 + 2 * 2 = 13.
// This is #60's instance: the tree formulation used to certify 13 for all three.
static const char* const CAPACITATED_ARCS = "1 2 1 10\n1 3 4 10\n2 3 2 10\n3 2 1 10\n";
// One capacitated arc only, so either master picks EdgeRows.
static const char* const UNCAPACITATED_ARCS = "1 2 1 -1\n1 3 4 -1\n2 3 2 -1\n3 2 1 10\n";

static mcfcg::Instance read_instance(const std::string& name, const std::string& arc_lines,
                                     const std::string& commodity_lines) {
    std::string path = mcfcg::test::unique_test_path("connectivity_" + name + ".txt");
    write_instance(path, 4, 4, 3, arc_lines, commodity_lines);
    auto inst = mcfcg::read_commalab(path);
    std::remove(path.c_str());
    return inst;
}

using Solve = mcfcg::CGResult (*)(const mcfcg::Instance&, const mcfcg::CGParams&);

static std::string error_of(Solve solve, const mcfcg::Instance& inst,
                            const mcfcg::CGParams& params) {
    try {
        (void)solve(inst, params);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

static void expect_both_refuse(const mcfcg::Instance& inst, const mcfcg::CGParams& params) {
    for (Solve solve : {mcfcg::solve_path_cg, mcfcg::solve_tree_cg}) {
        const std::string error = error_of(solve, inst, params);
        EXPECT_NE(error.find("commodity 2 (vertex 1 to 4"), std::string::npos) << error;
        EXPECT_NE(error.find("1 of 3 commodities"), std::string::npos) << error;
        EXPECT_NE(error.find("mcfcg_clean"), std::string::npos) << error;
    }
}

TEST(Connectivity, ListsUnreachableCommoditiesInIndexOrder) {
    // Grouped by source, 1->4 (index 2) comes before 2->1 (index 1).
    auto inst = read_instance("index_order", CAPACITATED_ARCS, "1 3 3\n2 1 2\n1 4 5\n");
    EXPECT_EQ(mcfcg::unreachable_commodities(inst), (std::vector<uint32_t>{1, 2}));
}

TEST(Connectivity, SourceEqualToSinkIsReachable) {
    auto inst = read_instance("self", CAPACITATED_ARCS, "4 4 1\n1 3 3\n1 3 2\n");
    EXPECT_TRUE(mcfcg::unreachable_commodities(inst).empty());
}

// A sink of two commodities, and one reached only after another: the search
// must not stop before every distinct sink is in.
TEST(Connectivity, SharedSinkAndLaterSinkAreReachable) {
    auto inst = read_instance("shared", CAPACITATED_ARCS, "1 2 1\n1 2 1\n1 3 1\n");
    EXPECT_TRUE(mcfcg::unreachable_commodities(inst).empty());
}

TEST(Connectivity, VertexOutsideTheGraphIsUnreachable) {
    auto inst = read_instance("outside", CAPACITATED_ARCS, "1 9 1\n9 1 1\n1 3 1\n");
    EXPECT_EQ(mcfcg::unreachable_commodities(inst), (std::vector<uint32_t>{0, 1}));
}

TEST(Connectivity, DisconnectedInstanceIsAnErrorInBothFormulationsAndSlackModes) {
    const std::vector<std::pair<const char*, mcfcg::SlackMode>> cases = {
        {CAPACITATED_ARCS, mcfcg::SlackMode::CommodityRows},
        {UNCAPACITATED_ARCS, mcfcg::SlackMode::EdgeRows}};
    for (const auto& [arcs, mode] : cases) {
        auto inst = read_instance("error", arcs, "1 3 3\n1 4 5\n2 3 2\n");
        const uint32_t capacitated = mcfcg::count_capacitated_arcs(inst);
        EXPECT_EQ(
            mcfcg::select_slack_mode(capacitated, static_cast<uint32_t>(inst.commodities.size())),
            mode);
        EXPECT_EQ(mcfcg::select_slack_mode(capacitated, static_cast<uint32_t>(inst.sources.size())),
                  mode);
        expect_both_refuse(inst, {});
        // A bound that stops searches early, and cols capped per iteration.
        expect_both_refuse(inst,
                           {.strategy = mcfcg::CGStrategy::PricerHeavy, .bounded_pricing = true});
        expect_both_refuse(inst, {.num_threads = 4});
    }
}

// Without the warm start there is no full pricing sweep to take the
// unreachable sinks from. CommodityRows only: EdgeRows refuses to run cold.
TEST(Connectivity, DisconnectedInstanceIsAnErrorWithoutWarmStart) {
    auto inst = read_instance("cold", CAPACITATED_ARCS, "1 3 3\n1 4 5\n2 3 2\n");
    expect_both_refuse(inst, {.warm_start = false});
}

// Nothing to route, so the instance is feasible and solves, in both modes.
TEST(Connectivity, UnreachableCommodityWithoutDemandStillSolves) {
    for (const char* arcs : {CAPACITATED_ARCS, UNCAPACITATED_ARCS}) {
        auto inst = read_instance("zero_demand", arcs, "1 3 3\n1 4 0\n2 3 2\n");
        ASSERT_EQ(mcfcg::unreachable_commodities(inst), (std::vector<uint32_t>{1}));
        for (auto* solve : {mcfcg::solve_path_cg, mcfcg::solve_tree_cg}) {
            const mcfcg::CGResult result = solve(inst, {});
            EXPECT_TRUE(result.optimal);
            EXPECT_NEAR(result.objective, 13.0, 1e-3);
        }
    }
}
