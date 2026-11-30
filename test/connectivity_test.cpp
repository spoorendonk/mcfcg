#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mcfcg/cg/master_base.h"
#include "mcfcg/cg/path_cg.h"
#include "mcfcg/cg/pricer.h"
#include "mcfcg/cg/tree_cg.h"
#include "mcfcg/cg/tree_pricer.h"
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
        // Neither the strategy, the bound nor the pool may disturb the check.
        expect_both_refuse(inst,
                           {.strategy = mcfcg::CGStrategy::PricerHeavy, .bounded_pricing = true});
        expect_both_refuse(inst, {.num_threads = 4});
    }
}

// Vertex 5 and 9 are past the end and 0 is a 0-based file: the pricer indexes by
// them unchecked, so the refusal has to come before it, whatever the demand.
TEST(Connectivity, VertexOutsideTheGraphIsRefusedByBothFormulations) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"5 2 5", "vertex 5"}, {"1 9 5", "vertex 9"}, {"1 0 5", "vertex 0"}, {"1 5 0", "vertex 5"}};
    for (const auto& [commodity, vertex] : cases) {
        auto inst =
            read_instance("bad_vertex", CAPACITATED_ARCS, "1 3 3\n" + commodity + "\n2 3 2\n");
        for (Solve solve : {mcfcg::solve_path_cg, mcfcg::solve_tree_cg}) {
            const std::string error = error_of(solve, inst, {});
            EXPECT_NE(error.find("commodity 2 names " + vertex + ","), std::string::npos) << error;
        }
    }
}

// #62: a negative demand was certified (path 0, tree -8). Nothing with one may
// solve, the instance with no other demand included.
TEST(Connectivity, DemandThatIsNoDemandIsRefusedByBothFormulations) {
    auto inst = read_instance("bad_demand", CAPACITATED_ARCS, "1 3 3\n1 3 -4\n2 3 2\n");
    for (const double demand : {-4.0, -1e-9, std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()}) {
        inst.commodities[1].demand = demand;
        for (Solve solve : {mcfcg::solve_path_cg, mcfcg::solve_tree_cg}) {
            const std::string error = error_of(solve, inst, {});
            EXPECT_NE(error.find("commodity 2 has demand"), std::string::npos) << error;
        }
    }
}

// The warm start must flag only the sources it could not settle: flagging all
// would keep every other test green and cost a search per source (37 s on
// SBT-56295).
template <typename Pricer>
static std::vector<uint32_t> unsettled_after_warm_start(const mcfcg::Instance& inst,
                                                        size_t num_entities) {
    Pricer pricer;
    pricer.init(inst);
    const std::vector<double> duals(num_entities, std::numeric_limits<double>::infinity());
    (void)pricer.price(duals, inst.graph.create_arc_map<double>(0.0), /*final_round=*/true);
    return pricer.unsettled_sources();
}

TEST(Connectivity, WarmStartFlagsOnlyTheUnsettledSources) {
    auto connected = read_instance("flags_none", CAPACITATED_ARCS, "1 3 3\n1 2 5\n2 3 2\n");
    auto disconnected = read_instance("flags_one", CAPACITATED_ARCS, "1 3 3\n2 4 5\n2 3 2\n");
    const std::vector<uint32_t> second = {1};
    EXPECT_TRUE(unsettled_after_warm_start<mcfcg::PathPricer>(connected, 3).empty());
    EXPECT_TRUE(unsettled_after_warm_start<mcfcg::TreePricer>(connected, 2).empty());
    EXPECT_EQ(unsettled_after_warm_start<mcfcg::PathPricer>(disconnected, 3), second);
    EXPECT_EQ(unsettled_after_warm_start<mcfcg::TreePricer>(disconnected, 2), second);
}

static void expect_both_certify_zero(const mcfcg::Instance& inst, const mcfcg::CGParams& params) {
    for (Solve solve : {mcfcg::solve_path_cg, mcfcg::solve_tree_cg}) {
        const mcfcg::CGResult result = solve(inst, params);
        EXPECT_TRUE(result.optimal);
        EXPECT_EQ(result.objective, 0.0);
        EXPECT_EQ(result.lower_bound, 0.0);
    }
}

// #62: with no column and no capacitated arc the path master's LP was empty and
// the run ended uncertified at -inf.
TEST(Connectivity, NothingToRouteIsCertifiedAtZero) {
    const std::string arcs = "2 1 3 -1\n3 3 3 -1\n2 2 3 -1\n2 3 3 -1\n";
    for (const std::string commodities : {"1 2 0\n", ""}) {
        const std::string path = mcfcg::test::unique_test_path("connectivity_nothing.txt");
        write_instance(path, 3, 4, commodities.empty() ? 0 : 1, arcs, commodities);
        const auto inst = mcfcg::read_commalab(path);
        std::remove(path.c_str());
        expect_both_certify_zero(inst, {.warm_start = true});
        expect_both_certify_zero(inst, {.warm_start = false});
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
