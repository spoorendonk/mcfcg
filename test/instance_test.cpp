#include "mcfcg/instance.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "test_paths.h"

// CommaLab/UniPi plain-numeric format:
// 4 vertices, 5 arcs, 3 commodities
static const char* const SMALL_INSTANCE = R"(4
5
3
1 2 1 10
1 3 4 10
2 3 2 10
2 4 6 10
3 4 1 10
1 4 5
1 3 3
2 4 2
)";

class InstanceTest : public ::testing::Test {
protected:
    std::string path = mcfcg::test::unique_test_path("small_test.txt");

    void SetUp() override {
        std::ofstream f(path);
        ASSERT_TRUE(f.is_open());
        f << SMALL_INSTANCE;
    }
    void TearDown() override { std::remove(path.c_str()); }
};

TEST_F(InstanceTest, ReadCommalab) {
    auto inst = mcfcg::read_commalab(path);

    EXPECT_EQ(inst.graph.num_vertices(), 4U);
    EXPECT_EQ(inst.graph.num_arcs(), 5U);
    EXPECT_EQ(inst.commodities.size(), 3U);

    EXPECT_EQ(inst.commodities[0].source, 0U);
    EXPECT_EQ(inst.commodities[0].sink, 3U);
    EXPECT_DOUBLE_EQ(inst.commodities[0].demand, 5.0);

    EXPECT_EQ(inst.sources.size(), 2U);
}

TEST_F(InstanceTest, SourceGrouping) {
    auto inst = mcfcg::read_commalab(path);

    for (auto& src : inst.sources) {
        for (uint32_t k : src.commodity_indices) {
            EXPECT_EQ(inst.commodities[k].source, src.vertex);
        }
    }
}

// Complexity is the gtest assertion macros inside the per-arc and
// per-commodity loops; the body is one straight-line comparison.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_F(InstanceTest, RoundTrip) {
    auto inst = mcfcg::read_commalab(path);

    std::string out_path = mcfcg::test::unique_test_path("small_test_roundtrip.txt");
    mcfcg::write_commalab(inst, out_path);

    auto inst2 = mcfcg::read_commalab(out_path);

    EXPECT_EQ(inst2.graph.num_vertices(), inst.graph.num_vertices());
    EXPECT_EQ(inst2.graph.num_arcs(), inst.graph.num_arcs());
    EXPECT_EQ(inst2.commodities.size(), inst.commodities.size());

    for (uint32_t a : inst.graph.arcs()) {
        EXPECT_EQ(inst2.graph.arc_source(a), inst.graph.arc_source(a));
        EXPECT_EQ(inst2.graph.arc_target(a), inst.graph.arc_target(a));
        EXPECT_DOUBLE_EQ(inst2.cost[a], inst.cost[a]);
        EXPECT_DOUBLE_EQ(inst2.capacity[a], inst.capacity[a]);
    }

    for (size_t i = 0; i < inst.commodities.size(); ++i) {
        EXPECT_EQ(inst2.commodities[i].source, inst.commodities[i].source);
        EXPECT_EQ(inst2.commodities[i].sink, inst.commodities[i].sink);
        EXPECT_DOUBLE_EQ(inst2.commodities[i].demand, inst.commodities[i].demand);
    }

    std::remove(out_path.c_str());
}

// Intermodal-format round-trip: write_commalab must preserve fractional
// costs (walking/waiting arcs in Lienkamp's temp network) and +INF
// capacities (uncapped arcs) end-to-end.  Previously write_commalab
// used llround(), which truncated 0.5 to 0 and mapped INF to the
// implementation-defined LLONG_MIN sentinel.
TEST_F(InstanceTest, RoundTripFractionalCostAndInfCap) {
    static const char* instance = R"(3
2
1
1 2 0.5 -1
2 3 1.5 6
1 3 1
)";
    std::string in_path = mcfcg::test::unique_test_path("inf_test.txt");
    {
        std::ofstream f(in_path);
        f << instance;
    }
    auto inst = mcfcg::read_commalab(in_path);

    ASSERT_EQ(inst.graph.num_arcs(), 2U);
    // -1 cap should have been mapped to INF on read.
    EXPECT_TRUE(std::isinf(inst.capacity[0]));
    EXPECT_DOUBLE_EQ(inst.cost[0], 0.5);
    EXPECT_DOUBLE_EQ(inst.capacity[1], 6.0);
    EXPECT_DOUBLE_EQ(inst.cost[1], 1.5);

    std::string out_path = mcfcg::test::unique_test_path("inf_test_roundtrip.txt");
    mcfcg::write_commalab(inst, out_path);

    auto inst2 = mcfcg::read_commalab(out_path);
    EXPECT_TRUE(std::isinf(inst2.capacity[0])) << "INF capacity lost in round-trip";
    EXPECT_DOUBLE_EQ(inst2.cost[0], 0.5) << "Fractional cost lost in round-trip";
    EXPECT_DOUBLE_EQ(inst2.cost[1], 1.5) << "Fractional cost lost in round-trip";

    std::remove(in_path.c_str());
    std::remove(out_path.c_str());
}

namespace {

// A three-vertex TNTP instance with the given destination in origin 1's block.
class TntpTest : public ::testing::Test {
protected:
    std::string net = mcfcg::test::unique_test_path("tntp_net.tntp");
    std::string trips = mcfcg::test::unique_test_path("tntp_trips.tntp");

    // The origin line and the second arc's head are the caller's too.
    mcfcg::Instance read(const std::string& destination, const std::string& origin = "Origin 1",
                         const std::string& head = "3") {
        std::ofstream(net) << "<NUMBER OF NODES> 3\n<END OF METADATA>\n"
                              "~ init term capacity length fft b power speed toll type ;\n"
                              "1 2 10 1 4 0.15 4 0 0 1 ;\n2 "
                           << head << " 10 1 6 0.15 4 0 0 1 ;\n";
        std::ofstream(trips) << "<END OF METADATA>\n"
                             << origin << "\n"
                             << destination << " : 8.0; 2 : 0.0;\n2 : 6.0;\n";
        return mcfcg::read_tntp(net, trips, 2.0);
    }
    bool refuses(const std::string& destination, const std::string& origin,
                 const std::string& head = "3") {
        try {
            (void)read(destination, origin, head);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    }
    // `head` is "2 : 1.0" and the next pair's destination, in some spelling.
    void expect_both_pairs_read(const char* head) {
        testing::internal::CaptureStderr();
        const auto inst = read(head);
        EXPECT_EQ(testing::internal::GetCapturedStderr(), "") << head;
        ASSERT_EQ(inst.commodities.size(), 3U) << head;
        EXPECT_EQ(inst.commodities[0].sink, 1U) << head;
        EXPECT_DOUBLE_EQ(inst.commodities[0].demand, 0.5) << head;
        EXPECT_EQ(inst.commodities[1].sink, 2U) << head;
        EXPECT_DOUBLE_EQ(inst.commodities[1].demand, 4.0) << head;
    }
    bool demand_is_refused(const std::string& demand) {
        const auto inst = read("2 : " + demand + "; 3");
        try {
            mcfcg::require_valid_demands(inst);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    }
    bool coefficient_is_refused(double coef) {
        try {
            (void)mcfcg::read_tntp(net, trips, coef);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    }
    void TearDown() override {
        std::remove(net.c_str());
        std::remove(trips.c_str());
    }
};

}  // namespace

TEST_F(TntpTest, ReadsFreeFlowCostAndDividedDemand) {
    const auto inst = read("3");
    ASSERT_EQ(inst.commodities.size(), 2U);
    EXPECT_EQ(inst.commodities[0].source, 0U);
    EXPECT_EQ(inst.commodities[0].sink, 2U);
    EXPECT_DOUBLE_EQ(inst.commodities[0].demand, 4.0);
    EXPECT_DOUBLE_EQ(inst.cost[0], 4.0);
    EXPECT_DOUBLE_EQ(inst.capacity[0], 10.0);
}

// #62: 4294967298 wrapped to vertex 2 and the instance was solved as such.
TEST_F(TntpTest, DestinationThatIsNoVertexIsAnError) {
    for (const char* destination :
         {"4294967298", "+4294967298", "99999999999999999999999", "-1", "3.0", "3x"}) {
        try {
            (void)read(destination);
            ADD_FAILURE() << destination << " was accepted";
        } catch (const std::runtime_error& e) {
            const std::string error = e.what();
            EXPECT_NE(error.find(std::string("vertex ") + destination + " of origin 1"),
                      std::string::npos)
                << error;
            EXPECT_NE(error.find(trips), std::string::npos) << error;
        }
    }
}

TEST_F(TntpTest, SignedDestinationIsRead) {
    const auto inst = read("+3");
    ASSERT_EQ(inst.commodities.size(), 2U);
    EXPECT_EQ(inst.commodities[0].sink, 2U);
}

// Not a vertex number: skipped with a warning, and the next line still read.
TEST_F(TntpTest, DestinationThatIsNoIntegerIsSkipped) {
    for (const char* destination : {"-", "+", "+-3", "x"}) {
        const auto inst = read(destination);
        ASSERT_EQ(inst.commodities.size(), 1U) << destination;
        EXPECT_EQ(inst.commodities[0].sink, 1U) << destination;
        EXPECT_DOUBLE_EQ(inst.commodities[0].demand, 3.0) << destination;
    }
}

// Origin -4294967295 wrapped to vertex 1; origin 0 dropped its block.
TEST_F(TntpTest, InvalidOriginIsAnError) {
    EXPECT_EQ(read("3", "Origin  1 ;").commodities.size(), 2U);
    for (const char* origin :
         {"Origin -4294967295", "Origin 4294967297", "Origin 0", "Origin", "Origin x"}) {
        EXPECT_TRUE(refuses("3", origin)) << origin;
    }
}

TEST_F(TntpTest, ArcVertexOutsideTheGraphIsAnError) {
    for (const char* head : {"0", "4", "-1", "4294967299"}) {
        EXPECT_TRUE(refuses("2", "Origin 1", head)) << head;
    }
}

// A 0-based file: every vertex is one too low, arcs and commodities alike. The
// graph was built from the arcs unchecked, and crashed.
TEST_F(InstanceTest, ZeroBasedFileIsAnError) {
    std::ofstream(path) << "3\n2\n1\n0 1 1 10\n1 2 1 10\n0 2 1\n";
    try {
        (void)mcfcg::read_commalab(path);
        ADD_FAILURE() << "accepted";
    } catch (const std::runtime_error& e) {
        const std::string error = e.what();
        EXPECT_NE(error.find("arc 1 names vertex 0, but vertices are numbered from 1 to 3"),
                  std::string::npos)
            << error;
    }
}

TEST_F(InstanceTest, ArcVertexBeyondTheGraphIsAnError) {
    std::ofstream(path) << "4\n1\n1\n1 5 1 10\n1 2 1\n";
    EXPECT_THROW((void)mcfcg::read_commalab(path), std::runtime_error);
}

TEST_F(TntpTest, CommentNamingTheOriginColumnIsSkipped) {
    const auto inst = read("3", "~ Origin Destination : Flow\nOrigin 1\n ~ Origin again");
    ASSERT_EQ(inst.commodities.size(), 2U);
    EXPECT_EQ(inst.commodities[0].source, 0U);
}

// A skipped token costs its own pair only, not the rest of its line.
TEST_F(TntpTest, PairsAfterASkippedTokenAreRead) {
    for (const char* head :
         {"x : 8.0; 2 : 1.0; 3", "2 : 1.0; : 5.0; 3", "2 : 1 200.0; 3", "x : 8; 2 : 1.0; 3"}) {
        const auto inst = read(head);
        ASSERT_EQ(inst.commodities.size(), 3U) << head;
        EXPECT_EQ(inst.commodities[1].sink, 2U) << head;
        EXPECT_DOUBLE_EQ(inst.commodities[1].demand, 4.0) << head;
    }
}

TEST_F(TntpTest, BadDestinationWithAGluedDemandIsAnError) {
    EXPECT_TRUE(refuses("2 : 1.0; 4294967298 :8.0; 3", "Origin 1"));
    EXPECT_TRUE(refuses("2 : 1.0; 4294967298:8.0; 3", "Origin 1"));
}

// #62: a pair whose ':' or ';' touched a number was dropped with a warning.
TEST_F(TntpTest, GluedPunctuationIsRead) {
    for (const char* head : {"2: 1.0; 3", "2 :1.0; 3", "2:1.0; 3", "2 : 1.0;3", "2:1.0;3"}) {
        expect_both_pairs_read(head);
    }
}

// #62: these pairs were dropped without a word and a smaller instance solved.
// The reader keeps them, and every solve refuses them.
TEST_F(TntpTest, DemandThatIsNoDemandReachesTheCheck) {
    for (const char* demand : {"-4", "nan", "-inf", "inf", "1e400", "-1e400"}) {
        EXPECT_TRUE(demand_is_refused(demand)) << demand;
    }
    // A zero is the one demand that is dropped.
    EXPECT_EQ(read("2 : 0.0; 3").commodities.size(), 2U);
}

TEST_F(TntpTest, CoefficientThatIsNoDivisorIsAnError) {
    (void)read("3");  // writes the files
    for (const double coef : {0.0, -2.0, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_TRUE(coefficient_is_refused(coef)) << coef;
    }
}

// #62: the arc was dropped without a word and a smaller network solved.
TEST_F(TntpTest, SkippedArcLineIsCountedInAWarning) {
    const std::string second_arc = "3 10 1 6 0.15 4 0 0 1 ;\n";
    for (const std::string bad : {"x 2 10 1 4 0.15 4 0 0 1 ;", "1 2 10 1 x 0.15 4 0 0 1 ;", "1"}) {
        testing::internal::CaptureStderr();
        const auto inst = read("3", "Origin 1", second_arc + bad + "\n2 3");
        const std::string warning = testing::internal::GetCapturedStderr();
        EXPECT_EQ(inst.graph.num_arcs(), 3U) << bad;
        EXPECT_NE(warning.find(net + ": skipped 1 unparseable line(s)"), std::string::npos)
            << warning;
    }
    // Blank lines and a lone ';' are no arcs, and no warning.
    testing::internal::CaptureStderr();
    EXPECT_EQ(read("3", "Origin 1", second_arc + " \t\n;\n\r\n2 3").graph.num_arcs(), 3U);
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
}
