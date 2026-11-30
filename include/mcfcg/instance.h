#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "mcfcg/graph/static_digraph.h"
#include "mcfcg/graph/static_map.h"

namespace mcfcg {

struct Commodity {
    uint32_t source;
    uint32_t sink;
    double demand;
};

struct Source {
    uint32_t vertex;
    std::vector<uint32_t> commodity_indices;
};

// Endpoint contract: every commodity's source and sink is a vertex of `graph`.
// The readers do not check it; solve_path_cg and solve_tree_cg do, before
// anything indexes by them (`require_valid_endpoints`), and throw.
//
// Demand contract: every commodity's demand is finite and at least zero. A
// negative one was certified as an optimum of its own (#62), so solve_path_cg
// and solve_tree_cg check it too (`require_valid_demands`) and throw.
//
// Connectivity contract: every commodity with positive demand must have a path
// from its source to its sink in `graph`; otherwise no flow meets the demand.
// solve_path_cg and solve_tree_cg check this before the first LP solve
// (`require_connected`) and throw.  Neither master can be trusted to notice: the tree master counts
// trees, not demand, and would certify an optimum that leaves the commodity
// out (#60).  `mcfcg_clean` drops such commodities from a CommaLab file.
struct Instance {
    static_digraph graph;
    static_map<uint32_t, double> cost;
    static_map<uint32_t, double> capacity;
    std::vector<Commodity> commodities;
    std::vector<Source> sources;
};

// Read an instance in CommaLab/UniPi plain-numeric format (1-indexed
// vertices and arcs).  See `data/commalab/grid/format.doc` or
// `data/commalab/planar/format.doc` for the schema.  Paths ending in
// `.gz` are decompressed transparently via zlib.
Instance read_commalab(const std::string& path);
void write_commalab(const Instance& inst, const std::string& path);
std::vector<Source> group_by_source(const std::vector<Commodity>& commodities);

// Indices, ascending, of the commodities with no path from source to sink in
// the graph, whatever their demand.  One breadth-first search per source, so
// `inst.sources` must be `group_by_source(inst.commodities)`.
// The overload looks only at the sources with the given indices into
// `inst.sources`.
std::vector<uint32_t> unreachable_commodities(const Instance& inst);
std::vector<uint32_t> unreachable_commodities(const Instance& inst,
                                              std::span<const uint32_t> source_indices);

// Throw std::invalid_argument, naming the first such commodity and vertex
// (numbered from 1), if a commodity's source or sink, whatever its demand, is
// not a vertex of the graph.
void require_valid_endpoints(const Instance& inst);

// Throw std::invalid_argument, naming the first such commodity (numbered from
// 1), if a commodity's demand is negative, infinite or no number.
void require_valid_demands(const Instance& inst);

// Throw std::invalid_argument, naming the first such commodity (numbered from
// 1, as in the instance file), if any commodity with positive demand has no
// path from its source to its sink.  The overload looks only at the sources
// with the given indices.
void require_connected(const Instance& inst);
void require_connected(const Instance& inst, std::span<const uint32_t> source_indices);

// Read an instance in TNTP transportation-network format; see
// https://github.com/bstabler/TransportationNetworks for the spec.
// Arc cost is taken from `free_flow_time`; raw OD demands are divided
// by `demand_coef` (city-specific, see TNTP_COEFS in src/main.cpp).
// `.gz` paths are decompressed transparently via zlib.
Instance read_tntp(const std::string& net_path, const std::string& trips_path, double demand_coef);

}  // namespace mcfcg
