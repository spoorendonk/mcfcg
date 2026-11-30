#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "mcfcg/graph/static_digraph_builder.h"
#include "mcfcg/instance.h"
#include "mcfcg/io/arc_check.h"
#include "mcfcg/io/gz_util.h"

namespace mcfcg {

// `Invalid` starts as a number but is no vertex (-1, 4294967298, 3.0), kept
// apart from a token that is no number at all: its leading integer, or its value
// modulo 2^32, could name some other vertex.
enum class VertexParse : uint8_t { Ok, Malformed, Invalid };

// Read a vertex number: the whole token, an optional sign and digits. The value
// is as written, so 1-based.
static VertexParse parse_vertex(const std::string& token, uint32_t& vertex) {
    const bool negative = token.starts_with('-');
    const char* const begin = token.data() + (negative || token.starts_with('+') ? 1 : 0);
    const char* const end = token.data() + token.size();
    const auto [ptr, error] = std::from_chars(begin, end, vertex);
    if (error == std::errc::invalid_argument) {
        return VertexParse::Malformed;
    }
    return negative || error != std::errc{} || ptr != end ? VertexParse::Invalid : VertexParse::Ok;
}

// Read the metadata block of *_net.tntp up to and including <END OF METADATA>;
// returns <NUMBER OF NODES>, or 0 when absent.
static uint32_t parse_net_metadata(std::istream& file) {
    std::string line;
    uint32_t num_nodes = 0;
    while (std::getline(file, line)) {
        if (line.contains("<NUMBER OF NODES>")) {
            std::istringstream iss(line.substr(line.find('>') + 1));
            iss >> num_nodes;
        }
        if (line.contains("<END OF METADATA>")) {
            break;
        }
    }
    return num_nodes;
}

// A comment line, such as the net file's column header: first non-blank character is '~'.
static bool is_column_header(const std::string& line) {
    for (char c : line) {
        if (c == ' ' || c == '\t') {
            continue;
        }
        return c == '~';
    }
    return false;
}

// Parse *_net.tntp: skip metadata, read arcs.
// Format: init_node term_node capacity length free_flow_time b power speed toll
// type ;
//
// `malformed` counts the lines that are no arc, as in parse_trips: each is an
// arc missing from the instance.
static void parse_net(std::istream& file, const std::string& path, uint32_t& num_nodes,
                      std::vector<uint32_t>& src, std::vector<uint32_t>& dst,
                      std::vector<double>& cost, std::vector<double>& capacity,
                      uint32_t& malformed) {
    malformed = 0;
    num_nodes = parse_net_metadata(file);

    std::string line;
    bool past_header = false;
    while (std::getline(file, line)) {
        // Skip blank lines, a lone ';' and the ~ header line
        if (line.find_first_not_of(" \t\r\n;") == std::string::npos) {
            continue;
        }
        if (is_column_header(line)) {
            past_header = true;
            continue;
        }
        if (!past_header) {
            continue;
        }

        // Parse arc line: init_node term_node capacity length free_flow_time
        // ...;
        std::istringstream iss(line);
        std::string from;
        std::string to;
        double cap;
        double length;
        double fft;
        if (!(iss >> from >> to >> cap >> length >> fft)) {
            ++malformed;
            continue;
        }
        uint32_t s = 0;
        uint32_t t = 0;
        const VertexParse from_parse = parse_vertex(from, s);
        const VertexParse to_parse = parse_vertex(to, t);
        if (from_parse == VertexParse::Invalid || to_parse == VertexParse::Invalid) {
            std::string message = "Invalid arc vertex in line '";
            message.append(line).append("' in: ").append(path);
            throw std::runtime_error(message);
        }
        if (from_parse != VertexParse::Ok || to_parse != VertexParse::Ok) {
            ++malformed;
            continue;
        }

        // 1-indexed -> 0-indexed
        src.push_back(s - 1);
        dst.push_back(t - 1);
        cost.push_back(fft);
        capacity.push_back(cap);
    }

    if (num_nodes == 0) {
        throw std::runtime_error("Failed to parse number of nodes from: " + path);
    }
}

// Outcome of reading one entry from an Origin block's token stream.
// `Separator` is a bare ';' or an empty remainder — well-formed filler that
// carries no pair; `Malformed` is input that does not fit the grammar at all.
// The distinction is the whole point of the counter: conflating the two made
// every clean trips file report one "malformed" token per OD pair.
// `BadVertex` is a destination (a number with its ':') that is no vertex: an
// error, where `Malformed` is skipped with a warning.  The ':' is what tells it
// from the demand left over after a skipped destination.
enum class PairParse : uint8_t { Pair, Separator, Malformed, BadVertex };

// The format writes a ';' after every pair, sometimes glued to the number.
static void strip_trailing_semicolons(std::string& token) {
    while (!token.empty() && token.back() == ';') {
        token.pop_back();
    }
}

// Parse "<dest> : <demand>" starting from the already-read `token`, consuming
// the two following tokens from `iss`.  Split out of parse_trips because the
// two are independent responsibilities — this one owns the pair grammar, the
// caller owns the file's block structure (metadata, Origin headers).
static PairParse parse_od_pair(std::istringstream& iss, std::string& token, uint32_t& dest,
                               double& demand) {
    strip_trailing_semicolons(token);
    if (token.empty()) {
        return PairParse::Separator;
    }
    const VertexParse parsed = parse_vertex(token, dest);
    if (parsed == VertexParse::Malformed) {
        return PairParse::Malformed;
    }
    // Peek: without a ':' the next token may well start the next pair.
    iss >> std::ws;
    if (iss.peek() != ':') {
        return PairParse::Malformed;
    }
    if (parsed == VertexParse::Invalid) {
        return PairParse::BadVertex;
    }
    std::string colon;
    if (!(iss >> colon) || colon != ":" || !(iss >> token)) {
        return PairParse::Malformed;
    }
    strip_trailing_semicolons(token);
    if (token.empty()) {
        return PairParse::Malformed;
    }
    try {
        demand = std::stod(token);
    } catch (const std::out_of_range&) {
        // Too large or too small for a double: infinite, which
        // require_valid_demands refuses, or (nearly) 0.
        demand = std::strtod(token.c_str(), nullptr);
    } catch (...) {
        return PairParse::Malformed;
    }
    return PairParse::Pair;
}

[[noreturn]] static void throw_bad_destination(const std::string& token, uint32_t origin,
                                               const std::string& path) {
    std::string message = "Invalid destination vertex ";
    message.append(token).append(" of origin ").append(std::to_string(origin));
    message.append(" in: ").append(path);
    throw std::runtime_error(message);
}

// The vertex of an "Origin N" line, 1-based. Anything else is an error: without
// its origin, the whole block that follows would be dropped.
static uint32_t parse_origin(const std::string& line, const std::string& path) {
    std::istringstream iss(line.substr(line.find("Origin") + 6));
    std::string token;
    iss >> token;
    strip_trailing_semicolons(token);
    uint32_t origin = 0;
    if (parse_vertex(token, origin) != VertexParse::Ok || origin == 0) {
        std::string message = "Invalid origin vertex '";
        message.append(token).append("' in: ").append(path);
        throw std::runtime_error(message);
    }
    return origin;
}

// Put blanks around every ':' and ';', so that "3: 8.0;72 : 5" is read the same
// as "3 : 8.0 ; 72 : 5".
static std::string separate_punctuation(const std::string& line) {
    std::string spaced;
    spaced.reserve(line.size());
    for (char c : line) {
        if (c == ':' || c == ';') {
            spaced.append({' ', c, ' '});
        } else {
            spaced.push_back(c);
        }
    }
    return spaced;
}

static void skip_metadata(std::istream& file) {
    std::string line;
    while (std::getline(file, line) && !line.contains("<END OF METADATA>")) {
    }
}

// Parse *_trips.tntp: skip metadata, read Origin blocks with dest:demand pairs.
//
// `malformed` counts tokens inside an Origin block that did not parse as a
// `dest : demand` pair.  A truncated or corrupt trips file otherwise yields a
// silently SMALLER instance rather than an error, which for a reproducibility
// artifact is the wrong failure mode: the run succeeds and reports an optimum
// for a problem nobody asked for.  read_tntp turns a non-zero count into a
// warning naming the file, so the discrepancy is visible in the run log.
static void parse_trips(std::istream& file, const std::string& path, double demand_coef,
                        std::vector<Commodity>& commodities, uint32_t& malformed) {
    malformed = 0;
    std::string line;
    uint32_t current_origin = 0;

    skip_metadata(file);
    while (std::getline(file, line)) {
        // A comment, which may well name the columns "Origin" and "Destination".
        if (is_column_header(line)) {
            continue;
        }

        // Check for "Origin N"
        if (line.contains("Origin")) {
            current_origin = parse_origin(line, path);
            continue;
        }

        if (current_origin == 0) {
            continue;
        }

        // Parse dest : demand ; pairs
        // Format: "  59 : 14 ;  72 : 5 ;"  or with floats "  59 : 0.14;"
        // The punctuation may be glued to the numbers: "59: 14;72 :5;".
        std::istringstream iss(separate_punctuation(line));
        std::string token;
        while (iss >> token) {
            uint32_t dest = 0;
            double demand = 0.0;
            auto outcome = parse_od_pair(iss, token, dest, demand);
            if (outcome == PairParse::Separator) {
                continue;
            }
            if (outcome == PairParse::Malformed) {
                ++malformed;
                continue;
            }
            if (outcome == PairParse::BadVertex) {
                throw_bad_destination(token, current_origin, path);
            }

            // A zero demand is a well-formed TNTP entry, not a parse failure —
            // most trips files list every OD pair — so it is dropped without
            // counting against `malformed`. A negative one or a NaN is kept for
            // require_valid_demands to refuse: dropping it would solve a smaller
            // instance without a word.
            if (demand != 0.0) {
                // 1-indexed -> 0-indexed, apply coefficient
                commodities.push_back({.source = current_origin - 1,
                                       .sink = dest - 1,
                                       .demand = demand / demand_coef});
            }
        }
    }
}

static std::unique_ptr<std::istream> open_tntp(const std::string& path, std::string& storage) {
    if (ends_with_gz(path)) {
        storage = decompress_gz(path);
        return std::make_unique<std::istringstream>(std::move(storage));
    }
    auto f = std::make_unique<std::ifstream>(path);
    if (!f->is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    return f;
}

Instance read_tntp(const std::string& net_path, const std::string& trips_path, double demand_coef) {
    // An infinite one would turn every demand into 0, and a solve certify 0.
    if (!std::isfinite(demand_coef) || demand_coef <= 0.0) {
        throw std::invalid_argument("the TNTP demand coefficient must be finite and above 0, not " +
                                    std::to_string(demand_coef));
    }
    uint32_t num_nodes = 0;
    std::vector<uint32_t> src;
    std::vector<uint32_t> dst;
    std::vector<double> arc_cost;
    std::vector<double> arc_cap;

    uint32_t malformed_arcs = 0;
    {
        std::string buf;
        auto stream = open_tntp(net_path, buf);
        parse_net(*stream, net_path, num_nodes, src, dst, arc_cost, arc_cap, malformed_arcs);
    }
    if (malformed_arcs > 0) {
        std::cerr << "WARNING: " << net_path << ": skipped " << malformed_arcs
                  << " unparseable line(s) in the arc list; the instance is SMALLER than "
                     "the file describes and results are not comparable to a clean read\n";
    }

    std::vector<Commodity> commodities;
    uint32_t malformed_trips = 0;
    {
        std::string buf;
        auto stream = open_tntp(trips_path, buf);
        parse_trips(*stream, trips_path, demand_coef, commodities, malformed_trips);
    }
    if (malformed_trips > 0) {
        std::cerr << "WARNING: " << trips_path << ": skipped " << malformed_trips
                  << " unparseable token(s) in the OD matrix; the instance is SMALLER than "
                     "the file describes and results are not comparable to a clean read\n";
    }

    if (src.empty()) {
        throw std::runtime_error("No arcs parsed from: " + net_path);
    }
    if (commodities.empty()) {
        throw std::runtime_error("No commodities parsed from: " + trips_path);
    }

    static_digraph_builder<double, double> builder(num_nodes);
    for (size_t i = 0; i < src.size(); ++i) {
        require_valid_arc(src[i], dst[i], num_nodes, i + 1, net_path);
        builder.add_arc(src[i], dst[i], arc_cost[i], arc_cap[i]);
    }
    auto [graph, cost_map, cap_map] = builder.build();

    auto sources = group_by_source(commodities);

    return Instance{
        .graph = std::move(graph),
        .cost = std::move(cost_map),
        .capacity = std::move(cap_map),
        .commodities = std::move(commodities),
        .sources = std::move(sources),
    };
}

}  // namespace mcfcg
