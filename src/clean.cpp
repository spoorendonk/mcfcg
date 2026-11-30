#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "mcfcg/instance.h"

namespace {

int run_clean(int argc, char* argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: mcfcg_clean <input> [--output cleaned.txt]\n");
        return EXIT_FAILURE;
    }

    std::string input_path = argv[1];
    std::string output_path;

    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) {
            break;
        }
        if (std::strcmp(argv[i], "--output") == 0) {
            output_path = argv[i + 1];
        }
    }

    if (output_path.empty()) {
        // Default: input stem + "_cleaned.txt", beside the input.
        std::filesystem::path path = input_path;
        path.replace_filename(path.stem().string() + "_cleaned.txt");
        output_path = path.string();
    }

    auto inst = mcfcg::read_commalab(input_path);
    // A vertex outside the graph is a broken file (0-based, say), not an
    // unreachable sink to drop.
    mcfcg::require_valid_endpoints(inst);
    mcfcg::require_valid_demands(inst);

    std::fprintf(stderr, "Input: %u vertices, %u arcs, %zu commodities\n",
                 inst.graph.num_vertices(), inst.graph.num_arcs(), inst.commodities.size());

    // Kept in source-group order, the order the writer has always produced.
    const std::vector<uint32_t> removed = mcfcg::unreachable_commodities(inst);
    std::vector<mcfcg::Commodity> kept;
    for (const auto& src_group : inst.sources) {
        for (uint32_t k : src_group.commodity_indices) {
            if (!std::ranges::binary_search(removed, k)) {
                kept.push_back(inst.commodities[k]);
            }
        }
    }

    std::fprintf(stderr, "Removed %zu unreachable commodities, kept %zu\n", removed.size(),
                 kept.size());

    // Rebuild instance with kept commodities
    auto sources = mcfcg::group_by_source(kept);
    mcfcg::Instance cleaned{
        .graph = std::move(inst.graph),
        .cost = std::move(inst.cost),
        .capacity = std::move(inst.capacity),
        .commodities = std::move(kept),
        .sources = std::move(sources),
    };

    mcfcg::write_commalab(cleaned, output_path);
    std::fprintf(stderr, "Written to %s\n", output_path.c_str());

    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char* argv[]) {
    // The readers and writer throw on malformed input; without this an
    // unreadable instance aborts via std::terminate with no message.
    try {
        return run_clean(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
