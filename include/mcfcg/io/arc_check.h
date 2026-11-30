#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mcfcg {

// The graph builder indexes by both endpoints unchecked, so a reader rejects an
// arc outside the graph first. Endpoints are 0-based here, as stored; a file's
// vertex 0 was stored as 2^32 - 1, and + 1U reads it back as 0.
inline void require_valid_arc(uint32_t src, uint32_t dst, uint32_t num_vertices, size_t arc_number,
                              const std::string& path) {
    if (src < num_vertices && dst < num_vertices) {
        return;
    }
    const uint32_t bad = src < num_vertices ? dst : src;
    std::string message = "invalid instance: arc ";
    message.append(std::to_string(arc_number)).append(" names vertex ");
    message.append(std::to_string(bad + 1U)).append(", but vertices are numbered from 1 to ");
    message.append(std::to_string(num_vertices)).append(", in: ").append(path);
    throw std::runtime_error(message);
}

}  // namespace mcfcg
