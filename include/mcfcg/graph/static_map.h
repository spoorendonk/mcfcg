#pragma once

// Vertex or arc data of a static graph: a std::vector whose length is fixed
// at construction, indexed by the graph's integral vertex or arc ids.

#include <cassert>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <type_traits>
#include <vector>

namespace mcfcg {

template <std::integral K, typename V>
class static_map {
    // std::vector<bool> packs bits and returns proxies, which would make
    // operator[] and data() lie; flags use uint8_t instead.
    static_assert(!std::is_same_v<V, bool>, "use uint8_t for flags");

public:
    using key_type = K;
    using mapped_type = V;
    using size_type = std::size_t;
    using iterator = std::vector<V>::iterator;
    using const_iterator = std::vector<V>::const_iterator;

    static_map() = default;

    // `n` value-initialised entries.
    explicit static_map(size_type n) : _values(n) {}

    static_map(size_type n, const V& value) : _values(n, value) {}

    template <std::random_access_iterator It>
    static_map(It first, It last) : _values(first, last) {}

    template <std::ranges::random_access_range R>
    explicit static_map(R&& values)
        : _values(std::ranges::begin(values), std::ranges::end(values)) {}

    [[nodiscard]] size_type size() const noexcept { return _values.size(); }

    V& operator[](K key) noexcept {
        assert(static_cast<size_type>(key) < _values.size());
        return _values[static_cast<size_type>(key)];
    }
    const V& operator[](K key) const noexcept {
        assert(static_cast<size_type>(key) < _values.size());
        return _values[static_cast<size_type>(key)];
    }

    V* data() noexcept { return _values.data(); }
    [[nodiscard]] const V* data() const noexcept { return _values.data(); }

    iterator begin() noexcept { return _values.begin(); }
    iterator end() noexcept { return _values.end(); }
    [[nodiscard]] const_iterator begin() const noexcept { return _values.begin(); }
    [[nodiscard]] const_iterator end() const noexcept { return _values.end(); }

    void fill(const V& value) { _values.assign(_values.size(), value); }

private:
    std::vector<V> _values;
};

}  // namespace mcfcg
