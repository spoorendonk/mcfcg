#pragma once

// A fixed-length array indexed by an integral key: vertex and arc data of a
// static graph, whose ids run 0 .. n-1 and never change after construction.

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <ranges>
#include <utility>

namespace mcfcg {

template <std::integral K, typename V>
class static_map {
public:
    using key_type = K;
    using mapped_type = V;
    using size_type = std::size_t;
    using iterator = V*;
    using const_iterator = const V*;

    static_map() noexcept = default;

    // `n` entries, default-initialised: a trivially constructible V is left
    // uninitialised, so a map that is filled straight after costs no extra
    // pass over memory.
    explicit static_map(size_type n) : _values(std::make_unique_for_overwrite<V[]>(n)), _n(n) {}

    static_map(size_type n, const V& value) : static_map(n) { std::ranges::fill(*this, value); }

    template <std::random_access_iterator It>
    static_map(It first, It last) : static_map(static_cast<size_type>(std::distance(first, last))) {
        std::ranges::copy(first, last, begin());
    }

    template <std::ranges::random_access_range R>
    explicit static_map(R&& values)
        : static_map(std::ranges::begin(values), std::ranges::end(values)) {}

    static_map(const static_map& other) : static_map(other.begin(), other.end()) {}
    // A moved-from map is empty, not a size over a null array.
    static_map(static_map&& other) noexcept
        : _values(std::move(other._values)), _n(std::exchange(other._n, 0)) {}

    static_map& operator=(const static_map& other) {
        if (this != &other) {
            if (_n != other._n) {
                _values = std::make_unique_for_overwrite<V[]>(other._n);
                _n = other._n;
            }
            std::ranges::copy(other, begin());
        }
        return *this;
    }
    static_map& operator=(static_map&& other) noexcept {
        _values = std::move(other._values);
        _n = std::exchange(other._n, 0);
        return *this;
    }

    ~static_map() = default;

    [[nodiscard]] size_type size() const noexcept { return _n; }

    V& operator[](K key) noexcept {
        assert(static_cast<size_type>(key) < _n);
        return _values[static_cast<size_type>(key)];
    }
    const V& operator[](K key) const noexcept {
        assert(static_cast<size_type>(key) < _n);
        return _values[static_cast<size_type>(key)];
    }

    V* data() noexcept { return _values.get(); }
    [[nodiscard]] const V* data() const noexcept { return _values.get(); }

    iterator begin() noexcept { return data(); }
    iterator end() noexcept { return data() + _n; }
    [[nodiscard]] const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] const_iterator end() const noexcept { return data() + _n; }

    void fill(const V& value) noexcept { std::ranges::fill(*this, value); }

private:
    std::unique_ptr<V[]> _values;
    size_type _n = 0;
};

}  // namespace mcfcg
