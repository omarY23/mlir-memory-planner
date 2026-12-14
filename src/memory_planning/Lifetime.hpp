#pragma once

#include <cstddef>

struct Lifetime {
    std::size_t start;
    std::size_t lastUse;

    // Both endpoints are inclusive.
    bool overlaps(const Lifetime& other) const {
        return start <= other.lastUse && other.start <= lastUse;
    }
};
