#pragma once

#include "Lifetime.hpp"

#include <cstddef>

// Describes a temporary tensor without allocating its data.
struct Buffer {
    std::size_t id;
    std::size_t sizeBytes;
    Lifetime lifetime;
    std::size_t alignment = 1; // Required address multiple in bytes.
};
