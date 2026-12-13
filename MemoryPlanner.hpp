#pragma once

#include "Buffer.hpp"

#include <map>
#include <vector>

struct MemorySlot {
    std::size_t capacityBytes;
    std::size_t alignment;
};

struct MemoryPlan {
    std::vector<MemorySlot> slots;
    // Each buffer ID maps to an index in slots.
    std::map<std::size_t, std::size_t> slotForBuffer;
};

// Accepts buffers in any order. Invalid descriptions throw std::invalid_argument.
MemoryPlan planMemory(std::vector<Buffer> buffers);
