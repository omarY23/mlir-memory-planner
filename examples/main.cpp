#include "MemoryPlanner.hpp"

#include <iostream>

int main() {
    constexpr std::size_t MB = 1'000'000;
    const std::vector<Buffer> buffers = {
        {0, 4 * MB, {0, 1}, 64},
        {1, 4 * MB, {1, 2}, 64},
        {2, 4 * MB, {2, 3}, 64},
        {3, 4 * MB, {3, 4}, 64},
        {4, 4 * MB, {4, 5}, 64}
    };

    const MemoryPlan plan = planMemory(buffers);
    std::size_t original = 0;
    std::size_t planned = 0;

    std::cout << "Buffer  Lifetime  Slot\n";
    for (const Buffer& buffer : buffers) {
        original += buffer.sizeBytes;
        std::cout << static_cast<char>('A' + buffer.id) << "       ["
                  << buffer.lifetime.start << ", " << buffer.lifetime.lastUse
                  << "]    " << plan.slotForBuffer.at(buffer.id) << '\n';
    }

    for (const MemorySlot& slot : plan.slots)
        planned += slot.capacityBytes;

    const auto saved = original - planned;
    std::cout << "\nBuffers: " << buffers.size() << "   Slots: " << plan.slots.size()
              << "\nWithout reuse: " << original / MB << " MB"
              << "\nWith reuse:    " << planned / MB << " MB"
              << "\nSaved:         " << saved / MB << " MB ("
              << 100.0 * saved / original << "%)\n";
}
