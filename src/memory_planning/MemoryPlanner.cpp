#include "MemoryPlanner.hpp"

#include <algorithm>
#include <stdexcept>

MemoryPlan planMemory(std::vector<Buffer> buffers) {
    // Process earlier starts first. Keep input order for ties.
    std::stable_sort(buffers.begin(), buffers.end(),
                     [](const Buffer& a, const Buffer& b) {
                         return a.lifetime.start < b.lifetime.start;
                     });

    MemoryPlan plan;
    std::vector<Lifetime> lastOccupant;

    for (const Buffer& buffer : buffers) {
        if (buffer.lifetime.start > buffer.lifetime.lastUse)
            throw std::invalid_argument("Lifetime ends before it starts");
        if (buffer.sizeBytes == 0 || buffer.alignment == 0)
            throw std::invalid_argument("Size and alignment must be positive");

        // First fit: stop at the first free slot that meets both requirements.
        std::size_t index = 0;
        for (; index < plan.slots.size(); ++index) {
            const MemorySlot& slot = plan.slots[index];
            if (!lastOccupant[index].overlaps(buffer.lifetime) &&
                slot.capacityBytes >= buffer.sizeBytes &&
                slot.alignment % buffer.alignment == 0)
                break;
        }

        if (index == plan.slots.size()) {
            plan.slots.push_back({buffer.sizeBytes, buffer.alignment});
            lastOccupant.push_back(buffer.lifetime);
        } else {
            // Because starts are sorted, only the latest occupant can block reuse.
            lastOccupant[index] = buffer.lifetime;
        }

        if (!plan.slotForBuffer.emplace(buffer.id, index).second)
            throw std::invalid_argument("Duplicate buffer ID");
    }

    return plan;
}
