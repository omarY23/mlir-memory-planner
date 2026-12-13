#include "MemoryPlanner.hpp"

#include <iostream>
#include <stdexcept>

bool rejects(const std::vector<Buffer>& buffers) {
    try {
        planMemory(buffers);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

struct TestCase {
    const char* name;
    Lifetime a;
    Lifetime b;
    bool expectedOverlap;
};

int main() {
    const TestCase cases[] = {
        {"Separate intervals",    {0, 3}, {4, 7}, false},
        {"Shared endpoint",       {0, 3}, {3, 7}, true},
        {"Partial overlap",       {0, 5}, {3, 7}, true},
        {"One inside the other",  {0, 7}, {2, 4}, true},
        {"Identical intervals",   {2, 5}, {2, 5}, true},
        {"Single instruction",    {3, 3}, {3, 3}, true},
    };

    int failures = 0;
    auto check = [&](const char* name, bool passed) {
        std::cout << (passed ? "PASS: " : "FAIL: ") << name << '\n';
        if (!passed)
            ++failures;
    };

    for (const auto& test : cases) {
        check(test.name, test.a.overlaps(test.b) == test.expectedOverlap &&
                         test.b.overlaps(test.a) == test.expectedOverlap);
    }

    // Shuffle the inputs to verify that planning follows time, not input order.
    const auto chain = planMemory({
        {2, 4000000, {2, 3}, 64}, {0, 4000000, {0, 1}, 64},
        {4, 4000000, {4, 5}, 64}, {1, 4000000, {1, 2}, 64},
        {3, 4000000, {3, 4}, 64}
    });
    check("Two slots totaling 8 MB", chain.slots.size() == 2 &&
          chain.slots[0].capacityBytes + chain.slots[1].capacityBytes == 8000000);
    check("Alternating slots for unsorted input",
          chain.slotForBuffer == decltype(chain.slotForBuffer){
              {0, 0}, {1, 1}, {2, 0}, {3, 1}, {4, 0}});

    check("Empty input", planMemory({}).slots.empty());
    check("Reuse larger aligned slot",
          planMemory({{0, 64, {0, 1}, 64}, {1, 32, {2, 3}, 16}}).slots.size() == 1);
    check("Insufficient alignment",
          planMemory({{0, 64, {0, 1}, 16}, {1, 32, {2, 3}, 64}}).slots.size() == 2);
    check("Insufficient capacity",
          planMemory({{0, 32, {0, 1}}, {1, 64, {2, 3}}}).slots.size() == 2);
    check("Reject reversed lifetime", rejects({{0, 16, {2, 1}}}));
    check("Reject zero size", rejects({{0, 0, {0, 1}}}));
    check("Reject zero alignment", rejects({{0, 16, {0, 1}, 0}}));
    check("Reject duplicate ID", rejects({{0, 16, {0, 1}}, {0, 16, {2, 3}}}));

    return failures == 0 ? 0 : 1;
}
