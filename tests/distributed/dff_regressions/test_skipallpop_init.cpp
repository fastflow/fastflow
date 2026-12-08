// dff-groups: none
//
// Regression test: in DFF builds ff_node::_skipallpop must start false.
//
// The member had no initialiser and no constructor set it, so its value came
// from whatever was in memory: a node could skip every pop of its input. The
// node is built here on storage filled with 0xFF, which makes the old
// uninitialised value true.
#include <ff/dff.hpp>

#include <cstdio>
#include <cstring>
#include <new>

using namespace ff;

struct Probe : ff_node_t<long> {
    long* svc(long* t) override { return t; }
    bool skipsAllPops() { return ff_node::skipallpop(); }
};

int main() {
    alignas(Probe) unsigned char storage[sizeof(Probe)];
    std::memset(storage, 0xFF, sizeof(storage));
    Probe* node = new (storage) Probe;
    const bool skips = node->skipsAllPops();
    node->~Probe();
    if (skips) {
        std::printf("FAIL: a new node skips all pops of its input\n");
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
