// dff-groups: G1 G2
// dff-asan
//
// Regression test: a farm that owns its collector, with the collector at the
// output boundary of a group.
//
// The group replaces the collector with a wrapper that calls the original
// node. The farm deleted the original when it was replaced, so the wrapper ran
// on freed memory; AddressSanitizer reports it.
//
//     G1: farm(Emitter, 3 x Worker, Collector)  ->  G2: Sink
#include <ff/dff.hpp>

#include <cstdio>
#include <cstdlib>

using namespace ff;

constexpr long kTasks = 300;
constexpr long kWorkers = 3;

struct Emitter : ff_monode_t<long> {
    long* svc(long*) override {
        for (long i = 0; i < kTasks; ++i) ff_send_out(new long(i));
        return EOS;
    }
};

struct Worker : ff_node_t<long> {
    long* svc(long* t) override { return t; }
};

struct Collector : ff_minode_t<long> {
    long* svc(long* t) override { return t; }
};

struct Sink : ff_minode_t<long> {
    long received = 0;
    long* svc(long* t) override {
        ++received;
        delete t;
        return GO_ON;
    }
    void svc_end() override {
        if (received != kTasks) {
            std::printf("FAIL: received %ld tasks, expected %ld\n", received, kTasks);
            std::exit(1);
        }
        std::printf("OK\n");
    }
};

int main(int argc, char* argv[]) {
    if (DFF_Init(argc, argv) < 0) {
        error("DFF_Init\n");
        return 2;
    }

    ff_farm farm;
    farm.add_emitter(new Emitter);
    for (long i = 0; i < kWorkers; ++i) farm.add_workers({new Worker});
    farm.add_collector(new Collector);
    farm.cleanup_emitter(true);
    farm.cleanup_workers(true);
    farm.cleanup_collector(true);
    Sink sink;

    ff_pipeline pipe;
    pipe.add_stage(&farm);
    pipe.add_stage(&sink);

    farm.createGroup("G1");
    sink.createGroup("G2");

    if (pipe.run_and_wait_end() < 0) {
        error("running the pipeline\n");
        return 2;
    }
    return 0;
}
