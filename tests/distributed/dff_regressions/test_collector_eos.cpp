// dff-groups: G1 G2
//
// Regression test: a farm collector at the output boundary of a group must send
// the logical EOS to the remote group only after every worker has ended.
//
// The group wraps the collector in an adapter that sends the logical EOS when
// the collector is notified of an EOS. With one expected EOS the gatherer
// notified it at the first worker EOS, so the tasks of the slower workers
// followed the logical EOS: the receiving group dropped them, or crashed on them.
//
//     G1: farm(Emitter, fast Worker + slow Workers, Collector)  ->  G2: Sink
#include <ff/dff.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

using namespace ff;

constexpr long kTasks = 60;
constexpr long kWorkers = 3;

struct Emitter : ff_monode_t<long> {
    long* svc(long*) override {
        for (long i = 0; i < kTasks; ++i) ff_send_out(new long(i));
        return EOS;
    }
};

// Worker 0 ends at once; the others are still producing when it does.
struct Worker : ff_node_t<long> {
    long* svc(long* t) override {
        if (get_my_id() != 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return t;
    }
};

// A single-input collector: the adapter wraps it directly.
struct Collector : ff_node_t<long> {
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

    Emitter emitter;
    Collector collector;
    ff_farm farm;
    farm.add_emitter(&emitter);
    for (long i = 0; i < kWorkers; ++i) farm.add_workers({new Worker});
    farm.add_collector(&collector);
    farm.cleanup_workers(true);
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
