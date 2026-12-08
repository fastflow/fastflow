// dff-groups: G1
//
// Regression test: the return path of a wrapped all-to-all inside a group must
// keep its normal queue size.
//
// The emitter adapter shrank the last local output of a node to one slot, which
// is meant for the routing box of the next level. Without a routing box that
// output is an ordinary local edge, here the feedback from the right nodes to
// the left node: with many tasks in flight the loop deadlocked.
//
//     wrapped a2a:  Left  ->  4 x Right  -feedback->  Left
//     G1: every node
#include <ff/dff.hpp>

#include <cstdio>
#include <cstdlib>

using namespace ff;

constexpr long kTasks = 5000;

// Fed only by feedback, so it starts with nullptr: it sends every task at
// once, then ends when all of them came back.
struct Left : ff_monode_t<long> {
    long returned = 0;
    long* svc(long* t) override {
        if (t == nullptr) {
            for (long i = 0; i < kTasks; ++i) ff_send_out_to(new long(i), i % get_num_outchannels());
            return GO_ON;
        }
        delete t;
        return (++returned == kTasks) ? EOS : GO_ON;
    }
    void svc_end() override {
        if (returned != kTasks) {
            std::printf("FAIL: got back %ld tasks, expected %ld\n", returned, kTasks);
            std::exit(1);
        }
        std::printf("OK\n");
    }
};

// Sends every task back to Left.
struct Right : ff_monode_t<long> {
    long* svc(long* t) override {
        ff_send_out_to(t, 0);
        return GO_ON;
    }
};

int main(int argc, char* argv[]) {
    if (DFF_Init(argc, argv) < 0) {
        error("DFF_Init\n");
        return 2;
    }

    Left left;
    Right r0, r1, r2, r3;
    ff_a2a a2a;
    a2a.add_firstset<Left>({&left});
    a2a.add_secondset<Right>({&r0, &r1, &r2, &r3});
    a2a.wrap_around();

    a2a.createGroup("G1") << &left << &r0 << &r1 << &r2 << &r3;

    if (a2a.run_and_wait_end() < 0) {
        error("running the all-to-all\n");
        return 2;
    }
    return 0;
}
