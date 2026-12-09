#include "engine/host/fake.h"
#include "engine/host/scheduler.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

std::vector<int32_t> drain_job(Job& job, std::optional<std::string>* out_failure = nullptr) {
    std::vector<int32_t> tokens;
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    for (;;) {
        SEPPIA_TEST_CHECK(Clock::now() < deadline);
        JobBatch b = job.take(std::chrono::milliseconds(200));
        tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
        if (b.failure.has_value() && out_failure != nullptr) *out_failure = std::move(b.failure);
        if (b.end) break;
    }
    return tokens;
}

class SteppedEngine final : public Engine {
  public:
    std::string_view model_id() const noexcept override { return "test-stepped"; }
    bool has_vision() const noexcept override { return false; }
    int max_ctx_tokens() const noexcept override { return 350000; }
    LiveStats live_stats() const override { return {}; }
    int slot_capacity() const noexcept override { return 2; }
    std::size_t slot_prefix_score(std::size_t index, const Prompt& prompt) const noexcept override {
        return index == 1 && !prompt.ids.empty() && prompt.ids.front() == 55 ? 1 : 0;
    }

    GenerateStats generate(const Prompt&, int, const Sampling&, std::span<const int32_t>,
                           const TokensCallback&, CancelToken, const PrefillCallback&) override {
        throw std::logic_error("slot scheduler called the serial engine method");
    }

    void begin_slot(std::size_t index, const Prompt& prompt, int, const Sampling&,
                    std::span<const int32_t>, TokensCallback tokens, CancelToken cancel,
                    PrefillCallback prefill) override {
        Slot& slot = slots_.at(index);
        if (slot.tokens) throw std::logic_error("slot reused before release");
        slot = Slot{.tag = prompt.ids.front(), .tokens = std::move(tokens),
                    .cancel = cancel, .prefill = std::move(prefill)};
        if (slot.tag == 99) throw std::logic_error("test begin failure");
    }

    std::optional<GenerateStats> step_slot(std::size_t index) override {
        Slot& slot = slots_.at(index);
        GenerateStats stats{.prompt_tokens = 1, .reused_tokens = 1, .generated_tokens = slot.emitted};
        if (slot.cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        if (slot.emitted > 0 && !finish_permitted.load()) {
            std::this_thread::yield();
            return std::nullopt;
        }
        if (slot.emitted == 0) slot.prefill(1);
        const int32_t token = slot.tag * 10 + slot.emitted;
        ++slot.emitted;
        const bool keep_delivering = slot.tokens(std::span(&token, 1));
        if (keep_delivering && slot.emitted < 2) return std::nullopt;
        if (!keep_delivering) stats.finish = FinishReason::cancelled;
        stats.generated_tokens = slot.emitted;
        return stats;
    }

    void release_slot(std::size_t index) noexcept override {
        if (slots_[index].tokens) {
            slots_[index] = {};
            ++released;
        }
    }

    std::atomic<bool> finish_permitted{false};
    std::atomic<int> released{0};

  private:
    struct Slot {
        int32_t tag = 0;
        int emitted = 0;
        TokensCallback tokens;
        CancelToken cancel;
        PrefillCallback prefill;
    };

    std::array<Slot, 2> slots_;
};

void test_bounded_slots_and_release() {
    SteppedEngine engine;
    Scheduler scheduler(engine, {}, 1);
    auto first = std::make_shared<Job>(std::vector<int32_t>{1}, 5, Sampling{});
    auto second = std::make_shared<Job>(std::vector<int32_t>{2}, 5, Sampling{});
    auto waiting = std::make_shared<Job>(std::vector<int32_t>{3}, 5, Sampling{});
    auto rejected = std::make_shared<Job>(std::vector<int32_t>{4}, 5, Sampling{});
    SEPPIA_TEST_CHECK(scheduler.submit(first));
    SEPPIA_TEST_CHECK(scheduler.submit(second));
    const auto first_open = first->take(std::chrono::seconds(3));
    const auto second_open = second->take(std::chrono::seconds(3));
    SEPPIA_TEST_EQ(first_open.tokens, std::vector<int32_t>{10});
    SEPPIA_TEST_EQ(second_open.tokens, std::vector<int32_t>{20});
    SEPPIA_TEST_CHECK(!first_open.end && !second_open.end);
    SEPPIA_TEST_CHECK(scheduler.submit(waiting));
    SEPPIA_TEST_CHECK(!scheduler.submit(rejected));
    const auto full = scheduler.stats();
    SEPPIA_TEST_EQ(full.busy_slots, 2);
    SEPPIA_TEST_EQ(full.waiting, 1);
    SEPPIA_TEST_CHECK(!waiting->started_at());

    scheduler.withdraw(first);
    SEPPIA_TEST_CHECK(drain_job(*first).empty());
    const auto third_open = waiting->take(std::chrono::seconds(3));
    SEPPIA_TEST_EQ(third_open.tokens, std::vector<int32_t>{30});
    const auto isolated = scheduler.stats();
    SEPPIA_TEST_CHECK(isolated.slots[0].active_request.has_value());
    SEPPIA_TEST_EQ(isolated.slots[0].active_request->request_id, waiting->id);
    SEPPIA_TEST_CHECK(isolated.slots[0].last_request.has_value());
    SEPPIA_TEST_EQ(isolated.slots[0].last_request->request_id, first->id);
    SEPPIA_TEST_CHECK(isolated.slots[0].last_request->generation.finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(isolated.slots[1].active_request.has_value());
    SEPPIA_TEST_EQ(isolated.slots[1].active_request->request_id, second->id);

    engine.finish_permitted = true;
    SEPPIA_TEST_EQ(drain_job(*second), std::vector<int32_t>{21});
    SEPPIA_TEST_EQ(drain_job(*waiting), std::vector<int32_t>{31});
    SEPPIA_TEST_EQ(engine.released.load(), 3);
    SEPPIA_TEST_EQ(scheduler.stats().busy_slots, 0);

    auto failure = std::make_shared<Job>(std::vector<int32_t>{99}, 5, Sampling{});
    SEPPIA_TEST_CHECK(scheduler.submit(failure));
    std::optional<std::string> error;
    (void)drain_job(*failure, &error);
    SEPPIA_TEST_CHECK(error && error->find("test begin failure") != std::string::npos);
    SEPPIA_TEST_EQ(engine.released.load(), 4);
}

void test_slot_shutdown_releases_all() {
    SteppedEngine engine;
    Scheduler scheduler(engine, {}, 1);
    auto first = std::make_shared<Job>(std::vector<int32_t>{1}, 5, Sampling{});
    auto second = std::make_shared<Job>(std::vector<int32_t>{2}, 5, Sampling{});
    auto waiting = std::make_shared<Job>(std::vector<int32_t>{3}, 5, Sampling{});
    SEPPIA_TEST_CHECK(scheduler.submit(first));
    SEPPIA_TEST_CHECK(scheduler.submit(second));
    SEPPIA_TEST_CHECK(scheduler.submit(waiting));
    SEPPIA_TEST_EQ(first->take(std::chrono::seconds(3)).tokens, std::vector<int32_t>{10});
    SEPPIA_TEST_EQ(second->take(std::chrono::seconds(3)).tokens, std::vector<int32_t>{20});
    scheduler.close();
    SEPPIA_TEST_CHECK(drain_job(*first).empty());
    SEPPIA_TEST_CHECK(drain_job(*second).empty());
    std::optional<std::string> error;
    SEPPIA_TEST_CHECK(drain_job(*waiting, &error).empty());
    SEPPIA_TEST_CHECK(error && error->find("shutting down") != std::string::npos);
    SEPPIA_TEST_EQ(engine.released.load(), 2);
    SEPPIA_TEST_EQ(scheduler.stats().busy_slots, 0);
}

void test_slot_prefix_affinity() {
    SteppedEngine engine;
    Scheduler scheduler(engine, {}, 0);
    auto warm = std::make_shared<Job>(std::vector<int32_t>{55}, 5, Sampling{});
    SEPPIA_TEST_CHECK(scheduler.submit(warm));
    SEPPIA_TEST_EQ(warm->take(std::chrono::seconds(3)).tokens, std::vector<int32_t>{550});
    const auto stats = scheduler.stats();
    SEPPIA_TEST_CHECK(!stats.slots[0].active_request);
    SEPPIA_TEST_CHECK(stats.slots[1].active_request.has_value());
    SEPPIA_TEST_EQ(stats.slots[1].active_request->request_id, warm->id);
    engine.finish_permitted = true;
    SEPPIA_TEST_EQ(drain_job(*warm), std::vector<int32_t>{551});
}

void test_slot_finish_attribution() {
    SteppedEngine engine;
    Scheduler scheduler(engine, {10}, 0);
    auto stop_token = std::make_shared<Job>(std::vector<int32_t>{1}, 5, Sampling{});
    auto parsed_stop = std::make_shared<Job>(std::vector<int32_t>{2}, 5, Sampling{});
    SEPPIA_TEST_CHECK(scheduler.submit(stop_token));
    SEPPIA_TEST_EQ(drain_job(*stop_token), std::vector<int32_t>{10});
    SEPPIA_TEST_CHECK(scheduler.stats().slots[0].last_request->generation.finish == FinishReason::stop);

    SEPPIA_TEST_CHECK(scheduler.submit(parsed_stop));
    SEPPIA_TEST_EQ(parsed_stop->take(std::chrono::seconds(3)).tokens, std::vector<int32_t>{20});
    parsed_stop->stop_after_delivery();
    SEPPIA_TEST_CHECK(drain_job(*parsed_stop).empty());
    const auto stats = scheduler.stats();
    SEPPIA_TEST_EQ(stats.slots[0].last_request->request_id, parsed_stop->id);
    SEPPIA_TEST_CHECK(stats.slots[0].last_request->generation.finish == FinishReason::stop);
}

void test_zero_copy_prompt_move() {
    std::vector<int32_t> prompt(65536, 42);
    const int32_t* original_ptr = prompt.data();
    auto job = std::make_shared<Job>(std::move(prompt), 16, Sampling{});
    SEPPIA_TEST_EQ(job->prompt_ids.data(), original_ptr);
    SEPPIA_TEST_EQ(job->prompt_ids.size(), std::size_t{65536});

    std::array<int32_t, 2> forced{7, 8};
    auto forced_job = std::make_shared<Job>(std::vector<int32_t>{1}, 2, Sampling{.forced = forced});
    forced.fill(0);
    SEPPIA_TEST_EQ(forced_job->sampling.forced[0], 7);
    SEPPIA_TEST_EQ(forced_job->sampling.forced[1], 8);
}

void test_fifo_and_bounded_queue() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    std::mutex order_mu;
    std::vector<int32_t> order;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started_first = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_first; });
        }
        {
            std::lock_guard lk(order_mu);
            order.push_back(tag);
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));

    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started_first; });
    }

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 8, Sampling{});

    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(!sched.submit(j4));

    const SchedulerStats st = sched.stats();
    SEPPIA_TEST_CHECK(st.running);
    SEPPIA_TEST_EQ(st.waiting, 2);
    SEPPIA_TEST_EQ(st.max_queue, 2);

    {
        std::lock_guard lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    const auto out1 = drain_job(*j1);
    const auto out2 = drain_job(*j2);
    const auto out3 = drain_job(*j3);

    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(out1[0], 10);
    SEPPIA_TEST_EQ(out2[0], 20);
    SEPPIA_TEST_EQ(out3[0], 30);

    SEPPIA_TEST_EQ(order.size(), std::size_t{3});
    SEPPIA_TEST_EQ(order[0], 1);
    SEPPIA_TEST_EQ(order[1], 2);
    SEPPIA_TEST_EQ(order[2], 3);
}

void test_mid_run_cancel_token() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.default_tokens.assign(50, 77);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3}, 50, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(job));

    int received = 0;
    for (;;) {
        JobBatch b = job->take(std::chrono::milliseconds(100));
        received += static_cast<int>(b.tokens.size());
        if (received >= 2) sched.withdraw(job);
        if (b.end) break;
    }

    SEPPIA_TEST_CHECK(received >= 2);
    SEPPIA_TEST_CHECK(received < 50);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(calls[0].cancelled);
    SEPPIA_TEST_CHECK(calls[0].finish == FinishReason::cancelled);
}

void test_close_fails_waiting_jobs() {
    std::mutex mu;
    std::condition_variable cv;
    bool running = false;

    FakeConfig cfg;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(100, 5);
    cfg.on_start = [&] {
        std::lock_guard lk(mu);
        running = true;
        cv.notify_all();
    };
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return running; });
    }
    SEPPIA_TEST_CHECK(sched.submit(j2));
    sched.close();

    std::optional<std::string> err;
    (void)drain_job(*j2, &err);
    SEPPIA_TEST_CHECK(err.has_value());
    SEPPIA_TEST_CHECK(err->find("shutting down") != std::string::npos);
}

}  // namespace

int main() {
    return seppia::test::run("engine_scheduler", [] {
        test_zero_copy_prompt_move();
        test_fifo_and_bounded_queue();
        test_mid_run_cancel_token();
        test_close_fails_waiting_jobs();
        test_bounded_slots_and_release();
        test_slot_shutdown_releases_all();
        test_slot_prefix_affinity();
        test_slot_finish_attribution();
    });
}
