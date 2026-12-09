#pragma once

#include "seppia/engine.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace seppia {

using Clock = std::chrono::steady_clock;

struct JobBatch {
    std::vector<int32_t> tokens;
    std::optional<std::string> failure;
    bool end = false;

    bool empty() const noexcept { return tokens.empty() && !failure.has_value() && !end; }
};

class Job {
    const std::vector<int32_t> forced_tokens_;

  public:
    Job(std::vector<int32_t>&& prompt_ids, int max_new_tokens, Sampling sampling,
        std::vector<PromptImage>&& images = {});

    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    const std::string id;
    const std::vector<int32_t> prompt_ids;
    const std::vector<PromptImage> images;
    const int max_new_tokens;
    const Sampling sampling;
    const Clock::time_point submitted_at;

    void cancel() noexcept { cancel_.store(true, std::memory_order_release); }
    void stop_after_delivery() noexcept { protocol_stop_.store(true, std::memory_order_release); }
    bool is_cancelled() const noexcept {
        return cancel_.load(std::memory_order_acquire) ||
               protocol_stop_.load(std::memory_order_acquire);
    }
    CancelToken cancel_token() const noexcept { return CancelToken{&cancel_, &protocol_stop_}; }

    std::optional<Clock::time_point> started_at() const;
    int reused_tokens() const noexcept { return reused_tokens_.load(std::memory_order_acquire); }
    JobBatch take(Clock::duration timeout);

  private:
    friend class Scheduler;

    void mark_started();
    void record_reused_tokens(int reused) noexcept {
        reused_tokens_.store(reused > 0 ? reused : 0, std::memory_order_release);
        prefilled_.store(true, std::memory_order_release);
    }
    void push(const std::vector<int32_t>& tokens);
    void fail(std::string message);
    void finish();

    std::atomic<bool> cancel_{false};
    std::atomic<bool> protocol_stop_{false};
    std::atomic<int> reused_tokens_{0};
    std::atomic<int> emitted_tokens_{0};
    std::atomic<bool> prefilled_{false};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int32_t> tokens_;
    std::optional<std::string> failure_;
    std::optional<Clock::time_point> started_at_;
    bool end_ = false;
};

struct ActiveRequestStats {
    std::string request_id;
    std::string phase;
    int prompt_tokens = 0;
    std::optional<int> reused_tokens;
    int emitted_tokens = 0;
};

struct CompletedRequestStats {
    std::string request_id;
    GenerateStats generation;
};

struct SchedulerSlotStats {
    std::optional<ActiveRequestStats> active_request;
    std::optional<CompletedRequestStats> last_request;
};

struct SchedulerStats {
    int waiting = 0;
    bool running = false;
    int max_queue = 0;
    int slot_capacity = 1;
    int busy_slots = 0;
    std::vector<SchedulerSlotStats> slots;
};

class Scheduler {
  public:
    Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    bool submit(std::shared_ptr<Job> job);
    void withdraw(const std::shared_ptr<Job>& job);
    SchedulerStats stats(bool include_requests = true) const;
    void close();

  private:
    struct Delivery {
        int emitted = 0;
        std::optional<FinishReason> finish;
        Clock::time_point last_report;
        std::vector<int32_t> batch;
    };

    struct Slot {
        std::shared_ptr<Job> job;
        Delivery delivery;
        bool reserved = false;
        std::optional<CompletedRequestStats> last_request;
    };

    void worker_loop_serial();
    void worker_loop_slots();
    std::optional<GenerateStats> run_job(Job& job);
    bool prepare_slot(std::size_t index);
    void fail_slot(std::size_t index, const std::exception_ptr& error);
    void complete_slot(std::size_t index, std::optional<GenerateStats> stats);
    void start_job(Job& job, Delivery& delivery);
    bool deliver_tokens(Job& job, Delivery& delivery, std::span<const int32_t> tokens);
    void note_prefill(Job& job, int reused);

    Engine& engine_;
    const std::vector<int32_t> stop_list_;
    const std::unordered_set<int32_t> stop_set_;
    const int max_queue_;
    const int slot_capacity_;
    std::mutex close_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> waiting_;
    std::vector<Slot> slots_;
    int busy_slots_ = 0;
    bool closed_ = false;
    std::thread worker_;
};

}  // namespace seppia
