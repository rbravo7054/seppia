#include "engine/host/scheduler.h"

#include "core/host/log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

int validate_capacity(int capacity) {
    if (capacity < 1) throw std::invalid_argument("scheduler requires at least one engine slot");
    return capacity;
}

void log_request(const Job& job, const GenerateStats& st) {
    char fields[256];
    std::snprintf(fields, sizeof(fields),
                  "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
                  job.id.c_str(),
                  static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
                  st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
                  st.prefill_s, st.decode_s);
    log::emit("request", fields);
}

}  // namespace

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in,
         std::vector<PromptImage>&& images_in)
    : forced_tokens_(sampling_in.forced.begin(), sampling_in.forced.end()),
      id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_in)),
      images(std::move(images_in)),
      max_new_tokens(max_new_tokens_in),
      sampling([&] {
          sampling_in.forced = forced_tokens_;
          return std::move(sampling_in);
      }()),
      submitted_at(Clock::now()) {}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_.has_value() || end_; });
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.end = std::exchange(end_, false);
    return batch;
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    {
        std::lock_guard lock(mu_);
        tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    }
    cv_.notify_all();
}

void Job::fail(std::string message) {
    {
        std::lock_guard lock(mu_);
        failure_ = std::move(message);
    }
    cv_.notify_all();
}

void Job::finish() {
    {
        std::lock_guard lock(mu_);
        end_ = true;
    }
    cv_.notify_all();
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_queue_(std::max(0, max_queue)),
      slot_capacity_(validate_capacity(engine.slot_capacity())),
      slots_(static_cast<std::size_t>(slot_capacity_)),
      worker_([this] {
          if (slot_capacity_ == 1) worker_loop_serial();
          else worker_loop_slots();
      }) {}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    {
        std::lock_guard lock(mu_);
        const std::size_t in_flight = waiting_.size() + static_cast<std::size_t>(busy_slots_);
        const std::size_t limit = static_cast<std::size_t>(slot_capacity_) +
                                  static_cast<std::size_t>(max_queue_);
        if (closed_ || in_flight >= limit) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_all();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
    if (!job) return;
    job->cancel();
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) job->finish();
}

SchedulerStats Scheduler::stats(bool include_requests) const {
    std::lock_guard lock(mu_);
    SchedulerStats stats{
        .waiting = static_cast<int>(waiting_.size()),
        .running = busy_slots_ > 0,
        .max_queue = max_queue_,
        .slot_capacity = slot_capacity_,
        .busy_slots = busy_slots_,
    };
    if (!include_requests) return stats;
    stats.slots.reserve(slots_.size());
    for (const Slot& slot : slots_) {
        SchedulerSlotStats snapshot{.last_request = slot.last_request};
        if (slot.job) {
            const Job& job = *slot.job;
            const bool prefilled = job.prefilled_.load(std::memory_order_acquire);
            snapshot.active_request = ActiveRequestStats{
                .request_id = job.id,
                .phase = prefilled ? "decode" : (job.started_at() ? "prefill" : "admitting"),
                .prompt_tokens = static_cast<int>(job.prompt_ids.size()),
                .reused_tokens = prefilled ? std::optional(job.reused_tokens()) : std::nullopt,
                .emitted_tokens = job.emitted_tokens_.load(std::memory_order_acquire),
            };
        }
        stats.slots.push_back(std::move(snapshot));
    }
    return stats;
}

void Scheduler::close() {
    std::lock_guard close_lock(close_mu_);
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        for (auto& job : waiting_) {
            job->cancel();
            job->fail("server shutting down");
            job->finish();
        }
        waiting_.clear();
        for (const Slot& slot : slots_) {
            if (slot.job) slot.job->cancel();
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Scheduler::worker_loop_serial() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
            if (closed_) return;
            job = waiting_.front();
            waiting_.pop_front();
            slots_.front().job = job;
            ++busy_slots_;
        }
        complete_slot(0, run_job(*job));
    }
}

void Scheduler::worker_loop_slots() {
    std::size_t first = 0;
    std::vector<SlotStep> steps;
    steps.reserve(slots_.size());
    for (;;) {
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return closed_ || !waiting_.empty() || busy_slots_ > 0; });
            if (closed_ && busy_slots_ == 0) return;
            if (!closed_) {
                while (!waiting_.empty() && busy_slots_ < slot_capacity_) {
                    const auto& job = *waiting_.front();
                    const Prompt prompt{job.prompt_ids, job.images};
                    std::size_t selected = slots_.size();
                    std::size_t best = 0;
                    for (std::size_t i = 0; i < slots_.size(); ++i) {
                        if (slots_[i].job) continue;
                        const auto score = engine_.slot_prefix_score(i, prompt);
                        if (selected == slots_.size() || score > best) {
                            selected = i;
                            best = score;
                        }
                    }
                    slots_[selected].job = std::move(waiting_.front());
                    waiting_.pop_front();
                    ++busy_slots_;
                }
            }
        }
        steps.clear();
        for (std::size_t offset = 0; offset < slots_.size(); ++offset) {
            const std::size_t index = (first + offset) % slots_.size();
            if (prepare_slot(index)) steps.push_back(SlotStep{.index = index});
        }
        if (!steps.empty()) engine_.step_slots(steps);
        for (const SlotStep& step : steps) {
            if (step.error) fail_slot(step.index, step.error);
            else if (step.terminal) complete_slot(step.index, step.terminal);
        }
        first = (first + 1) % slots_.size();
    }
}

bool Scheduler::prepare_slot(std::size_t index) {
    Slot& slot = slots_[index];
    if (!slot.job) return false;
    if (slot.reserved) return true;
    Job& job = *slot.job;
    if (job.is_cancelled()) {
        complete_slot(index, std::nullopt);
        return false;
    }

    try {
        start_job(job, slot.delivery);
        slot.reserved = true;
        engine_.begin_slot(
            index, Prompt{job.prompt_ids, job.images}, job.max_new_tokens, job.sampling,
            stop_list_, [this, &slot, &job](std::span<const int32_t> tokens) {
                return deliver_tokens(job, slot.delivery, tokens);
            },
            job.cancel_token(), [this, &job](int reused) { note_prefill(job, reused); });
    } catch (...) {
        fail_slot(index, std::current_exception());
        return false;
    }
    return true;
}

void Scheduler::fail_slot(std::size_t index, const std::exception_ptr& error) {
    Job& job = *slots_[index].job;
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what());
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception");
    }
    complete_slot(index, std::nullopt);
}

void Scheduler::complete_slot(std::size_t index, std::optional<GenerateStats> stats) {
    Slot& slot = slots_[index];
    if (slot.reserved) {
        engine_.release_slot(index);
        slot.reserved = false;
    }
    if (slot_capacity_ > 1 && stats && stats->finish == FinishReason::cancelled &&
        !slot.job->cancel_.load(std::memory_order_acquire)) {
        if (slot.delivery.finish) stats->finish = *slot.delivery.finish;
        else if (slot.job->protocol_stop_.load(std::memory_order_acquire)) {
            stats->finish = FinishReason::stop;
        }
    }
    if (stats) log_request(*slot.job, *stats);
    std::shared_ptr<Job> finished;
    {
        std::lock_guard lock(mu_);
        if (stats) slot.last_request = CompletedRequestStats{slot.job->id, *stats};
        finished = std::move(slot.job);
        --busy_slots_;
    }
    finished->finish();
}

void Scheduler::start_job(Job& job, Delivery& delivery) {
    job.mark_started();
    delivery.emitted = 0;
    delivery.finish.reset();
    delivery.last_report = Clock::now();
    char started[128];
    std::snprintf(started, sizeof(started), "id=%s prompt=%zu", job.id.c_str(),
                  job.prompt_ids.size());
    log::emit("start", started);
}

bool Scheduler::deliver_tokens(Job& job, Delivery& delivery, std::span<const int32_t> tokens) {
    delivery.batch.clear();
    bool keep_going = true;
    for (int32_t tok : tokens) {
        if (job.is_cancelled()) {
            keep_going = false;
            break;
        }
        delivery.batch.push_back(tok);
        ++delivery.emitted;
        const auto now = Clock::now();
        if (now - delivery.last_report >= std::chrono::milliseconds(200)) {
            delivery.last_report = now;
            char progress[96];
            std::snprintf(progress, sizeof(progress), "id=%s generated=%d", job.id.c_str(),
                          delivery.emitted);
            log::progress("decode", progress);
        }
        const bool stop_token = stop_set_.contains(tok);
        const bool output_limit = delivery.emitted >= job.max_new_tokens;
        if (stop_token || output_limit) {
            delivery.finish = stop_token ? FinishReason::stop : FinishReason::length;
        }
        if (delivery.finish || job.is_cancelled()) {
            keep_going = false;
            break;
        }
    }
    job.emitted_tokens_.store(delivery.emitted, std::memory_order_release);
    job.push(delivery.batch);
    return keep_going;
}

void Scheduler::note_prefill(Job& job, int reused) {
    job.record_reused_tokens(reused);
    char done[96];
    std::snprintf(done, sizeof(done), "id=%s reused=%d", job.id.c_str(), reused);
    log::progress("prefilled", done);
}

std::optional<GenerateStats> Scheduler::run_job(Job& job) {
    if (job.is_cancelled()) return std::nullopt;
    Delivery delivery;
    start_job(job, delivery);

    try {
        const Prompt prompt{job.prompt_ids, job.images};
        return engine_.generate(
            prompt, job.max_new_tokens, job.sampling, stop_list_,
            [&](std::span<const int32_t> tokens) { return deliver_tokens(job, delivery, tokens); },
            job.cancel_token(), [&](int reused) { note_prefill(job, reused); });
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what());
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception");
    }
    return std::nullopt;
}

}  // namespace seppia
