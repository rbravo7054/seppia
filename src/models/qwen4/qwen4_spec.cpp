#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "models/common/spec_helpers.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_token_host(State& st, int vocab_size, Stream stream, const nn::Sampler& sampler,
                          kernels::head::SamplerRng& rng, const kernels::head::Workspace& hws,
                          const float* logits_dev, const LogitModifier& modifier,
                          TokenConstraint* constraint) {
    const float* modified =
        modifier.apply(logits_dev, st.dev_logits, nullptr, 1, vocab_size, stream);
    const float* masked = apply_single_bitmask(bitmask_buf(st), modified, st.dev_logits,
                                               vocab_size, vocab_size, constraint, stream);
    nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), stream);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, vocab_size}, st.dev_argmax, vocab_size, hws);
    } else {
        sampler.sample(c, {masked, 1, vocab_size}, rng, st.dev_argmax, vocab_size, hws);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return *st.host_out_token_pinned;
}

}

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    state_->host_pos_pinned[0] = static_cast<int64_t>(position);
    state_->host_pos_pinned[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    state_->last_set_m = m;
    state_->cur_pos = position;

    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_));
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    const float* logits = run_decode_impl(1, true, false);
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_);
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

Qwen4Runtime::WideVerifyOut Qwen4Runtime::verify_wide_round(
    std::span<const int32_t> batch_tokens, int round_pos, bool need_dflash_taps,
    const nn::Sampler& sampler, const kernels::head::Workspace& hws, const LogitModifier& modifier,
    TokenConstraint* constraint, draft::Drafter& drafter) {
    const int m = static_cast<int>(batch_tokens.size());
    const int k_draft = m - 1;
    copy_wide_checkpoint(true);
    const WidePassOut wp = run_wide_layers(batch_tokens, round_pos, 0, need_dflash_taps, true);

    WideVerifyOut out{0, 0, wp.taps_ptr};
    const nn::LmHead lm_head = make_lm_head();
    const int c_mark = constraint != nullptr ? constraint->checkpoint() : 0;
    bool mismatch = false;
    for (int off = 0; off < m && !mismatch; off += k_max_decode_m) {
        const int slice_m = std::min(k_max_decode_m, m - off);
        nn::Ctx lm_ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                       state_->decode_scratch.capacity_bytes(), stream_);
        const nn::Tensor<const __nv_bfloat16> h_slice{
            wp.final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
            model_.hidden};
        lm_head.forward(lm_ctx, h_slice, {state_->dev_logits, slice_m, model_.vocab_size});
        const float* slice_logits = modifier.apply(state_->dev_logits, state_->dev_logits, nullptr,
                                                   slice_m, model_.vocab_size, stream_);
        if (constraint != nullptr) {
            const std::span<const int32_t> slice_draft =
                slice_m > 1 ? batch_tokens.subspan(static_cast<std::size_t>(off + 1),
                                                   static_cast<std::size_t>(slice_m - 1))
                            : std::span<const int32_t>{};
            apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                                model_.vocab_size, slice_draft, constraint, stream_);
            slice_logits = state_->dev_logits;
        }
        sampler.argmax(lm_ctx, {slice_logits, slice_m, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, hws);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                   static_cast<std::size_t>(slice_m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_));
        cuda::sync_download(stream_);

        for (int j = 0; j < slice_m; ++j) {
            const int r = off + j;
            const int32_t target_tok = state_->host_draft_tokens_pinned[j];
            if (r < k_draft) {
                if (target_tok == batch_tokens[static_cast<std::size_t>(r + 1)]) {
                    out.accepted = r + 1;
                } else {
                    out.next_tok = target_tok;
                    mismatch = true;
                    break;
                }
            } else {
                out.next_tok = target_tok;
            }
        }
        if (!mismatch && constraint != nullptr && off + slice_m < m) {
            for (int j = 0; j < slice_m; ++j) {
                constraint->accept(batch_tokens[static_cast<std::size_t>(off + j + 1)]);
            }
        }
    }
    if (constraint != nullptr) constraint->rollback_to(c_mark);
    drafter.on_wide_round(k_draft, out.accepted);
    return out;
}

const uint16_t* Qwen4Runtime::replay_wide_accepted(std::span<const int32_t> tokens, int round_pos,
                                                   bool need_dflash_taps,
                                                   const uint16_t* decode_taps_dev) {
    copy_wide_checkpoint(false);
    const int n = static_cast<int>(tokens.size());
    if (n <= k_max_decode_m) {
        set_inputs(tokens, round_pos);
        (void)run_decode_impl(n, true, false);
        return decode_taps_dev;
    }
    return run_wide_layers(tokens, round_pos, 1, need_dflash_taps, false).taps_ptr;
}

void Qwen4Runtime::rollback_recurrent_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m - 1,
                 "qwen4: invalid rollback snapshot index");
    kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
                                           state_->rollback_regions_count,
                                           state_->rollback_total_ctas, accepted_idx, stream_);
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    PlainDecodeContinuation continuation = begin_plain_decode(
        first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids, prompt_ids);
    while (!continuation.done) step_plain_decode(continuation, on_tokens, cancel);
    return continuation.stats;
}

Qwen4Runtime::PlainDecodeContinuation Qwen4Runtime::begin_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, std::span<const int32_t> prompt_ids) {
    PlainDecodeContinuation out{};
    out.owner = this;
    out.max_new_tokens = max_new_tokens;
    out.pos = start_pos;
    out.stats.finish = FinishReason::length;
    if (max_new_tokens <= 0) {
        out.done = true;
        return out;
    }
    out.logits = first_logits_dev;
    const std::size_t forced_count =
        std::min(sampling.forced.size(), static_cast<std::size_t>(max_new_tokens));
    out.forced.assign(sampling.forced.begin(), sampling.forced.begin() + forced_count);
    out.stop_ids.assign(stop_ids.begin(), stop_ids.end());
    out.constraint_owner = sampling.constraint;
    out.constraint = out.constraint_owner.get();
    out.sampler = nn::Sampler{to_sampling_params(sampling)};
    out.rng = kernels::head::SamplerRng{resolve_seed(sampling.seed), 0ULL};
    out.modifier.begin(state_->penalty_buf, sampling, prompt_ids, stream_);
    return out;
}

void Qwen4Runtime::step_plain_decode(
    PlainDecodeContinuation& ctn,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    if (ctn.owner != this) {
        throw std::invalid_argument("qwen4: plain continuation belongs to another runtime");
    }
    if (ctn.done) return;
    if (cancel.is_requested()) {
        ctn.stats.finish = FinishReason::cancelled;
        ctn.done = true;
        return;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    const int gen_idx = ctn.stats.generated_tokens;
    const int32_t tok = static_cast<std::size_t>(gen_idx) < ctn.forced.size()
                            ? ctn.forced[static_cast<std::size_t>(gen_idx)]
                            : sample_token_host(*state_, model_.vocab_size, stream_,
                                                ctn.sampler, ctn.rng, hws, ctn.logits,
                                                ctn.modifier, ctn.constraint);
    if (ctn.constraint != nullptr) ctn.constraint->accept(tok);
    ctn.modifier.commit(std::span<const int32_t>(&tok, 1), stream_);
    ++ctn.stats.generated_tokens;
    ++ctn.stats.rounds;

    if (on_tokens) {
        const std::array<int32_t, 1> emitted{tok};
        if (!on_tokens(emitted)) {
            ctn.stats.finish = FinishReason::cancelled;
            ctn.done = true;
            return;
        }
    }
    if (is_stop_token(tok, ctn.stop_ids)) {
        ctn.stats.finish = FinishReason::stop;
        ctn.done = true;
        return;
    }
    if (gen_idx + 1 >= ctn.max_new_tokens) {
        ctn.stats.finish = FinishReason::length;
        ctn.done = true;
        return;
    }
    if (ctn.pos >= state_->max_ctx) {
        ctn.stats.finish = FinishReason::ctx_limit;
        ctn.done = true;
        return;
    }
    ctn.logits = decode_logits(tok, ctn.pos);
    ++ctn.pos;
}

class Qwen4Runtime::BoundedSpec final : public DecodeCursor {
  public:
    BoundedSpec(Qwen4Runtime& runtime, SpecDecodeContinuation continuation)
        : runtime_(runtime), continuation_(std::move(continuation)) {}

    std::optional<SpecStats> step(const TokensCallback& on_tokens, CancelToken cancel) override {
        if (!continuation_.done) runtime_.step_spec_decode(continuation_, on_tokens, cancel);
        if (continuation_.done) return continuation_.stats;
        return std::nullopt;
    }

    bool advances_drafter() const noexcept override { return true; }

  private:
    Qwen4Runtime& runtime_;
    SpecDecodeContinuation continuation_;
};

class Qwen4Runtime::BoundedPlain final : public DecodeCursor {
  public:
    BoundedPlain(Qwen4Runtime& runtime, PlainDecodeContinuation continuation)
        : runtime_(runtime), continuation_(std::move(continuation)) {}

    std::optional<SpecStats> step(const TokensCallback& on_tokens, CancelToken cancel) override {
        if (!continuation_.done) runtime_.step_plain_decode(continuation_, on_tokens, cancel);
        if (continuation_.done) return continuation_.stats;
        return std::nullopt;
    }

    bool advances_drafter() const noexcept override { return false; }

  private:
    Qwen4Runtime& runtime_;
    PlainDecodeContinuation continuation_;
};

std::unique_ptr<DecodeCursor> Qwen4Runtime::start_bounded_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter* drafter,
    std::span<const int32_t> prompt_ids) {
    if (drafter != nullptr && sampling.forced.empty() && !state_->gdn_conv_snap.empty()) {
        return std::make_unique<BoundedSpec>(
            *this, begin_spec_decode(first_logits_dev, start_pos, max_new_tokens, sampling,
                                     stop_ids, *drafter, prompt_ids));
    }
    return std::make_unique<BoundedPlain>(
        *this, begin_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling,
                                  stop_ids, prompt_ids));
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    if (!sampling.forced.empty() || state_->gdn_conv_snap.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }
    auto continuation = begin_spec_decode(first_logits_dev, start_pos, max_new_tokens, sampling,
                                          stop_ids, drafter, prompt_ids);
    while (!continuation.done) step_spec_decode(continuation, on_tokens, cancel);
    return continuation.stats;
}

Qwen4Runtime::SpecDecodeContinuation Qwen4Runtime::begin_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    std::span<const int32_t> prompt_ids) {
    SpecDecodeContinuation out{};
    out.owner = this;
    out.max_new_tokens = max_new_tokens;
    out.pos = start_pos;
    out.stats.finish = FinishReason::length;
    if (max_new_tokens <= 0) {
        out.done = true;
        return out;
    }
    out.first_logits_dev = first_logits_dev;
    out.stop_ids.assign(stop_ids.begin(), stop_ids.end());
    out.constraint_owner = sampling.constraint;
    out.constraint = out.constraint_owner.get();
    out.drafter = &drafter;
    out.sampler = nn::Sampler{to_sampling_params(sampling)};
    out.rng = kernels::head::SamplerRng{resolve_seed(sampling.seed), 0ULL};
    out.modifier.begin(state_->penalty_buf, sampling, prompt_ids, stream_);
    out.taps_dev = wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                                 : (drafter.has_taps() ? state_->dev_taps : nullptr);
    out.wide_chunk_cap = prefill_chunk_cap();
    out.can_wide_verify = (out.sampler.params.temperature <= 0.0f) &&
                          !out.modifier.has_penalties() &&
                          (wide_ckpt_bytes() <= state_->snap_scratch_bytes) &&
                          (out.wide_chunk_cap > k_max_decode_m);
    out.need_dflash_taps = drafter.has_taps() && num_taps_ > 0;
    return out;
}

void Qwen4Runtime::step_spec_decode(
    SpecDecodeContinuation& ctn,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    if (ctn.owner != this) {
        throw std::invalid_argument("qwen4: speculative continuation belongs to another runtime");
    }
    if (ctn.done) return;

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};
    auto next_draft_seed = [&]() noexcept { return ctn.draft_seed++; };
    auto finish = [&]() { ctn.done = true; };

    const uint16_t* const taps_dev = ctn.taps_dev;

    // Initialization emits the first token, then persists the draft proposal.
    // Keeping it separate makes every subsequent call perform at most one full verify round.
    if (!ctn.initialized) {
        ctn.anchor = sample_token_host(*state_, model_.vocab_size, stream_, ctn.sampler,
                                       ctn.rng, hws, ctn.first_logits_dev, ctn.modifier,
                                       ctn.constraint);
        if (ctn.constraint != nullptr) ctn.constraint->accept(ctn.anchor);
        ctn.modifier.commit(std::span<const int32_t>(&ctn.anchor, 1), stream_);
        ++ctn.stats.generated_tokens;
        if (on_tokens) {
            const std::array<int32_t, 1> emitted{ctn.anchor};
            if (!on_tokens(emitted)) {
                ctn.stats.finish = FinishReason::cancelled;
                finish();
                return;
            }
        }
        if (is_stop_token(ctn.anchor, ctn.stop_ids)) {
            ctn.stats.finish = FinishReason::stop;
            finish();
            return;
        }
        if (ctn.stats.generated_tokens >= ctn.max_new_tokens) {
            ctn.stats.finish = FinishReason::length;
            finish();
            return;
        }
        if (ctn.pos >= state_->max_ctx) {
            ctn.stats.finish = FinishReason::ctx_limit;
            finish();
            return;
        }
        ctn.draft_seed = ctn.rng.seed;
        ctn.drafter->set_sampling(ctn.sampler.params.top_k, ctn.sampler.params.top_p);
        ctn.proposal = ctn.drafter->propose(ctn.anchor, ctn.pos, ctn.sampler.params.temperature,
                                             next_draft_seed(), stream_);
        ctn.initialized = true;
        return;
    }

    if (cancel.is_requested()) {
        ctn.stats.finish = FinishReason::cancelled;
        finish();
        return;
    }
    if (ctn.pos >= state_->max_ctx) {
        ctn.stats.finish = FinishReason::ctx_limit;
        finish();
        return;
    }

    const bool can_wide_verify = ctn.can_wide_verify;
    const bool need_dflash_taps = ctn.need_dflash_taps;
    const int rem_ctx = state_->max_ctx - ctn.pos;
    const int rem_gen = ctn.max_new_tokens - ctn.stats.generated_tokens;
    const int round_pos = ctn.pos;
    auto& batch_tokens = ctn.batch_tokens;
    auto& committed = ctn.committed;

    int wide_k = 0;
    if (can_wide_verify) {
        const int wide_cap = std::min({draft::k_suffix_wide_max_tokens, ctn.wide_chunk_cap - 1,
                                       rem_ctx - 1, rem_gen - 1});
        if (wide_cap >= k_max_decode_m) {
            wide_k = ctn.drafter->wide_draft_tokens(
                std::span<int32_t>(batch_tokens.data() + 1, static_cast<std::size_t>(wide_cap)),
                ctn.sampler.params.temperature);
            if (ctn.constraint != nullptr && wide_k > 0) {
                wide_k = clip_constrained_draft(
                    ctn.constraint, std::span<const int32_t>(batch_tokens.data() + 1,
                                                             static_cast<std::size_t>(wide_k)));
            }
        }
    }

    const bool is_wide = wide_k >= k_max_decode_m;
    int k_draft = 0;
    int accepted = 0;
    int32_t next_tok = 0;
    const uint16_t* round_taps_ptr = taps_dev;

    if (is_wide) {
        k_draft = wide_k;
        batch_tokens[0] = ctn.anchor;
        const WideVerifyOut wv = verify_wide_round(
            std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(k_draft + 1)),
            round_pos, need_dflash_taps, ctn.sampler, hws, ctn.modifier, ctn.constraint,
            *ctn.drafter);
        accepted = wv.accepted;
        next_tok = wv.next_tok;
        round_taps_ptr = wv.taps_ptr;
    } else {
        const int max_k = std::min({ctn.proposal.max_tokens, k_max_decode_m - 1,
                                    rem_ctx - 1, rem_gen - 1});
        k_draft = download_draft_tokens(ctn.proposal, max_k, state_->host_draft_count_pinned,
                                        state_->host_draft_tokens_pinned, stream_);
        if (ctn.constraint != nullptr && k_draft > 0) {
            k_draft = clip_constrained_draft(
                ctn.constraint, std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                         static_cast<std::size_t>(k_draft)));
        }
        if (k_draft == 0) {
            const float* logits = decode_logits(ctn.anchor, round_pos);
            ctn.pos = round_pos + 1;
            const int32_t single_tok = sample_token_host(
                *state_, model_.vocab_size, stream_, ctn.sampler, ctn.rng, hws, logits,
                ctn.modifier, ctn.constraint);
            if (ctn.constraint != nullptr) ctn.constraint->accept(single_tok);
            ctn.modifier.commit(std::span<const int32_t>(&single_tok, 1), stream_);
            ++ctn.stats.generated_tokens;
            ++ctn.stats.rounds;
            bool hit_cancel = false;
            if (on_tokens) {
                const std::array<int32_t, 1> emitted{single_tok};
                if (!on_tokens(emitted)) hit_cancel = true;
            }
            const bool hit_stop = is_stop_token(single_tok, ctn.stop_ids);
            const bool hit_len = ctn.stats.generated_tokens >= ctn.max_new_tokens;
            const bool hit_ctx = ctn.pos >= state_->max_ctx;
            if (hit_cancel || hit_stop || hit_len || hit_ctx || cancel.is_requested()) {
                ctn.drafter->finish_round({}, nullptr, taps_dev, round_pos + 1, stream_);
                ctn.stats.finish = finish_reason_of(hit_cancel || cancel.is_requested(), hit_stop,
                                                     hit_len);
                finish();
                return;
            }
            const std::array<int32_t, 1> verified{single_tok};
            ctn.anchor = single_tok;
            ctn.proposal = ctn.drafter->advance(
                verified, nullptr, taps_dev, round_pos + 1, ctn.sampler.params.temperature,
                next_draft_seed(), stream_);
            return;
        }

        const int m = k_draft + 1;
        batch_tokens[0] = ctn.anchor;
        for (int i = 0; i < k_draft; ++i) {
            batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_draft_tokens_pinned[i];
        }
        if (state_->qsa_tail_arena.capacity_bytes() > 0) {
            CUDA_CHECK(cudaMemcpyAsync(state_->qsa_tail_snap_arena.data(),
                                       state_->qsa_tail_arena.data(),
                                       state_->qsa_tail_arena.capacity_bytes(),
                                       cudaMemcpyDeviceToDevice, stream_));
        }
        set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                   round_pos);
        const float* logits = run_decode_impl(m, true, true);
        logits = ctn.modifier.apply(logits, state_->dev_logits, state_->dev_tokens + 1, m,
                                    model_.vocab_size, stream_);
        if (ctn.constraint != nullptr) {
            apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                                model_.vocab_size,
                                std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                         static_cast<std::size_t>(k_draft)),
                                ctn.constraint, stream_);
        }
        draft::Proposal clipped = ctn.proposal;
        clipped.max_tokens = k_draft;
        clipped.host_count = k_draft;
        clipped.count_dev = nullptr;
        nn::Ctx ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                    state_->decode_scratch.capacity_bytes(), stream_);
        ctn.sampler.verify(ctx, {logits, m, model_.vocab_size}, clipped, ctn.rng,
                           state_->dev_accept, model_.vocab_size, vsc, hws);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                   stream_));
        cuda::sync_download(stream_);
        accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
        next_tok = state_->host_accept_pinned->next;
    }

    for (int i = 0; i < accepted; ++i) {
        committed[static_cast<std::size_t>(i)] = batch_tokens[static_cast<std::size_t>(i + 1)];
    }
    committed[static_cast<std::size_t>(accepted)] = next_tok;
    const int round_len = accepted + 1;
    bool hit_stop = false;
    int emit_n = 0;
    for (int i = 0; i < round_len; ++i) {
        if (ctn.stats.generated_tokens + emit_n >= ctn.max_new_tokens) break;
        ++emit_n;
        if (is_stop_token(committed[static_cast<std::size_t>(i)], ctn.stop_ids)) {
            hit_stop = true;
            break;
        }
    }
    ctn.stats.rounds += 1;
    ctn.stats.accepted_tokens += accepted;
    ctn.stats.generated_tokens += emit_n;
    const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
    bool hit_cancel = cancel.is_requested();
    if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) hit_cancel = true;
    const bool hit_len = ctn.stats.generated_tokens >= ctn.max_new_tokens;
    const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
    const bool terminal = hit_cancel || hit_stop || hit_len || hit_ctx;
    const int keep_acc = terminal ? std::max(0, emit_n - 1) : accepted;

    if (keep_acc < k_draft) {
        if (is_wide) {
            round_taps_ptr = replay_wide_accepted(
                std::span<const int32_t>(batch_tokens.data(),
                                         static_cast<std::size_t>(keep_acc + 1)),
                round_pos, need_dflash_taps, taps_dev);
        } else {
            rollback_recurrent_to(keep_acc);
            const int idx_hd =
                model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
            const int idx_ratio = model_.indexer_compress_ratio > 0
                                      ? model_.indexer_compress_ratio
                                      : k_idx_compress;
            kernels_q4::restore_qsa_tail(
                static_cast<const __nv_bfloat16*>(state_->qsa_spec_keys_arena.data()),
                static_cast<const float*>(state_->qsa_tail_snap_arena.data()),
                static_cast<float*>(state_->qsa_tail_arena.data()), state_->num_full,
                static_cast<int>(state_->qsa_tail_stride_bytes / sizeof(float)),
                static_cast<int>(state_->qsa_spec_keys_stride_bytes / sizeof(__nv_bfloat16)),
                idx_hd, k_draft + 1, idx_ratio, idx_hd, round_pos, round_pos + keep_acc + 1,
                stream_);
        }
    }
    for (int i = 0; i <= keep_acc; ++i) {
        state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
    }
    ctn.pos = round_pos + keep_acc + 1;
    state_->cur_pos = ctn.pos;

    if (terminal) {
        ctn.drafter->finish_round(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
            nullptr, round_taps_ptr, round_pos + 1, stream_);
        ctn.stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
        finish();
        return;
    }

    if (ctn.constraint != nullptr) {
        for (int i = 0; i < round_len; ++i) ctn.constraint->accept(committed[i]);
    }
    ctn.modifier.commit(std::span<const int32_t>(committed.data(),
                                                 static_cast<std::size_t>(round_len)),
                        stream_);
    ctn.anchor = next_tok;
    ctn.proposal = ctn.drafter->advance(
        std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)), nullptr,
        round_taps_ptr, round_pos + 1, ctn.sampler.params.temperature, next_draft_seed(),
        stream_);
    return;
}

}  // namespace seppia::models::qwen4
