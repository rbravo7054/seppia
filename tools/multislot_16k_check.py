#!/usr/bin/env python3
"""Exact 16K natural-response cold/warm solo+pair post-check for capacity 1 or 2."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request


MODEL = "qwen4-35b-a3b-ud-q4_k_xl"
CONTEXT = 150000
PROMPT_TOKENS = 16384
FIXTURE_PATH = Path(__file__).resolve().parents[1] / "benchmarks/multislot/exact16k.json"
MARKER = "copper-orchid"


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def api(base: str, path: str, body: dict | None = None, timeout: float = 12) -> dict:
    payload = None if body is None else json.dumps(body).encode()
    native_metrics = path == "/metrics"
    if native_metrics:
        path = "/v1/stats"
    request = urllib.request.Request(base + path, payload, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.load(response)
    return adapt_native_metrics(value) if native_metrics else value


def adapt_native_metrics(stats: dict) -> dict:
    """Adapt native slot stats for this client; no server-side wrapper required."""
    slots = stats.get("slots") or {}
    queue = stats.get("queue") or {}
    details = slots.get("details") or []
    records = []
    live_slots = []
    for slot in details:
        active = slot.get("active_request") or {}
        live_slots.append({"slot": slot["index"], "state": active.get("phase", "idle"),
                           "request_id": active.get("id")})
        last = slot.get("last_request") or {}
        if last.get("id"):
            records.append({"id": last["id"], "native_request_id": last["id"],
                            "finish": last.get("finish"), "prompt_tokens": last.get("prompt_tokens"),
                            "generated": last.get("generated_tokens"), "reused": last.get("reused_tokens"),
                            "decode_tok_s": last.get("decode_tok_s"),
                            "rate_source": "native_slot_request_ID", "slot": slot["index"], "native": last})
    capacity = slots.get("capacity")
    context = slots.get("context_per_slot")
    return {"native_seppia": stats,
            "engine": {"engine": "Seppia", "context": context, "batch_slots": capacity},
            "live": {"parallel": capacity, "running": slots.get("busy", 0),
                     "queued": queue.get("waiting", 0), "waiting": queue.get("waiting", 0),
                     "admitting": 0, "slots": live_slots},
            "requests": records}


def canonical_id(value):
    if not isinstance(value, str):
        return value
    while True:
        for prefix in ("msg_", "resp_", "chatcmpl-"):
            if value.startswith(prefix):
                value = value[len(prefix):]
                break
        else:
            return value


def read_capacity(metrics: dict) -> tuple[int, int, dict]:
    native = metrics.get("native_seppia") or {}
    slots = native.get("slots")
    if isinstance(slots, dict):
        capacity = slots.get("capacity")
        configured = slots.get("configured", capacity)
        context = slots.get("context_per_slot")
    else:
        # Compatibility with the original official single-slot stats schema.
        engine = metrics.get("engine") or {}
        capacity = engine.get("batch_slots", 1)
        configured = capacity
        context = native.get("kv", {}).get("max_tokens") or engine.get("context")
    if capacity not in (1, 2) or configured not in (1, 2):
        raise RuntimeError(f"Unsupported or inconsistent native slot readback: {slots}")
    if capacity != configured:
        raise RuntimeError(f"Configured slots and allocated capacity differ: {slots}")
    if context != CONTEXT:
        raise RuntimeError(f"Expected {CONTEXT} context per slot, read {context!r}")
    return capacity, configured, native


def wait_idle(base: str, timeout: float = 120) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = api(base, "/metrics")
        live = last.get("live") or {}
        if not any(live.get(key, 0) for key in ("running", "queued", "waiting", "admitting")):
            return last
        time.sleep(0.5)
    raise TimeoutError(f"Service did not become idle before post-check phase: {last}")


def count_tokens(base: str, fixture: dict) -> int:
    counted = api(base, "/v1/messages/count_tokens", {
        "model": MODEL,
        "messages": [{"role": "user", "content": fixture["content"]}],
        "thinking": {"type": "disabled"},
    }, timeout=30)
    return counted["input_tokens"]


def request_stream(base: str, fixture: dict, gate: threading.Event) -> dict:
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": fixture["content"]}],
            "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": "none", "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    if "max_tokens" in body or "max_completion_tokens" in body:
        raise AssertionError("Natural-output post-check must not set an output limit")
    wire = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    gate.wait()
    started = time.time()
    first_text = None
    text_len = 0
    marker_present = False
    marker_tail = ""
    api_id = None
    usage = None
    malformed_usage = False
    finish = None
    done = False
    try:
        with urllib.request.urlopen(wire, timeout=600) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/event-stream" not in content_type.lower():
                raise RuntimeError(f"Expected SSE; received {content_type!r}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"SSE error: {event['error']}")
                api_id = api_id or event.get("id")
                if event.get("usage") is not None:
                    if isinstance(event["usage"], dict):
                        usage = event["usage"]
                    else:
                        malformed_usage = True
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    if text:
                        first_text = first_text or time.time()
                        text_len += len(text)
                        lowered = (marker_tail + text.lower())
                        marker_present = marker_present or MARKER in lowered
                        marker_tail = lowered[-(len(MARKER) - 1):]
                    if choice.get("finish_reason") is not None:
                        finish = choice["finish_reason"]
        ended = time.time()
        return {"label": fixture["label"], "api_id": api_id, "started_epoch": started,
                "ended_epoch": ended, "finish_reason": finish, "sse_done": done,
                "visible_chars": text_len, "marker_present": marker_present,
                "usage": usage, "malformed_usage": malformed_usage,
                "ttft_s": None if first_text is None else first_text - started,
                "wall_s": ended - started,
                "post_first_decode_tps": None if first_text is None or not usage else
                    usage["completion_tokens"] / max(0.0001, ended - first_text),
                "output_limit": "omitted; natural stop required"}
    except Exception as exc:
        return {"label": fixture["label"], "started_epoch": started,
                "ended_epoch": time.time(), "error": f"{type(exc).__name__}: {exc}"}


def active_slot_rows(metrics: dict) -> list[dict]:
    details = (((metrics.get("native_seppia") or {}).get("slots") or {}).get("details") or [])
    active = []
    for detail in details:
        request = detail.get("active_request") or {}
        if request.get("id"):
            active.append({"slot": detail.get("index"), "native_id": request["id"],
                           "phase": request.get("phase")})
    return active


def request_record(metrics: dict, api_id: str) -> dict | None:
    wanted = canonical_id(api_id)
    for row in metrics.get("requests", []):
        native_id = row.get("native_request_id")
        if native_id and canonical_id(native_id) == wanted:
            return row
    return None


def usage_dict(response: dict) -> dict:
    usage = response.get("usage")
    return usage if isinstance(usage, dict) else {}


def wait_request_records(base: str, api_ids: list[str], timeout: float = 8) -> dict:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = api(base, "/metrics")
        if all(request_record(last, request_id) is not None for request_id in api_ids):
            return last
        time.sleep(0.1)
    return last or {}


def run_phase(base: str, fixtures: list[dict], capacity: int, destination: Path,
              phase_name: str, cache_condition: str, state: dict) -> dict:
    before = wait_idle(base)
    old_rows = {row.get("id") for row in before.get("requests", [])}
    samples = []
    errors = []
    stop = threading.Event()

    def observe():
        while not stop.is_set():
            try:
                snapshot = api(base, "/metrics", timeout=8)
                live = snapshot.get("live") or {}
                samples.append({"epoch": time.time(), "running": live.get("running", 0),
                                "queued": live.get("queued", 0),
                                "waiting": live.get("waiting", 0),
                                "active_slots": active_slot_rows(snapshot)})
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
            stop.wait(0.12)

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    gate = threading.Event()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(fixtures)) as pool:
            futures = [pool.submit(request_stream, base, fixture, gate) for fixture in fixtures]
            gate.set()
            responses = [future.result(timeout=600) for future in futures]
    finally:
        stop.set()
        observer.join(timeout=12)
    observer_stuck = observer.is_alive()
    if observer_stuck:
        errors.append("Metrics observer did not stop within its 8-second HTTP timeout plus cleanup margin")
        observer.join(timeout=2)
    after = wait_idle(base)
    after = wait_request_records(base, [r["api_id"] for r in responses if r.get("api_id")]) or after
    fresh_rows = [row for row in after.get("requests", []) if row.get("id") not in old_rows]
    invalid = []
    if observer_stuck:
        invalid.append("metrics observer remained active past bounded cleanup")
    for response in responses:
        usage = usage_dict(response)
        if response.get("malformed_usage"):
            invalid.append(f"{response.get('label')} returned malformed wire usage")
        if response.get("error") or response.get("finish_reason") != "stop" or not response.get("sse_done"):
            invalid.append(f"{response.get('label')} did not naturally finish with stop/[DONE]")
        if usage.get("prompt_tokens") != PROMPT_TOKENS:
            invalid.append(f"{response.get('label')} did not report exactly 16384 input tokens")
        if not usage.get("completion_tokens", 0):
            invalid.append(f"{response.get('label')} reported no generated tokens")
        if not response.get("marker_present"):
            invalid.append(f"{response.get('label')} omitted the retrieval marker")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cache_condition == "cold" and cached != 0:
            invalid.append(f"{response.get('label')} cold reuse was not zero: {cached}")
        if cache_condition == "warm" and (cached is None or cached < PROMPT_TOKENS - 5):
            invalid.append(f"{response.get('label')} warm reuse was below 16379: {cached}")
        if not response.get("api_id"):
            invalid.append(f"{response.get('label')} omitted a native API request ID")
    if len(fresh_rows) != len(responses):
        invalid.append(f"expected exactly {len(responses)} new native slot request rows, saw {len(fresh_rows)}")

    matched_records = []
    unmatched_legacy_rows = list(fresh_rows)
    for response in responses:
        usage = usage_dict(response)
        row = request_record(after, response.get("api_id"))
        native_id_attribution = "request_id"
        if row is None and capacity == 1:
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            matches = [candidate for candidate in unmatched_legacy_rows
                       if candidate.get("prompt_tokens") == usage.get("prompt_tokens") and
                       candidate.get("generated") == usage.get("completion_tokens") and
                       candidate.get("reused") == cached]
            if matches:
                row = matches[0]
                unmatched_legacy_rows.remove(row)
                native_id_attribution = "legacy_usage_tuple_only"
        if row is None:
            invalid.append(f"{response.get('label')} lacks attributable native telemetry")
            continue
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if (row.get("prompt_tokens") != usage.get("prompt_tokens") or
                row.get("generated") != usage.get("completion_tokens") or
                row.get("reused") != cached):
            invalid.append(f"{response.get('label')} wire usage differs from ID-matched native row")
        if capacity == 2 and row.get("rate_source") not in ("native_slot_request_ID", "native_request_ID_and_token_cache_match"):
            invalid.append(f"{response.get('label')} lacks exact native request-ID attribution")
        if capacity == 1 and row.get("rate_source") not in (
                "native_slot_request_ID", "native_request_ID_and_token_cache_match", "native_idle_token_cache_match"):
            invalid.append(f"{response.get('label')} lacks native usage attribution")
        matched_records.append({"label": response["label"], "api_id": response["api_id"],
                                "native_request_id": row.get("native_request_id"),
                                "attribution_method": native_id_attribution,
                                "rate_source": row.get("rate_source"),
                                "slot": row.get("slot"),
                                "prompt_tokens": row.get("prompt_tokens"),
                                "generated_tokens": row.get("generated"),
                                "reused_tokens": row.get("reused"),
                                "finish": row.get("finish")})

    overlap_samples = []
    if capacity == 2 and len(responses) == 2 and all(x.get("api_id") for x in responses):
        wanted = {canonical_id(x["api_id"]) for x in responses}
        for sample in samples:
            active = sample["active_slots"]
            active_ids = {canonical_id(x["native_id"]) for x in active}
            serving = [x for x in active if canonical_id(x["native_id"]) in wanted]
            if wanted <= active_ids and len({x["slot"] for x in serving}) == 2:
                overlap_samples.append(sample)
        if not overlap_samples:
            invalid.append("capacity=2 but two request IDs were never observed active on distinct slots")
    elif capacity == 1 and len(responses) == 2:
        queued_samples = [s for s in samples if s.get("queued", 0) > 0 or s.get("waiting", 0) > 0]
        if not queued_samples:
            invalid.append("capacity=1 but the concurrent submission queue was not observed")
        if any(s.get("running", 0) > 1 for s in samples):
            invalid.append("legacy capacity=1 reported more than one active decoder")
    else:
        queued_samples = []

    report = {"phase": phase_name, "cache_condition": cache_condition, "capacity": capacity,
              "configured_capacity": state["configured_slots"], "responses": responses,
              "native_request_records": matched_records, "samples": samples,
              "observer_errors": errors, "observer_stuck": observer_stuck,
              "observed_two_slot_overlap_samples": overlap_samples,
              "observed_single_slot_queue_samples": queued_samples if capacity == 1 else [],
              "shared_wall_tps": sum(usage_dict(r).get("completion_tokens", 0) for r in responses) /
                  max(0.0001, max(r["ended_epoch"] for r in responses) - min(r["started_epoch"] for r in responses)),
              "outcome": "valid" if not invalid else "invalid", "invalid_reasons": invalid,
              "completed_utc": utc()}
    state["phases"].append(report)
    atomic = destination.with_suffix(".json.tmp")
    atomic.write_text(json.dumps(state, indent=2) + "\n")
    atomic.replace(destination)
    if invalid:
        raise RuntimeError(f"{phase_name} failed checks: {'; '.join(invalid)}")
    print(f"{phase_name} PASS capacity={capacity} requests={len(responses)}", flush=True)
    return report


def main() -> int:
    global CONTEXT
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Send six inference requests to an idle server; no artificial output cap")
    parser.add_argument("--expected-context", type=int, default=150000)
    parser.add_argument("--base", default="http://127.0.0.1:8003")
    parser.add_argument("--output", required=True, help="New unique output directory; existing paths are refused")
    args = parser.parse_args()
    if not args.execute:
        parser.error("This sends model requests; pass --execute only in an idle testing window")
    if args.expected_context <= PROMPT_TOKENS:
        parser.error("Expected context must exceed the 16K input fixture")
    CONTEXT = args.expected_context
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite post-check output: {destination}")
    destination.mkdir(parents=True)
    metrics = api(args.base, "/metrics")
    health = api(args.base, "/health")
    if health.get("status") != "ok" or health.get("service") != "seppia" or health.get("model") != MODEL:
        raise RuntimeError(f"Seppia health/model mismatch: {health}")
    capacity, configured, native = read_capacity(metrics)
    if health.get("max_context") != CONTEXT or metrics.get("engine", {}).get("context") != CONTEXT:
        raise RuntimeError(f"Native health/context does not report {CONTEXT} tokens per slot")
    fixtures = json.loads(FIXTURE_PATH.read_text())[:3]
    for fixture in fixtures:
        if hashlib.sha256(fixture["content"].encode()).hexdigest() != fixture["sha256"]:
            raise RuntimeError(f"Fixture hash mismatch: {fixture.get('label')}")
        if fixture.get("input_tokens") != PROMPT_TOKENS or count_tokens(args.base, fixture) != PROMPT_TOKENS:
            raise RuntimeError(f"Fixture is not exactly 16384 tokens: {fixture.get('label')}")
        if MARKER not in fixture["content"].lower():
            raise RuntimeError(f"Fixture lacks expected retrieval marker: {fixture.get('label')}")
    state = {"started_utc": utc(), "status": "running", "engine": "Seppia",
             "model": MODEL, "context_per_slot": CONTEXT, "actual_capacity": capacity,
             "configured_slots": configured, "native_readback": {
                 "model": native.get("model"), "slots": native.get("slots"),
                 "kv": native.get("kv"), "drafter": native.get("drafter")},
             "fixture_path": str(FIXTURE_PATH),
             "fixture_sha256": hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest(),
             "input_tokens_each": PROMPT_TOKENS, "output_token_limit": None,
             "phases": []}
    receipt = destination / "POST_CHECK_16K.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    try:
        sequence = [("solo-cold", [fixtures[0]], "cold"),
                    ("solo-warm", [fixtures[0]], "warm"),
                    ("pair-cold", fixtures[1:3], "cold"),
                    ("pair-warm", fixtures[1:3], "warm")]
        for name, selected, condition in sequence:
            print(f"START {name} actual_capacity={capacity}", flush=True)
            run_phase(args.base, selected, capacity, receipt, name, condition, state)
        state.update(status="complete", finished_utc=utc())
        receipt.write_text(json.dumps(state, indent=2) + "\n")
        return 0
    except BaseException as exc:
        state.update(status="stopped_for_review", error=f"{type(exc).__name__}: {exc}", finished_utc=utc())
        receipt.write_text(json.dumps(state, indent=2) + "\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
