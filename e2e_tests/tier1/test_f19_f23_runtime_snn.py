"""Tier 1 isolated feature tests for F19-F23 (Tokenizer, Chat Templates, Spiking Transformer, Sampler, Streaming & Telemetry)."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from helpers.binary import parse_bench_output, parse_run_output, run_cli
from helpers.gguf_builder import build_llama_gguf, build_qwen2_gguf, build_qwen3_gguf
from helpers.studio_server import SseEvent, StudioServer


def _load_micro_in_studio(studio_server: StudioServer, micro_infb_model: Path, **load_opts: Any) -> str:
    dest = studio_server.models_dir / micro_infb_model.name
    shutil.copy2(micro_infb_model, dest)
    models = studio_server.get("/api/models").json()["models"]
    entry = next(
        m
        for m in models
        if micro_infb_model.name in str(m.get("id", ""))
        or str(m.get("filename", "")) == micro_infb_model.name
    )
    payload: dict[str, Any] = {"model_id": entry["id"]}
    payload.update(load_opts)
    resp = studio_server.post("/api/models/load", payload)
    assert resp.status == 200, f"Failed to load micro model: {resp.status} {resp.text}"
    return str(entry["id"])


def _extract_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload.get("telemetry"), dict):
        return payload["telemetry"]
    if isinstance(payload.get("metrics"), dict):
        return payload["metrics"]
    return payload


def _extract_text(payload: dict[str, Any]) -> str:
    for key in ("text", "response", "content", "output"):
        if isinstance(payload.get(key), str):
            return payload[key]
    raise AssertionError(f"No text field found in chat JSON payload: {payload!r}")


# ===========================================================================
# F19: Embedded Pure-Rust Tokenizer (GPT-2 BPE & SentencePiece)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f19
class TestF19PureRustTokenizer:
    def test_f19_sentencepiece_llama_model_tokenizes_and_generates_valid_utf8(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "sp.gguf", layers=1, dim=64, tokenizer_model="llama")
        infb = tmp_path / "sp.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        res = run_cli(
            [
                "chat",
                infb,
                "--prompt",
                "Hello world",
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok("chat sentencepiece")
        data = res.json()
        text = _extract_text(data)
        text.encode("utf-8")
        assert int(data["prompt_tokens"]) > 0
        assert int(data["generated_tokens"]) > 0

    def test_f19_gpt2_bpe_model_tokenizes_and_generates_valid_utf8(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(
            tmp_path / "bpe.gguf",
            layers=1,
            dim=64,
            tokenizer_model="gpt2",
            pre_tokenizer="smollm",
        )
        infb = tmp_path / "bpe.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        res = run_cli(
            [
                "chat",
                infb,
                "--prompt",
                "Hello Chromebook",
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok("chat gpt2 bpe")
        data = res.json()
        _extract_text(data).encode("utf-8")
        assert int(data["prompt_tokens"]) > 0
        assert int(data["generated_tokens"]) > 0

    def test_f19_qwen2_bpe_tokenizer_roundtrips_without_panic(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_qwen2_gguf(tmp_path / "q2_tok.gguf", layers=1, dim=64)
        infb = tmp_path / "q2_tok.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        res = run_cli(
            [
                "chat",
                infb,
                "--prompt",
                "def add(a, b): return a + b",
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok("chat qwen2 bpe")
        data = res.json()
        _extract_text(data).encode("utf-8")
        assert int(data["prompt_tokens"]) > 0
        assert int(data["generated_tokens"]) >= 1

    def test_f19_streaming_utf8_handles_multibyte_unicode_prompts(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model)
        status, headers, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "messages": [{"role": "user", "content": "Hello 🚀 世界"}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
        )
        assert status == 200
        assert "text/event-stream" in headers.get("content-type", "").lower()
        ev_names = [e.event for e in events]
        assert "error" not in ev_names, f"Unexpected SSE error on Unicode prompt: {events}"
        assert "done" in ev_names
        token_text = "".join(
            str(e.json().get("text", e.json().get("token", "")))
            for e in events
            if e.event == "token"
        )
        token_text.encode("utf-8")

    def test_f19_unknown_characters_fallback_cleanly_without_crash(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        res = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "∑∫≠§¶",
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok("chat unknown unicode symbols")
        data = res.json()
        _extract_text(data).encode("utf-8")
        assert int(data["prompt_tokens"]) > 0


# ===========================================================================
# F20: Chat Template Formatter & Context Window Manager
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f20
class TestF20ChatTemplateAndContextWindow:
    def test_f20_chatml_template_formats_system_and_user_prompt(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "chatml.gguf", layers=1, dim=64, include_chat_template=True)
        infb = tmp_path / "chatml.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        no_sys = run_cli(
            ["chat", infb, "--prompt", "Hi", "--max-tokens", "6", "--temp", "0.0", "--json"],
            bin_path=inferent_bin,
        ).assert_ok().json()
        with_sys = run_cli(
            [
                "chat",
                infb,
                "--system",
                "You are a concise helpful Chromebook assistant.",
                "--prompt",
                "Hi",
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok().json()
        assert int(with_sys["prompt_tokens"]) > int(no_sys["prompt_tokens"])

    def test_f20_zephyr_template_supported_cleanly(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        zephyr_tpl = (
            "{% for message in messages %}"
            "<|{{ message['role'] }}|>\n{{ message['content'] }}</s>\n"
            "{% endfor %}<|assistant|>\n"
        )
        gguf = build_llama_gguf(
            tmp_path / "zephyr.gguf",
            layers=1,
            dim=64,
            include_chat_template=True,
            chat_template=zephyr_tpl,
        )
        infb = tmp_path / "zephyr.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        res = run_cli(
            ["chat", infb, "--prompt", "Hi", "--max-tokens", "6", "--temp", "0.0", "--json"],
            bin_path=inferent_bin,
        ).assert_ok("chat zephyr")
        assert int(res.json()["generated_tokens"]) >= 1

    def test_f20_raw_fallback_when_chat_template_omitted(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "raw.gguf", layers=1, dim=64, include_chat_template=False)
        infb = tmp_path / "raw.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        res = run_cli(
            [
                "chat",
                infb,
                "--prompt",
                "Once upon a time",
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok("chat raw template fallback")
        assert int(res.json()["generated_tokens"]) >= 1

    def test_f20_multi_turn_history_accepted_over_chat_stream_api(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model)
        status, _hdrs, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "system": "Be helpful.",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user", "content": "How are you?"},
                ],
                "max_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert status == 200
        done_events = [e for e in events if e.event == "done"]
        assert len(done_events) == 1
        done_data = done_events[0].json()
        prompt_toks = int(
            done_data.get("prompt_tokens", _extract_telemetry(done_data).get("prompt_tokens", 0))
        )
        assert prompt_toks >= 3

    def test_f20_max_context_respected_on_load_and_generation(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model, max_context=64)
        long_history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}: " + ("hello world " * 8)}
            for i in range(10)
        ]
        long_history.append({"role": "user", "content": "Final short question"})
        status, _hdrs, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "system": "System guard.",
                "messages": long_history,
                "max_tokens": 6,
                "temperature": 0.0,
            },
        )
        assert status == 200
        assert any(e.event == "done" for e in events)
        assert not any(e.event == "error" for e in events)
        assert studio_server.get("/api/health").status == 200


# ===========================================================================
# F21: Genuine Zero-Copy Spiking Transformer Forward Pass
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f21
class TestF21SpikingTransformerForwardPass:
    @pytest.mark.baseline
    def test_f21_baseline_run_infb_dense_and_sparse_emits_authentic_metrics(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        infb = tmp_path / "run_base.infb"
        run_cli(
            ["init-weights", "--out", infb, "--layers", "3", "--dim", "128", "--format", "infb"],
            bin_path=inferent_bin,
        ).assert_ok()

        dense = parse_run_output(
            run_cli(["run", infb, "--steps", "4", "--strict"], bin_path=inferent_bin)
            .assert_ok("run dense")
            .stdout
        )
        assert dense["layers"] == 3
        assert dense["cache_aligned"] is True
        assert len(dense["steps"]) == 4
        assert dense["summary"]["total_synapses"] > 0
        assert dense["summary"]["skipped_zero_ops"] > 0
        assert all(math.isfinite(s["out_l2"]) for s in dense["steps"])

        sparse = parse_run_output(
            run_cli(
                [
                    "run",
                    infb,
                    "--steps",
                    "4",
                    "--strict",
                    "--sparse-input",
                    "--input-threshold",
                    "0.5",
                ],
                bin_path=inferent_bin,
            )
            .assert_ok("run sparse")
            .stdout
        )
        assert len(sparse["steps"]) == 4
        assert sparse["summary"]["skipped_zero_ops"] > 0

    @pytest.mark.baseline
    def test_f21_baseline_bench_infb_reports_throughput_and_ternary_ops(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        infb = tmp_path / "bench_base.infb"
        run_cli(
            ["init-weights", "--out", infb, "--layers", "2", "--dim", "64", "--format", "infb"],
            bin_path=inferent_bin,
        ).assert_ok()
        res = run_cli(
            ["bench", infb, "--steps", "20", "--warmup", "5", "--strict"], bin_path=inferent_bin
        ).assert_ok("inferent bench")
        parsed = parse_bench_output(res.stdout)
        assert parsed["steps"] == 20 and parsed["warmup"] == 5
        assert parsed["throughput_steps_s"] > 0.0
        assert parsed["mops_s"] > 0.0
        assert parsed["ternary_add_subs"] > 0

    def test_f21_llama_and_tied_embedding_infb_forward_pass_generates_tokens(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        for tied, tag in ((False, "untied"), (True, "tied")):
            gguf = build_llama_gguf(tmp_path / f"{tag}.gguf", layers=2, dim=64, tied_embeddings=tied)
            infb = tmp_path / f"{tag}.infb"
            run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()
            res = run_cli(
                ["chat", infb, "--prompt", "Hello", "--max-tokens", "8", "--temp", "0.0", "--json"],
                bin_path=inferent_bin,
            ).assert_ok(f"chat {tag}")
            data = res.json()
            assert int(data["generated_tokens"]) >= 1
            tel = _extract_telemetry(data)
            assert int(tel["ternary_add_subs"]) > 0

    def test_f21_qwen2_with_qkv_biases_executes_forward_pass(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_qwen2_gguf(tmp_path / "q2_fwd.gguf", layers=2, dim=64)
        infb = tmp_path / "q2_fwd.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()
        res = run_cli(
            ["chat", infb, "--prompt", "Hi", "--max-tokens", "8", "--temp", "0.0", "--json"],
            bin_path=inferent_bin,
        ).assert_ok("qwen2 forward")
        data = res.json()
        assert int(data["generated_tokens"]) >= 1
        assert int(_extract_telemetry(data)["ternary_add_subs"]) > 0

    def test_f21_qwen3_explicit_head_dim_and_qk_norm_executes_forward_pass(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_qwen3_gguf(
            tmp_path / "q3_fwd.gguf", layers=2, dim=64, num_heads=4, num_kv_heads=2, head_dim=32
        )
        infb = tmp_path / "q3_fwd.infb"
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()
        res = run_cli(
            ["chat", infb, "--prompt", "Hi", "--max-tokens", "8", "--temp", "0.0", "--json"],
            bin_path=inferent_bin,
        ).assert_ok("qwen3 explicit head_dim forward")
        data = res.json()
        assert int(data["generated_tokens"]) >= 1
        assert int(_extract_telemetry(data)["ternary_add_subs"]) > 0

    def test_f21_hybrid_and_strict_snn_modes_both_execute_and_emit_metrics(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        for mode in ("hybrid", "strict"):
            res = run_cli(
                [
                    "chat",
                    micro_infb_model,
                    "--prompt",
                    "Hello",
                    "--snn-mode",
                    mode,
                    "--max-tokens",
                    "8",
                    "--temp",
                    "0.0",
                    "--json",
                ],
                bin_path=inferent_bin,
            ).assert_ok(f"chat snn-mode={mode}")
            data = res.json()
            tel = _extract_telemetry(data)
            assert 0.0 <= float(tel["spike_rate"]) <= 1.0
            assert int(tel["skipped_zero_ops"]) >= 0
            assert int(tel["ternary_add_subs"]) > 0


# ===========================================================================
# F22: Configurable Sampler & Deterministic Seed
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f22
class TestF22ConfigurableSamplerAndSeed:
    def test_f22_greedy_temp_zero_is_deterministic_across_runs(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        cmd = [
            "chat",
            micro_infb_model,
            "--prompt",
            "Test deterministic",
            "--temp",
            "0.0",
            "--max-tokens",
            "10",
            "--json",
        ]
        r1 = run_cli(cmd, bin_path=inferent_bin).assert_ok().json()
        r2 = run_cli(cmd, bin_path=inferent_bin).assert_ok().json()
        assert _extract_text(r1) == _extract_text(r2)
        assert int(r1["generated_tokens"]) == int(r2["generated_tokens"])

    def test_f22_fixed_seed_with_nonzero_temp_is_reproducible(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        cmd = [
            "chat",
            micro_infb_model,
            "--prompt",
            "Test seeded",
            "--temp",
            "0.8",
            "--top-p",
            "0.9",
            "--top-k",
            "40",
            "--seed",
            "1337",
            "--max-tokens",
            "10",
            "--json",
        ]
        r1 = run_cli(cmd, bin_path=inferent_bin).assert_ok().json()
        r2 = run_cli(cmd, bin_path=inferent_bin).assert_ok().json()
        assert _extract_text(r1) == _extract_text(r2)

    def test_f22_max_tokens_cap_strictly_bounded(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        res = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "Count",
                "--max-tokens",
                "5",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok()
        gen = int(res.json()["generated_tokens"])
        assert 1 <= gen <= 5

    def test_f22_top_k_top_p_and_repeat_penalty_flags_accepted(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        res = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "Hi",
                "--temp",
                "0.7",
                "--top-k",
                "16",
                "--top-p",
                "0.85",
                "--repeat-penalty",
                "1.2",
                "--seed",
                "42",
                "--max-tokens",
                "8",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok("sampler flags")
        data = res.json()
        assert int(data["generated_tokens"]) >= 1
        assert int(_extract_telemetry(data)["ternary_add_subs"]) > 0

    def test_f22_api_chat_stream_honors_seed_and_max_tokens(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model)
        req = {
            "messages": [{"role": "user", "content": "Seeded stream"}],
            "temperature": 0.7,
            "seed": 99,
            "max_tokens": 6,
        }
        s1, _, ev1 = studio_server.stream_sse("POST", "/api/chat/stream", json_body=req)
        s2, _, ev2 = studio_server.stream_sse("POST", "/api/chat/stream", json_body=req)
        assert s1 == 200 and s2 == 200
        toks1 = [str(e.json().get("text", e.json().get("token", ""))) for e in ev1 if e.event == "token"]
        toks2 = [str(e.json().get("text", e.json().get("token", ""))) for e in ev2 if e.event == "token"]
        assert 1 <= len(toks1) <= 6
        assert "".join(toks1) == "".join(toks2)


# ===========================================================================
# F23: Token-by-Token Streaming, Atomic Cancellation & Real-Time SNN Telemetry
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f23
class TestF23StreamingCancelAndSnnTelemetry:
    def test_f23_api_chat_stream_emits_token_telemetry_and_done_sse_events(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model)
        status, headers, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 10,
                "temperature": 0.0,
            },
        )
        assert status == 200
        assert "text/event-stream" in headers.get("content-type", "").lower()
        ev_types = [e.event for e in events]
        assert "token" in ev_types, f"No token SSE events in {ev_types}"
        assert "telemetry" in ev_types, f"No telemetry SSE events in {ev_types}"
        assert "done" in ev_types, f"No done SSE event in {ev_types}"

    def test_f23_telemetry_payload_contains_all_authentic_snn_fields(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model)
        status, _hdrs, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "messages": [{"role": "user", "content": "Hello telemetry"}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
        )
        assert status == 200
        tel_events = [e.json() for e in events if e.event == "telemetry"]
        done_events = [e.json() for e in events if e.event == "done"]
        assert tel_events and done_events
        merged: dict[str, Any] = {}
        merged.update(_extract_telemetry(tel_events[-1]))
        merged.update(_extract_telemetry(done_events[-1]))

        assert math.isfinite(float(merged["ttft_ms"])) and float(merged["ttft_ms"]) >= 0.0
        assert math.isfinite(float(merged["prefill_tok_s"])) and float(merged["prefill_tok_s"]) >= 0.0
        assert math.isfinite(float(merged["decode_tok_s"])) and float(merged["decode_tok_s"]) >= 0.0
        assert 0.0 <= float(merged["spike_rate"]) <= 1.0
        assert int(merged["skipped_zero_ops"]) >= 0
        assert int(merged["ternary_add_subs"]) > 0
        assert 0.0 <= float(merged["sparsity_ratio"]) <= 1.0
        assert int(merged["mmap_bytes"]) > 0
        assert int(merged["kv_cache_bytes"]) > 0
        assert str(merged["simd_backend"]) in {"avx512", "avx2", "neon", "scalar"}

    def test_f23_api_chat_stop_cancels_active_stream_cleanly(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        _load_micro_in_studio(studio_server, micro_infb_model)
        seen_tokens = 0
        stop_called = False

        def _on_ev(ev: SseEvent) -> bool:
            nonlocal seen_tokens, stop_called
            if ev.event == "token":
                seen_tokens += 1
                if seen_tokens == 2 and not stop_called:
                    stop_called = True
                    s_resp = studio_server.post("/api/chat/stop")
                    assert s_resp.status in (200, 202)
            return True

        status, _hdrs, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "messages": [{"role": "user", "content": "Generate many tokens"}],
                "max_tokens": 128,
                "temperature": 0.0,
            },
            on_event=_on_ev,
        )
        assert status == 200
        token_events = [e for e in events if e.event == "token"]
        assert stop_called, (
            f"Expected at least 2 streamed token events to trigger /api/chat/stop, "
            f"got {len(token_events)} token events"
        )
        assert len(token_events) < 40, (
            f"Cancel did not stop stream promptly: received {len(token_events)} tokens"
        )

        # Verify server immediately accepts a follow-up turn cleanly
        s2, _, ev2 = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "messages": [{"role": "user", "content": "Follow up"}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert s2 == 200
        assert any(e.event == "done" for e in ev2)

    def test_f23_cli_chat_json_emits_complete_telemetry_summary(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        res = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "Hello",
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok()
        tel = _extract_telemetry(res.json())
        for key in (
            "ttft_ms",
            "decode_tok_s",
            "spike_rate",
            "skipped_zero_ops",
            "ternary_add_subs",
            "simd_backend",
        ):
            assert key in tel, f"Missing telemetry key {key!r} in {tel!r}"
        assert int(tel["ternary_add_subs"]) > 0
        assert str(tel["simd_backend"]) in {"avx512", "avx2", "neon", "scalar"}

    def test_f23_per_layer_telemetry_matches_model_layer_count(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        res = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "Hello layers",
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok()
        tel = _extract_telemetry(res.json())
        layers_stats = tel.get("per_layer") or tel.get("layers") or tel.get("layer_metrics")
        assert isinstance(layers_stats, list) and len(layers_stats) == 2, (
            f"Expected per-layer telemetry list of length 2, got {layers_stats!r}"
        )
        for item in layers_stats:
            assert isinstance(item, dict)
            has_metric = any(k in item for k in ("spike_rate", "sparsity", "sparsity_ratio", "skipped_zero_ops"))
            assert has_metric, f"Per-layer entry missing numeric SNN metrics: {item!r}"
