# Changelog

This log follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The [release guide](docs/releases.md) explains how versions change and
which parts of the CLI are public.

## Unreleased

### Added

- `bench` reports the prompt length, six warm prefill times and their
  median. [Compare prefill and decode](docs/benchmarks.md#measure-prefill)
  on the same prompts with BF16 packing off and on.

### Changed

- On x86-64 CPUs with AVX2, eligible BF16 Llama and Qwen layers now
  [reuse feed-forward weights across four prompt tokens](docs/architecture.md#cpu-execution)
  during prefill.

### Fixed

- Reject `is_causal` values other than `true` in `config.json`. Earlier
  versions ignored this field and always used causal attention.
- Reject conflicting GPT-2 settings in `config.json`. For example, Ekroe
  used to read `n_head` and ignore a different `num_attention_heads` value.
- Reject Llama and Qwen configs when `rope_scaling` and `rope_parameters`
  imply different values for `rope_theta`. Ekroe also rejects interleaved
  RoPE, which earlier versions silently ignored.
- Reject conflicting model classes, quantization settings and unexpected
  tensors. Check attention weights against the declared class.
  `Qwen3ForCausalLM` requires query and key normalization in every layer.
- Reject generation and benchmark requests that exceed the platform's
  buffer size limits. Previously, generation could wait for random numbers
  on stdin even when the requested buffers were too large.
- Report an error if the LayerNorm or RMSNorm denominator overflows.
  Large finite inputs could previously turn all scores into zeros and
  make Ekroe pick token 0.

## 0.2.0 - 2026-12-30

### Added

- Keep a model loaded with [`ekroe run`](docs/configuration.md#successive-requests).
  Send text or token IDs on stdin, one JSON object per line. Each request
  starts with an empty key-value cache. If a request fails, Ekroe returns
  a JSON error and reads the next line.

## 0.1.0 - 2026-12-28

### Added

- Run GPT-2, dense Llama and dense Qwen models on a CPU. Load weights from
  a single safetensors file, inspect them, score next tokens or generate IDs.
- Encode, decode and generate text with supported GPT-2 and Qwen tokenizers.
- Use greedy decoding or sample with temperature, top-p and random values
  you supply on stdin. Each layer caches keys and values during generation.
- Measure load time, first-prompt latency and decode speed with `bench`.
  Large BF16 projections support multiple threads and optional lossless
  packing on compatible AVX-512 CPUs.
- Check the installed version with `ekroe --version` or `ekroe -V`.

### Changed

- Renamed Tinfer to Ekroe. Use `ekroe` for the CLI and Cargo package.
  In existing scripts, replace the `TINFER_` prefix with `EKROE_` for
  `THREADS`, `PACK_BF16` and `MAX_DECODE_BYTES`.

### Fixed

- Reject Llama checkpoints whose projection biases contradict
  `attention_bias` and GPT-2 checkpoints whose MLP width disagrees with
  `n_inner`.
- Reject tokenizers that list new tokens out of ID order. Check the IDs
  against the checkpoint before sorting `added_tokens` by ID.
