# Architecture

Ekroe implements both forward passes in Rust. It uses `serde` and
`serde_json` for JSON, `anyhow` for errors and `bytemuck` for zero-copy
`f32` views.

## Model families

| Component | GPT-2 | Llama / Qwen (dense) |
| --- | --- | --- |
| Normalization | LayerNorm (`eps = 1e-5`) | RMSNorm (`rms_norm_eps`) |
| Positions | learned `wpe` | RoPE, half-split pairs, `rope_theta` |
| Attention | multi-head, fused QKV (`c_attn`) | grouped-query (`num_key_value_heads`), separate q/k/v/o projections, optional q/k/v/o biases |
| MLP | `c_fc` → GELU (tanh) → `c_proj` | SwiGLU, SiLU(`gate`) × `up` → `down` |
| Weight layout | Conv1D `[in, out]` | `nn.Linear` `[out, in]` |
| Output head | `wte` rows | `lm_head.weight`, or `model.embed_tokens.weight` when tied |
| Tensor names | `wte.weight`, `wpe.weight`, `h.{i}.*`, `ln_f.*` | `model.embed_tokens.weight`, `model.layers.{i}.*`, `model.norm.weight` |

See [Configuration](configuration.md#how-ekroe-selects-a-model) for
architecture detection, optional fields and output weight selection.

## Adding a model

Compare the checkpoint's tensor names, shapes and attention rules with
the table above and the [configuration rules](configuration.md#how-ekroe-selects-a-model).
If the math matches an existing forward pass, reuse it. For a new
architecture, add a `ModelConfig` variant, implement `Model` and load it
in `load_model`. Use the shared generation loop in `model.rs` and the
sampling functions in `sampling.rs` for either approach.

Add a tiny fixture and a test that rejects an unsupported setting.
Compare prompt logits and greedy IDs with a [reference](validation.md#reference-checks).
Check each cached step against a full forward pass. Repeat with a new
prompt on the same model to catch stale cache entries. Check the tokenizer
separately before enabling `generate-text`.

## From text to IDs

Ekroe reads the vocabulary and ranked byte-pair encoding (BPE) merges
from `tokenizer.json`. Before it merges any bytes, it looks for added
tokens in two passes. Each pass takes the earliest match. If several
tokens start at the same position, the longest wins.

The first pass matches tokens marked `normalized: false` against the
original text. Qwen normalizes the remaining text to NFC with
`unicode-normalization-alignments` 0.1.12 to match Hugging Face Tokenizers
0.22.2. GPT-2 leaves the text unchanged. The second pass looks for
tokens marked `normalized: true`.

With `--literal-specials`, special markers stay in the text. If the
first pass finds the special marker `ha!`, it resumes searching after
the marker and skips the ordinary added token `a!` inside it. The second
pass can still match `a!` if it belongs to that pass.

Ekroe splits off leading ASCII words, contractions and digits directly.
When it can't determine the next boundary, `fancy-regex` splits the rest
of the text using the checkpoint's pattern.

Each chunk starts with one ID per UTF-8 byte. Ekroe merges the adjacent
pair with the highest priority in the merge list, breaking ties from
left to right. The vocabulary supplies the new ID. Merges stop at chunk
boundaries. For example, Qwen splits `11` into two digits before merging,
while GPT-2 can encode it as one token.

A single byte needs no merge. Two bytes need one lookup. For chunks of
3 to 32 bytes, Ekroe keeps the IDs and merge ranks on the stack.
Longer chunks use a priority queue ordered by rank, then position.
After a merge, only the neighboring pairs need new ranks. Ekroe skips
stale entries when they reach the front of the queue.

If a long chunk repeats the same byte, Ekroe looks up its ID once.
It can merge identical pairs in rounds until a new pair takes priority
or a round leaves an unpaired token.

For vocabularies with at least 256 entries, a direct lookup table holds
ranks for pairs of IDs below 256. It costs 512 KiB on a 64-bit machine.
Other pairs use a hash map.

The ByteLevel decoder maps each symbol in an added token back to a byte.
If any symbol falls outside that alphabet, the decoder uses the original
UTF-8 bytes for the whole token. It joins the bytes before converting them
to text because a single character can span several IDs.

The model and KV cache work with the same IDs whether they come from the
tokenizer or `ids.json`.

## Independent requests

An `Engine` owns one model and an optional tokenizer. It can load the
weights up front or wait until the first text prompt passes tokenization.
With `run`, one engine reuses the weights and any packed matrices across
requests. Each call to `generate` or `generate-text` creates a new
engine.

ID requests use the full model vocabulary and ignore the tokenizer.
Each text request chooses how to handle special tokens, checks that the
tokenizer fits the model and creates a fresh decoder. Only IDs the
tokenizer can decode are eligible for text generation.

Each request supplies its own sampling inputs. When generation finishes
or returns an error, the model drops the KV rows and clears its position.
Calling `step` then requires a new prompt.

## From prompt to logits

`Model::logits` starts a sequence. It clears the per-layer key and value
(KV) caches and processes the prompt. GPT-2 adds learned position vectors
to its token embeddings. Llama and Qwen apply rotary position embeddings
(RoPE) inside attention.

Each block normalizes its input before attention and again before the MLP.
Both operations have a residual connection. After the last block, Ekroe
normalizes the final row and takes its dot product with each row of the
output head. Each result is the logit for one token in the vocabulary.

### Projections and positions

GPT-2 stores Conv1D weights in `[in, out]` order, transposed relative to
`nn.Linear`. Ekroe computes `x @ W + b` directly in that layout.

Llama and Qwen use the `nn.Linear` layout, `[out, in]`. The
`linear_transposed` function computes a vectorized dot product with each
weight row. RoPE pairs the first half of each head with the second half
and rotates each pair using `inv_freq[i] = rope_theta^(-2i/head_dim)`.
The rotation angle at position `p` is `p * inv_freq[i]`. Ekroe computes
these rotations once per position and reuses them across heads and layers.
Qwen3 can also apply RMSNorm to each query and key head before rotation.

### Attention and cached decoding

Each layer appends the current key and value before computing attention.
A token can attend to itself and earlier tokens. Ekroe scales each
query-key dot product by `1 / sqrt(head_dim)`, applies softmax and uses
the resulting weights to sum the values.

With grouped-query attention (GQA), query head `head` uses KV head
`head / (n_heads / n_kv_heads)` with integer division. In the
[Qwen3 sample](../sample/llama/config.json), query heads 0 and 1 share
KV head 0, and heads 2 and 3 share KV head 1.

After the prompt, `Model::step` processes one token at a time. It checks
the token ID and position before changing the cache. If either check
fails, the previous prefix stays valid.

A forward pass can fail after one layer has appended a row and before
the next layer has processed it. Ekroe discards the partial cache and
requires a fresh `Model::logits` call before another step. It saves the
cache and advances the position only after scoring the full vocabulary.
Generation stops as soon as it picks the last requested token.

### Decoding choices

Greedy decoding picks the token with the highest logit. Both greedy
decoding and sampling put the lower token ID first when scores tie.

Some checkpoints pad the output matrix with rows that have no matching
token. To avoid selecting an ID it can't decode, `generate-text` considers
only IDs in the tokenizer. `generate` keeps the full output vocabulary.

For sampling, each token gets a weight of `exp((logit - max_logit) / temperature)`
in `f64`. At high temperatures, different logits can round to the same
weight. Ranking tokens by logit keeps the higher score first.

Starting with the highest logit, Ekroe keeps tokens until their share
of the total weight reaches `top_p`. It reads a random value `r` from
stdin and picks the first token whose cumulative weight exceeds
`r * kept_mass`. Summing in `f64` reduces rounding error when many
tokens have the same weight.

## Loading a checkpoint

Before decoding any tensor, Ekroe checks the safetensors header. It rejects
duplicate names or descriptor fields, duplicate metadata keys, non-string
metadata, overlapping ranges, gaps, trailing bytes and mismatches between
shape and data length.

Ekroe loads the file into a shared byte buffer and uses aligned `F32`
tensors and `BF16` matrices in place. Each BF16 weight occupies two bytes.
Even at an unaligned offset, Ekroe reads the pair in little-endian order
and converts it to `f32` as needed. An embedding lookup expands only the
requested row. At load time, Ekroe copies misaligned `F32` tensors and
expands `F16` tensors and non-matrix `BF16` tensors.

Ekroe keeps the raw bytes of `I32` tensors so `inspect` can display exact
integers. It converts them to `f32` only when inference reads them. If a
non-empty aligned `F32` tensor or `BF16` matrix already needs the file buffer,
`I32` tensors share it. Otherwise Ekroe copies the integers and releases
the file buffer after loading. For I32-only checkpoints, peak memory use
includes both copies. Empty tensors never keep the buffer alive.

## CPU execution

The `dot` kernel uses eight accumulators so the compiler can vectorize it.
On x86-64, Ekroe checks for AVX2 at runtime and uses it for BF16 row
dot products when available. The portable path uses the same accumulation
order. Both paths multiply and sum in `f32`.

For BF16 projections with at least 128 output rows and 1,048,576 weights,
Ekroe can split rows between the decoding thread and reusable workers.
Each thread computes complete rows. Ekroe joins the results in order and
computes missing rows locally if a worker fails.

During prefill, dense Llama and Qwen layers can process four prompt
tokens together in the feed-forward network. This requires x86-64 with
AVX2 and BF16 gate, up and down matrices whose dimensions are multiples
of eight. Attention still processes the tokens in order.

For each output row, Ekroe reuses the same weights across all four
tokens. It stores eight values from the first token, then eight from
each of the other three, and repeats this layout across the row. The
down projection reads the activated values in that same order. Only
four tokens need intermediate activations at once. Leftover tokens,
unsupported matrices and decoding use the single-token path.

The [optional AVX-512 path](configuration.md#benchmark-settings) caches a
second copy of eligible matrices in 8×8 tiles. Both dimensions must be
multiples of eight. Each tile keeps all 64 low bytes. If all the high
bytes appear in a 16-entry lookup table, Ekroe stores two indices per
byte, bringing the tile down to 96 bytes. Otherwise it keeps all 128 bytes.
Both layouts preserve every BF16 bit. The kernel processes eight rows at
once and preserves the order of operations within each row.

Ekroe validates the output head once per scoring pass and reads contiguous
rows. Attention reuses a single score buffer and normalizes it in place.
Qwen q/k RMSNorm also updates each head in place.
Sampling checks for non-finite logits while finding the maximum and keeps
the selected prefix without allocating a separate buffer.

Release builds use LTO, one codegen unit and `panic = "abort"`.

## Code layout

```
src/
  main.rs       CLI parsing and command dispatch
  run.rs        JSON requests and replies over stdin and stdout
  engine.rs     model loading and independent text and token ID requests
  tokenizer/
    mod.rs      GPT-2 and Qwen tokenization, added tokens, UTF-8 decoding
    loader.rs   tokenizer.json parsing, validation and vocabulary loading
    bpe.rs      merge ranks and byte-pair encoding
    tests.rs    tokenizer regression tests
  config.rs     GPT-2 and Llama/Qwen config parsing, defaults, validation
  tensors.rs    safetensors parsing, Tensor storage, row access, inspect
  math.rs       dot, dot_rows, softmax_in_place, silu, linear [in, out], linear_transposed [out, in]
  packed.rs     lossless BF16 tile packing and x86-64 AVX-512 projections
  sampling.rs   tokens.json options, greedy/top-p sampling, stdin randoms
  model.rs      Model trait, config to model dispatch, shared generate loop
  gpt2.rs       GPT-2 forward pass (LayerNorm, Conv1D attention, GELU MLP)
  llama.rs      Llama/Qwen forward pass (RMSNorm, RoPE, GQA, SwiGLU, lm_head)
```
