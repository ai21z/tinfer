use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};

use crate::config::LlamaConfig;
use crate::math::{
    PREFILL_ROWS, dot, dot_rows, linear_transposed, project_rows, silu, softmax_in_place,
    supports_prefill_rows,
};
use crate::model::Model;
use crate::tensors::{Tensor, TensorChecks, columns, row, row_count, tensor};

#[derive(Debug)]
struct LlamaLayerCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl LlamaLayerCache {
    fn new(n_kv_heads: usize) -> Self {
        Self {
            keys: vec![Vec::new(); n_kv_heads],
            values: vec![Vec::new(); n_kv_heads],
        }
    }
}

fn rms_norm_in_place(values: &mut [f32], weight: &[f32], eps: f32) -> Result<()> {
    if values.len() != weight.len() {
        bail!(
            "rms norm expects {} weights, got {}",
            values.len(),
            weight.len()
        );
    }
    let mean_square = values.iter().map(|x| x * x).sum::<f32>() / values.len() as f32;
    let denom = (mean_square + eps).sqrt();
    if !denom.is_finite() || denom <= 0.0 {
        bail!("RMSNorm denominator must be finite and positive, got {denom}");
    }
    for (value, &weight) in values.iter_mut().zip(weight) {
        *value = *value / denom * weight;
    }
    Ok(())
}

fn rms_norm(values: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    let mut output = values.to_vec();
    rms_norm_in_place(&mut output, weight, eps)?;
    Ok(output)
}

fn build_inv_freq(head_dim: usize, rope_theta: f32) -> Result<Vec<f32>> {
    let rope_dims = head_dim / 2;
    let mut inv_freq = Vec::new();
    inv_freq.try_reserve_exact(rope_dims).map_err(|error| {
        anyhow!("cannot allocate {rope_dims} RoPE frequencies for head_dim {head_dim}: {error}")
    })?;
    for i in 0..rope_dims {
        let exponent = (2 * i) as f32 / head_dim as f32;
        inv_freq.push(1.0 / rope_theta.powf(exponent));
    }
    Ok(inv_freq)
}

fn rope_rotation(position: usize, inv_freq: &[f32]) -> Vec<(f32, f32)> {
    inv_freq
        .iter()
        .map(|&freq| {
            let angle = position as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            (cos, sin)
        })
        .collect()
}

fn apply_rope(values: &mut [f32], rotation: &[(f32, f32)]) {
    let half = values.len() / 2;
    for (j, &(cos, sin)) in rotation.iter().enumerate().take(half) {
        let first = values[j];
        let second = values[j + half];
        values[j] = first * cos - second * sin;
        values[j + half] = second * cos + first * sin;
    }
}

fn layer_forward(
    rows: &[Vec<f32>],
    rotations: &[Vec<(f32, f32)>],
    layer: usize,
    config: &LlamaConfig,
    tensors: &HashMap<String, Tensor>,
    cache: &mut LlamaLayerCache,
) -> Result<Vec<Vec<f32>>> {
    let prefix = format!("model.layers.{layer}");
    let attn_prefix = format!("{prefix}.self_attn");
    let ln1 = tensor(tensors, &format!("{prefix}.input_layernorm.weight"))?;
    let ln2 = tensor(
        tensors,
        &format!("{prefix}.post_attention_layernorm.weight"),
    )?;
    let q_proj = tensor(tensors, &format!("{attn_prefix}.q_proj.weight"))?;
    let k_proj = tensor(tensors, &format!("{attn_prefix}.k_proj.weight"))?;
    let v_proj = tensor(tensors, &format!("{attn_prefix}.v_proj.weight"))?;
    let o_proj = tensor(tensors, &format!("{attn_prefix}.o_proj.weight"))?;
    let q_bias = tensors.get(&format!("{attn_prefix}.q_proj.bias"));
    let k_bias = tensors.get(&format!("{attn_prefix}.k_proj.bias"));
    let v_bias = tensors.get(&format!("{attn_prefix}.v_proj.bias"));
    let o_bias = tensors.get(&format!("{attn_prefix}.o_proj.bias"));
    let q_norm = tensors.get(&format!("{attn_prefix}.q_norm.weight"));
    let k_norm = tensors.get(&format!("{attn_prefix}.k_norm.weight"));
    let gate_proj = tensor(tensors, &format!("{prefix}.mlp.gate_proj.weight"))?;
    let up_proj = tensor(tensors, &format!("{prefix}.mlp.up_proj.weight"))?;
    let down_proj = tensor(tensors, &format!("{prefix}.mlp.down_proj.weight"))?;
    let ln1_values = ln1.values()?;
    let ln2_values = ln2.values()?;
    let q_norm_values = q_norm.map(Tensor::values).transpose()?;
    let k_norm_values = k_norm.map(Tensor::values).transpose()?;
    let head_dim = config.head_dim;
    let n_heads = config.num_attention_heads;
    let n_kv = config.num_key_value_heads;
    let q_dim = n_heads
        .checked_mul(head_dim)
        .context("num_attention_heads * head_dim overflows usize")?;
    let group = n_heads / n_kv;
    let scale = (head_dim as f32).sqrt();
    let mut outputs = Vec::with_capacity(rows.len());
    let mut scores = Vec::new();
    let batch = rows.len() >= PREFILL_ROWS
        && [gate_proj, up_proj, down_proj]
            .into_iter()
            .all(supports_prefill_rows);
    let mut start = 0;
    for (row_values, rotation) in rows.iter().zip(rotations) {
        let normed = rms_norm(row_values, ln1_values, config.rms_norm_eps)?;
        let mut q = linear_transposed(&normed, q_proj, q_bias)?;
        let mut k = linear_transposed(&normed, k_proj, k_bias)?;
        let v = linear_transposed(&normed, v_proj, v_bias)?;
        if let Some(weights) = q_norm_values {
            for head in 0..n_heads {
                let start = head * head_dim;
                rms_norm_in_place(
                    &mut q[start..start + head_dim],
                    weights,
                    config.rms_norm_eps,
                )?;
            }
        }
        if let Some(weights) = k_norm_values {
            for head in 0..n_kv {
                let start = head * head_dim;
                rms_norm_in_place(
                    &mut k[start..start + head_dim],
                    weights,
                    config.rms_norm_eps,
                )?;
            }
        }
        for head in 0..n_heads {
            let start = head * head_dim;
            apply_rope(&mut q[start..start + head_dim], rotation);
        }
        for head in 0..n_kv {
            let start = head * head_dim;
            apply_rope(&mut k[start..start + head_dim], rotation);
        }
        for kv_head in 0..n_kv {
            let start = kv_head * head_dim;
            cache.keys[kv_head].extend_from_slice(&k[start..start + head_dim]);
            cache.values[kv_head].extend_from_slice(&v[start..start + head_dim]);
        }
        let mut mixed = vec![0.0f32; q_dim];
        for head in 0..n_heads {
            let start = head * head_dim;
            let q_head = &q[start..start + head_dim];
            let kv_head = head / group;
            scores.clear();
            scores.extend(
                cache.keys[kv_head]
                    .chunks_exact(head_dim)
                    .map(|key| dot(q_head, key) / scale),
            );
            softmax_in_place(&mut scores);
            let mixed_head = &mut mixed[start..start + head_dim];
            for (weight, value) in scores
                .iter()
                .zip(cache.values[kv_head].chunks_exact(head_dim))
            {
                for (out, &component) in mixed_head.iter_mut().zip(value) {
                    *out += weight * component;
                }
            }
        }
        let projected = linear_transposed(&mixed, o_proj, o_bias)?;
        let hidden: Vec<f32> = row_values
            .iter()
            .zip(&projected)
            .map(|(a, b)| a + b)
            .collect();
        outputs.push(hidden);
        let count = if batch && rows.len() - start >= PREFILL_ROWS {
            PREFILL_ROWS
        } else {
            1
        };
        if outputs.len() - start == count {
            mlp(
                &mut outputs[start..],
                ln2_values,
                config.rms_norm_eps,
                gate_proj,
                up_proj,
                down_proj,
            )?;
            start = outputs.len();
        }
    }
    Ok(outputs)
}

fn mlp(
    rows: &mut [Vec<f32>],
    norm: &[f32],
    eps: f32,
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
) -> Result<()> {
    let count = rows.len();
    let input = if count == 1 {
        rms_norm(&rows[0], norm, eps)?
    } else {
        let mut input = vec![0.0; count * norm.len()];
        for (i, row) in rows.iter().enumerate() {
            let values = rms_norm(row, norm, eps)?;
            for (block, chunk) in input
                .chunks_exact_mut(count * 8)
                .zip(values.as_chunks::<8>().0)
            {
                block[i * 8..i * 8 + 8].copy_from_slice(chunk);
            }
        }
        input
    };
    let mut activated = project_rows(&input, gate, count)?;
    let up = project_rows(&input, up, count)?;
    for (g, u) in activated.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
    let output = project_rows(&activated, down, count)?;
    for (i, row) in rows.iter_mut().enumerate() {
        for (dst, block) in row.chunks_mut(8).zip(output.chunks(count * 8)) {
            for (value, delta) in dst.iter_mut().zip(&block[i * 8..]) {
                *value += delta;
            }
        }
    }
    Ok(())
}

pub struct LlamaModel {
    config: LlamaConfig,
    tensors: HashMap<String, Tensor>,
    caches: Vec<LlamaLayerCache>,
    inv_freq: Vec<f32>,
    vocab_size: usize,
    max_positions: usize,
    tied_output: bool,
    next_position: Option<usize>,
}

impl LlamaModel {
    pub fn new(config: LlamaConfig, tensors: HashMap<String, Tensor>) -> Result<Self> {
        let mut checks = TensorChecks::new(&tensors);
        let embed = checks.take("model.embed_tokens.weight")?;
        let vocabulary = row_count(embed)?;
        if columns(embed)? != config.hidden_size {
            bail!(
                "model.embed_tokens.weight has {} columns but hidden_size is {}",
                columns(embed)?,
                config.hidden_size
            );
        }
        if let Some(vocab_size) = config.vocab_size
            && vocab_size != vocabulary
        {
            bail!(
                "config vocab_size is {vocab_size} but model.embed_tokens.weight has {vocabulary} rows"
            );
        }
        let tied_output = match config.tie_word_embeddings {
            Some(true) => true,
            Some(false) => {
                if !tensors.contains_key("lm_head.weight") {
                    bail!("config tie_word_embeddings is false but lm_head.weight is missing");
                }
                false
            }
            None => !tensors.contains_key("lm_head.weight"),
        };
        if tensors.contains_key("lm_head.weight") {
            checks.expect_shape("lm_head.weight", &[vocabulary, config.hidden_size])?;
        }
        let q_dim = config
            .num_attention_heads
            .checked_mul(config.head_dim)
            .context("num_attention_heads * head_dim overflows usize")?;
        let kv_dim = config
            .num_key_value_heads
            .checked_mul(config.head_dim)
            .context("num_key_value_heads * head_dim overflows usize")?;
        crate::tensors::check_layer_indices(&tensors, "model.layers.", config.num_hidden_layers)?;
        let qwen3 = config.model_type.as_deref() == Some("qwen3");
        let declared_qwen2 =
            config.declared_architecture && config.model_type.as_deref() == Some("qwen2");
        let attention_bias = match config.model_type.as_deref() {
            Some("llama" | "qwen3") => config
                .attention_bias
                .or(config.declared_architecture.then_some(false)),
            _ => None,
        };
        let first_q_norm = tensors.contains_key("model.layers.0.self_attn.q_norm.weight");
        for layer in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");
            let attn = format!("{prefix}.self_attn");
            checks.expect_shape(
                &format!("{prefix}.input_layernorm.weight"),
                &[config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{attn}.q_proj.weight"),
                &[q_dim, config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{attn}.k_proj.weight"),
                &[kv_dim, config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{attn}.v_proj.weight"),
                &[kv_dim, config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{attn}.o_proj.weight"),
                &[config.hidden_size, q_dim],
            )?;
            for (name, dim) in [
                ("q_proj.bias", q_dim),
                ("k_proj.bias", kv_dim),
                ("v_proj.bias", kv_dim),
                ("o_proj.bias", config.hidden_size),
            ] {
                let tensor_name = format!("{attn}.{name}");
                let present = tensors.contains_key(&tensor_name);
                if declared_qwen2 {
                    let required = name != "o_proj.bias";
                    if present != required {
                        bail!("Qwen2ForCausalLM requires biases on Q, K and V only: {tensor_name}");
                    }
                } else if let Some(required) = attention_bias
                    && present != required
                {
                    let state = if present { "present" } else { "missing" };
                    bail!("config.json: attention_bias is {required} but {tensor_name} is {state}");
                }
                if present {
                    checks.expect_shape(&tensor_name, &[dim])?;
                }
            }
            let q_norm = format!("{attn}.q_norm.weight");
            let k_norm = format!("{attn}.k_norm.weight");
            let normalized = tensors.contains_key(&q_norm);
            if normalized != tensors.contains_key(&k_norm) {
                bail!("{attn}: q_norm.weight and k_norm.weight must be present together");
            }
            if config.declared_architecture && normalized != qwen3 {
                if qwen3 {
                    bail!("Qwen3ForCausalLM requires {q_norm} and {k_norm}");
                }
                bail!("{q_norm} and {k_norm} are unsupported for the declared architecture");
            }
            if qwen3 && normalized != first_q_norm {
                bail!("{attn}: inconsistent query/key normalization across Qwen3 layers");
            }
            if normalized {
                checks.expect_shape(&q_norm, &[config.head_dim])?;
                checks.expect_shape(&k_norm, &[config.head_dim])?;
            }
            checks.expect_shape(
                &format!("{prefix}.mlp.gate_proj.weight"),
                &[config.intermediate_size, config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{prefix}.mlp.up_proj.weight"),
                &[config.intermediate_size, config.hidden_size],
            )?;
            checks.expect_shape(
                &format!("{prefix}.mlp.down_proj.weight"),
                &[config.hidden_size, config.intermediate_size],
            )?;
        }
        checks.expect_shape("model.norm.weight", &[config.hidden_size])?;
        checks.finish()?;
        let inv_freq = if config.num_hidden_layers == 0 {
            Vec::new()
        } else {
            build_inv_freq(config.head_dim, config.rope_theta)?
        };
        let max_positions = config.max_position_embeddings.unwrap_or(usize::MAX);
        Ok(Self {
            config,
            tensors,
            caches: Vec::new(),
            inv_freq,
            vocab_size: vocabulary,
            max_positions,
            tied_output,
            next_position: None,
        })
    }

    fn embedding_row(&self, token: usize) -> Result<Vec<f32>> {
        let embed = tensor(&self.tensors, "model.embed_tokens.weight")?;
        Ok(row(embed, token)
            .with_context(|| {
                format!(
                    "token id {token} is out of range for model.embed_tokens.weight with shape {:?}",
                    embed.shape
                )
            })?
            .into_owned())
    }

    fn logits_from_rows(&self, rows: &[Vec<f32>]) -> Result<Vec<f32>> {
        let last = rows
            .last()
            .context("ids.json must contain at least one token")?;
        let norm = tensor(&self.tensors, "model.norm.weight")?;
        let normalized = rms_norm(last, norm.values()?, self.config.rms_norm_eps)?;
        let head = if self.tied_output {
            tensor(&self.tensors, "model.embed_tokens.weight")?
        } else {
            tensor(&self.tensors, "lm_head.weight")?
        };
        dot_rows(&normalized, head)
    }

    fn forward_rows(
        &self,
        mut rows: Vec<Vec<f32>>,
        positions: &[usize],
        caches: &mut [LlamaLayerCache],
    ) -> Result<Vec<f32>> {
        let rotations: Vec<Vec<(f32, f32)>> = if caches.is_empty() {
            Vec::new()
        } else {
            positions
                .iter()
                .map(|&position| rope_rotation(position, &self.inv_freq))
                .collect()
        };
        for (layer, cache) in caches.iter_mut().enumerate() {
            rows = layer_forward(&rows, &rotations, layer, &self.config, &self.tensors, cache)?;
        }
        self.logits_from_rows(&rows)
    }
}

impl Model for LlamaModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn validate_cache(&self, positions: usize) -> Result<()> {
        crate::model::validate_cache_size(
            positions,
            self.config.num_hidden_layers,
            self.config.num_key_value_heads,
            self.config.head_dim,
        )
    }

    fn reset(&mut self) {
        self.next_position = None;
        self.caches.clear();
    }

    fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.reset();
        if ids.is_empty() {
            bail!("ids.json must contain at least one token");
        }
        if ids.len() > self.max_positions {
            bail!(
                "prompt has {} tokens but the model supports at most {} positions",
                ids.len(),
                self.max_positions
            );
        }
        let mut rows = Vec::with_capacity(ids.len());
        for &id in ids {
            rows.push(self.embedding_row(id)?);
        }
        let positions: Vec<usize> = (0..ids.len()).collect();
        let mut caches: Vec<_> = (0..self.config.num_hidden_layers)
            .map(|_| LlamaLayerCache::new(self.config.num_key_value_heads))
            .collect();
        let logits = self.forward_rows(rows, &positions, &mut caches)?;
        self.caches = caches;
        self.next_position = Some(ids.len());
        Ok(logits)
    }

    fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        let position = self
            .next_position
            .context("step requires a prior logits call")?;
        if token >= self.vocab_size {
            bail!(
                "token id {token} is outside the vocabulary ({} tokens)",
                self.vocab_size
            );
        }
        if position >= self.max_positions {
            bail!(
                "position {position} exceeds the model's {} positions",
                self.max_positions
            );
        }
        let rows = vec![self.embedding_row(token)?];
        self.next_position = None;
        let mut caches = std::mem::take(&mut self.caches);
        let logits = self.forward_rows(rows, &[position], &mut caches)?;
        self.caches = caches;
        self.next_position = Some(position + 1);
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::model::generate;
    use crate::sampling::parse_tokens;
    use crate::tensors::test_tensor as tensor;

    fn fill(len: usize, seed: usize) -> Vec<f32> {
        let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF_CAFE_BABE;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let value = ((state >> 33) as u32) as f32 / u32::MAX as f32;
                (value - 0.5) * 0.8
            })
            .collect()
    }

    fn add(tensors: &mut HashMap<String, Tensor>, name: &str, shape: Vec<u64>, seed: usize) {
        let len = shape.iter().map(|&dim| dim as usize).product();
        tensors.insert(name.to_string(), tensor(shape, fill(len, seed)));
    }

    fn tiny_config() -> LlamaConfig {
        LlamaConfig {
            hidden_size: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            num_hidden_layers: 2,
            intermediate_size: 16,
            vocab_size: Some(6),
            max_position_embeddings: Some(8),
            head_dim: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: None,
            attention_bias: None,
            model_type: None,
            declared_architecture: false,
        }
    }

    fn tiny_tensors(qwen_features: bool) -> HashMap<String, Tensor> {
        let mut tensors = HashMap::new();
        add(&mut tensors, "model.embed_tokens.weight", vec![6, 8], 1);
        add(&mut tensors, "model.norm.weight", vec![8], 2);
        for layer in 0..2 {
            let prefix = format!("model.layers.{layer}");
            let attn = format!("{prefix}.self_attn");
            let seed = 20 + layer * 20;
            add(
                &mut tensors,
                &format!("{prefix}.input_layernorm.weight"),
                vec![8],
                seed,
            );
            add(
                &mut tensors,
                &format!("{prefix}.post_attention_layernorm.weight"),
                vec![8],
                seed + 1,
            );
            add(
                &mut tensors,
                &format!("{attn}.q_proj.weight"),
                vec![16, 8],
                seed + 2,
            );
            add(
                &mut tensors,
                &format!("{attn}.k_proj.weight"),
                vec![8, 8],
                seed + 3,
            );
            add(
                &mut tensors,
                &format!("{attn}.v_proj.weight"),
                vec![8, 8],
                seed + 4,
            );
            add(
                &mut tensors,
                &format!("{attn}.o_proj.weight"),
                vec![8, 16],
                seed + 5,
            );
            add(
                &mut tensors,
                &format!("{prefix}.mlp.gate_proj.weight"),
                vec![16, 8],
                seed + 6,
            );
            add(
                &mut tensors,
                &format!("{prefix}.mlp.up_proj.weight"),
                vec![16, 8],
                seed + 7,
            );
            add(
                &mut tensors,
                &format!("{prefix}.mlp.down_proj.weight"),
                vec![8, 16],
                seed + 8,
            );
            if qwen_features {
                add(
                    &mut tensors,
                    &format!("{attn}.q_proj.bias"),
                    vec![16],
                    seed + 9,
                );
                add(
                    &mut tensors,
                    &format!("{attn}.k_proj.bias"),
                    vec![8],
                    seed + 10,
                );
                add(
                    &mut tensors,
                    &format!("{attn}.v_proj.bias"),
                    vec![8],
                    seed + 11,
                );
                add(
                    &mut tensors,
                    &format!("{attn}.q_norm.weight"),
                    vec![4],
                    seed + 12,
                );
                add(
                    &mut tensors,
                    &format!("{attn}.k_norm.weight"),
                    vec![4],
                    seed + 13,
                );
                add(
                    &mut tensors,
                    &format!("{attn}.o_proj.bias"),
                    vec![8],
                    seed + 14,
                );
            }
        }
        if qwen_features {
            add(&mut tensors, "lm_head.weight", vec![6, 8], 3);
        }
        tensors
    }

    fn tiny_llama(qwen_features: bool) -> LlamaModel {
        LlamaModel::new(tiny_config(), tiny_tensors(qwen_features)).unwrap()
    }

    #[test]
    fn packed_bf16_steps_match_expanded_full_passes() {
        for tied in [true, false] {
            let mut config = tiny_config();
            config.tie_word_embeddings = Some(tied);
            let mut packed = tiny_tensors(true);
            let mut expanded = tiny_tensors(true);
            for (name, weight) in &mut packed {
                if weight.shape.len() != 2 {
                    continue;
                }
                let bits = weight
                    .values()
                    .unwrap()
                    .iter()
                    .map(|x| (x.to_bits() >> 16) as u16);
                let values = bits
                    .clone()
                    .map(|b| f32::from_bits(u32::from(b) << 16))
                    .collect();
                expanded.insert(name.clone(), tensor(weight.shape.clone(), values));
                *weight = crate::tensors::test_bf16_matrix(weight.shape.clone(), bits);
            }
            let mut model = LlamaModel::new(config.clone(), packed).unwrap();
            let mut reference = LlamaModel::new(config, expanded).unwrap();
            let mut ids = vec![1, 2, 4, 0, 3];
            assert_eq!(model.logits(&ids).unwrap(), reference.logits(&ids).unwrap());
            for (layer, expected) in model.caches.iter().zip(&reference.caches) {
                assert_eq!(layer.keys, expected.keys);
                assert_eq!(layer.values, expected.values);
            }
            for id in [4, 0, 3] {
                ids.push(id);
                assert_eq!(model.step(id).unwrap(), reference.logits(&ids).unwrap());
            }
            assert_eq!(model.logits(&ids).unwrap(), reference.logits(&ids).unwrap());
        }
    }

    fn assert_logits_close(left: &[f32], right: &[f32], tolerance: f32) {
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(right) {
            assert!((a - b).abs() < tolerance, "{a} != {b}");
        }
    }

    #[test]
    fn rms_norm_normalizes_and_scales() {
        let out = rms_norm(&[3.0, 4.0], &[1.0, 1.0], 0.0).unwrap();
        let denom = 12.5f32.sqrt();
        assert!((out[0] - 3.0 / denom).abs() < 1e-6);
        assert!((out[1] - 4.0 / denom).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_applies_weight_and_eps() {
        let out = rms_norm(&[1.0, 1.0], &[2.0, 4.0], 1.0).unwrap();
        let denom = 2.0f32.sqrt();
        assert!((out[0] - 2.0 / denom).abs() < 1e-6);
        assert!((out[1] - 4.0 / denom).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_rejects_overflow_before_division() {
        let weights = [1.0; 4];
        let normal = rms_norm(&[1e12, -1e12, 1e12, -1e12], &weights, 1e-6).unwrap();
        assert_eq!(normal, [1.0, -1.0, 1.0, -1.0]);
        for x in [1e19, 1e20] {
            let mut row = [x, -x, x, -x];
            let error = rms_norm_in_place(&mut row, &weights, 1e-6).unwrap_err();
            assert!(error.to_string().contains("RMSNorm denominator"), "{error}");
            assert_eq!(row, [x, -x, x, -x]);
        }
    }

    #[test]
    fn rms_norm_rejects_mismatched_weight() {
        assert!(rms_norm(&[1.0, 2.0], &[1.0], 1e-6).is_err());
    }

    #[test]
    fn apply_rope_rotates_pairs_by_position() {
        let mut values = [1.0f32, 0.0];
        let rotation = rope_rotation(1, &[1.0]);
        apply_rope(&mut values, &rotation);
        assert!((values[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((values[1] - 1.0f32.sin()).abs() < 1e-6);
        let mut untouched = [0.3f32, -0.7];
        let rotation = rope_rotation(0, &[1.0]);
        apply_rope(&mut untouched, &rotation);
        assert_eq!(untouched, [0.3, -0.7]);
    }

    #[test]
    fn apply_rope_uses_half_split_pairs() {
        let mut values = [1.0f32, 2.0, 3.0, 4.0];
        let freqs = [1.0f32, 0.5];
        let rotation = rope_rotation(1, &freqs);
        apply_rope(&mut values, &rotation);
        let expected = [
            1.0 * 1.0f32.cos() - 3.0 * 1.0f32.sin(),
            2.0 * 0.5f32.cos() - 4.0 * 0.5f32.sin(),
            3.0 * 1.0f32.cos() + 1.0 * 1.0f32.sin(),
            4.0 * 0.5f32.cos() + 2.0 * 0.5f32.sin(),
        ];
        for (got, want) in values.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
    }

    #[test]
    fn apply_rope_preserves_norm() {
        let mut values = [0.5f32, -0.25, 0.75, 0.1];
        let before: f32 = values.iter().map(|x| x * x).sum();
        let rotation = rope_rotation(7, &[0.5, 0.25]);
        apply_rope(&mut values, &rotation);
        let after: f32 = values.iter().map(|x| x * x).sum();
        assert!((before - after).abs() < 1e-5, "{before} != {after}");
    }

    #[test]
    fn llama_model_step_matches_full_forward() {
        for qwen_features in [false, true] {
            let mut direct = tiny_llama(qwen_features);
            let full = direct.logits(&[1, 2, 3]).unwrap();
            let mut stepped = tiny_llama(qwen_features);
            let _prompt = stepped.logits(&[1, 2]).unwrap();
            let step_logits = stepped.step(3).unwrap();
            assert_eq!(full.len(), 6);
            assert_logits_close(&full, &step_logits, 1e-4);
        }
    }

    #[test]
    fn llama_model_multiple_steps_match_full_forward() {
        for qwen_features in [false, true] {
            let mut direct = tiny_llama(qwen_features);
            let full = direct.logits(&[1, 2, 3, 4]).unwrap();
            let mut stepped = tiny_llama(qwen_features);
            let _prompt = stepped.logits(&[1, 2]).unwrap();
            let _ = stepped.step(3).unwrap();
            let step_logits = stepped.step(4).unwrap();
            assert_logits_close(&full, &step_logits, 1e-4);
        }
    }

    #[test]
    fn llama_model_prefix_changes_logits() {
        let mut model = tiny_llama(false);
        let prefix_a = model.logits(&[1, 2]).unwrap();
        let prefix_b = model.logits(&[3, 2]).unwrap();
        let max_diff = prefix_a
            .iter()
            .zip(&prefix_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "prefix did not influence logits with the same final token: {max_diff}"
        );
    }

    #[test]
    fn llama_model_resets_state_for_new_prompts() {
        let mut reused = tiny_llama(false);
        let _ = reused.logits(&[1, 2, 3]).unwrap();
        let after_reset = reused.logits(&[4, 5]).unwrap();
        let mut fresh = tiny_llama(false);
        let fresh_logits = fresh.logits(&[4, 5]).unwrap();
        assert_logits_close(&after_reset, &fresh_logits, 1e-6);
    }

    #[test]
    fn llama_model_step_requires_prompt_logits() {
        let mut model = tiny_llama(false);
        let error = model.step(1).unwrap_err().to_string();
        assert!(error.contains("prior logits call"), "{error}");
    }

    #[test]
    fn llama_failed_forward_requires_fresh_prefill() {
        let mut model = tiny_llama(true);
        let name = "model.layers.1.input_layernorm.weight";
        let expected = tiny_llama(true).logits(&[1, 2, 3]).unwrap();
        for during_step in [true, false] {
            model.logits(&[1, 2]).unwrap();
            let weight = model.tensors.remove(name).unwrap();
            let result = if during_step {
                model.step(3)
            } else {
                model.logits(&[1, 2])
            };
            assert_eq!(result.unwrap_err().to_string(), format!("missing {name}"));
            model.tensors.insert(name.to_owned(), weight);

            let error = model.step(3).unwrap_err();
            assert!(error.to_string().contains("prior logits call"), "{error}");
            assert!(model.caches.is_empty());

            model.logits(&[1, 2]).unwrap();
            assert!(model.step(model.vocab_size()).is_err());
            assert_logits_close(&model.step(3).unwrap(), &expected, 1e-4);
        }
    }

    #[test]
    fn llama_model_failed_empty_prompt_clears_state() {
        let mut model = tiny_llama(false);
        let _ = model.logits(&[1, 2]).unwrap();
        let error = model.logits(&[]).unwrap_err().to_string();
        assert!(error.contains("at least one token"), "{error}");
        assert!(model.caches.is_empty());
        let error = model.step(3).unwrap_err().to_string();
        assert!(error.contains("prior logits call"), "{error}");
    }

    #[test]
    fn llama_model_generates_greedy_tokens() {
        let mut llama = tiny_llama(false);
        let tokens = parse_tokens(r#"{"count": 3}"#).unwrap();
        let vocab = llama.vocab_size();
        let generated = generate(&mut llama, &[0, 1], &tokens, &[], vocab).unwrap();
        assert_eq!(generated.len(), 3);
        assert!(generated.iter().all(|&id| id < 6));
    }

    #[test]
    fn llama_model_reports_vocab_and_positions() {
        let llama = tiny_llama(false);
        assert_eq!(llama.vocab_size(), 6);
        assert_eq!(llama.max_positions(), 8);
    }

    #[test]
    fn llama_model_enforces_position_limit() {
        let mut model = tiny_llama(false);
        let too_long = vec![0usize; 9];
        let error = model.logits(&too_long).unwrap_err().to_string();
        assert!(
            error.contains("prompt has 9 tokens but the model supports at most 8 positions"),
            "{error}"
        );
        let prompt = [0usize; 8];
        let _ = model.logits(&prompt).unwrap();
        let error = model.step(0).unwrap_err().to_string();
        assert!(
            error.contains("position 8 exceeds the model's 8 positions"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_rejects_missing_tensors() {
        let mut tensors = tiny_tensors(false);
        tensors.remove("model.layers.0.mlp.gate_proj.weight");
        let error = LlamaModel::new(tiny_config(), tensors)
            .err()
            .expect("missing gate_proj should fail")
            .to_string();
        assert!(
            error.contains("missing model.layers.0.mlp.gate_proj.weight"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_rejects_wrong_shapes() {
        let mut tensors = tiny_tensors(false);
        add(
            &mut tensors,
            "model.layers.0.self_attn.q_proj.weight",
            vec![3, 4],
            5,
        );
        let error = LlamaModel::new(tiny_config(), tensors)
            .err()
            .expect("wrong q_proj shape should fail")
            .to_string();
        assert!(
            error.contains("model.layers.0.self_attn.q_proj.weight has shape"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_rejects_vocab_mismatch() {
        let mut config = tiny_config();
        config.vocab_size = Some(5);
        let error = LlamaModel::new(config, tiny_tensors(false))
            .err()
            .expect("vocab mismatch should fail")
            .to_string();
        assert!(
            error.contains("config vocab_size is 5 but model.embed_tokens.weight has 6 rows"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_requires_lm_head_when_tie_word_embeddings_is_false() {
        let mut config = tiny_config();
        config.tie_word_embeddings = Some(false);
        let error = LlamaModel::new(config, tiny_tensors(false))
            .err()
            .expect("missing lm_head with explicit untied embeddings should fail")
            .to_string();
        assert!(
            error.contains("tie_word_embeddings is false but lm_head.weight is missing"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_honors_explicit_tied_embeddings() {
        let mut config = tiny_config();
        config.tie_word_embeddings = Some(true);
        let mut model = LlamaModel::new(config, tiny_tensors(true)).unwrap();
        let tied_logits = model.logits(&[1, 2]).unwrap();
        let mut untied_tensors = tiny_tensors(true);
        untied_tensors.remove("lm_head.weight");
        let mut fallback = LlamaModel::new(tiny_config(), untied_tensors).unwrap();
        let fallback_logits = fallback.logits(&[1, 2]).unwrap();
        assert_logits_close(&tied_logits, &fallback_logits, 1e-6);
    }

    #[test]
    fn llama_model_applies_output_projection_bias() {
        let mut tensors = tiny_tensors(false);
        add(
            &mut tensors,
            "model.layers.0.self_attn.o_proj.bias",
            vec![8],
            70,
        );
        add(
            &mut tensors,
            "model.layers.1.self_attn.o_proj.bias",
            vec![8],
            71,
        );
        let mut biased = LlamaModel::new(tiny_config(), tensors).unwrap();
        let biased_logits = biased.logits(&[1, 2]).unwrap();
        let mut plain = tiny_llama(false);
        let plain_logits = plain.logits(&[1, 2]).unwrap();
        let max_diff = biased_logits
            .iter()
            .zip(&plain_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "o_proj.bias did not influence logits: {max_diff}"
        );
    }

    #[test]
    fn llama_model_rejects_wrong_output_bias_shape() {
        let mut tensors = tiny_tensors(false);
        add(
            &mut tensors,
            "model.layers.0.self_attn.o_proj.bias",
            vec![7],
            72,
        );
        let error = LlamaModel::new(tiny_config(), tensors)
            .err()
            .expect("wrong o_proj.bias shape should fail")
            .to_string();
        assert!(
            error.contains("model.layers.0.self_attn.o_proj.bias has shape"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_rejects_overflowing_dimensions() {
        let config = LlamaConfig {
            hidden_size: 8,
            num_attention_heads: usize::MAX,
            num_key_value_heads: 1,
            num_hidden_layers: 0,
            intermediate_size: 4,
            vocab_size: None,
            max_position_embeddings: None,
            head_dim: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: None,
            attention_bias: None,
            model_type: None,
            declared_architecture: false,
        };
        let error = LlamaModel::new(config, tiny_tensors(false))
            .err()
            .expect("overflowing config should fail")
            .to_string();
        assert!(
            error.contains("num_attention_heads * head_dim overflows usize"),
            "{error}"
        );
    }

    #[test]
    fn llama_rope_frequencies_reject_unallocatable_head_dim() {
        let error = build_inv_freq(usize::MAX - 1, 10_000.0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("RoPE frequencies"), "{error}");
    }

    #[test]
    fn zero_layer_llama_skips_rope_allocations() {
        let config = LlamaConfig {
            hidden_size: 8,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            num_hidden_layers: 0,
            intermediate_size: 4,
            vocab_size: Some(6),
            max_position_embeddings: Some(128),
            head_dim: usize::MAX - 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: None,
            attention_bias: None,
            model_type: None,
            declared_architecture: false,
        };
        let mut tensors = HashMap::new();
        add(&mut tensors, "model.embed_tokens.weight", vec![6, 8], 1);
        add(&mut tensors, "model.norm.weight", vec![8], 2);
        let mut model = LlamaModel::new(config, tensors).unwrap();
        assert!(model.inv_freq.is_empty());
        assert_eq!(model.logits(&[1, 2]).unwrap().len(), 6);
        assert_eq!(model.step(3).unwrap().len(), 6);
    }

    #[test]
    fn declared_qwen3_requires_query_and_key_norms() {
        let mut settings = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "hidden_size": 8, "head_dim": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2,
            "intermediate_size": 16, "attention_bias": true
        });
        for explicit in [false, true] {
            if explicit {
                settings["model_type"] = serde_json::json!("qwen3");
            }
            let config = crate::config::parse_config(&settings.to_string()).unwrap();
            crate::model::load_model(&config, tiny_tensors(true)).unwrap();
            let mut tensors = tiny_tensors(true);
            tensors.retain(|name, _| !name.ends_with("_norm.weight"));
            let error = crate::model::load_model(&config, tensors).err().unwrap();
            assert!(error.to_string().contains("q_norm"), "{error}");
        }
    }

    #[test]
    fn declared_llama_and_qwen2_check_attention_weights() {
        let mut config = tiny_config();
        config.declared_architecture = true;
        config.model_type = Some("llama".into());
        config.attention_bias = Some(true);
        let error = LlamaModel::new(config.clone(), tiny_tensors(true))
            .err()
            .unwrap();
        assert!(error.to_string().contains("q_norm"), "{error}");

        config.model_type = Some("qwen2".into());
        config.attention_bias = None;
        let mut tensors = tiny_tensors(true);
        tensors.retain(|name, _| !name.ends_with("_norm.weight"));
        assert!(LlamaModel::new(config.clone(), tensors).is_err());
        assert!(LlamaModel::new(config.clone(), tiny_tensors(false)).is_err());
        let mut tensors = tiny_tensors(true);
        tensors.retain(|name, _| !name.ends_with("o_proj.bias") && !name.ends_with("_norm.weight"));
        LlamaModel::new(config, tensors).unwrap();
    }

    #[test]
    fn dense_model_rejects_unexpected_tensors_and_invalid_tied_heads() {
        let mut config = tiny_config();
        config.tie_word_embeddings = Some(true);
        for name in [
            "lm_head.bias",
            "model.norm.bias",
            "model.layers.00.self_attn.q_proj.weight",
            "model.layers.0.input_layernorm.bias",
            "lm_head.weight",
        ] {
            let mut tensors = tiny_tensors(true);
            add(&mut tensors, name, vec![8], 99);
            let error = LlamaModel::new(config.clone(), tensors).err().unwrap();
            assert!(error.to_string().contains(name), "{error}");
        }
    }

    #[test]
    fn qwen3_rejects_extra_layers_partial_norms_and_mlp_biases() {
        let mut config = tiny_config();
        config.model_type = Some("qwen3".into());
        LlamaModel::new(config.clone(), tiny_tensors(true)).unwrap();
        let mut tensors = tiny_tensors(true);
        tensors.remove("model.layers.1.self_attn.k_norm.weight");
        assert!(LlamaModel::new(config.clone(), tensors).is_err());
        let mut tensors = tiny_tensors(true);
        tensors.remove("model.layers.1.self_attn.q_norm.weight");
        tensors.remove("model.layers.1.self_attn.k_norm.weight");
        assert!(LlamaModel::new(config.clone(), tensors).is_err());
        let mut tensors = tiny_tensors(true);
        add(
            &mut tensors,
            "model.layers.1.mlp.down_proj.bias",
            vec![8],
            99,
        );
        assert!(LlamaModel::new(config.clone(), tensors).is_err());
        config.num_hidden_layers = 1;
        assert!(LlamaModel::new(config, tiny_tensors(true)).is_err());
    }

    #[test]
    fn qwen3_attention_bias_true_requires_all_bias_tensors() {
        let mut config = tiny_config();
        config.model_type = Some("qwen3".to_string());
        config.attention_bias = Some(true);
        assert!(LlamaModel::new(config.clone(), tiny_tensors(true)).is_ok());
        let mut tensors = tiny_tensors(true);
        tensors.remove("model.layers.1.self_attn.o_proj.bias");
        let error = LlamaModel::new(config, tensors)
            .err()
            .expect("missing bias tensor should fail")
            .to_string();
        assert!(
            error.contains("attention_bias is true")
                && error.contains("model.layers.1.self_attn.o_proj.bias is missing"),
            "{error}"
        );
    }

    #[test]
    fn qwen3_attention_bias_false_rejects_bias_tensors() {
        let mut config = tiny_config();
        config.model_type = Some("qwen3".to_string());
        config.attention_bias = Some(false);
        assert!(LlamaModel::new(config.clone(), tiny_tensors(false)).is_ok());
        let error = LlamaModel::new(config, tiny_tensors(true))
            .err()
            .expect("unexpected bias tensor should fail")
            .to_string();
        assert!(
            error.contains("attention_bias is false")
                && error.contains("model.layers.0.self_attn.q_proj.bias is present"),
            "{error}"
        );
    }

    #[test]
    fn qwen3_attention_bias_absent_keeps_tensor_inference() {
        let mut config = tiny_config();
        config.model_type = Some("qwen3".to_string());
        assert!(LlamaModel::new(config.clone(), tiny_tensors(true)).is_ok());
        assert!(LlamaModel::new(config, tiny_tensors(false)).is_ok());
    }

    #[test]
    fn llama_checks_explicit_attention_bias_in_every_layer() {
        let mut config = tiny_config();
        config.model_type = Some("llama".to_string());
        for present in [false, true] {
            config.attention_bias = None;
            assert!(LlamaModel::new(config.clone(), tiny_tensors(present)).is_ok());
            config.attention_bias = Some(present);
            assert!(LlamaModel::new(config.clone(), tiny_tensors(present)).is_ok());
            config.attention_bias = Some(!present);
            assert!(LlamaModel::new(config.clone(), tiny_tensors(present)).is_err());
        }
        config.attention_bias = Some(true);
        let mut tensors = tiny_tensors(true);
        tensors.remove("model.layers.1.self_attn.o_proj.bias");
        assert!(LlamaModel::new(config, tensors).is_err());
    }

    #[test]
    fn qwen2_allows_biases_on_qkv_only() {
        let mut config = tiny_config();
        config.model_type = Some("qwen2".to_string());
        config.attention_bias = Some(true);
        let mut tensors = tiny_tensors(true);
        tensors.retain(|name, _| !name.ends_with("o_proj.bias") && !name.ends_with("_norm.weight"));
        assert!(LlamaModel::new(config, tensors).is_ok());
    }
}
