use std::cell::{Cell, OnceCell};
use std::sync::mpsc;
use std::thread;

use anyhow::{Context, Result, bail};

use crate::tensors::{Bf16Matrix, Tensor, bf16_to_f32};

pub const PREFILL_ROWS: usize = 4;

pub fn supports_prefill_rows(weight: &Tensor) -> bool {
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    avx2 && weight.bf16_matrix().is_some() && weight.shape.iter().all(|n| n.is_multiple_of(8))
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_with(a, b, |v| v)
}

#[inline(always)]
fn dot_with<T: Copy>(a: &[f32], b: &[T], decode: impl Fn(T) -> f32) -> f32 {
    assert_eq!(a.len(), b.len(), "dot inputs must have the same length");
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for (sum, (x, y)) in sums.iter_mut().zip(x.iter().zip(y)) {
            *sum += x * decode(*y);
        }
    }
    let mut total = sums.iter().sum::<f32>();
    for (x, y) in a_tail.iter().zip(b_tail) {
        total += x * decode(*y);
    }
    total
}

pub fn dot_rows(input: &[f32], weight: &Tensor) -> Result<Vec<f32>> {
    project_rows(input, weight, 1)
}

pub fn project_rows(input: &[f32], weight: &Tensor, batch: usize) -> Result<Vec<f32>> {
    let [rows, columns] = weight.shape.as_slice() else {
        bail!("weight must have shape [rows, columns]");
    };
    let rows = usize::try_from(*rows).context("row count does not fit in usize")?;
    let columns = usize::try_from(*columns).context("column count does not fit in usize")?;
    if columns.checked_mul(batch) != Some(input.len()) {
        bail!("row has {} numbers, weight expects {columns}", input.len());
    }
    if columns == 0 {
        bail!("weight must have a positive column count");
    }
    let expected = rows
        .checked_mul(columns)
        .context("weight shape is too large")?;
    if batch != 1 && (batch != PREFILL_ROWS || !supports_prefill_rows(weight)) {
        bail!("invalid BF16 prefill tile");
    }
    if let Some(matrix) = weight.bf16_matrix() {
        if matrix.elements().len() != expected {
            bail!("weight data does not match its shape");
        }
        if expected >= 1024 * 1024 && rows >= 128 {
            return POOL.with(|slot| {
                let pool = slot
                    .get_or_init(ProjectionPool::new)
                    .as_ref()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok(pool.project(input, matrix, rows, columns))
            });
        }
        return Ok(project_bf16(input, matrix.elements(), columns));
    }
    let values = weight.values()?;
    if values.len() != expected {
        bail!("weight data does not match its shape");
    }
    Ok(values
        .chunks_exact(columns)
        .map(|row| dot(input, row))
        .collect())
}

struct Job {
    matrix: Bf16Matrix,
    rows: std::ops::Range<usize>,
    width: usize,
    input: Vec<f32>,
}

struct ProjectionWorker {
    jobs: mpsc::Sender<Job>,
    results: mpsc::Receiver<Vec<f32>>,
}

fn receive<T>(rx: &mpsc::Receiver<T>, spin: bool) -> Option<T> {
    if spin {
        for _ in 0..5000 {
            if let Ok(value) = rx.try_recv() {
                return Some(value);
            }
            std::hint::spin_loop();
        }
    }
    rx.recv().ok()
}

impl ProjectionWorker {
    fn start(spin: bool) -> Option<Self> {
        let (jobs, requests) = mpsc::channel::<Job>();
        let (outputs, results) = mpsc::channel();
        thread::Builder::new()
            .spawn(move || {
                while let Some(job) = receive(&requests, spin) {
                    let output = project_range(&job.input, &job.matrix, job.rows, job.width);
                    if outputs.send(output).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self { jobs, results })
    }
}

struct ProjectionPool {
    workers: Vec<ProjectionWorker>,
    pack: bool,
    used_packing: Cell<bool>,
    used_threads: Cell<usize>,
}

thread_local! {
    static POOL: OnceCell<Result<ProjectionPool>> = const { OnceCell::new() };
}

pub fn projection_stats() -> (usize, bool) {
    POOL.with(|slot| match slot.get() {
        Some(Ok(pool)) => (pool.used_threads.get(), pool.used_packing.get()),
        _ => (1, false),
    })
}

impl ProjectionPool {
    fn new() -> Result<Self> {
        #[cfg(target_arch = "x86_64")]
        let pack = std::env::var_os("EKROE_PACK_BF16").as_deref() == Some("1".as_ref())
            && crate::packed::supported();
        #[cfg(not(target_arch = "x86_64"))]
        let pack = false;
        let available = thread::available_parallelism().map_or(1, usize::from);
        let count = match std::env::var_os("EKROE_THREADS") {
            Some(s) => s
                .to_str()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| (1..=8).contains(v))
                .context("EKROE_THREADS must be between 1 and 8")?,
            None if pack => 4,
            None => 2,
        };
        let workers = (1..count.min(available))
            .filter_map(|_| ProjectionWorker::start(pack))
            .collect();
        Ok(Self {
            workers,
            pack,
            used_packing: Cell::new(false),
            used_threads: Cell::new(1),
        })
    }

    fn project(&self, input: &[f32], matrix: &Bf16Matrix, rows: usize, width: usize) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        if self.pack
            && matrix
                .packed
                .get_or_init(|| crate::packed::Packed::new(matrix.elements(), width))
                .is_some()
        {
            self.used_packing.set(true);
        }
        let group = if (self.pack || input.len() != width) && rows.is_multiple_of(8) {
            8
        } else {
            1
        };
        let stride = rows / group / (self.workers.len() + 1) * group;
        let local = rows - stride * self.workers.len();
        let mut sent = 0;
        for (i, worker) in self.workers.iter().enumerate() {
            let start = local + i * stride;
            let job = Job {
                matrix: matrix.clone(),
                rows: start..start + stride,
                width,
                input: input.to_vec(),
            };
            if worker.jobs.send(job).is_err() {
                break;
            }
            sent += 1;
        }
        let mut output = project_range(input, matrix, 0..local, width);
        output.reserve_exact((rows - local) * (input.len() / width));
        let mut threads = 1;
        for (i, worker) in self.workers[..sent].iter().enumerate() {
            if let Some(part) = receive(&worker.results, self.pack) {
                threads += 1;
                output.extend(part);
            } else {
                let start = local + i * stride;
                output.extend(project_range(input, matrix, start..start + stride, width));
            }
        }
        if sent < self.workers.len() {
            output.extend(project_range(
                input,
                matrix,
                local + sent * stride..rows,
                width,
            ));
        }
        self.used_threads.set(threads);
        output
    }
}

fn project_range(
    input: &[f32],
    matrix: &Bf16Matrix,
    rows: std::ops::Range<usize>,
    width: usize,
) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if let Some(Some(packed)) = matrix.packed.get() {
        return packed.project(input, rows);
    }
    project_bf16(
        input,
        &matrix.elements()[rows.start * width..rows.end * width],
        width,
    )
}

fn project_bf16(input: &[f32], matrix: &[[u8; 2]], width: usize) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check guarantees AVX2 for this call.
        return unsafe { bf16_rows_avx2(input, matrix, width) };
    }
    debug_assert_eq!(input.len(), width);
    bf16_rows(input, matrix)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bf16_rows_avx2(input: &[f32], matrix: &[[u8; 2]], width: usize) -> Vec<f32> {
    use std::arch::x86_64::*;
    if input.len() == width {
        return bf16_rows(input, matrix);
    }
    let inputs = input.as_chunks::<8>().0.as_chunks::<PREFILL_ROWS>().0;
    let mut out = Vec::with_capacity(matrix.len() / width * PREFILL_ROWS);
    for block in matrix.chunks_exact(8 * width) {
        let mut tile = [[0.0; 8]; PREFILL_ROWS];
        for (i, row) in block.chunks_exact(width).enumerate() {
            let mut sums = [_mm256_setzero_ps(); PREFILL_ROWS];
            for (chunk, values) in row.as_chunks::<8>().0.iter().zip(inputs) {
                let bits = _mm256_cvtepu16_epi32(bytemuck::cast(*chunk));
                let weights = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(bits));
                for (sum, x) in sums.iter_mut().zip(values) {
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(bytemuck::cast(*x), weights));
                }
            }
            for (dst, sum) in tile.iter_mut().zip(sums) {
                let lanes: [f32; 8] = bytemuck::cast(sum);
                dst[i] = lanes.iter().sum();
            }
        }
        out.extend_from_slice(tile.as_flattened());
    }
    out
}

#[inline(always)]
fn bf16_rows(input: &[f32], matrix: &[[u8; 2]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(matrix.len() / input.len());
    for row in matrix.chunks_exact(input.len()) {
        out.push(dot_with(input, row, bf16_to_f32));
    }
    out
}

pub fn softmax_in_place(weights: &mut [f32]) {
    let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for weight in weights.iter_mut() {
        *weight = (*weight - max).exp();
    }
    let total: f32 = weights.iter().sum();
    for weight in weights.iter_mut() {
        *weight /= total;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn linear(row: &[f32], weight: &Tensor, bias: &Tensor) -> Result<Vec<f32>> {
    let [in_dim, out_dim] = weight.shape.as_slice() else {
        bail!("weight must have shape [in, out]");
    };
    let in_dim = usize::try_from(*in_dim).context("input size does not fit in usize")?;
    let out_dim = usize::try_from(*out_dim).context("output size does not fit in usize")?;
    if row.len() != in_dim {
        bail!("row has {} numbers, weight expects {in_dim}", row.len());
    }
    let bias_values = bias.values()?;
    if bias_values.len() != out_dim {
        bail!(
            "bias has {} numbers, weight produces {out_dim}",
            bias_values.len()
        );
    }
    let mut out = bias_values.to_vec();
    if let Some(matrix) = weight.bf16_matrix() {
        accumulate(row, matrix.elements(), &mut out, bf16_to_f32)?;
    } else {
        accumulate(row, weight.values()?, &mut out, |v| v)?;
    }
    Ok(out)
}

fn accumulate<T: Copy>(
    row: &[f32],
    weights: &[T],
    out: &mut [f32],
    decode: impl Fn(T) -> f32,
) -> Result<()> {
    if row.len().checked_mul(out.len()) != Some(weights.len()) {
        bail!("weight data does not match its shape");
    }
    if out.is_empty() {
        return Ok(());
    }
    for (&input, weights) in row.iter().zip(weights.chunks_exact(out.len())) {
        for (value, &w) in out.iter_mut().zip(weights) {
            *value += input * decode(w);
        }
    }
    Ok(())
}

pub fn linear_transposed(row: &[f32], weight: &Tensor, bias: Option<&Tensor>) -> Result<Vec<f32>> {
    let mut out = dot_rows(row, weight)?;
    if let Some(bias) = bias {
        let values = bias.values()?;
        if values.len() != out.len() {
            bail!(
                "bias has {} numbers, weight produces {}",
                values.len(),
                out.len()
            );
        }
        for (value, b) in out.iter_mut().zip(values) {
            *value += b;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::tensors::{test_bf16_matrix, test_tensor as tensor};

    #[test]
    fn packed_projections_match_expanded_weights_in_both_layouts() {
        for width in [1, 7, 8, 9, 17, 128] {
            let input: Vec<_> = (0..width).map(|i| (i as f32 - 4.0) / 7.0).collect();
            let bits = (0..3 * width).map(|i| (0x3e00 + i as u16) ^ ((i as u16 % 2) << 15));
            let expanded: Vec<_> = bits
                .clone()
                .map(|b| f32::from_bits(u32::from(b) << 16))
                .collect();
            let bias = tensor(vec![3], vec![1.0, -0.5, 0.125]);
            let weights = test_bf16_matrix(vec![3, width], bits.clone());
            let expected: Vec<_> = expanded
                .chunks_exact(input.len())
                .map(|r| dot(&input, r))
                .collect();
            let matrix = weights.bf16_matrix().unwrap().elements();
            assert_eq!(bf16_rows(&input, matrix), expected);
            assert_eq!(dot_rows(&input, &weights).unwrap(), expected);
            let biased: Vec<_> = expected
                .iter()
                .zip(bias.values().unwrap())
                .map(|(x, b)| x + b)
                .collect();
            assert_eq!(
                linear_transposed(&input, &weights, Some(&bias)).unwrap(),
                biased
            );
            let conv = test_bf16_matrix(vec![width, 3], bits);
            let reference = tensor(vec![width, 3], expanded);
            assert_eq!(
                linear(&input, &conv, &bias).unwrap(),
                linear(&input, &reference, &bias).unwrap()
            );
        }
    }

    #[test]
    fn projection_pool_splits_whole_tiles_and_falls_back_on_worker_loss() {
        let rows = 40;
        let input: Vec<_> = (0..24).map(|j| (j as f32 - 7.0) / 17.0).collect();
        let bits = (0..rows * 24).map(|i| 0x3800 + (i % 1024) as u16);
        let weights = test_bf16_matrix(vec![rows as u64, 24], bits);
        let matrix = weights.bf16_matrix().unwrap();
        let (jobs, _) = mpsc::channel();
        let (_, results) = mpsc::channel();
        let mut pool = ProjectionPool {
            workers: (0..2)
                .filter_map(|_| ProjectionWorker::start(false))
                .collect(),
            pack: false,
            used_packing: Cell::new(false),
            used_threads: Cell::new(1),
        };
        #[cfg(target_arch = "x86_64")]
        {
            pool.pack = crate::packed::supported();
        }
        let expected = bf16_rows(&input, matrix.elements());
        assert_eq!(pool.project(&input, matrix, rows, input.len()), expected);
        assert_eq!(pool.used_packing.get(), pool.pack);
        let active = pool.workers.len() + 1;
        assert_eq!(pool.used_threads.get(), active);
        pool.workers.push(ProjectionWorker { jobs, results });
        assert_eq!(pool.project(&input, matrix, rows, input.len()), expected);
        assert_eq!(pool.used_threads.get(), active);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prefill_tiles_match_individual_rows_with_and_without_packing() {
        let (width, rows) = (24, 40);
        let bits = (0..width * rows).map(|i| {
            if i == 17 {
                0x3f80
            } else {
                0x3900 + (i % 700) as u16
            }
        });
        let weights = test_bf16_matrix(vec![rows as u64, width as u64], bits);
        let avx2 = std::is_x86_feature_detected!("avx2");
        assert_eq!(supports_prefill_rows(&weights), avx2);
        if !avx2 {
            return;
        }
        let matrix = weights.bf16_matrix().unwrap();
        let inputs: Vec<Vec<f32>> = (0..PREFILL_ROWS)
            .map(|i| (0..width).map(|j| (i as f32 - j as f32) / 13.0).collect())
            .collect();
        let expected: Vec<_> = inputs
            .iter()
            .map(|x| bf16_rows(x, matrix.elements()))
            .collect();
        let interleave = |values: &[Vec<f32>]| {
            let mut output = Vec::new();
            for col in (0..values[0].len()).step_by(8) {
                for row in values {
                    output.extend_from_slice(&row[col..col + 8]);
                }
            }
            output
        };
        let input = interleave(&inputs);
        let expected = interleave(&expected);
        let mut pool = ProjectionPool {
            workers: vec![ProjectionWorker::start(false).unwrap()],
            pack: false,
            used_packing: Cell::new(false),
            used_threads: Cell::new(1),
        };
        assert_eq!(pool.project(&input, matrix, rows, width), expected);
        pool.pack = crate::packed::supported();
        let (jobs, _) = mpsc::channel();
        let (_, results) = mpsc::channel();
        pool.workers.push(ProjectionWorker { jobs, results });
        assert_eq!(pool.project(&input, matrix, rows, width), expected);
        assert_eq!(pool.used_packing.get(), pool.pack);
        assert_eq!(pool.used_threads.get(), 2);
    }

    #[test]
    fn large_bf16_projection_preserves_odd_row_order_across_calls() {
        let rows = 1025;
        let width = 1024;
        let weights = test_bf16_matrix(
            vec![rows, width],
            (0..rows).flat_map(|i| std::iter::repeat_n(0x3800 + i as u16, width as usize)),
        );
        for scale in [1.0, -2.0] {
            let mut input = vec![0.0; width as usize];
            input[0] = scale;
            let output = dot_rows(&input, &weights).unwrap();
            assert_eq!(output.len(), rows as usize);
            for (i, &v) in output.iter().enumerate() {
                assert_eq!(v, scale * f32::from_bits((0x3800 + i as u32) << 16));
            }
        }
    }

    fn softmax(scores: &[f32]) -> Vec<f32> {
        let mut weights = scores.to_vec();
        softmax_in_place(&mut weights);
        weights
    }

    #[test]
    fn dot_multiplies_and_sums() {
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
    }

    #[test]
    fn dot_handles_more_than_one_vector_lane() {
        let a: Vec<f32> = (0..17).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..17).map(|i| (17 - i) as f32).collect();
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - expected).abs() < 1e-3);
    }

    #[test]
    fn dot_rows_matches_row_dots() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(dot_rows(&[1.0, 0.5], &weight).unwrap(), vec![2.0, 5.0]);
        let error = dot_rows(&[1.0], &weight).unwrap_err().to_string();
        assert!(error.contains("weight expects 2"), "{error}");
        let error = dot_rows(&[1.0, 0.5], &tensor(vec![2, 2], vec![1.0]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("does not match its shape"), "{error}");
    }

    #[test]
    fn softmax_of_single_score_is_one() {
        assert_eq!(softmax(&[3.5]), vec![1.0]);
    }

    #[test]
    fn softmax_of_equal_scores_is_uniform() {
        assert_eq!(softmax(&[0.0, 0.0]), vec![0.5, 0.5]);
    }

    #[test]
    fn softmax_weights_follow_score_gaps() {
        let weights = softmax(&[2.0, 4.0]);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((weights[1] - 0.8808).abs() < 1e-3);
    }

    #[test]
    fn silu_matches_reference_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!(silu(-100.0).abs() < f32::MIN_POSITIVE);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-5);
        assert!((silu(-1.0) + 0.2689414).abs() < 1e-5);
        assert!((silu(2.0) - 1.7615942).abs() < 1e-5);
    }

    #[test]
    fn linear_multiplies_row_and_adds_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![10.0, 20.0]);
        assert_eq!(
            linear(&[1.0, 0.0], &weight, &bias).unwrap(),
            vec![11.0, 22.0]
        );
    }

    #[test]
    fn linear_rejects_mismatched_row() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        assert!(linear(&[1.0], &weight, &bias).is_err());
    }

    #[test]
    fn linear_rejects_mismatched_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![1], vec![0.0]);
        assert!(linear(&[1.0, 0.0], &weight, &bias).is_err());
    }

    #[test]
    fn linear_transposed_uses_rows_as_outputs() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            linear_transposed(&[1.0, 0.0], &weight, None).unwrap(),
            vec![1.0, 3.0]
        );
    }

    #[test]
    fn linear_transposed_adds_optional_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![10.0, 20.0]);
        assert_eq!(
            linear_transposed(&[1.0, 0.0], &weight, Some(&bias)).unwrap(),
            vec![11.0, 23.0]
        );
    }

    #[test]
    fn linear_transposed_rejects_mismatched_inputs() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert!(linear_transposed(&[1.0], &weight, None).is_err());
        let bias = tensor(vec![1], vec![0.0]);
        assert!(linear_transposed(&[1.0, 0.0], &weight, Some(&bias)).is_err());
    }
}
