use std::arch::x86_64::*;
use std::ops::Range;

use crate::math::PREFILL_ROWS;

// Each 8x8 tile keeps all 64 low bytes. If every high byte fits the
// dictionary, two indices share a byte. Otherwise store all 64 high bytes.
const BASE: u8 = 55;

const fn dictionary() -> [u32; 16] {
    let mut table = [0; 16];
    let mut i = 0;
    while i < 16 {
        let sign = (i as u8 & 8) << 4;
        table[i] = ((sign | (BASE + (i as u8 & 7))) as u32) << 24;
        i += 1;
    }
    table
}

pub fn supported() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq")
}

pub struct Packed {
    width: usize,
    data: Vec<u8>,
    offsets: Vec<usize>,
    compact: Vec<bool>,
}

impl Packed {
    pub fn new(input: &[[u8; 2]], width: usize) -> Option<Self> {
        if width == 0
            || !width.is_multiple_of(8)
            || !input.len().is_multiple_of(width.checked_mul(8)?)
        {
            return None;
        }
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        let mut compact = Vec::new();
        data.try_reserve_exact(input.len().checked_mul(2)?).ok()?;
        offsets.try_reserve_exact(input.len() / (width * 8)).ok()?;
        compact.try_reserve_exact(input.len() / 64).ok()?;
        for rows in input.chunks_exact(8 * width) {
            offsets.push(data.len());
            for col in (0..width).step_by(8) {
                let mut low = [0; 64];
                let mut high = [0; 64];
                for (i, row) in rows.chunks_exact(width).enumerate() {
                    for (j, &[lo, hi]) in row[col..col + 8].iter().enumerate() {
                        low[8 * i + j] = lo;
                        high[8 * i + j] = hi;
                    }
                }
                data.extend_from_slice(&low);
                let fits = high.iter().all(|v| (BASE..BASE + 8).contains(&(v & 127)));
                compact.push(fits);
                if fits {
                    let mut codes = [0; 32];
                    for i in 0..32 {
                        let a = high[i] - BASE;
                        let b = high[i + 32] - BASE;
                        codes[i] = (a & 7) | ((a >> 7) << 3) | ((b & 7) << 4) | (b & 128);
                    }
                    data.extend_from_slice(&codes);
                } else {
                    data.extend_from_slice(&high);
                }
            }
        }
        Some(Self {
            width,
            data,
            offsets,
            compact,
        })
    }

    pub fn project(&self, x: &[f32], rows: Range<usize>) -> Vec<f32> {
        assert!(rows.start.is_multiple_of(8) && rows.end.is_multiple_of(8));
        assert!(supported());
        // SAFETY: runtime detection covers both required CPU features.
        if x.len() == self.width {
            unsafe { self.project_avx512::<1>(x, rows) }
        } else {
            assert_eq!(x.len(), self.width * PREFILL_ROWS);
            unsafe { self.project_avx512::<PREFILL_ROWS>(x, rows) }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    fn project_avx512<const N: usize>(&self, x: &[f32], rows: Range<usize>) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows.len() * N);
        let inputs = x.as_chunks::<8>().0.as_chunks::<N>().0;
        let blocks = &self.offsets[rows.start / 8..rows.end / 8];
        let tiles = self.width / 8;
        let flags = self.compact[rows.start / 8 * tiles..].chunks_exact(tiles);
        // SAFETY: the table holds exactly 16 words. Tile and input loads below
        // use fixed-size arrays, so none require padding or aligned addresses.
        let lut = unsafe { _mm512_loadu_si512(dictionary().as_ptr().cast()) };
        for (&offset, flags) in blocks.iter().zip(flags) {
            let mut data = &self.data[offset..];
            let mut sums = [[_mm512_setzero_ps(); 4]; N];
            for (chunks, &compact) in inputs.iter().zip(flags) {
                let input = chunks.map(|chunk| unsafe {
                    _mm512_broadcast_f32x8(_mm256_loadu_ps(chunk.as_ptr()))
                });
                let (low, rest) = data.split_at(64);
                let mut high = [_mm512_setzero_si512(); 4];
                if compact {
                    let (codes, next) = rest.split_at(32);
                    data = next;
                    for (i, group) in codes.as_chunks::<16>().0.iter().enumerate() {
                        let idx = widen(group);
                        high[i] = _mm512_permutexvar_epi32(idx, lut);
                        high[i + 2] = _mm512_permutexvar_epi32(_mm512_srli_epi32::<4>(idx), lut);
                    }
                } else {
                    let (raw, next) = rest.split_at(64);
                    data = next;
                    for (dst, group) in high.iter_mut().zip(raw.as_chunks::<16>().0) {
                        *dst = _mm512_slli_epi32::<24>(widen(group));
                    }
                }
                for (i, group) in low.as_chunks::<16>().0.iter().enumerate() {
                    let bits = _mm512_or_si512(high[i], _mm512_slli_epi32::<16>(widen(group)));
                    let weight = _mm512_castsi512_ps(bits);
                    for (sum, x) in sums.iter_mut().zip(input) {
                        sum[i] = _mm512_add_ps(sum[i], _mm512_mul_ps(x, weight));
                    }
                }
            }
            // Each register holds two independent rows in the original eight-lane order.
            for sum in sums.into_iter().flatten() {
                let mut pair = [0.0; 16];
                unsafe { _mm512_storeu_ps(pair.as_mut_ptr(), sum) };
                out.push(pair[..8].iter().sum());
                out.push(pair[8..].iter().sum());
            }
        }
        out
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
fn widen(bytes: &[u8; 16]) -> __m512i {
    // SAFETY: the unaligned load reads precisely the supplied 16 bytes.
    unsafe { _mm512_cvtepu8_epi32(_mm_loadu_si128(bytes.as_ptr().cast())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_and_raw_tiles_keep_every_bit() {
        let high = [
            55, 56, 57, 58, 59, 60, 61, 62, 183, 184, 185, 186, 187, 188, 189, 190,
        ];
        let mut values: Vec<_> = (0..256)
            .map(|i| [i as u8, high[(i * 3 + i / 16) % 16]])
            .collect();
        values[8] = [1, 0];
        values[9] = [0xc1, 0x7f];
        values[128] = [0, 0x80];
        values[129] = [0, 0xff];
        let p = Packed::new(&values, 16).unwrap();
        assert_eq!(p.compact, [true, false, false, true]);
        assert_eq!(p.offsets, [0, 224]);
        for (i, &[low, hi]) in values.iter().enumerate() {
            let tile = i / 128 * 2 + i % 16 / 8;
            let start = [0, 96, 224, 352][tile];
            let j = i / 16 % 8 * 8 + i % 8;
            assert_eq!(p.data[start + j], low);
            if p.compact[tile] {
                let pair = p.data[start + 64 + j % 32];
                let code = if j < 32 { pair & 15 } else { pair >> 4 };
                assert_eq!(dictionary()[code as usize] >> 24, u32::from(hi));
            } else {
                assert_eq!(p.data[start + 64 + j], hi);
            }
        }
    }

    #[test]
    fn rejects_partial_tiles() {
        for (len, width) in [(0, 0), (64, 4), (63, 8), (72, 8), (128, 24)] {
            assert!(Packed::new(&vec![[0, 0]; len], width).is_none());
        }
    }

    #[test]
    fn mixed_tiles_match_scalar_rows_and_subranges() {
        if !supported() {
            return;
        }
        let x: Vec<_> = (0..40).map(|i| (i as f32 - 21.0) / 11.0).collect();
        let mut input: Vec<_> = (0..24 * 40)
            .map(|i| {
                [
                    (i * 17) as u8,
                    55 + (i % 8) as u8 + (i % 3 == 0) as u8 * 128,
                ]
            })
            .collect();
        input[15] = [13, 63];
        input[567] = [2, 0];
        let packed = Packed::new(&input, x.len()).unwrap();
        let reference: Vec<_> = input
            .chunks_exact(x.len())
            .map(|r| {
                let weights: Vec<_> = r.iter().copied().map(crate::tensors::bf16_to_f32).collect();
                crate::math::dot(&x, &weights).to_bits()
            })
            .collect();
        for range in [0..24, 0..8, 8..24, 16..24] {
            let actual: Vec<_> = packed
                .project(&x, range.clone())
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(actual, reference[range]);
        }
    }
}
