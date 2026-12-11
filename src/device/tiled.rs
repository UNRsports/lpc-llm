//! Cache-tiled CPU quantized matmul for multi-row activations (prefill / verify).
//!
//! Candle's CPU `QMatMul` walks activation rows in the outer loop, so every row
//! streams the whole weight matrix from DRAM again (≈ m × weight bytes). Here the
//! weight is split into blocks of [`TILE_OUT_ROWS`] output rows small enough for
//! L2; each block runs Candle's own kernel over *all* activation rows while it
//! stays cache-resident, and blocks are spread across the rayon pool.

use candle_core::quantized::{ggml_file, GgmlDType, QMatMul};
use candle_core::{Device, Module, Tensor};
use rayon::prelude::*;

use crate::error::{AppError, Result};

/// Activation rows below this use Candle directly (decode GEMV gains nothing).
pub const MIN_TILED_ROWS: usize = 4;
/// From this many rows a dequantized f32 GEMM beats the quantized dot kernel
/// (measured on Zen 2: 466 rows × 4096×2816 Q4_K — 54 ms tiled vs ≈40 ms GEMM).
const GEMM_MIN_ROWS: usize = 64;
/// Output rows dequantized per GEMM group (512 × 2816 f32 ≈ 5.5 MiB).
const GEMM_GROUP_ROWS: usize = 512;
/// Output rows per weight block: 128 × 2816 cols of Q4_K ≈ 200 KiB (fits a 512 KiB L2).
const TILE_OUT_ROWS: usize = 128;

/// `Some(x · wᵀ)` computed tile by tile, or `None` when the fast path does not apply
/// (non-CPU tensors, dense weights, too few rows, unexpected shapes).
pub fn tiled_qmatmul(w: &QMatMul, x: &Tensor) -> Result<Option<Tensor>> {
    let QMatMul::QTensor(qt) = w else {
        return Ok(None);
    };
    if !matches!(x.device(), Device::Cpu) {
        return Ok(None);
    }
    let dtype = qt.dtype();
    if matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16) {
        return Ok(None);
    }
    let (n_out, k) = match qt.shape().dims() {
        [n, k] => (*n, *k),
        _ => return Ok(None),
    };
    let x_dims = x.dims().to_vec();
    let Some((&k_x, lead)) = x_dims.split_last() else {
        return Ok(None);
    };
    if k_x != k {
        return Ok(None);
    }
    let m: usize = lead.iter().product();
    if m < MIN_TILED_ROWS || n_out <= TILE_OUT_ROWS {
        return Ok(None);
    }
    let block = dtype.block_size();
    if block == 0 || k % block != 0 {
        return Ok(None);
    }
    let row_bytes = (k / block) * dtype.type_size();

    let data = qt
        .data()
        .map_err(|e| AppError::msg(format!("QTensor data: {e}")))?;
    let expected = n_out
        .checked_mul(row_bytes)
        .ok_or_else(|| AppError::msg("tiled_qmatmul: weight size overflow"))?;
    if data.len() != expected {
        return Ok(None);
    }

    let x2d = x.reshape((m, k))?.contiguous()?;
    let n_tiles = n_out.div_ceil(TILE_OUT_ROWS);
    let mut out_dims = lead.to_vec();
    out_dims.push(n_out);

    if m >= GEMM_MIN_ROWS {
        // Many rows: per group of output rows, dequantize to f32 and run the f32 GEMM
        // (gemm crate). Groups stay a few MiB so the allocator reuses memory instead
        // of page-faulting a fresh full-size f32 copy of the weight on every call.
        let n_groups = n_out.div_ceil(GEMM_GROUP_ROWS);
        let groups: Vec<Result<Tensor>> = (0..n_groups)
            .into_par_iter()
            .map(|g| -> Result<Tensor> {
                let r0 = g * GEMM_GROUP_ROWS;
                let r1 = (r0 + GEMM_GROUP_ROWS).min(n_out);
                let bytes = &data[r0 * row_bytes..r1 * row_bytes];
                let q = ggml_file::qtensor_from_ggml(dtype, bytes, vec![r1 - r0, k], &Device::Cpu)?;
                let w_f32 = q.dequantize(&Device::Cpu)?;
                Ok(x2d.matmul(&w_f32.t()?)?)
            })
            .collect();
        let mut parts = Vec::with_capacity(groups.len());
        for g in groups {
            parts.push(g?);
        }
        let y = Tensor::cat(&parts, 1)?;
        return Ok(Some(y.reshape(out_dims)?));
    }

    let pieces: Vec<Result<Tensor>> = (0..n_tiles)
        .into_par_iter()
        .map(|tile| -> Result<Tensor> {
            let r0 = tile * TILE_OUT_ROWS;
            let r1 = (r0 + TILE_OUT_ROWS).min(n_out);
            let bytes = &data[r0 * row_bytes..r1 * row_bytes];
            let q = ggml_file::qtensor_from_ggml(dtype, bytes, vec![r1 - r0, k], &Device::Cpu)?;
            let mm = QMatMul::from_qtensor(q)?;
            Ok(mm.forward(&x2d)?)
        })
        .collect();
    let mut outs = Vec::with_capacity(pieces.len());
    for piece in pieces {
        outs.push(piece?);
    }
    let y = Tensor::cat(&outs, 1)?;
    Ok(Some(y.reshape(out_dims)?))
}

/// [`tiled_qmatmul`] with a plain Candle fallback.
pub fn qmatmul_cpu(w: &QMatMul, x: &Tensor) -> Result<Tensor> {
    match tiled_qmatmul(w, x)? {
        Some(y) => Ok(y),
        None => Ok(w.forward(x)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QTensor;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        let d = (a - b).unwrap().abs().unwrap().flatten_all().unwrap();
        d.max(0).unwrap().to_scalar::<f32>().unwrap()
    }

    #[test]
    fn tiled_matches_candle_for_q4k_and_q8_0() {
        let dev = Device::Cpu;
        for (dtype, n, k, m) in [
            (GgmlDType::Q4K, 300, 512, 7),
            (GgmlDType::Q8_0, 257, 256, 5),
            (GgmlDType::Q6K, 129, 256, 4),
        ] {
            let w = Tensor::randn(0f32, 1.0, (n, k), &dev).unwrap();
            let qt = QTensor::quantize(&w, dtype).unwrap();
            let mm = QMatMul::from_qtensor(qt).unwrap();
            let x = Tensor::randn(0f32, 1.0, (1, m, k), &dev).unwrap();
            let want = mm.forward(&x).unwrap();
            let got = tiled_qmatmul(&mm, &x).unwrap().expect("tiled path taken");
            assert_eq!(got.dims(), want.dims());
            assert_eq!(max_abs_diff(&got, &want), 0.0, "{dtype:?}");
        }
    }

    /// `cargo test --release bench_prefill_shapes -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_prefill_shapes() {
        let dev = Device::Cpu;
        for (label, n, k, m) in [
            ("attn q  ", 4096, 2816, 466),
            ("attn o  ", 2816, 4096, 466),
            ("attn k  ", 2048, 2816, 466),
            ("expert  ", 704, 2816, 29),
        ] {
            let w = Tensor::randn(0f32, 1.0, (n, k), &dev).unwrap();
            let qt = QTensor::quantize(&w, GgmlDType::Q4K).unwrap();
            let mm = QMatMul::from_qtensor(qt).unwrap();
            let x = Tensor::randn(0f32, 1.0, (m, k), &dev).unwrap();
            let reps = 5;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let _ = mm.forward(&x).unwrap();
            }
            let candle = t.elapsed().as_secs_f64() / reps as f64;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let _ = tiled_qmatmul(&mm, &x).unwrap();
            }
            let tiled = t.elapsed().as_secs_f64() / reps as f64;
            let QMatMul::QTensor(q) = &mm else { unreachable!() };
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let wf = q.dequantize(&dev).unwrap();
                let _ = x.matmul(&wf.t().unwrap()).unwrap();
            }
            let deq = t.elapsed().as_secs_f64() / reps as f64;
            let t = std::time::Instant::now();
            let wf = q.dequantize(&dev).unwrap();
            for _ in 0..reps {
                let _ = x.matmul(&wf.t().unwrap()).unwrap();
            }
            let gemm_only = t.elapsed().as_secs_f64() / reps as f64;
            let gflop = 2.0 * (n * k * m) as f64 / 1e9;
            eprintln!(
                "{label} m={m:3}: candle {:.1}ms ({:.0} GF/s)  tiled {:.1}ms  dequant+gemm {:.1}ms  gemm-only {:.1}ms ({:.0} GF/s)",
                candle * 1e3,
                gflop / candle,
                tiled * 1e3,
                deq * 1e3,
                gemm_only * 1e3,
                gflop / gemm_only
            );
        }
    }

    #[test]
    fn gemm_path_matches_dequantized_reference() {
        let dev = Device::Cpu;
        let (n, k, m) = (300, 512, GEMM_MIN_ROWS + 3);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev).unwrap();
        let qt = QTensor::quantize(&w, GgmlDType::Q4K).unwrap();
        let reference_w = qt.dequantize(&dev).unwrap();
        let mm = QMatMul::from_qtensor(qt).unwrap();
        let x = Tensor::randn(0f32, 1.0, (1, m, k), &dev).unwrap();
        let want = x
            .reshape((m, k))
            .unwrap()
            .matmul(&reference_w.t().unwrap())
            .unwrap()
            .reshape((1, m, n))
            .unwrap();
        let got = tiled_qmatmul(&mm, &x).unwrap().expect("gemm path taken");
        assert_eq!(got.dims(), want.dims());
        assert!(max_abs_diff(&got, &want) < 1e-3);
    }

    #[test]
    #[ignore]
    fn bench_dequant_pieces() {
        let dev = Device::Cpu;
        let (n, k) = (4096usize, 2816usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev).unwrap();
        let qt = QTensor::quantize(&w, GgmlDType::Q4K).unwrap();
        let dtype = qt.dtype();
        let row_bytes = (k / dtype.block_size()) * dtype.type_size();
        let t = std::time::Instant::now();
        let data = qt.data().unwrap();
        eprintln!("data(): {:.1}ms", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let _full = qt.dequantize(&dev).unwrap();
        eprintln!("dequantize full (1 thread): {:.1}ms", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let parts: Vec<Tensor> = (0..n / TILE_OUT_ROWS)
            .into_par_iter()
            .map(|tile| {
                let r0 = tile * TILE_OUT_ROWS;
                let bytes = &data[r0 * row_bytes..(r0 + TILE_OUT_ROWS) * row_bytes];
                let q = ggml_file::qtensor_from_ggml(dtype, bytes, vec![TILE_OUT_ROWS, k], &dev)
                    .unwrap();
                q.dequantize(&dev).unwrap()
            })
            .collect();
        eprintln!("parallel tile dequant: {:.1}ms", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let _w = Tensor::cat(&parts, 0).unwrap();
        eprintln!("cat: {:.1}ms", t.elapsed().as_secs_f64() * 1e3);
        eprintln!("rayon threads: {}", rayon::current_num_threads());
    }

    #[test]
    fn small_inputs_fall_back() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (300, 256), &dev).unwrap();
        let mm = QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q4K).unwrap()).unwrap();
        let x = Tensor::randn(0f32, 1.0, (1, 1, 256), &dev).unwrap();
        assert!(tiled_qmatmul(&mm, &x).unwrap().is_none());
    }
}
