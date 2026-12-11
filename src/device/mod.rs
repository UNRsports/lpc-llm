//! Phase 9 — compute backend selection and Vulkan QMatMul offload.

mod resolve;
mod tiled;
#[cfg(feature = "vulkan")]
pub mod vulkan;

pub use resolve::{
    detect_cuda, detect_vulkan, resolve_backend, ComputeBackendKind, ResolvedBackend,
};

#[cfg(feature = "vulkan")]
pub use vulkan::DeviceAct;

use std::sync::Arc;

use candle_core::quantized::QMatMul;
use candle_core::{Device, Tensor};

use crate::config::ComputeDevicePref;
use crate::error::Result;

#[cfg(feature = "vulkan")]
#[allow(dead_code)]
fn softmax_last_dim_cpu(rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    vulkan::softmax_last_dim_f32(rows, cols, x)
}

#[cfg(not(feature = "vulkan"))]
fn softmax_last_dim_cpu(rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), rows.saturating_mul(cols));
    let mut y = vec![0f32; x.len()];
    for r in 0..rows {
        let base = r * cols;
        let row = &x[base..base + cols];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0f32;
        for j in 0..cols {
            let e = (row[j] - m).exp();
            y[base + j] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for j in 0..cols {
            y[base + j] *= inv;
        }
    }
    y
}

/// Shared compute context for inference engines.
#[derive(Clone)]
pub struct ComputeContext {
    pub backend: ResolvedBackend,
    pub candle_device: Device,
    #[cfg(feature = "vulkan")]
    vulkan: Option<Arc<vulkan::VulkanContext>>,
}

impl ComputeContext {
    pub fn from_pref(pref: ComputeDevicePref) -> Result<Self> {
        let kind = ComputeBackendKind::from_pref(pref);
        let backend = resolve_backend(kind)?;
        Self::from_resolved(backend)
    }

    pub fn from_resolved(backend: ResolvedBackend) -> Result<Self> {
        let candle_device = match backend {
            ResolvedBackend::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    Device::new_cuda(0).map_err(|e| {
                        crate::error::AppError::msg(format!("CUDA device: {e}"))
                    })?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    eprintln!("warning: CUDA selected but build lacks `--features cuda`; using CPU");
                    Device::Cpu
                }
            }
            ResolvedBackend::Cpu | ResolvedBackend::Vulkan => Device::Cpu,
        };

        #[cfg(feature = "vulkan")]
        let vulkan = if matches!(backend, ResolvedBackend::Vulkan) {
            match vulkan::VulkanContext::new() {
                Ok(ctx) => {
                    if ctx.gpu_gemv_worthwhile() {
                        eprintln!(
                            "compute: Vulkan Q4_K/Q6_K ready — fused submits; \
                             MoE gate/up fused when VRAM-cached; Q8_0 fused downs {}",
                            if ctx.gpu_q8_0_fused_worthwhile() {
                                "enabled (≥4)"
                            } else {
                                "→ CPU"
                            }
                        );
                    } else {
                        eprintln!(
                            "compute: Vulkan opened but Q4_K uses Candle CPU on this GPU \
                             (faster); attention/norms stay on CPU either way"
                        );
                    }
                    Some(Arc::new(ctx))
                }
                Err(e) => {
                    eprintln!("warning: Vulkan init failed ({e}); QMatMul stays on CPU");
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            backend,
            candle_device,
            #[cfg(feature = "vulkan")]
            vulkan,
        })
    }

    pub fn label(&self) -> &'static str {
        match self.backend {
            ResolvedBackend::Cpu => "CPU",
            ResolvedBackend::Cuda => "CUDA",
            ResolvedBackend::Vulkan => "Vulkan",
        }
    }

    pub fn device(&self) -> &Device {
        &self.candle_device
    }

    /// Quantized matmul: Vulkan Q4_K GEMV when available; else Candle CPU.
    pub fn qmatmul(&self, w: &QMatMul, x: &Tensor) -> Result<Tensor> {
        let mut outs = self.qmatmul_multi(&[w], x)?;
        outs.pop()
            .ok_or_else(|| crate::error::AppError::msg("qmatmul returned no output"))
    }

    /// Independent GEMVs against the same activation (fused GPU submit or parallel CPU).
    pub fn qmatmul_multi(&self, ws: &[&QMatMul], x: &Tensor) -> Result<Vec<Tensor>> {
        if ws.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            if vk.should_try_gpu(x) {
                match vk.qmatmul_multi(ws, x) {
                    Ok(t) => return Ok(t),
                    Err(e) => {
                        let msg = e.to_string();
                        if !msg.starts_with("vulkan-skip:") {
                            eprintln!("warning: Vulkan QMatMul fell back to CPU ({e})");
                        }
                    }
                }
            }
        }
        // Multi-row inputs already spread each matmul over the rayon pool; extra
        // per-weight threads would only oversubscribe the cores.
        let rows = x.elem_count() / x.dims().last().copied().unwrap_or(1).max(1);
        if ws.len() >= 2 && rows < tiled::MIN_TILED_ROWS {
            return parallel_qmatmul(ws, x);
        }
        let mut out = Vec::with_capacity(ws.len());
        for w in ws {
            out.push(tiled::qmatmul_cpu(w, x)?);
        }
        Ok(out)
    }

    /// Independent GEMVs with **per-op** activations (fused GPU submit; MoE downs).
    pub fn qmatmul_multi_xs(&self, pairs: &[(&QMatMul, &Tensor)]) -> Result<Vec<Tensor>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            if vk.should_try_gpu(pairs[0].1) {
                match vk.qmatmul_multi_xs(pairs) {
                    Ok(t) => return Ok(t),
                    Err(e) => {
                        let msg = e.to_string();
                        if !msg.starts_with("vulkan-skip:") {
                            eprintln!("warning: Vulkan QMatMul(xs) fell back to CPU ({e})");
                        }
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(pairs.len());
        for &(w, x) in pairs {
            out.push(tiled::qmatmul_cpu(w, x)?);
        }
        Ok(out)
    }

    /// Shared-activation fused GEMVs via [`DeviceAct`] (one upload; D2H after submit).
    #[cfg(feature = "vulkan")]
    pub fn qmatmul_multi_act(
        &self,
        ws: &[&QMatMul],
        act: &DeviceAct,
    ) -> Result<Vec<Tensor>> {
        if ws.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(ref vk) = self.vulkan {
            match vk.qmatmul_multi_act(ws, act) {
                Ok(acts) => {
                    let mut outs = Vec::with_capacity(acts.len());
                    for a in acts {
                        outs.push(a.to_tensor()?);
                    }
                    return Ok(outs);
                }
                Err(e) => {
                    let msg = e.to_string();
                    if !msg.starts_with("vulkan-skip:") {
                        eprintln!("warning: Vulkan QMatMul(act) fell back to CPU ({e})");
                    }
                }
            }
        }
        let x = act.to_tensor()?;
        self.qmatmul_multi(ws, &x)
    }

    /// Fused GEMVs with CPU work overlapped while the GPU submit is in flight.
    #[allow(dead_code)] // Phase 14 MoE / layer overlap
    pub fn qmatmul_multi_overlap<R, F>(
        &self,
        ws: &[&QMatMul],
        x: &Tensor,
        between: F,
    ) -> Result<(Vec<Tensor>, R)>
    where
        F: FnOnce() -> Result<R>,
    {
        if ws.is_empty() {
            let r = between()?;
            return Ok((Vec::new(), r));
        }
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            if vk.should_try_gpu(x) {
                match vk.qmatmul_multi_overlap(ws, x, between) {
                    Ok(pair) => return Ok(pair),
                    Err(e) => {
                        let msg = e.to_string();
                        if !msg.starts_with("vulkan-skip:") {
                            eprintln!(
                                "warning: Vulkan QMatMul(overlap) fell back unavailable ({e})"
                            );
                        }
                        // `between` was consumed only if GPU path ran past submit; on
                        // early skip it was dropped — fall through cannot recover it.
                        return Err(e);
                    }
                }
            }
        }
        // No Vulkan (or GPU disabled): between then CPU matmul.
        let r = between()?;
        let mats = self.qmatmul_multi(ws, x)?;
        Ok((mats, r))
    }

    /// Softmax over last dim: GPU when Vulkan available and the tensor is large
    /// enough to amortize H2D/D2H; else CPU reference (Candle-equivalent f32).
    /// Kept for fused attention graphs; decode Softmax currently uses Candle.
    #[allow(dead_code)]
    pub fn softmax_last_dim(&self, rows: u32, cols: u32, x: &[f32]) -> Result<Vec<f32>> {
        let expect = (rows as usize).saturating_mul(cols as usize);
        if x.len() != expect {
            return Err(crate::error::AppError::msg(format!(
                "softmax_last_dim: x len {} != rows*cols={expect}",
                x.len()
            )));
        }
        // Fence-bound for small Softmax (decode early KV); keep CPU.
        const MIN_SOFTMAX_ELEMS: usize = 2048;
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            if vk.gpu_gemv_worthwhile() && expect >= MIN_SOFTMAX_ELEMS {
                match vk.softmax_last_dim_gpu(rows, cols, x) {
                    Ok(y) => return Ok(y),
                    Err(e) => {
                        eprintln!("warning: Vulkan Softmax fell back to CPU ({e})");
                    }
                }
            }
        }
        Ok(softmax_last_dim_cpu(rows as usize, cols as usize, x))
    }

    /// True when ≥4 fused Q8_0 downs may use GPU on this device.
    #[allow(dead_code)]
    pub fn gpu_q8_0_fused_worthwhile(&self) -> bool {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            return vk.gpu_q8_0_fused_worthwhile();
        }
        false
    }

    #[allow(dead_code)]
    pub fn would_use_gpu(&self, x: &Tensor) -> bool {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            return vk.should_try_gpu(x);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = x;
        false
    }

    /// True if this weight is already in VRAM (decode can hit GPU without upload).
    pub fn weight_cached(&self, w: &QMatMul) -> bool {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            return vk.weight_cached(w);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = w;
        false
    }

    #[cfg(feature = "vulkan")]
    pub fn vulkan_stats(&self) -> Option<(u64, u64)> {
        self.vulkan.as_ref().map(|vk| vk.stats())
    }

    #[cfg(not(feature = "vulkan"))]
    pub fn vulkan_stats(&self) -> Option<(u64, u64)> {
        let _ = self;
        None
    }

    /// Best-effort: pin a Q4_K / Q6_K weight in VRAM so GEMV can use the GPU.
    /// Hot layers use pin=true (never LRU-evicted); experts use pin=false.
    pub fn warm_quant(&self, w: &QMatMul, pin: bool) {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            if let Err(e) = vk.warm_quant(w, pin) {
                let msg = e.to_string();
                if !msg.starts_with("vulkan-skip:") {
                    eprintln!("warning: Vulkan warm_quant failed ({e})");
                }
            }
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = w;
            let _ = pin;
        }
    }

    /// Warm + pin (hot attn / shared / router).
    pub fn warm_q4k(&self, w: &QMatMul) {
        self.warm_quant(w, true);
    }

    /// True when cached GPU weight copies live in host RAM (Vulkan buffers here are
    /// HOST_VISIBLE), i.e. they must be counted against the inference RAM budget.
    /// False when the startup microbench routed all quant GEMVs to the CPU anyway.
    pub fn gpu_weights_in_host_ram(&self) -> bool {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            return vk.gpu_gemv_worthwhile() || vk.gpu_q8_0_fused_worthwhile();
        }
        false
    }

    /// Cap bytes of cached GPU weight copies (no-op without Vulkan).
    pub fn set_gpu_weight_budget(&self, bytes: u64) {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            vk.set_weight_budget_bytes(bytes);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = bytes;
    }

    /// Bytes currently held by cached GPU weight copies.
    pub fn gpu_weight_bytes(&self) -> u64 {
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan {
            return vk.weight_bytes_used();
        }
        0
    }
}

fn parallel_qmatmul(ws: &[&QMatMul], x: &Tensor) -> Result<Vec<Tensor>> {
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(ws.len());
        for w in ws {
            let w: &QMatMul = *w;
            joins.push(scope.spawn(move || -> Result<Tensor> { tiled::qmatmul_cpu(w, x) }));
        }
        let mut out = Vec::with_capacity(joins.len());
        for join in joins {
            let piece = join
                .join()
                .map_err(|_| crate::error::AppError::msg("qmatmul worker panicked"))?;
            out.push(piece?);
        }
        Ok(out)
    })
}
