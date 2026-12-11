//! Hybrid streaming inference tuned for 16 GiB hosts:
//! 1. Pack GGUF layers into a dense sidecar → one DMA / layer
//! 2. Keep the first N layers resident (hot ratio)
//! 3. Double-buffer the rest via io_uring while computing
//! 4. Track I/O vs compute to keep overlap healthy

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;

use candle_core::quantized::{ggml_file, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{ops, Embedding};
use tokenizers::Tokenizer;

use crate::adapter::{AdapterSet, LayerLora, LoraDelta};
use crate::device::ComputeContext;
use crate::error::{AppError, Result};
use crate::io::gguf_map::{qtensor_from_loc, GgufLayerMap, LayerDmaPlan, TensorLoc};
use crate::io::moe::{ExpertDmaPlan, MoeInfo};
use crate::io::nvme::AsyncNvmeReader;
use crate::io::pack::{ensure_experts_packed, ensure_packed, PackedExperts};
use crate::io::prefetch::{try_raise_memlock_limit, PrefetchBufferManager, PrefetchRing};
use crate::progress;
use crate::spec::{ngram_draft, Sampler, SpecController, Verdict, DRAFT_LEN_MAX};

const MAX_SEQ_LEN: usize = 4096;
/// Extra K/V positions kept beyond the sliding window so speculative rollbacks and
/// small cross-turn retokenization differences can truncate without recompute.
const SLIDING_KV_SLACK: usize = 128;
const _: () = assert!(SLIDING_KV_SLACK > DRAFT_LEN_MAX + 1);
/// Bound on cached attention masks (prefill masks are large and rarely reused).
const MASK_CACHE_MAX: usize = 64;
/// Share of the RAM budget given to Vulkan weight copies (1/N).
const GPU_WEIGHT_BUDGET_DIVISOR: usize = 3;

/// Architectures whose tensors / attention the hybrid path implements faithfully.
/// (qwen2 needs QKV biases and phi3 uses fused QKV — those stay on the eager path.)
pub fn supports_architecture(arch: &str) -> bool {
    matches!(
        arch.to_ascii_lowercase().as_str(),
        "llama" | "mistral" | "mixtral" | "gemma" | "gemma2" | "gemma3" | "gemma4"
    )
}

/// Tunables for hybrid memory / SSD balance.
#[derive(Debug, Clone)]
pub struct HybridConfig {
    /// Soft RAM budget for weights (hot layers + 2 prefetch slots), MiB.
    pub ram_budget_mib: usize,
    /// Force hot layer count; `None` = derive from budget.
    pub hot_layers: Option<usize>,
    /// Retained for config compatibility; REPL generation uses `--max-tokens`.
    #[allow(dead_code)]
    pub first_burst_tokens: usize,
    /// Extra resident bytes reserved for a bound LoRA adapter (deducted from hot budget).
    pub adapter_resident_bytes: usize,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            ram_budget_mib: 4096,
            hot_layers: None,
            first_burst_tokens: 0,
            adapter_resident_bytes: 0,
        }
    }
}

struct Mlp {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
    /// Gemma2 GGUF uses GeLU; llama-family uses SiLU.
    use_gelu: bool,
}

impl Mlp {
    fn forward(
        &self,
        compute: &ComputeContext,
        xs: &Tensor,
        lora: Option<&LayerLora>,
    ) -> Result<Tensor> {
        let pair = compute.qmatmul_multi(&[&self.gate, &self.up], xs)?;
        let mut gate = pair[0].clone();
        let mut rhs = pair[1].clone();
        if let Some(d) = lora.and_then(|l| l.gate.as_ref()) {
            gate = (gate + d.forward(xs)?)?;
        }
        if let Some(d) = lora.and_then(|l| l.up.as_ref()) {
            rhs = (rhs + d.forward(xs)?)?;
        }
        let lhs = if self.use_gelu {
            gate.gelu()?
        } else {
            candle_nn::ops::silu(&gate)?
        };
        let mid = (lhs * rhs)?;
        qmm(compute, &self.down, lora.and_then(|l| l.down.as_ref()), &mid)
    }

    fn warm_q4k(&self, compute: &ComputeContext) {
        // Skip redundant uploads when already VRAM-resident (Phase 14.4).
        if !compute.weight_cached(&self.gate) {
            compute.warm_quant(&self.gate, true);
        }
        if !compute.weight_cached(&self.up) {
            compute.warm_quant(&self.up, true);
        }
        if !compute.weight_cached(&self.down) {
            compute.warm_quant(&self.down, true);
        }
    }

    /// Upload expert weights to VRAM without pinning (LRU-evictable).
    /// Skips when gate/up/down are already VRAM-resident (avoids redundant uploads).
    fn warm_expert_gpu(&self, compute: &ComputeContext) {
        if compute.weight_cached(&self.gate)
            && compute.weight_cached(&self.up)
            && compute.weight_cached(&self.down)
        {
            return;
        }
        compute.warm_quant(&self.gate, false);
        compute.warm_quant(&self.up, false);
        compute.warm_quant(&self.down, false);
    }

    fn clone_handles(&self) -> Self {
        Self {
            gate: self.gate.clone(),
            up: self.up.clone(),
            down: self.down.clone(),
            use_gelu: self.use_gelu,
        }
    }
}

/// Minimum spacing of host-memory pressure checks during inference.
const MEM_CHECK_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);

/// Tokens per forward from which expert NVMe reads are overlapped with compute.
const PIPELINE_MIN_TOKENS: usize = 2;

/// After giving RAM back, pause growth and stall-driven sheds this long (the
/// kernel's stall average spans 10 s).
const SHED_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(10);

/// Expert-cache capacity added per calm governor check (≈130 MiB of Q4 experts).
const CACHE_GROW_STEP: usize = 32;

/// Memory-governor activity counters (reset after each bench report).
#[derive(Debug, Default, Clone, Copy)]
struct GovernorStats {
    grow_steps: usize,
    shed_events: usize,
    layers_repinned: usize,
    layers_unpinned: usize,
}

/// Wall-time breakdown of one prefill forward (seconds).
#[derive(Debug, Default, Clone, Copy)]
struct PrefillProfile {
    attn: f64,
    /// Q/K/V/O projections (subset of `attn`).
    attn_proj: f64,
    router_shared: f64,
    expert_load: f64,
    expert_compute: f64,
    combine: f64,
}

/// RAM LRU of materialized MoE experts — avoids re-reading `experts.pack` every token.
struct ExpertLru {
    map: HashMap<(usize, usize), Mlp>,
    order: VecDeque<(usize, usize)>,
    capacity: usize,
    hits: u64,
    misses: u64,
    /// The "growth paused by memory pressure" notice was already printed.
    low_mem_warned: bool,
}

impl ExpertLru {
    fn new(capacity: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
            hits: 0,
            misses: 0,
            low_mem_warned: false,
        }
    }

    fn contains(&self, key: (usize, usize)) -> bool {
        self.map.contains_key(&key)
    }

    fn snapshot(&self) -> (usize, usize, u64, u64) {
        (self.map.len(), self.capacity, self.hits, self.misses)
    }

    /// True when the next insert adds memory instead of evicting.
    fn will_grow(&self) -> bool {
        self.map.len() < self.capacity
    }

    fn reset_counters(&mut self) {
        self.hits = 0;
        self.misses = 0;
    }

    fn get(&mut self, key: (usize, usize)) -> Option<Mlp> {
        if !self.map.contains_key(&key) {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        self.hits = self.hits.saturating_add(1);
        if let Some(pos) = self.order.iter().position(|k| *k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        self.map.get(&key).map(|m| m.clone_handles())
    }

    /// Allow `step` more entries, never beyond `max`.
    fn raise_capacity(&mut self, step: usize, max: usize) {
        self.capacity = self.capacity.saturating_add(step).min(max.max(1));
    }

    /// Stop growing at the current fill (inserts evict from here on).
    fn cap_at_current(&mut self) {
        self.capacity = self.map.len().max(1);
    }

    /// Drop up to `count` least-recently-used experts; returns how many were dropped.
    fn evict_oldest(&mut self, count: usize) -> usize {
        let mut dropped = 0usize;
        while dropped < count {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if self.map.remove(&old).is_some() {
                dropped += 1;
            }
        }
        dropped
    }

    fn insert(&mut self, key: (usize, usize), mlp: Mlp) {
        if self.map.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| *k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            self.map.insert(key, mlp);
            return;
        }
        while self.map.len() >= self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.map.insert(key, mlp);
    }
}

fn qmm(
    compute: &ComputeContext,
    w: &QMatMul,
    lora: Option<&LoraDelta>,
    x: &Tensor,
) -> Result<Tensor> {
    let y = compute.qmatmul(w, x)?;
    match lora {
        None => Ok(y),
        Some(d) => Ok((y + d.forward(x)?)?),
    }
}

/// Dense MLP or MoE block (router resident; experts DMA'd on demand).
enum FeedForward {
    Dense(Mlp),
    MoE {
        router: QMatMul,
        /// Gemma 4: `ffn_gate_inp.scale` (elementwise before router).
        router_scale: Option<Tensor>,
        /// Gemma 4 shared expert (dense `ffn_gate/up/down`); absent on Mixtral/Qwen.
        shared: Option<Mlp>,
        /// Gemma 4: `pre_ffw_norm_2` before routed experts.
        pre_ffw_norm_2: Option<Norm>,
        /// Gemma 4: `post_ffw_norm_1` after shared expert.
        post_ffw_norm_1: Option<Norm>,
        /// Gemma 4: `post_ffw_norm_2` after routed experts.
        post_ffw_norm_2: Option<Norm>,
        /// Per-expert down scales (`ffn_down_exps.scale`), length = n_expert.
        expert_down_scales: Option<Vec<f32>>,
        n_expert_used: usize,
        use_gelu: bool,
        /// Special Gemma 4 router: rms_norm(attn_out)/sqrt(n) * scale → logits.
        gemma4_router: bool,
    },
}

/// RMSNorm. GGUF Gemma weights are already converted to full scale `(1+δ)`
/// by the HF→GGUF exporter, so we always multiply by `w` (never `1+w` again).
#[derive(Clone)]
struct Norm {
    weight: Tensor,
    eps: f64,
}

impl Norm {
    fn from_qtensor(q: QTensor, eps: f64) -> Result<Self> {
        Ok(Self {
            weight: q.dequantize(&q.device())?,
            eps,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // Candle `rms_norm` only accepts F32 (and matching weight dtype).
        let xs = if xs.dtype() != DType::F32 {
            xs.to_dtype(DType::F32)?
        } else {
            xs.clone()
        };
        let w = if self.weight.dtype() != DType::F32 {
            self.weight.to_dtype(DType::F32)?
        } else {
            self.weight.clone()
        };
        Ok(ops::rms_norm(&xs, &w, self.eps as f32)?)
    }
}

struct LayerLive {
    wq: QMatMul,
    wk: QMatMul,
    /// Absent on some Gemma 4 global layers (`attention_k_eq_v`).
    wv: Option<QMatMul>,
    wo: QMatMul,
    attn_norm: Norm,
    ffn_norm: Norm,
    post_attention_norm: Option<Norm>,
    post_ffw_norm: Option<Norm>,
    /// Gemma 3/4 QK-Norm (per-head dim).
    attn_q_norm: Option<Norm>,
    attn_k_norm: Option<Norm>,
    /// Gemma 4 `layer_output_scale`.
    layer_output_scale: Option<Tensor>,
    ff: FeedForward,
}

/// Streaming llama-family model: packed DMA + hot resident layers.
pub struct HybridEngine {
    map: GgufLayerMap,
    /// Dense DMA plans pointing into the pack file (not the raw GGUF).
    packed_layers: Vec<LayerDmaPlan>,
    device: Device,
    embeddings: Embedding,
    output_norm: Norm,
    output: QMatMul,
    cos: Tensor,
    sin: Tensor,
    /// Gemma 3 local-attention RoPE (period-local layers); falls back to `cos`/`sin`.
    cos_local: Option<Tensor>,
    sin_local: Option<Tensor>,
    neg_inf: Tensor,
    kv_cache: Vec<Option<(Tensor, Tensor)>>,
    /// Token ids whose K/V occupy positions `0..len` of `kv_cache` (prefix reuse).
    cached_tokens: Vec<u32>,
    /// Attention masks keyed by `(query_len, query_offset_in_kv, window)`.
    masks: HashMap<(usize, usize, usize), Tensor>,
    /// Self-tuning n-gram speculative decoding state (persists across turns).
    spec: SpecController,
    buffers: PrefetchBufferManager,
    reader: AsyncNvmeReader,
    /// MoE expert pack + DMA ring (absent on dense models).
    moe_runtime: Option<MoeRuntime>,
    /// First `hot_count` layers kept in RAM.
    resident: Vec<Option<LayerLive>>,
    hot_count: usize,
    config: HybridConfig,
    /// Per-layer LoRA slots (empty when no adapter bound).
    lora: Vec<LayerLora>,
    /// Optional Top-K expert affinity hints from the Phase 3 agent.
    expert_prefetch_hints: Vec<usize>,
    /// Rolling average wait / compute micros (chunk-size feedback).
    avg_wait_us: f64,
    avg_compute_us: f64,
    /// Phase 9 compute backend (CPU / CUDA / Vulkan QMatMul offload).
    compute: ComputeContext,
    device_label: String,
    /// When true, `forward_hidden` prints per-layer prefill progress on stderr.
    report_prefill: bool,
    /// Per-phase wall time of the current prefill (seconds).
    prof: PrefillProfile,
    /// Last host-memory pressure check (throttles `/proc/meminfo` reads).
    last_mem_check: Instant,
    /// `layers.pack` path, for re-pinning layers when memory frees up.
    layers_pack_path: std::path::PathBuf,
    /// Our `VmSwap` at the previous governor check (MiB).
    prev_self_swap_mib: usize,
    /// When RAM was last given back (growth and soft sheds pause after it).
    last_shed: Option<Instant>,
    /// MemAvailable just before, and MiB released by, the last shed.
    last_shed_avail_mib: usize,
    last_shed_freed_mib: usize,
    /// Soft sheds stopped helping; cleared once the system is no longer short.
    soft_shed_futile: bool,
    /// Governor activity since the last bench report.
    gov: GovernorStats,
    /// MoE expert MLP LRU (RAM); survives KV resets across chat turns.
    expert_cache: ExpertLru,
    /// Last-token Top-K ids per layer — speculative prefetch on the next decode step.
    last_experts: Vec<Vec<usize>>,
}

/// Expert streaming state: packed plans + dedicated io_uring reader + ring.
struct MoeRuntime {
    /// Soft link / introspection (kept for API completeness).
    #[allow(dead_code)]
    info: MoeInfo,
    packed: PackedExperts,
    reader: AsyncNvmeReader,
    ring: PrefetchRing,
    /// Which `(layer, expert)` currently occupies each ring slot.
    slot_expert: Vec<Option<(usize, usize)>>,
    /// In-flight DMA target `(slot, layer, expert)` awaiting CQE.
    pending: Option<(usize, usize, usize)>,
}

impl HybridEngine {
    pub fn load_with_config(
        path: impl AsRef<std::path::Path>,
        mut config: HybridConfig,
        pack_cache: impl AsRef<std::path::Path>,
        adapter: Option<AdapterSet>,
        compute: ComputeContext,
    ) -> Result<Self> {
        let path = path.as_ref();
        let pack_cache = pack_cache.as_ref();
        if compute.gpu_weights_in_host_ram() {
            // GPU weight copies duplicate CPU tensors in host RAM: carve them out of
            // the budget so CPU-side planning + GPU cache stay within it together.
            let gpu_mib = config.ram_budget_mib / GPU_WEIGHT_BUDGET_DIVISOR;
            config.ram_budget_mib -= gpu_mib;
            compute.set_gpu_weight_budget((gpu_mib as u64) * 1024 * 1024);
            eprintln!(
                "memory: GPU weight cache ≤ {gpu_mib} MiB (host RAM); CPU-side budget {} MiB",
                config.ram_budget_mib
            );
        }
        try_raise_memlock_limit();
        let mut map = GgufLayerMap::open(path).map_err(|e| AppError::msg(e.to_string()))?;
        let device = compute.device().clone();
        let device_label = format!("{}+pack+io_uring", compute.label());
        let phases: u32 = if map.moe.is_some() { 5 } else { 4 };
        eprintln!("compute backend: {}", compute.label());

        if map.embedding_length == 0 || map.head_count == 0 {
            return Err(AppError::msg(format!(
                "incomplete GGUF metadata for {} (arch={})",
                path.display(),
                map.architecture
            )));
        }

        // --- (大) pack rearrange (engine cache; GGUF in blobs/ untouched) ---
        progress::phase(1, phases, "ensuring layer / expert packs …");
        let packed =
            ensure_packed(path, &map, pack_cache).map_err(|e| AppError::msg(e.to_string()))?;
        map.layers = packed.layers.clone();
        map.max_layer_bytes = packed.max_layer_bytes;

        let packed_experts = ensure_experts_packed(path, &map, pack_cache)
            .map_err(|e| AppError::msg(e.to_string()))?;
        if let Some(ref pe) = packed_experts {
            map.experts = pe.experts.clone();
            map.max_expert_bytes = pe.max_expert_bytes;
            map.moe = Some(pe.moe.clone());
        }

        // Estimate always-resident bytes (embeddings dequantized below; use Q size ×2 as f16 floor).
        let emb_q_bytes = map
            .hot
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .map(|t| t.size_bytes)
            .unwrap_or(0);
        // f16 dequant of large emb ≈ 2× Q8 / roughly vocab*dim*2; use max(q, rough f16).
        let emb_f16_est = map.embedding_length.saturating_mul(262_144).saturating_mul(2);
        let always_resident_est = emb_q_bytes
            .saturating_mul(2)
            .max(if map.is_gemma4() {
                emb_f16_est
            } else {
                emb_q_bytes
            })
            .saturating_add(64 * 1024 * 1024); // norms / lm_head / KV headroom beyond the 512 MiB reserve

        let hot_count = choose_hot_layers(
            map.layers.len(),
            packed.max_layer_bytes,
            config.ram_budget_mib,
            config.hot_layers,
            config.adapter_resident_bytes,
            packed_experts
                .as_ref()
                .map(|p| {
                    p.recommended_slot_bytes()
                        .saturating_mul(p.moe.expert_used_count.max(2))
                })
                .unwrap_or(0),
            always_resident_est,
        );

        progress::phase(2, phases, "allocating prefetch arenas / MoE ring …");
        let slot = packed.recommended_slot_bytes();
        let buffers =
            PrefetchBufferManager::new(slot).map_err(|e| AppError::msg(e.to_string()))?;
        if buffers.both_locked() {
            eprintln!("io: layer arenas mlock'd ({} MiB)", buffers.total_pinned_bytes() / (1024 * 1024));
        }
        let reader =
            AsyncNvmeReader::open(&packed.pack_path).map_err(|e| AppError::msg(e.to_string()))?;

        let moe_runtime = if let Some(pe) = packed_experts {
            let n_slots = pe.moe.expert_used_count.max(2);
            let expert_slot = pe.recommended_slot_bytes();
            let ring =
                PrefetchRing::new(expert_slot, n_slots).map_err(|e| AppError::msg(e.to_string()))?;
            let expert_reader =
                AsyncNvmeReader::open(&pe.pack_path).map_err(|e| AppError::msg(e.to_string()))?;
            eprintln!(
                "MoE: family={:?} experts={} top-k={} expert_slot={} KiB ring={}{}",
                pe.moe.family,
                pe.moe.expert_count,
                pe.moe.expert_used_count,
                expert_slot / 1024,
                n_slots,
                if ring.all_locked() {
                    " (mlock'd)"
                } else {
                    ""
                }
            );
            Some(MoeRuntime {
                info: pe.moe.clone(),
                packed: pe,
                reader: expert_reader,
                ring,
                slot_expert: vec![None; n_slots],
                pending: None,
            })
        } else {
            None
        };

        let mut file = File::open(path)?;
        let tok_loc = find_hot(&map.hot, "token_embd.weight")?;
        let norm_loc = find_hot(&map.hot, "output_norm.weight")?;
        let out_loc = map.hot.iter().find(|t| t.name == "output.weight").cloned();

        progress::phase(
            3,
            phases,
            &format!(
                "loading embeddings ({:.0} MiB quantized → dequant) …",
                tok_loc.size_bytes as f64 / (1024.0 * 1024.0)
            ),
        );
        let tok_q = read_tensor_from_file(&mut file, tok_loc, &device)?;
        let emb_dim = map.embedding_length;
        // Large-vocab MoE (Gemma 4): keep embeddings in f16 to stay under --ram-mib.
        progress::note("dequantizing token embeddings …");
        let emb_elems = tok_q.shape().elem_count();
        let emb_tensor = if map.is_gemma4() || emb_elems > 200_000_000 {
            dequantize_rows_f16(&tok_q, &device)?
        } else {
            tok_q.dequantize(&device)?
        };
        let emb_resident = emb_tensor.elem_count()
            * match emb_tensor.dtype() {
                DType::F16 | DType::BF16 => 2,
                _ => 4,
            };
        let embeddings = Embedding::new(emb_tensor, emb_dim);
        let output_norm = Norm::from_qtensor(
            read_tensor_from_file(&mut file, norm_loc, &device)?,
            map.rms_norm_eps,
        )?;
        let output = match &out_loc {
            Some(loc) => QMatMul::from_qtensor(read_tensor_from_file(&mut file, loc, &device)?)?,
            None => QMatMul::from_qtensor(tok_q)?,
        };

        let (cos, sin) =
            precompute_rope(map.head_dim.max(map.rope_dim), map.rope_freq_base, &device)?;
        let (cos_local, sin_local) = if map.is_gemma3() || map.is_gemma4() {
            let local_base = map.rope_freq_base_local.unwrap_or(10_000.0);
            let local_dim = map.head_dim_local.unwrap_or(map.head_dim);
            let (c, s) = precompute_rope(local_dim, local_base, &device)?;
            (Some(c), Some(s))
        } else {
            (None, None)
        };
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &device)?;
        let n_layers = packed.layers.len();

        if map.has_vision_tensors() {
            eprintln!(
                "warning: GGUF includes vision/projector tensors — Phase 12 text-only; \
                 image input is not implemented (language weights still run)"
            );
        }
        if map.is_gemma3() || map.is_gemma4() {
            let n_local = map.layer_is_sliding.iter().filter(|&&s| s).count();
            let n_global = n_layers.saturating_sub(n_local);
            let label = if map.is_gemma4() { "gemma4" } else { "gemma3" };
            eprintln!(
                "{label}: sliding_window={:?} local_layers={n_local} global_layers={n_global} \
                 rope_global={} rope_local={} head_dim={}/{:?}",
                map.sliding_window,
                map.rope_freq_base,
                map.rope_freq_base_local.unwrap_or(10_000.0),
                map.head_dim,
                map.head_dim_local
            );
            if map.is_gemma4() {
                if let Some(ref moe) = map.moe {
                    eprintln!(
                        "gemma4 MoE: experts={} top-k={} shared={} layout={:?} \
                         target resident ≤ --ram-mib (experts on NVMe)",
                        moe.expert_count,
                        moe.expert_used_count,
                        moe.has_shared_expert,
                        moe.layout
                    );
                }
                eprintln!(
                    "hint: gemma4:26b-a4b — prefer `--hybrid --ram-mib 16384`; \
                     ctx capped at {MAX_SEQ_LEN} for this build (full 256K later)"
                );
            } else if n_layers >= 40 {
                eprintln!(
                    "hint: gemma3 large — prefer `--ram-mib 16384`+ (or `--hot-layers N`) so \
                     fewer layers stream from NVMe; ctx capped at {MAX_SEQ_LEN} for this build"
                );
            }
        }

        let emb_mib = emb_resident as f64 / (1024.0 * 1024.0);
        eprintln!(
            "hybrid resident estimate: emb≈{emb_mib:.0} MiB + hot_layers={hot_count} \
             + 2×slot + MoE ring (budget {} MiB)",
            config.ram_budget_mib
        );

        let mut lora = vec![LayerLora::default(); n_layers];
        if let Some(set) = adapter {
            eprintln!(
                "binding adapter `{}` ({:.1} MiB resident) …",
                set.name(),
                set.resident_bytes as f64 / (1024.0 * 1024.0)
            );
            for (i, layer) in set.layers.into_iter().enumerate() {
                if i < lora.len() {
                    lora[i] = layer;
                }
            }
        }

        // --- (中〜大) pin hot layers ---
        let mut resident = Vec::with_capacity(n_layers);
        resident.resize_with(n_layers, || None);
        let mut hot_count = hot_count;
        if hot_count > 0 {
            progress::phase(
                4,
                phases,
                &format!("pinning hot layers 0..{hot_count} into RAM …"),
            );
            let mut pack_file = File::open(&packed.pack_path)?;
            let mut pin_prog = progress::Counter::start("pinned layer", hot_count);
            for i in 0..hot_count {
                let plan = &packed.layers[i];
                // Live check: other processes may have taken RAM since planning.
                let need_mib = plan.read_len.saturating_mul(2) / (1024 * 1024) + 1;
                if let Some(reason) = crate::sysmem::exhaustion_reason(need_mib) {
                    eprintln!(
                        "\nmemory: host RAM is nearly exhausted ({reason}) — pinned {i}/{hot_count} layers; \
                         the rest stream from NVMe"
                    );
                    hot_count = i;
                    break;
                }
                let mut buf = vec![0u8; plan.read_len];
                pack_file.seek(SeekFrom::Start(plan.read_offset))?;
                // Pack is 4K-aligned; buffered read is fine for one-time pin.
                let n = plan.payload_bytes.min(plan.read_len);
                pack_file.read_exact(&mut buf[..n])?;
                // Zero pad remainder already in vec.
                let layer = materialize_layer(plan, &buf, &map, &device)?;
                warm_layer_q4k(&compute, &layer);
                resident[i] = Some(layer);
                pin_prog.tick();
            }
        } else {
            progress::phase(4, phases, "no hot layers to pin (all streamed)");
        }

        let expert_slot_bytes = moe_runtime
            .as_ref()
            .map(|m| m.packed.recommended_slot_bytes())
            .unwrap_or(4 * 1024 * 1024);
        let expert_cache_cap = choose_expert_cache_cap(
            config.ram_budget_mib,
            always_resident_est,
            hot_count,
            packed.max_layer_bytes,
            expert_slot_bytes,
            moe_runtime.is_some(),
        );
        if moe_runtime.is_some() {
            progress::note(&format!(
                "MoE expert RAM cache capacity={expert_cache_cap} (~{:.0} MiB); \
                 first turn warms cache, later turns reuse",
                expert_cache_cap as f64 * expert_slot_bytes as f64 / (1024.0 * 1024.0)
            ));
        }

        let stream_count = n_layers.saturating_sub(hot_count);
        progress::phase(
            phases,
            phases,
            &format!(
                "ready — arch={} layers={} hot={} stream={}",
                map.architecture, n_layers, hot_count, stream_count
            ),
        );
        eprintln!(
            "hybrid: arch={} layers={} hot={} stream={} slot={} MiB softcap={:?}/{:?} pack={}",
            map.architecture,
            n_layers,
            hot_count,
            stream_count,
            slot / (1024 * 1024),
            map.attn_logit_softcapping,
            map.final_logit_softcapping,
            packed.pack_path.display()
        );
        if stream_count > 0 {
            eprintln!(
                "hint: {stream_count} layers stream from pack each forward — \
                 for lower latency try `--hot-layers {n_layers}` or raise `--ram-mib`"
            );
        }
        if let Some(sw) = map.sliding_window {
            if map.is_gemma3() || map.is_gemma4() {
                eprintln!(
                    "hybrid: sliding_window={sw} (Gemma local layers; global layers use full causal)"
                );
            } else {
                eprintln!("hybrid: sliding_window={sw} (short prompts use full causal mask)");
            }
        }

        Ok(Self {
            map,
            layers_pack_path: packed.pack_path.clone(),
            packed_layers: packed.layers,
            device,
            embeddings,
            output_norm,
            output,
            cos,
            sin,
            cos_local,
            sin_local,
            neg_inf,
            kv_cache: vec![None; n_layers],
            cached_tokens: Vec::new(),
            masks: HashMap::new(),
            spec: SpecController::new(),
            buffers,
            reader,
            moe_runtime,
            resident,
            hot_count,
            config,
            lora,
            expert_prefetch_hints: Vec::new(),
            avg_wait_us: 0.0,
            avg_compute_us: 0.0,
            compute,
            device_label,
            report_prefill: false,
            prof: PrefillProfile::default(),
            last_mem_check: Instant::now(),
            prev_self_swap_mib: 0,
            last_shed: None,
            last_shed_avail_mib: 0,
            last_shed_freed_mib: 0,
            soft_shed_futile: false,
            gov: GovernorStats::default(),
            expert_cache: ExpertLru::new(expert_cache_cap),
            last_experts: vec![Vec::new(); n_layers],
        })
    }

    /// Agent / caller may set preferred expert IDs for the next forward (prefetch hints).
    pub fn set_expert_prefetch_hints(&mut self, hints: Vec<usize>) {
        if hints != self.expert_prefetch_hints {
            // Hints bias routing, so cached K/V computed under old hints is stale.
            self.reset_state();
        }
        self.expert_prefetch_hints = hints;
    }

    #[allow(dead_code)]
    pub fn moe_info(&self) -> Option<&MoeInfo> {
        self.moe_runtime.as_ref().map(|m| &m.info)
    }

    #[allow(dead_code)]
    pub fn config(&self) -> &HybridConfig {
        &self.config
    }

    pub fn architecture(&self) -> &str {
        &self.map.architecture
    }

    pub fn device_name(&self) -> &str {
        &self.device_label
    }

    pub fn reset_state(&mut self) {
        for slot in &mut self.kv_cache {
            *slot = None;
        }
        self.cached_tokens.clear();
        self.masks.clear();
    }

    /// Earliest absolute position whose K/V a layer must still hold so that the
    /// next token at position `new_len` attends correctly.
    fn required_kv_start(&self, layer_idx: usize, new_len: usize) -> usize {
        let window = self.map.sliding_window.unwrap_or(0);
        if self.map.layer_sliding(layer_idx) && window > 0 {
            new_len.saturating_sub(window)
        } else {
            0
        }
    }

    /// True when every layer's cache still covers what position `new_len` needs.
    fn can_truncate_to(&self, new_len: usize) -> bool {
        let total = self.cached_tokens.len();
        if new_len > total {
            return false;
        }
        for (layer_idx, slot) in self.kv_cache.iter().enumerate() {
            let Some((k, _)) = slot else {
                if new_len > 0 {
                    return false;
                }
                continue;
            };
            let held = match k.dim(2) {
                Ok(n) => n,
                Err(_) => return false,
            };
            let start = total.saturating_sub(held);
            if start > self.required_kv_start(layer_idx, new_len) {
                return false;
            }
        }
        true
    }

    /// Drop cached K/V for positions `>= new_len` (callers check [`Self::can_truncate_to`]).
    fn truncate_kv(&mut self, new_len: usize) -> Result<()> {
        let total = self.cached_tokens.len();
        if new_len >= total {
            return Ok(());
        }
        if new_len == 0 {
            self.reset_state();
            return Ok(());
        }
        for slot in &mut self.kv_cache {
            let Some((k, v)) = slot.as_ref() else {
                continue;
            };
            let held = k.dim(2)?;
            let start = total.saturating_sub(held);
            if new_len <= start {
                return Err(AppError::msg(format!(
                    "KV truncate to {new_len} below layer cache start {start}"
                )));
            }
            let keep = new_len - start;
            if keep < held {
                let k2 = k.narrow(2, 0, keep)?;
                let v2 = v.narrow(2, 0, keep)?;
                *slot = Some((k2, v2));
            }
        }
        self.cached_tokens.truncate(new_len);
        Ok(())
    }

    /// Longest cached prefix of `tokens` that can be reused (≥1 token is always recomputed).
    fn reusable_prefix(&self, tokens: &[u32]) -> usize {
        let mut lcp = 0usize;
        for (a, b) in self.cached_tokens.iter().zip(tokens.iter()) {
            if a != b {
                break;
            }
            lcp += 1;
        }
        let reuse = lcp.min(tokens.len().saturating_sub(1));
        if reuse > 0 && self.can_truncate_to(reuse) {
            reuse
        } else {
            0
        }
    }

    pub fn n_layers(&self) -> usize {
        self.packed_layers.len()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Replace per-layer LoRA slots (used by `adapter create` training).
    pub fn set_lora_layers(&mut self, layers: Vec<LayerLora>) {
        let n = self.packed_layers.len();
        let mut lora = layers;
        if lora.len() < n {
            lora.resize_with(n, LayerLora::default);
        } else if lora.len() > n {
            lora.truncate(n);
        }
        self.lora = lora;
        self.reset_state();
    }

    /// `(out_features, in_features)` for a dense projection weight in `blk.{i}.*`.
    pub fn projection_dims(
        &self,
        layer_idx: usize,
        weight_suffix: &str,
    ) -> Result<(usize, usize)> {
        let plan = self.packed_layers.get(layer_idx).ok_or_else(|| {
            AppError::msg(format!("layer {layer_idx} out of range"))
        })?;
        let loc = require_tensor(plan, weight_suffix)?;
        match loc.shape.as_slice() {
            [out_f, in_f] => Ok((*out_f, *in_f)),
            other => Err(AppError::msg(format!(
                "unexpected shape for blk.{layer_idx}.{weight_suffix}: {other:?}"
            ))),
        }
    }

    pub fn generate(
        &mut self,
        tokenizer: &Tokenizer,
        prompt: &str,
        max_tokens: usize,
        temperature: f64,
        mut on_token: impl FnMut(&str) -> Result<()>,
    ) -> Result<crate::engine::GenerateOutcome> {
        let encoding = tokenizer
            .encode(prompt, true)
            .map_err(|e| AppError::msg(format!("tokenize: {e}")))?;
        let mut tokens = encoding.get_ids().to_vec();
        if tokens.is_empty() {
            return Err(AppError::msg("empty prompt"));
        }
        if tokens.len() >= MAX_SEQ_LEN {
            return Err(AppError::msg(format!(
                "prompt is {} tokens; this build supports up to {MAX_SEQ_LEN} \
                 (use /clear to drop history)",
                tokens.len()
            )));
        }

        // Reuse K/V for the unchanged prefix (previous turns of the conversation).
        let reuse = self.reusable_prefix(&tokens);
        if reuse == 0 {
            self.reset_state();
        } else {
            self.truncate_kv(reuse)?;
        }

        // Warm first streamed layer during prefill setup (TTFT).
        self.warm_first_stream_layer()?;

        let mut sampler = Sampler::new(42, temperature);
        let eos = eos_ids(tokenizer);

        let n_layers = self.packed_layers.len();
        let prompt_len = tokens.len();
        let new_prompt_tokens = prompt_len - reuse;
        progress::phase(
            1,
            2,
            &format!(
                "prefill {} prompt tokens (reused {reuse} cached) × {} layers{}",
                new_prompt_tokens,
                n_layers,
                if self.moe_runtime.is_some() {
                    " (MoE Top-K DMA; first token can take minutes)"
                } else {
                    ""
                }
            ),
        );
        self.report_prefill = true;
        self.prof = PrefillProfile::default();
        let t_prefill = Instant::now();
        let input = Tensor::new(&tokens[reuse..], &self.device)?.unsqueeze(0)?;
        let prefill_logits = logits_to_vec(&prepare_logits(self.forward(&input, reuse)?)?)?;
        self.cached_tokens = tokens.clone();
        self.report_prefill = false;
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let (fill, cap, pre_hits, pre_miss) = self.expert_cache.snapshot();
        self.expert_cache.reset_counters();
        let prompt_tok = new_prompt_tokens;
        progress::phase(
            2,
            2,
            &format!(
                "prefill done in {prefill_s:.1}s ({:.2} tok/s) — decoding until end-of-turn \
                 (budget {max_tokens} tokens; expert cache {fill}/{cap} prefill hits={pre_hits}/misses={pre_miss})",
                prompt_tok as f64 / prefill_s.max(1e-6)
            ),
        );
        let p = self.prof;
        eprintln!(
            "[bench] prefill breakdown: attn {:.1}s (proj {:.1}s)  router+shared {:.1}s  expert load {:.1}s  expert compute {:.1}s  combine {:.1}s",
            p.attn, p.attn_proj, p.router_shared, p.expert_load, p.expert_compute, p.combine
        );
        if cfg!(debug_assertions) && prefill_s > 30.0 {
            eprintln!(
                "hint: debug build is slow — use `cargo build --release` and \
                 `./target/release/lpc-llm run …` for conversation-speed decode"
            );
        }

        let mut generated = String::new();
        let mut tokens_generated = 0usize;
        let mut hit_eos = false;
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut forward_steps = 0usize;
        let t_decode = Instant::now();

        // `next` is sampled but not yet forwarded; K/V covers `tokens[..len-1]` after push.
        let mut next = sampler.sample(&prefill_logits)?;
        if max_tokens > 0 {
            loop {
                tokens.push(next);
                tokens_generated += 1;
                emit_token(tokenizer, next, &mut generated, &mut on_token)?;
                if eos.contains(&next) {
                    hit_eos = true;
                    break;
                }
                if tokens_generated >= max_tokens || tokens.len() >= MAX_SEQ_LEN {
                    break;
                }

                let base = tokens.len() - 1;
                let room_budget = max_tokens - tokens_generated;
                let room_ctx = MAX_SEQ_LEN - tokens.len();
                let want = self.spec.next_draft_len().min(room_budget).min(room_ctx);
                let draft = ngram_draft(&tokens, want);

                let mut input_ids = Vec::with_capacity(1 + draft.len());
                input_ids.push(next);
                input_ids.extend_from_slice(&draft);
                let input = Tensor::new(input_ids.as_slice(), &self.device)?.unsqueeze(0)?;
                let t_step = Instant::now();
                forward_steps += 1;

                if draft.is_empty() {
                    let logits = logits_to_vec(&prepare_logits(self.forward(&input, base)?)?)?;
                    self.cached_tokens.push(next);
                    self.spec.record_plain(t_step.elapsed().as_secs_f64());
                    next = sampler.sample(&logits)?;
                    continue;
                }

                let rows = self.forward_all_logits(&input, base)?;
                self.cached_tokens.extend_from_slice(&input_ids);

                let mut accepted = 0usize;
                let mut replacement: Option<u32> = None;
                let mut stop = false;
                for (j, &d) in draft.iter().enumerate() {
                    match sampler.verify(&rows[j], d)? {
                        Verdict::Accept => {
                            accepted += 1;
                            tokens.push(d);
                            tokens_generated += 1;
                            emit_token(tokenizer, d, &mut generated, &mut on_token)?;
                            if eos.contains(&d) {
                                hit_eos = true;
                                stop = true;
                                break;
                            }
                            if tokens_generated >= max_tokens {
                                stop = true;
                                break;
                            }
                        }
                        Verdict::Replace(t) => {
                            replacement = Some(t);
                            break;
                        }
                    }
                }

                self.truncate_kv(base + 1 + accepted)?;
                self.spec
                    .record_spec(draft.len(), accepted, t_step.elapsed().as_secs_f64());
                drafted_total += draft.len();
                accepted_total += accepted;
                if stop {
                    break;
                }
                next = match replacement {
                    Some(t) => t,
                    None => sampler.sample(&rows[draft.len()])?,
                };
            }
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        let (_, _, dec_hits, dec_miss) = self.expert_cache.snapshot();
        let decode_tps = tokens_generated as f64 / decode_s.max(1e-6);
        let mut bench_lines = vec![format!(
            "[bench] TTFT={prefill_s:.2}s (prefix reuse {reuse}/{prompt_len} tok)  \
             decode={tokens_generated} tok in {decode_s:.2}s ({decode_tps:.2} tok/s, \
             {forward_steps} forwards)  expert decode hits={dec_hits}/misses={dec_miss}"
        )];
        if drafted_total > 0 {
            bench_lines.push(format!(
                "[bench] n-gram speculation accepted {accepted_total}/{drafted_total} drafted tokens"
            ));
        }
        let g = self.gov;
        if g.grow_steps + g.shed_events + g.layers_repinned + g.layers_unpinned > 0 {
            let (fill, cap, _, _) = self.expert_cache.snapshot();
            bench_lines.push(format!(
                "[bench] memory governor: expert cache {fill}/{cap} (+{} grow steps, {} sheds), hot layers {} (+{} / -{})",
                g.grow_steps, g.shed_events, self.hot_count, g.layers_repinned, g.layers_unpinned
            ));
            self.gov = GovernorStats::default();
        }
        if let Some((submits, skips)) = self.compute.vulkan_stats() {
            bench_lines.push(format!(
                "[bench] vulkan submits={submits} skips={skips} weight cache={} MiB",
                self.compute.gpu_weight_bytes() / (1024 * 1024)
            ));
        }
        Ok(crate::engine::GenerateOutcome {
            text: generated,
            hit_eos,
            tokens_generated,
            bench_lines,
        })
    }

    fn warm_first_stream_layer(&mut self) -> Result<()> {
        let i = self.hot_count;
        if i >= self.packed_layers.len() {
            return Ok(());
        }
        if self.reader.has_in_flight() {
            return Ok(());
        }
        let plan = &self.packed_layers[i];
        let buf = self.buffers.get_mut(0)?;
        self.reader
            .submit_read(buf, 0, plan.read_offset, plan.read_len)?;
        self.reader.wait_completion()?;
        Ok(())
    }

    fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b, seq_len) = x.dims2()?;
        let xs = self.forward_hidden(x, index_pos)?;
        let xs = xs.i((.., seq_len - 1, ..))?;
        let logits = self.compute.qmatmul(&self.output, &xs)?;
        self.apply_final_softcap(logits)
    }

    /// Logits for every input position (speculative verify), clamped like [`prepare_logits`].
    fn forward_all_logits(&mut self, x: &Tensor, index_pos: usize) -> Result<Vec<Vec<f32>>> {
        let (_b, seq_len) = x.dims2()?;
        let xs = self.forward_hidden(x, index_pos)?;
        // One lm_head pass over all positions (weights read once, not per row).
        let logits = self.compute.qmatmul(&self.output, &xs)?;
        let logits = self.apply_final_softcap(logits)?;
        let logits = logits
            .squeeze(0)?
            .clamp(-100.0, 100.0)?
            .to_dtype(DType::F32)?;
        let rows = logits.to_vec2::<f32>()?;
        if rows.len() != seq_len {
            return Err(AppError::msg(format!(
                "verify logits rows {} != input length {seq_len}",
                rows.len()
            )));
        }
        Ok(rows)
    }

    /// Full-sequence logits for LoRA SFT (`adapter create`).
    ///
    /// Uses a dequantized / f16 matmul lm_head so gradients reach the LoRA
    /// side-path (quantized `QMatMul` is `no_bwd`).
    pub fn forward_train(&mut self, tokens: &[u32]) -> Result<Tensor> {
        if tokens.is_empty() {
            return Err(AppError::msg("forward_train: empty token sequence"));
        }
        self.reset_state();
        let x = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        let xs = self.forward_hidden(&x, 0)?;
        let logits = self.output.forward_via_f16(&xs)?;
        self.apply_final_softcap(logits)
    }

    fn apply_final_softcap(&self, logits: Tensor) -> Result<Tensor> {
        match self.map.final_logit_softcapping {
            Some(sc) if sc > 0.0 => Ok(((logits / sc)?.tanh()? * sc)?),
            _ => Ok(logits),
        }
    }

    /// Elastic RAM/swap use. When the host is calm, let the expert cache grow and
    /// re-pin streamed layers (the kernel may page other apps' cold data out to
    /// swap to make room). Under pressure — stalls, our own pages swapped, swap
    /// down to its reserve, low MemAvailable — give RAM back: LRU experts first,
    /// then (between forwards only, when `layers_movable`) the top hot layer.
    fn govern_memory(&mut self, layers_movable: bool) {
        if self.last_mem_check.elapsed() < MEM_CHECK_INTERVAL {
            return;
        }
        self.last_mem_check = Instant::now();
        let Some(signals) = crate::sysmem::read_signals() else {
            return;
        };
        let action = crate::sysmem::decide(&signals, self.prev_self_swap_mib);
        self.prev_self_swap_mib = signals.self_swap_mib;
        let cooling = self
            .last_shed
            .map(|t| t.elapsed() < SHED_COOLDOWN)
            .unwrap_or(false);
        match action {
            crate::sysmem::MemAction::Hold => {
                self.soft_shed_futile = false;
            }
            crate::sysmem::MemAction::Grow => {
                self.soft_shed_futile = false;
                if !cooling {
                    self.grow_elastic(layers_movable);
                }
            }
            crate::sysmem::MemAction::Shed { mib, reason, soft } => {
                if soft {
                    if cooling || self.soft_shed_futile {
                        return;
                    }
                    // Our previous shed did not raise MemAvailable by even a
                    // quarter of what we freed: the shortage is held elsewhere
                    // (typically other apps' pages in swap), so shrinking
                    // further would only slow us down without helping them.
                    let gained = signals.avail_mib.saturating_sub(self.last_shed_avail_mib);
                    if self.last_shed.is_some()
                        && self.last_shed_freed_mib > 0
                        && gained < self.last_shed_freed_mib / 4
                    {
                        self.soft_shed_futile = true;
                        eprintln!(
                            "\nmemory: freeing {} MiB of cache raised MemAvailable by only {gained} MiB — keeping the rest (process RSS {} MiB)",
                            self.last_shed_freed_mib, signals.self_rss_mib
                        );
                        return;
                    }
                }
                self.last_shed = Some(Instant::now());
                self.last_shed_avail_mib = signals.avail_mib;
                self.last_shed_freed_mib =
                    self.shed_elastic(mib, &reason, layers_movable, signals.self_rss_mib);
            }
        }
    }

    fn grow_elastic(&mut self, layers_movable: bool) {
        // Layers first: a streamed layer costs a full read every forward.
        if layers_movable && self.hot_count < self.packed_layers.len() {
            if let Err(e) = self.repin_next_layer() {
                eprintln!("\nmemory: re-pinning layer {} failed ({e})", self.hot_count);
            }
            return;
        }
        let Some(rt) = self.moe_runtime.as_ref() else {
            return;
        };
        let max = rt.packed.experts.len();
        let (fill, cap, _, _) = self.expert_cache.snapshot();
        if fill >= cap && cap < max {
            self.expert_cache.raise_capacity(CACHE_GROW_STEP, max);
            self.gov.grow_steps += 1;
        }
    }

    fn repin_next_layer(&mut self) -> Result<()> {
        let i = self.hot_count;
        let plan = self.packed_layers[i].clone();
        let mut pack_file = File::open(&self.layers_pack_path)?;
        let mut buf = vec![0u8; plan.read_len];
        pack_file.seek(SeekFrom::Start(plan.read_offset))?;
        let n = plan.payload_bytes.min(plan.read_len);
        pack_file.read_exact(&mut buf[..n])?;
        let layer = materialize_layer(&plan, &buf, &self.map, &self.device)?;
        warm_layer_q4k(&self.compute, &layer);
        self.resident[i] = Some(layer);
        self.hot_count = i + 1;
        self.gov.layers_repinned += 1;
        Ok(())
    }

    /// Returns roughly how many MiB were released.
    fn shed_elastic(
        &mut self,
        deficit_mib: usize,
        reason: &str,
        layers_movable: bool,
        rss_mib: usize,
    ) -> usize {
        self.gov.shed_events += 1;
        let mut remaining = deficit_mib.saturating_mul(1024 * 1024);
        let (cache_before, _, _, _) = self.expert_cache.snapshot();
        let expert_bytes = self
            .moe_runtime
            .as_ref()
            .map(|m| m.packed.recommended_slot_bytes())
            .unwrap_or(4 * 1024 * 1024)
            .max(1);
        let want = remaining.div_ceil(expert_bytes);
        let dropped = self.expert_cache.evict_oldest(want);
        self.expert_cache.cap_at_current();
        let mut freed_bytes = dropped.saturating_mul(expert_bytes);
        remaining = remaining.saturating_sub(freed_bytes);

        let hot_before = self.hot_count;
        if layers_movable {
            while remaining > 0 && self.hot_count > 0 {
                let top = self.hot_count - 1;
                if let Some(slot) = self.resident.get_mut(top) {
                    *slot = None;
                }
                let layer_bytes = self.packed_layers[top].read_len;
                remaining = remaining.saturating_sub(layer_bytes);
                freed_bytes = freed_bytes.saturating_add(layer_bytes);
                self.hot_count = top;
                self.gov.layers_unpinned += 1;
            }
        }
        if dropped > 0 || self.hot_count != hot_before {
            let (cache_after, _, _, _) = self.expert_cache.snapshot();
            eprintln!(
                "\nmemory: giving RAM back ({reason}) — expert cache {cache_before}→{cache_after}, hot layers {hot_before}→{}, process RSS {rss_mib} MiB",
                self.hot_count
            );
        }
        freed_bytes / (1024 * 1024)
    }

    /// Hidden states after `output_norm`, shape `[B, T, C]`.
    fn forward_hidden(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.govern_memory(true);
        let mut xs = self.embeddings.forward(x)?;
        // Embeddings may be stored as F16 to save RAM; Candle rms_norm / most
        // matmuls expect F32 activations.
        if xs.dtype() != DType::F32 {
            xs = xs.to_dtype(DType::F32)?;
        }
        // Gemma/Gemma2/Gemma4: scale embeddings by √hidden.
        if self.map.is_gemma_family() {
            xs = (xs * (self.map.embedding_length as f64).sqrt())?;
        }
        let n = self.packed_layers.len();

        // Bootstrap first streamed layer into slot 0 (double-buffer start).
        if self.hot_count < n {
            let plan = &self.packed_layers[self.hot_count];
            let buf = self.buffers.get_mut(0)?;
            self.reader
                .submit_read(buf, 0, plan.read_offset, plan.read_len)?;
            self.reader.wait_completion()?;
        }

        for i in 0..n {
            self.govern_memory(false);
            if i < self.hot_count {
                // Resident path — no I/O.
                // Safety: temporarily take layer, run, put back.
                let layer = self.resident[i]
                    .take()
                    .ok_or_else(|| AppError::msg(format!("hot layer {i} missing")))?;
                xs = self.forward_one_layer(i, &layer, &xs, index_pos)?;
                self.resident[i] = Some(layer);
                if self.report_prefill {
                    eprint!("\r  prefill layer {}/{} …", i + 1, n);
                    let _ = std::io::stderr().flush();
                }
                continue;
            }

            let stream_idx = i - self.hot_count;
            let compute_slot = stream_idx % 2;
            let prefetch_slot = 1 - compute_slot;
            let plan = self.packed_layers[i].clone();

            // Prefetch next streamed layer.
            if let Some(next) = self.packed_layers.get(i + 1) {
                if i + 1 >= self.hot_count {
                    let t0 = Instant::now();
                    let buf = self.buffers.get_mut(prefetch_slot)?;
                    self.reader.submit_read(
                        buf,
                        prefetch_slot,
                        next.read_offset,
                        next.read_len,
                    )?;
                    let submit_us = t0.elapsed().as_micros() as f64;
                    let _ = submit_us;
                }
            }

            let t_compute = Instant::now();
            let layer = {
                let buf = self.buffers.get(compute_slot)?;
                materialize_layer(&plan, buf.as_slice(), &self.map, &self.device)?
            };
            xs = self.forward_one_layer(i, &layer, &xs, index_pos)?;
            if self.report_prefill {
                eprint!("\r  prefill layer {}/{} …", i + 1, n);
                let _ = std::io::stderr().flush();
            }
            let compute_us = t_compute.elapsed().as_micros() as f64;

            let wait_us = if self.reader.has_in_flight() {
                let t0 = Instant::now();
                self.reader.wait_completion()?;
                t0.elapsed().as_micros() as f64
            } else {
                0.0
            };

            // --- (小) chunk / overlap feedback: EMA of wait vs compute ---
            const A: f64 = 0.2;
            self.avg_compute_us = (1.0 - A) * self.avg_compute_us + A * compute_us;
            self.avg_wait_us = (1.0 - A) * self.avg_wait_us + A * wait_us;
        }

        if self.report_prefill {
            eprintln!();
        }

        self.output_norm.forward(&xs)
    }

    fn forward_one_layer(
        &mut self,
        layer_idx: usize,
        layer: &LayerLive,
        xs: &Tensor,
        index_pos: usize,
    ) -> Result<Tensor> {
        let residual = xs;
        let t_attn = Instant::now();
        let x = layer.attn_norm.forward(xs)?;
        let attn = self.forward_attn(layer_idx, layer, &x, index_pos)?;
        self.prof.attn += t_attn.elapsed().as_secs_f64();
        let attn = match &layer.post_attention_norm {
            Some(n) => n.forward(&attn)?,
            None => attn,
        };
        let x = (attn + residual)?;

        let residual = &x;
        let x = {
            let lora = self.lora.get(layer_idx);
            match &layer.ff {
                FeedForward::Dense(mlp) => {
                    let x = layer.ffn_norm.forward(residual)?;
                    mlp.forward(&self.compute, &x, lora)?
                }
                FeedForward::MoE {
                    gemma4_router: true,
                    ..
                } => self.forward_moe_gemma4(layer_idx, layer, residual)?,
                FeedForward::MoE {
                    router,
                    n_expert_used,
                    use_gelu,
                    gemma4_router: false,
                    ..
                } => {
                    let x = layer.ffn_norm.forward(residual)?;
                    self.forward_moe(layer_idx, router, *n_expert_used, *use_gelu, &x)?
                }
            }
        };
        let x = match &layer.post_ffw_norm {
            Some(n) => n.forward(&x)?,
            None => x,
        };
        let mut out = (x + residual)?;
        if let Some(scale) = &layer.layer_output_scale {
            out = out.broadcast_mul(scale)?;
        }
        Ok(out)
    }

    /// Gemma 4 MoE: shared dense expert ∥ Top-K routed experts (llama.cpp gemma4 graph).
    fn forward_moe_gemma4(
        &mut self,
        layer_idx: usize,
        layer: &LayerLive,
        attn_out: &Tensor,
    ) -> Result<Tensor> {
        let (
            shared,
            router,
            router_scale,
            pre_ffw_norm_2,
            post_ffw_norm_1,
            post_ffw_norm_2,
            down_scales,
            n_expert_used,
            use_gelu,
        ) = match &layer.ff {
            FeedForward::MoE {
                router,
                router_scale,
                shared: Some(shared),
                pre_ffw_norm_2,
                post_ffw_norm_1,
                post_ffw_norm_2,
                expert_down_scales,
                n_expert_used,
                use_gelu,
                gemma4_router: true,
            } => (
                // Clone MLP handles (QMatMul is Arc-backed / cheap).
                Mlp {
                    gate: shared.gate.clone(),
                    up: shared.up.clone(),
                    down: shared.down.clone(),
                    use_gelu: shared.use_gelu,
                },
                router.clone(),
                router_scale.clone(),
                pre_ffw_norm_2.clone(),
                post_ffw_norm_1.clone(),
                post_ffw_norm_2.clone(),
                expert_down_scales.clone(),
                *n_expert_used,
                *use_gelu,
            ),
            _ => {
                return Err(AppError::msg(
                    "forward_moe_gemma4: not a Gemma4 MoE layer with shared expert",
                ))
            }
        };
        let ffn_norm = Norm {
            weight: layer.ffn_norm.weight.clone(),
            eps: layer.ffn_norm.eps,
        };

        // Shared gate/up on GPU overlapped with router CPU (Phase 14.2).
        let t_router = Instant::now();
        let cur_mlp = ffn_norm.forward(attn_out)?;
        let mut cur_moe = match &pre_ffw_norm_2 {
            Some(n) => n.forward(attn_out)?,
            None => attn_out.clone(),
        };
        let (b_size, seq_len, hidden_dim) = attn_out.dims3()?;
        let hints = self.expert_prefetch_hints.clone();
        let rms_eps = self.map.rms_norm_eps as f32;
        let device = self.device.clone();

        let (shared_pair, (_routing_vec, top_x, selected_rws)) = std::thread::scope(
            |scope| -> Result<(Vec<Tensor>, (Vec<Vec<f32>>, Vec<Vec<u32>>, Vec<Vec<f32>>))> {
                let gate = &shared.gate;
                let up = &shared.up;
                let compute = &self.compute;
                let gate_up_join = scope.spawn(move || -> Result<Vec<Tensor>> {
                    compute.qmatmul_multi(&[gate, up], &cur_mlp)
                });

                // Router path (typically n=128 → Candle CPU) while shared gate/up runs.
                let flat = attn_out.reshape(((), hidden_dim))?;
                let ones = Tensor::ones(hidden_dim, DType::F32, &device)?;
                let mut tmp = ops::rms_norm(&flat, &ones, rms_eps)?;
                let scale = 1.0f64 / (hidden_dim as f64).sqrt();
                tmp = (tmp * scale)?;
                if let Some(rs) = &router_scale {
                    tmp = tmp.broadcast_mul(rs)?;
                }
                let router_logits = self.compute.qmatmul(&router, &tmp)?;
                let routing = ops::softmax_last_dim(&router_logits)?;
                let routing_vec = routing.to_vec2::<f32>()?;

                let n_expert = routing_vec.first().map(|r| r.len()).unwrap_or(0);
                let mut top_x: Vec<Vec<u32>> = vec![Vec::new(); n_expert];
                let mut selected_rws: Vec<Vec<f32>> = vec![Vec::new(); n_expert];
                for (row_idx, rw) in routing_vec.iter().enumerate() {
                    let mut dst: Vec<u32> = (0..rw.len() as u32).collect();
                    dst.sort_by(|&i, &j| {
                        let mut wi = rw[i as usize];
                        let mut wj = rw[j as usize];
                        if hints.contains(&(i as usize)) {
                            wi *= 1.05;
                        }
                        if hints.contains(&(j as usize)) {
                            wj *= 1.05;
                        }
                        wj.total_cmp(&wi)
                    });
                    let mut sum = 0f32;
                    for &expert_idx in dst.iter().take(n_expert_used) {
                        sum += rw[expert_idx as usize];
                    }
                    let norm = if sum > 0.0 { sum } else { 1.0 };
                    for &expert_idx in dst.iter().take(n_expert_used) {
                        let expert_idx = expert_idx as usize;
                        top_x[expert_idx].push(row_idx as u32);
                        selected_rws[expert_idx].push(rw[expert_idx] / norm);
                    }
                }

                let shared_pair = gate_up_join
                    .join()
                    .map_err(|_| AppError::msg("shared gate/up panicked"))??;
                Ok((shared_pair, (routing_vec, top_x, selected_rws)))
            },
        )?;

        let shared_lhs = if shared.use_gelu {
            shared_pair[0].gelu()?
        } else {
            candle_nn::ops::silu(&shared_pair[0])?
        };
        let shared_mid = (shared_lhs * &shared_pair[1])?;
        self.prof.router_shared += t_router.elapsed().as_secs_f64();

        let xs_flat = cur_moe.reshape(((), hidden_dim))?;
        let mut ys = xs_flat.zeros_like()?;
        let active: Vec<usize> = top_x
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if v.is_empty() { None } else { Some(i) })
            .collect();

        let down_w = shared.down.clone();
        let (mut cur_mlp, jobs, outs) = if self.compute.gpu_q8_0_fused_worthwhile()
            || self.moe_runtime.is_none()
            || seq_len < PIPELINE_MIN_TOKENS
        {
            let t_load = Instant::now();
            let jobs = self.collect_moe_jobs(
                layer_idx,
                &active,
                &top_x,
                &selected_rws,
                &xs_flat,
                use_gelu,
            )?;
            self.prof.expert_load += t_load.elapsed().as_secs_f64();
            let t_compute = Instant::now();

            // Parallel critical path: shared Q8_0 down ∥ Top-K expert gate/up+downs.
            // When Q8_0 fused microbench won, experts warm+GPU downs inside try_moe_jobs_fused_gpu.
            if self.compute.gpu_q8_0_fused_worthwhile() && jobs.len() >= 4 {
                self.compute.warm_quant(&down_w, true);
                for (_, mlp, _, _, _) in &jobs {
                    self.compute.warm_quant(&mlp.down, false);
                }
            }
            let (shared_out, outs) =
                std::thread::scope(|scope| -> Result<(Tensor, Vec<Tensor>)> {
                    let shared_join = scope.spawn(|| -> Result<Tensor> {
                        self.compute.qmatmul(&down_w, &shared_mid)
                    });
                    let expert_outs = run_moe_jobs_parallel(&self.compute, &jobs)?;
                    let shared_out = shared_join
                        .join()
                        .map_err(|_| AppError::msg("shared expert down panicked"))??;
                    Ok((shared_out, expert_outs))
                })?;
            self.prof.expert_compute += t_compute.elapsed().as_secs_f64();
            (shared_out, jobs, outs)
        } else {
            let t_compute = Instant::now();
            let shared_out = self.compute.qmatmul(&down_w, &shared_mid)?;
            self.prof.expert_compute += t_compute.elapsed().as_secs_f64();
            let (jobs, outs) = self.run_moe_pipelined(
                layer_idx,
                &active,
                &top_x,
                &selected_rws,
                &xs_flat,
                use_gelu,
            )?;
            (shared_out, jobs, outs)
        };
        let t_combine = Instant::now();
        if let Some(n) = &post_ffw_norm_1 {
            cur_mlp = n.forward(&cur_mlp)?;
        }

        for ((expert_id, _mlp, index, rws, _indexed), mut out) in jobs.into_iter().zip(outs) {
            if let Some(ref scales) = down_scales {
                if let Some(&s) = scales.get(expert_id) {
                    out = (out * f64::from(s))?;
                }
            }
            let rw = Tensor::new(rws.as_slice(), &self.device)?.reshape((rws.len(), 1))?;
            let weighted = out.broadcast_mul(&rw)?;
            ys = ys.index_add(&index, &weighted, 0)?;
        }
        if layer_idx < self.last_experts.len() {
            self.last_experts[layer_idx] = active;
        }

        cur_moe = ys.reshape((b_size, seq_len, hidden_dim))?;
        if let Some(n) = &post_ffw_norm_2 {
            cur_moe = n.forward(&cur_moe)?;
        }
        let out = (cur_mlp + cur_moe)?;
        self.prof.combine += t_combine.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Gating → Top-K → expert DMA from `experts.pack` → weighted combine.
    fn forward_moe(
        &mut self,
        layer_idx: usize,
        router: &QMatMul,
        n_expert_used: usize,
        use_gelu: bool,
        xs: &Tensor,
    ) -> Result<Tensor> {
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        let router_logits = self.compute.qmatmul(router, &xs_flat)?;
        let routing = ops::softmax_last_dim(&router_logits)?;
        let routing_vec = routing.to_vec2::<f32>()?;

        // Apply optional agent affinity: boost hinted experts slightly.
        let hints = &self.expert_prefetch_hints;

        let mut top_x: Vec<Vec<u32>> = vec![Vec::new(); routing_vec.first().map(|r| r.len()).unwrap_or(0)];
        let mut selected_rws: Vec<Vec<f32>> = vec![Vec::new(); top_x.len()];

        for (row_idx, rw) in routing_vec.iter().enumerate() {
            let mut dst: Vec<u32> = (0..rw.len() as u32).collect();
            dst.sort_by(|&i, &j| {
                let mut wi = rw[i as usize];
                let mut wj = rw[j as usize];
                if hints.contains(&(i as usize)) {
                    wi *= 1.05;
                }
                if hints.contains(&(j as usize)) {
                    wj *= 1.05;
                }
                wj.total_cmp(&wi)
            });
            let mut sum = 0f32;
            for &expert_idx in dst.iter().take(n_expert_used) {
                sum += rw[expert_idx as usize];
            }
            let norm = if sum > 0.0 { sum } else { 1.0 };
            for &expert_idx in dst.iter().take(n_expert_used) {
                let expert_idx = expert_idx as usize;
                top_x[expert_idx].push(row_idx as u32);
                selected_rws[expert_idx].push(rw[expert_idx] / norm);
            }
        }

        let mut ys = xs_flat.zeros_like()?;

        let active: Vec<usize> = top_x
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if v.is_empty() { None } else { Some(i) })
            .collect();

        let jobs = self.collect_moe_jobs(
            layer_idx,
            &active,
            &top_x,
            &selected_rws,
            &xs_flat,
            use_gelu,
        )?;
        let outs = run_moe_jobs_parallel(&self.compute, &jobs)?;
        for ((_expert_id, _mlp, index, rws, _indexed), out) in jobs.into_iter().zip(outs) {
            let rw = Tensor::new(rws.as_slice(), &self.device)?.reshape((rws.len(), 1))?;
            let weighted = out.broadcast_mul(&rw)?;
            ys = ys.index_add(&index, &weighted, 0)?;
        }
        if layer_idx < self.last_experts.len() {
            self.last_experts[layer_idx] = active;
        }

        Ok(ys.reshape((b_size, seq_len, hidden_dim))?)
    }

    /// Top-K expert MLPs with NVMe reads overlapped by compute: while one batch of
    /// missing experts is DMA'd, the experts already in RAM (cache hits, then the
    /// previous batch) run on the CPU. Returns jobs and outputs in matching order.
    fn run_moe_pipelined(
        &mut self,
        layer_idx: usize,
        active: &[usize],
        top_x: &[Vec<u32>],
        selected_rws: &[Vec<f32>],
        xs_flat: &Tensor,
        use_gelu: bool,
    ) -> Result<(Vec<MoeJob>, Vec<Tensor>)> {
        let t_start = Instant::now();
        let mut io_wait = 0f64;
        let mut ready: Vec<MoeJob> = Vec::new();
        let mut misses: Vec<usize> = Vec::new();
        for &expert_id in active {
            if top_x[expert_id].is_empty() {
                continue;
            }
            if self.expert_cache.contains((layer_idx, expert_id)) {
                if let Some(mlp) = self.expert_cache.get((layer_idx, expert_id)) {
                    mlp.warm_expert_gpu(&self.compute);
                    ready.push(make_moe_job(
                        expert_id,
                        mlp,
                        top_x,
                        selected_rws,
                        xs_flat,
                        &self.device,
                    )?);
                    continue;
                }
            }
            misses.push(expert_id);
        }

        let mut jobs: Vec<MoeJob> = Vec::with_capacity(active.len());
        let mut outs: Vec<Tensor> = Vec::with_capacity(active.len());
        if !misses.is_empty() {
            self.wait_expert_dma()?;
            let per_batch = {
                let rt = self
                    .moe_runtime
                    .as_ref()
                    .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
                rt.ring.len().min(rt.reader.batch_capacity()).max(1)
            };
            let mut plans = Vec::with_capacity(misses.len());
            {
                let rt = self
                    .moe_runtime
                    .as_ref()
                    .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
                for &eid in &misses {
                    let plan = rt.packed.plan(layer_idx, eid).ok_or_else(|| {
                        AppError::msg(format!("missing expert plan layer={layer_idx} expert={eid}"))
                    })?;
                    plans.push(plan.clone());
                }
            }

            // Reader thread: batched DMA → materialize → channel. The compute side
            // runs cache hits first, then whatever has arrived, so cores stay busy.
            let compute = &self.compute;
            let device = &self.device;
            let rt = self
                .moe_runtime
                .as_mut()
                .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
            let (tx, rx) = std::sync::mpsc::channel::<Result<(usize, usize, Mlp)>>();
            let mut loaded: Vec<(usize, usize, Mlp)> = Vec::with_capacity(misses.len());
            let scope_res = std::thread::scope(|scope| -> Result<()> {
                let MoeRuntime { ring, reader, .. } = &mut *rt;
                let plans_ref = &plans;
                let misses_ref = &misses;
                scope.spawn(move || {
                    for (chunk_idx, chunk) in misses_ref.chunks(per_batch).enumerate() {
                        let base = chunk_idx * per_batch;
                        let chunk_plans = &plans_ref[base..base + chunk.len()];
                        let reqs: Vec<_> = ring
                            .slots_mut()
                            .iter_mut()
                            .zip(chunk_plans.iter())
                            .map(|(buf, p)| (buf, p.read_offset, p.read_len))
                            .collect();
                        if let Err(e) = reader.read_batch(reqs) {
                            let _ = tx.send(Err(e.into()));
                            return;
                        }
                        for (slot, (&eid, plan)) in chunk.iter().zip(chunk_plans).enumerate() {
                            let built = ring.get(slot).map_err(AppError::from).and_then(|buf| {
                                materialize_expert_mlp(plan, buf.as_slice(), device, use_gelu)
                            });
                            let msg = built.map(|mlp| (eid, plan.read_len, mlp));
                            let failed = msg.is_err();
                            if tx.send(msg).is_err() || failed {
                                return;
                            }
                        }
                    }
                });

                let mut pending = std::mem::take(&mut ready);
                let mut received = 0usize;
                loop {
                    if !pending.is_empty() {
                        let batch_outs = run_moe_jobs_parallel(compute, &pending)?;
                        outs.extend(batch_outs);
                        jobs.extend(std::mem::take(&mut pending));
                    }
                    if received == misses.len() {
                        break;
                    }
                    let t_wait = Instant::now();
                    let first = rx
                        .recv()
                        .map_err(|_| AppError::msg("expert reader stopped early"))??;
                    io_wait += t_wait.elapsed().as_secs_f64();
                    let mut arrived = vec![first];
                    while let Ok(next) = rx.try_recv() {
                        arrived.push(next?);
                    }
                    for (eid, read_len, mlp) in arrived {
                        received += 1;
                        pending.push(make_moe_job(
                            eid,
                            mlp.clone_handles(),
                            top_x,
                            selected_rws,
                            xs_flat,
                            device,
                        )?);
                        loaded.push((eid, read_len, mlp));
                    }
                }
                Ok(())
            });
            scope_res?;

            let last_chunk_start = ((misses.len() - 1) / per_batch) * per_batch;
            for (slot, &eid) in misses[last_chunk_start..].iter().enumerate() {
                if let Some(entry) = rt.slot_expert.get_mut(slot) {
                    *entry = Some((layer_idx, eid));
                }
            }
            for (eid, read_len, mlp) in loaded {
                mlp.warm_expert_gpu(&self.compute);
                self.cache_expert((layer_idx, eid), &mlp, read_len);
                self.expert_cache.misses = self.expert_cache.misses.saturating_add(1);
            }
        }
        outs.extend(run_moe_jobs_parallel(&self.compute, &ready)?);
        jobs.extend(ready);

        let total = t_start.elapsed().as_secs_f64();
        self.prof.expert_load += io_wait;
        self.prof.expert_compute += (total - io_wait).max(0.0);
        Ok((jobs, outs))
    }

    /// Read every non-cached expert of `active` with batched (concurrent) DMA and
    /// materialize them. Returns the loaded experts keyed by expert id.
    fn batch_load_misses(
        &mut self,
        layer_idx: usize,
        active: &[usize],
        use_gelu: bool,
    ) -> Result<HashMap<usize, Mlp>> {
        let mut loaded = HashMap::new();
        let misses: Vec<usize> = active
            .iter()
            .copied()
            .filter(|&e| !self.expert_cache.contains((layer_idx, e)))
            .collect();
        if misses.len() < 2 {
            return Ok(loaded);
        }
        let Some(rt) = self.moe_runtime.as_ref() else {
            return Ok(loaded);
        };
        let per_batch = rt.ring.len().min(rt.reader.batch_capacity()).max(1);
        self.wait_expert_dma()?;

        for chunk in misses.chunks(per_batch) {
            let rt = self
                .moe_runtime
                .as_mut()
                .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
            let mut plans = Vec::with_capacity(chunk.len());
            for &eid in chunk {
                let plan = rt.packed.plan(layer_idx, eid).ok_or_else(|| {
                    AppError::msg(format!("missing expert plan layer={layer_idx} expert={eid}"))
                })?;
                plans.push(plan.clone());
            }
            {
                let MoeRuntime { ring, reader, .. } = rt;
                let reqs: Vec<_> = ring
                    .slots_mut()
                    .iter_mut()
                    .zip(plans.iter())
                    .map(|(buf, p)| (buf, p.read_offset, p.read_len))
                    .collect();
                reader.read_batch(reqs)?;
            }
            for (slot, &eid) in chunk.iter().enumerate() {
                if let Some(entry) = rt.slot_expert.get_mut(slot) {
                    *entry = Some((layer_idx, eid));
                }
            }
            for (slot, &eid) in chunk.iter().enumerate() {
                let mlp = self.materialize_from_slot(layer_idx, eid, slot, &plans[slot], use_gelu)?;
                self.expert_cache.misses = self.expert_cache.misses.saturating_add(1);
                loaded.insert(eid, mlp);
            }
        }
        Ok(loaded)
    }

    fn collect_moe_jobs(
        &mut self,
        layer_idx: usize,
        active: &[usize],
        top_x: &[Vec<u32>],
        selected_rws: &[Vec<f32>],
        xs_flat: &Tensor,
        use_gelu: bool,
    ) -> Result<Vec<(usize, Mlp, Tensor, Vec<f32>, Tensor)>> {
        let n_slots = self
            .moe_runtime
            .as_ref()
            .map(|m| m.ring.len())
            .unwrap_or(2)
            .max(1);
        let mut preloaded = self.batch_load_misses(layer_idx, active, use_gelu)?;
        let mut jobs = Vec::with_capacity(active.len());
        for (ai, &expert_id) in active.iter().enumerate() {
            let slot = ai % n_slots;
            if let Some(&next_id) = active.get(ai + 1) {
                if !preloaded.contains_key(&next_id)
                    && !self.expert_cache.contains((layer_idx, next_id))
                {
                    let next_slot = (ai + 1) % n_slots;
                    self.start_dma_expert(layer_idx, next_id, next_slot)?;
                }
            }
            let mlp = match preloaded.remove(&expert_id) {
                Some(m) => m,
                None => self.load_expert_mlp(layer_idx, expert_id, slot, use_gelu)?,
            };
            let row_ids = &top_x[expert_id];
            if row_ids.is_empty() {
                continue;
            }
            let index = Tensor::new(row_ids.as_slice(), &self.device)?;
            let indexed = xs_flat.index_select(&index, 0)?;
            jobs.push((
                expert_id,
                mlp,
                index,
                selected_rws[expert_id].clone(),
                indexed,
            ));
        }
        Ok(jobs)
    }

    fn start_dma_expert(&mut self, layer_idx: usize, expert_id: usize, slot: usize) -> Result<()> {
        if self.expert_cache.contains((layer_idx, expert_id)) {
            return Ok(());
        }
        let rt = self
            .moe_runtime
            .as_mut()
            .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
        if rt.slot_expert.get(slot).copied().flatten() == Some((layer_idx, expert_id)) {
            return Ok(());
        }
        if rt.pending == Some((slot, layer_idx, expert_id)) {
            return Ok(());
        }
        self.wait_expert_dma()?;
        let rt = self
            .moe_runtime
            .as_mut()
            .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
        let plan = rt
            .packed
            .plan(layer_idx, expert_id)
            .ok_or_else(|| {
                AppError::msg(format!(
                    "missing expert plan layer={layer_idx} expert={expert_id}"
                ))
            })?
            .clone();
        let buf = rt.ring.get_mut(slot)?;
        rt.reader
            .submit_read(buf, slot, plan.read_offset, plan.read_len)?;
        rt.pending = Some((slot, layer_idx, expert_id));
        rt.slot_expert[slot] = None;
        Ok(())
    }

    fn wait_expert_dma(&mut self) -> Result<()> {
        let Some(rt) = self.moe_runtime.as_mut() else {
            return Ok(());
        };
        if rt.reader.has_in_flight() {
            rt.reader.wait_completion()?;
        }
        if let Some((slot, layer, expert)) = rt.pending.take() {
            if let Some(entry) = rt.slot_expert.get_mut(slot) {
                *entry = Some((layer, expert));
            }
        }
        Ok(())
    }

    fn load_expert_mlp(
        &mut self,
        layer_idx: usize,
        expert_id: usize,
        slot: usize,
        use_gelu: bool,
    ) -> Result<Mlp> {
        let key = (layer_idx, expert_id);
        if let Some(cached) = self.expert_cache.get(key) {
            // Re-warm: VRAM LRU may have evicted while the expert stayed in RAM.
            cached.warm_expert_gpu(&self.compute);
            return Ok(cached);
        }
        let already_resident = self
            .moe_runtime
            .as_ref()
            .and_then(|rt| rt.slot_expert.get(slot).copied().flatten())
            == Some(key)
            || self.moe_runtime.as_ref().and_then(|rt| rt.pending) == Some((slot, layer_idx, expert_id));
        if !already_resident {
            self.start_dma_expert(layer_idx, expert_id, slot)?;
        }
        self.wait_expert_dma()?;
        let rt = self
            .moe_runtime
            .as_ref()
            .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
        let plan = rt
            .packed
            .plan(layer_idx, expert_id)
            .ok_or_else(|| {
                AppError::msg(format!(
                    "missing expert plan layer={layer_idx} expert={expert_id}"
                ))
            })?
            .clone();
        self.materialize_from_slot(layer_idx, expert_id, slot, &plan, use_gelu)
    }

    /// Build an expert MLP from a filled ring slot, warm it, and insert into the RAM LRU.
    fn materialize_from_slot(
        &mut self,
        layer_idx: usize,
        expert_id: usize,
        slot: usize,
        plan: &ExpertDmaPlan,
        use_gelu: bool,
    ) -> Result<Mlp> {
        let key = (layer_idx, expert_id);
        let rt = self
            .moe_runtime
            .as_ref()
            .ok_or_else(|| AppError::msg("MoE runtime missing"))?;
        let dma = rt.ring.get(slot)?.as_slice();
        let mlp = materialize_expert_mlp(plan, dma, &self.device, use_gelu)?;
        // MUL_MAT_ID-style: keep Top-K expert weights in VRAM (unpinned LRU).
        mlp.warm_expert_gpu(&self.compute);
        self.cache_expert(key, &mlp, plan.read_len);
        Ok(mlp)
    }

    /// Insert a freshly loaded expert into the RAM LRU unless host memory is low.
    fn cache_expert(&mut self, key: (usize, usize), mlp: &Mlp, read_len: usize) {
        let expert_mib = read_len / (1024 * 1024) + 1;
        if self.expert_cache.will_grow() {
            // Memory pressure is often transient: skip growing now, retry on the next miss.
            if let Some(reason) = crate::sysmem::exhaustion_reason(expert_mib) {
                if !self.expert_cache.low_mem_warned {
                    self.expert_cache.low_mem_warned = true;
                    let (fill, _, _, _) = self.expert_cache.snapshot();
                    eprintln!(
                        "\nmemory: host RAM is nearly exhausted ({reason}) — expert cache paused at {fill}, resumes when memory frees up"
                    );
                }
                return;
            }
        }
        self.expert_cache.insert(key, mlp.clone_handles());
    }

    fn forward_attn(
        &mut self,
        layer_idx: usize,
        layer: &LayerLive,
        x: &Tensor,
        index_pos: usize,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _n_embd) = x.dims3()?;
        let n_head = self.map.head_count;
        let n_kv = self.map.head_count_kv_for_layer(layer_idx);
        let head_dim = self.map.head_dim_for_layer(layer_idx);
        let sliding = self.map.layer_sliding(layer_idx);
        let window = self.map.sliding_window.unwrap_or(0);

        let t_proj = Instant::now();
        let (q, k, v) = {
            let lora = self.lora.get(layer_idx);
            match &layer.wv {
                Some(wv) => {
                    // DeviceAct: one flatten + one fused Q/K/V submit (cuts attn fences).
                    #[cfg(feature = "vulkan")]
                    let triple = {
                        let act = crate::device::DeviceAct::from_tensor(x)?;
                        self.compute
                            .qmatmul_multi_act(&[&layer.wq, &layer.wk, wv], &act)?
                    };
                    #[cfg(not(feature = "vulkan"))]
                    let triple = self
                        .compute
                        .qmatmul_multi(&[&layer.wq, &layer.wk, wv], x)?;
                    let mut q = triple[0].clone();
                    let mut k = triple[1].clone();
                    let mut v = triple[2].clone();
                    if let Some(d) = lora.and_then(|l| l.q.as_ref()) {
                        q = (q + d.forward(x)?)?;
                    }
                    if let Some(d) = lora.and_then(|l| l.k.as_ref()) {
                        k = (k + d.forward(x)?)?;
                    }
                    if let Some(d) = lora.and_then(|l| l.v.as_ref()) {
                        v = (v + d.forward(x)?)?;
                    }
                    (q, k, v)
                }
                None => {
                    #[cfg(feature = "vulkan")]
                    let pair = {
                        let act = crate::device::DeviceAct::from_tensor(x)?;
                        self.compute
                            .qmatmul_multi_act(&[&layer.wq, &layer.wk], &act)?
                    };
                    #[cfg(not(feature = "vulkan"))]
                    let pair = self.compute.qmatmul_multi(&[&layer.wq, &layer.wk], x)?;
                    let mut q = pair[0].clone();
                    let mut k = pair[1].clone();
                    if let Some(d) = lora.and_then(|l| l.q.as_ref()) {
                        q = (q + d.forward(x)?)?;
                    }
                    if let Some(d) = lora.and_then(|l| l.k.as_ref()) {
                        k = (k + d.forward(x)?)?;
                    }
                    let v = k.clone(); // Gemma 4 attention_k_eq_v
                    (q, k, v)
                }
            }
        };

        self.prof.attn_proj += t_proj.elapsed().as_secs_f64();
        let mut q = q
            .reshape((b_sz, seq_len, n_head, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k
            .reshape((b_sz, seq_len, n_kv, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut v = v
            .reshape((b_sz, seq_len, n_kv, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // Gemma 3/4: QK-Norm before RoPE (replaces Gemma 2 attn softcap).
        if let Some(n) = &layer.attn_q_norm {
            q = n.forward(&q)?;
        }
        if let Some(n) = &layer.attn_k_norm {
            k = n.forward(&k)?;
        }
        // Gemma 4: V also gets RMSNorm (unparameterized) when present as separate proj.
        if self.map.is_gemma4() && layer.wv.is_some() {
            let v_f32 = if v.dtype() != DType::F32 {
                v.to_dtype(DType::F32)?
            } else {
                v
            };
            let ones = Tensor::ones(head_dim, DType::F32, &self.device)?;
            v = ops::rms_norm(&v_f32, &ones, self.map.rms_norm_eps as f32)?;
        }

        let (rope_cos, rope_sin) = if sliding {
            (
                self.cos_local.as_ref().unwrap_or(&self.cos),
                self.sin_local.as_ref().unwrap_or(&self.sin),
            )
        } else {
            (&self.cos, &self.sin)
        };
        let rope_dims = if sliding {
            None
        } else {
            self.map.rope_dim_global
        };
        let q = apply_rope_maybe_partial(
            &q,
            rope_cos,
            rope_sin,
            index_pos,
            self.map.is_gemma_family(),
            rope_dims,
        )?;
        let k = apply_rope_maybe_partial(
            &k,
            rope_cos,
            rope_sin,
            index_pos,
            self.map.is_gemma_family(),
            rope_dims,
        )?;

        let (k, v) = match &self.kv_cache[layer_idx] {
            None => (k, v),
            Some((_kc, _vc)) if index_pos == 0 => (k, v),
            Some((kc, vc)) => {
                let k = Tensor::cat(&[kc, &k], 2)?;
                let v = Tensor::cat(&[vc, &v], 2)?;
                (k, v)
            }
        };

        // Attend over everything held; the mask enforces causality and the sliding
        // window using absolute positions (cache may start after position 0).
        let kv_len = k.dim(2)?;
        let query_offset = kv_len.checked_sub(seq_len).ok_or_else(|| {
            AppError::msg(format!("layer {layer_idx}: kv_len {kv_len} < seq_len {seq_len}"))
        })?;
        let layer_window = if sliding { window } else { 0 };
        let mask = self.attn_mask(seq_len, query_offset, layer_window)?;

        // Sliding layers: retain window + slack positions (slack allows rollback).
        let retain = window.saturating_add(SLIDING_KV_SLACK);
        if sliding && window > 0 && kv_len > retain {
            let start = kv_len - retain;
            self.kv_cache[layer_idx] =
                Some((k.narrow(2, start, retain)?, v.narrow(2, start, retain)?));
        } else {
            self.kv_cache[layer_idx] = Some((k.clone(), v.clone()));
        }

        let k = repeat_kv(k, n_head / n_kv.max(1))?;
        let v = repeat_kv(v, n_head / n_kv.max(1))?;

        let scale = self
            .map
            .attention_scale
            .unwrap_or(1.0 / (head_dim as f64).sqrt());
        let mut att = (q.matmul(&k.t()?)? * scale)?;
        // Gemma 2 softcap only when present (Gemma 3/4 use QK-Norm instead).
        if let Some(sc) = self.map.attn_logit_softcapping {
            att = ((att / sc)?.tanh()? * sc)?;
        }
        let att = match mask {
            None => att,
            Some(ref m) => {
                let m = m.broadcast_as(att.shape())?;
                let on_true = self.neg_inf.broadcast_as(att.shape())?;
                m.where_cond(&on_true, &att)?
            }
        };
        // Softmax stays on Candle (f32). Standalone Softmax GPU + H2D/D2H is a net
        // loss for decode attention; shader remains for future fused QKᵀ/AV graphs.
        let att = ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y
            .transpose(1, 2)?
            .reshape(&[b_sz, seq_len, n_head * head_dim])?;
        let lora = self.lora.get(layer_idx);
        let t_o = Instant::now();
        let out = qmm(&self.compute, &layer.wo, lora.and_then(|l| l.o.as_ref()), &y)?;
        self.prof.attn_proj += t_o.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Causal (+ optional sliding-window) mask of shape `(t, query_offset + t)`.
    ///
    /// Query row `a` sits at key index `query_offset + a`. Value `1` = masked (-inf).
    /// Returns `None` when nothing would be masked (plain decode step).
    fn attn_mask(&mut self, t: usize, query_offset: usize, window: usize) -> Result<Option<Tensor>> {
        if !mask_needed(t, query_offset, window) {
            return Ok(None);
        }
        let key = (t, query_offset, window);
        if let Some(m) = self.masks.get(&key) {
            return Ok(Some(m.clone()));
        }
        let kv_len = query_offset + t;
        let data = build_mask(t, query_offset, window);
        let mask = Tensor::from_slice(&data, (t, kv_len), &self.device)?;
        if self.masks.len() >= MASK_CACHE_MAX {
            self.masks.clear();
        }
        self.masks.insert(key, mask.clone());
        Ok(Some(mask))
    }

    /// I/O wait vs compute ratio — >1 means still I/O bound.
    pub fn io_compute_ratio(&self) -> f64 {
        if self.avg_compute_us < 1.0 {
            return 0.0;
        }
        self.avg_wait_us / self.avg_compute_us
    }
}

fn choose_hot_layers(
    n_layers: usize,
    layer_bytes: usize,
    budget_mib: usize,
    override_hot: Option<usize>,
    adapter_resident_bytes: usize,
    expert_ring_bytes: usize,
    always_resident_bytes: usize,
) -> usize {
    if let Some(h) = override_hot {
        return h.min(n_layers);
    }
    if n_layers == 0 || layer_bytes == 0 {
        return 0;
    }
    let budget = budget_mib.saturating_mul(1024 * 1024);
    // Reserve two prefetch slots + ~512 MiB headroom (KV / runtime) + adapter + MoE ring
    // + always-resident emb/lm_head.
    let reserve = layer_bytes
        .saturating_mul(2)
        .saturating_add(512 * 1024 * 1024)
        .saturating_add(adapter_resident_bytes)
        .saturating_add(expert_ring_bytes)
        .saturating_add(always_resident_bytes);
    let hot_budget = budget.saturating_sub(reserve);
    let by_ram = hot_budget / layer_bytes;
    // Keep as many layers resident as the RAM budget allows. The old hard
    // cap of 8 forced NVMe streaming on small models (e.g. gemma2:2b) and
    // dominated latency even when --ram-mib had headroom.
    by_ram.min(n_layers)
}

/// How many MoE experts to keep materialized in RAM under `--ram-mib`.
fn choose_expert_cache_cap(
    budget_mib: usize,
    always_resident_bytes: usize,
    hot_count: usize,
    layer_bytes: usize,
    expert_slot_bytes: usize,
    has_moe: bool,
) -> usize {
    if !has_moe || expert_slot_bytes == 0 {
        return 1;
    }
    let budget = budget_mib.saturating_mul(1024 * 1024);
    let pinned = always_resident_bytes
        .saturating_add(hot_count.saturating_mul(layer_bytes))
        .saturating_add(512 * 1024 * 1024)
        .saturating_add(expert_slot_bytes.saturating_mul(8));
    let spare = budget.saturating_sub(pinned);
    // Leave ~2 GiB OS/KV headroom inside the spare.
    let for_cache = spare.saturating_sub(2 * 1024 * 1024 * 1024);
    let cap = for_cache / expert_slot_bytes;
    cap.clamp(64, 2048)
}

fn warm_layer_q4k(compute: &ComputeContext, layer: &LayerLive) {
    if !compute.weight_cached(&layer.wq) {
        compute.warm_q4k(&layer.wq);
    }
    if !compute.weight_cached(&layer.wk) {
        compute.warm_q4k(&layer.wk);
    }
    if let Some(ref wv) = layer.wv {
        if !compute.weight_cached(wv) {
            compute.warm_q4k(wv);
        }
    }
    if !compute.weight_cached(&layer.wo) {
        compute.warm_q4k(&layer.wo);
    }
    match &layer.ff {
        FeedForward::Dense(mlp) => mlp.warm_q4k(compute),
        FeedForward::MoE {
            router, shared, ..
        } => {
            if !compute.weight_cached(router) {
                compute.warm_q4k(router);
            }
            if let Some(s) = shared {
                s.warm_q4k(compute);
            }
        }
    }
}

/// `(expert_id, mlp, row index, routing weights, gathered activation rows)`.
type MoeJob = (usize, Mlp, Tensor, Vec<f32>, Tensor);

fn make_moe_job(
    expert_id: usize,
    mlp: Mlp,
    top_x: &[Vec<u32>],
    selected_rws: &[Vec<f32>],
    xs_flat: &Tensor,
    device: &Device,
) -> Result<MoeJob> {
    let row_ids = &top_x[expert_id];
    let index = Tensor::new(row_ids.as_slice(), device)?;
    let indexed = xs_flat.index_select(&index, 0)?;
    Ok((expert_id, mlp, index, selected_rws[expert_id].clone(), indexed))
}

fn run_moe_jobs_parallel(
    compute: &ComputeContext,
    jobs: &[(usize, Mlp, Tensor, Vec<f32>, Tensor)],
) -> Result<Vec<Tensor>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }

    // Fuse Q4_K gate/up on GPU when warmed; Q8_0 downs stay parallel CPU.
    if let Some(outs) = try_moe_jobs_fused_gpu(compute, jobs)? {
        return Ok(outs);
    }

    if jobs.len() == 1 {
        let (_, mlp, _, _, indexed) = &jobs[0];
        return Ok(vec![mlp.forward(compute, indexed, None)?]);
    }
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(jobs.len());
        for (_, mlp, _, _, indexed) in jobs {
            joins.push(scope.spawn(move || mlp.forward(compute, indexed, None)));
        }
        let mut outs = Vec::with_capacity(joins.len());
        for join in joins {
            let piece = join
                .join()
                .map_err(|_| AppError::msg("MoE expert worker panicked"))?;
            outs.push(piece?);
        }
        Ok(outs)
    })
}

/// Fuse Top-K expert gate/up when all share the same indexed activation.
fn try_moe_jobs_fused_gpu(
    compute: &ComputeContext,
    jobs: &[(usize, Mlp, Tensor, Vec<f32>, Tensor)],
) -> Result<Option<Vec<Tensor>>> {
    if jobs.len() < 2 {
        return Ok(None);
    }
    // Same token rows ⇒ same activation (decode Top-K; rare identical prefill subsets).
    let first_idx = jobs[0].2.to_vec1::<u32>().ok();
    let Some(ref first_rows) = first_idx else {
        return Ok(None);
    };
    let shared = jobs.iter().all(|(_, _, index, _, _)| {
        index
            .to_vec1::<u32>()
            .ok()
            .map(|rows| rows == *first_rows)
            .unwrap_or(false)
    });
    if !shared {
        return Ok(None);
    }
    // Gate/up must be VRAM-cached (Q4_K). Downs are often Q8_0 → CPU.
    let gate_up_gpu = jobs.iter().all(|(_, mlp, _, _, _)| {
        compute.weight_cached(&mlp.gate) && compute.weight_cached(&mlp.up)
    });
    if !gate_up_gpu {
        return Ok(None);
    }
    let xs = &jobs[0].4;
    let n = jobs.len();
    let mut gate_up_ws: Vec<&QMatMul> = Vec::with_capacity(n * 2);
    for (_, mlp, _, _, _) in jobs {
        gate_up_ws.push(&mlp.gate);
    }
    for (_, mlp, _, _, _) in jobs {
        gate_up_ws.push(&mlp.up);
    }
    #[cfg(feature = "vulkan")]
    let gate_ups = {
        let act = crate::device::DeviceAct::from_tensor(xs)?;
        compute.qmatmul_multi_act(&gate_up_ws, &act)?
    };
    #[cfg(not(feature = "vulkan"))]
    let gate_ups = compute.qmatmul_multi(&gate_up_ws, xs)?;
    let gates = &gate_ups[..n];
    let ups = &gate_ups[n..];
    let mut mids = Vec::with_capacity(n);
    for (i, (_, mlp, _, _, _)) in jobs.iter().enumerate() {
        let lhs = if mlp.use_gelu {
            gates[i].gelu()?
        } else {
            candle_nn::ops::silu(&gates[i])?
        };
        mids.push((lhs * &ups[i])?);
    }

    let downs_gpu = jobs
        .iter()
        .all(|(_, mlp, _, _, _)| compute.weight_cached(&mlp.down));
    // Phase 14.3: fused Q8_0 downs when microbench won and ≥4 experts (warmed by caller).
    if downs_gpu && n >= 4 {
        let down_pairs: Vec<(&QMatMul, &Tensor)> = jobs
            .iter()
            .zip(mids.iter())
            .map(|((_, mlp, _, _, _), mid)| (&mlp.down, mid))
            .collect();
        match compute.qmatmul_multi_xs(&down_pairs) {
            Ok(outs) => return Ok(Some(outs)),
            Err(e) => {
                let msg = e.to_string();
                if !msg.starts_with("vulkan-skip:") {
                    eprintln!("warning: fused Q8_0 downs fell back to CPU ({e})");
                }
            }
        }
    }

    // Parallel CPU downs (Q8_0 on Gemma4 Q4_K_M, or GPU path skipped).
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(n);
        for (i, (_, mlp, _, _, _)) in jobs.iter().enumerate() {
            let mid = &mids[i];
            let down = &mlp.down;
            joins.push(scope.spawn(move || -> Result<Tensor> { Ok(down.forward(mid)?) }));
        }
        let mut outs = Vec::with_capacity(joins.len());
        for join in joins {
            let piece = join
                .join()
                .map_err(|_| AppError::msg("MoE down worker panicked"))?;
            outs.push(piece?);
        }
        Ok(Some(outs))
    })
}

fn try_tensor<'a>(plan: &'a LayerDmaPlan, suffix: &str) -> Option<&'a TensorLoc> {
    let name = format!("blk.{}.{}", plan.index, suffix);
    plan.tensors.iter().find(|t| t.name == name)
}

fn require_tensor<'a>(plan: &'a LayerDmaPlan, suffix: &str) -> Result<&'a TensorLoc> {
    try_tensor(plan, suffix).ok_or_else(|| {
        AppError::msg(format!(
            "missing tensor blk.{}.{}",
            plan.index, suffix
        ))
    })
}

fn build_layer_live(
    map: &GgufLayerMap,
    plan: &LayerDmaPlan,
    dma: &[u8],
    device: &Device,
) -> Result<LayerLive> {
    let gemma = map.is_gemma_family();
    let q = |suffix: &str| -> Result<QTensor> {
        let loc = require_tensor(plan, suffix)?;
        Ok(qtensor_from_loc(loc, dma, device)?)
    };
    let opt_q = |suffix: &str| -> Result<Option<QTensor>> {
        match try_tensor(plan, suffix) {
            Some(loc) => Ok(Some(qtensor_from_loc(loc, dma, device)?)),
            None => Ok(None),
        }
    };
    let opt_norm = |suffix: &str| -> Result<Option<Norm>> {
        match try_tensor(plan, suffix) {
            Some(loc) => Ok(Some(Norm::from_qtensor(
                qtensor_from_loc(loc, dma, device)?,
                map.rms_norm_eps,
            )?)),
            None => Ok(None),
        }
    };

    let ff = if try_tensor(plan, "ffn_gate_inp.weight").is_some() {
        let n_used = map
            .moe
            .as_ref()
            .map(|m| m.expert_used_count)
            .unwrap_or(2);
        let gemma4 = map.is_gemma4()
            || map
                .moe
                .as_ref()
                .map(|m| m.family == crate::io::moe::MoeFamily::Gemma4)
                .unwrap_or(false);
        let shared = if try_tensor(plan, "ffn_gate.weight").is_some() {
            Some(Mlp {
                gate: QMatMul::from_qtensor(q("ffn_gate.weight")?)?,
                down: QMatMul::from_qtensor(q("ffn_down.weight")?)?,
                up: QMatMul::from_qtensor(q("ffn_up.weight")?)?,
                use_gelu: gemma,
            })
        } else {
            None
        };
        let router_scale = match try_tensor(plan, "ffn_gate_inp.scale") {
            Some(loc) => {
                let t = qtensor_from_loc(loc, dma, device)?.dequantize(device)?;
                Some(t)
            }
            None => None,
        };
        let expert_down_scales = match try_tensor(plan, "ffn_down_exps.scale") {
            Some(loc) => {
                let t = qtensor_from_loc(loc, dma, device)?.dequantize(device)?;
                Some(t.flatten_all()?.to_vec1::<f32>()?)
            }
            None => None,
        };
        FeedForward::MoE {
            router: QMatMul::from_qtensor(q("ffn_gate_inp.weight")?)?,
            router_scale,
            shared,
            pre_ffw_norm_2: opt_norm("pre_ffw_norm_2.weight")?,
            post_ffw_norm_1: opt_norm("post_ffw_norm_1.weight")?,
            post_ffw_norm_2: opt_norm("post_ffw_norm_2.weight")?,
            expert_down_scales,
            n_expert_used: n_used,
            use_gelu: gemma,
            gemma4_router: gemma4,
        }
    } else if try_tensor(plan, "ffn_gate.weight").is_some() {
        FeedForward::Dense(Mlp {
            gate: QMatMul::from_qtensor(q("ffn_gate.weight")?)?,
            down: QMatMul::from_qtensor(q("ffn_down.weight")?)?,
            up: QMatMul::from_qtensor(q("ffn_up.weight")?)?,
            use_gelu: gemma,
        })
    } else {
        return Err(AppError::msg(format!(
            "layer {} has neither dense FFN nor MoE router (ffn_gate / ffn_gate_inp)",
            plan.index
        )));
    };

    let wv = match opt_q("attn_v.weight")? {
        Some(t) => Some(QMatMul::from_qtensor(t)?),
        None => None,
    };
    let layer_output_scale = match try_tensor(plan, "layer_output_scale.weight") {
        Some(loc) => {
            let t = qtensor_from_loc(loc, dma, device)?.dequantize(device)?;
            Some(t)
        }
        None => None,
    };

    Ok(LayerLive {
        wq: QMatMul::from_qtensor(q("attn_q.weight")?)?,
        wk: QMatMul::from_qtensor(q("attn_k.weight")?)?,
        wv,
        wo: QMatMul::from_qtensor(q("attn_output.weight")?)?,
        attn_norm: Norm::from_qtensor(q("attn_norm.weight")?, map.rms_norm_eps)?,
        ffn_norm: Norm::from_qtensor(q("ffn_norm.weight")?, map.rms_norm_eps)?,
        post_attention_norm: opt_norm("post_attention_norm.weight")?,
        post_ffw_norm: opt_norm("post_ffw_norm.weight")?,
        attn_q_norm: opt_norm("attn_q_norm.weight")?,
        attn_k_norm: opt_norm("attn_k_norm.weight")?,
        layer_output_scale,
        ff,
    })
}

fn materialize_layer(
    plan: &LayerDmaPlan,
    dma: &[u8],
    map: &GgufLayerMap,
    device: &Device,
) -> Result<LayerLive> {
    build_layer_live(map, plan, dma, device)
}

fn materialize_expert_mlp(
    plan: &ExpertDmaPlan,
    dma: &[u8],
    device: &Device,
    use_gelu: bool,
) -> Result<Mlp> {
    let find = |role: &str| -> Result<&TensorLoc> {
        let suffix = format!("ffn_{role}.{}.weight", plan.expert_id);
        plan.tensors
            .iter()
            .find(|t| t.name.ends_with(&suffix) || t.name.contains(&format!("ffn_{role}.")))
            .or_else(|| {
                // Packed names are canonical `blk.L.ffn_ROLE.E.weight`.
                let full = format!("blk.{}.ffn_{}.{}.weight", plan.layer_index, role, plan.expert_id);
                plan.tensors.iter().find(|t| t.name == full)
            })
            .ok_or_else(|| {
                AppError::msg(format!(
                    "expert L{} E{} missing ffn_{role}",
                    plan.layer_index, plan.expert_id
                ))
            })
    };
    let gate = QMatMul::from_qtensor(qtensor_from_loc(find("gate")?, dma, device)?)?;
    let up = QMatMul::from_qtensor(qtensor_from_loc(find("up")?, dma, device)?)?;
    let down = QMatMul::from_qtensor(qtensor_from_loc(find("down")?, dma, device)?)?;
    Ok(Mlp {
        gate,
        up,
        down,
        use_gelu,
    })
}

fn find_hot<'a>(hot: &'a [TensorLoc], name: &str) -> Result<&'a TensorLoc> {
    hot.iter()
        .find(|t| t.name == name)
        .ok_or_else(|| AppError::msg(format!("missing hot tensor {name}")))
}

fn read_tensor_from_file(
    file: &mut File,
    loc: &TensorLoc,
    device: &Device,
) -> Result<QTensor> {
    let mut raw = vec![0u8; loc.size_bytes];
    file.seek(SeekFrom::Start(loc.abs_offset))?;
    file.read_exact(&mut raw)?;
    Ok(ggml_file::qtensor_from_ggml(
        loc.dtype,
        &raw,
        loc.shape.clone(),
        device,
    )?)
}

/// Rows dequantized per chunk in [`dequantize_rows_f16`] (bounds the f32 scratch).
const DEQUANT_CHUNK_ROWS: usize = 4096;

/// Dequantize a 2-D `[rows, cols]` QTensor to F16 chunk by chunk.
///
/// Candle's CPU `dequantize_f16` materializes the full F32 tensor first (2× the F16
/// size); for a 262k-vocab embedding that transient alone is ~3 GiB.
fn dequantize_rows_f16(q: &QTensor, device: &Device) -> Result<Tensor> {
    let dims = q.shape().dims().to_vec();
    let [rows, cols] = dims.as_slice() else {
        return Ok(q.dequantize(device)?.to_dtype(DType::F16)?);
    };
    let (rows, cols) = (*rows, *cols);
    let dtype = q.dtype();
    let block = dtype.block_size();
    if rows == 0 || block == 0 || cols % block != 0 {
        return Ok(q.dequantize(device)?.to_dtype(DType::F16)?);
    }
    let bytes_per_row = cols / block * dtype.type_size();
    let raw = q.data()?;
    if raw.len() != rows * bytes_per_row {
        return Ok(q.dequantize(device)?.to_dtype(DType::F16)?);
    }
    let dst = Tensor::zeros((rows, cols), DType::F16, device)?;
    let mut start = 0usize;
    while start < rows {
        let n = DEQUANT_CHUNK_ROWS.min(rows - start);
        let bytes = &raw[start * bytes_per_row..(start + n) * bytes_per_row];
        let chunk_q = ggml_file::qtensor_from_ggml(dtype, bytes, vec![n, cols], device)?;
        let chunk = chunk_q.dequantize(device)?.to_dtype(DType::F16)?;
        dst.slice_set(&chunk, 0, start)?;
        start += n;
    }
    Ok(dst)
}

fn precompute_rope(head_dim: usize, freq_base: f32, device: &Device) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx = Tensor::arange(0u32, MAX_SEQ_LEN as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((MAX_SEQ_LEN, 1))?;
    let idx_theta = idx.matmul(&theta.reshape((1, theta.elem_count()))?)?;
    Ok((idx_theta.cos()?, idx_theta.sin()?))
}

#[allow(dead_code)]
fn apply_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    index_pos: usize,
    neox: bool,
) -> Result<Tensor> {
    apply_rope_maybe_partial(x, cos, sin, index_pos, neox, None)
}

fn apply_rope_maybe_partial(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    index_pos: usize,
    neox: bool,
    partial_dims: Option<usize>,
) -> Result<Tensor> {
    let (_b, _h, seq_len, head_dim) = x.dims4()?;
    let cos = cos.narrow(0, index_pos, seq_len)?.contiguous()?;
    let sin = sin.narrow(0, index_pos, seq_len)?.contiguous()?;
    let x = x.contiguous()?;
    let n_rot = partial_dims.unwrap_or(head_dim).min(head_dim);
    if n_rot == 0 {
        return Ok(x);
    }
    if n_rot == head_dim {
        // Gemma / Gemma2: rotate-half (Neox) RoPE; llama-family: interleaved.
        if neox {
            Ok(candle_nn::rotary_emb::rope(&x, &cos, &sin)?)
        } else {
            Ok(candle_nn::rotary_emb::rope_i(&x, &cos, &sin)?)
        }
    } else {
        // Partial RoPE (Gemma 4 global): rotate first `n_rot` dims only.
        let x_rot = x.narrow(3, 0, n_rot)?.contiguous()?;
        let x_pass = x.narrow(3, n_rot, head_dim - n_rot)?;
        let n_freq = n_rot / 2;
        let cos_use = cos
            .narrow(1, 0, n_freq.min(cos.dim(1)?))?
            .contiguous()?;
        let sin_use = sin
            .narrow(1, 0, n_freq.min(sin.dim(1)?))?
            .contiguous()?;
        let rotated = if neox {
            candle_nn::rotary_emb::rope(&x_rot, &cos_use, &sin_use)?
        } else {
            candle_nn::rotary_emb::rope_i(&x_rot, &cos_use, &sin_use)?
        };
        Ok(Tensor::cat(&[&rotated, &x_pass], 3)?)
    }
}

fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep <= 1 {
        return Ok(x);
    }
    let (b, n_kv, s, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, s, d))?
        .reshape((b, n_kv * n_rep, s, d))?)
}

fn eos_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    const CANDIDATES: &[&str] = &[
        "<|endoftext|>",
        "</s>",
        "<|eot_id|>",
        "<|end|>",
        "<end_of_turn>",
        "<|im_end|>",
        "<turn|>",
        "<eos>",
    ];
    let mut ids = Vec::new();
    for c in CANDIDATES {
        if let Some(id) = tokenizer.token_to_id(c) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

fn prepare_logits(logits: Tensor) -> Result<Tensor> {
    let mut logits = logits.squeeze(0)?;
    if logits.dims().len() > 1 {
        let last = logits.dim(0)? - 1;
        logits = logits.get(last)?;
    }
    Ok(logits.clamp(-100.0, 100.0)?)
}

/// Whether any key must be masked for `t` queries ending at the last key.
fn mask_needed(t: usize, query_offset: usize, window: usize) -> bool {
    if t > 1 {
        return true;
    }
    // Single query at key index `query_offset`: only the window can mask key 0.
    window > 0 && query_offset >= window
}

/// Row-major `(t, query_offset + t)` mask; `1` = masked.
fn build_mask(t: usize, query_offset: usize, window: usize) -> Vec<u8> {
    let kv_len = query_offset + t;
    let mut data = Vec::with_capacity(t * kv_len);
    for a in 0..t {
        let q = query_offset + a;
        for b in 0..kv_len {
            let future = b > q;
            let out_of_window = window > 0 && b + window <= q;
            data.push(u8::from(future || out_of_window));
        }
    }
    data
}

fn logits_to_vec(logits: &Tensor) -> Result<Vec<f32>> {
    Ok(logits.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

fn emit_token(
    tokenizer: &Tokenizer,
    token: u32,
    generated: &mut String,
    on_token: &mut impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    let piece = tokenizer
        .decode(&[token], true)
        .map_err(|e| AppError::msg(format!("decode: {e}")))?;
    on_token(&piece)?;
    generated.push_str(&piece);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_mlp() -> Mlp {
        let dev = Device::Cpu;
        let w = Tensor::zeros((4, 4), DType::F32, &dev).unwrap();
        Mlp {
            gate: QMatMul::Tensor(w.clone()),
            up: QMatMul::Tensor(w.clone()),
            down: QMatMul::Tensor(w),
            use_gelu: false,
        }
    }

    #[test]
    fn expert_lru_evicts_least_recently_used_first() {
        let mut lru = ExpertLru::new(8);
        for e in 0..4 {
            lru.insert((0, e), tiny_mlp());
        }
        assert!(lru.get((0, 0)).is_some());
        assert_eq!(lru.evict_oldest(2), 2);
        assert!(!lru.contains((0, 1)));
        assert!(!lru.contains((0, 2)));
        assert!(lru.contains((0, 0)));
        assert!(lru.contains((0, 3)));
        assert_eq!(lru.evict_oldest(10), 2);
        assert_eq!(lru.snapshot().0, 0);
    }

    #[test]
    fn prefill_mask_matches_square_causal() {
        // offset 0 → classic lower-triangular causal mask.
        let m = build_mask(3, 0, 0);
        assert_eq!(m, vec![0, 1, 1, 0, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn suffix_prefill_sees_cached_prefix() {
        // 2 cached keys + 2 new queries: row0 → keys 0..=2, row1 → keys 0..=3.
        let m = build_mask(2, 2, 0);
        assert_eq!(m, vec![0, 0, 0, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn sliding_window_masks_old_keys() {
        // single query at key 4, window 2 → only keys 3,4 visible.
        assert!(mask_needed(1, 4, 2));
        assert_eq!(build_mask(1, 4, 2), vec![1, 1, 1, 0, 0]);
    }

    #[test]
    fn decode_without_window_needs_no_mask() {
        assert!(!mask_needed(1, 100, 0));
        assert!(!mask_needed(1, 3, 8));
        assert!(mask_needed(2, 0, 0));
    }

    #[test]
    fn chunked_f16_dequant_matches_full() {
        use candle_core::quantized::GgmlDType;
        let device = Device::Cpu;
        let rows = DEQUANT_CHUNK_ROWS + 37;
        let cols = 256;
        let src = Tensor::arange(0f32, (rows * cols) as f32, &device)
            .unwrap()
            .affine(1e-4, -10.0)
            .unwrap()
            .reshape((rows, cols))
            .unwrap();
        let q = QTensor::quantize(&src, GgmlDType::Q4K).unwrap();
        let full = q.dequantize(&device).unwrap().to_dtype(DType::F16).unwrap();
        let chunked = dequantize_rows_f16(&q, &device).unwrap();
        assert_eq!(chunked.dims(), full.dims());
        let diff = (chunked.to_dtype(DType::F32).unwrap() - full.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff, 0.0);
    }

    #[test]
    fn hybrid_arch_support() {
        assert!(supports_architecture("llama"));
        assert!(supports_architecture("Gemma3"));
        assert!(!supports_architecture("qwen2"));
        assert!(!supports_architecture("phi3"));
    }
}
