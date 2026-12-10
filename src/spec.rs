//! Model-free speculative decoding helpers (prompt-lookup / n-gram drafts).
//!
//! Drafts are verified by the target model in one forward pass; acceptance uses
//! speculative sampling for a deterministic (one-hot) draft distribution:
//! accept draft `d` with probability `p(d)`, otherwise resample from `p` with
//! `d` removed. The emitted token distribution is identical to plain sampling.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::error::{AppError, Result};

/// Longest / shortest suffix n-gram tried when looking up a draft.
pub const NGRAM_MAX: usize = 4;
pub const NGRAM_MIN: usize = 2;

const DRAFT_LEN_INITIAL: usize = 4;
const DRAFT_LEN_MIN: usize = 1;
/// Keep below the hybrid sliding-window KV slack so rejected drafts can roll back.
pub const DRAFT_LEN_MAX: usize = 10;
/// Plain decode steps to run before speculation pays off (and after a losing streak).
const CALIBRATION_STEPS: usize = 2;
const COOLDOWN_STEPS: usize = 32;
const GAIN_WINDOW: usize = 4;
const EMA_ALPHA: f64 = 0.3;

/// Draft up to `k` tokens by matching the longest recent suffix n-gram in `tokens`.
pub fn ngram_draft(tokens: &[u32], k: usize) -> Vec<u32> {
    if k == 0 {
        return Vec::new();
    }
    let len = tokens.len();
    for n in (NGRAM_MIN..=NGRAM_MAX).rev() {
        if len <= n {
            continue;
        }
        let pattern = &tokens[len - n..];
        // Search earlier occurrences, most recent first (exclude the suffix itself).
        let mut start = len - n;
        while start > 0 {
            start -= 1;
            if &tokens[start..start + n] == pattern {
                let from = start + n;
                let to = (from + k).min(len);
                if from < to {
                    return tokens[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Outcome of verifying one draft token against target logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Accept,
    Replace(u32),
}

/// Temperature sampler shared by plain and speculative decode.
pub struct Sampler {
    rng: StdRng,
    temperature: f64,
}

impl Sampler {
    pub fn new(seed: u64, temperature: f64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            temperature,
        }
    }

    fn greedy(&self) -> bool {
        !(self.temperature > 1e-7)
    }

    pub fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        if logits.is_empty() {
            return Err(AppError::msg("sampler: empty logits"));
        }
        if self.greedy() {
            return Ok(argmax(logits));
        }
        let probs = softmax_with_temperature(logits, self.temperature);
        Ok(self.draw(&probs))
    }

    pub fn verify(&mut self, logits: &[f32], draft: u32) -> Result<Verdict> {
        if logits.is_empty() {
            return Err(AppError::msg("sampler: empty logits"));
        }
        let d = draft as usize;
        if d >= logits.len() {
            return Ok(Verdict::Replace(self.sample(logits)?));
        }
        if self.greedy() {
            let best = argmax(logits);
            if best == draft {
                return Ok(Verdict::Accept);
            }
            return Ok(Verdict::Replace(best));
        }
        let mut probs = softmax_with_temperature(logits, self.temperature);
        let u: f32 = self.rng.random::<f32>();
        if u < probs[d] {
            return Ok(Verdict::Accept);
        }
        probs[d] = 0.0;
        let rest: f32 = probs.iter().sum();
        if !(rest > 0.0) {
            return Ok(Verdict::Accept);
        }
        Ok(Verdict::Replace(self.draw(&probs)))
    }

    /// Draw from (possibly unnormalized) non-negative weights.
    fn draw(&mut self, weights: &[f32]) -> u32 {
        let total: f32 = weights.iter().sum();
        let target = self.rng.random::<f32>() * total;
        let mut acc = 0f32;
        let mut last_nonzero = 0usize;
        for (i, &w) in weights.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            last_nonzero = i;
            acc += w;
            if target < acc {
                return i as u32;
            }
        }
        last_nonzero as u32
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

fn softmax_with_temperature(logits: &[f32], temperature: f64) -> Vec<f32> {
    let t = temperature as f32;
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut out: Vec<f32> = logits.iter().map(|&v| ((v - max_v) / t).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        for p in &mut out {
            *p /= sum;
        }
    }
    out
}

/// Self-tuning draft length + on/off gate (no user flags).
///
/// Measures wall time of plain single-token steps and of verify steps; if
/// speculation does not beat plain decode over a short window, it pauses for a
/// cooldown and then retries (context and cache state change over a session).
#[derive(Debug, Clone)]
pub struct SpecController {
    draft_len: usize,
    ema_plain_s: Option<f64>,
    plain_steps: usize,
    gain_sum: f64,
    gain_count: usize,
    cooldown: usize,
}

impl Default for SpecController {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecController {
    pub fn new() -> Self {
        Self {
            draft_len: DRAFT_LEN_INITIAL,
            ema_plain_s: None,
            plain_steps: 0,
            gain_sum: 0.0,
            gain_count: 0,
            cooldown: 0,
        }
    }

    /// Draft length to request for the next step (`0` = plain decode).
    pub fn next_draft_len(&mut self) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        if self.plain_steps < CALIBRATION_STEPS {
            return 0;
        }
        self.draft_len
    }

    pub fn record_plain(&mut self, secs: f64) {
        self.plain_steps += 1;
        self.ema_plain_s = Some(match self.ema_plain_s {
            Some(prev) => (1.0 - EMA_ALPHA) * prev + EMA_ALPHA * secs,
            None => secs,
        });
    }

    pub fn record_spec(&mut self, drafted: usize, accepted: usize, secs: f64) {
        if drafted == 0 {
            return;
        }
        if accepted == drafted {
            self.draft_len = (self.draft_len + 1).min(DRAFT_LEN_MAX);
        } else if accepted == 0 {
            self.draft_len = (self.draft_len / 2).max(DRAFT_LEN_MIN);
        } else if accepted * 2 < drafted {
            self.draft_len = self.draft_len.saturating_sub(1).max(DRAFT_LEN_MIN);
        }

        let Some(plain) = self.ema_plain_s else {
            return;
        };
        if !(secs > 0.0) {
            return;
        }
        let gain = (accepted as f64 + 1.0) * plain / secs;
        self.gain_sum += gain;
        self.gain_count += 1;
        if self.gain_count >= GAIN_WINDOW {
            let mean = self.gain_sum / self.gain_count as f64;
            self.gain_sum = 0.0;
            self.gain_count = 0;
            if mean < 1.0 {
                self.cooldown = COOLDOWN_STEPS;
                self.draft_len = DRAFT_LEN_INITIAL;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_finds_recent_continuation() {
        // ... 1 2 3 9 9 ... 1 2 3 → expect 9 9
        let toks = [5, 1, 2, 3, 9, 8, 7, 4, 1, 2, 3];
        assert_eq!(ngram_draft(&toks, 2), vec![9, 8]);
    }

    #[test]
    fn ngram_no_match() {
        let toks = [1, 2, 3, 4, 5];
        assert!(ngram_draft(&toks, 4).is_empty());
    }

    #[test]
    fn ngram_clips_at_end() {
        let toks = [7, 8, 7, 8];
        // suffix [7,8] matched at 0 → continuation [7,8] clipped to available.
        assert_eq!(ngram_draft(&toks, 5), vec![7, 8]);
    }

    #[test]
    fn greedy_verify() {
        let mut s = Sampler::new(1, 0.0);
        let logits = [0.0, 5.0, 1.0];
        assert_eq!(s.verify(&logits, 1).unwrap(), Verdict::Accept);
        assert_eq!(s.verify(&logits, 2).unwrap(), Verdict::Replace(1));
        assert_eq!(s.sample(&logits).unwrap(), 1);
    }

    #[test]
    fn replace_never_returns_rejected_draft() {
        let mut s = Sampler::new(7, 1.0);
        let logits = [1.0, 1.0, 1.0, 1.0];
        for _ in 0..200 {
            if let Verdict::Replace(t) = s.verify(&logits, 2).unwrap() {
                assert_ne!(t, 2);
            }
        }
    }

    #[test]
    fn speculative_sampling_preserves_distribution() {
        // Empirical check: verify(draft) then (on reject) replacement must match p.
        let logits = [2.0f32, 1.0, 0.0, -1.0];
        let p = softmax_with_temperature(&logits, 1.0);
        let mut s = Sampler::new(123, 1.0);
        let n = 200_000;
        let mut counts = [0usize; 4];
        for _ in 0..n {
            let tok = match s.verify(&logits, 1).unwrap() {
                Verdict::Accept => 1,
                Verdict::Replace(t) => t as usize,
            };
            counts[tok] += 1;
        }
        for i in 0..4 {
            let freq = counts[i] as f32 / n as f32;
            assert!((freq - p[i]).abs() < 0.01, "token {i}: {freq} vs {}", p[i]);
        }
    }

    #[test]
    fn controller_calibrates_then_drafts() {
        let mut c = SpecController::new();
        assert_eq!(c.next_draft_len(), 0);
        c.record_plain(0.1);
        assert_eq!(c.next_draft_len(), 0);
        c.record_plain(0.1);
        assert_eq!(c.next_draft_len(), DRAFT_LEN_INITIAL);
    }

    #[test]
    fn controller_backs_off_when_losing() {
        let mut c = SpecController::new();
        c.record_plain(0.1);
        c.record_plain(0.1);
        for _ in 0..GAIN_WINDOW {
            // nothing accepted and verify 3× slower than plain → gain 1/3
            c.record_spec(4, 0, 0.3);
        }
        assert_eq!(c.next_draft_len(), 0);
    }

    #[test]
    fn controller_grows_on_full_accept() {
        let mut c = SpecController::new();
        c.record_plain(0.1);
        c.record_plain(0.1);
        c.record_spec(4, 4, 0.12);
        assert_eq!(c.next_draft_len(), DRAFT_LEN_INITIAL + 1);
    }
}
