//! Host memory probing for automatic inference RAM budgets.

use std::fs;

/// Used when `/proc/meminfo` is unavailable or unparsable.
const FALLBACK_BUDGET_MIB: usize = 4096;
/// Never plan below this (prefetch slots + runtime need some room).
const MIN_BUDGET_MIB: usize = 1024;
/// Always leave at least this much for the OS / page cache / other apps.
const MIN_HEADROOM_MIB: usize = 2048;
/// Process memory outside the weight budget (KV cache, activations, tokenizer,
/// allocator slack); measured ≈700 MiB on gemma4 26B-A4B.
const RUNTIME_OVERHEAD_MIB: usize = 768;

/// Read `MemAvailable` from `/proc/meminfo` in MiB.
pub fn available_mib() -> Option<usize> {
    let text = match fs::read_to_string("/proc/meminfo") {
        Ok(t) => t,
        Err(_) => return None,
    };
    parse_mem_available_mib(&text)
}

fn parse_mem_available_mib(meminfo: &str) -> Option<usize> {
    parse_field_mib(meminfo, "MemAvailable:")
}

/// `(SwapTotal, SwapFree)` in MiB.
fn swap_mib() -> Option<(usize, usize)> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    let total = parse_field_mib(&text, "SwapTotal:")?;
    let free = parse_field_mib(&text, "SwapFree:")?;
    Some((total, free))
}

/// Free swap below `SwapTotal / SWAP_RESERVE_DIVISOR` is left to other apps
/// (up to 90 % of swap may be used while the kernel pages out cold data).
const SWAP_RESERVE_DIVISOR: usize = 10;

/// Swap (often in-RAM zram) is down to the share reserved for other apps: the
/// inference process must not push the system any further into swap.
fn swap_low() -> bool {
    match swap_mib() {
        Some((total, free)) => is_swap_low(total, free),
        None => false,
    }
}

fn is_swap_low(total_mib: usize, free_mib: usize) -> bool {
    total_mib > 0 && free_mib < total_mib / SWAP_RESERVE_DIVISOR
}

/// MemAvailable that must stay free right now (doubled while swap is low).
fn required_available_mib(swap_is_low: bool) -> usize {
    if swap_is_low {
        MIN_HEADROOM_MIB * 2
    } else {
        MIN_HEADROOM_MIB
    }
}

/// Memory-pressure stall share (`some avg10`, %) above which we give RAM back.
const PSI_SHED_PERCENT: f32 = 10.0;
/// Stall share below which the system is calm enough to let caches grow.
const PSI_CALM_PERCENT: f32 = 2.0;
/// Growth of our own swapped-out pages (MiB per check) that triggers shedding:
/// a cached expert sitting in swap is slower than re-reading it from NVMe.
const SELF_SWAP_SHED_MIB: usize = 64;
/// Extra MemAvailable (beyond the floor) required before caches may grow.
const GROW_MARGIN_MIB: usize = 512;
/// Caches may grow only while free swap is at least `SwapTotal / this`: growth
/// pushes other apps' cold pages into swap, so stop well before the reserve.
const GROW_SWAP_FREE_DIVISOR: usize = 4;
/// Without that swap room, caches may still grow while MemAvailable exceeds the
/// floor by this much: swap can no longer absorb a sudden demand, so the
/// cushion has to be real free RAM.
const GROW_MARGIN_NO_SWAP_MIB: usize = 4096;

/// One snapshot of the signals the memory governor acts on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemSignals {
    pub avail_mib: usize,
    pub swap_total_mib: usize,
    pub swap_free_mib: usize,
    /// `/proc/pressure/memory` `some avg10` (0 when PSI is unavailable).
    pub psi_some_avg10: f32,
    /// This process's swapped-out memory (`VmSwap`).
    pub self_swap_mib: usize,
    /// This process's resident memory (`VmRSS`).
    pub self_rss_mib: usize,
    /// Free room under the tightest cgroup memory limit, if any.
    pub cgroup_room_mib: Option<usize>,
}

/// What the inference process should do with its elastic memory (expert cache,
/// hot layers) right now.
#[derive(Debug, Clone, PartialEq)]
pub enum MemAction {
    /// Calm system with spare RAM: caches may grow.
    Grow,
    Hold,
    /// Give back about this many MiB, for the stated reason. `soft` sheds
    /// (stall average, MemAvailable) may not be relieved by our freeing at all —
    /// e.g. swap held by other apps — so callers rate-limit them and stop when
    /// they prove futile. Hard sheds (our pages swapped, cgroup limit) always act.
    Shed {
        mib: usize,
        reason: String,
        soft: bool,
    },
}

pub fn read_signals() -> Option<MemSignals> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let avail_mib = parse_field_mib(&meminfo, "MemAvailable:")?;
    let swap_total_mib = parse_field_mib(&meminfo, "SwapTotal:").unwrap_or(0);
    let swap_free_mib = parse_field_mib(&meminfo, "SwapFree:").unwrap_or(0);
    let psi_some_avg10 = fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|t| parse_psi_some_avg10(&t))
        .unwrap_or(0.0);
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let self_swap_mib = parse_field_mib(&status, "VmSwap:").unwrap_or(0);
    let self_rss_mib = parse_field_mib(&status, "VmRSS:").unwrap_or(0);
    let cgroup_room_mib = cgroup_limit().map(|c| c.room_mib);
    Some(MemSignals {
        avail_mib,
        swap_total_mib,
        swap_free_mib,
        psi_some_avg10,
        self_swap_mib,
        self_rss_mib,
        cgroup_room_mib,
    })
}

/// `some avg10=5.38 avg60=…` → 5.38
fn parse_psi_some_avg10(text: &str) -> Option<f32> {
    let line = text.lines().find(|l| l.starts_with("some "))?;
    let field = line.split_whitespace().find(|f| f.starts_with("avg10="))?;
    field.trim_start_matches("avg10=").parse::<f32>().ok()
}

/// Decide grow / hold / shed from the current signals and our previous `VmSwap`.
pub fn decide(s: &MemSignals, prev_self_swap_mib: usize) -> MemAction {
    if let Some(room) = s.cgroup_room_mib {
        if room < CGROUP_SLACK_MIB {
            return MemAction::Shed {
                mib: CGROUP_SLACK_MIB - room,
                reason: format!("cgroup limit has {room} MiB free"),
                soft: false,
            };
        }
    }
    let low = is_swap_low(s.swap_total_mib, s.swap_free_mib);
    let required = required_available_mib(low);
    if s.avail_mib < required {
        let note = if low {
            format!(", swap free {}/{} MiB", s.swap_free_mib, s.swap_total_mib)
        } else {
            String::new()
        };
        return MemAction::Shed {
            mib: required - s.avail_mib,
            reason: format!("MemAvailable {} MiB < {required} MiB{note}", s.avail_mib),
            soft: true,
        };
    }
    let self_swap_growth = s.self_swap_mib.saturating_sub(prev_self_swap_mib);
    if self_swap_growth >= SELF_SWAP_SHED_MIB {
        return MemAction::Shed {
            mib: self_swap_growth,
            reason: format!("{self_swap_growth} MiB of our cache was swapped out"),
            soft: false,
        };
    }
    if s.psi_some_avg10 >= PSI_SHED_PERCENT {
        return MemAction::Shed {
            mib: MIN_HEADROOM_MIB / 4,
            reason: format!("memory pressure stalls {:.1}%", s.psi_some_avg10),
            soft: true,
        };
    }
    let swap_roomy = s.swap_total_mib == 0
        || s.swap_free_mib >= s.swap_total_mib / GROW_SWAP_FREE_DIVISOR;
    let margin = if swap_roomy {
        GROW_MARGIN_MIB
    } else {
        GROW_MARGIN_NO_SWAP_MIB
    };
    let calm = s.psi_some_avg10 < PSI_CALM_PERCENT && self_swap_growth == 0;
    if calm && s.avail_mib >= required + margin {
        return MemAction::Grow;
    }
    MemAction::Hold
}

fn parse_field_mib(meminfo: &str, field: &str) -> Option<usize> {
    for line in meminfo.lines() {
        let Some(rest) = line.strip_prefix(field) else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let value: u64 = match parts.next() {
            Some(v) => match v.parse() {
                Ok(n) => n,
                Err(_) => return None,
            },
            None => return None,
        };
        let unit = parts.next().unwrap_or("kB");
        if unit != "kB" {
            return None;
        }
        let mib = value / 1024;
        return usize::try_from(mib).ok();
    }
    None
}

/// Root of the cgroup v2 hierarchy.
const CGROUP_ROOT: &str = "/sys/fs/cgroup";
/// Keep this far below a cgroup `memory.high` so the kernel never throttles us.
const CGROUP_SLACK_MIB: usize = 256;

/// Memory limit imposed on this process by its cgroup v2 ancestors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupLimit {
    /// Tightest `memory.high` / `memory.max` among ancestors (MiB).
    pub limit_mib: usize,
    /// Free room under that limit right now (limit − `memory.current`, MiB).
    pub room_mib: usize,
}

/// Parse a cgroup memory file value: a byte count, or `max` (no limit → `None`).
fn parse_cgroup_bytes(text: &str) -> Option<u64> {
    let value = text.trim();
    if value == "max" {
        return None;
    }
    value.parse::<u64>().ok()
}

/// Relative cgroup v2 path from `/proc/self/cgroup` contents (`0::/path`).
fn parse_self_cgroup_path(text: &str) -> Option<String> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            return Some(rest.to_string());
        }
    }
    None
}

fn read_cgroup_bytes(dir: &std::path::Path, file: &str) -> Option<u64> {
    let text = fs::read_to_string(dir.join(file)).ok()?;
    parse_cgroup_bytes(&text)
}

/// The tightest cgroup memory limit on this process, if any ancestor sets one.
///
/// Desktop sessions may cap a terminal's scope (e.g. `memory.high` ≈ 2 GB):
/// beyond it the kernel reclaims our pages into swap even though the host has
/// free RAM, so the budget must fit inside the cgroup, not just `MemAvailable`.
pub fn cgroup_limit() -> Option<CgroupLimit> {
    let self_cgroup = fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = parse_self_cgroup_path(&self_cgroup)?;
    let root = std::path::Path::new(CGROUP_ROOT);
    let mut dir = root.join(rel.trim_start_matches('/'));
    let mut best: Option<CgroupLimit> = None;
    while dir.starts_with(root) && dir != root {
        let high = read_cgroup_bytes(&dir, "memory.high");
        let max = read_cgroup_bytes(&dir, "memory.max");
        let limit = match (high, max) {
            (Some(h), Some(m)) => Some(h.min(m)),
            (Some(h), None) => Some(h),
            (None, Some(m)) => Some(m),
            (None, None) => None,
        };
        if let Some(limit_bytes) = limit {
            let current = read_cgroup_bytes(&dir, "memory.current").unwrap_or(0);
            let limit_mib = usize::try_from(limit_bytes / (1024 * 1024)).unwrap_or(usize::MAX);
            let room_bytes = limit_bytes.saturating_sub(current);
            let room_mib = usize::try_from(room_bytes / (1024 * 1024)).unwrap_or(usize::MAX);
            let candidate = CgroupLimit {
                limit_mib,
                room_mib,
            };
            best = match best {
                Some(b) if b.room_mib <= candidate.room_mib => Some(b),
                _ => Some(candidate),
            };
        }
        match dir.parent() {
            Some(p) => dir = p.to_path_buf(),
            None => break,
        }
    }
    best
}

/// `Some(reason)` when `MemAvailable` minus `need_mib` would fall below the OS
/// headroom (doubled while swap is nearly full), or `need_mib` no longer fits
/// under the cgroup memory limit.
/// Unknown memory state (no `/proc/meminfo`) is treated as not low.
pub fn exhaustion_reason(need_mib: usize) -> Option<String> {
    if let Some(cg) = cgroup_limit() {
        if cg.room_mib < need_mib.saturating_add(CGROUP_SLACK_MIB) {
            let path = fs::read_to_string("/proc/self/cgroup")
                .ok()
                .and_then(|t| parse_self_cgroup_path(&t))
                .unwrap_or_else(|| "?".to_string());
            return Some(format!(
                "cgroup limit {} MiB has {} MiB free, need {need_mib} MiB; cgroup {path}",
                cg.limit_mib, cg.room_mib
            ));
        }
    }
    let swap_is_low = swap_low();
    let headroom = required_available_mib(swap_is_low);
    match available_mib() {
        Some(avail) if avail < need_mib.saturating_add(headroom) => Some(format!(
            "MemAvailable {avail} MiB < need {need_mib} MiB + headroom {headroom} MiB{}",
            if swap_is_low { " (swap reserve for other apps reached)" } else { "" }
        )),
        _ => None,
    }
}

/// Automatic RAM budget and what constrained it.
#[derive(Debug, Clone, Copy)]
pub struct AutoBudget {
    pub mib: usize,
    /// Set when the cgroup limit (not host memory) decided the budget.
    pub cgroup: Option<CgroupLimit>,
}

/// RAM budget for weights + caches when the user did not pass `--ram-mib`.
///
/// Leaves max(2 GiB, 1/3 of available) for the rest of the system — 1/2 while
/// swap is nearly full — and subtracts the runtime overhead that lives outside
/// the weight budget. `MemAvailable` also counts file pages that running apps
/// still need, so a thinner margin thrashes in practice. The result is further
/// capped to fit under this process's cgroup memory limit.
pub fn auto_ram_budget() -> AutoBudget {
    let host = match available_mib() {
        Some(avail) => budget_from_available(avail, swap_low()),
        None => FALLBACK_BUDGET_MIB,
    };
    match cgroup_limit() {
        Some(cg) => {
            let cg_budget = budget_from_cgroup_room(cg.room_mib);
            if cg_budget < host {
                AutoBudget {
                    mib: cg_budget,
                    cgroup: Some(cg),
                }
            } else {
                AutoBudget {
                    mib: host,
                    cgroup: None,
                }
            }
        }
        None => AutoBudget {
            mib: host,
            cgroup: None,
        },
    }
}

fn budget_from_cgroup_room(room_mib: usize) -> usize {
    room_mib
        .saturating_sub(RUNTIME_OVERHEAD_MIB)
        .saturating_sub(CGROUP_SLACK_MIB)
        .max(MIN_BUDGET_MIB)
}

fn budget_from_available(avail_mib: usize, swap_is_low: bool) -> usize {
    let divisor = if swap_is_low { 2 } else { 3 };
    let headroom = (avail_mib / divisor).max(MIN_HEADROOM_MIB);
    avail_mib
        .saturating_sub(headroom)
        .saturating_sub(RUNTIME_OVERHEAD_MIB)
        .max(MIN_BUDGET_MIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mem_available() {
        let text = "MemTotal:       32768000 kB\nMemFree:  100 kB\nMemAvailable:   16777216 kB\n";
        assert_eq!(parse_mem_available_mib(text), Some(16384));
    }

    #[test]
    fn missing_field_is_none() {
        assert_eq!(parse_mem_available_mib("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn budget_keeps_headroom() {
        assert_eq!(budget_from_available(12000, false), 12000 - 4000 - 768);
        assert_eq!(budget_from_available(4096, false), 4096 - 2048 - 768);
        assert_eq!(budget_from_available(1000, false), MIN_BUDGET_MIB);
        assert_eq!(budget_from_available(12000, true), 12000 - 6000 - 768);
    }

    fn calm() -> MemSignals {
        MemSignals {
            avail_mib: 8000,
            swap_total_mib: 8192,
            swap_free_mib: 8192,
            psi_some_avg10: 0.0,
            self_swap_mib: 0,
            self_rss_mib: 0,
            cgroup_room_mib: None,
        }
    }

    #[test]
    fn governor_grows_when_calm_and_sheds_on_pressure() {
        assert_eq!(decide(&calm(), 0), MemAction::Grow);

        let mut s = calm();
        s.psi_some_avg10 = 5.0;
        assert_eq!(decide(&s, 0), MemAction::Hold);
        s.psi_some_avg10 = 12.0;
        assert!(matches!(decide(&s, 0), MemAction::Shed { .. }));

        let mut s = calm();
        s.self_swap_mib = 100;
        assert!(matches!(decide(&s, 0), MemAction::Shed { mib: 100, .. }));
        assert_eq!(decide(&s, 100), MemAction::Grow);

        let mut s = calm();
        s.avail_mib = 1500;
        assert!(matches!(decide(&s, 0), MemAction::Shed { mib: 548, .. }));

        let mut s = calm();
        s.swap_free_mib = 2048;
        assert_eq!(decide(&s, 0), MemAction::Grow);
        s.swap_free_mib = 2047;
        assert_eq!(decide(&s, 0), MemAction::Grow);
        s.avail_mib = 2048 + 4095;
        assert_eq!(decide(&s, 0), MemAction::Hold);
        s.swap_free_mib = 500;
        s.avail_mib = 4096 + 4096;
        assert_eq!(decide(&s, 0), MemAction::Grow);
        s.avail_mib = 4096 + 4095;
        assert_eq!(decide(&s, 0), MemAction::Hold);
        s.avail_mib = 8000;
        s.avail_mib = 3000;
        assert!(matches!(decide(&s, 0), MemAction::Shed { mib: 1096, .. }));

        let mut s = calm();
        s.cgroup_room_mib = Some(100);
        assert!(matches!(decide(&s, 0), MemAction::Shed { mib: 156, .. }));
    }

    #[test]
    fn parses_psi_line() {
        let text = "some avg10=5.38 avg60=11.90 avg300=5.07 total=1\nfull avg10=5.08 avg60=1 avg300=1 total=1\n";
        assert_eq!(parse_psi_some_avg10(text), Some(5.38));
        assert_eq!(parse_psi_some_avg10(""), None);
    }

    #[test]
    fn swap_reserve_is_a_tenth() {
        assert!(!is_swap_low(8190, 8190));
        assert!(!is_swap_low(8190, 819));
        assert!(is_swap_low(8190, 818));
        assert!(!is_swap_low(0, 0));
        assert_eq!(required_available_mib(false), MIN_HEADROOM_MIB);
        assert_eq!(required_available_mib(true), MIN_HEADROOM_MIB * 2);
    }

    #[test]
    fn parses_cgroup_values() {
        assert_eq!(parse_cgroup_bytes("max\n"), None);
        assert_eq!(parse_cgroup_bytes("2097152000\n"), Some(2_097_152_000));
        assert_eq!(parse_cgroup_bytes("garbage"), None);
    }

    #[test]
    fn parses_self_cgroup_v2_path() {
        let text = "0::/user.slice/app.slice/app-org.kde.konsole-1.scope/tab(2).scope\n";
        assert_eq!(
            parse_self_cgroup_path(text).as_deref(),
            Some("/user.slice/app.slice/app-org.kde.konsole-1.scope/tab(2).scope")
        );
        assert_eq!(parse_self_cgroup_path("1:name=systemd:/x\n"), None);
    }

    #[test]
    fn cgroup_budget_leaves_overhead_and_slack() {
        assert_eq!(budget_from_cgroup_room(8000), 8000 - 768 - 256);
        assert_eq!(budget_from_cgroup_room(1500), MIN_BUDGET_MIB);
    }
}
