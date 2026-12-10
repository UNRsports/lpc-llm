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

/// Swap (often in-RAM zram) is nearly full, so the kernel has nowhere left to
/// page anonymous memory and starts thrashing file pages instead.
fn swap_exhausted() -> bool {
    match swap_mib() {
        Some((total, free)) => total > 0 && free < total / 10,
        None => false,
    }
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
    let swap_full = swap_exhausted();
    let headroom = if swap_full {
        MIN_HEADROOM_MIB * 2
    } else {
        MIN_HEADROOM_MIB
    };
    match available_mib() {
        Some(avail) if avail < need_mib.saturating_add(headroom) => Some(format!(
            "MemAvailable {avail} MiB < need {need_mib} MiB + headroom {headroom} MiB{}",
            if swap_full { " (swap nearly full)" } else { "" }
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
        Some(avail) => budget_from_available(avail, swap_exhausted()),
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

fn budget_from_available(avail_mib: usize, swap_exhausted: bool) -> usize {
    let divisor = if swap_exhausted { 2 } else { 3 };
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
