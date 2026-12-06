//! Monotonic time without system calls, for the search's hot loops.
//!
//! Under the arena's gVisor sandbox a clock read can be a trapped system call;
//! the native tree reads the clock several times per expansion (deadlines,
//! expander pacing, telemetry). This reads the CPU's counter instead:
//! `cntvct_el0` on aarch64 (frequency from `cntfrq_el0`) and the invariant TSC
//! on x86_64 (rate calibrated once against `Instant` over 20 ms).
//! `OBSCURO_FAST_CLOCK=0`, or any other architecture, uses `Instant`.

use std::sync::OnceLock;
use std::time::Instant;

struct Source {
    fast: bool,
    secs_per_tick: f64,
    base: Instant,
}

fn source() -> &'static Source {
    static S: OnceLock<Source> = OnceLock::new();
    S.get_or_init(|| {
        let base = Instant::now();
        let wanted = std::env::var("OBSCURO_FAST_CLOCK").map_or(true, |v| v != "0");
        match counter_rate(wanted) {
            Some(spt) if spt.is_finite() && spt > 0.0 => Source { fast: true, secs_per_tick: spt, base },
            _ => Source { fast: false, secs_per_tick: 1e-9, base },
        }
    })
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn counter() -> u64 {
    let v: u64;
    unsafe { std::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack)) };
    v
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn counter() -> u64 {
    unsafe { std::arch::x86_64::_rdtsc() }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn counter() -> u64 {
    0
}

#[cfg(target_arch = "aarch64")]
fn counter_rate(wanted: bool) -> Option<f64> {
    if !wanted {
        return None;
    }
    let f: u64;
    unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack)) };
    if f == 0 { None } else { Some(1.0 / f as f64) }
}

#[cfg(target_arch = "x86_64")]
fn counter_rate(wanted: bool) -> Option<f64> {
    if !wanted || !std::is_x86_feature_detected!("sse2") {
        return None;
    }
    let (i, c) = (Instant::now(), counter());
    while i.elapsed().as_secs_f64() < 0.02 {
        std::hint::spin_loop();
    }
    let (secs, ticks) = (i.elapsed().as_secs_f64(), counter().wrapping_sub(c));
    if ticks == 0 { None } else { Some(secs / ticks as f64) }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn counter_rate(_wanted: bool) -> Option<f64> {
    None
}

/// A point in time; `secs()` is the time since it, in seconds.
#[derive(Clone, Copy)]
pub(crate) struct FastInstant(u64);

impl FastInstant {
    #[inline]
    pub(crate) fn now() -> FastInstant {
        let s = source();
        if s.fast {
            FastInstant(counter())
        } else {
            FastInstant(s.base.elapsed().as_nanos() as u64)
        }
    }

    #[inline]
    pub(crate) fn secs(&self) -> f64 {
        let s = source();
        let now = if s.fast { counter() } else { s.base.elapsed().as_nanos() as u64 };
        now.saturating_sub(self.0) as f64 * s.secs_per_tick
    }
}

/// Whether the counter (rather than `Instant`) is in use (telemetry).
pub(crate) fn is_fast() -> bool {
    source().fast
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_tracks_instant() {
        let (a, i) = (FastInstant::now(), Instant::now());
        std::thread::sleep(std::time::Duration::from_millis(60));
        let (fast, slow) = (a.secs(), i.elapsed().as_secs_f64());
        assert!((fast - slow).abs() < 0.05 * slow + 0.002, "{fast} vs {slow}");
        assert!(a.secs() >= fast);
    }
}
