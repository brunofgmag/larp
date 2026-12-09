//! HDR10 presentation (`LARP_HDR=1`): queries the host display's HDR luminance
//! via `IDXGIOutput6::GetDesc1` for `XDisplayTryEnableHdrMode` and configures
//! the swap chain color space (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
//!
//! Ported from Darner (`host/hdr.rs`, GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

const fn pack_surface(f: DXGI_FORMAT, cs: DXGI_COLOR_SPACE_TYPE) -> u64 { ((f.0 as u32 as u64) << 32) | (cs.0 as u32 as u64) }
static SWAP_CHAIN_SURFACE: AtomicU64 = AtomicU64::new(pack_surface(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709));

/// Whether HDR10 output was opted in via `LARP_HDR=1`.
pub fn hdr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_HDR").is_ok_and(|v| asked_on(&v))
            || std::env::var("DARNER_HDR").is_ok_and(|v| asked_on(&v))
    })
}

/// Whether a `LARP_HDR` value asks for HDR10: `1`, the spaces around it
/// left out (a cmd line's `set LARP_HDR=1 && ...` leaves `1 `, which kept
/// HDR off with nothing said), as `LARP_HDR_PAPER_WHITE` is read.
fn asked_on(value: &str) -> bool {
    value.trim() == "1"
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::asked_on;

    #[test]
    fn hdr_is_asked_for_by_1_with_spaces_around_it() {
        // `set LARP_HDR=1 && larp.exe ...` in cmd leaves `1 `.
        for v in ["1", "1 ", " 1", "\t1\r\n"] {
            assert!(asked_on(v), "{v:?} asks for HDR");
        }
        for v in ["", "0", " 0 ", "10", "on"] {
            assert!(!asked_on(v), "{v:?} does not");
        }
    }
}

pub fn swap_chain_surface() -> (DXGI_FORMAT, DXGI_COLOR_SPACE_TYPE) {
    let raw = SWAP_CHAIN_SURFACE.load(Ordering::Relaxed);
    (DXGI_FORMAT((raw >> 32) as i32), DXGI_COLOR_SPACE_TYPE(raw as i32))
}
pub fn swap_chain_color_space() -> DXGI_COLOR_SPACE_TYPE { swap_chain_surface().1 }
pub fn is_hdr10_pq(format: DXGI_FORMAT, cs: DXGI_COLOR_SPACE_TYPE) -> bool {
    format == DXGI_FORMAT_R10G10B10A2_UNORM && cs == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
}

/// Whether the swap chain is currently presenting in HDR10 (PQ / BT.2020).
pub fn hdr_active() -> bool {
    let (f, cs) = swap_chain_surface();
    is_hdr10_pq(f, cs)
}

/// SDR UI paper white brightness in nits on an HDR10 output (`LARP_HDR_PAPER_WHITE`, 80..=500, default 150).
pub fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    *NITS.get_or_init(|| {
        std::env::var("LARP_HDR_PAPER_WHITE")
            .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(150.0)
            .clamp(80.0, 500.0)
    })
}

fn output_desc() -> Option<DXGI_OUTPUT_DESC1> {
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let output = adapter.EnumOutputs(0).ok()?;
        let output6: IDXGIOutput6 = output.cast().ok()?;
        output6.GetDesc1().ok()
    }
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when
/// `LARP_HDR=1` and the Windows display is in HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    static INFO: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *INFO.get_or_init(|| {
        if !hdr_enabled() {
            return None;
        }
        let Some(d) = output_desc() else {
            tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
            return None;
        };
        tracing::info!(
            color_space = d.ColorSpace.0,
            min_nits = d.MinLuminance,
            max_nits = d.MaxLuminance,
            max_full_nits = d.MaxFullFrameLuminance,
            "HDR display output queried via DXGI"
        );
        if d.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
            tracing::warn!(
                color_space = d.ColorSpace.0,
                "HDR: Windows display is not in HDR mode; falling back to SDR"
            );
            return None;
        }
        let override_max = std::env::var("LARP_HDR_MAX_NITS")
            .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .map(|n| n.clamp(200.0, 10_000.0));
        let min = if d.MinLuminance > 0.0 && d.MinLuminance.is_finite() {
            d.MinLuminance
        } else {
            0.001
        };
        let mut max = if d.MaxLuminance > 100.0 && d.MaxLuminance.is_finite() {
            d.MaxLuminance
        } else {
            1000.0
        };
        let mut max_full = if d.MaxFullFrameLuminance > 100.0 && d.MaxFullFrameLuminance.is_finite() {
            d.MaxFullFrameLuminance
        } else {
            max
        };
        if let Some(m) = override_max {
            max = m;
            max_full = max_full.min(m);
        }
        Some([min, max, max_full])
    })
}

pub(crate) fn negotiate_swap_chain_surface(format: DXGI_FORMAT, display_hdr10: bool, mut set_cs: impl FnMut(DXGI_COLOR_SPACE_TYPE) -> bool) -> (DXGI_FORMAT, DXGI_COLOR_SPACE_TYPE) {
    let cs = if format == DXGI_FORMAT_R16G16B16A16_FLOAT { DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 }
    else if display_hdr10 && format == DXGI_FORMAT_R10G10B10A2_UNORM && set_cs(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) { return (format, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020); }
    else { DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 };
    let _ = set_cs(cs);
    (format, cs)
}
#[cfg(test)]
pub(crate) fn swap_chain_surface_raw() -> u64 { SWAP_CHAIN_SURFACE.load(Ordering::Relaxed) }
#[cfg(test)]
pub(crate) fn restore_swap_chain_surface_raw(raw: u64) { SWAP_CHAIN_SURFACE.store(raw, Ordering::Relaxed); }

/// Configures the swap chain color space for HDR10 when `LARP_HDR=1` is active
/// and the back buffer is 10-bit (`DXGI_FORMAT_R10G10B10A2_UNORM`).
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let _ = apply_swap_chain_with(swap_chain, format, display_info().is_some());
}

pub(crate) fn apply_swap_chain_with(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT, display_hdr10: bool) -> (DXGI_FORMAT, DXGI_COLOR_SPACE_TYPE) {
    let want_hdr = display_hdr10 && format == DXGI_FORMAT_R10G10B10A2_UNORM;
    // SAFETY: live DXGI swap chain.
    let (fmt, cs) = negotiate_swap_chain_surface(format, display_hdr10, |c| unsafe { swap_chain.SetColorSpace1(c) }.is_ok());
    SWAP_CHAIN_SURFACE.store(pack_surface(fmt, cs), Ordering::Relaxed);
    let ok = cs == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    if want_hdr {
        if ok {
            tracing::info!("swap chain: HDR10 (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) active");
        } else {
            tracing::warn!("swap chain: SetColorSpace1(HDR10) failed; presenting SDR");
        }
    }
    (fmt, cs)
}
