//! Single-strength rumble with the PS5 build's motor curve.
//!
//! Splits single-strength rumble using the PS5 build's DualSense motor curve
//! (`sub_8B31570`) instead of the Xbox motor curve (`0x1441c5e30`), and hands
//! the split pair to the title's two-motor emitter (`0x140c16170`).

use std::sync::atomic::{AtomicUsize, Ordering};

/// The single-strength emitter's table entry and the emitter in it.
const SLOT: usize = 0x619_4e18;
const SINGLE: usize = 0x41c_5e30;
/// The two-motor emitter and its object's table (as the Xbox emitter uses).
const DUAL: usize = 0xc1_6170;
const DUAL_TABLE: usize = 0x65b_4c68;

type Dual = extern "system" fn(*mut u8, usize, usize);

static BASE: AtomicUsize = AtomicUsize::new(0);

/// The PS5's split of strength `x`: `(large motor, target 0; small motor, target 1)`.
pub(super) fn split(x: f32) -> (f32, f32) {
    let v = if x.is_nan() || x < 0.0 {
        0.0
    } else {
        x.min(1.0)
    };
    if v == 0.0 {
        (0.0, 0.0)
    } else if v < 0.1 {
        (0.0, v * 5.833_333_5 + 0.416_666_7)
    } else if v < 0.9 {
        (v * 0.925 + 0.075, 0.0)
    } else {
        (v * 0.925 + 0.075, 1.0)
    }
}

extern "system" fn single(this: *const u8, arg: usize, sink: usize) {
    if sink == 0 || this.is_null() {
        return;
    }
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: `this` is the title's single-strength emitter object (+8 id, +0x10 strength).
    unsafe {
        let strength = std::ptr::read_unaligned(this.add(0x10) as *const f32);
        let (large, small) = split(strength);
        let mut dual = [0u8; 0x18];
        dual[..8].copy_from_slice(&(base + DUAL_TABLE).to_le_bytes());
        dual[8..12].copy_from_slice(&std::ptr::read_unaligned(this.add(8) as *const [u8; 4]));
        dual[0x10..0x14].copy_from_slice(&small.to_le_bytes());
        dual[0x14..0x18].copy_from_slice(&large.to_le_bytes());
        let emit: Dual = std::mem::transmute(base + DUAL);
        emit(dual.as_mut_ptr(), arg, sink);
    }
}

/// Points the single-strength emitter's table entry at [`single`].
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and nothing of it runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if SLOT + 8 > size {
        return;
    }
    let at = (base + SLOT) as *mut usize;
    // SAFETY: inside the mapped image (checked above); nothing runs yet.
    unsafe {
        if *at != base + SINGLE {
            tracing::warn!(
                "PS5 rumble curve: not installed, the table entry is not the expected emitter (another build?)"
            );
            return;
        }
        BASE.store(base, Ordering::Relaxed);
        let mut old = 0;
        if VirtualProtect(at as *const _, 8, PAGE_READWRITE, &mut old) == 0 {
            tracing::warn!("PS5 rumble curve: not installed, the table would not become writable");
            return;
        }
        *at = single as *const () as usize;
        VirtualProtect(at as *const _, 8, old, &mut old);
    }
    tracing::info!(
        "PS5 rumble curve: single-strength rumble is split between the motors as on the PS5"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ps5_split() {
        assert_eq!(split(0.0), (0.0, 0.0));
        assert_eq!(split(-1.0), (0.0, 0.0));
        let (l, s) = split(0.05);
        assert_eq!(l, 0.0);
        assert!((s - 0.708_333).abs() < 1e-4);
        let (l, s) = split(0.5);
        assert!((l - 0.5375).abs() < 1e-6);
        assert_eq!(s, 0.0);
        let (l, s) = split(2.0);
        assert_eq!((l, s), (1.0, 1.0));
    }

    #[cfg(windows)]
    #[test]
    fn undersized_image_refuses_ps5_rumble_hook() {
        let dummy = [0u8; 32];
        unsafe { install(dummy.as_ptr() as usize, dummy.len()) };
        assert_eq!(BASE.load(Ordering::Relaxed), 0);
    }
}
