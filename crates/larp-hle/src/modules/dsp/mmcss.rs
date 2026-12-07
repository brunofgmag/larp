//! Windows' multimedia class for the DSP threads ("Pro Audio"), so the
//! scheduler keeps them on time beside the title's own threads. Ported from
//! ReVIctory (`audio_class`, github.com/ReTerryDavis/ReVIctory, GPL-3.0),
//! where SovietBearz0r added it (2fc59d13). `avrt.dll` is looked up when the
//! first thread asks, so a host without it only loses the class.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
};

type Proc = unsafe extern "system" fn() -> isize;
type SetCharacteristics = unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
type RevertCharacteristics = unsafe extern "system" fn(*mut c_void) -> i32;

#[derive(Clone, Copy)]
struct Avrt {
    set: SetCharacteristics,
    revert: RevertCharacteristics,
}

fn avrt() -> Option<Avrt> {
    static AVRT: OnceLock<Option<Avrt>> = OnceLock::new();
    *AVRT.get_or_init(|| {
        // SAFETY: NUL-terminated name; a system library.
        let module = unsafe {
            LoadLibraryExA(
                c"avrt.dll".as_ptr().cast(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid module handle, NUL-terminated names.
        let (set, revert) = unsafe {
            (
                GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast()),
                GetProcAddress(module, c"AvRevertMmThreadCharacteristics".as_ptr().cast()),
            )
        };
        // SAFETY: the two exports have these signatures.
        unsafe {
            Some(Avrt {
                set: std::mem::transmute::<Proc, SetCharacteristics>(set?),
                revert: std::mem::transmute::<Proc, RevertCharacteristics>(revert?),
            })
        }
    })
}

/// The class a thread joined; leaving it again when dropped.
pub struct Joined(Option<(Avrt, *mut c_void)>);

impl Drop for Joined {
    fn drop(&mut self) {
        if let Some((avrt, handle)) = self.0.take() {
            // SAFETY: the handle `set` returned, on the thread that got it.
            unsafe { (avrt.revert)(handle) };
        }
    }
}

/// Puts the calling thread in the "Pro Audio" class, when the host has it.
pub fn join() -> Joined {
    let Some(avrt) = avrt() else {
        return Joined(None);
    };
    let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
    let mut index = 0u32;
    // SAFETY: NUL-terminated wide name; `index` is ours.
    let handle = unsafe { (avrt.set)(task.as_ptr(), &mut index) };
    Joined((!handle.is_null()).then_some((avrt, handle)))
}
