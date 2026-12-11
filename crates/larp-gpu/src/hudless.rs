//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    ID3D12Resource,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];
pub(crate) const HDR_INTERFACE_COMPOSITE: [&str; 2] = ["88f437208de70cbf", "6cf64d35bc433830"];
pub(crate) const HDR_DISPLAY_OUTPUT: [&str; 2] = ["8652ce3974dde3c4", "76cf21306691cd0c"];
pub(crate) const HDR_SCENE_TABLE_SLOT: u8 = 0;
pub(crate) const HDR_SCENE_TABLE_INDEX: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipelineKind { Other, SdrInterfaceComposite, HdrInterfaceComposite, HdrDisplayOutput }
pub(crate) fn classify(stages: &[crate::pipeline::host::Stage]) -> PipelineKind { classify_hashes(stages.iter().map(|s| s.shader.hash.as_str())) }
pub(crate) fn classify_hashes<'a>(hashes: impl IntoIterator<Item = &'a str>) -> PipelineKind {
    let [mut sdr, mut ui, mut out] = [0u8; 3];
    for h in hashes {
        for (pair, bits) in [(INTERFACE_COMPOSITE, &mut sdr), (HDR_INTERFACE_COMPOSITE, &mut ui), (HDR_DISPLAY_OUTPUT, &mut out)] {
            if h == pair[0] { *bits |= 1; } else if h == pair[1] { *bits |= 2; }
        }
    }
    if sdr == 3 { PipelineKind::SdrInterfaceComposite } else if ui == 3 { PipelineKind::HdrInterfaceComposite } else if out == 3 { PipelineKind::HdrDisplayOutput } else { PipelineKind::Other }
}

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), and the capture has not been
/// switched off with `LARP_FG_HUDLESS=0` (the escape hatch if the composite
/// detection ever misbehaves on a machine: frame generation then works
/// exactly as it did before this capture existed).
#[inline]
pub(crate) fn wanted() -> bool {
    static OFF: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let off = std::env::var("LARP_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        OFF.store(off, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
        if off {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
    }
    // Under Streamline's frame generation too, which larp's own
    // (`generated_each`) is off for.
    !OFF.load(Ordering::Relaxed)
        && (crate::dlssfg::generated_each() != 0 || (crate::slfg::live() && crate::dlssfg::asked_count() != 0))
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReserveErr { Deduplicated, AllocFailed, Busy }
/// Paired resource format and color-space contract (`R10G10B10A2_UNORM` in SDR `G22` vs HDR10 `G2084`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Surface { pub format: i32, pub color_space: i32 }
impl Surface {
    const fn of(format: DXGI_FORMAT, cs: DXGI_COLOR_SPACE_TYPE) -> Self { Self { format: format.0, color_space: cs.0 } }
    fn sdr_or_scrgb(f: DXGI_FORMAT) -> Self { Self::of(f, if f == DXGI_FORMAT_R16G16B16A16_FLOAT { DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 } else { DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 }) }
}

/// A copy of a presented texture taken in front of the interface composite.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry<T> {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    size: [u32; 2], surface: Surface, epoch: u64, slot: usize, lease: Option<u64>, texture: T,
}
struct Leased<T> { lease_id: u64, filled: bool, claiming: bool, submitted: bool, cancelled: bool, replay_dropped: bool, entry: Entry<T> }

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures<T> {
    size: [u32; 2],
    format: i32,
    epoch: u64, render_target: bool, textures: [T; 4],
}

/// Single-mutex ring state machine (`SCENE_RING` and `HUD_RING` are never held together).
struct Ring<T> { next_id: u64, next_epoch: u64, next_lease: u64, ui_missed: bool, pool: Option<HudlessTextures<T>>, pending: Vec<Entry<T>>, submitted: Vec<Entry<T>>, leased: Vec<Leased<T>> }
static HUD_RING: Mutex<Ring<ID3D12Resource>> = Mutex::new(Ring::new());
static SCENE_RING: Mutex<Ring<ID3D12Resource>> = Mutex::new(Ring::new());

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
static HUD_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

impl<T> Ring<T> { const fn new() -> Self { Self { next_id: 0, next_epoch: 0, next_lease: 0, ui_missed: false, pool: None, pending: Vec::new(), submitted: Vec::new(), leased: Vec::new() } } }
impl<T: Clone> Ring<T> {
    #[allow(clippy::too_many_arguments)]
    fn alloc_entry(&mut self, target: usize, size: [u32; 2], surface: Surface, rt: bool, lease: Option<u64>, evicted: &mut Vec<u64>, make: impl FnOnce() -> Option<[T; 4]>) -> Result<Entry<T>, ReserveErr> {
        if self.pool.as_ref().is_none_or(|p| p.size != size || p.format != surface.format || (rt && !p.render_target)) {
            self.next_epoch += 1;
            self.pool = Some(HudlessTextures { epoch: self.next_epoch, size, format: surface.format, render_target: rt, textures: make().ok_or(ReserveErr::AllocFailed)? });
        }
        let id = self.next_id + 1;
        self.pending.retain(|c| (id.saturating_sub(c.id) < 16) || { if let Some(lid) = c.lease { evicted.push(lid); } false });
        let pool = self.pool.as_ref().unwrap();
        let busy = self.pending.iter().chain(&self.submitted).chain(self.leased.iter().map(|l| &l.entry)).fold(0u8, |m, c| if c.epoch == pool.epoch { m | (1 << c.slot) } else { m });
        let slot = (0..4).map(|i| (id as usize + i) % 4).find(|&s| busy & (1 << s) == 0).ok_or(ReserveErr::Busy)?;
        self.next_id = id;
        Ok(Entry { id, target, size, surface, epoch: pool.epoch, slot, lease, texture: pool.textures[slot].clone() })
    }
    fn reserve_scene(ring: &Mutex<Self>, list_id: u64, target: usize, size: [u32; 2], surface: Surface, make: impl FnOnce() -> Option<[T; 4]>) -> Result<Guard<'_, T>, ReserveErr> {
        let mut r = lock(ring);
        if list_id != 0 { return Err(ReserveErr::Deduplicated); }
        if let Some(l) = r.leased.iter_mut().find(|l| !l.filled && !l.claiming && !l.cancelled && !l.replay_dropped && l.entry.target == target && l.entry.size == size && l.entry.surface == surface) {
            l.claiming = true;
            return Ok(Guard { ring, id: l.entry.id, claim_lease: Some(l.lease_id), texture: l.entry.texture.clone(), committed: false });
        }
        if r.pending.iter().any(|c| c.target == target && c.surface.color_space == surface.color_space) { return Err(ReserveErr::Deduplicated); }
        let entry = r.alloc_entry(target, size, surface, false, None, &mut Vec::new(), make)?;
        let (id, texture) = (entry.id, entry.texture.clone());
        r.pending.push(entry);
        Ok(Guard { ring, id, claim_lease: None, texture, committed: false })
    }
    #[allow(clippy::too_many_arguments)]
    fn reserve_output<'a>(hud: &'a Mutex<Self>, scene: &Mutex<Self>, shown: usize, size: [u32; 2], surface: Surface, rt: bool, lease: Option<u64>, make: impl FnOnce() -> Option<[T; 4]>) -> Result<Guard<'a, T>, ReserveErr> {
        let mut evicted = Vec::new();
        let res = { let mut hr = lock(hud); hr.alloc_entry(shown, size, surface, rt, lease, &mut evicted, make).map(|e| { let (id, tex) = (e.id, e.texture.clone()); hr.pending.push(e); (id, tex) }) };
        if !evicted.is_empty() { let mut sr = lock(scene); for lid in evicted { sr.release_lease(lid); } }
        let (id, texture) = res?;
        Ok(Guard { ring: hud, id, claim_lease: None, texture, committed: false })
    }
    #[allow(clippy::too_many_arguments)]
    fn begin_replay<'a>(scene_ring: &'a Mutex<Self>, list_id: u64, src_addr: usize, size: [u32; 2], surface: Surface, make_scene: impl FnOnce() -> Option<[T; 4]>, reserve_out: impl FnOnce(u64) -> Result<Guard<'a, T>, ReserveErr>) -> Result<ReplayGuard<'a, T>, ReserveErr> {
        let (lease_id, scene) = lock(scene_ring).lease_or_prereserve(list_id, src_addr, size, surface, make_scene)?;
        match reserve_out(lease_id) {
            Ok(out) => { let output = out.texture.clone(); Ok(ReplayGuard { scene_ring, out: Some(out), lease_id, scene, output }) }
            Err(e) => { lock(scene_ring).release_lease(lease_id); Err(e) }
        }
    }
    fn lease_or_prereserve(&mut self, list_id: u64, target: usize, size: [u32; 2], surface: Surface, make: impl FnOnce() -> Option<[T; 4]>) -> Result<(u64, T), ReserveErr> {
        let found = (list_id != 0).then(|| self.pending.iter().position(|c| c.id == list_id && c.target == target && c.size == size && c.surface == surface).map(|i| (self.pending.remove(i), false))).flatten()
            .or_else(|| self.submitted.iter().position(|c| c.target == target && c.size == size && c.surface == surface).map(|i| (self.submitted.remove(i), true)))
            .or_else(|| self.pending.iter().position(|c| c.target == target && c.size == size && c.surface == surface).map(|i| (self.pending.remove(i), false)));
        let (entry, filled, sub) = match found { Some((e, s)) => (e, true, s), None => (self.alloc_entry(target, size, surface, false, None, &mut Vec::new(), make)?, false, false) };
        self.next_lease += 1;
        let (lid, tex) = (self.next_lease, entry.texture.clone());
        self.leased.retain(|l| lid.saturating_sub(l.lease_id) < 16 || l.claiming);
        self.leased.push(Leased { lease_id: lid, filled, claiming: false, submitted: sub, cancelled: false, replay_dropped: false, entry });
        Ok((lid, tex))
    }
    fn release_lease(&mut self, lease_id: u64) {
        let Some(i) = self.leased.iter().position(|l| l.lease_id == lease_id) else { return };
        if self.leased[i].claiming { self.leased[i].replay_dropped = true; return; }
        let l = self.leased.remove(i);
        if l.filled && !l.cancelled {
            let dst = if l.submitted { &mut self.submitted } else { &mut self.pending };
            let pos = dst.partition_point(|c| c.id < l.entry.id);
            dst.insert(pos, l.entry);
            while self.submitted.len() > 8 { self.submitted.remove(0); }
        }
    }
    fn submit_scene(&mut self, id: u64) {
        if let Some(item) = self.pending.iter().position(|c| c.id == id).map(|i| self.pending.remove(i)) {
            while self.submitted.len() >= 2 { self.submitted.remove(0); }
            self.submitted.push(item);
        } else if let Some(l) = self.leased.iter_mut().find(|l| l.entry.id == id && !l.cancelled) { l.submitted = true; }
    }
    fn submit_hud(hud: &Mutex<Self>, scene: &Mutex<Self>, id: u64) {
        let Some(lease) = lock(hud).pending.iter().find(|c| c.id == id).map(|c| c.lease) else { return };
        let ok = lease.is_none_or(|lid| {
            let mut sr = lock(scene);
            let matched = sr.leased.iter().find(|l| l.lease_id == lid && l.filled && l.submitted && !l.cancelled && !l.replay_dropped).map(|l| (l.entry.target, l.entry.id));
            if let Some((tgt, sid)) = matched { sr.submitted.retain(|c| !(c.target == tgt && c.id < sid)); true } else {
                if sr.leased.iter().any(|l| l.lease_id == lid && (l.filled || l.cancelled)) { sr.ui_missed = true; }
                sr.release_lease(lid); false
            }
        });
        let mut evicted = Vec::new();
        {
            let mut hr = lock(hud);
            if let Some(item) = hr.pending.iter().position(|c| c.id == id).map(|i| hr.pending.remove(i)) && ok {
                while hr.submitted.len() >= 8 { if let Some(lid) = hr.submitted.remove(0).lease { evicted.push(lid); } }
                hr.submitted.push(item);
            }
        }
        if !evicted.is_empty() { lock(scene).leased.retain(|l| !evicted.contains(&l.lease_id)); }
    }
    fn cancel(&mut self, id: u64) -> Option<u64> {
        if let Some(i) = self.pending.iter().position(|c| c.id == id) { return self.pending.remove(i).lease; }
        if let Some(l) = self.leased.iter_mut().find(|l| l.entry.id == id) { (l.cancelled, l.filled) = (true, false); }
        None
    }
    fn present(hud: &Mutex<Self>, scene: &Mutex<Self>, shown_addr: usize, expected: Surface) -> (Option<T>, bool) {
        let (mut first, mut matched_lease, mut rejected, mut retired) = (None, None, false, Vec::new());
        {
            let mut hr = lock(hud);
            let mut i = 0;
            while i < hr.submitted.len() {
                if hr.submitted[i].target != shown_addr { i += 1; continue; }
                let c = hr.submitted.remove(i);
                retired.extend(c.lease);
                if c.surface == expected { first = Some(c.texture); matched_lease = c.lease; break; }
                rejected = true;
            }
        }
        let mut sr = lock(scene);
        let missing_ui = if first.is_none() {
            let m = expected == Surface::of(DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) && (!sr.submitted.is_empty() || rejected || sr.ui_missed);
            sr.submitted.clear();
            m
        } else {
            let sid = matched_lease.and_then(|lid| sr.leased.iter().find(|l| l.lease_id == lid).map(|l| l.entry.id));
            sr.submitted.retain(|c| c.surface.color_space == expected.color_space && sid.is_none_or(|id| c.id > id));
            false
        };
        sr.ui_missed = false;
        sr.leased.retain(|l| !retired.contains(&l.lease_id));
        (first, missing_ui)
    }
}
struct Guard<'a, T: Clone> { ring: &'a Mutex<Ring<T>>, id: u64, claim_lease: Option<u64>, texture: T, committed: bool }
impl<T: Clone> Guard<'_, T> {
    fn commit(mut self) -> u64 {
        self.committed = true;
        if let Some(lid) = self.claim_lease && let Some(i) = { let mut r = lock(self.ring); let pos = r.leased.iter().position(|l| l.lease_id == lid); if let Some(i) = pos { (r.leased[i].claiming, r.leased[i].filled) = (false, true); if r.leased[i].replay_dropped { let l = r.leased.remove(i); if !l.cancelled { let p = r.pending.partition_point(|c| c.id < l.entry.id); r.pending.insert(p, l.entry); } } } pos } { let _ = i; }
        self.id
    }
}
impl<T: Clone> Drop for Guard<'_, T> {
    fn drop(&mut self) {
        if self.committed { return; }
        let Some(lid) = self.claim_lease else { let _ = lock(self.ring).cancel(self.id); return };
        let mut r = lock(self.ring);
        if let Some(i) = r.leased.iter().position(|l| l.lease_id == lid) { r.leased[i].claiming = false; if r.leased[i].replay_dropped || r.leased[i].cancelled { r.leased.remove(i); } }
    }
}
pub(crate) struct ReplayGuard<'a, T: Clone> { scene_ring: &'a Mutex<Ring<T>>, out: Option<Guard<'a, T>>, lease_id: u64, pub(crate) scene: T, pub(crate) output: T }
pub(crate) type HdrReplay = ReplayGuard<'static, ID3D12Resource>;
impl<T: Clone> ReplayGuard<'_, T> { fn commit(mut self) -> u64 { self.out.take().unwrap().commit() } }
impl<T: Clone> Drop for ReplayGuard<'_, T> { fn drop(&mut self) { if let Some(out) = self.out.take() { drop(out); lock(self.scene_ring).release_lease(self.lease_id); } } }
pub(crate) fn patch_hdr_table_words(table_words: &[u32], reach: usize, null_slot: u32, scene_srv_slot: u32) -> Vec<u32> {
    let (min_len, mut words) = (reach.max(HDR_SCENE_TABLE_INDEX + 1), table_words.to_vec());
    if words.len() < min_len { words.resize(min_len, null_slot); }
    words[HDR_SCENE_TABLE_INDEX] = scene_srv_slot;
    words
}

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`:
/// one triangle, one instance), the target as it is now, the frame
/// without the interface, is copied into a texture of ours, recorded into
/// `list` in front of the draw; the present after the list's submission
/// takes it as the colour without the interface. One copy a list. Other
/// pipelines that draw into a presented texture are named in the log once
/// each with their shader hashes: the interface is in the copy if one of
/// them draws it before the composite, and the hashes say whether the
/// composite's are [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(list: &HostList, target: This, pipeline: &HostPipeline, triangle: bool) {
    if pipeline.hudless == PipelineKind::HdrInterfaceComposite {
        capture_hdr_scene(list, target, pipeline);
        return;
    }
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return;
    }
    if pipeline.hudless == PipelineKind::HdrDisplayOutput && triangle { return; }
    let composite = triangle && pipeline.hudless == PipelineKind::SdrInterfaceComposite;
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                hashes = ?hashes,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into the texture the title presents (the scene's \
                 composite does; an interface drawn here before the interface composite would be in the \
                 colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let Some(layout) = list.layout_now(&host_texture) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    };
    let guard = match hudless_reserve(texture, shown, false, None) {
        Ok(g) => g,
        Err(ReserveErr::Busy) => { HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed); return; }
        Err(_) => return,
    };
    let copy = guard.texture.clone();
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw's own preparation finds it in.
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&copy);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    list.mark_hudless(guard.commit());
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

fn make_scene_pool(desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> Option<[ID3D12Resource; 4]> {
    let mut ours = *desc;
    (ours.MipLevels, ours.Flags, ours.Alignment) = (1, D3D12_RESOURCE_FLAG_NONE, 0);
    (0..4).map(|_| crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)).collect::<Option<Vec<_>>>()?.try_into().ok()
}

fn capture_hdr_scene(list: &HostList, target: This, pipeline: &HostPipeline) {
    if !crate::hdr::hdr_active() || list.hudless() != 0 { return; }
    let (Some(texture), Some(host_texture)) = (crate::resource::host_resource(target), crate::resource::host_copy(target)) else { return };
    if host_texture.rest().is_some() { return; }
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 { return; }
    let surface = Surface { format: desc.Format.0, color_space: DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0 };
    let guard = match Ring::reserve_scene(&SCENE_RING, list.hdr_scene(), texture.as_raw() as usize, [desc.Width as u32, desc.Height], surface, || make_scene_pool(&desc)) {
        Ok(g) => g, Err(ReserveErr::Deduplicated) => return, Err(e) => { lock(&SCENE_RING).ui_missed = true; if e == ReserveErr::Busy { HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed); } return; }
    };
    let whole = desc.MipLevels == 1;
    crate::cardzones::own(list, CARD_COPY);
    let [to, back] = crate::barriers::around(texture, if whole { crate::barriers::WHOLE } else { [0; 6] }, list.layout_now(&host_texture).unwrap_or(crate::barriers::LAYOUT_RENDER_TARGET), crate::barriers::ACCESS_COPY_SOURCE);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    let sub0 = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(r.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
    // SAFETY: an open list; `guard.texture` rests in `PIXEL_SHADER_RESOURCE` and returns there after the copy.
    unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(&guard.texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        if whole { list.list.CopyResource(&guard.texture, texture); } else {
            let (dst_loc, src_loc) = (sub0(&guard.texture), sub0(texture));
            list.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            let _ = (std::mem::ManuallyDrop::into_inner(dst_loc.pResource), std::mem::ManuallyDrop::into_inner(src_loc.pResource));
        }
        list.list.ResourceBarrier(&[crate::host::transition(&guard.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
    }
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
    list.keep(&guard.texture);
    list.hold(Box::new(host_texture));
    list.mark_hdr_scene(guard.commit());
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(width = desc.Width, height = desc.Height, format = desc.Format.0, mips = desc.MipLevels, pipeline = %pipeline.name, "frame generation: clean HDR linear scene copied in front of UI composite (first time)");
    }
}

pub(crate) fn begin_hdr_replay(list: &HostList, target: This, src_tex: &ID3D12Resource) -> Option<HdrReplay> {
    if !crate::hdr::hdr_active() { return None; }
    let shown_tex = crate::resource::host_resource(target)?;
    let shown = shown_tex.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) { return None; }
    if list.hudless() != 0 { HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed); return None; }
    // SAFETY: a live texture.
    let desc = unsafe { src_tex.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 { return None; }
    let surface = Surface { format: desc.Format.0, color_space: DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0 };
    match Ring::begin_replay(&SCENE_RING, list.hdr_scene(), src_tex.as_raw() as usize, [desc.Width as u32, desc.Height], surface, || make_scene_pool(&desc), |lid| hudless_reserve(shown_tex, shown, true, Some(lid))) {
        Ok(replay) => { HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed); Some(replay) }
        Err(e) => { HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed); if e == ReserveErr::Busy { HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed); } None }
    }
}

pub(crate) fn finish_hdr_replay(list: &HostList, replay: HdrReplay, pipeline: &HostPipeline) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: live textures.
        let (out_desc, scene_desc) = unsafe { (replay.output.GetDesc(), replay.scene.GetDesc()) };
        tracing::info!(width = out_desc.Width, height = out_desc.Height, format = out_desc.Format.0, scene_format = scene_desc.Format.0, pipeline = %pipeline.name, "frame generation: HDR10 hudless frame rendered via display-output replay (first time)");
    }
    list.mark_hudless(replay.commit());
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
}

/// One of the four textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown, or all four
/// are in use.
fn hudless_reserve(target: &ID3D12Resource, shown: usize, render_target: bool, lease: Option<u64>) -> Result<Guard<'static, ID3D12Resource>, ReserveErr> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return Err(ReserveErr::AllocFailed);
    };
    let surface = if render_target {
        if format != DXGI_FORMAT_R10G10B10A2_UNORM { return Err(ReserveErr::AllocFailed); }
        Surface::of(format, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
    } else {
        Surface::sdr_or_scrgb(format)
    };
    let size = [desc.Width as u32, desc.Height];
    Ring::reserve_output(&HUD_RING, &SCENE_RING, shown, size, surface, render_target, lease, || {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = if render_target { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_NONE };
        ours.Alignment = 0;
        let textures = (0..4)
            .map(|_| crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect::<Option<Vec<_>>>()?;
        textures.try_into().ok()
    })
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id != 0 { Ring::submit_hud(&HUD_RING, &SCENE_RING, id); }
}
pub(crate) fn submitted_hdr_scene(id: u64) { if id != 0 { lock(&SCENE_RING).submit_scene(id); crate::ui_alpha::submitted(id); } }
pub(crate) fn cancel_hudless(id: u64) { if id != 0 && let Some(lid) = lock(&HUD_RING).cancel(id) { lock(&SCENE_RING).release_lease(lid); } }
pub(crate) fn cancel_hdr_scene(id: u64) { if id != 0 { let _ = lock(&SCENE_RING).cancel(id); crate::ui_alpha::cancelled(id); } }

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource, format: DXGI_FORMAT, color_space: DXGI_COLOR_SPACE_TYPE) -> (Option<ID3D12Resource>, bool) {
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let (first, missing_ui) = Ring::present(&HUD_RING, &SCENE_RING, shown_addr, Surface::of(format, color_space));
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        tracing::debug!(
            copies = take(HUD_COPIES),
            tagged = take(HUD_TAGGED),
            missing = take(HUD_MISSING),
            composites = take(HUD_COMPOSITES),
            again = take(HUD_AGAIN),
            others = take(HUD_OTHERS),
            busy = take(HUD_BUSY),
            "frame generation: hudless copies, last ten seconds"
        );
    }
    (first, missing_ui && wanted())
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT};
    use super::*;

    const SIZE: [u32; 2] = [3840, 2160];
    const SLOTS: [usize; 4] = [0, 1, 2, 3];
    const SCENE_PQ: Surface = Surface::of(DXGI_FORMAT_R11G11B10_FLOAT, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    const OUT_PQ: Surface = Surface::of(DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    const OUT_SDR8: Surface = Surface::of(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);

    fn scene(sr: &Mutex<Ring<usize>>, list_id: u64, tgt: usize) -> Result<Guard<'_, usize>, ReserveErr> { Ring::reserve_scene(sr, list_id, tgt, SIZE, SCENE_PQ, || Some(SLOTS)) }
    fn sdr<'a>(hr: &'a Mutex<Ring<usize>>, sr: &Mutex<Ring<usize>>, shown: usize, surf: Surface) -> Result<Guard<'a, usize>, ReserveErr> { Ring::reserve_output(hr, sr, shown, SIZE, surf, false, None, || Some(SLOTS)) }
    fn replay<'a>(sr: &'a Mutex<Ring<usize>>, hr: &'a Mutex<Ring<usize>>, list_id: u64, src: usize, shown: usize) -> Result<ReplayGuard<'a, usize>, ReserveErr> {
        Ring::begin_replay(sr, list_id, src, SIZE, SCENE_PQ, || Some(SLOTS), |lid| Ring::reserve_output(hr, sr, shown, SIZE, OUT_PQ, true, Some(lid), || Some(SLOTS)))
    }
    fn submit(sr: &Mutex<Ring<usize>>, hr: &Mutex<Ring<usize>>, s_id: u64, h_id: u64) {
        if s_id != 0 { lock(sr).submit_scene(s_id); }
        if h_id != 0 { Ring::submit_hud(hr, sr, h_id); }
    }

    #[test]
    fn classifies_sdr_and_hdr_pipelines_and_patches_table_words() {
        for (pair, kind) in [(INTERFACE_COMPOSITE, PipelineKind::SdrInterfaceComposite), (HDR_INTERFACE_COMPOSITE, PipelineKind::HdrInterfaceComposite), (HDR_DISPLAY_OUTPUT, PipelineKind::HdrDisplayOutput)] {
            assert_eq!((classify_hashes(pair), classify_hashes([pair[1], pair[0]])), (kind, kind));
        }
        assert_eq!((classify_hashes([HDR_INTERFACE_COMPOSITE[0]]), classify_hashes([HDR_INTERFACE_COMPOSITE[0], HDR_DISPLAY_OUTPUT[1]])), (PipelineKind::Other, PipelineKind::Other));
        assert_eq!((patch_hdr_table_words(&[100, 101, 102, 103, 104], 5, 999, 777), patch_hdr_table_words(&[100], 5, 999, 777)), (vec![100, 101, 777, 103, 104], vec![100, 999, 777, 999, 999]));
    }

    #[test]
    fn hdr_scene_lifecycle_same_list_cross_list_pipelined_and_cancel() {
        let (sr, hr) = (Mutex::new(Ring::new()), Mutex::new(Ring::new()));
        let (s1_tex, s1_id) = { let g = scene(&sr, 0, 0x1000).unwrap(); (g.texture, g.commit()) };
        let (r1, g2) = (replay(&sr, &hr, s1_id, 0x1000, 0x9000).unwrap(), scene(&sr, 0, 0x1000).unwrap());
        assert!(scene(&sr, s1_id, 0x1000).err() == Some(ReserveErr::Deduplicated) && r1.scene == s1_tex && g2.texture != s1_tex);
        submit(&sr, &hr, s1_id, r1.commit());
        assert_eq!(Ring::present(&hr, &sr, 0x9000, OUT_PQ), (Some(1), false));
        { let id = g2.commit(); let _ = lock(&sr).cancel(id); }

        let (s3_tex, s3_id) = { let g = scene(&sr, 0, 0x2000).unwrap(); (g.texture, g.commit()) };
        let r3 = replay(&sr, &hr, 0, 0x2000, 0x9001).unwrap();
        lock(&sr).submit_scene(s3_id);
        drop(r3);
        let r3_retry = replay(&sr, &hr, 0, 0x2000, 0x9001).unwrap();
        assert_eq!(r3_retry.scene, s3_tex);
        if let Some(lid) = lock(&hr).cancel(r3_retry.commit()) { lock(&sr).release_lease(lid); }
        lock(&sr).submitted.clear();

        // UI-less -> (None, false); cancelled-scene UI -> (None, true); mid-claim `ReplayGuard::drop`.
        submit(&sr, &hr, 0, replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap().commit());
        assert!(lock(&hr).submitted.is_empty() && lock(&sr).leased.is_empty() && Ring::present(&hr, &sr, 0x9000, OUT_PQ) == (None, false));
        let (r_canc, g_canc) = (replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap(), scene(&sr, 0, 0x1000).unwrap());
        { let id = g_canc.commit(); let _ = lock(&sr).cancel(id); }
        submit(&sr, &hr, 0, r_canc.commit());
        assert!(lock(&hr).submitted.is_empty() && lock(&sr).leased.is_empty() && Ring::present(&hr, &sr, 0x9000, OUT_PQ) == (None, true));
        let (r_mid, g_mid) = (replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap(), scene(&sr, 0, 0x1000).unwrap());
        drop(r_mid);
        let mid_id = g_mid.commit();
        assert_eq!(lock(&sr).pending.len(), 1);
        let _ = lock(&sr).cancel(mid_id);

        // 1-present-ahead pipelining: Frame F/F+1/F+2 overlap before Present(F); disjoint slots, zero phase shift.
        let (outf_slot, sf_slot) = { let (r, g) = (replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap(), scene(&sr, 0, 0x1000).unwrap()); assert_eq!(r.scene, g.texture); let m = (r.output, g.texture); submit(&sr, &hr, g.commit(), r.commit()); m };
        let (outf1_slot, sf1_slot) = { let (r, g) = (replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap(), scene(&sr, 0, 0x1000).unwrap()); assert_eq!(r.scene, g.texture); let m = (r.output, g.texture); submit(&sr, &hr, g.commit(), r.commit()); m };
        assert!(sf1_slot != sf_slot && outf1_slot != outf_slot);
        let sf2_slot = { let g = scene(&sr, 0, 0x1000).unwrap(); let t = g.texture; lock(&sr).submit_scene(g.commit()); t };
        assert_eq!((Ring::present(&hr, &sr, 0x9000, OUT_PQ), Ring::present(&hr, &sr, 0x9000, OUT_PQ)), ((Some(outf_slot), false), (Some(outf1_slot), false)));
        let rf2 = replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap();
        let outf2_slot = rf2.output;
        assert_eq!(rf2.scene, sf2_slot);
        submit(&sr, &hr, 0, rf2.commit());
        assert_eq!(Ring::present(&hr, &sr, 0x9000, OUT_PQ), (Some(outf2_slot), false));
        // Missed Pass 2 flags explicit missing_ui fallback and clears orphan submitted scenes; submitted F beats pending F+1.
        let s_orph_slot = { let g = scene(&sr, 0, 0x1000).unwrap(); let t = g.texture; lock(&sr).submit_scene(g.commit()); t };
        assert!(Ring::present(&hr, &sr, 0x9001, OUT_PQ) == (None, true) && lock(&sr).submitted.is_empty());
        let (r_next, g_next) = (replay(&sr, &hr, 0, 0x1000, 0x9001).unwrap(), scene(&sr, 0, 0x1000).unwrap());
        assert!(r_next.scene == g_next.texture && r_next.scene != s_orph_slot);
        let out_next = r_next.output;
        submit(&sr, &hr, g_next.commit(), r_next.commit());
        assert_eq!(Ring::present(&hr, &sr, 0x9001, OUT_PQ), (Some(out_next), false));
        let (cur_slot, (pip_slot, pip_id)) = ({ let g = scene(&sr, 0, 0x1000).unwrap(); let t = g.texture; lock(&sr).submit_scene(g.commit()); t }, { let g = scene(&sr, 0, 0x1000).unwrap(); (g.texture, g.commit()) });
        let (r_cur, r_pip) = (replay(&sr, &hr, 0, 0x1000, 0x9000).unwrap(), replay(&sr, &hr, 0, 0x1000, 0x9001).unwrap());
        assert_eq!((r_cur.scene, r_pip.scene), (cur_slot, pip_slot));
        let (out_cur, out_pip) = (r_cur.output, r_pip.output);
        submit(&sr, &hr, 0, r_cur.commit());
        submit(&sr, &hr, pip_id, r_pip.commit());
        assert_eq!((Ring::present(&hr, &sr, 0x9000, OUT_PQ), Ring::present(&hr, &sr, 0x9001, OUT_PQ)), ((Some(out_cur), false), (Some(out_pip), false)));
    }

    #[test]
    fn r10g10b10a2_color_space_contract_sdr_fallback_and_capture_restore_cycle() {
        assert_eq!(crate::hdr::negotiate_swap_chain_surface(DXGI_FORMAT_R10G10B10A2_UNORM, false, |_| true), (DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709));
        assert_eq!(crate::hdr::negotiate_swap_chain_surface(DXGI_FORMAT_R8G8B8A8_UNORM, true, |_| true), (DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709));
        assert_eq!(crate::hdr::negotiate_swap_chain_surface(DXGI_FORMAT_R16G16B16A16_FLOAT, true, |_| true), (DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709));
        let mut calls = Vec::new();
        let (fmt2, cs2) = crate::hdr::negotiate_swap_chain_surface(DXGI_FORMAT_R10G10B10A2_UNORM, true, |c| { calls.push(c); c != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 });
        assert_eq!((fmt2, cs2, calls.as_slice()), (DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, [DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709].as_slice()));

        let (sr, hr, shown, scene_tgt) = (Mutex::new(Ring::new()), Mutex::new(Ring::new()), 0x9100, 0x1100);
        let (fmt1, cs1) = crate::hdr::negotiate_swap_chain_surface(DXGI_FORMAT_R10G10B10A2_UNORM, true, |_| true);
        let (s1, sdr10, hdr_restored) = (scene(&sr, 0, scene_tgt).unwrap().commit(), Surface::sdr_or_scrgb(fmt2), Surface::of(fmt1, cs1));
        assert!(crate::dlssfg::color_buffers_hdr(fmt1, cs1) && !crate::dlssfg::color_buffers_hdr(fmt2, cs2));
        submit(&sr, &hr, s1, replay(&sr, &hr, s1, scene_tgt, shown).unwrap().commit());
        assert_eq!(Ring::present(&hr, &sr, shown, hdr_restored), (Some(1), false));
        let s_stale = scene(&sr, 0, scene_tgt).unwrap().commit();
        submit(&sr, &hr, s_stale, replay(&sr, &hr, s_stale, scene_tgt, shown).unwrap().commit());
        assert_eq!((sdr10, Ring::present(&hr, &sr, shown, sdr10), lock(&sr).leased.is_empty()), (Surface::of(DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709), (None, false), true));
        let (sdr_slot, sdr_id) = { let g = sdr(&hr, &sr, shown, sdr10).unwrap(); (g.texture, g.commit()) };
        submit(&sr, &hr, 0, sdr_id);
        assert_eq!(Ring::present(&hr, &sr, shown, sdr10), (Some(sdr_slot), false));
        submit(&sr, &hr, 0, sdr(&hr, &sr, shown, sdr10).unwrap().commit());
        assert_eq!((hdr_restored, Ring::present(&hr, &sr, shown, hdr_restored)), (OUT_PQ, (None, true)));
        let (s_res, r_res) = { let s = scene(&sr, 0, scene_tgt).unwrap().commit(); (s, replay(&sr, &hr, s, scene_tgt, shown).unwrap()) };
        let res_slot = r_res.output;
        submit(&sr, &hr, s_res, r_res.commit());
        assert_eq!(Ring::present(&hr, &sr, shown, hdr_restored), (Some(res_slot), false));

        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12CreateDevice, ID3D12CommandQueue, ID3D12Device};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIFactory2, IDXGISwapChain3};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WINDOW_STYLE};
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() { return; }
            let (Some(dev), Ok(factory)) = (dev, CreateDXGIFactory2::<IDXGIFactory2>(DXGI_CREATE_FACTORY_FLAGS(0))) else { return };
            let Ok(queue) = dev.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) else { return };
            let Ok(hwnd) = CreateWindowExW(WINDOW_EX_STYLE(0), windows::core::w!("STATIC"), windows::core::w!("larp hdr test"), WINDOW_STYLE(0), 0, 0, 64, 64, None, None, None, None) else { return };
            let desc = DXGI_SWAP_CHAIN_DESC1 { Width: 64, Height: 64, Format: DXGI_FORMAT_R10G10B10A2_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 2, SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD, ..Default::default() };
            let saved = crate::hdr::swap_chain_surface_raw();
            if let Ok(sc) = factory.CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None).and_then(|s| s.cast::<IDXGISwapChain3>()) {
                let pq_ok = sc.CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020).is_ok_and(|f| (f & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32) != 0);
                let exp = if pq_ok { DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 } else { DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 };
                assert_eq!((crate::hdr::apply_swap_chain_with(&sc, DXGI_FORMAT_R10G10B10A2_UNORM, true), crate::hdr::hdr_active()), ((DXGI_FORMAT_R10G10B10A2_UNORM, exp), pq_ok));
                assert_eq!((crate::hdr::apply_swap_chain_with(&sc, DXGI_FORMAT_R10G10B10A2_UNORM, false), crate::hdr::hdr_active()), ((DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709), false));
                assert_eq!(crate::hdr::apply_swap_chain_with(&sc, DXGI_FORMAT_R10G10B10A2_UNORM, true), (DXGI_FORMAT_R10G10B10A2_UNORM, exp));
            }
            crate::hdr::restore_swap_chain_surface_raw(saved);
            let _ = DestroyWindow(hwnd);
        }
    }

    #[test]
    fn concurrent_scene_ring_barrier_reservation_and_exhaustion() {
        let (sr, barrier) = (Mutex::new(Ring::new()), Barrier::new(4));
        for _ in 0..128 {
            let (sr_ref, b_ref) = (&sr, &barrier);
            let slots: Vec<usize> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..4).map(|t| s.spawn(move || {
                    b_ref.wait(); let g = scene(sr_ref, 0, 0x1000 + t).unwrap(); let slot = g.texture; b_ref.wait();
                    if t == 0 { assert_eq!(scene(sr_ref, 0, 0x5000).err(), Some(ReserveErr::Busy)); }
                    b_ref.wait();
                    if t == 3 { drop(g); } else { let id = g.commit(); let _ = lock(sr_ref).cancel(id); }
                    slot
                })).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(slots.into_iter().fold(0u8, |m, s| m | (1 << s)) == 0b1111 && lock(&sr).pending.is_empty());
        }
    }

    #[test]
    fn concurrent_target_dedup_barrier_race_and_rollback() {
        let (sr, barrier) = (Mutex::new(Ring::new()), Barrier::new(2));
        for round in 0..128usize {
            let (target, sr_ref, b_ref) = (0x7000 + round, &sr, &barrier);
            let res: Vec<Option<u64>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..2).map(|_| s.spawn(move || {
                    b_ref.wait(); let r = scene(sr_ref, 0, target); b_ref.wait();
                    match r {
                        Ok(g) => { assert_eq!(lock(sr_ref).pending.len(), 1); if round % 2 == 0 { drop(g); Some(0) } else { Some(g.commit()) } }
                        Err(e) => { assert_eq!(e, ReserveErr::Deduplicated); None }
                    }
                })).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert_eq!(res.iter().filter(|r| r.is_some()).count(), 1);
            let winner = res.into_iter().flatten().next().unwrap();
            if winner == 0 { drop(scene(&sr, 0, target).unwrap()); } else {
                lock(&sr).submit_scene(winner);
                drop(scene(&sr, 0, target).unwrap());
                lock(&sr).submitted.clear();
            }
        }
    }

    #[test]
    fn concurrent_hdr_replay_and_sdr_output_barrier_race_with_drop_rollback() {
        let (sr, hr, barrier) = (Mutex::new(Ring::new()), Mutex::new(Ring::new()), Barrier::new(2));
        for _ in 0..128 {
            for tgt in [0xA000, 0xB000] { let id = scene(&sr, 0, tgt).unwrap().commit(); lock(&sr).submit_scene(id); }
            let (out0, (out1, id1)) = std::thread::scope(|s| {
                let h0 = s.spawn(|| { barrier.wait(); let r0 = replay(&sr, &hr, 0, 0xA000, 0xF000).unwrap(); let out = r0.output; barrier.wait(); assert_eq!(lock(&hr).pending.len(), 2); drop(r0); out });
                let h1 = s.spawn(|| { barrier.wait(); let r1 = replay(&sr, &hr, 0, 0xB000, 0xF001).unwrap(); let out = r1.output; barrier.wait(); (out, r1.commit()) });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            assert!(out0 != out1 && lock(&hr).pending.len() == 1);
            let retry = replay(&sr, &hr, 0, 0xA000, 0xF000).unwrap();
            assert_ne!(retry.output, out1);
            submit(&sr, &hr, 0, id1);
            let retry_id = retry.commit();
            submit(&sr, &hr, 0, retry_id);
            assert!(Ring::present(&hr, &sr, 0xF001, OUT_PQ) == (Some(out1), false) && Ring::present(&hr, &sr, 0xF000, OUT_PQ).0.is_some());
            let (sdr0, sdr1) = std::thread::scope(|s| {
                let a = s.spawn(|| { barrier.wait(); let g = sdr(&hr, &sr, 0xE000, OUT_SDR8).unwrap(); let t = g.texture; barrier.wait(); drop(g); t });
                let b = s.spawn(|| { barrier.wait(); let g = sdr(&hr, &sr, 0xE001, OUT_SDR8).unwrap(); let t = g.texture; barrier.wait(); let id = g.commit(); let _ = lock(&hr).cancel(id); t });
                (a.join().unwrap(), b.join().unwrap())
            });
            assert!(sdr0 != sdr1 && lock(&hr).pending.is_empty() && lock(&sr).leased.is_empty());
        }
    }

    #[test]
    fn concurrent_out_of_order_replay_before_scene_barrier_rendezvous() {
        let (sr, hr, barrier) = (Mutex::new(Ring::new()), Mutex::new(Ring::new()), Barrier::new(2));
        let run_pair = |shown: usize, strict_p2_first: bool| {
            let ((r_scene, out, h_id), (s_slot, s_id)) = std::thread::scope(|s| {
                let wb = s.spawn(|| { barrier.wait(); let r = replay(&sr, &hr, 0, 0x1000, shown).unwrap(); if strict_p2_first { barrier.wait(); } (r.scene, r.output, r.commit()) });
                let wa = s.spawn(|| { if strict_p2_first { barrier.wait(); barrier.wait(); } else { barrier.wait(); } let g = scene(&sr, 0, 0x1000).unwrap(); (g.texture, g.commit()) });
                (wb.join().unwrap(), wa.join().unwrap())
            });
            assert_eq!(r_scene, s_slot);
            submit(&sr, &hr, s_id, h_id);
            (shown, out)
        };
        for round in 0..64usize {
            // Reproduces the 2-worker AMD/RADV trace: Pass 2 strictly records before Pass 1 on Worker B/A across 1-present-ahead overlapping frames while GPU submission stays [Pass1, Pass2].
            let (sh0, out0) = run_pair(0x9000 + (round & 1), true);
            let (sh1, out1) = run_pair(0x9000 + ((round + 1) & 1), round % 2 == 0);
            assert_ne!(out0, out1);
            assert_eq!((Ring::present(&hr, &sr, sh0, OUT_PQ), Ring::present(&hr, &sr, sh1, OUT_PQ)), ((Some(out0), false), (Some(out1), false)));
            assert!(lock(&sr).leased.is_empty() && lock(&sr).pending.is_empty() && lock(&hr).pending.is_empty());
        }
    }
}
