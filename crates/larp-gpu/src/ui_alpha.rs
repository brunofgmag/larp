//! The interface's alpha for Streamline DLSS-G's interface recomposition
//! (`kBufferTypeUIAlpha` with `enableUserInterfaceRecomposition`). In HDR
//! the title blends its interface over the scene in one draw
//! (`crate::hudless::HDR_INTERFACE_COMPOSITE`). Its pipeline blends by the
//! pixel shader's alpha, `Final = UI + (1 - alpha) * scene`, which is the
//! formula Streamline asks of its interface buffers. [`draw`] makes that
//! draw again, right after the title's, into a one-channel texture of ours
//! with a pipeline of the same shaders whose blend keeps only the alpha
//! ([`make_variant`]). With the frame without the interface, the final
//! frame and this alpha, DLSS-G moves the scene under the interface and
//! leaves the interface where the title drew it.
//!
//! The alpha goes with the list that drew it, named by the list's HDR
//! scene capture (`crate::hudless`): the list's submission makes it the
//! one the next present tags ([`submitted`], [`take`]), and a list let go
//! unsubmitted drops it ([`cancelled`]). `LARP_FG_UI_ALPHA=0` leaves all of
//! it out, and DLSS-G then gets the frame without the interface alone.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BLEND_DESC, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_BLEND_SRC_ALPHA,
    D3D12_BLEND_ZERO, D3D12_CACHED_PIPELINE_STATE, D3D12_COLOR_WRITE_ENABLE_RED, D3D12_COMPARISON_FUNC_ALWAYS,
    D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCILOP_DESC, D3D12_DEPTH_WRITE_MASK_ZERO, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_LOGIC_OP_NOOP,
    D3D12_RENDER_TARGET_BLEND_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_STENCIL_OP_KEEP, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Device,
    ID3D12PipelineState, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::host::{Host, HostList};
use crate::pipeline::host::HostPipeline;

/// The alpha's format: one channel, as `kBufferTypeUIAlpha` wants, with
/// eight bits (Streamline warns against two-bit alpha).
pub(crate) const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;

/// Whether the alpha is drawn and tagged: the frame without the interface
/// is (`crate::hudless::wanted`), and `LARP_FG_UI_ALPHA` is not an off word.
pub(crate) fn wanted() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    let off = *OFF.get_or_init(|| {
        let off = std::env::var("LARP_FG_UI_ALPHA").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if off {
            tracing::info!("frame generation: LARP_FG_UI_ALPHA=0, no interface alpha for DLSS-G");
        }
        off
    });
    !off && crate::hudless::wanted()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The alpha pipelines, by the host object of the composite pipeline each
/// was made from. A composite made again at an old address replaces the
/// entry, and only composites look theirs up, so an address the title
/// gives another pipeline is never read here.
static VARIANTS: Mutex<Vec<(usize, ID3D12PipelineState)>> = Mutex::new(Vec::new());

/// The most entries [`VARIANTS`] keeps: the title makes one or two
/// composites, and an entry past this is the oldest's, let go.
const VARIANTS_MOST: usize = 8;

/// Makes, beside the title's interface composite `pso` (made from `desc`,
/// with the title's blend `blend`), the pipeline that draws only its alpha
/// ([`alpha_only`]). Nothing when the title's blend does not take the
/// scene away by the source alpha: the alpha would then not be the
/// interface's opacity.
pub(crate) fn make_variant(
    device: &ID3D12Device,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    pso: &ID3D12PipelineState,
    blend: &D3D12_BLEND_DESC,
) {
    let target = &blend.RenderTarget[0];
    if !blends_by_alpha(target) {
        tracing::warn!(
            enabled = target.BlendEnable.as_bool(),
            src = target.SrcBlend.0,
            dst = target.DestBlend.0,
            op = target.BlendOp.0,
            "frame generation: the interface composite does not blend by its alpha; no interface alpha for DLSS-G"
        );
        return;
    }
    // SAFETY: a copy of a live description, never dropped: its root
    // signature is a borrowed pointer that neither copy releases.
    let mut variant = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    alpha_only(&mut variant);
    // SAFETY: the description points at the live shaders, input layout and
    // root signature the composite was made with.
    match unsafe { device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&*variant) } {
        Ok(made) => {
            crate::host::name(&made, || "interface alpha".to_owned());
            let key = pso.as_raw() as usize;
            let mut variants = lock(&VARIANTS);
            variants.retain(|(k, _)| *k != key);
            variants.push((key, made));
            if variants.len() > VARIANTS_MOST {
                variants.remove(0);
            }
            tracing::info!("frame generation: the interface composite's alpha pipeline made");
        }
        Err(e) => tracing::warn!(error = %e, "frame generation: the interface composite's alpha pipeline refused"),
    }
}

fn variant_of(pso: &ID3D12PipelineState) -> Option<ID3D12PipelineState> {
    let key = pso.as_raw() as usize;
    lock(&VARIANTS).iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone())
}

/// Whether the title's target blend is `Final = UI + (1 - alpha) * scene`
/// with the interface premultiplied (`ONE`) or multiplied here
/// (`SRC_ALPHA`): either way the source alpha is the interface's opacity.
fn blends_by_alpha(blend: &D3D12_RENDER_TARGET_BLEND_DESC) -> bool {
    blend.BlendEnable.as_bool()
        && blend.BlendOp == D3D12_BLEND_OP_ADD
        && blend.DestBlend == D3D12_BLEND_INV_SRC_ALPHA
        && [D3D12_BLEND_ONE, D3D12_BLEND_SRC_ALPHA].contains(&blend.SrcBlend)
}

/// `desc` changed to draw into one [`FORMAT`] target, cleared to one by
/// [`draw`], without depth. The blend multiplies the shader's colour by
/// zero and the target by the source alpha, so the target holds the alpha.
fn alpha_only(desc: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC) {
    desc.BlendState = alpha_blend();
    desc.NumRenderTargets = 1;
    desc.RTVFormats = [DXGI_FORMAT_UNKNOWN; 8];
    desc.RTVFormats[0] = FORMAT;
    desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
    desc.DepthStencilState = no_depth();
    desc.SampleDesc = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
    desc.SampleMask = u32::MAX;
    desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
}

fn alpha_blend() -> D3D12_BLEND_DESC {
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ZERO,
        DestBlend: D3D12_BLEND_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ZERO,
        DestBlendAlpha: D3D12_BLEND_ONE,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_RED.0 as u8,
    };
    blend
}

fn no_depth() -> D3D12_DEPTH_STENCIL_DESC {
    let face = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
        StencilPassOp: D3D12_STENCIL_OP_KEEP,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: false.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
        DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        StencilEnable: false.into(),
        StencilReadMask: 0xff,
        StencilWriteMask: 0xff,
        FrontFace: face,
        BackFace: face,
    }
}

/// The alpha textures, drawn in turn, at rest in `NON_PIXEL_SHADER_RESOURCE`
/// (the state `crate::slfg` tags its inputs in).
struct Textures {
    ring: Vec<ID3D12Resource>,
    size: [u32; 2],
    next: usize,
    /// Textures of an earlier size, with the draws left before they are
    /// let go: presents tagged with them may still be generated from.
    retired: Vec<(ID3D12Resource, usize)>,
}

static TEXTURES: Mutex<Textures> = Mutex::new(Textures { ring: Vec::new(), size: [0, 0], next: 0, retired: Vec::new() });

/// The ring's length. The alpha is drawn in the title's lists, ahead of the
/// present that tags it, so it gets one slot more than the frame without
/// the interface does (`crate::slfg`'s ring: a slot for each back buffer
/// Streamline holds, and one).
fn ring_len() -> usize {
    crate::slfg::buffers() as usize + 2
}

/// The next texture of the ring for an alpha of `size`, made anew at a
/// change of size.
fn next_texture(device: &ID3D12Device, size: [u32; 2]) -> Option<ID3D12Resource> {
    let mut held = lock(&TEXTURES);
    held.retired.retain_mut(|(_, left)| {
        *left = left.saturating_sub(1);
        *left > 0
    });
    let count = ring_len();
    if held.size != size || held.ring.len() != count {
        let old: Vec<_> = held.ring.drain(..).map(|t| (t, 2 * count)).collect();
        held.retired.extend(old);
        held.size = [0, 0];
        for _ in 0..count {
            let Some(texture) = make_texture(device, size) else {
                tracing::warn!(?size, "frame generation: no texture for the interface alpha");
                held.ring.clear();
                return None;
            };
            held.ring.push(texture);
        }
        held.size = size;
        held.next = 0;
    }
    let texture = held.ring[held.next].clone();
    held.next = (held.next + 1) % held.ring.len();
    Some(texture)
}

fn make_texture(device: &ID3D12Device, size: [u32; 2]) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation.
    let ok = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            None,
            &mut made,
        )
    };
    ok.ok().and(made)
}

/// The format to give DLSS-G as `uiBufferFormat` (`DXGI_FORMAT`): 0 until
/// an alpha is drawn, or when it is not wanted.
pub(crate) fn format() -> u32 {
    if wanted() && !lock(&TEXTURES).ring.is_empty() { FORMAT.0 as u32 } else { 0 }
}

/// Records on `list`, right after the title's interface composite drawn
/// with `pipeline` into `target`, the same draw (`draw`) into an alpha
/// texture of ours the size of `target`. Only in a list that captured the
/// scene before the composite (the frame without the interface it goes
/// with). Returns whether it recorded the draw: the caller then sets the
/// title's pipeline and targets again.
pub(crate) fn draw(host: &Host, list: &HostList, target: &ID3D12Resource, pipeline: &HostPipeline, draw: impl FnOnce()) -> bool {
    if !wanted() || !crate::hdr::hdr_active() {
        return false;
    }
    let scene = list.hdr_scene();
    if scene == 0 {
        return false;
    }
    let Some(variant) = variant_of(&pipeline.pso) else { return false };
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let size = [desc.Width as u32, desc.Height];
    let Some(texture) = next_texture(&host.device, size) else { return false };
    let rtv = host.rtv(0, Some(&texture), None);
    let t = crate::host::transition;
    crate::cardzones::own(list, crate::hudless::CARD_COPY);
    // SAFETY: an open list with the composite's root signature, arguments,
    // vertices, viewport and scissors set; our texture at rest.
    unsafe {
        list.list.ResourceBarrier(&[t(&texture, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        list.list.ClearRenderTargetView(rtv, &[1.0; 4], None);
        list.list.SetPipelineState(&variant);
        list.list.OMSetRenderTargets(1, Some(&rtv), false, None);
    }
    crate::query::outside(list, draw);
    // SAFETY: as above; the texture back at rest.
    unsafe {
        list.list.ResourceBarrier(&[t(&texture, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)])
    };
    list.keep(&texture);
    list.keep(&variant);
    lock(&HANDOFF).drawn(scene, (texture, size));
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(?size, pipeline = %pipeline.name, "frame generation: interface alpha drawn after the HDR interface composite (first time)");
    }
    true
}

/// An alpha from the list that drew it to the present that tags it.
struct Handoff<T> {
    /// Drawn in lists not submitted yet, by the list's HDR scene capture.
    pending: Vec<(u64, T)>,
    /// Drawn in the list submitted last, for the next present.
    ready: Option<T>,
}

/// The most lists [`Handoff::pending`] holds: a list neither submitted nor
/// let go by then is forgotten.
const PENDING_MOST: usize = 16;

impl<T> Handoff<T> {
    const fn new() -> Self {
        Handoff { pending: Vec::new(), ready: None }
    }

    fn drawn(&mut self, list: u64, alpha: T) {
        self.pending.retain(|(id, _)| *id != list);
        self.pending.push((list, alpha));
        if self.pending.len() > PENDING_MOST {
            self.pending.remove(0);
        }
    }

    fn submitted(&mut self, list: u64) {
        if let Some(i) = self.pending.iter().position(|(id, _)| *id == list) {
            self.ready = Some(self.pending.remove(i).1);
        }
    }

    fn cancelled(&mut self, list: u64) {
        self.pending.retain(|(id, _)| *id != list);
    }

    fn take(&mut self) -> Option<T> {
        self.ready.take()
    }
}

static HANDOFF: Mutex<Handoff<(ID3D12Resource, [u32; 2])>> = Mutex::new(Handoff::new());

/// The list with HDR scene capture `list` was submitted: its alpha is the
/// next present's.
pub(crate) fn submitted(list: u64) {
    lock(&HANDOFF).submitted(list);
}

/// The list with HDR scene capture `list` was let go unsubmitted.
pub(crate) fn cancelled(list: u64) {
    lock(&HANDOFF).cancelled(list);
}

/// The alpha for the present about to be made, once, with its size.
pub(crate) fn take() -> Option<(ID3D12Resource, [u32; 2])> {
    lock(&HANDOFF).take()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_BLEND;

    fn title_blend(src: D3D12_BLEND, dst: D3D12_BLEND) -> D3D12_RENDER_TARGET_BLEND_DESC {
        D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: src,
            DestBlend: dst,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0xf,
            ..Default::default()
        }
    }

    #[test]
    fn only_a_blend_that_takes_the_scene_away_by_the_alpha_gets_a_variant() {
        assert!(blends_by_alpha(&title_blend(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA)));
        assert!(blends_by_alpha(&title_blend(D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA)));
        assert!(!blends_by_alpha(&title_blend(D3D12_BLEND_ONE, D3D12_BLEND_ONE)));
        assert!(!blends_by_alpha(&title_blend(D3D12_BLEND_ZERO, D3D12_BLEND_INV_SRC_ALPHA)));
        let mut off = title_blend(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA);
        off.BlendEnable = false.into();
        assert!(!blends_by_alpha(&off));
    }

    #[test]
    fn the_variant_draws_one_alpha_target_without_depth() {
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            NumRenderTargets: 1,
            DSVFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
            ..Default::default()
        };
        desc.RTVFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
        desc.BlendState.RenderTarget[0] = title_blend(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA);
        desc.DepthStencilState.DepthEnable = true.into();
        alpha_only(&mut desc);
        assert_eq!((desc.NumRenderTargets, desc.RTVFormats[0], desc.RTVFormats[1]), (1, FORMAT, DXGI_FORMAT_UNKNOWN));
        assert_eq!(desc.DSVFormat, DXGI_FORMAT_UNKNOWN);
        assert!(!desc.DepthStencilState.DepthEnable.as_bool());
        let b = desc.BlendState.RenderTarget[0];
        assert_eq!((b.SrcBlend, b.DestBlend, b.BlendOp), (D3D12_BLEND_ZERO, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_OP_ADD));
        assert_eq!(b.RenderTargetWriteMask, D3D12_COLOR_WRITE_ENABLE_RED.0 as u8);
    }

    #[test]
    fn an_alpha_is_tagged_once_and_only_after_its_list_is_submitted() {
        let mut h = Handoff::new();
        h.drawn(7, "seven");
        assert_eq!(h.take(), None);
        h.submitted(7);
        assert_eq!(h.take(), Some("seven"));
        assert_eq!(h.take(), None);
        h.drawn(8, "eight");
        h.cancelled(8);
        h.submitted(8);
        assert_eq!(h.take(), None);
        h.drawn(9, "nine");
        h.drawn(10, "ten");
        h.submitted(9);
        h.submitted(10);
        assert_eq!(h.take(), Some("ten"));
        for id in 0..(PENDING_MOST as u64 + 4) {
            h.drawn(100 + id, "left");
        }
        assert_eq!(h.pending.len(), PENDING_MOST);
    }

    /// The variant's blend on the card, through the translation layer:
    /// over a target cleared to one, a shader that outputs a colour and an
    /// alpha leaves the alpha and nothing of the colour.
    #[test]
    fn the_variant_leaves_the_shader_alpha_in_the_target() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::{PCSTR, s};

        fn compile(source: &str, target: PCSTR) -> Option<ID3DBlob> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source lives through the call; out pointers ours.
            let ok = unsafe {
                D3DCompile(source.as_ptr().cast(), source.len(), PCSTR::null(), None, None, s!("main"), target, 0, 0, &mut code, None)
            };
            ok.ok().and(code)
        }
        let bytes = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
            // SAFETY: the blob's own bytes, alive while it is.
            pShaderBytecode: unsafe { b.GetBufferPointer() },
            BytecodeLength: unsafe { b.GetBufferSize() },
        };
        let vs = "float4 main(uint id : SV_VertexID) : SV_Position { float2 uv = float2((id << 1) & 2, id & 2); \
                  return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); }";
        let ps = "cbuffer c : register(b0) { float a; } float4 main() : SV_Target { return float4(0.75, 0.5, 0.25, a); }";
        let (Some(vs), Some(ps)) = (compile(vs, s!("vs_5_1")), compile(ps, s!("ps_5_1"))) else {
            eprintln!("no shader compiler: skipped");
            return;
        };
        // SAFETY: plain D3D12 objects, used on this thread, waited for
        // before they are read or dropped.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no D3D12 device: skipped");
                return;
            }
            let device = device.unwrap();
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 1 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let root_desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &param, ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()))
                .unwrap();
            // The title's composite as `make_variant` sees it, then the variant.
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: bytes(&vs),
                PS: bytes(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
            desc.BlendState.RenderTarget[0] = title_blend(D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA);
            alpha_only(&mut desc);
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).unwrap();

            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let rtvs: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
                .unwrap();
            let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
            let texture = make_texture(&device, [4, 4]).unwrap();
            device.CreateRenderTargetView(&texture, None, rtv);
            let readback_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let readback_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256 * 4,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut readback: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&readback_heap, D3D12_HEAP_FLAG_NONE, &readback_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback)
                .unwrap();
            let readback = readback.unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let t = crate::host::transition;

            for (round, alpha) in [0.0f32, 0.25, 0.5, 1.0].into_iter().enumerate() {
                allocator.Reset().unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso).unwrap();
                list.ResourceBarrier(&[t(&texture, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                list.ClearRenderTargetView(rtv, &[1.0; 4], None);
                list.SetGraphicsRootSignature(&root);
                list.SetGraphicsRoot32BitConstant(0, alpha.to_bits(), 0);
                list.RSSetViewports(&[D3D12_VIEWPORT { Width: 4.0, Height: 4.0, MaxDepth: 1.0, ..Default::default() }]);
                list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 4, bottom: 4 }]);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.DrawInstanced(3, 1, 0, 0);
                list.ResourceBarrier(&[t(&texture, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: FORMAT, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(texture.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                let _ = (std::mem::ManuallyDrop::into_inner(dst.pResource), std::mem::ManuallyDrop::into_inner(src.pResource));
                list.ResourceBarrier(&[t(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
                let value = round as u64 + 1;
                queue.Signal(&fence, value).unwrap();
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < value {
                    assert!(start.elapsed() < std::time::Duration::from_secs(10), "the draw did not finish");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let mut mapped = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut mapped)).unwrap();
                let rows = std::slice::from_raw_parts(mapped.cast::<u8>(), 256 * 4);
                let pixels: Vec<u8> = (0..4).flat_map(|y| rows[y * 256..y * 256 + 4].to_vec()).collect();
                readback.Unmap(0, None);
                let want = (alpha * 255.0).round() as u8;
                assert!(pixels.iter().all(|&p| p.abs_diff(want) <= 1), "alpha {alpha}: {pixels:?}, want {want}");
            }
        }
    }
}
