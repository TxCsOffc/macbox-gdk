//! Watches the title's acceleration-structure builder so the compacted
//! size it asks for is present when the title reads it
//! (`MACBOX_BVH_SIZE_ANSWER`, on with `MACBOX_BVH_BUILDER=1` unless `0`).
//!
//! The title writes a compacted-size query into a batched build element,
//! reads the answer slot a frame or two later without waiting for anything,
//! takes memory of that size and has the structure copied into it. The
//! builder's own compute program stores the answer on the GPU after the
//! call has returned. When our submission runs later than the console's
//! would, the title reads what the slot held before: another structure's
//! size, and the copy writes over its neighbours (dynamic structures that
//! overlap: rays through them hit the wrong geometry or nothing).
//!
//! The two builder methods involved are wrapped without changing what the
//! builder runs. The prebuild-info wrapper remembers the maximum result
//! size the builder told the title for each input shape (kinds, flags,
//! formats and counts; never addresses). At the batched build, that maximum
//! is written into every compacted-size slot, before the real call and
//! again after it. The title then never reads another structure's size: it
//! reads ours (enough for this structure) until the builder's own store
//! lands, and the builder's after.
//!
//! Approach and layouts after VIctory-Hydra's `dxr.rs` (GPL-3.0). There, the
//! builder's later stores are also kept off answered slots when shader
//! writes are copied back; here GPU stores land in title memory directly
//! (the Metal backend wraps it), so that part has no place.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// `MACBOX_BVH_SIZE_ANSWER`'s meaning: on unless `0` (or `off`).
pub(crate) fn parse_answers(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim(), "0" | "off"))
}

/// Whether compacted sizes are answered at the builder's call: the switch,
/// and the builder allowed to run at all (`MACBOX_BVH_BUILDER=1`).
pub fn answers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(windows)]
        let builder = crate::pipeline::builder::on();
        #[cfg(not(windows))]
        let builder = false;
        let on = parse_answers(std::env::var("MACBOX_BVH_SIZE_ANSWER").ok().as_deref()) && builder;
        if on {
            tracing::info!(
                "MACBOX_BVH_SIZE_ANSWER: compacted sizes of the BVH builder's batched builds are answered at its call with the size it told the title"
            );
        }
        on
    })
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`, as the title
/// passes it (48 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BuildDesc {
    dest: u64,
    inputs: Inputs,
    /// A refit or update's source structure (0 for a build).
    source: u64,
    scratch: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Inputs {
    top: bool,
    flags: u32,
    /// Instances, or geometry descs.
    count: u32,
    /// The descs are an array of pointers (`DescsLayout` 1), else an array.
    pointers: bool,
    descs: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes): what a size follows from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Geometry {
    Triangles { flags: u32, index_format: u32, vertex_format: u32, indices: u32, vertices: u32 },
    Boxes { flags: u32, count: u64 },
}

/// One element of the batched build's array: the standard desc, at 48 the
/// number of postbuild-info descs, and at 56 their address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Element {
    desc: BuildDesc,
    postbuilds: u32,
    postbuild_descs: u64,
}

const BUILD_DESC_BYTES: usize = 48;
const INPUTS_BYTES: usize = 24;
const GEOMETRY_DESC_BYTES: usize = 56;
const ELEMENT_BYTES: usize = 80;
const POSTBUILD_DESC_BYTES: usize = 16;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE`.
const COMPACTED_SIZE: u32 = 0;
const PERFORM_UPDATE: u32 = 0x20;

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from(dword(bytes, at)) | (u64::from(dword(bytes, at + 4)) << 32)
}

impl BuildDesc {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < BUILD_DESC_BYTES {
            return None;
        }
        Some(Self {
            dest: qword(bytes, 0),
            inputs: Inputs::parse(&bytes[8..])?,
            source: qword(bytes, 32),
            scratch: qword(bytes, 40),
        })
    }

    fn plausible(&self) -> bool {
        let address = |a: u64| a != 0 && a < 1 << 40 && a.is_multiple_of(256);
        address(self.dest)
            && self.inputs.flags < 0x100
            && self.inputs.count < 1 << 24
            && (self.inputs.count == 0 || self.inputs.descs != 0)
            && (self.source == 0 || address(self.source))
            && (self.inputs.flags & PERFORM_UPDATE == 0 || self.source != 0)
    }
}

impl Inputs {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < INPUTS_BYTES {
            return None;
        }
        let (kind, layout) = (dword(bytes, 0), dword(bytes, 12));
        if kind > 1 || layout > 1 {
            return None;
        }
        Some(Self {
            top: kind == 0,
            flags: dword(bytes, 4),
            count: dword(bytes, 8),
            pointers: layout == 1,
            descs: qword(bytes, 16),
        })
    }

    /// What the maximum size follows from: the input kind and flags and
    /// each geometry's kind, flags, formats and counts. Buffer addresses
    /// are not part of it: the builder is told sizes before data is placed.
    fn key(&self, geometries: &[Geometry]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.top, self.flags, self.count).hash(&mut h);
        for g in geometries {
            g.hash_into(&mut h);
        }
        h.finish()
    }
}

impl Geometry {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < GEOMETRY_DESC_BYTES {
            return None;
        }
        let flags = dword(bytes, 4);
        match dword(bytes, 0) {
            0 => Some(Self::Triangles {
                flags,
                index_format: dword(bytes, 16),
                vertex_format: dword(bytes, 20),
                indices: dword(bytes, 24),
                vertices: dword(bytes, 28),
            }),
            1 => Some(Self::Boxes { flags, count: qword(bytes, 8) }),
            _ => None,
        }
    }

    fn hash_into(&self, h: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        match *self {
            Geometry::Triangles { flags, index_format, vertex_format, indices, vertices } => {
                (0u8, flags, index_format, vertex_format, indices, vertices).hash(h);
            }
            Geometry::Boxes { flags, count } => (1u8, flags, count).hash(h),
        }
    }
}

impl Element {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < ELEMENT_BYTES {
            return None;
        }
        Some(Self {
            desc: BuildDesc::parse(bytes)?,
            postbuilds: dword(bytes, 48),
            postbuild_descs: qword(bytes, 56),
        })
    }
}

/// `len` bytes of committed title memory at `at`, if it can be read.
fn title_bytes(at: u64, len: usize) -> Option<Vec<u8>> {
    if at == 0 || len == 0 {
        return None;
    }
    #[cfg(windows)]
    if !crate::texture::committed(at as *const u8, len) {
        return None;
    }
    // SAFETY: committed memory (tests: their own buffers), read while the
    // title's calling thread waits in one of the wrappers below.
    Some(unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec())
}

/// Writes `size` into the title's slot at `slot`.
fn put_answer(slot: u64, size: u64) {
    let bytes = size.to_le_bytes();
    #[cfg(windows)]
    crate::host::write_mapped(slot as *mut u8, bytes.as_ptr(), bytes.len());
    // SAFETY: tests: a slot of their own.
    #[cfg(not(windows))]
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot as *mut u8, bytes.len());
    }
}

/// The geometry descs of bottom-level `inputs`, all or none.
fn geometries(inputs: &Inputs) -> Option<Vec<Geometry>> {
    if inputs.top {
        return Some(Vec::new());
    }
    let n = inputs.count as usize;
    if n == 0 || n > 4096 {
        return None;
    }
    if inputs.pointers {
        let pointers = title_bytes(inputs.descs, 8 * n)?;
        (0..n)
            .map(|k| Geometry::parse(&title_bytes(qword(&pointers, 8 * k), GEOMETRY_DESC_BYTES)?))
            .collect()
    } else {
        title_bytes(inputs.descs, GEOMETRY_DESC_BYTES * n)?
            .chunks_exact(GEOMETRY_DESC_BYTES)
            .map(Geometry::parse)
            .collect()
    }
}

/// Maximum result sizes the builder told the title, by input shape, with a
/// bound on how many are remembered.
#[derive(Default)]
struct Told {
    sizes: HashMap<u64, u64>,
    order: VecDeque<u64>,
}

const TOLD: usize = 4096;

impl Told {
    fn put(&mut self, key: u64, size: u64) {
        if self.sizes.insert(key, size).is_some() {
            return;
        }
        self.order.push_back(key);
        if self.order.len() > TOLD
            && let Some(oldest) = self.order.pop_front()
        {
            self.sizes.remove(&oldest);
        }
    }
}

static TOLD_SIZES: std::sync::LazyLock<Mutex<Told>> = std::sync::LazyLock::new(Mutex::default);
/// Title calls to the builder's prebuild method, without and with a stream
/// desc. A size asked again uses the title's form only when it was seen.
static STREAMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Slots answered, and those answered with a size asked again (for the
/// frame line).
static ANSWERED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

type Prebuild = extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut u64);

/// The real builder methods, where the title's imports pointed.
static REAL: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
const BATCHED: usize = 0;
const PREBUILD: usize = 1;

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`: the
/// sizes the builder says a structure and its scratch memory need.
extern "system" fn prebuild(this: *mut c_void, inputs: *const c_void, stream: *const c_void, info: *mut u64) {
    let real = REAL[PREBUILD].load(Ordering::Relaxed);
    if real == 0 {
        return;
    }
    // SAFETY: the builder's method, with the title's arguments.
    let real: Prebuild = unsafe { std::mem::transmute(real) };
    real(this, inputs, stream, info);
    STREAMS[usize::from(!stream.is_null())].fetch_add(1, Ordering::Relaxed);
    let read = title_bytes(inputs as u64, INPUTS_BYTES).as_deref().and_then(Inputs::parse);
    let said = title_bytes(info as u64, 24).map(|b| qword(&b, 0));
    let key = read.as_ref().and_then(|i| Some(i.key(&geometries(i)?)));
    if let (Some(key), Some(size)) = (key, said) {
        TOLD_SIZES.lock().unwrap_or_else(|e| e.into_inner()).put(key, size);
    }
}

/// The most bytes a structure of `inputs` can take, as the builder itself
/// said: remembered from the title's prebuild call, else asked again when
/// the title was seen to ask without a stream desc.
fn max_size(this: *mut c_void, inputs: &Inputs, at: u64) -> Option<(u64, bool)> {
    let told = geometries(inputs).and_then(|g| {
        TOLD_SIZES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sizes
            .get(&inputs.key(&g))
            .copied()
    });
    let size = match told {
        Some(size) => (size, false),
        None => {
            let real = REAL[PREBUILD].load(Ordering::Relaxed);
            if real == 0 || STREAMS[0].load(Ordering::Relaxed) == 0 || STREAMS[1].load(Ordering::Relaxed) != 0 {
                return None;
            }
            let mut info = [0u64; 3];
            // SAFETY: the builder's method, with the builder the title is
            // calling and the inputs the title passed to the batched build.
            let real: Prebuild = unsafe { std::mem::transmute(real) };
            real(this, at as *const c_void, std::ptr::null(), info.as_mut_ptr());
            (info[0], true)
        }
    };
    (size.0 != 0 && size.0 < 1 << 32).then_some(size)
}

/// Writes the answer into each compacted-size slot of a batched build:
/// the slots and sizes written.
fn answer_sizes(this: *mut c_void, n: u32, descs: u64) -> Vec<(u64, u64)> {
    let mut answered = Vec::new();
    let Some(bytes) = title_bytes(descs, ELEMENT_BYTES * (n as usize).min(4096)) else {
        return answered;
    };
    for (k, bytes) in bytes.chunks_exact(ELEMENT_BYTES).enumerate() {
        let Some(element) = Element::parse(bytes).filter(|e| e.desc.plausible() && (1..=8).contains(&e.postbuilds)) else {
            continue;
        };
        let Some(posts) = title_bytes(element.postbuild_descs, POSTBUILD_DESC_BYTES * element.postbuilds as usize) else {
            continue;
        };
        for post in posts.chunks_exact(POSTBUILD_DESC_BYTES) {
            let (slot, kind) = (qword(post, 0), dword(post, 8));
            if kind != COMPACTED_SIZE || title_bytes(slot, 8).is_none() {
                continue;
            }
            let inputs_at = descs + (k * ELEMENT_BYTES + 8) as u64;
            let Some((size, again)) = max_size(this, &element.desc.inputs, inputs_at) else {
                continue;
            };
            put_answer(slot, size);
            ANSWERED[usize::from(again)].fetch_add(1, Ordering::Relaxed);
            answered.push((slot, size));
        }
    }
    answered
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
extern "system" fn batched(this: *mut c_void, list: *mut c_void, n: u32, descs: *const c_void) {
    let answered = answer_sizes(this, n, descs as u64);
    let real = REAL[BATCHED].load(Ordering::Relaxed);
    if real != 0 {
        // SAFETY: the method the title imported, with the title's arguments.
        let real: extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void) =
            unsafe { std::mem::transmute(real) };
        real(this, list, n, descs);
    }
    // The builder may have recorded a size while it ran; the title needs
    // ours when it reads the slot.
    for (slot, size) in answered {
        if title_bytes(slot, 8).is_some_and(|b| qword(&b, 0) != size) {
            put_answer(slot, size);
        }
    }
}

/// Says how many slots were answered, once a while (with the frame line).
pub(crate) fn log() {
    let [told, again] = [0, 1].map(|k| ANSWERED[k].swap(0, Ordering::Relaxed));
    if told + again != 0 {
        tracing::info!(told, asked_again = again, "BVH compacted sizes answered at the builder's call (MACBOX_BVH_SIZE_ANSWER)");
    }
}

const BATCHED_SYMBOL: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const PREBUILD_SYMBOL: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";

fn wrapper_of(symbol: &str) -> Option<(usize, usize)> {
    match symbol {
        BATCHED_SYMBOL => Some((BATCHED, batched as *const () as usize)),
        PREBUILD_SYMBOL => Some((PREBUILD, prebuild as *const () as usize)),
        _ => None,
    }
}

/// The address to bind instead of the builder's own method `symbol` (found
/// at `real`), when compacted sizes are answered and it is one of the two
/// methods involved.
pub fn hook(symbol: &str, real: usize) -> Option<usize> {
    if !answers() {
        return None;
    }
    let (which, wrapper) = wrapper_of(symbol)?;
    REAL[which].store(real, Ordering::Relaxed);
    tracing::info!(symbol, "BVH builder method wrapped (MACBOX_BVH_SIZE_ANSWER)");
    Some(wrapper)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc_bytes(dest: u64, flags: u32, count: u32, descs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(dest.to_le_bytes()); // result
        b.extend(1u32.to_le_bytes()); // bottom level
        b.extend(flags.to_le_bytes());
        b.extend(count.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // desc layout: an array
        b.extend(descs.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // source
        b.extend(0x1_dc00_0000u64.to_le_bytes()); // scratch
        assert_eq!(b.len(), BUILD_DESC_BYTES);
        b
    }

    fn element_bytes(desc: &[u8], postbuilds: u32, postbuild_descs: u64) -> Vec<u8> {
        let mut b = desc.to_vec();
        b.extend(u64::from(postbuilds).to_le_bytes());
        b.extend(postbuild_descs.to_le_bytes());
        b.extend([0u8; 16]);
        assert_eq!(b.len(), ELEMENT_BYTES);
        b
    }

    fn triangles(indices: u32, vertices: u32) -> Geometry {
        Geometry::Triangles { flags: 1, index_format: 57, vertex_format: 6, indices, vertices }
    }

    fn geometry_bytes(indices: u32, vertices: u32) -> Vec<u8> {
        let mut b = vec![0u8; GEOMETRY_DESC_BYTES];
        b[0..4].copy_from_slice(&0u32.to_le_bytes()); // triangles
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        b[16..20].copy_from_slice(&57u32.to_le_bytes());
        b[20..24].copy_from_slice(&6u32.to_le_bytes());
        b[24..28].copy_from_slice(&indices.to_le_bytes());
        b[28..32].copy_from_slice(&vertices.to_le_bytes());
        b
    }

    #[test]
    fn sizes_are_answered_unless_switched_off() {
        assert!(parse_answers(None));
        assert!(parse_answers(Some("1")));
        assert!(!parse_answers(Some(" 0 ")));
        assert!(!parse_answers(Some("off")));
    }

    #[test]
    fn only_the_two_methods_are_wrapped() {
        assert_eq!(wrapper_of(BATCHED_SYMBOL).map(|w| w.0), Some(BATCHED));
        assert_eq!(wrapper_of(PREBUILD_SYMBOL).map(|w| w.0), Some(PREBUILD));
        assert_eq!(wrapper_of("?SomethingElse@XboxBvhBuilder@@QEAAXXZ"), None);
    }

    #[test]
    fn a_batched_element_holds_its_postbuild_descs() {
        let desc = desc_bytes(0xd_6000_8700, 0xa, 1, 0xd_1000_6ed0);
        let e = element_bytes(&desc, 1, 0x5f_f000_5d50);
        let got = Element::parse(&e).unwrap();
        assert_eq!((got.desc.dest, got.postbuilds, got.postbuild_descs), (0xd_6000_8700, 1, 0x5f_f000_5d50));
        assert!(got.desc.plausible());
        assert_eq!(got.desc.inputs, Inputs::parse(&desc[8..]).unwrap());
        assert_eq!(Element::parse(&e[..72]), None);
    }

    #[test]
    fn sizes_follow_from_counts_not_from_addresses() {
        let inputs = |flags, descs| Inputs { top: false, flags, count: 1, pointers: false, descs };
        let key = inputs(0xa, 0x1000).key(&[triangles(300, 120)]);
        assert_eq!(key, inputs(0xa, 0x2000).key(&[triangles(300, 120)]));
        assert_ne!(key, inputs(0xa, 0x1000).key(&[triangles(303, 120)]));
        assert_ne!(key, inputs(0xa, 0x1000).key(&[triangles(300, 121)]));
        assert_ne!(key, inputs(0xb, 0x1000).key(&[triangles(300, 120)]));
        assert_ne!(key, inputs(0xa, 0x1000).key(&[Geometry::Boxes { flags: 1, count: 100 }]));
    }

    #[test]
    fn told_sizes_are_bounded() {
        let mut told = Told::default();
        for key in 0..TOLD as u64 + 10 {
            told.put(key, key + 1);
        }
        told.put(TOLD as u64 + 9, 7);
        assert_eq!((told.sizes.len(), told.order.len()), (TOLD, TOLD));
        assert_eq!(told.sizes.get(&9), None);
        assert_eq!(told.sizes.get(&10), Some(&11));
        assert_eq!(told.sizes.get(&(TOLD as u64 + 9)), Some(&7));
    }

    /// The builder's prebuild method in the test below: 0x1000 a geometry.
    extern "system" fn told(_: *mut c_void, inputs: *const c_void, _: *const c_void, info: *mut u64) {
        // SAFETY: the test's inputs and its three qwords.
        unsafe {
            let n = inputs.cast::<u32>().add(2).read_unaligned();
            info.write(u64::from(n) * 0x1000);
            info.add(1).write(0x40);
            info.add(2).write(0x20);
        }
    }

    #[test]
    fn a_compacted_size_is_answered_with_what_the_builder_said() {
        let post = |slot: u64, kind: u32| {
            let mut b = slot.to_le_bytes().to_vec();
            b.extend(u64::from(kind).to_le_bytes());
            b
        };
        REAL[PREBUILD].store(told as *const () as usize, Ordering::Relaxed);
        let mut slots = Box::new([0xAAAAu64; 4]);
        let base = slots.as_mut_ptr() as u64;
        let slot = |k: u64| base + 8 * k;
        let posts = [
            post(slot(0), COMPACTED_SIZE),
            post(slot(1), COMPACTED_SIZE),
            [post(slot(2), COMPACTED_SIZE), post(slot(3), 3)].concat(),
        ];
        // The title asks the first structure's size before the build.
        let asked = geometry_bytes(300, 120);
        let asked_desc = desc_bytes(0x100, 0xa, 2, asked.as_ptr() as u64);
        let mut info = [0u64; 3];
        prebuild(std::ptr::null_mut(), asked_desc[8..].as_ptr().cast(), std::ptr::null(), info.as_mut_ptr());
        assert_eq!(info[0], 0x2000);
        // Three builds: one was told, two are asked of the builder again.
        let (one, two, three) = (geometry_bytes(600, 120), geometry_bytes(30, 90), geometry_bytes(30, 90));
        let descs = [
            element_bytes(&desc_bytes(0xd_6000_0100, 0xa, 2, one.as_ptr() as u64), 1, posts[0].as_ptr() as u64),
            element_bytes(&desc_bytes(0xd_6000_4100, 0xa, 3, two.as_ptr() as u64), 1, posts[1].as_ptr() as u64),
            element_bytes(&desc_bytes(0xd_6000_8100, 0xa, 1, three.as_ptr() as u64), 2, posts[2].as_ptr() as u64),
        ];
        let elements = [descs[0].as_slice(), descs[1].as_slice(), descs[2].as_slice()].concat();
        let answered = answer_sizes(std::ptr::null_mut(), 3, elements.as_ptr() as u64);
        assert_eq!(answered, [(slot(0), 0x2000), (slot(1), 0x3000), (slot(2), 0x1000)]);
        // A slot asked for another kind of information is left alone.
        // SAFETY: the test's own slots, written through raw pointers above.
        let now = unsafe { std::ptr::read_volatile(slots.as_ptr().cast::<[u64; 4]>()) };
        assert_eq!(now, [0x2000, 0x3000, 0x1000, 0xAAAA]);
    }
}
