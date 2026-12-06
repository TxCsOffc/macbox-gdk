//! A title pipeline's quad mask variant (`crate::quad_mask`): which shaders
//! it is made of, how it is told from the pipeline, and that it takes the
//! plain pipeline's graphics state.

use std::sync::Arc;

use super::host::GraphicsState;
use super::make::Pending;
use super::{Shader, Translated, quad_shaders};

/// A pixel or vertex shader as the title made it, with a container of some bytes
/// (never translated here).
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    Arc::new(Shader::with_hash(stage, bytes, blake3::hash(bytes)))
}

/// A DXBC container of one output signature part: a position at `row`.
fn position_container(row: u32) -> Vec<u8> {
    let mut osg1 = Vec::new();
    // One element, its row at byte 8; the name follows it.
    osg1.extend([1u32, 8].iter().flat_map(|w| w.to_le_bytes()));
    // stream, name offset, semantic index, system value (1: position), type
    // (3: float), register, then mask and read-write mask bytes.
    for w in [0, 40, 0, 1, 3, row] {
        osg1.extend(w.to_le_bytes());
    }
    osg1.extend([0xF, 0, 0, 0]);
    osg1.extend(0u32.to_le_bytes());
    osg1.extend(b"SV_Position\0");
    let mut out = Vec::new();
    out.extend(b"DXBC");
    out.extend([0u8; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((36 + 8 + osg1.len() as u32).to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(36u32.to_le_bytes());
    out.extend(b"OSG1");
    out.extend((osg1.len() as u32).to_le_bytes());
    out.extend(osg1);
    out
}

/// A vertex shader already translated, whose output signature has the
/// position at `row`.
fn translated_first_stage(row: u32) -> Arc<Shader> {
    let s = shader("vertex", b"a vertex program");
    let host = gdk_shader::emit::HostShader {
        stage: gdk_shader::native::HwStage::Vs,
        dxil: position_container(row),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_srv_bytes: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        host_reads: Default::default(),
    };
    let _ = s.translated.set(Some(Translated { host, used: Vec::new() }));
    s
}

#[test]
fn a_pixel_shaders_variant_is_its_container_translated_as_the_variant() {
    let ps = shader("pixel", b"a pixel program");
    let variant = ps.quad_variant().expect("a variant");
    assert_eq!(variant.stage, "pixel");
    // Told from the program wherever shaders are named, keyed, or linked.
    assert_eq!(variant.hash, format!("{}-quad", ps.hash));
    assert_ne!(variant.full_hash, ps.full_hash);
    assert_eq!(variant.size, ps.size);
    assert_eq!(*variant.container.lock().unwrap(), b"a pixel program");
    assert_eq!(variant.options.map(|o| o.quad_mask), Some(true));
    assert!(ps.options.is_none(), "the program itself is translated as before");
    // Made once per program.
    assert!(Arc::ptr_eq(&variant, &ps.quad_variant().unwrap()));
    // The variant of the same bytes found by another handle to them.
    let same = shader("pixel", b"a pixel program");
    assert!(Arc::ptr_eq(&variant, &same.quad_variant().unwrap()));
    // Two programs, two variants.
    let other = shader("pixel", b"another pixel program").quad_variant().unwrap();
    assert_ne!((other.hash.clone(), other.full_hash), (variant.hash.clone(), variant.full_hash));
}

#[test]
fn only_a_plain_pixel_shader_with_its_container_has_a_variant() {
    assert!(shader("vertex", b"v").quad_variant().is_none());
    assert!(shader("compute", b"c").quad_variant().is_none());
    // A variant has none of its own.
    let variant = shader("pixel", b"p").quad_variant().unwrap();
    assert!(variant.quad_variant().is_none());
    // A pixel stage without a container (the variant of a pipeline without a pixel program).
    let first = translated_first_stage(0);
    let stage = Shader::quad_mask_stage(&first).expect("a stage");
    assert!(stage.quad_variant().is_none());
    // A program whose container is gone is drawn whole.
    let gone = shader("pixel", b"gone");
    *gone.container.lock().unwrap() = Vec::new();
    assert!(gone.quad_variant().is_none());
}

#[test]
fn a_pipeline_with_a_pixel_program_gets_the_variant_in_its_place() {
    let vs = shader("vertex", b"a vertex program");
    let ps = shader("pixel", b"a pixel program");
    let made = quad_shaders(&[vs.clone(), ps.clone()]).expect("shaders");
    assert_eq!(made.len(), 2);
    assert!(Arc::ptr_eq(&made[0], &vs), "the first stage is shared");
    assert!(Arc::ptr_eq(&made[1], &ps.quad_variant().unwrap()));
    // Compute pipelines have none.
    assert!(quad_shaders(&[shader("compute", b"c")]).is_none());
}

#[test]
fn a_pipeline_without_a_pixel_program_gets_a_stage_that_only_kills() {
    let vs = translated_first_stage(2);
    let made = quad_shaders(&[vs.clone()]).expect("shaders");
    assert_eq!(made.len(), 2);
    assert!(Arc::ptr_eq(&made[0], &vs));
    let stage = &made[1];
    assert_eq!(stage.stage, "pixel");
    assert_eq!(stage.hash, format!("{}-quad-ps", vs.hash));
    // Nothing to translate or link: no container, a translation made.
    assert_eq!(stage.size, 0);
    let t = stage.translated().expect("translated");
    assert_eq!(t.host.stage, gdk_shader::native::HwStage::Ps);
    assert!(!t.stores());
    assert_eq!(t.host.user_data.len(), 1);
    assert_eq!(t.host.user_data[0].root, gdk_shader::native::RootType::Other(gdk_shader::emit::USER_QUAD_MASK));
    // A first stage that is not translated, or writes no position, has none.
    assert!(quad_shaders(&[shader("vertex", b"untranslated")]).is_none());
    let mut no_position = translated_first_stage(0);
    let t = Translated { host: gdk_shader::emit::HostShader { dxil: Vec::new(), ..no_position.translated().unwrap().host.clone() }, used: Vec::new() };
    no_position = shader("vertex", b"no position");
    let _ = no_position.translated.set(Some(t));
    assert!(quad_shaders(&[no_position]).is_none());
}

#[test]
fn the_variant_pipeline_has_the_graphics_state_and_a_key_of_its_own() {
    let state = Box::new(GraphicsState::default());
    let vs = shader("vertex", b"a vertex program");
    let ps = shader("pixel", b"a pixel program");
    let plain = Pending::new(vec![vs.clone(), ps.clone()], Some(state), &[]);
    let variant = plain.with_shaders(quad_shaders(&[vs, ps]).unwrap(), &[]);
    assert!(Arc::ptr_eq(plain.graphics.as_ref().unwrap(), variant.graphics.as_ref().unwrap()));
    assert_ne!(plain.key, variant.key);
    // The key is of the program's hash and state alone: made again, the same.
    let again = plain.with_shaders(quad_shaders(&[shader("vertex", b"a vertex program"), shader("pixel", b"a pixel program")]).unwrap(), &[]);
    assert_eq!(again.key, variant.key);
}

#[test]
fn a_translated_program_that_may_store_is_not_dropped_for_no_pixel() {
    let mut t = translated_first_stage(0).translated().map(|t| Translated { host: t.host.clone(), used: Vec::new() }).unwrap();
    assert!(!t.stores());
    t.host.root_uavs = vec![1];
    assert!(t.stores());
    t.host.root_uavs.clear();
    t.host.heap_writes = true;
    assert!(t.stores());
    t.host.heap_writes = false;
    t.host.memory_writes = true;
    assert!(t.stores());
    t.host.memory_writes = false;
    t.used.push(gdk_shader::UsedResource {
        kind: gdk_shader::ResourceType::Uav,
        root: gdk_shader::RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot: 0,
    });
    assert!(t.stores());
}
