//! The NaN guard (`Options::nan_guard`, after longroad's): off, a translation
//! is the console's, byte for byte; on, a pixel program's float colour
//! exports carry the guard and still validate.

use super::container::SigElement;
use super::{Options, container, emit_with, nan_guard};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A pixel program exporting NaN, +inf, -inf and 1.0 to render target 0.
fn bad_colour() -> NativeProgram {
    let mut w = Vec::new();
    for (k, bits) in [0x7FC0_0000u32, 0x7F80_0000, 0xFF80_0000, 0x3F80_0000].into_iter().enumerate() {
        w.extend([0x7E00_02FF | (k as u32) << 17, bits]); // v_mov_b32 v<k>, literal
    }
    w.extend([0xF800_180F, 0x0302_0100]); // exp mrt0, v0, v1, v2, v3 done vm
    w.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0xF02, db_shader_control: 0, patches: vec![] },
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate(guard: u32) -> Vec<u8> {
    let native = bad_colour();
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let options = Options { nan_guard: guard, ..Default::default() };
    let on = emit_with(&c, &native, &p, &st, &io, &res, options).unwrap();
    #[cfg(windows)]
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut on.dxil.clone()).unwrap();
    }
    on.dxil
}

/// Off, or with only parts a pixel export does not have, the translation
/// is the default one; with the exports' part it is not.
#[test]
fn the_guard_reaches_colour_exports_only_when_asked() {
    let plain = translate(0);
    assert_eq!(translate(nan_guard::IMAGES | nan_guard::BUFFERS), plain);
    let guarded = translate(nan_guard::EXPORTS);
    assert_ne!(guarded, plain);
    assert!(guarded.len() > plain.len(), "the guard adds code");
}
