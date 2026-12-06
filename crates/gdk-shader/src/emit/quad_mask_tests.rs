//! The quad mask variant of a pixel program (`Options::quad_mask`) and the
//! pixel stage of a pipeline without one ([`quad_mask_ps`]): what they begin
//! with, where they read the mask, which bit is which pixel of the quad, and
//! what they leave alone. The GPU test (Windows hosts) draws with a variant
//! and reads back which pixels were written.

use super::container::{self, SigElement};
use super::lower::{self, Mac};
use super::shader::Shader;
use super::{Options, USER_QUAD_MASK, emit_with, quad_mask_ps};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootParam, RootType, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
/// `DB_SHADER_CONTROL` with the depth test before the shader (bit 12), and
/// the position's four floats as inputs.
const DEPTH_FIRST: u32 = 0x1450;
const POSITION: u32 = 0xF02;

const VARIANT: Mac = Mac { quad_mask: true, ..PLAIN };
const PLAIN: Mac = Mac {
    early_depth: false,
    lock_helpers: false,
    lock_keys: false,
    lds_order: false,
    exchange: false,
    uav_level0: false,
    walk: false,
    across: false,
    wide_loads: false,
    f16_host: false,
    quad_swap: false,
    bvh_miss: false,
    lds_rounds: false,
    descriptor_as_data: false,
    whole_wave: false,
    whole_wave_no_lds: false,
    code_table_loads: false,
    cross_page_reads: false,
    frame_seconds_at: None,
    uniform_strict: false,
    halves_order: false,
    fast_math: false,
    fast_first: false,
    fast_flush: false,
    no_read_marks: false,
    no_write_marks: false,
    host_read_marks: false,
    read_marks_verify: false,
    nan_guard: 0,
    quad_mask: false,
};

fn element(name: &str, kind: u8, row: Option<u32>) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row,
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

/// A pixel program: four constants to render target 0.
fn colour() -> Vec<u32> {
    let mut w: Vec<u32> = (0..4).map(|k| 0x7E00_0200 | (k as u32) << 17 | (128 + k as u32)).collect();
    w.extend([0xF800_180F, 0x0302_0100]); // exp mrt0, v0, v1, v2, v3 done vm
    w.push(S_ENDPGM);
    w
}

fn pixel(words: &[u32], layout: Vec<RootParam>) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout,
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: POSITION, db_shader_control: DEPTH_FIRST, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lowered(native: &NativeProgram, inputs: Vec<SigElement>, mac: Mac) -> lower::Lowered {
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs,
        outputs: vec![element("SV_Target", 16, Some(0))],
        prims: vec![],
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        view_marks: false,
    })
    .unwrap()
}

/// The input rows of a translation as written: `(system value, row, components
/// declared, components read)`.
fn rows_of(dxil: &[u8]) -> Vec<(u32, u32, u8, u8)> {
    let c = Container::parse(dxil).unwrap();
    let part = c.part(FourCC::ISG1).expect("an input signature").data;
    let word = |at: usize| u32::from_le_bytes(part[at..at + 4].try_into().unwrap());
    (0..word(0) as usize)
        .map(|i| {
            let at = 8 + 32 * i;
            (word(at + 12), word(at + 20), part[at + 24], part[at + 25])
        })
        .collect()
}

/// The calls before the first `discard` are those that read the position
/// and the mask: nothing of the program's own comes first.
#[test]
fn the_variant_begins_with_the_kill_by_the_mask() {
    let native = pixel(&colour(), vec![]);
    let variant = lowered(&native, vec![], VARIANT);
    let at = |calls: &[String], name: &str| calls.iter().position(|c| c == name);
    let kill = at(&variant.calls, "dx.op.discard").expect("a kill");
    assert_eq!(variant.calls.iter().filter(|c| *c == "dx.op.discard").count(), 1);
    let export = at(&variant.calls, "dx.op.storeOutput.f32").expect("the program's export");
    assert!(kill < export, "{:?}", variant.calls);
    for before in &variant.calls[..kill] {
        assert!(
            matches!(
                before.as_str(),
                "dx.op.createHandleFromBinding"
                    | "dx.op.annotateHandle"
                    | "dx.op.cbufferLoadLegacy.i32"
                    | "dx.op.loadInput.f32"
            ),
            "{before} before the kill: {:?}",
            variant.calls
        );
    }
    // Both coordinates are read, the mask once.
    assert_eq!(variant.calls.iter().filter(|c| *c == "dx.op.loadInput.f32").count(), 2);
    // The plain translation never kills.
    let plain = lowered(&native, vec![], PLAIN);
    assert!(at(&plain.calls, "dx.op.discard").is_none(), "{:?}", plain.calls);
    assert!(plain.user_data.iter().all(|u| u.root != RootType::Other(USER_QUAD_MASK)));
}

/// The mask is one user-data dword of the host's, past every dword the
/// program's own root parameters take.
#[test]
fn the_mask_dword_is_past_the_programs_user_data() {
    let layout = |user_data, sgprs| RootParam {
        root: RootType::Constants,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot: 0,
    };
    for (layout, free) in [(vec![], 0), (vec![layout(0, 1)], 1), (vec![layout(2, 4)], 6)] {
        let l = lowered(&pixel(&colour(), layout), vec![], VARIANT);
        let mask: Vec<_> = l.user_data.iter().filter(|u| u.root == RootType::Other(USER_QUAD_MASK)).collect();
        assert_eq!(mask.len(), 1);
        assert_eq!((mask[0].index, mask[0].dword), (free, 0));
    }
}

/// `SV_Position` is a row of its own after the program's inputs, with its x
/// and y read; a program that already reads it keeps its element.
#[test]
fn the_variant_reads_the_position_in_a_row_of_its_own_or_the_programs() {
    let native = pixel(&colour(), vec![]);
    let other = element("TEXCOORD", 0, Some(2));
    let l = lowered(&native, vec![other.clone()], VARIANT);
    // System value 1 is the position. Its x and y are read; the other row's
    // components are the program's.
    let at_position = |rows: &[(u32, u32, u8, u8)]| rows.iter().copied().filter(|r| r.0 == 1).collect::<Vec<_>>();
    let rows = rows_of(&l.dxil);
    assert_eq!(at_position(&rows), [(1, 3, 0xF, 0b11)]);
    assert_eq!(rows.iter().filter(|r| r.0 == 0).count(), 1, "{rows:?}");
    // No inputs at all: row 0.
    assert_eq!(at_position(&rows_of(&lowered(&native, vec![], VARIANT).dxil)), [(1, 0, 0xF, 0b11)]);
    // The program's own position, here at row 1: no second one.
    let mut position = element("SV_Position", 3, Some(1));
    position.interp = 4;
    let own = rows_of(&lowered(&native, vec![other, position], VARIANT).dxil);
    assert_eq!(at_position(&own), [(1, 1, 0xF, 0b11)]);
    // One the console declared for z and w only is declared whole: the
    // variant reads x and y.
    let mut narrow = element("SV_Position", 3, Some(1));
    (narrow.col, narrow.cols) = (2, 2);
    let narrow = rows_of(&lowered(&native, vec![narrow], VARIANT).dxil);
    assert_eq!(at_position(&narrow), [(1, 1, 0xF, 0b11)]);
    // The plain translation does not read it.
    assert!(at_position(&rows_of(&lowered(&native, vec![], PLAIN).dxil)).is_empty());
}

/// A killed pixel must not write depth or stencil, so a program that asks
/// for the depth test first is not given the early depth-stencil flag in its
/// variant, with the setting on or off.
#[test]
fn the_variant_is_not_depth_tested_before_it_runs() {
    let native = pixel(&colour(), vec![]);
    let early = Mac { early_depth: true, ..PLAIN };
    assert!(lowered(&native, vec![], early).early_depth, "the plain program asks for it");
    let variant = lowered(&native, vec![], Mac { early_depth: true, ..VARIANT });
    assert!(!variant.early_depth);
    assert!(!lowered(&native, vec![], VARIANT).early_depth);
}

/// `Options::quad_mask` reaches the translation through `emit_with`, changes
/// pixel programs only, and leaves the plain translation as it was.
#[test]
fn the_option_changes_pixel_programs_only() {
    let osg1 = container::signature(&[element("SV_Target", 16, Some(0))], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let emit = |native: &NativeProgram, quad_mask| {
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, native).unwrap();
        emit_with(&c, native, &p, &st, &io, &res, Options { quad_mask, ..Default::default() }).unwrap()
    };
    let ps = pixel(&colour(), vec![]);
    let (off, on) = (emit(&ps, false), emit(&ps, true));
    assert_ne!(on.dxil, off.dxil);
    assert_eq!(off.user_data, []);
    assert_eq!(on.user_data.len(), 1);
    assert_eq!(on.user_data[0].root, RootType::Other(USER_QUAD_MASK));
    // The dword is in the buffer the root signature gives the stage.
    assert_eq!(on.user_data_dwords(), 4);
    let cs = NativeProgram {
        stage: HwStage::Cs,
        io: StageIo::Cs(crate::native::ComputeIo { rsrc2: 2 << 1, threads: [1, 1, 1] }),
        code: [0x7E00_0280, S_ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect(),
        ..pixel(&[], vec![])
    };
    assert_eq!(emit(&cs, true).dxil, emit(&cs, false).dxil);
}

/// The mask picks the pixel of the quad: bit `(x & 1) | (y & 1) << 1`, so
/// from the low bit up (even, even), (odd, even), (even, odd), (odd, odd);
/// a pixel is killed when its bit is clear. The kill is run on a CPU here
/// over every mask, and positions in several quads and at the sample
/// positions of a pixel.
#[test]
fn the_mask_bits_are_x_then_y_within_the_quad() {
    let mut s = Shader::new(true);
    let mut position = element("SV_Position", 3, Some(0));
    position.interp = 4;
    s.inputs = vec![position];
    let b = s.entry;
    for mask in 0..16u32 {
        let m = s.m.i32(mask);
        s.kill_by_quad_mask(b, 0, m);
        let kill = s.m.written_call_operands("dx.op.discard").pop().expect("a kill")[1];
        for (x, y) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1), (2, 3), (7, 6), (1919, 1079), (3840, 2159)] {
            // loadInput(element, row, component): the position's x and y at
            // the pixel's centre, or a sample off it.
            for offset in [0.5f32, 0.25, 0.75] {
                let read = |name: &str, args: &[u32]| -> u32 {
                    assert_eq!(name, "dx.op.loadInput.f32");
                    // operands: the opcode, the element, the row, the component.
                    assert_eq!((args[1], args[2]), (0, 0));
                    match args[3] {
                        0 => (x as f32 + offset).to_bits(),
                        1 => (y as f32 + offset).to_bits(),
                        c => panic!("component {c}"),
                    }
                };
                let killed = s.m.eval(kill, &read) != 0;
                let bit = (x & 1) | (y & 1) << 1;
                assert_eq!(killed, mask >> bit & 1 == 0, "mask {mask:#x} pixel ({x}, {y})");
            }
        }
    }
    // The components read: x and y alone.
    assert_eq!(s.inputs[0].usage, 0b11);
}

/// A first stage's container whose output signature is `outputs`.
fn first_stage(outputs: &[SigElement]) -> Vec<u8> {
    crate::dxbc::build(&[(FourCC::OSG1, &container::signature(outputs, false))])
}

/// The stage of a pipeline without a pixel program reads the position the
/// first stage writes, at its row, kills by the mask and writes nothing.
#[test]
fn the_depth_only_stage_reads_the_first_stages_position_and_only_kills() {
    let mut position = element("SV_Position", 3, Some(2));
    position.usage = 0xF;
    let texcoord = element("TEXCOORD", 0, Some(0));
    let ps = quad_mask_ps(&first_stage(&[texcoord, position])).expect("a stage");
    assert_eq!(ps.stage, HwStage::Ps);
    assert_eq!(rows_of(&ps.dxil), [(1, 2, 0xF, 0b11)]);
    assert_eq!(ps.user_data.len(), 1);
    assert_eq!((ps.user_data[0].index, ps.user_data[0].root), (0, RootType::Other(USER_QUAD_MASK)));
    assert_eq!(ps.user_data_dwords(), 4);
    assert!(ps.root_cbvs.is_empty() && ps.root_srvs.is_empty() && ps.root_uavs.is_empty());
    assert!(!ps.memory && !ps.memory_writes && !ps.view_marks && !ps.heap);
    // Its output signature is empty: no target, depth or stencil.
    let c = Container::parse(&ps.dxil).unwrap();
    assert!(c.part(FourCC::OSG1).is_none_or(|o| super::signature(o.data).unwrap().is_empty()));
    // Only the reads of the position and the mask, then the kill: nothing is
    // written, and a kill is the last thing it does.
    let mut m = Shader::new(true);
    m.inputs = vec![element("SV_Position", 3, Some(2))];
    let h = m.user_data_handle();
    m.user_data = 1;
    let row = m.m.i32(0);
    let b = m.entry;
    let r = m.op(b, "cbufferLoadLegacy.i32", super::bitcode::Attr::ReadOnly, m.t.cbuf_ret, 59, &[h, row]);
    let mask = m.m.extract(b, r, 0);
    m.kill_by_quad_mask(b, 0, mask);
    let calls = m.m.written_call_names();
    assert_eq!(
        calls,
        [
            "dx.op.createHandleFromBinding",
            "dx.op.annotateHandle",
            "dx.op.cbufferLoadLegacy.i32",
            "dx.op.loadInput.f32",
            "dx.op.loadInput.f32",
            "dx.op.discard"
        ]
    );
}

#[test]
fn the_depth_only_stage_needs_a_position_to_read() {
    let Err(ShaderError::Malformed(why)) = quad_mask_ps(&first_stage(&[element("TEXCOORD", 0, Some(0))])) else {
        panic!("a stage without a position to read");
    };
    assert_eq!(why, "a first stage that writes no position");
    assert!(quad_mask_ps(&crate::dxbc::build(&[])).is_err());
}

/// On a GPU: a full-screen triangle drawn with the variant of a program that
/// writes white, under each mask, writes exactly the pixels the mask enables
/// (bit `(x & 1) | (y & 1) << 1`, in every quad of the target), and the
/// variant is valid DXIL (`dxil.dll`, where there is one).
#[cfg(windows)]
#[test]
fn a_draw_under_a_mask_writes_the_pixels_the_mask_enables() {
    use super::host::{Draw, Host, Root};
    use super::{HostShader, validator};
    use crate::native::{Usage, VsInput};

    let position = |name: &str, kind: u8, interp: u8| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    };
    let host_shader = |native: &NativeProgram, inputs: Vec<SigElement>, outputs: Vec<SigElement>, mac: Mac| {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
        let io = io::raise(&p, native).expect("io");
        let l = lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs,
            outputs,
            prims: Vec::new(),
            mesh_stride: 0,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            halves_local: Default::default(),
            mac,
            host_wave32: false,
            view_marks: false,
        })
        .expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut l.dxil.clone()).expect("DXIL validation failed");
        }
        HostShader {
            stage: native.stage,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            view_marks: false,
            host_reads: Default::default(),
        }
    };
    // A pass-through vertex program: the attributes in v4..v7 are the position.
    let vs_native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![VsInput { usage: Usage::Generic, row: 0, mask: 0xF, vgpr: 4 }],
            outputs: Vec::new(),
        },
        code: [0xF800_08CF, 0x0706_0504, S_ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let vs = host_shader(
        &vs_native,
        vec![position("POSITION", 0, 0)],
        vec![position("SV_Position", 3, 4)],
        PLAIN,
    );
    // A pixel program that writes white (1.0 is inline constant 242).
    let mut white: Vec<u32> = (0..4u32).map(|k| 0x7E00_0200 | k << 17 | 242).collect();
    white.extend([0xF800_180F, 0x0302_0100, S_ENDPGM]);
    let ps_native = pixel(&white, vec![]);
    let ps = host_shader(&ps_native, Vec::new(), vec![position("SV_Target", 16, 0)], VARIANT);
    let user = ps.user_data.iter().find(|u| u.root == RootType::Other(USER_QUAD_MASK)).expect("the mask dword");
    assert_eq!(user.index, 0);

    let mut ran = false;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.pipeline(&vs, &ps) {
            Ok(p) => p,
            Err(e) if warp => {
                eprintln!("{label}: no pipeline ({e}); skipped");
                continue;
            }
            Err(e) => panic!("{label}: {e}"),
        };
        for mask in [0b1111u32, 0b0000, 0b0001, 0b0010, 0b0100, 0b1000, 0b0110, 0b1001, 0b0111] {
            let (w, h) = (8u32, 4u32);
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        // The pixel stage's user data is root parameter 1 (the vertex stage has parameter 0).
                        roots: vec![(1, Root::Constants(vec![mask, 0, 0, 0]))],
                        textures: &[],
                        samplers: &[],
                        vertices: &[-1.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0],
                        stride: 16,
                        size: (w, h),
                        mesh_groups: 0,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: mask {mask:#06b}: {e}"));
            for y in 0..h {
                for x in 0..w {
                    let enabled = mask >> ((x & 1) | (y & 1) << 1) & 1 != 0;
                    let want = if enabled { [1.0; 4] } else { [0.0; 4] };
                    assert_eq!(
                        texels[(y * w + x) as usize],
                        want,
                        "{label}: mask {mask:#06b}, pixel ({x}, {y}) should be {}",
                        if enabled { "written" } else { "killed" }
                    );
                }
            }
        }
        ran = true;
    }
    if !ran {
        eprintln!("no device to draw on; skipped");
    }
}
