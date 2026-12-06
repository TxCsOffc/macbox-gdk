//! Lane pairs (`lockstep::lane_pairs`): a console wave64 compute program that reads across
//! the 32-lane halves, lowered for 64-lane waves and rewritten so that each host thread
//! carries console lanes `n` and `n + 32`.

use super::halves_local_tests::{PROLOGUE, V16_IS_32_TIMES_V0, across, native, sop1, store};
use super::{HostShader, Options, emit_with, io, ir, resource, structure};
use crate::ShaderError;
use crate::dxbc::Container;

/// The forms for a host of 32-lane waves without half-local reads, with lane pairs or not.
fn options(lane_pairs: bool) -> Options {
    Options {
        host_wave32: true,
        halves_exchange: true,
        halves_walk: true,
        halves_whole_wave: true,
        lane_pairs,
        ..Default::default()
    }
}

/// `words` as a wave64 compute program of one row of `threads`, translated with `options`.
pub(super) fn translated(words: &[u32], threads: u32, options: Options) -> Result<HostShader, ShaderError> {
    let native = native(words, threads, 0);
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).expect("container");
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    emit_with(&c, &native, &p, &st, &io, &res, options)
}

/// `words` as lane pairs alone (`lockstep::lane_pairs`), whatever the other forms make of it.
pub(super) fn paired(words: &[u32], threads: u32) -> Option<HostShader> {
    paired_with_lds(words, threads, 0)
}

/// [`paired`] for a program with `lds_bytes` of group memory.
fn paired_with_lds(words: &[u32], threads: u32, lds_bytes: u32) -> Option<HostShader> {
    let native = native(words, threads, lds_bytes);
    let bytes = crate::dxbc::build(&[]);
    let c = Container::parse(&bytes).expect("container");
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let input = super::EmitInput { c: &c, native: &native, p: &p, st: &st, io: &io, res: &res };
    super::lockstep::lane_pairs_alone(&input, options(true))
}

/// Multi-wave cross-wave LDS swap with `s_barrier`: every lane writes its thread id to
/// `lds[id]` and, after a group barrier, reads `lds[id ^ 64]` from the other console wave.
fn cross_wave_lds_swap() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V16_IS_32_TIMES_V0,
        0x340C_0082,        // v_lshlrev_b32 v6, 2, v0
        0xD834_0000,        // ds_write_b32 v6, v0
        0x0000_0006,
        0xBF8C_C07F,        // s_waitcnt lgkmcnt(0)
        0xBF8A_0000,        // s_barrier
        0x3A0E_0CFF,        // v_xor_b32 v7, 256, v6
        256,
        0xD8D8_0000,        // ds_read_b32 v4, v7
        0x0400_0007,
        0xBF8C_C07F,        // s_waitcnt lgkmcnt(0)
    ]);
    w.extend(store(4, 0));
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// Multi-wave shader with a wave-divergent branch containing intra-wave LDS accesses and
/// no `s_barrier`: wave 0 (`tid < 64`) swaps across its 32-lane halves (`tid ^ 32`) via
/// LDS while wave 1 (`tid >= 64`) skips the branch entirely and stores `tid`.
fn wave_divergent_intra_wave_lds() -> Vec<u32> {
    const EXEC: u8 = 126;
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V16_IS_32_TIMES_V0,
        0x7E08_0300,        // v_mov_b32 v4, v0
        sop1(2, 0x04, EXEC), // s_mov_b64 s[2:3], exec
        0x7DA8_00FF,        // v_cmpx_gt_u32 exec, 64, v0
        64,
        0xBF88_0008,        // s_cbranch_execz +8 (to s_mov_b64 exec, s[2:3])
        0x340C_0082,        // v_lshlrev_b32 v6, 2, v0
        0xD834_0000,        // ds_write_b32 v6, v0
        0x0000_0006,
        0x3A0E_0CFF,        // v_xor_b32 v7, 128, v6
        128,
        0xD8D8_0000,        // ds_read_b32 v4, v7
        0x0400_0007,
        0xBF8C_C07F,        // s_waitcnt lgkmcnt(0)
        sop1(EXEC, 0x04, 2), // s_mov_b64 exec, s[2:3]
    ]);
    w.extend(store(4, 0));
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// A 64-lane loop whose exit `s_cbranch_scc0` reads an SCC phi joining `s_and_saveexec_b64`
/// (mask-op SCC on the skipped edge) with `s_cmp_ge_i32` (scalar SCC on the taken edge).
fn mask_scc_phi_loop() -> Vec<u32> {
    const EXEC: u8 = 126;
    let mut w = PROLOGUE.to_vec();
    w.extend([
        V16_IS_32_TIMES_V0,
        sop1(8, 0x03, 128), // s_mov_b32 s8, 0
        0x7E08_0280,        // v_mov_b32 v4, 0
        0xD4C4_000A,        // v_cmp_gt_u32 s[10:11], 40, v0
        0x0002_00A8,
    ]);
    let top = w.len();
    w.extend([
        sop1(2, 0x24, 10),  // s_and_saveexec_b64 s[2:3], s[10:11]
        0xBF88_0003,        // s_cbranch_execz +3 (to join)
        0x4A08_0881,        // v_add_nc_u32 v4, 1, v4
        0x8108_8108,        // s_add_i32 s8, s8, 1
        0xBF03_8308,        // s_cmp_ge_i32 s8, 3
        sop1(EXEC, 0x04, 2), // join: s_mov_b64 exec, s[2:3]
    ]);
    let back = (top as i16 - (w.len() as i16 + 1)) as u16 as u32;
    w.push(0xBF84_0000 | back); // s_cbranch_scc0 top
    w.extend(store(4, 0));
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// Every program that reads across the halves pairs, in groups of one and of two console
/// waves, and translates with lane pairs on.
#[test]
fn reads_across_the_halves_pair() {
    for (what, words, _) in across() {
        for threads in [64, 128] {
            assert!(paired(&words, threads).is_some(), "{what} ({threads} threads): not paired");
            let on = translated(&words, threads, options(true));
            assert!(on.is_ok(), "{what} ({threads} threads): {:?}", on.err());
        }
    }
}

/// A program a host of 32-lane waves runs exactly without lane pairs is left as it was.
#[test]
fn a_program_within_its_halves_is_left_alone() {
    let words = super::halves_local_tests::within_halves();
    let a = translated(&words, 64, options(true)).expect("translates");
    let b = translated(&words, 64, options(false)).expect("translates");
    assert_eq!(a.dxil, b.dxil);
}

/// Programs that share group memory across their lanes pair in groups of one and of several
/// console waves (a fence orders each access, `bitcode::pairs`), including at full 32 KiB
/// group memory where wave indexing uses the linear 1D path (`WaveId::Linear`).
#[test]
fn group_memory_pairs_in_one_and_several_waves() {
    use super::lds_order_tests::{counted, group_maximum, swapped, writers_then_readers};
    for (what, words) in [
        ("writers then readers", writers_then_readers()),
        ("maximum", group_maximum(false)),
        ("counted", counted()),
        ("swapped", swapped()),
    ] {
        for (threads, lds) in [(64, 512), (128, 512), (128, 32768)] {
            let fences = || super::bitcode::pairs::FENCES.get();
            let before = fences();
            paired_with_lds(&words, threads, lds)
                .unwrap_or_else(|| panic!("{what} ({threads} threads, {lds} B): not paired"));
            assert!(fences() > before, "{what} ({threads} threads): no LDS fence placed");
        }
    }
    assert!(paired_with_lds(&cross_wave_lds_swap(), 128, 512).is_some());
    assert!(paired_with_lds(&cross_wave_lds_swap(), 128, 32768).is_some());
    assert!(paired_with_lds(&wave_divergent_intra_wave_lds(), 128, 512).is_some());
    assert!(paired(&mask_scc_phi_loop(), 64).is_some());
}

/// What lane pairs answers on a GPU: the console's, lane for lane.
#[cfg(windows)]
mod gpu {
    use super::super::host::{Dispatch, Host, Root, Stride, View};
    use super::*;

    /// Runs `words` paired, one group of `threads`, whose lanes store `per_lane` dwords at
    /// `l * 32`, on every hardware adapter. A line per lane whose dwords differ from `want`.
    fn differences(what: &str, words: &[u32], threads: u32, per_lane: usize, want: &[u32]) -> Vec<String> {
        differences_with_lds(what, words, threads, 0, per_lane, want)
    }

    /// [`differences`] for a program with `lds_bytes` of group memory, run 16 times (an order
    /// that holds only usually shows).
    fn differences_with_lds(
        what: &str,
        words: &[u32],
        threads: u32,
        lds_bytes: u32,
        per_lane: usize,
        want: &[u32],
    ) -> Vec<String> {
        let shader = paired_with_lds(words, threads, lds_bytes).expect("lane pairs");
        let views = [
            View::Texture(1, 1, &[[0.0; 4]]),
            View::Buffer { data: &[0; 4], stride: Stride::Structured(16) },
            View::RawUav(threads * 8),
        ];
        let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let hosts = Host::each_hardware();
        if hosts.is_empty() {
            eprintln!("no SM 6.6 hardware device; skipped");
        }
        let mut failed = Vec::new();
        for (adapter, host) in &hosts {
            let label = format!("{adapter} ({what}, {threads} threads)");
            let Ok((root, pso)) = host.compute_pipeline(&shader) else {
                panic!("{label}: no pipeline");
            };
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            let rounds = if lds_bytes > 0 { 16 } else { 1 };
            for round in 0..rounds {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud.clone()))],
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                let wrong: Vec<String> = out[0]
                    .chunks(8)
                    .zip(want.chunks(per_lane))
                    .enumerate()
                    .filter(|(_, (got, want))| got[..per_lane] != **want)
                    .map(|(l, (got, want))| {
                        format!("{label}: round {round}, lane {l}: {:?}, the console {want:?}", &got[..per_lane])
                    })
                    .collect();
                if !wrong.is_empty() || round + 1 == rounds {
                    eprintln!("{label}: round {round}: {} lanes of {threads} differ", wrong.len());
                }
                failed.extend(wrong);
            }
        }
        failed
    }

    /// The console's answers, per thread `t` (lane `t % 64` of wave `t / 64`):
    /// - the mask of `29 < t`: lanes 30 to 63 of the first wave (`0xC000_0000` and
    ///   `0xFFFF_FFFF`), every lane of the second;
    /// - a read of lane 40: thread 40 of the wave;
    /// - the first lane: the wave's first thread;
    /// - the sum of the wave's thread ids;
    /// - the prefix sum: the wave's thread ids below the lane.
    #[test]
    fn lane_pairs_answer_as_the_console_on_every_gpu() {
        let [mask, read, first, sum, prefix] = across();
        let mut failed = Vec::new();
        for threads in [64u32, 128] {
            let lanes = |f: &dyn Fn(u32, u32) -> Vec<u32>| (0..threads).flat_map(|t| f(t & !63, t & 63)).collect::<Vec<u32>>();
            let low = |w: u32| if w == 0 { 0xC000_0000 } else { u32::MAX };
            failed.extend(differences("mask", &mask.1, threads, 2, &lanes(&|w, _| vec![low(w), u32::MAX])));
            failed.extend(differences("lane read", &read.1, threads, 1, &lanes(&|w, _| vec![w + 40])));
            failed.extend(differences("first lane", &first.1, threads, 1, &lanes(&|w, _| vec![w])));
            failed.extend(differences("sum", &sum.1, threads, 1, &lanes(&|w, _| vec![(w..w + 64).sum()])));
            failed.extend(differences("prefix sum", &prefix.1, threads, 1, &lanes(&|w, l| vec![(w..w + l).sum()])));
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// With group memory, one and several console waves paired: single-wave intra-wave LDS,
    /// cross-wave LDS with `s_barrier` (both with atomic wave counter and at full 32 KiB LDS
    /// with linear wave indexing), wave-divergent intra-wave LDS without `s_barrier`, and a
    /// loop whose exit joins a mask-op SCC with a scalar SCC.
    #[test]
    fn group_memory_pairs_answer_as_the_console_on_every_gpu() {
        use super::super::lds_order_tests::{group_maximum, swapped, writers_then_readers};
        let lanes64 = |f: &dyn Fn(u32) -> u32| (0..64).map(f).collect::<Vec<u32>>();
        let lanes128 = |f: &dyn Fn(u32) -> u32| (0..128).map(f).collect::<Vec<u32>>();
        let mut failed = differences_with_lds("writers then readers", &writers_then_readers(), 64, 512, 1, &lanes64(&|_| 1));
        failed.extend(differences_with_lds("maximum", &group_maximum(false), 64, 512, 1, &lanes64(&|_| 63)));
        failed.extend(differences_with_lds("swapped", &swapped(), 64, 512, 1, &lanes64(&|t| t ^ 32)));
        failed.extend(differences_with_lds(
            "cross-wave LDS swap (counter)",
            &cross_wave_lds_swap(),
            128,
            512,
            1,
            &lanes128(&|t| t ^ 64),
        ));
        failed.extend(differences_with_lds(
            "cross-wave LDS swap (32KiB linear)",
            &cross_wave_lds_swap(),
            128,
            32768,
            1,
            &lanes128(&|t| t ^ 64),
        ));
        failed.extend(differences_with_lds(
            "wave-divergent intra-wave LDS",
            &wave_divergent_intra_wave_lds(),
            128,
            512,
            1,
            &lanes128(&|t| if t < 64 { t ^ 32 } else { t }),
        ));
        failed.extend(differences(
            "mask-op SCC phi loop",
            &mask_scc_phi_loop(),
            64,
            1,
            &lanes64(&|t| if t < 40 { 3 } else { 0 }),
        ));
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }
}
