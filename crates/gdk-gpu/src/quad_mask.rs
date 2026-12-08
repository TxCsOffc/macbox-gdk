//! mac: the title's per-draw quad sample mask, `OMSetSampleMaskX(u64)` (list
//! slot 142, method 0x470 in newer lists; after larp, GPL-3.0).
//!
//! The mask has 16 bits for each pixel of a 2 x 2 quad, from the low bits up
//! for the pixels at (x even, y even), (x odd, y even), (x even, y odd) and
//! (x odd, y odd) of the window; only the target's samples count (bit 0 alone
//! for one sample); all ones is every sample of every pixel. The title sets
//! partial masks in complementary pairs for dithered level-of-detail
//! crossfades (25, 50 and 75 percent, so both levels together fill every
//! pixel once) and for checkerboard passes: a draw that ignores the mask
//! draws both levels whole, which shows as flicker, z-fighting and noise.
//!
//! A mask stays until the title sets a pipeline, which puts the pipeline's
//! own sample mask back on all four pixels (the D3D12 model: the sample mask
//! is pipeline state, and the console's override lasts until the next
//! pipeline), and a reset list starts with none. Nothing in this tree reads
//! the title's code to confirm the rule: with `MACBOX_MASK_COUNT=1` the
//! frame line counts the masks a pipeline set threw away before any draw used
//! them, which a title that sets its mask before the pipeline would show as
//! many. A draw under a mask that leaves pixels of the quad out runs the quad mask
//! variant of its pipeline (`crate::pipeline::quad_metal_pipeline`): its pixel
//! program kills the pixels the dword the host sets with each draw leaves
//! out ([`Quad::enabled`], `gdk_shader::emit::USER_QUAD_MASK`).
//!
//! `MACBOX_QUAD_MASK=0` turns it all off: the mask is then ignored as it was.
//! On by default.
//!
//! shortcut: a pixel is enabled when any sample of it is. With more than one
//! sample a mask that enables only some samples of a pixel ([`Quad::partial`])
//! is drawn as the whole pixel, and counted. Not the pipeline's own sample
//! mask either: the host's pipelines do not carry one.

// The Metal lists that use it are Windows builds.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const NAME: &str = "MACBOX_QUAD_MASK";

/// The mask that keeps every sample.
pub(crate) const FULL: u64 = u64::MAX;

/// Whether the switch is on (it is, unless `MACBOX_QUAD_MASK=0`), read once;
/// the first answer logs a line.
pub(crate) fn on() -> bool {
    // The live file's `quad_mask 0|1` wins from now on.
    if let Some(live) = crate::live::quad_mask() {
        return live;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::default_on(NAME);
        if on {
            tracing::info!(
                "{NAME}: the title's per-draw quad sample mask (OMSetSampleMaskX) is honoured: a draw under a \
                 mask that leaves pixels of a 2x2 quad out runs a pixel program that kills them (=0 ignores \
                 the mask)"
            );
        } else {
            tracing::info!("{NAME}=0: the title's per-draw quad sample mask is ignored");
        }
        on
    })
}

/// What a mask does to the pixels of a quad for a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Quad {
    /// The pixels the draw writes, bit `(x & 1) | (y & 1) << 1` for the pixel
    /// at window position (x, y); the dword the pixel program reads.
    pub(crate) enabled: u32,
    /// Some pixel has some of its samples enabled but not all: the draw writes
    /// that pixel whole (shortcut, in the module notes).
    pub(crate) partial: bool,
}

impl Quad {
    /// Every pixel enabled: the draw is as without a mask.
    pub(crate) const WHOLE: Quad = Quad { enabled: 0xF, partial: false };

    /// The mask leaves no pixel of the quad enabled.
    pub(crate) fn none(self) -> bool {
        self.enabled == 0
    }

    /// The mask leaves pixels out, so the draw needs the variant.
    pub(crate) fn leaves_pixels_out(self) -> bool {
        self.enabled != 0xF
    }
}

/// What `mask` does to a draw of a pipeline with `samples` samples and its own
/// sample mask `pipeline_mask`: the same as no mask when every pixel's field
/// is the pipeline's mask; else the pixels with any sample enabled.
pub(crate) fn class_of(mask: u64, samples: u32, pipeline_mask: u32) -> Quad {
    // Only the target's samples count: bit 0 alone for one sample.
    let all = if samples >= 16 { 0xffff } else { (1u32 << samples.max(1)) - 1 };
    let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
    if fields.iter().all(|&f| f == pipeline_mask & all) {
        return Quad::WHOLE;
    }
    let enabled = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
    Quad { enabled, partial: fields.iter().any(|&f| f != 0 && f != all) }
}

/// The title's quad mask in a list: the mask it set since it last set a
/// pipeline, and what it does to the pipeline bound.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mask {
    /// `None`: the pipeline's own sample mask on all four pixels.
    mask: Option<u64>,
    /// A mask that is not all ones was set and no draw has asked for it yet.
    unused: bool,
    /// What the mask does to the bound pipeline, until the title sets a mask
    /// or a pipeline.
    class: Option<Quad>,
}

impl Mask {
    /// The title's `OMSetSampleMaskX`.
    pub(crate) fn set(&mut self, mask: u64) {
        self.mask = Some(mask);
        self.class = None;
        self.unused = mask != FULL;
        if mask != FULL {
            count(Count::Set);
        }
    }

    /// The title sets a pipeline (or the list starts again): none. A mask
    /// that no draw used is counted ([`Count::Unused`]).
    pub(crate) fn reset(&mut self) {
        if self.unused {
            count(Count::Unused);
        }
        *self = Mask::default();
    }

    /// Whether a mask is set.
    pub(crate) fn is_set(&self) -> bool {
        self.mask.is_some()
    }

    /// What the mask does to a draw of a pipeline with `samples` samples and
    /// sample mask `pipeline_mask` (asked again for another pipeline only
    /// after the title sets one, which resets the mask).
    pub(crate) fn class(&mut self, samples: u32, pipeline_mask: u32) -> Quad {
        let Some(mask) = self.mask else {
            return Quad::WHOLE;
        };
        self.unused = false;
        *self.class.get_or_insert_with(|| class_of(mask, samples, pipeline_mask))
    }
}

/// A draw with its first stage storing nothing and a mask that enables no
/// pixel: no pixel of it exists and its vertices leave nothing behind, so it
/// is not recorded.
pub(crate) fn masked_out(class: Quad, first_stage_stores: bool) -> bool {
    class.none() && !first_stage_stores
}

/// What happened to draws under a mask that is not all ones (counted for
/// `MACBOX_MASK_COUNT=1`, `crate::mask_count`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Count {
    /// A non-full mask set (a call).
    Set,
    /// A draw not recorded: no pixel enabled, nothing stored by its first stage.
    Skipped,
    /// A draw run as the pipeline's variant.
    Variant,
    /// A draw that needed the variant, drawn whole: it is not made yet, or
    /// cannot be made.
    Whole,
    /// A draw with pixels whose samples are only partly enabled, drawn whole
    /// at those pixels.
    Partial,
    /// A non-full mask a pipeline set (or a reset) threw away before any draw
    /// used it.
    Unused,
}

static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn count(what: Count) {
    COUNTS[what as usize].fetch_add(1, Ordering::Relaxed);
}

/// At the frame line (`MACBOX_MASK_COUNT=1`): the counts since the last line,
/// per presented frame over `frames`.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let counts = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    tracing::info!("{}", line(counts, frames));
}

fn line([set, skipped, variant, whole, partial, unused]: [u64; 6], frames: f64) -> String {
    let per = |n: u64| n as f64 / frames.max(1.0);
    format!(
        "{NAME}: {:.1} non-full masks set/frame; draws/frame under them: {:.1} run as the pipeline's quad mask \
         variant, {:.1} not recorded (no pixel, nothing stored), {:.1} drawn whole (variant not ready or not \
         made), {:.1} with pixels whose samples are partly enabled (drawn whole at those pixels); {:.1} masks \
         a pipeline set threw away before a draw used them",
        per(set),
        per(variant),
        per(skipped),
        per(whole),
        per(partial),
        per(unused),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u32 = 0xF;

    /// 16 bits for each pixel, from the low bits up: (even, even), (odd,
    /// even), (even, odd), (odd, odd).
    fn field(pixel: u32, bits: u16) -> u64 {
        u64::from(bits) << (16 * pixel)
    }

    #[test]
    fn full_and_same_as_the_pipelines_is_the_draw_without_a_mask() {
        assert_eq!(class_of(FULL, 1, u32::MAX), Quad::WHOLE);
        assert_eq!(class_of(FULL, 4, u32::MAX), Quad::WHOLE);
        // Every pixel's field is the pipeline's own mask: the same as none.
        assert_eq!(class_of(0x0003_0003_0003_0003, 4, 3), Quad::WHOLE);
        assert_eq!(class_of(0, 1, 0), Quad::WHOLE);
    }

    #[test]
    fn one_sample_looks_at_bit_zero_of_each_pixel() {
        // Bits past the target's samples do not count.
        let mask = field(0, 0xfffe) | field(1, 0x0001) | field(2, 0x0000) | field(3, 0xffff);
        let q = class_of(mask, 1, u32::MAX);
        assert_eq!(q, Quad { enabled: 0b1010, partial: false });
        assert!(q.leaves_pixels_out() && !q.none());
    }

    #[test]
    fn the_four_pixels_are_x_then_y_from_the_low_bits() {
        for pixel in 0..4 {
            let q = class_of(field(pixel, 0xffff), 1, u32::MAX);
            assert_eq!(q.enabled, 1 << pixel, "pixel {pixel}: (x {}, y {})", pixel & 1, pixel >> 1);
        }
    }

    #[test]
    fn complementary_masks_cover_every_pixel_once() {
        // The title's pairs: 25, 50 and 75 percent, and their complements.
        let quarter = field(0, 0xffff);
        let half = field(0, 0xffff) | field(3, 0xffff);
        let three = !field(3, 0xffff);
        for (a, b) in [(quarter, !quarter), (half, !half), (three, !three)] {
            let (qa, qb) = (class_of(a, 1, u32::MAX), class_of(b, 1, u32::MAX));
            assert_eq!(qa.enabled | qb.enabled, ALL, "{a:#x} with {b:#x}");
            assert_eq!(qa.enabled & qb.enabled, 0, "{a:#x} with {b:#x}");
            assert!(!qa.partial && !qb.partial);
        }
        assert_eq!(class_of(half, 1, u32::MAX).enabled, 0b1001, "the checkerboard");
    }

    #[test]
    fn no_pixel_enabled_is_none() {
        let q = class_of(0, 1, u32::MAX);
        assert!(q.none() && q.leaves_pixels_out());
        // A mask of zeros is the pipeline's own only if its mask is zero too.
        assert_eq!(class_of(0, 4, 0), Quad::WHOLE);
        assert!(class_of(0, 4, 1).none());
    }

    #[test]
    fn samples_past_the_targets_are_ignored_and_some_samples_make_a_pixel_partial() {
        // 4 samples: a pixel with samples 0 and 1 enabled counts as enabled,
        // partly; a pixel with all four is not partial.
        let mask = field(0, 0x0003) | field(1, 0xffff) | field(2, 0x0000) | field(3, 0x000f);
        let q = class_of(mask, 4, u32::MAX);
        assert_eq!(q, Quad { enabled: 0b1011, partial: true });
        // 16 samples and more: the whole field.
        assert_eq!(class_of(field(1, 0xffff), 16, u32::MAX), Quad { enabled: 0b10, partial: false });
        assert_eq!(class_of(field(1, 0xffff), 32, u32::MAX), Quad { enabled: 0b10, partial: false });
    }

    #[test]
    fn a_mask_lasts_until_a_pipeline_is_set_and_is_classed_once() {
        let mut m = Mask::default();
        assert!(!m.is_set());
        assert_eq!(m.class(1, u32::MAX), Quad::WHOLE, "no mask: the pipeline's own on every pixel");
        m.set(field(0, 1) | field(3, 1));
        assert!(m.is_set());
        let q = m.class(1, u32::MAX);
        assert_eq!(q.enabled, 0b1001);
        // Kept for the bound pipeline: asking again gives the same answer.
        assert_eq!(m.class(1, u32::MAX), q);
        // The title sets another mask: classed again.
        m.set(field(1, 1));
        assert_eq!(m.class(1, u32::MAX).enabled, 0b0010);
        // The title sets a pipeline (or the list is reset): none again.
        m.reset();
        assert!(!m.is_set());
        assert_eq!(m.class(1, u32::MAX), Quad::WHOLE);
        // A pipeline set after a mask does not carry it over.
        m.set(0);
        m.reset();
        assert_eq!(m.class(1, u32::MAX), Quad::WHOLE);
    }

    #[test]
    fn a_draw_is_dropped_only_with_no_pixel_and_nothing_stored() {
        let none = class_of(0, 1, u32::MAX);
        let some = class_of(field(0, 1), 1, u32::MAX);
        assert!(masked_out(none, false));
        assert!(!masked_out(none, true), "a first stage that stores still runs");
        assert!(!masked_out(some, false));
        assert!(!masked_out(Quad::WHOLE, false));
    }

    #[test]
    fn the_counts_line_is_per_frame() {
        assert_eq!(
            line([20, 4, 12, 2, 0, 6], 2.0),
            "MACBOX_QUAD_MASK: 10.0 non-full masks set/frame; draws/frame under them: 6.0 run as the pipeline's \
             quad mask variant, 2.0 not recorded (no pixel, nothing stored), 1.0 drawn whole (variant not \
             ready or not made), 0.0 with pixels whose samples are partly enabled (drawn whole at those pixels); \
             3.0 masks a pipeline set threw away before a draw used them"
        );
    }
}
