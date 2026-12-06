//! A pixel program as its quad mask variant (`emit::Options::quad_mask`; the
//! module notes, "Quad sample mask"): the program begins by killing every
//! pixel whose bit of the host-set [`super::super::USER_QUAD_MASK`] dword is
//! clear. After larp (GPL-3.0).

use super::*;

/// Makes sure a variant's inputs have `SV_Position` with its x and y to read:
/// the program's own, declared with all four components (the host supplies
/// them whatever the console's signature declared), or one the variant adds in
/// a row of its own after the program's, since the host links stages by row;
/// a system value the rasterizer supplies.
pub(super) fn declare_position(inputs: &mut Vec<SigElement>) {
    if let Some(e) = inputs.iter_mut().find(|e| e.kind == 3) {
        (e.col, e.cols) = (0, 4);
        return;
    }
    let row = inputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
    inputs.push(SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    });
}

impl Lower<'_> {
    /// Whether the program being lowered is a pixel program's quad mask
    /// variant.
    pub(super) fn quad_masked(&self) -> bool {
        self.s.pixel && self.x.mac.quad_mask
    }

    /// The variant's first act, in the entry block: kills the pixels the
    /// host-set dword leaves out. The dword is past every user-data dword
    /// the console's program has (as `launched` puts the thread counts).
    pub(super) fn kill_by_quad_mask(&mut self) {
        let position = self
            .s
            .inputs
            .iter()
            .position(|e| e.kind == 3)
            .expect("`Lower::new` declares the position of a quad mask variant");
        let layout = self.x.native.layout.iter();
        let ends = layout.map(|rp| u32::from(rp.user_data) + rp.sgprs);
        let free = ends.max().unwrap_or(0);
        let mask = self.user_at(UserData {
            index: free,
            slot: 0,
            root: RootType::Other(super::super::USER_QUAD_MASK),
            dword: 0,
        });
        let entry = self.s.entry;
        self.s.kill_by_quad_mask(entry, position, mask);
        // A killed pixel is a helper: no early depth test may stand before it.
        self.has_discard = true;
    }
}
