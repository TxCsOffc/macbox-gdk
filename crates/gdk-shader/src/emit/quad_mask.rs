//! The pixel stage a pipeline without one gets in the quad mask variant of
//! the pipeline (module notes, "Quad sample mask"; after larp, GPL-3.0). A
//! pipeline with a pixel program gets its variant from the translator
//! (`Options::quad_mask`).

use super::bitcode::{Attr, Term};
use super::shader::Shader;
use super::{HostShader, USER_QUAD_MASK, UserData};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, RootType};

/// The pixel stage of the quad mask variant of a pipeline that has none
/// (depth or stencil only): it reads the position the first stage writes
/// (`first`, its translation's container, at the same row of its signature),
/// kills the pixels whose bit of the [`USER_QUAD_MASK`] dword is clear and
/// writes no target.
pub fn quad_mask_ps(first: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => super::signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    // The rasterizer's position: not interpolated, nothing read yet.
    position.interp = 4;
    position.usage = 0;
    let mut s = Shader::new(true);
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.user_data_handle();
    s.user_data = 1;
    let row = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    let mask = s.m.extract(b, r, 0);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, Term::Ret);
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 }],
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
    })
}
