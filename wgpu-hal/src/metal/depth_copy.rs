//! Depth copies redone as draws.
//!
//! On Intel GPUs a blit into a depth texture reaches the texture's memory,
//! but depth tests, load actions and shaders keep seeing what the texture
//! held before, in every subresource but the first mip level of the first
//! array layer. A draw that writes the depth does not have the problem, so a
//! copy there also blits to a temporary texture, and a fragment shader then
//! writes that texture's depth to the destination.

use alloc::vec::Vec;
use wgpu_sync::Mutex;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitOption, MTLCompareFunction, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLLibrary, MTLOrigin, MTLPixelFormat, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

const SHADER: &str = "
#include <metal_stdlib>
using namespace metal;

struct VertexOutput {
    float4 position [[position]];
};

vertex VertexOutput copy_vertex(uint vertex_id [[vertex_id]]) {
    float2 xy = float2((vertex_id << 1) & 2, vertex_id & 2) * 2.0 - 1.0;
    return { float4(xy, 0.0, 1.0) };
}

struct FragmentOutput {
    float depth [[depth(any)]];
};

fragment FragmentOutput copy_fragment(
    VertexOutput in [[stage_in]],
    depth2d<float> source [[texture(0)]],
    constant uint2& origin [[buffer(0)]]
) {
    return { source.read(uint2(in.position.xy) - origin) };
}
";

/// A region of a depth texture to draw from `temporary`, which holds it at
/// its origin.
pub(super) struct DepthCopy {
    pub temporary: Retained<ProtocolObject<dyn MTLTexture>>,
    pub level: usize,
    pub slice: usize,
    pub origin: MTLOrigin,
    pub size: MTLSize,
}

pub(super) struct DepthCopyPipeline {
    pub raw: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub depth_stencil: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
}

/// The pipelines that draw depth copies, one per destination format.
#[derive(Default)]
pub(super) struct DepthCopyPipelines {
    pipelines: Mutex<Vec<(MTLPixelFormat, DepthCopyPipeline)>>,
}

impl core::fmt::Debug for DepthCopyPipelines {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DepthCopyPipelines").finish_non_exhaustive()
    }
}

impl DepthCopyPipelines {
    /// Calls `draw` with the pipeline for destinations of `format`, creating
    /// it first if needed. Returns `None` if it cannot be created.
    pub fn with_pipeline<R>(
        &self,
        shared: &super::AdapterShared,
        format: MTLPixelFormat,
        has_stencil: bool,
        draw: impl FnOnce(&DepthCopyPipeline) -> R,
    ) -> Option<R> {
        let mut pipelines = self.pipelines.lock();
        if let Some((_, pipeline)) = pipelines.iter().find(|&&(known, _)| known == format) {
            return Some(draw(pipeline));
        }
        let pipeline = Self::create(shared, format, has_stencil)?;
        let result = draw(&pipeline);
        pipelines.push((format, pipeline));
        Some(result)
    }

    fn create(
        shared: &super::AdapterShared,
        format: MTLPixelFormat,
        has_stencil: bool,
    ) -> Option<DepthCopyPipeline> {
        let library = super::device::compile_msl_library(
            &shared.device,
            shared.private_caps.msl_version,
            false,
            SHADER,
        )
        .inspect_err(|error| log::error!("Depth copy shader failed to compile: {error}"))
        .ok()?;
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(
            library
                .newFunctionWithName(&NSString::from_str("copy_vertex"))
                .as_deref(),
        );
        descriptor.setFragmentFunction(
            library
                .newFunctionWithName(&NSString::from_str("copy_fragment"))
                .as_deref(),
        );
        descriptor.setDepthAttachmentPixelFormat(format);
        if has_stencil {
            descriptor.setStencilAttachmentPixelFormat(format);
        }
        let raw = shared
            .device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .inspect_err(|error| log::error!("Depth copy pipeline creation failed: {error}"))
            .ok()?;

        let depth_stencil = MTLDepthStencilDescriptor::new();
        depth_stencil.setDepthCompareFunction(MTLCompareFunction::Always);
        depth_stencil.setDepthWriteEnabled(true);
        let depth_stencil = shared
            .device
            .newDepthStencilStateWithDescriptor(&depth_stencil)?;
        Some(DepthCopyPipeline { raw, depth_stencil })
    }
}

/// A texture to blit a `size` region of a `format` depth texture into.
pub(super) fn temporary(
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
    size: MTLSize,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let descriptor = MTLTextureDescriptor::new();
    descriptor.setPixelFormat(format);
    unsafe {
        descriptor.setWidth(size.width);
        descriptor.setHeight(size.height);
    }
    descriptor.setUsage(MTLTextureUsage::ShaderRead);
    descriptor.setStorageMode(MTLStorageMode::Private);
    device.newTextureWithDescriptor(&descriptor)
}

/// The blit option that copies the depth of a `format` texture.
pub(super) fn blit_option(format: wgt::TextureFormat) -> MTLBlitOption {
    if format.is_combined_depth_stencil_format() {
        MTLBlitOption::DepthFromDepthStencil
    } else {
        MTLBlitOption::None
    }
}
