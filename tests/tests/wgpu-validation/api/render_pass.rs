//! Tests of [`wgpu::RenderPass`] creation.

use wgpu_test::fail;

fn create_view(device: &wgpu::Device, usage: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn color_attachment(
    view: &wgpu::TextureView,
    depth_slice: Option<u32>,
    store: wgpu::StoreOp,
) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store,
        },
    })
}

fn begin_render_pass(
    device: &wgpu::Device,
    color_attachments: &[Option<wgpu::RenderPassColorAttachment<'_>>],
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }));
    encoder.finish();
}

/// Ensures that an error about a single color attachment reports the index of that attachment.
#[test]
fn color_attachment_error_reports_index() {
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let view_0 = create_view(&device, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let view_1 = create_view(&device, wgpu::TextureUsages::RENDER_ATTACHMENT);

    fail(
        &device,
        || {
            begin_render_pass(
                &device,
                &[
                    color_attachment(&view_0, None, wgpu::StoreOp::Store),
                    None,
                    color_attachment(&view_1, Some(0), wgpu::StoreOp::Store),
                ],
            )
        },
        Some("Color attachment at index 2 is invalid"),
    );
}

/// Ensures that an invalid load/store op on a color attachment reports the index of that
/// attachment.
#[test]
fn color_attachment_ops_error_reports_index() {
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let view = create_view(&device, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let transient_view = create_view(
        &device,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
    );

    fail(
        &device,
        || {
            begin_render_pass(
                &device,
                &[
                    color_attachment(&view, None, wgpu::StoreOp::Store),
                    color_attachment(&transient_view, None, wgpu::StoreOp::Store),
                ],
            )
        },
        Some("Color attachment at index 1 is invalid"),
    );
}
