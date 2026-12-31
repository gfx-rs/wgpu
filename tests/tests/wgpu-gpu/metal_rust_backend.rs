use wgpu::{Backends, BufferUsages};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(METAL_RUST_BACKEND);
}

#[apply(gpu_test!)]
static METAL_RUST_BACKEND: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        assert_eq!(ctx.adapter_info.backend, wgpu::Backend::Metal);

        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("metal-rust backend smoke"),
            size: 16,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&buffer, 0, None);
        ctx.queue.submit([encoder.finish()]);
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
    });
