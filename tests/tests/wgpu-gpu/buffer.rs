use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        EMPTY_BUFFER_READ,
        EMPTY_BUFFER_READ_WRITE,
        MAP_OFFSET,
        MAP_WITHOUT_SUBMIT,
        MAP_READ_REUSED_BUFFER,
        MINIMUM_BUFFER_BINDING_SIZE_LAYOUT,
        MINIMUM_BUFFER_BINDING_SIZE_DISPATCH,
        CLEAR_OFFSET_OUTSIDE_RESOURCE_BOUNDS,
        CLEAR_OFFSET_PLUS_SIZE_OUTSIDE_U64_BOUNDS,
        DEVICE_DESTROY_WHILE_WRITING_MAPPED_BUFFER,
        DEVICE_DESTROY_WHILE_READING_MAPPED_BUFFER,
        BUFFER_DESTROY_WHILE_READING_MAPPED_BUFFER,
        BUFFER_DESTROY_WHILE_WRITING_MAPPED_BUFFER,
    ]);
}

async fn test_empty_buffer_range_with_usage(
    ctx: &TestingContext,
    buffer_size: u64,
    label: &str,
    usage: wgpu::BufferUsages,
) {
    let b0 = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: buffer_size,
        usage,
        mapped_at_creation: false,
    });

    b0.slice(0..0)
        .map_async(wgpu::MapMode::Read, Result::unwrap);

    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();

    {
        let view = b0.slice(0..0).get_mapped_range().unwrap();
        assert!(view.is_empty());
    }

    b0.unmap();

    // Map and unmap right away.
    b0.slice(0..0).map_async(wgpu::MapMode::Read, move |_| {});
    b0.unmap();

    // Map multiple times before unmapping.
    b0.slice(0..0).map_async(wgpu::MapMode::Read, move |_| {});
    b0.slice(0..0)
        .map_async(wgpu::MapMode::Read, move |result| {
            assert!(result.is_err());
        });
    b0.slice(0..0)
        .map_async(wgpu::MapMode::Read, move |result| {
            assert!(result.is_err());
        });
    b0.slice(0..0)
        .map_async(wgpu::MapMode::Read, move |result| {
            assert!(result.is_err());
        });
    b0.unmap();

    // Ensure mapping errors didn't break it permanently.
    b0.slice(0..0)
        .map_async(wgpu::MapMode::Read, Result::unwrap);

    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();

    {
        let view = b0.slice(0..0).get_mapped_range().unwrap();
        assert!(view.is_empty());
    }

    b0.unmap();

    // Write mode.
    if usage.contains(wgpu::BufferUsages::MAP_WRITE) {
        b0.slice(0..0)
            .map_async(wgpu::MapMode::Write, Result::unwrap);

        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();

        {
            let view = b0.slice(0..0).get_mapped_range_mut().unwrap();
            assert!(view.is_empty());
        }

        b0.unmap();

        // Map and unmap right away.
        b0.slice(0..0)
            .map_async(wgpu::MapMode::Write, Result::unwrap);
        b0.unmap();
    }

    // Test buffer mapped at creation.
    let b1 = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: buffer_size,
        usage,
        mapped_at_creation: true,
    });

    if usage.contains(wgpu::BufferUsages::MAP_WRITE) {
        let view = b1.slice(0..0).get_mapped_range_mut().unwrap();
        assert!(view.is_empty());
    }

    b1.unmap();

    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
}

#[apply(gpu_test!)]
static EMPTY_BUFFER_READ: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .enable_noop()
            // Exposed by https://github.com/gfx-rs/wgpu/pull/11225
            .expect_fail(
                FailureCase::backend(wgpu::Backends::DX12)
                    .validation_error("RESOURCE_UNMAP_NOTMAPPED"),
            ),
    )
    .run_async(|ctx| async move {
        let usage = wgpu::BufferUsages::MAP_READ;
        test_empty_buffer_range_with_usage(&ctx, 2048, "regular buffer", usage).await;
        test_empty_buffer_range_with_usage(&ctx, 0, "zero-sized buffer", usage).await;
    });

#[apply(gpu_test!)]
static EMPTY_BUFFER_READ_WRITE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .expect_fail(FailureCase::always())
            .enable_noop(),
    )
    .run_async(|ctx| async move {
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE;
        test_empty_buffer_range_with_usage(&ctx, 2048, "regular buffer", usage).await;
        test_empty_buffer_range_with_usage(&ctx, 0, "zero-sized buffer", usage).await;
    });

/// Reused `MAP_READ` buffer must show the latest writes (#9306). Only fails
/// intermittently, on some hardware.
#[apply(gpu_test!)]
static MAP_READ_REUSED_BUFFER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(|ctx| async move {
        const WORDS: usize = 64 * 1024;
        const ITERATIONS: u32 = 16;
        let size = (WORDS * 4) as u64;

        let source = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("source"),
            size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        for iteration in 1..=ITERATIONS {
            let expected = vec![iteration; WORDS];
            if iteration % 2 == 0 {
                ctx.queue
                    .write_buffer(&source, 0, bytemuck::cast_slice(&expected));
                let mut encoder = ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                encoder.copy_buffer_to_buffer(&source, 0, &readback, 0, size);
                ctx.queue.submit([encoder.finish()]);
            } else {
                ctx.queue
                    .write_buffer(&readback, 0, bytemuck::cast_slice(&expected));
            }

            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, Result::unwrap);
            ctx.async_poll(wgpu::PollType::wait_indefinitely())
                .await
                .unwrap();
            {
                let view = readback.slice(..).get_mapped_range().unwrap();
                let words: &[u32] = bytemuck::cast_slice(&view);
                assert!(
                    words == expected.as_slice(),
                    "iteration {iteration}: read back stale contents"
                );
            }
            readback.unmap();
        }
    });

#[apply(gpu_test!)]
static MAP_OFFSET: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        // This test writes 16 bytes at the beginning of buffer mapped mapped with
        // an offset of 32 bytes. Then the buffer is copied into another buffer that
        // is read back and we check that the written bytes are correctly placed at
        // offset 32..48.
        // The goal is to check that get_mapped_range did not accidentally double-count
        // the mapped offset.

        let write_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        write_buf
            .slice(32..)
            .map_async(wgpu::MapMode::Write, move |result| {
                result.unwrap();
            });

        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();

        {
            let slice = write_buf.slice(32..48);
            let mut view = slice.get_mapped_range_mut().unwrap();
            for byte in view.slice(..) {
                byte.write(2);
            }
        }

        write_buf.unmap();

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        encoder.copy_buffer_to_buffer(&write_buf, 0, &read_buf, 0, 256);

        ctx.queue.submit(Some(encoder.finish()));

        read_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, Result::unwrap);

        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();

        let slice = read_buf.slice(..);
        let view = slice.get_mapped_range().unwrap();
        for byte in &view[0..32] {
            assert_eq!(*byte, 0);
        }
        for byte in &view[32..48] {
            assert_eq!(*byte, 2);
        }
        for byte in &view[48..] {
            assert_eq!(*byte, 0);
        }
    });

/// Mapping a buffer should see data previously written to the buffer, even if there was no
/// intervening submit.
///
/// Regression test for [#5173](https://github.com/gfx-rs/wgpu/issues/5173).
#[apply(gpu_test!)]
static MAP_WITHOUT_SUBMIT: GpuTestConfiguration =
    GpuTestConfiguration::new().run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 12,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });

        {
            let data = (0..12).map(|i| (i % 255) as u8).collect::<Vec<u8>>();
            let mut mapped = buffer.slice(0..12).get_mapped_range_mut().unwrap();
            assert!(mapped.len() == 12);
            mapped.copy_from_slice(&data);
        }

        buffer.unmap();

        buffer
            .slice(0..12)
            .map_async(wgpu::MapMode::Read, Result::unwrap);

        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();

        {
            let mapped = buffer.slice(0..12).get_mapped_range().unwrap();
            assert!(mapped.len() == 12);
            for (i, elt) in mapped.iter().enumerate() {
                assert_eq!(*elt, (i % 255) as u8);
            }
        }

        buffer.unmap();
    });

/// The WebGPU algorithm [validating shader binding][vsb] requires
/// implementations to check that buffer bindings are large enough to
/// hold the WGSL `storage` or `uniform` variables they're bound to.
///
/// This test tries to build a pipeline from a shader module with a
/// 32-byte variable and a bindgroup layout with a min_binding_size of
/// 16 for that variable's group/index. Pipeline creation should fail.
#[apply(gpu_test!)]
static MINIMUM_BUFFER_BINDING_SIZE_LAYOUT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().enable_noop())
    .run_sync(|ctx| {
        // Create a shader module that statically uses a storage buffer.
        let shader_module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                    r#"
                        @group(0) @binding(0)
                        var<storage, read_write> a: array<u32, 8>;
                        @compute @workgroup_size(1)
                        fn main() {
                            a[0] = a[1];
                        }
            "#,
                )),
            });

        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(16),
                        },
                        count: None,
                    }],
                });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        wgpu_test::fail(
            &ctx.device,
            || {
                let _ = ctx.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: None,
                        layout: Some(&pipeline_layout),
                        module: &shader_module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            },
            Some("shader global resourcebinding { group: 0, binding: 0 } is not available in the pipeline layout"),
        );
    });

/// The WebGPU algorithm [validating shader binding][vsb] requires
/// implementations to check that buffer bindings are large enough to
/// hold the WGSL `storage` or `uniform` variables they're bound to.
///
/// This test tries to dispatch a compute shader that uses a 32-byte
/// variable with a bindgroup layout with a min_binding_size of zero
/// (meaning, "validate at dispatch recording time") and a 16-byte
/// binding. Command recording should fail.
#[apply(gpu_test!)]
static MINIMUM_BUFFER_BINDING_SIZE_DISPATCH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().enable_noop())
    .run_sync(|ctx| {
        // This test tries to use a bindgroup layout with a
        // min_binding_size of 16 to an index whose WGSL type requires 32
        // bytes. Pipeline creation should fail.

        // Create a shader module that statically uses a storage buffer.
        let shader_module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                    r#"
                        @group(0) @binding(0)
                        var<storage, read_write> a: array<u32, 8>;
                        @compute @workgroup_size(1)
                        fn main() {
                            a[0] = a[1];
                        }
            "#,
                )),
            });

        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16, // too small for 32-byte var `a` in shader module
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });

        wgpu_test::fail(
            &ctx.device,
            || {
                let mut encoder = ctx.device.create_command_encoder(&Default::default());

                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });

                pass.set_bind_group(0, &bind_group, &[]);
                pass.set_pipeline(&pipeline);
                pass.dispatch_workgroups(1, 1, 1);

                drop(pass);
                let _ = encoder.finish();
            },
            Some("In bind group index 0, the buffer bound at binding index 0 is bound with size 16 where the shader expects 32"),
        );
    });

#[apply(gpu_test!)]
static CLEAR_OFFSET_OUTSIDE_RESOURCE_BOUNDS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_sync(|ctx| {
        let size = 16;

        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let out_of_bounds = size.checked_add(wgpu::COPY_BUFFER_ALIGNMENT).unwrap();

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffer, out_of_bounds, None);

        wgpu_test::fail(
            &ctx.device,
            || encoder.finish(),
            Some("Clear of 20..20 would end up overrunning the bounds of the buffer of size 16"),
        );
    });

#[apply(gpu_test!)]
static CLEAR_OFFSET_PLUS_SIZE_OUTSIDE_U64_BOUNDS: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|ctx| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16, // unimportant for this test
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let max_valid_offset = u64::MAX - (u64::MAX % wgpu::COPY_BUFFER_ALIGNMENT);
            let smallest_aligned_invalid_size = wgpu::COPY_BUFFER_ALIGNMENT;

            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(
                &buffer,
                max_valid_offset,
                Some(smallest_aligned_invalid_size),
            );

            wgpu_test::fail(
                &ctx.device,
                || encoder.finish(),
                Some(concat!(
                    "Clear starts at offset 18446744073709551612 with size of 4, ",
                    "but these added together exceed `u64::MAX`"
                )),
            );
        });

#[apply(gpu_test!)]
static DEVICE_DESTROY_WHILE_WRITING_MAPPED_BUFFER: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|_ctx| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ctx = _ctx;
                let buffer_size: u64 = 64 * 1024 * 1024; // 1MiB

                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("big buffer"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::MAP_WRITE,
                    mapped_at_creation: false,
                });

                buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Write, Result::unwrap);

                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();

                let mut view = buffer.slice(..).get_mapped_range_mut().unwrap();

                use std::sync::atomic::{AtomicBool, Ordering};

                let writing_started = &AtomicBool::new(false);
                let done = &AtomicBool::new(false);
                std::thread::scope(|s| {
                    s.spawn(move || {
                        while !writing_started.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }

                        let wgc_device = ctx.device.as_core().unwrap();
                        wgc_device.destroy();

                        while !done.load(Ordering::Relaxed) {
                            let _ = ctx.device.poll(wgpu::PollType::Poll);
                        }
                    });

                    s.spawn(move || {
                        let data = vec![0x55u8; buffer_size as usize];
                        writing_started.store(true, Ordering::Release);

                        for _ in 0..20 {
                            view.copy_from_slice(&data);
                            std::thread::yield_now();
                        }

                        done.store(true, Ordering::Relaxed);
                    });
                });
            }
        });

#[apply(gpu_test!)]
static DEVICE_DESTROY_WHILE_READING_MAPPED_BUFFER: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|_ctx| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ctx = _ctx;
                let buffer_size: u64 = 64 * 1024 * 1024; // 1MiB

                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("big buffer"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });

                buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, Result::unwrap);

                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();

                let view = buffer.slice(..).get_mapped_range().unwrap();

                use std::sync::atomic::{AtomicBool, Ordering};

                let writing_started = &AtomicBool::new(false);
                let done = &AtomicBool::new(false);
                std::thread::scope(|s| {
                    s.spawn(move || {
                        while !writing_started.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }

                        let wgc_device = ctx.device.as_core().unwrap();
                        wgc_device.destroy();

                        while !done.load(Ordering::Relaxed) {
                            let _ = ctx.device.poll(wgpu::PollType::Poll);
                        }
                    });

                    s.spawn(move || {
                        let mut data = vec![0u8; buffer_size as usize];
                        writing_started.store(true, Ordering::Release);

                        for _ in 0..20 {
                            data.copy_from_slice(&view);
                            std::thread::yield_now();
                        }

                        done.store(true, Ordering::Relaxed);
                    });
                });
            }
        });

#[apply(gpu_test!)]
static BUFFER_DESTROY_WHILE_WRITING_MAPPED_BUFFER: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|_ctx| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ctx = _ctx;
                let buffer_size: u64 = 64 * 1024 * 1024; // 1MiB

                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("big buffer"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::MAP_WRITE,
                    mapped_at_creation: false,
                });

                buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Write, Result::unwrap);

                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();

                let mut view = buffer.slice(..).get_mapped_range_mut().unwrap();

                use std::sync::atomic::{AtomicBool, Ordering};

                let writing_started = &AtomicBool::new(false);
                let done = &AtomicBool::new(false);
                std::thread::scope(|s| {
                    s.spawn(move || {
                        while !writing_started.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }

                        let wgc_buffer = unsafe { buffer.as_core() }.unwrap();
                        wgc_buffer.destroy(); // should call wgc's destroy

                        while !done.load(Ordering::Relaxed) {
                            let _ = ctx.device.poll(wgpu::PollType::Poll);
                        }
                    });

                    s.spawn(move || {
                        let data = vec![0x55u8; buffer_size as usize];
                        writing_started.store(true, Ordering::Release);

                        for _ in 0..20 {
                            view.copy_from_slice(&data);
                            std::thread::yield_now();
                        }

                        done.store(true, Ordering::Relaxed);
                    });
                });
            }
        });

#[apply(gpu_test!)]
static BUFFER_DESTROY_WHILE_READING_MAPPED_BUFFER: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|_ctx| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ctx = _ctx;
                let buffer_size: u64 = 64 * 1024 * 1024; // 1MiB

                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("big buffer"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });

                buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, Result::unwrap);

                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();

                let view = buffer.slice(..).get_mapped_range().unwrap();

                use std::sync::atomic::{AtomicBool, Ordering};

                let writing_started = &AtomicBool::new(false);
                let done = &AtomicBool::new(false);
                std::thread::scope(|s| {
                    s.spawn(move || {
                        while !writing_started.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }

                        let wgc_buffer = unsafe { buffer.as_core() }.unwrap();
                        wgc_buffer.destroy();

                        while !done.load(Ordering::Relaxed) {
                            let _ = ctx.device.poll(wgpu::PollType::Poll);
                        }
                    });

                    s.spawn(move || {
                        let mut data = vec![0u8; buffer_size as usize];
                        writing_started.store(true, Ordering::Release);

                        for _ in 0..20 {
                            data.copy_from_slice(&view);
                            std::thread::yield_now();
                        }

                        done.store(true, Ordering::Relaxed);
                    });
                });
            }
        });
