use std::{num::NonZeroU64, time::Duration};

use wgpu::{
    Backends, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingResource, BindingType, BufferBindingType, BufferDescriptor, BufferUsages, CommandBuffer,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipelineDescriptor,
    PipelineLayoutDescriptor, PollType, ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        WAIT,
        WAIT_INDEFINITELY_LONG_RUNNING,
        WAIT_WITH_TIMEOUT,
        WAIT_WITH_TIMEOUT_MAX,
        DOUBLE_WAIT,
        WAIT_ON_SUBMISSION,
        WAIT_ON_SUBMISSION_WITH_TIMEOUT,
        WAIT_ON_SUBMISSION_WITH_TIMEOUT_MAX,
        DOUBLE_WAIT_ON_SUBMISSION,
        WAIT_OUT_OF_ORDER,
        WAIT_AFTER_BAD_SUBMISSION,
        WAIT_ON_FAILED_SUBMISSION,
        DESTROY_DURING_WAIT,
    ]);
}

fn generate_dummy_work(ctx: &TestingContext) -> CommandBuffer {
    let buffer = ctx.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });

    let bind_group_layout = ctx
        .device
        .create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(NonZeroU64::new(16).unwrap()),
                },
                count: None,
            }],
        });

    let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::Buffer(buffer.as_entire_buffer_binding()),
        }],
    });

    let mut cmd_buf = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());

    let mut cpass = cmd_buf.begin_compute_pass(&ComputePassDescriptor::default());
    cpass.set_bind_group(0, &bind_group, &[]);
    drop(cpass);

    cmd_buf.finish()
}

#[apply(gpu_test!)]
static WAIT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .await
        .unwrap();
    });

/// Regression test for <https://github.com/gfx-rs/wgpu/issues/9531>. In common
/// configurations, Metal will terminate this command buffer due to "impacting
/// interactivity". Depending on which wait-for-completion code path was used, `wgpu` could
/// previously hang waiting for `MTLCommandBufferStatus::Completed`, when the actual status
/// was the terminal `MTLCommandBufferStatus::Error`.
///
/// At present this test expects no hang. <https://github.com/gfx-rs/wgpu/issues/9545>
/// proposes propagating the failure by losing the device. If that is implemented, this test
/// should be updated accordingly. Care may be needed to avoid flakiness in cases where no
/// termination occurs.
#[apply(gpu_test!)]
static WAIT_INDEFINITELY_LONG_RUNNING: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(!Backends::METAL)),
    )
    .run_async(|ctx| async move {
        const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var x: u32 = gid.x ^ 0xDEADBEEFu;
    for (var i: u32 = 0u; i < 5000000u; i++) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
    }
    buf[gid.x] = x;
}
"#;

        const N_THREADS: u32 = 1024 * 64;

        let module = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(SHADER.into()),
        });
        let buffer = ctx.device.create_buffer(&BufferDescriptor {
            label: None,
            size: (N_THREADS as u64) * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bind_group_layout = ctx
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(N_THREADS / 64, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));

        // TODO(https://github.com/gfx-rs/wgpu/issues/9545): `wgpu` should raise an error
        // for the terminated command buffer (e.g. lose the device), and this test should
        // check for the expected error. Care may be needed to avoid flakiness in cases
        // where no termination occurs.

        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
    });

#[apply(gpu_test!)]
static WAIT_WITH_TIMEOUT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(1)),
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static WAIT_WITH_TIMEOUT_MAX: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::MAX),
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static DOUBLE_WAIT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .await
        .unwrap();
        ctx.async_poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static WAIT_ON_SUBMISSION: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        let index = ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: index,
            timeout: None,
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static WAIT_ON_SUBMISSION_WITH_TIMEOUT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        let index = ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: index,
            timeout: Some(Duration::from_secs(1)),
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static WAIT_ON_SUBMISSION_WITH_TIMEOUT_MAX: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        let index = ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: index,
            timeout: Some(Duration::MAX),
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static DOUBLE_WAIT_ON_SUBMISSION: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf = generate_dummy_work(&ctx);

        let index = ctx.queue.submit(Some(cmd_buf));
        ctx.async_poll(PollType::Wait {
            submission_index: index.clone(),
            timeout: None,
        })
        .await
        .unwrap();
        ctx.async_poll(PollType::Wait {
            submission_index: index,
            timeout: None,
        })
        .await
        .unwrap();
    });

#[apply(gpu_test!)]
static WAIT_OUT_OF_ORDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let cmd_buf1 = generate_dummy_work(&ctx);
        let cmd_buf2 = generate_dummy_work(&ctx);

        let index1 = ctx.queue.submit(Some(cmd_buf1));
        let index2 = ctx.queue.submit(Some(cmd_buf2));
        ctx.async_poll(PollType::Wait {
            submission_index: index2,
            timeout: None,
        })
        .await
        .unwrap();
        ctx.async_poll(PollType::Wait {
            submission_index: index1,
            timeout: None,
        })
        .await
        .unwrap();
    });

/// Submit a command buffer to the wrong device. A wait poll shouldn't hang.
///
/// We can't catch panics on Wasm, since they get reported directly to the
/// console.
#[apply(gpu_test!)]
static WAIT_AFTER_BAD_SUBMISSION: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        wgpu_test::TestParameters::default()
            .skip(wgpu_test::FailureCase::webgl2())
            .enable_noop(),
    )
    .run_async(wait_after_bad_submission);

async fn wait_after_bad_submission(ctx: TestingContext) {
    let (device2, queue2) =
        wgpu_test::initialize_device(&ctx.adapter, ctx.device_features, ctx.device_limits.clone())
            .await;

    let command_buffer1 = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default())
        .finish();

    // This should panic, since the command buffer belongs to the wrong
    // device, and queue submission errors seem to be fatal errors?
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        queue2.submit([command_buffer1]);
    }));
    assert!(result.is_err());

    // This should not hang.
    //
    // Specifically, the failed submission should not cause a new fence value to
    // be allocated that will not be signalled until further work is
    // successfully submitted, causing a greater fence value to be signalled.
    device2.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

/// Wait on a submission index that corresponds to a *failed* submission,
/// where a *later* submission succeeded — i.e. the failed index is a "hole"
/// below `last_successful_submission_index`.
///
/// This bypasses the wgpu-core `maintain()` guard (which only rejects indices
/// strictly greater than `last_successful_submission_index`) and exercises a
/// corner case of the HAL `wait` precondition documented at
/// `wgpu-hal/src/lib.rs`:
///
/// > The `value` argument must not exceed the highest value that an actual
/// > operation you have already presented to the device is going to store in
/// > `fence`.
///
/// `wgpu::Queue::submit` returns `None` for a failed submission, and
/// `wgpu::Device::poll` only accepts indices returned by successful
/// submissions, so the hole index cannot be used through the `wgpu` API. This
/// test therefore submits and polls through the underlying wgpu-core queue and
/// device, where a submission index is a plain `u64` we can construct
/// ourselves.
///
/// Regression test for <https://github.com/gfx-rs/wgpu/issues/9498>.
#[apply(gpu_test!)]
static WAIT_ON_FAILED_SUBMISSION: GpuTestConfiguration = GpuTestConfiguration::new()
    // Needs the wgpu-core backend.
    .parameters(TestParameters::default().skip(FailureCase::backend(Backends::BROWSER_WEBGPU)))
    .run_async(wait_on_failed_submission);

async fn wait_on_failed_submission(ctx: TestingContext) {
    // Create an alternate device; we will produce a failed submission by
    // submitting a command buffer to the wrong device.
    let (device2, queue2) =
        wgpu_test::initialize_device(&ctx.adapter, ctx.device_features, ctx.device_limits.clone())
            .await;

    // 1. Successful empty submit. Advances `last_successful_submission_index`.
    let idx_before = queue2
        .as_core()
        .unwrap()
        .submit(&[])
        .expect("empty submission should succeed");

    // 2. Failed submit (cross-device cmd buffer). Burns an index but does not
    //    advance `last_successful_submission_index`. Use an error scope so the
    //    validation error is not fatal.
    let command_buffer_wrong_device = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default())
        .finish();
    let scope = device2.push_error_scope(wgpu::ErrorFilter::Validation);
    queue2.submit([command_buffer_wrong_device]);
    let scope_error = scope.pop().await;
    assert!(
        scope_error.is_some(),
        "expected the cross-device submission to produce a validation error"
    );

    // 3. Another successful submit, this time with substantial work, so the
    //    GPU is still busy when we issue the poll below.
    //
    //    Several backends' HAL `wait` implementations have a fast path "if
    //    last_completed >= wait_value, return immediately". Per-submit
    //    bookkeeping (e.g. GLES `Fence::get_latest`) probes pending fences
    //    for completion and advances `last_completed`, so an empty submit
    //    here would let the fast path apply and mask the code path we
    //    want to exercise — the pending-fence search where the only
    //    candidate fence has a value strictly greater than `wait_value`.
    let big_size = 64 * 1024 * 1024;
    let src = device2.create_buffer(&BufferDescriptor {
        label: Some("src"),
        size: big_size,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dst = device2.create_buffer(&BufferDescriptor {
        label: Some("dst"),
        size: big_size,
        usage: BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device2.create_command_encoder(&CommandEncoderDescriptor::default());
    // Stack several copies to extend the GPU work duration.
    for _ in 0..16 {
        encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, Some(big_size));
    }
    // `wgpu` returns no index for the failed submission, so submit through
    // wgpu-core to get the index right after it.
    let idx_after = queue2
        .as_core()
        .unwrap()
        .submit(&[encoder.finish().as_core().unwrap()])
        .expect("submission should succeed");

    // Each submission attempt consumes exactly one index, so the failed one
    // sits between the two successful ones.
    let bad_index = idx_after - 1;
    assert!(idx_before < bad_index);

    // 4. The interesting wait: pass the hole index to `poll(Wait)`. The
    //    wgpu-core guard sees `bad_index <= last_successful_submission_index`
    //    and lets it through to the HAL `wait`, which is being asked to wait
    //    on a fence value no operation actually presented. Must not panic or
    //    hang.
    let result = device2.as_core().unwrap().poll(wgpu_types::PollType::Wait {
        submission_index: Some(bad_index),
        timeout: Some(Duration::from_secs(5)),
    });
    let _ = result;
}

/// Check that `Buffer::destroy` does not wait for another thread blocked in `Device::poll` with `PollType::Wait`.
#[apply(gpu_test!)]
static DESTROY_DURING_WAIT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            // On NVIDIA WGL, making the context current on another thread waits for its
            // queued GPU work, so destroy stalls even when no thread is waiting.
            .skip(FailureCase::backend_adapter(Backends::GL, "NVIDIA")),
    )
    .run_sync(|_ctx| {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::{
                sync::atomic::{AtomicBool, Ordering},
                time::Instant,
            };

            const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@group(0) @binding(1) var<storage, read> iterations: u32;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var x: u32 = gid.x ^ 0xDEADBEEFu;
    for (var i: u32 = 0u; i < iterations; i++) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
    }
    buf[gid.x] = x;
}
"#;

            let ctx = &_ctx;
            let module = ctx.device.create_shader_module(ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::Wgsl(SHADER.into()),
            });
            let pipeline = ctx
                .device
                .create_compute_pipeline(&ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let output = ctx.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 64 * 4,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let iterations = ctx.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 4,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: output.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: iterations.as_entire_binding(),
                    },
                ],
            });
            let submit = || {
                let mut encoder = ctx
                    .device
                    .create_command_encoder(&CommandEncoderDescriptor::default());
                {
                    let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
                    cpass.set_pipeline(&pipeline);
                    cpass.set_bind_group(0, &bind_group, &[]);
                    cpass.dispatch_workgroups(1, 1, 1);
                }
                ctx.queue.submit(Some(encoder.finish()));
            };

            // GPU speeds differ a lot, so grow the loop until one submission takes 20 ms.
            let mut count = 1u32 << 12;
            loop {
                ctx.queue
                    .write_buffer(&iterations, 0, bytemuck::bytes_of(&count));
                let start = Instant::now();
                submit();
                ctx.device.poll(PollType::wait_indefinitely()).unwrap();
                if start.elapsed() >= Duration::from_millis(20) || count >= 1 << 30 {
                    break;
                }
                count *= 2;
            }

            // Queue 200 to 400 ms of work. Longer can hit driver preemption timeouts and GPU resets.
            for _ in 0..10 {
                submit();
            }

            let buffer = ctx.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 16,
                usage: BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let waiting = &AtomicBool::new(false);
            std::thread::scope(|s| {
                s.spawn(move || {
                    waiting.store(true, Ordering::Release);
                    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
                });

                while !waiting.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                // Give the other thread time to start waiting.
                std::thread::sleep(Duration::from_millis(20));

                let start = Instant::now();
                buffer.destroy();
                let elapsed = start.elapsed();
                assert!(
                    elapsed < Duration::from_millis(100),
                    "Buffer::destroy took {elapsed:?} while another thread was waiting"
                );
            });
        }
    });
