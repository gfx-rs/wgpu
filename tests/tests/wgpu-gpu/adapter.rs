use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([STRICT_WEBGPU_COMPLIANCE_ADAPTER, QUEUE_FAMILIES]);
}

#[apply(gpu_test!)]
static STRICT_WEBGPU_COMPLIANCE_ADAPTER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .instance_flags(wgpu::InstanceFlags::STRICT_WEBGPU_COMPLIANCE)
            .enable_noop(),
    )
    .run_sync(|ctx| {
        assert!(ctx
            .adapter
            .get_downlevel_capabilities()
            .is_webgpu_compliant());
        let mut limits = wgpu::Limits::defaults();
        limits.zero_native_only();
        assert!(limits.check_limits(&ctx.adapter.limits()));
    });

/// Family zero supports graphics, and every family has queues.
#[apply(gpu_test!)]
static QUEUE_FAMILIES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_sync(|ctx| {
        let families = ctx.adapter.get_info().queue_families;
        assert!(families[0]
            .capabilities
            .contains(wgpu::QueueFlags::GRAPHICS));
        for family in &families {
            assert!(family.num_queues >= 1, "{families:?}");
        }
    });
