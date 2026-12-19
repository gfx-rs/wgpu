use metal_rust::{
    metal::{ResidencyAllocation, ResidencySetDescriptor},
    ResourceOptions,
};
use objc2::Message;

#[test]
#[ignore = "requires a Metal 4 capable Apple device"]
fn metal4_submission_retains_resources_until_event_completion() {
    let device = metal_rust::Device::system_default().expect("Metal device");
    // SAFETY: retain the live native device without transferring its ownership.
    let native = unsafe { device.__private_ffi_device().as_mtl_device() };
    let retained = native.retain();
    // SAFETY: the retained device is live; no optional features are requested.
    let hal = unsafe {
        super::Device::device_from_raw(retained, wgt::Features::empty(), &wgt::Limits::default())
    };
    assert!(core::ptr::eq(native, &**hal.raw_device()));
    let queue = device.new_mtl4_command_queue().expect("Metal 4 queue");
    let allocator = device.new_mtl4_command_allocator().unwrap();
    let source = device.new_buffer(4, ResourceOptions::SHARED).unwrap();
    let target = device.new_buffer(4, ResourceOptions::SHARED).unwrap();
    source.write(0, &0x12345678_u32.to_ne_bytes()).unwrap();
    let residency = device
        .new_residency_set(&ResidencySetDescriptor::new().unwrap())
        .unwrap();
    residency
        .add_allocations(&[
            ResidencyAllocation::Buffer(&source),
            ResidencyAllocation::Buffer(&target),
        ])
        .unwrap();
    residency.commit().unwrap();
    queue.add_residency_set(&residency).unwrap();
    let gate = device.new_event().unwrap();
    let done = device.new_event().unwrap();
    let mut command = device
        .new_mtl4_command_buffer()
        .unwrap()
        .begin(&allocator, None)
        .unwrap();
    let encoder = command.compute_encoder().unwrap();
    encoder.copy_buffer(&source, 0..4, &target, 0).unwrap();
    encoder.end().unwrap();
    queue.wait_for_event(&gate, 1).unwrap();
    let pending = queue.submit(vec![command.end().unwrap()], None).unwrap();
    queue.signal_event(&done, 1).unwrap();
    let releasing_queue = device.new_mtl4_command_queue().unwrap();
    releasing_queue.signal_event(&gate, 1).unwrap();
    pending.wait().unwrap();
    assert_eq!(target.read(0, 4).unwrap(), 0x12345678_u32.to_ne_bytes());
}

#[test]
#[ignore = "requires a Metal 4 capable Apple device"]
fn compute_binding_snapshot_applies_dynamic_offset_and_executes() {
    use objc2_metal::{MTLDevice, MTLResourceOptions};
    let device = metal_rust::Device::system_default().unwrap();
    // SAFETY: this borrowed native device remains owned by `device`.
    let raw_device = unsafe { device.__private_ffi_device().as_mtl_device() };
    let raw = raw_device
        .newBufferWithLength_options(512, MTLResourceOptions::StorageModeShared)
        .unwrap();
    // SAFETY: `raw` is a live retained buffer on the same device.
    let native = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(&raw) }.unwrap();
    let buffer = metal_rust::Buffer::from_ffi_buffer(native);
    buffer.write(256, &41u32.to_ne_bytes()).unwrap();
    let ptr = core::ptr::NonNull::from(&*raw);
    let mut group = super::BindGroup::default();
    group.counters.cs.buffers = 1;
    group.buffers.push(super::BufferLikeResource::Buffer {
        ptr,
        offset: 0,
        dynamic_index: Some(0),
        binding_size: wgt::BufferSize::new(4),
        binding_location: 7,
    });
    let mut info = super::BindGroupLayoutInfo {
        base_resource_indices: Default::default(),
    };
    info.base_resource_indices.cs.buffers = 2;
    let mut infos = core::array::from_fn(|_| None);
    infos[0] = Some(info);
    let layout = super::PipelineLayout {
        bind_group_infos: infos,
        immediates_infos: Default::default(),
        total_immediates: 0,
        per_stage_map: Default::default(),
        binding_array_length_map: Default::default(),
    };
    // SAFETY: the group and its retained buffer remain alive; GPU work is ordered below.
    let snapshot = unsafe { group.capture_metal4_compute_bindings(&layout, 0, &[256]) }.unwrap();
    assert_eq!(snapshot.sizes, [((0, 7, 0), 4)]);
    // SAFETY: identical owners; missing dynamic offset must be rejected.
    assert!(unsafe { group.capture_metal4_compute_bindings(&layout, 0, &[]) }.is_none());
    let compiler = device
        .new_mtl4_compiler(&metal_rust::metal4::CompilerDescriptor::new().unwrap())
        .unwrap();
    let library_desc = metal_rust::metal4::LibraryDescriptor::new().unwrap();
    library_desc.set_source("#include <metal_stdlib>\nusing namespace metal; kernel void add(device uint *v [[buffer(2)]], constant uint *sizes [[buffer(1)]]) { v[0] += sizes[0] / 4; }").unwrap();
    let library = compiler.new_library(&library_desc).unwrap();
    let function = metal_rust::metal4::LibraryFunctionDescriptor::new().unwrap();
    function.set_library(Some(&library)).unwrap();
    function.set_name("add").unwrap();
    let pipeline_desc = metal_rust::metal4::ComputePipelineDescriptor::new().unwrap();
    pipeline_desc
        .set_compute_function_descriptor(Some(&function.as_function_descriptor()))
        .unwrap();
    let pipeline = compiler
        .new_compute_pipeline(&pipeline_desc, None, None)
        .unwrap();
    // SAFETY: pipeline and captured binding belong to the same device; no other
    // queue accesses this resource while the dispatch is pending.
    let command = unsafe {
        super::encode_metal4_compute_dispatch(
            &device,
            &pipeline,
            &[&snapshot],
            Some((1, &[4])),
            [1, 1, 1],
            [1, 1, 1],
            &[],
        )
    }
    .unwrap();
    let queue = device.new_mtl4_command_queue().unwrap();
    queue.submit(vec![command], None).unwrap().wait().unwrap();
    assert_eq!(buffer.read(256, 4).unwrap(), 42u32.to_ne_bytes());
    let raw_indirect = raw_device
        .newBufferWithLength_options(12, MTLResourceOptions::StorageModeShared)
        .unwrap();
    // SAFETY: the indirect buffer is retained and belongs to the same device.
    let indirect = metal_rust::Buffer::from_ffi_buffer(
        unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(&raw_indirect) }.unwrap(),
    );
    indirect
        .write(0, &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
        .unwrap();
    // SAFETY: the pipeline, resources, and indirect arguments belong to this device;
    // the prior submission completed before this one is encoded.
    let command = unsafe {
        super::encode_metal4_compute_dispatches(
            &device,
            &pipeline,
            &[&snapshot],
            Some((1, &[4])),
            &[super::Metal4Dispatch::Indirect {
                buffer: raw_indirect,
                offset: 0,
            }],
            None,
            ([1, 1, 1], &[]),
        )
    }
    .unwrap();
    queue.submit(vec![command], None).unwrap().wait().unwrap();
    assert_eq!(buffer.read(256, 4).unwrap(), 43u32.to_ne_bytes());
}
