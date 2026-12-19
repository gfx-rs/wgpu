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
