//! WARP coverage for placed-resource creation and rollback.
//!
//! These tests call `ID3D12Device` on the WARP adapter. They do not stub COM.
//! `S_OK` with a null resource, an error that also returns a resource, and a
//! failed `free` are covered by the `finish_resource_creation` tests. `SetName`
//! failing after a successful create is not reproduced here.

use alloc::vec::Vec;
use core::mem::size_of;

use windows::{
    core::Interface,
    Win32::Graphics::{
        Direct3D::D3D_FEATURE_LEVEL_11_0,
        Direct3D12::{
            self, D3D12CreateDevice, ID3D12CommandSignature, ID3D12Device,
            D3D12_COMMAND_SIGNATURE_DESC, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_INDIRECT_ARGUMENT_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        },
        Dxgi::{
            Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
            CreateDXGIFactory2, IDXGIAdapter, IDXGIAdapter1, IDXGIFactory4,
        },
    },
};

use super::{Allocator, DeviceAllocationContext};
use crate::auxil::dxgi::factory::DxgiAdapter;

fn warp() -> (ID3D12Device, DxgiAdapter) {
    let factory: IDXGIFactory4 =
        unsafe { CreateDXGIFactory2(Default::default()) }.expect("CreateDXGIFactory2");
    let adapter: IDXGIAdapter = unsafe { factory.EnumWarpAdapter() }.expect("EnumWarpAdapter");
    let mut device = None;
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }
        .expect("WARP D3D12CreateDevice");
    let adapter1: IDXGIAdapter1 = adapter.cast().expect("IDXGIAdapter1");
    (device.expect("WARP device"), DxgiAdapter::new(adapter1))
}

fn signature(
    device: &ID3D12Device,
    byte_stride: usize,
    argument_type: Direct3D12::D3D12_INDIRECT_ARGUMENT_TYPE,
) -> ID3D12CommandSignature {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: argument_type,
        ..Default::default()
    };
    let mut signature = None;
    unsafe {
        device.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: byte_stride as u32,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            },
            None,
            &mut signature,
        )
    }
    .expect("CreateCommandSignature");
    signature.expect("command signature")
}

fn zero_buffer(device: &ID3D12Device) -> Direct3D12::ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: 64 * 1024,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let properties = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut resource = None;
    unsafe {
        device.CreateCommittedResource(
            &properties,
            Direct3D12::D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )
    }
    .expect("zero buffer");
    resource.expect("zero buffer")
}

struct Fixture {
    device: ID3D12Device,
    allocator: Allocator,
    shared: super::super::DeviceShared,
    counters: wgt::HalCounters,
}

impl Fixture {
    fn new() -> Self {
        let (device, adapter) = warp();
        let private_caps = super::super::PrivateCapabilities {
            instance_flags: wgt::InstanceFlags::empty(),
            workarounds: super::super::Workarounds::default(),
            heterogeneous_resource_heaps: true,
            memory_architecture: super::super::MemoryArchitecture::Unified {
                cache_coherent: true,
            },
            heap_create_not_zeroed: false,
            casting_fully_typed_format_supported: false,
            suballocation_supported: true,
            shader_model: naga::back::hlsl::ShaderModel::V5_1,
            max_sampler_descriptor_heap_size: 1,
            unrestricted_buffer_texture_copy_pitch_supported: false,
        };
        // `create_*` does not use the signatures, heaps, or zero buffer when the
        // memory-budget threshold is unset. `DeviceShared` still owns them.
        let shared = super::super::DeviceShared {
            adapter,
            zero_buffer: zero_buffer(&device),
            cmd_signatures: super::super::CommandSignatures {
                draw: signature(
                    &device,
                    size_of::<wgt::DrawIndirectArgs>(),
                    Direct3D12::D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
                ),
                draw_indexed: signature(
                    &device,
                    size_of::<wgt::DrawIndexedIndirectArgs>(),
                    Direct3D12::D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                ),
                draw_mesh: None,
                dispatch: signature(
                    &device,
                    size_of::<wgt::DispatchIndirectArgs>(),
                    Direct3D12::D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
                ),
            },
            heap_views: super::super::descriptor::GeneralHeap::new(
                &device,
                Direct3D12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                1,
            )
            .expect("view heap"),
            sampler_heap: super::super::sampler::SamplerHeap::new(&device, &private_caps)
                .expect("sampler heap"),
            private_caps,
        };
        let allocator = Allocator::new(
            &device,
            &wgt::MemoryHints::MemoryUsage,
            wgt::MemoryBudgetThresholds {
                for_resource_creation: None,
                for_device_loss: None,
            },
        )
        .expect("allocator");
        Self {
            device,
            allocator,
            shared,
            counters: wgt::HalCounters::default(),
        }
    }

    fn context(&self) -> DeviceAllocationContext<'_> {
        DeviceAllocationContext {
            raw: &self.device,
            shared: &self.shared,
            mem_allocator: &self.allocator,
            counters: &self.counters,
        }
    }
}

fn allocated_bytes(fixture: &Fixture) -> u64 {
    fixture.allocator.generate_report().total_allocated_bytes
}

fn assert_clean(fixture: &Fixture) {
    assert_eq!(allocated_bytes(fixture), 0, "suballocation leaked");
    assert_eq!(fixture.counters.buffer_memory.read(), 0);
    assert_eq!(fixture.counters.texture_memory.read(), 0);
    assert_eq!(fixture.counters.acceleration_structure_memory.read(), 0);
}

fn texture_desc(layout: Direct3D12::D3D12_TEXTURE_LAYOUT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: layout,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

fn texture<'a>() -> crate::TextureDescriptor<'a> {
    crate::TextureDescriptor {
        label: None,
        size: wgt::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgt::TextureDimension::D2,
        format: wgt::TextureFormat::Rgba8Unorm,
        usage: wgt::TextureUses::COPY_DST,
        memory_flags: crate::MemoryFlags::empty(),
        texture_binding_view_dimension: None,
        view_formats: Vec::new(),
    }
}

#[test]
fn placed_buffer_and_texture_transfer_ownership() {
    let fixture = Fixture::new();
    let context = fixture.context();

    let (resource, allocation) = context
        .create_buffer(&crate::BufferDescriptor {
            label: None,
            size: 64 * 1024,
            usage: wgt::BufferUses::COPY_DST,
            memory_flags: crate::MemoryFlags::empty(),
        })
        .expect("placed buffer");
    assert!(allocated_bytes(&fixture) >= 64 * 1024);
    assert_eq!(
        fixture.counters.buffer_memory.read(),
        allocation.size() as isize
    );
    context.free_resource(resource, allocation);
    assert_clean(&fixture);

    let (resource, allocation) = context
        .create_texture(&texture(), texture_desc(D3D12_TEXTURE_LAYOUT_UNKNOWN))
        .expect("placed texture");
    assert!(fixture.counters.texture_memory.read() > 0);
    assert_eq!(
        fixture.counters.texture_memory.read(),
        allocation.size() as isize
    );
    context.free_resource(resource, allocation);
    assert_clean(&fixture);
}

fn assert_native_rejection<T: core::fmt::Debug>(
    create: impl FnOnce() -> Result<T, crate::DeviceError>,
    description: &str,
) {
    #[cfg(not(feature = "internal_error_panic"))]
    assert_eq!(
        create().expect_err(description),
        crate::DeviceError::Unexpected
    );

    #[cfg(feature = "internal_error_panic")]
    {
        let panic = std::panic::catch_unwind(core::panic::AssertUnwindSafe(create))
            .expect_err("native resource rejection must panic");
        let message = panic
            .downcast_ref::<alloc::string::String>()
            .expect("formatted DXGI panic");
        let error = message
            .strip_prefix(description)
            .expect("resource creation panic");
        assert!(!error.starts_with(" Device lost ("), "{message}");
    }
}

#[test]
fn placed_native_rejection_releases_the_reservation() {
    let fixture = Fixture::new();
    let context = fixture.context();
    let desc = texture_desc(D3D12_TEXTURE_LAYOUT_ROW_MAJOR);

    for _ in 0..3 {
        assert_native_rejection(
            || context.create_texture(&texture(), desc),
            "Placed texture creation failed:",
        );
        assert_clean(&fixture);
    }

    assert_native_rejection(
        || {
            context.create_acceleration_structure(
                &crate::AccelerationStructureDescriptor {
                    label: None,
                    size: 64 * 1024,
                    format: crate::AccelerationStructureFormat::TopLevel,
                    allow_compaction: false,
                },
                desc,
            )
        },
        "Placed acceleration structure creation failed:",
    );
    assert_clean(&fixture);
}
