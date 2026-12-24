//! Allocation and export of DMA-bufs with raw Vulkan calls on the device under test.
//!
//! This is a separate module because it could also be used to test GLES DMA-buf import.

use std::os::fd::{FromRawFd, OwnedFd};

use ash::vk;
use wgpu::hal::{api::Vulkan, vulkan as hal_vk};

const DMA_BUF: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;

const MEMORY_PLANE_ASPECTS: [vk::ImageAspectFlags; 4] = [
    vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
    vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
    vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
    vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
];

#[derive(Clone, Copy, Debug)]
pub struct Modifier {
    pub modifier: u64,
    pub plane_count: u32,
    pub features: vk::FormatFeatureFlags,
}

pub struct Vk {
    instance: ash::Instance,
    device: ash::Device,
    physical_device: vk::PhysicalDevice,
    memory_fd: ash::khr::external_memory_fd::Device,
    drm_modifier: ash::ext::image_drm_format_modifier::Device,
}

/// A buffer whose memory can be exported as a DMA-buf.
///
/// The memory is not owned by wgpu; release it with [`Vk::free_buffer`].
pub struct ExportedBuffer {
    pub buffer: wgpu::Buffer,
    memory: vk::DeviceMemory,
}

/// An image with a DRM format modifier whose memory has been exported as a DMA-buf.
pub struct ExportedImage {
    pub texture: wgpu::Texture,
    pub fd: OwnedFd,
    pub modifier: Modifier,
    pub layouts: Vec<hal_vk::DmaBufPlaneLayout>,
}

impl Vk {
    pub fn new(device: &hal_vk::Device) -> Self {
        let instance = device.shared_instance().raw_instance().clone();
        let raw = device.raw_device().clone();
        Self {
            memory_fd: ash::khr::external_memory_fd::Device::new(&instance, &raw),
            drm_modifier: ash::ext::image_drm_format_modifier::Device::new(&instance, &raw),
            physical_device: device.raw_physical_device(),
            instance,
            device: raw,
        }
    }

    /// Lists the DRM format modifiers of `format` that support DMA-buf
    /// handles with `external_features` for images with `usage` and `flags`.
    pub fn modifiers(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
        view_formats: &[vk::Format],
        external_features: vk::ExternalMemoryFeatureFlags,
    ) -> Vec<Modifier> {
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        unsafe {
            self.instance.get_physical_device_format_properties2(
                self.physical_device,
                format,
                &mut props,
            )
        };
        let mut raw = vec![
            vk::DrmFormatModifierPropertiesEXT::default();
            list.drm_format_modifier_count as usize
        ];
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut raw);
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        unsafe {
            self.instance.get_physical_device_format_properties2(
                self.physical_device,
                format,
                &mut props,
            )
        };
        let count = list.drm_format_modifier_count as usize;
        raw.truncate(count);

        raw.into_iter()
            .filter(|m| {
                self.supports_modifier(
                    format,
                    usage,
                    flags,
                    view_formats,
                    m.drm_format_modifier,
                    external_features,
                )
            })
            .map(|m| Modifier {
                modifier: m.drm_format_modifier,
                plane_count: m.drm_format_modifier_plane_count,
                features: m.drm_format_modifier_tiling_features,
            })
            .collect()
    }

    fn supports_modifier(
        &self,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
        view_formats: &[vk::Format],
        modifier: u64,
        external_features: vk::ExternalMemoryFeatureFlags,
    ) -> bool {
        let mut external =
            vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(DMA_BUF);
        let mut drm = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(view_formats);
        let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .flags(flags)
            .push_next(&mut external)
            .push_next(&mut drm);
        if !view_formats.is_empty() {
            info = info.push_next(&mut format_list);
        }
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
        let result = unsafe {
            self.instance.get_physical_device_image_format_properties2(
                self.physical_device,
                &info,
                &mut props,
            )
        };
        result.is_ok()
            && external_props
                .external_memory_properties
                .external_memory_features
                .contains(external_features)
    }

    fn memory_type(&self, bits: u32) -> u32 {
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        (0..props.memory_type_count)
            .filter(|&i| bits & (1 << i) != 0)
            .min_by_key(|&i| {
                !props.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("no compatible memory type")
    }

    fn export_fd(&self, memory: vk::DeviceMemory) -> OwnedFd {
        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(DMA_BUF);
        let fd = unsafe { self.memory_fd.get_memory_fd(&info) }.expect("vkGetMemoryFdKHR");
        unsafe { OwnedFd::from_raw_fd(fd) }
    }

    /// Creates a `COPY_DST` buffer of `size` bytes with exportable memory.
    /// Returns `None` if the device cannot export buffer memory as a DMA-buf.
    pub fn create_exportable_buffer(
        &self,
        device: &wgpu::Device,
        size: u64,
    ) -> Option<ExportedBuffer> {
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .handle_type(DMA_BUF);
        let mut props = vk::ExternalBufferProperties::default();
        unsafe {
            self.instance
                .get_physical_device_external_buffer_properties(
                    self.physical_device,
                    &info,
                    &mut props,
                )
        };
        if !props
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        {
            return None;
        }

        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(DMA_BUF);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        let raw = unsafe { self.device.create_buffer(&info, None) }.expect("vkCreateBuffer");
        let requirements = unsafe { self.device.get_buffer_memory_requirements(raw) };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(DMA_BUF);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(self.memory_type(requirements.memory_type_bits))
            .push_next(&mut export);
        let memory = unsafe { self.device.allocate_memory(&info, None) }.expect("vkAllocateMemory");
        unsafe { self.device.bind_buffer_memory(raw, memory, 0) }.expect("vkBindBufferMemory");

        let buffer = unsafe {
            device.create_buffer_from_hal::<Vulkan>(
                hal_vk::Buffer::from_raw(raw),
                &wgpu::BufferDescriptor {
                    label: Some("exported DMA-buf"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        Some(ExportedBuffer { buffer, memory })
    }

    /// Exports a new file descriptor for the memory of `buffer`.
    pub fn buffer_fd(&self, buffer: &ExportedBuffer) -> OwnedFd {
        self.export_fd(buffer.memory)
    }

    pub fn free_buffer(&self, device: &wgpu::Device, buffer: ExportedBuffer) {
        drop(buffer.buffer);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // The VkBuffer may outlive this, but it is never used again.
        unsafe { self.device.free_memory(buffer.memory, None) };
    }

    /// Creates a 2D image with one of `modifiers` and exportable memory, and
    /// wraps it as a wgpu texture with `desc`. `format` must be the Vulkan
    /// equivalent of `desc.format`, and `usage` must include the Vulkan
    /// equivalent of `desc.usage`.
    pub fn create_exported_image(
        &self,
        hal_device: &hal_vk::Device,
        device: &wgpu::Device,
        desc: &wgpu::TextureDescriptor,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        modifiers: &[Modifier],
    ) -> ExportedImage {
        let modifier_list: Vec<u64> = modifiers.iter().map(|m| m.modifier).collect();
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(DMA_BUF);
        let mut list = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
            .drm_format_modifiers(&modifier_list);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: desc.size.width,
                height: desc.size.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external)
            .push_next(&mut list);
        let image = unsafe { self.device.create_image(&info, None) }.expect("vkCreateImage");

        let mut props = vk::ImageDrmFormatModifierPropertiesEXT::default();
        unsafe {
            self.drm_modifier
                .get_image_drm_format_modifier_properties(image, &mut props)
        }
        .expect("vkGetImageDrmFormatModifierPropertiesEXT");
        let modifier = *modifiers
            .iter()
            .find(|m| m.modifier == props.drm_format_modifier)
            .expect("driver chose a modifier that was not in the list");

        let layouts = MEMORY_PLANE_ASPECTS[..modifier.plane_count as usize]
            .iter()
            .map(|&aspect_mask| {
                let layout = unsafe {
                    self.device.get_image_subresource_layout(
                        image,
                        vk::ImageSubresource {
                            aspect_mask,
                            mip_level: 0,
                            array_layer: 0,
                        },
                    )
                };
                hal_vk::DmaBufPlaneLayout {
                    offset: layout.offset,
                    stride: layout.row_pitch,
                }
            })
            .collect();

        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(DMA_BUF);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(self.memory_type(requirements.memory_type_bits))
            .push_next(&mut export)
            .push_next(&mut dedicated);
        let memory = unsafe { self.device.allocate_memory(&info, None) }.expect("vkAllocateMemory");
        unsafe { self.device.bind_image_memory(image, memory, 0) }.expect("vkBindImageMemory");
        let fd = self.export_fd(memory);

        let hal_desc = super::hal_descriptor(desc);
        let texture = unsafe {
            let hal_texture = hal_device.texture_from_raw(
                image,
                &hal_desc,
                None,
                hal_vk::TextureMemory::DeviceMemory(vec![memory]),
            );
            device.create_texture_from_hal::<Vulkan>(
                hal_texture,
                desc,
                wgpu::TextureUses::UNINITIALIZED,
                false,
            )
        };

        ExportedImage {
            texture,
            fd,
            modifier,
            layouts,
        }
    }
}
