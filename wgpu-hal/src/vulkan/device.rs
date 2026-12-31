use alloc::{
    borrow::ToOwned as _, boxed::Box, collections::BTreeMap, ffi::CString, sync::Arc, vec::Vec,
};
use core::{
    ffi::CStr,
    mem::{self, MaybeUninit},
    num::NonZeroU32,
    ptr,
    time::Duration,
};

use arrayvec::ArrayVec;
use ash::{ext, vk};
use hashbrown::hash_map::Entry;
use scopeguard::{guard, ScopeGuard};
use wgpu_sync::{Mutex, RwLock};

use super::{conv, descriptor::DescriptorCounts, RawTlasInstance};
use crate::TlasInstance;

#[derive(Clone, Debug, thiserror::Error)]
pub enum ImportTextureError {
    #[error(transparent)]
    DeviceError(#[from] crate::DeviceError),
    #[error("Vulkan driver does not support {}", .0.to_string_lossy())]
    MissingExtension(&'static CStr),
    #[error(
        "Vulkan version {required} is required but this device supports only {available}.",
        required = super::VkVersion(*required),
        available = super::VkVersion(*available),
    )]
    UnsupportedVulkanVersion { available: u32, required: u32 },
    #[error(
        "No suitable memory type found. \
        Image types = {image_types:#x}, import types = {import_types:#x}, flags = {flags:?}."
    )]
    NoCompatibleMemoryType {
        image_types: u32,
        import_types: u32,
        flags: vk::MemoryPropertyFlags,
    },
    #[error("Expected {expected:?} planes, got {actual}.")]
    InvalidPlaneCount {
        expected: core::ops::RangeInclusive<usize>,
        actual: usize,
    },
    #[error("Plane {plane} references file descriptor {fd}, but only {count} file descriptors were provided.")]
    InvalidFileDescriptorIndex {
        plane: usize,
        fd: usize,
        count: usize,
    },
    #[error("File descriptor {0} was not used for any plane.")]
    UnusedFileDescriptor(usize),
    #[error("Dedicated allocation is not supported for multi-plane images.")]
    InvalidMultiPlaneDedicatedAllocation,
    #[error("Unable to determine DMA-buf size: {0:?}")]
    UnknownDmaBufSize(Option<i32>),
    #[error(
        "DMA-buf size of {dmabuf_size} is too small for {what}, which requires {vk_size}",
        what = match plane {
            Some(plane) => format!("memory plane {plane}"),
            None => "the image's allocation".to_owned(),
        }
    )]
    DmaBufTooSmall {
        plane: Option<u8>,
        dmabuf_size: u64,
        vk_size: u64,
    },
    #[error("Format {format:?} does not support DRM format modifier {modifier:#x}.")]
    UnsupportedDrmFormatModifier { format: vk::Format, modifier: u64 },
    #[error(
        "Format {format:?} with DRM format modifier {modifier:#x} does not support disjoint planes."
    )]
    UnsupportedDisjointPlanes { format: vk::Format, modifier: u64 },
    #[error(
        "Format {format:?} with DRM format modifier {modifier:#x} does not support importing an \
        image with usage {usage:?}, flags {flags:?}, extent {extent:?}, {mip_level_count} mip \
        levels, {array_layer_count} array layers, and sample count {sample_count}."
    )]
    UnsupportedDmaBufImage {
        format: vk::Format,
        modifier: u64,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
        extent: vk::Extent3D,
        mip_level_count: u32,
        array_layer_count: u32,
        sample_count: u32,
    },
}

#[cfg(unix)]
const MEMORY_PLANE_ASPECTS: [vk::ImageAspectFlags; 4] = [
    vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
    vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
    vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
    vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
];

impl super::DeviceShared {
    /// Set the name of `object` to `name`.
    ///
    /// If `name` contains an interior null byte, then the name set will be truncated to that byte.
    ///
    /// # Safety
    ///
    /// This method inherits the safety contract from [`vkSetDebugUtilsObjectName`]. In particular:
    ///
    /// - `object` must be a valid handle for one of the following:
    ///   - An instance-level object from the same instance as this device.
    ///   - A physical-device-level object that descends from the same physical device as this
    ///     device.
    ///   - A device-level object that descends from this device.
    /// - `object` must be externally synchronized—only the calling thread should access it during
    ///   this call.
    ///
    /// [`vkSetDebugUtilsObjectName`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkSetDebugUtilsObjectNameEXT.html
    pub(super) unsafe fn set_object_name(&self, object: impl vk::Handle, name: &str) {
        let Some(extension) = self.extension_fns.debug_utils.as_ref() else {
            return;
        };

        // Keep variables outside the if-else block to ensure they do not
        // go out of scope while we hold a pointer to them
        let mut buffer: [u8; 64] = [0u8; 64];
        let buffer_vec: Vec<u8>;

        // Append a null terminator to the string
        let name_bytes = if name.len() < buffer.len() {
            // Common case, string is very small. Allocate a copy on the stack.
            buffer[..name.len()].copy_from_slice(name.as_bytes());
            // Add null terminator
            buffer[name.len()] = 0;
            &buffer[..name.len() + 1]
        } else {
            // Less common case, the string is large.
            // This requires a heap allocation.
            buffer_vec = name
                .as_bytes()
                .iter()
                .cloned()
                .chain(core::iter::once(0))
                .collect();
            &buffer_vec
        };

        let name = CStr::from_bytes_until_nul(name_bytes).expect("We have added a null byte");

        let _result = unsafe {
            extension.set_debug_utils_object_name(
                &vk::DebugUtilsObjectNameInfoEXT::default()
                    .object_handle(object)
                    .object_name(name),
            )
        };
    }

    pub fn make_render_pass(
        &self,
        key: super::RenderPassKey,
    ) -> Result<vk::RenderPass, crate::DeviceError> {
        Ok(match self.render_passes.lock().entry(key) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let super::RenderPassKey {
                    ref colors,
                    ref depth_stencil,
                    sample_count,
                    multiview_mask,
                    depth_read_only,
                    stencil_read_only,
                } = *e.key();

                let mut vk_attachments = Vec::new();
                let mut color_refs = Vec::with_capacity(colors.len());
                let mut resolve_refs = Vec::with_capacity(color_refs.capacity());
                let mut ds_ref = None;
                let samples = vk::SampleCountFlags::from_raw(sample_count);
                let unused = vk::AttachmentReference {
                    attachment: vk::ATTACHMENT_UNUSED,
                    layout: vk::ImageLayout::UNDEFINED,
                };
                for cat in colors.iter() {
                    let (color_ref, resolve_ref) =
                        if let Some(super::ColorAttachmentKey { base, resolve }) = cat {
                            let super::AttachmentKey {
                                format,
                                layout,
                                ops,
                            } = *base;

                            let color_ref = vk::AttachmentReference {
                                attachment: vk_attachments.len() as u32,
                                layout,
                            };
                            vk_attachments.push({
                                let (load_op, store_op) = conv::map_attachment_ops(ops);
                                vk::AttachmentDescription::default()
                                    .format(format)
                                    .samples(samples)
                                    .load_op(load_op)
                                    .store_op(store_op)
                                    .initial_layout(layout)
                                    .final_layout(layout)
                            });
                            let resolve_ref = if let Some(rat) = resolve {
                                let super::AttachmentKey {
                                    format,
                                    layout,
                                    ops,
                                } = *rat;

                                let (load_op, store_op) = conv::map_attachment_ops(ops);
                                let vk_attachment = vk::AttachmentDescription::default()
                                    .format(format)
                                    .samples(vk::SampleCountFlags::TYPE_1)
                                    .load_op(load_op)
                                    .store_op(store_op)
                                    .initial_layout(layout)
                                    .final_layout(layout);
                                vk_attachments.push(vk_attachment);

                                vk::AttachmentReference {
                                    attachment: vk_attachments.len() as u32 - 1,
                                    layout,
                                }
                            } else {
                                unused
                            };

                            (color_ref, resolve_ref)
                        } else {
                            (unused, unused)
                        };

                    color_refs.push(color_ref);
                    resolve_refs.push(resolve_ref);
                }

                if let Some(ds) = depth_stencil {
                    let super::DepthStencilAttachmentKey {
                        ref base,
                        stencil_ops,
                    } = *ds;

                    let super::AttachmentKey {
                        format,
                        layout,
                        ops,
                    } = *base;

                    ds_ref = Some(vk::AttachmentReference {
                        attachment: vk_attachments.len() as u32,
                        layout,
                    });
                    let (load_op, mut store_op) = conv::map_attachment_ops(ops);
                    let (stencil_load_op, mut stencil_store_op) =
                        conv::map_attachment_ops(stencil_ops);

                    let store_op_for_read_only = if self.private_caps.store_op_none {
                        vk::AttachmentStoreOp::NONE
                    } else {
                        vk::AttachmentStoreOp::STORE
                    };
                    if depth_read_only {
                        store_op = store_op_for_read_only;
                    }
                    if stencil_read_only {
                        stencil_store_op = store_op_for_read_only;
                    }

                    let vk_attachment = vk::AttachmentDescription::default()
                        .format(format)
                        .samples(samples)
                        .load_op(load_op)
                        .store_op(store_op)
                        .stencil_load_op(stencil_load_op)
                        .stencil_store_op(stencil_store_op)
                        .initial_layout(layout)
                        .final_layout(layout);
                    vk_attachments.push(vk_attachment);
                }

                let vk_subpasses = [{
                    let mut vk_subpass = vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&color_refs)
                        .resolve_attachments(&resolve_refs);

                    if self
                        .workarounds
                        .contains(super::Workarounds::EMPTY_RESOLVE_ATTACHMENT_LISTS)
                        && resolve_refs.is_empty()
                    {
                        vk_subpass.p_resolve_attachments = ptr::null();
                    }

                    if let Some(ref reference) = ds_ref {
                        vk_subpass = vk_subpass.depth_stencil_attachment(reference)
                    }
                    vk_subpass
                }];

                let mut vk_info = vk::RenderPassCreateInfo::default()
                    .attachments(&vk_attachments)
                    .subpasses(&vk_subpasses);

                let mut multiview_info;
                let mask;
                if let Some(multiview_mask) = multiview_mask {
                    mask = [multiview_mask.get()];

                    // On Vulkan 1.1 or later, this is an alias for core functionality
                    multiview_info = vk::RenderPassMultiviewCreateInfoKHR::default()
                        .view_masks(&mask)
                        .correlation_masks(&mask);
                    vk_info = vk_info.push_next(&mut multiview_info);
                }

                let raw = unsafe {
                    self.raw
                        .create_render_pass(&vk_info, None)
                        .map_err(super::map_host_device_oom_err)?
                };

                *e.insert(raw)
            }
        })
    }

    fn make_memory_ranges<'a, I: 'a + Iterator<Item = crate::MemoryRange>>(
        &self,
        buffer: &'a super::Buffer,
        ranges: I,
    ) -> Option<impl 'a + Iterator<Item = vk::MappedMemoryRange<'a>>> {
        let super::BufferOwnership::Managed(ref allocation) = buffer.ownership else {
            return None;
        };
        let allocation = allocation.lock();
        let mask = self.private_caps.non_coherent_map_mask;
        Some(ranges.map(move |range| {
            vk::MappedMemoryRange::default()
                .memory(allocation.memory())
                .offset((allocation.offset() + range.start) & !mask)
                .size((range.end - range.start + mask) & !mask)
        }))
    }
}

struct CompiledStage {
    create_info: vk::PipelineShaderStageCreateInfo<'static>,
    _entry_point: CString,
    temp_raw_module: Option<vk::ShaderModule>,
}

struct MemoryProperties {
    base: vk::PhysicalDeviceMemoryProperties,
    heap_budget: ArrayVec<vk::DeviceSize, { vk::MAX_MEMORY_HEAPS }>,
    heap_usage: ArrayVec<vk::DeviceSize, { vk::MAX_MEMORY_HEAPS }>,
}

impl MemoryProperties {
    fn types(&self) -> &[vk::MemoryType] {
        let count = self.base.memory_type_count as usize;
        &self.base.memory_types[0..count]
    }

    fn heaps(&self) -> &[vk::MemoryHeap] {
        let count = self.base.memory_heap_count as usize;
        &self.base.memory_heaps[0..count]
    }

    fn heap_budget(&self) -> &[vk::DeviceSize] {
        let count = self.base.memory_heap_count as usize;
        &self.heap_budget[0..count]
    }

    fn heap_usage(&self) -> &[vk::DeviceSize] {
        let count = self.base.memory_heap_count as usize;
        &self.heap_usage[0..count]
    }
}

/// Query the size of a DMA-buf using `lseek`.
///
/// This is a helper for the DMA-buf importers (`texture_from_dmabuf_*`).
///
/// In principle, GetImageMemoryRequirements could give us this size, but the
/// driver-reported values for multi-planar formats are dubious.
#[cfg(unix)]
fn dmabuf_size(fd: &std::os::fd::OwnedFd) -> Result<u64, ImportTextureError> {
    let raw_fd = std::os::fd::AsRawFd::as_raw_fd(fd);
    let size = unsafe { libc::lseek(raw_fd, 0, libc::SEEK_END) };
    if size < 0 {
        return Err(ImportTextureError::UnknownDmaBufSize(
            std::io::Error::last_os_error().raw_os_error(),
        ));
    }
    unsafe { libc::lseek(raw_fd, 0, libc::SEEK_SET) };
    Ok(size as u64)
}

impl super::Device {
    /// # Safety
    ///
    /// - `vk_image` must be created respecting `desc`
    /// - If `drop_callback` is [`None`], wgpu-hal will take ownership of `vk_image`. If
    ///   `drop_callback` is [`Some`], `vk_image` must be valid until the callback is called.
    /// - If the `ImageCreateFlags` does not contain `MUTABLE_FORMAT`, the `view_formats` of `desc` must be empty.
    /// - If `memory` is not [`super::TextureMemory::External`], wgpu-hal will take ownership of the
    ///   memory (which is presumed to back `vk_image`). Otherwise, the memory must remain valid until
    ///   `drop_callback` is called.
    pub unsafe fn texture_from_raw(
        &self,
        vk_image: vk::Image,
        desc: &crate::TextureDescriptor,
        drop_callback: Option<crate::DropCallback>,
        memory: super::TextureMemory,
    ) -> super::Texture {
        let identity = self.shared.texture_identity_factory.next();
        let drop_guard = crate::DropGuard::from_option(drop_callback);

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(vk_image, label) };
        }

        super::Texture {
            raw: vk_image,
            drop_guard,
            memory,
            format: desc.format,
            copy_size: desc.copy_extent(),
            identity,
            present_transition: super::PresentTransition::PresentSrc,
        }
    }

    /// Find a compatible memory type for an image.
    ///
    /// `type_bits_req` is the bitmask of memory types that are compatible with the image,
    /// as returned by [`vkGetImageMemoryRequirements`].
    ///
    /// [`vkGetImageMemoryRequirements`]: https://docs.vulkan.org/refpages/latest/refpages/source/vkGetImageMemoryRequirements.html
    fn find_memory_type_index(
        &self,
        type_bits_req: u32,
        flags_req: vk::MemoryPropertyFlags,
    ) -> Option<usize> {
        // We delegate to `find_memory_type_index_for_import`, but:
        // - We set `import_type_bits_req` to `!0`, since we're not doing an import and
        //   there aren't any import-related memory type requirements.
        // - We return an `Option` instead of `Result<usize, ImportTextureError>` since
        //   `ImportTextureError` would be confusing here and our caller(s) don't need
        //   error information.
        self.find_memory_type_index_for_import(type_bits_req, !0, flags_req)
            .ok()
    }

    /// Find a compatible memory type for an imported image.
    ///
    /// `image_type_bits_req` is the bitmask of memory types that are compatible with the image,
    /// as returned by [`vkGetImageMemoryRequirements`].
    ///
    /// `import_type_bits_req` is the bitmask of memory types that are compatible with the imported memory,
    /// as returned by [`vkGetMemoryFdPropertiesKHR`] or [`vkGetMemoryWin32HandlePropertiesKHR`].
    ///
    /// [`vkGetImageMemoryRequirements`]: https://docs.vulkan.org/refpages/latest/refpages/source/vkGetImageMemoryRequirements.html
    /// [`vkGetMemoryFdPropertiesKHR`]: https://docs.vulkan.org/refpages/latest/refpages/source/vkGetMemoryFdPropertiesKHR.html
    /// [`vkGetMemoryWin32HandlePropertiesKHR`]: https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryWin32HandlePropertiesKHR.html
    fn find_memory_type_index_for_import(
        &self,
        image_type_bits_req: u32,
        import_type_bits_req: u32,
        flags_req: vk::MemoryPropertyFlags,
    ) -> Result<usize, ImportTextureError> {
        let combined_type_bits_req = image_type_bits_req & import_type_bits_req;

        let mem_properties = unsafe {
            self.shared
                .instance
                .raw
                .get_physical_device_memory_properties(self.shared.physical_device)
        };

        // https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceMemoryProperties.html
        for (i, mem_ty) in mem_properties.memory_types_as_slice().iter().enumerate() {
            let types_bits = 1 << i;
            let is_required_memory_type = combined_type_bits_req & types_bits != 0;
            let has_required_properties = mem_ty.property_flags & flags_req == flags_req;
            if is_required_memory_type && has_required_properties {
                return Ok(i);
            }
        }

        Err(ImportTextureError::NoCompatibleMemoryType {
            image_types: image_type_bits_req,
            import_types: import_type_bits_req,
            flags: flags_req,
        })
    }

    /// Create a [`vk::Image`].
    ///
    /// Create a [`vk::Image`] and query its memory requirements, but do not allocate or bind memory.
    ///
    /// If `desc.usage` contains [`wgt::TextureUses::TRANSIENT`], attempts to adjust the
    /// memory requirements to include [`vk::MemoryPropertyFlags::LAZILY_ALLOCATED`].
    ///
    /// This helper is used by `create_texture` and `texture_from_d3d11_shared_handle`.
    fn create_image_without_memory(
        &self,
        desc: &crate::TextureDescriptor,
        external_memory_image_create_info: Option<&mut vk::ExternalMemoryImageCreateInfo>,
    ) -> Result<ImageWithoutMemory, crate::DeviceError> {
        let raw = self.create_vk_image(
            desc,
            vk::ImageTiling::OPTIMAL,
            vk::ImageCreateFlags::empty(),
            external_memory_image_create_info,
            None,
        )?;
        let mut req = unsafe { self.shared.raw.get_image_memory_requirements(raw) };

        if desc.usage.contains(wgt::TextureUses::TRANSIENT) {
            let mem_type_index = self.find_memory_type_index(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
            );
            if let Some(mem_type_index) = mem_type_index {
                req.memory_type_bits = 1 << mem_type_index;
            }
        }

        Ok(ImageWithoutMemory {
            raw,
            requirements: req,
        })
    }

    /// Compute the parameters for creating a [`vk::Image`] within [`Self::create_vk_image`].
    ///
    /// # Panics
    ///
    /// If `extra_flags` contains flags other than [`vk::ImageCreateFlags::ALIAS`] and
    /// [`vk::ImageCreateFlags::DISJOINT`].
    fn vk_image_params(
        &self,
        desc: &crate::TextureDescriptor,
        tiling: vk::ImageTiling,
        extra_flags: vk::ImageCreateFlags,
        external_memory: bool,
    ) -> VkImageParams {
        assert!(
            (extra_flags & !(vk::ImageCreateFlags::ALIAS | vk::ImageCreateFlags::DISJOINT))
                .is_empty()
        );

        let mut raw_flags = extra_flags;
        if desc.dimension == wgt::TextureDimension::D3
            && desc.usage.contains(wgt::TextureUses::COLOR_TARGET)
        {
            raw_flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        if desc.is_cube_compatible() {
            raw_flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }

        let original_format = self.shared.private_caps.map_texture_format(desc.format);
        let mut vk_view_formats = vec![];
        if !desc.view_formats.is_empty() {
            raw_flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;

            if self.shared.private_caps.image_format_list {
                vk_view_formats = desc
                    .view_formats
                    .iter()
                    .map(|f| self.shared.private_caps.map_texture_format(*f))
                    .collect();
                vk_view_formats.push(original_format)
            }
        }
        if desc.format.is_multi_planar_format() {
            raw_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;

            // DRM format modifier tiling requires a format list with MUTABLE_FORMAT.
            if tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT && vk_view_formats.is_empty() {
                vk_view_formats = [
                    wgt::TextureAspect::Plane0,
                    wgt::TextureAspect::Plane1,
                    wgt::TextureAspect::Plane2,
                ]
                .into_iter()
                .filter_map(|aspect| desc.format.aspect_specific_format(aspect))
                .map(|format| self.shared.private_caps.map_texture_format(format))
                .collect();
                vk_view_formats.push(original_format);
            }
        }

        let mut usage = conv::map_texture_usage(desc.usage);
        // wgpu allows views of textures that are only ever copied to or from, but Vulkan
        // requires a viewable image to carry at least one of `VIEWABLE_IMAGE_USAGES`. Add a
        // usage the format supports so that such views stay valid. Images backed by external
        // memory are left alone: their usage has to match the resource being imported.
        if !usage.intersects(conv::VIEWABLE_IMAGE_USAGES)
            && !external_memory
            && super::adapter::supports_format(
                &self.shared.instance.raw,
                self.shared.physical_device,
                original_format,
                tiling,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
            )
        {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }

        VkImageParams {
            flags: raw_flags,
            format: original_format,
            usage,
            view_formats: vk_view_formats,
        }
    }

    /// Create a [`vk::Image`].
    ///
    /// This is the lowest-level image creation helper, used by various other image creation
    /// paths. It does not allocate or bind memory.
    ///
    /// # Panics
    ///
    /// If `extra_flags` contains flags other than [`vk::ImageCreateFlags::ALIAS`] and
    /// [`vk::ImageCreateFlags::DISJOINT`].
    fn create_vk_image(
        &self,
        desc: &crate::TextureDescriptor,
        tiling: vk::ImageTiling,
        extra_flags: vk::ImageCreateFlags,
        external_memory_image_create_info: Option<&mut vk::ExternalMemoryImageCreateInfo>,
        drm_modifier_info: Option<&mut vk::ImageDrmFormatModifierExplicitCreateInfoEXT>,
    ) -> Result<vk::Image, crate::DeviceError> {
        assert!(
            (extra_flags & !(vk::ImageCreateFlags::ALIAS | vk::ImageCreateFlags::DISJOINT))
                .is_empty()
        );

        let copy_size = desc.copy_extent();
        let params = self.vk_image_params(
            desc,
            tiling,
            extra_flags,
            external_memory_image_create_info.is_some(),
        );

        let mut vk_info = vk::ImageCreateInfo::default()
            .flags(params.flags)
            .image_type(conv::map_texture_dimension(desc.dimension))
            .format(params.format)
            .extent(conv::map_copy_extent(&copy_size))
            .mip_levels(desc.mip_level_count)
            .array_layers(desc.array_layer_count())
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
            .tiling(tiling)
            .usage(params.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let mut format_list_info = vk::ImageFormatListCreateInfo::default();
        if !params.view_formats.is_empty() {
            format_list_info = format_list_info.view_formats(&params.view_formats);
            vk_info = vk_info.push_next(&mut format_list_info);
        }

        if let Some(ext_info) = external_memory_image_create_info {
            vk_info = vk_info.push_next(ext_info);
        }

        if let Some(drm_info) = drm_modifier_info {
            vk_info = vk_info.push_next(drm_info);
        }

        let raw = unsafe { self.shared.raw.create_image(&vk_info, None) }.map_err(map_err)?;
        fn map_err(err: vk::Result) -> crate::DeviceError {
            // We don't use VK_EXT_image_compression_control
            // VK_ERROR_COMPRESSION_EXHAUSTED_EXT
            super::map_host_device_oom_and_ioca_err(err)
        }
        Ok(raw)
    }

    /// Create a [`super::Texture`] backed by a D3D11 texture or D3D12 resource shared via an NT
    /// handle.
    ///
    /// `handle_type` selects how `handle` is interpreted: `D3D11_TEXTURE` for an `ID3D11Texture2D`
    /// shared handle, or `D3D12_RESOURCE` for an `ID3D12Resource` shared handle.
    ///
    /// # Safety
    ///
    /// - The texture must be imported on the same physical device that owns the shared resource.
    /// - `handle` must be a valid shared NT handle whose resource matches `desc` and `handle_type`.
    #[cfg(windows)]
    pub unsafe fn texture_from_shared_handle(
        &self,
        handle: windows::Win32::Foundation::HANDLE,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
        desc: &crate::TextureDescriptor,
    ) -> Result<super::Texture, ImportTextureError> {
        let ext = self
            .shared
            .extension_fns
            .external_memory_win32
            .as_ref()
            .ok_or(ImportTextureError::MissingExtension(
                ash::khr::external_memory_win32::NAME,
            ))?;

        // A handle from outside Vulkan can only be imported as one of the memory types that
        // `vkGetMemoryWin32HandlePropertiesKHR` reports. That call does not accept opaque handles.
        let mut handle_memory_type_bits = u32::MAX;
        if !handle_type.intersects(
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32
                | vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT,
        ) {
            let mut properties = vk::MemoryWin32HandlePropertiesKHR::default();
            unsafe {
                ext.get_memory_win32_handle_properties(handle_type, handle.0 as _, &mut properties)
            }
            .map_err(super::map_host_oom_err)?;
            handle_memory_type_bits = properties.memory_type_bits;
        }

        let mut external_memory_image_info =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(handle_type);

        let image =
            self.create_image_without_memory(desc, Some(&mut external_memory_image_info))?;
        let raw_image = guard(image.raw, |raw| unsafe {
            self.shared.raw.destroy_image(raw, None)
        });

        // Some external memory types require dedicated allocation
        // https://docs.vulkan.org/guide/latest/extensions/external.html#_importing_memory
        let mut dedicated_allocate_info =
            vk::MemoryDedicatedAllocateInfo::default().image(image.raw);

        let mut import_memory_info = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(handle_type)
            .handle(handle.0 as _);
        // TODO: We should use `push_next` instead, but currently ash does not provide this method for the `ImportMemoryWin32HandleInfoKHR` type.
        #[allow(clippy::unnecessary_mut_passed)]
        {
            import_memory_info.p_next = <*const _>::cast(&mut dedicated_allocate_info);
        }

        let flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let mem_type_index = self.find_memory_type_index_for_import(
            image.requirements.memory_type_bits,
            handle_memory_type_bits,
            flags,
        )?;

        let memory_allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(image.requirements.size)
            .memory_type_index(mem_type_index as _)
            .push_next(&mut import_memory_info);
        let memory = unsafe { self.shared.raw.allocate_memory(&memory_allocate_info, None) }
            .map_err(super::map_host_device_oom_err)?;
        let memory = guard(memory, |memory| unsafe {
            self.shared.raw.free_memory(memory, None)
        });

        unsafe { self.shared.raw.bind_image_memory(*raw_image, *memory, 0) }
            .map_err(super::map_host_device_oom_err)?;

        let memory = ScopeGuard::into_inner(memory);
        let raw_image = ScopeGuard::into_inner(raw_image);
        Ok(unsafe {
            self.texture_from_raw(
                raw_image,
                desc,
                None,
                super::TextureMemory::DeviceMemory(vec![memory]),
            )
        })
    }

    /// Import a DMA-buf as a texture.
    ///
    /// This function only supports single-plane textures. For multi-planar
    /// textures, use [`texture_from_dmabuf_fds`].
    ///
    /// # Safety
    ///
    /// - `fd` must be a valid DMA-buf file descriptor. On success, Vulkan
    ///   takes ownership of the file descriptor. On failure, the file
    ///   descriptor is closed.
    /// - `desc`, `drm_modifier`, `stride`, and `offset` must match the DMA-buf.
    ///
    /// [`texture_from_dmabuf_fds`]: `Self::texture_from_dmabuf_fds`
    #[cfg(unix)]
    pub unsafe fn texture_from_dmabuf_fd(
        &self,
        fd: std::os::unix::io::OwnedFd,
        desc: &crate::TextureDescriptor,
        drm_modifier: u64,
        stride: u64,
        offset: u64,
    ) -> Result<super::Texture, ImportTextureError> {
        let planes = vec![super::DmaBufPlane {
            fd_index: 0,
            layout: super::DmaBufPlaneLayout { offset, stride },
        }];
        unsafe { self.texture_from_dmabuf_fds(vec![fd], &planes, desc, drm_modifier) }
    }

    /// Import a texture whose memory planes are in one or more DMA-buf objects.
    ///
    /// Texture formats with a single image plane may still have multiple memory
    /// planes, to support things like auxiliary compression metadata.
    ///
    /// Each entry of `planes` describes one memory plane and uses an index
    /// into `fds` to identify the DMA-buf containing that plane. Multiple
    /// planes can be located in the same DMA-buf. When there are multiple
    /// DMA-bufs, the import uses `VK_IMAGE_CREATE_DISJOINT_BIT`.
    ///
    /// `fds` is not checked for duplicates. Having multiple entries in `fds`
    /// that refer to the same underlying DMA-buf is not forbidden, but is
    /// discouraged. Duplicates may result in unnecessarily using disjoint
    /// imports, which are less widely supported. Duplication could also have
    /// performance implications or increase exposure to driver bugs.
    ///
    /// This function implements all supported DMA-buf imports.
    /// [`Self::texture_from_dmabuf_fd`] is a wrapper around it, kept for
    /// backwards compatibility.
    ///
    /// # Safety
    ///
    /// - Each entry of `fds` must be a valid DMA-buf file descriptor. On
    ///   success, Vulkan takes ownership of the file descriptors. On failure,
    ///   they are closed.
    /// - `desc`, `drm_modifier`, and the plane layouts must match the DMA-bufs,
    ///   and `planes` must be in memory plane order.
    #[cfg(unix)]
    pub unsafe fn texture_from_dmabuf_fds(
        &self,
        mut fds: Vec<std::os::unix::io::OwnedFd>,
        planes: &[super::DmaBufPlane],
        desc: &crate::TextureDescriptor,
        drm_modifier: u64,
    ) -> Result<super::Texture, ImportTextureError> {
        if planes.is_empty() || planes.len() > MEMORY_PLANE_ASPECTS.len() {
            return Err(ImportTextureError::InvalidPlaneCount {
                expected: 1..=MEMORY_PLANE_ASPECTS.len(),
                actual: planes.len(),
            });
        }
        if let Some((plane_index, fd_index)) =
            planes.iter().enumerate().find_map(|(index, plane)| {
                (plane.fd_index >= fds.len()).then_some((index, plane.fd_index))
            })
        {
            return Err(ImportTextureError::InvalidFileDescriptorIndex {
                plane: plane_index,
                fd: fd_index,
                count: fds.len(),
            });
        }
        if let Some(fd_index) =
            (0..fds.len()).find(|&fd_index| !planes.iter().any(|plane| plane.fd_index == fd_index))
        {
            return Err(ImportTextureError::UnusedFileDescriptor(fd_index));
        }

        let external_memory_fd_fn = self
            .shared
            .extension_fns
            .external_memory_fd
            .as_ref()
            .ok_or(ImportTextureError::MissingExtension(
                ash::khr::external_memory_fd::NAME,
            ))?;

        let disjoint = fds.len() > 1;

        // Setting ALIAS_BIT here should be redundant:
        //
        // > If the pNext chain includes a `VkExternalMemoryImageCreateInfo` [...] structure
        // > whose `handleTypes` member is not 0, it is as if `VK_IMAGE_CREATE_ALIAS_BIT` is set.
        //
        // <https://docs.vulkan.org/refpages/latest/refpages/source/VkImageCreateFlagBits.html#:~:text=If%20the%20pNext%20chain%20includes>:
        let mut flags = vk::ImageCreateFlags::ALIAS;
        if disjoint {
            flags |= vk::ImageCreateFlags::DISJOINT;
        }

        // If doing this on every import is found to have a noticeable performance impact,
        // this could be split out to a separate function that must be called separately.
        // (Although that would be a non-obvious breaking change.)
        self.check_dmabuf_import_support(desc, flags, drm_modifier, planes.len())?;

        let mut external_memory_image_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);

        let vk_plane_layouts: Vec<_> = planes
            .iter()
            .map(|plane| vk::SubresourceLayout {
                offset: plane.layout.offset,
                row_pitch: plane.layout.stride,
                size: 0,
                array_pitch: 0,
                depth_pitch: 0,
            })
            .collect();

        let mut drm_modifier_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(drm_modifier)
            .plane_layouts(&vk_plane_layouts);

        let raw = self.create_vk_image(
            desc,
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
            flags,
            Some(&mut external_memory_image_info),
            Some(&mut drm_modifier_info),
        )?;

        let result = if disjoint {
            self.import_disjoint_dmabuf_memory(
                external_memory_fd_fn,
                fds,
                planes,
                raw,
                &MEMORY_PLANE_ASPECTS[..planes.len()],
            )
        } else {
            self.import_dmabuf_memory(external_memory_fd_fn, fds.pop().unwrap(), raw)
                .map(|memory| vec![memory])
        };

        match result {
            Ok(memories) => Ok(unsafe {
                self.texture_from_raw(
                    raw,
                    desc,
                    None,
                    super::TextureMemory::DeviceMemory(memories),
                )
            }),
            Err(e) => {
                // Clean up the VkImage on failure.
                unsafe { self.shared.raw.destroy_image(raw, None) };
                Err(e)
            }
        }
    }

    /// Query the device's DMA-buf import support.
    ///
    /// Check whether a DMA-buf with `drm_modifier` and `plane_count` memory
    /// planes can be imported by [`Self::texture_from_dmabuf_fd`] or
    /// [`Self::texture_from_dmabuf_fds`] with [`crate::TextureDescriptor`] `desc`.
    ///
    /// Checks compatibility with [`vk::ImageCreateFlags::DISJOINT`] if it is
    /// specified in `extra_flags`.
    ///
    /// # Panics
    ///
    /// If `extra_flags` contains flags other than [`vk::ImageCreateFlags::ALIAS`] and
    /// [`vk::ImageCreateFlags::DISJOINT`].
    #[cfg(unix)]
    fn check_dmabuf_import_support(
        &self,
        desc: &crate::TextureDescriptor,
        extra_flags: vk::ImageCreateFlags,
        drm_modifier: u64,
        plane_count: usize,
    ) -> Result<(), ImportTextureError> {
        if let Err(err) = self.shared.private_caps.dmabuf_import.as_ref() {
            return Err(err.clone());
        }

        // This API is part of Vulkan 1.1, but our convention is to call it via the
        // extension. In the unlikely event of a 1.1+ device that doesn't expose the
        // extension, panic rather than returning an error, since an error implies the
        // caller has done something wrong or support is not present. See
        // <https://github.com/gfx-rs/wgpu/issues/11465#issuecomment-7783381728>.
        let properties2_fn = self
            .shared
            .instance
            .get_physical_device_properties
            .as_ref()
            .expect("Vulkan 1.1+ device should support VK_KHR_get_physical_device_properties2");

        let physical_device = self.shared.physical_device;
        let tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
        let params = self.vk_image_params(desc, tiling, extra_flags, true);

        let modifier_count = {
            let mut modifier_list = vk::DrmFormatModifierPropertiesListEXT::default();
            let mut format_properties =
                vk::FormatProperties2::default().push_next(&mut modifier_list);
            unsafe {
                properties2_fn.get_physical_device_format_properties2(
                    physical_device,
                    params.format,
                    &mut format_properties,
                )
            };
            modifier_list.drm_format_modifier_count as usize
        };
        let mut modifiers = vec![vk::DrmFormatModifierPropertiesEXT::default(); modifier_count];
        let mut modifier_list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut modifiers);
        let mut format_properties = vk::FormatProperties2::default().push_next(&mut modifier_list);
        unsafe {
            properties2_fn.get_physical_device_format_properties2(
                physical_device,
                params.format,
                &mut format_properties,
            )
        };
        let written = modifier_list.drm_format_modifier_count as usize;
        let modifier_properties = modifiers[..written.min(modifier_count)]
            .iter()
            .find(|properties| properties.drm_format_modifier == drm_modifier)
            .ok_or(ImportTextureError::UnsupportedDrmFormatModifier {
                format: params.format,
                modifier: drm_modifier,
            })?;

        let modifier_plane_count = modifier_properties.drm_format_modifier_plane_count as usize;
        if modifier_plane_count != plane_count {
            return Err(ImportTextureError::InvalidPlaneCount {
                expected: modifier_plane_count..=modifier_plane_count,
                actual: plane_count,
            });
        }

        if extra_flags.contains(vk::ImageCreateFlags::DISJOINT)
            && !modifier_properties
                .drm_format_modifier_tiling_features
                .contains(vk::FormatFeatureFlags::DISJOINT)
        {
            return Err(ImportTextureError::UnsupportedDisjointPlanes {
                format: params.format,
                modifier: drm_modifier,
            });
        }

        let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(drm_modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut external_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut format_list_info =
            vk::ImageFormatListCreateInfo::default().view_formats(&params.view_formats);
        let mut image_format_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(params.format)
            .ty(conv::map_texture_dimension(desc.dimension))
            .tiling(tiling)
            .usage(params.usage)
            .flags(params.flags)
            .push_next(&mut modifier_info)
            .push_next(&mut external_info);
        if !params.view_formats.is_empty() {
            image_format_info = image_format_info.push_next(&mut format_list_info);
        }
        let mut external_properties = vk::ExternalImageFormatProperties::default();
        let mut image_format_properties =
            vk::ImageFormatProperties2::default().push_next(&mut external_properties);
        let result = unsafe {
            properties2_fn.get_physical_device_image_format_properties2(
                physical_device,
                &image_format_info,
                &mut image_format_properties,
            )
        };
        let extent = conv::map_copy_extent(&desc.copy_extent());
        let supported = match result {
            Ok(()) => {
                let limits = image_format_properties.image_format_properties;
                extent.width <= limits.max_extent.width
                    && extent.height <= limits.max_extent.height
                    && extent.depth <= limits.max_extent.depth
                    && desc.mip_level_count <= limits.max_mip_levels
                    && desc.array_layer_count() <= limits.max_array_layers
                    && limits
                        .sample_counts
                        .contains(vk::SampleCountFlags::from_raw(desc.sample_count))
                    && external_properties
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                    && !(extra_flags.contains(vk::ImageCreateFlags::DISJOINT)
                        && external_properties
                            .external_memory_properties
                            .external_memory_features
                            .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY))
            }
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => false,
            Err(err) => return Err(super::map_host_device_oom_err(err).into()),
        };
        if !supported {
            return Err(ImportTextureError::UnsupportedDmaBufImage {
                format: params.format,
                modifier: drm_modifier,
                usage: params.usage,
                flags: params.flags,
                extent,
                mip_level_count: desc.mip_level_count,
                array_layer_count: desc.array_layer_count(),
                sample_count: desc.sample_count,
            });
        }

        Ok(())
    }

    /// Import each DMA-buf object and bind it to its planes of the disjoint
    /// image. `plane_aspects` has the aspect of each entry of `planes`.
    /// Returns the imported memory in the order of `fds`.
    ///
    /// On failure, any imported memory is freed and file descriptors that have
    /// not been consumed by Vulkan are closed. The image is in an indeterminate
    /// state, and must be destroyed by the caller.
    #[cfg(unix)]
    fn import_disjoint_dmabuf_memory(
        &self,
        external_memory_fd_fn: &ash::khr::external_memory_fd::Device,
        fds: Vec<std::os::unix::io::OwnedFd>,
        planes: &[super::DmaBufPlane],
        image: vk::Image,
        plane_aspects: &[vk::ImageAspectFlags],
    ) -> Result<Vec<vk::DeviceMemory>, ImportTextureError> {
        let mut memories = guard(Vec::with_capacity(fds.len()), |memories| {
            for memory in memories {
                unsafe { self.shared.raw.free_memory(memory, None) };
            }
        });

        for (fd_index, fd) in fds.into_iter().enumerate() {
            let planes_aspects = planes
                .iter()
                .zip(plane_aspects)
                .filter(|(plane, _)| plane.fd_index == fd_index);

            let mut memory_type_bits = !0;
            let dmabuf_size = dmabuf_size(&fd)?;
            for (plane, &aspect) in planes_aspects {
                let mut plane_info =
                    vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(aspect);
                let info = vk::ImageMemoryRequirementsInfo2::default()
                    .image(image)
                    .push_next(&mut plane_info);
                let mut dedicated = vk::MemoryDedicatedRequirements::default();
                let mut req = vk::MemoryRequirements2::default().push_next(&mut dedicated);
                unsafe {
                    self.shared
                        .raw
                        .get_image_memory_requirements2(&info, &mut req)
                };
                let req = req.memory_requirements;
                if dedicated.requires_dedicated_allocation != 0 {
                    return Err(ImportTextureError::InvalidMultiPlaneDedicatedAllocation);
                }
                // Driver-reported sizes here may be unreliable. See
                // <https://github.com/gfx-rs/wgpu/pull/10629#discussion_r4980459262>.
                // Note that even though we call `get_image_memory_requirements` per
                // plane, it is supposed to be reporting the overall DMA-buf size,
                // not the plane size.
                if req.size > dmabuf_size {
                    log::warn!(
                        "{} (could be incorrect value from driver)",
                        ImportTextureError::DmaBufTooSmall {
                            plane: None,
                            dmabuf_size,
                            vk_size: req.size,
                        },
                    );
                }

                let layout = unsafe {
                    self.shared.raw.get_image_subresource_layout(
                        image,
                        vk::ImageSubresource {
                            aspect_mask: aspect,
                            mip_level: 0,
                            array_layer: 0,
                        },
                    )
                };
                if plane.layout.offset != layout.offset {
                    log::warn!(
                        "DMA-buf plane offset {} does not match Vulkan-reported offset {} \
                        (could be incorrect value from driver)",
                        plane.layout.offset,
                        layout.offset,
                    );
                }
                // Use the caller-supplied offset, not the GetImageMemoryRequirements
                // offset, because the latter may be unreliable.
                if plane.layout.offset + layout.size > dmabuf_size {
                    let memory_plane = MEMORY_PLANE_ASPECTS
                        .iter()
                        .position(|a| a == &aspect)
                        .unwrap_or(0xff) as u8;
                    return Err(ImportTextureError::DmaBufTooSmall {
                        plane: Some(memory_plane),
                        dmabuf_size,
                        vk_size: layout.offset + layout.size,
                    });
                }

                memory_type_bits &= req.memory_type_bits;
            }

            let memory = self.import_dmabuf_fd(
                external_memory_fd_fn,
                fd,
                memory_type_bits,
                dmabuf_size,
                None,
            )?;

            memories.push(memory);
        }

        let mut plane_infos: Vec<_> = plane_aspects
            .iter()
            .map(|&aspect| vk::BindImagePlaneMemoryInfo::default().plane_aspect(aspect))
            .collect();
        let bind_infos: Vec<_> = planes
            .iter()
            .zip(plane_infos.iter_mut())
            .map(|(plane, plane_info)| {
                vk::BindImageMemoryInfo::default()
                    .image(image)
                    .memory(memories[plane.fd_index])
                    .memory_offset(0)
                    .push_next(plane_info)
            })
            .collect();

        unsafe { self.shared.raw.bind_image_memory2(&bind_infos) }
            .map_err(super::map_host_device_oom_err)?;

        Ok(ScopeGuard::into_inner(memories))
    }

    /// Import DMA-buf memory and bind it to the image.
    ///
    /// On failure, the fd is closed (if not yet consumed by Vulkan). The image is in an
    /// indeterminate state, and must be destroyed by the caller.
    #[cfg(unix)]
    fn import_dmabuf_memory(
        &self,
        external_memory_fd_fn: &ash::khr::external_memory_fd::Device,
        fd: std::os::unix::io::OwnedFd,
        image: vk::Image,
    ) -> Result<vk::DeviceMemory, ImportTextureError> {
        let requirements = unsafe { self.shared.raw.get_image_memory_requirements(image) };

        // Unlike the multi-planar case we do expect `requirements.size` to be accurate here.
        // This check was not present prior to multi-planar import support.
        let dmabuf_size = dmabuf_size(&fd)?;
        if requirements.size > dmabuf_size {
            return Err(ImportTextureError::DmaBufTooSmall {
                plane: None,
                dmabuf_size,
                vk_size: requirements.size,
            });
        }

        let memory = self.import_dmabuf_fd(
            external_memory_fd_fn,
            fd,
            requirements.memory_type_bits,
            requirements.size,
            Some(image),
        )?;

        unsafe { self.shared.raw.bind_image_memory(image, memory, 0) }.map_err(|e| {
            unsafe { self.shared.raw.free_memory(memory, None) };
            super::map_host_device_oom_err(e)
        })?;

        Ok(memory)
    }

    /// Import a DMA-buf as device memory. If `dedicated_image` is provided,
    /// the memory is allocated as a dedicated allocation for that image.
    ///
    /// On failure, the fd is closed (if not yet consumed by Vulkan).
    #[cfg(unix)]
    fn import_dmabuf_fd(
        &self,
        external_memory_fd_fn: &ash::khr::external_memory_fd::Device,
        fd: std::os::unix::io::OwnedFd,
        memory_type_bits: u32,
        allocation_size: vk::DeviceSize,
        dedicated_image: Option<vk::Image>,
    ) -> Result<vk::DeviceMemory, ImportTextureError> {
        use std::os::unix::io::{AsRawFd, IntoRawFd};

        let mut fd_props = vk::MemoryFdPropertiesKHR::default();
        unsafe {
            external_memory_fd_fn.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                fd.as_raw_fd(),
                &mut fd_props,
            )
        }
        .map_err(super::map_host_device_oom_err)?;

        let flags = vk::MemoryPropertyFlags::empty();
        let mem_type_index = self.find_memory_type_index_for_import(
            memory_type_bits,
            fd_props.memory_type_bits,
            flags,
        )?;

        let mut import_memory_info = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(fd.as_raw_fd());
        let mut dedicated_allocate_info = vk::MemoryDedicatedAllocateInfo::default();
        let mut memory_allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation_size)
            .memory_type_index(mem_type_index as _)
            .push_next(&mut import_memory_info);
        if let Some(image) = dedicated_image {
            dedicated_allocate_info = dedicated_allocate_info.image(image);
            memory_allocate_info = memory_allocate_info.push_next(&mut dedicated_allocate_info);
        }

        let memory = unsafe { self.shared.raw.allocate_memory(&memory_allocate_info, None) }
            .map_err(super::map_host_device_oom_err)?;
        // vkAllocateMemory took ownership of the fd.
        let _ = fd.into_raw_fd();

        Ok(memory)
    }

    fn create_shader_module_impl(
        &self,
        spv: &[u32],
        label: &crate::Label<'_>,
    ) -> Result<vk::ShaderModule, crate::DeviceError> {
        let vk_info = vk::ShaderModuleCreateInfo::default()
            .flags(vk::ShaderModuleCreateFlags::empty())
            .code(spv);

        let raw = unsafe {
            profiling::scope!("vkCreateShaderModule");
            self.shared
                .raw
                .create_shader_module(&vk_info, None)
                .map_err(map_err)?
        };
        fn map_err(err: vk::Result) -> crate::DeviceError {
            // We don't use VK_NV_glsl_shader
            // VK_ERROR_INVALID_SHADER_NV
            super::map_host_device_oom_err(err)
        }

        if let Some(label) = label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        Ok(raw)
    }

    /// Assigns push constant slots to the storage buffers of a pipeline layout, for
    /// [`super::Workarounds::BUFFER_SIZES_IN_PUSH_CONSTANTS`].
    fn buffer_sizes_layout(
        &self,
        desc: &crate::PipelineLayoutDescriptor<super::BindGroupLayout>,
    ) -> super::BufferSizesLayout {
        let groups = desc
            .bind_group_layouts
            .iter()
            .map(|layout| layout.map_or(&[][..], |layout| &layout.entries[..]))
            .collect::<Vec<_>>();
        buffer_sizes_layout(
            desc.immediate_size,
            self.shared.private_caps.max_push_constants_size,
            &groups,
        )
    }

    fn compile_stage(
        &self,
        stage: &crate::ProgrammableStage<super::ShaderModule>,
        naga_stage: naga::ShaderStage,
        binding_map: &naga::back::spv::BindingMap,
        buffer_sizes: Option<&naga::back::spv::BufferSizes>,
    ) -> Result<CompiledStage, crate::PipelineError> {
        let stage_flags = crate::auxil::map_naga_stage(naga_stage);
        let vk_module = match *stage.module {
            super::ShaderModule::Raw(raw) => raw,
            super::ShaderModule::Intermediate {
                ref naga_shader,
                runtime_checks,
            } => {
                let pipeline_options = naga::back::spv::PipelineOptions {
                    entry_point: stage.entry_point.to_owned(),
                    shader_stage: naga_stage,
                };
                let polyfill_zero_init = matches!(
                    naga_stage,
                    naga::ShaderStage::Task | naga::ShaderStage::Mesh
                ) && self
                    .shared
                    .workarounds
                    .contains(super::Workarounds::POLYFILL_MESH_TASK_WORKGROUP_ZERO_INIT)
                    && self.naga_options.zero_initialize_workgroup_memory
                        == naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native;
                let needs_temp_options = polyfill_zero_init
                    || buffer_sizes.is_some()
                    || !runtime_checks.bounds_checks
                    || !runtime_checks.force_loop_bounding
                    || !runtime_checks.ray_query_initialization_tracking
                    || !binding_map.is_empty()
                    || naga_shader.debug_source.is_some()
                    || !stage.zero_initialize_workgroup_memory
                    || !runtime_checks.task_shader_dispatch_tracking
                    || !runtime_checks.mesh_shader_primitive_indices_clamp
                    || !runtime_checks.int_div_checks;

                let mut temp_options;
                let options = if needs_temp_options {
                    temp_options = self.naga_options.clone();
                    if !runtime_checks.bounds_checks {
                        temp_options.bounds_check_policies = naga::proc::BoundsCheckPolicies {
                            index: naga::proc::BoundsCheckPolicy::Unchecked,
                            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
                            image_load: naga::proc::BoundsCheckPolicy::Unchecked,
                            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
                        };
                    }
                    if !runtime_checks.force_loop_bounding {
                        temp_options.force_loop_bounding = false;
                    }
                    if !runtime_checks.ray_query_initialization_tracking {
                        temp_options.ray_query_initialization_tracking = false;
                    }
                    if !binding_map.is_empty() {
                        temp_options.binding_map = binding_map.clone();
                    }
                    temp_options.buffer_sizes = buffer_sizes.cloned();

                    if let Some(ref debug) = naga_shader.debug_source {
                        temp_options.debug_info = Some(naga::back::spv::DebugInfo {
                            source_code: &debug.source_code,
                            file_name: debug.file_name.as_ref(),
                            language: naga::back::spv::SourceLanguage::WGSL,
                        })
                    }
                    if !stage.zero_initialize_workgroup_memory {
                        temp_options.zero_initialize_workgroup_memory =
                            naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None;
                    } else if polyfill_zero_init {
                        temp_options.zero_initialize_workgroup_memory =
                            naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Polyfill;
                    }
                    if !runtime_checks.task_shader_dispatch_tracking {
                        temp_options.task_dispatch_limits = None;
                    }
                    temp_options.mesh_shader_primitive_indices_clamp =
                        runtime_checks.mesh_shader_primitive_indices_clamp;
                    temp_options.emit_int_div_checks = runtime_checks.int_div_checks;

                    &temp_options
                } else {
                    &self.naga_options
                };

                let (module, info) = naga::back::pipeline_constants::process_overrides(
                    &naga_shader.module,
                    &naga_shader.info,
                    Some((naga_stage, stage.entry_point)),
                    stage.constants,
                )
                .map_err(|e| {
                    crate::PipelineError::PipelineConstants(stage_flags, format!("{e}"))
                })?;

                let spv = {
                    profiling::scope!("naga::spv::write_vec");
                    naga::back::spv::write_vec(&module, &info, options, Some(&pipeline_options))
                }
                .map_err(|e| crate::PipelineError::Linkage(stage_flags, format!("{e}")))?;
                self.create_shader_module_impl(&spv, &None)?
            }
        };

        let mut flags = vk::PipelineShaderStageCreateFlags::empty();
        if self.shared.features.contains(wgt::Features::SUBGROUP) {
            flags |= vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE
        }

        let entry_point = CString::new(stage.entry_point).unwrap();
        let mut create_info = vk::PipelineShaderStageCreateInfo::default()
            .flags(flags)
            .stage(conv::map_shader_stage(stage_flags))
            .module(vk_module);

        // Circumvent struct lifetime check because of a self-reference inside CompiledStage
        create_info.p_name = entry_point.as_ptr();

        Ok(CompiledStage {
            create_info,
            _entry_point: entry_point,
            temp_raw_module: match *stage.module {
                super::ShaderModule::Raw(_) => None,
                super::ShaderModule::Intermediate { .. } => Some(vk_module),
            },
        })
    }

    /// Returns the queue family index of the device's internal queue.
    ///
    /// This is useful for constructing memory barriers needed for queue family ownership transfer when
    /// external memory is involved (from/to `VK_QUEUE_FAMILY_EXTERNAL_KHR` and `VK_QUEUE_FAMILY_FOREIGN_EXT`
    /// for example).
    pub fn queue_family_index(&self) -> u32 {
        self.shared.family_index
    }

    pub fn queue_index(&self) -> u32 {
        self.shared.queue_index
    }

    pub fn raw_device(&self) -> &ash::Device {
        &self.shared.raw
    }

    pub fn raw_physical_device(&self) -> vk::PhysicalDevice {
        self.shared.physical_device
    }

    pub fn raw_queue(&self) -> vk::Queue {
        self.shared.raw_queue
    }

    pub fn enabled_device_extensions(&self) -> &[&'static CStr] {
        &self.shared.enabled_extensions
    }

    pub fn shared_instance(&self) -> &super::InstanceShared {
        &self.shared.instance
    }

    fn get_memory_properties(&self) -> Option<MemoryProperties> {
        if !self
            .shared
            .enabled_extensions
            .contains(&ext::memory_budget::NAME)
        {
            return None;
        }

        let get_physical_device_properties = self
            .shared
            .instance
            .get_physical_device_properties
            .as_ref()
            .unwrap();

        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);

        unsafe {
            get_physical_device_properties
                .get_physical_device_memory_properties2(self.shared.physical_device, &mut props);
        }

        let vk::PhysicalDeviceMemoryProperties2 {
            memory_properties, ..
        } = props;

        let mut heap_budget = ArrayVec::from(budget.heap_budget);
        let mut heap_usage = ArrayVec::from(budget.heap_usage);
        heap_budget.truncate(memory_properties.memory_heap_count as usize);
        heap_usage.truncate(memory_properties.memory_heap_count as usize);

        Some(MemoryProperties {
            base: memory_properties,
            heap_budget,
            heap_usage,
        })
    }

    /// Predict whether a proposed allocation will result in an OOM condition.
    ///
    /// If so, returns `Err(crate::DeviceError::OutOfMemory)`. If not, returns
    /// `Ok(())`.
    ///
    /// The prediction quality depends on accurately selecting the heap that
    /// [`gpu_allocator`] will use for the allocation, and is subject to
    /// deteriorate if the logic in [`gpu_allocator`] changes.
    fn error_if_would_oom_on_resource_allocation(
        &self,
        location: gpu_allocator::MemoryLocation,
        requirements: &vk::MemoryRequirements,
    ) -> Result<(), crate::DeviceError> {
        use gpu_allocator::MemoryLocation;

        let Some(threshold) = self
            .shared
            .instance
            .memory_budget_thresholds
            .for_resource_creation
        else {
            return Ok(());
        };

        let Some(memory_properties) = self.get_memory_properties() else {
            return Ok(());
        };

        let preferred_flags = match location {
            MemoryLocation::GpuOnly => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            MemoryLocation::CpuToGpu => {
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::DEVICE_LOCAL
            }
            MemoryLocation::GpuToCpu => {
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED
            }
            MemoryLocation::Unknown => vk::MemoryPropertyFlags::empty(),
        };

        let mut selected_heap = memory_properties
            .types()
            .iter()
            .enumerate()
            .find(|(i, ty)| {
                (1 << i) & requirements.memory_type_bits != 0
                    && ty.property_flags.contains(preferred_flags)
            });

        if selected_heap.is_none() {
            let required_flags = match location {
                MemoryLocation::GpuOnly => vk::MemoryPropertyFlags::DEVICE_LOCAL,
                MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => {
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
                }
                MemoryLocation::Unknown => vk::MemoryPropertyFlags::empty(),
            };
            selected_heap = memory_properties
                .types()
                .iter()
                .enumerate()
                .find(|(i, ty)| {
                    (1 << i) & requirements.memory_type_bits != 0
                        && ty.property_flags.contains(required_flags)
                });
        }

        if let Some((_, ty)) = selected_heap {
            let i = ty.heap_index as usize;
            let heap_usage = memory_properties.heap_usage()[i];
            let heap_budget = memory_properties.heap_budget()[i];
            if heap_usage + requirements.size < heap_budget / 100 * threshold as u64 {
                Ok(())
            } else {
                log::warn!(
                    "Allocation would result in an OOM condition\n\
                    Request: {requirements:?}\n\
                    Heap {index} had {heap_usage}B used of {heap_budget}B total before this request.",
                    index = ty.heap_index,
                );
                Err(crate::DeviceError::OutOfMemory)
            }
        } else {
            log::warn!("Failed to find a suitable heap for {requirements:?}");
            Err(crate::DeviceError::OutOfMemory)
        }
    }
}

impl crate::Device for super::Device {
    type A = super::Api;

    unsafe fn create_buffer(
        &self,
        desc: &crate::BufferDescriptor,
    ) -> Result<(super::Buffer, wgt::BufferAddress), crate::DeviceError> {
        let mut usage = conv::map_buffer_usage(desc.usage);
        if desc.usage.contains(wgt::BufferUses::INDIRECT)
            && self
                .shared
                .features
                .contains(wgt::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES_INDIRECT)
        {
            // `vkCmdTraceRaysIndirectKHR` takes the address of the indirect buffer.
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let vk_info = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let raw = unsafe {
            self.shared
                .raw
                .create_buffer(&vk_info, None)
                .map_err(super::map_host_device_oom_and_ioca_err)?
        };

        let mut requirements = unsafe { self.shared.raw.get_buffer_memory_requirements(raw) };

        let is_cpu_read = desc.usage.contains(wgt::BufferUses::MAP_READ);
        let is_cpu_write = desc.usage.contains(wgt::BufferUses::MAP_WRITE);

        let location = match (is_cpu_read, is_cpu_write) {
            (true, true) => gpu_allocator::MemoryLocation::CpuToGpu,
            (true, false) => gpu_allocator::MemoryLocation::GpuToCpu,
            (false, true) => gpu_allocator::MemoryLocation::CpuToGpu,
            (false, false) => gpu_allocator::MemoryLocation::GpuOnly,
        };

        self.error_if_would_oom_on_resource_allocation(location, &requirements)
            .inspect_err(|_| {
                unsafe { self.shared.raw.destroy_buffer(raw, None) };
            })?;

        let name = desc.label.unwrap_or("Unlabeled buffer");

        if desc
            .usage
            .contains(wgt::BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT)
        {
            // A BLAS input can hold triangle transforms.
            requirements.alignment = requirements.alignment.max(wgt::TRANSFORM_BUFFER_ALIGNMENT);
        }

        if desc
            .usage
            .contains(wgt::BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT)
        {
            requirements.alignment = requirements.alignment.max(wgt::INSTANCE_BUFFER_ALIGNMENT);
        }

        if desc
            .usage
            .contains(wgt::BufferUses::ACCELERATION_STRUCTURE_SCRATCH)
        {
            // There is no way to specify this usage to Vulkan so we must make sure the alignment requirement is large enough.
            requirements.alignment = requirements
                .alignment
                .max(self.shared.private_caps.scratch_buffer_alignment as u64);
        }

        if desc
            .usage
            .contains(wgt::BufferUses::RAY_TRACING_PIPELINE_SHADER_DATA)
        {
            requirements.alignment = requirements
                .alignment
                .max(self.shared.private_caps.shader_binding_table_alignment as u64);
        }

        let allocation = self
            .mem_allocator
            .allocate(
                super::MemoryPool::from_memory_flags(desc.memory_flags),
                &gpu_allocator::vulkan::AllocationCreateDesc {
                    name,
                    requirements: vk::MemoryRequirements {
                        memory_type_bits: requirements.memory_type_bits
                            & self.valid_ash_memory_types,
                        ..requirements
                    },
                    location,
                    linear: true, // Buffers are always linear
                    allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
                },
            )
            .inspect_err(|_| {
                unsafe { self.shared.raw.destroy_buffer(raw, None) };
            })?;

        unsafe {
            self.shared
                .raw
                .bind_buffer_memory(raw, allocation.memory(), allocation.offset())
        }
        .map_err(super::map_host_device_oom_and_ioca_err)
        .inspect_err(|_| {
            unsafe { self.shared.raw.destroy_buffer(raw, None) };
        })?;

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.buffer_memory.add(allocation.size() as isize);
        self.counters.buffers.add(1);

        Ok((
            super::Buffer {
                raw,
                ownership: super::BufferOwnership::Managed(Mutex::new(
                    super::BufferMemoryBacking::Managed(allocation),
                )),
            },
            desc.size,
        ))
    }
    unsafe fn destroy_buffer(&self, buffer: super::Buffer) {
        match buffer.ownership {
            super::BufferOwnership::Managed(allocation) => {
                unsafe { self.shared.raw.destroy_buffer(buffer.raw, None) };
                let allocation = allocation.into_inner();
                self.counters.buffer_memory.sub(allocation.size() as isize);
                match allocation {
                    super::BufferMemoryBacking::Managed(allocation) => {
                        let result = self.mem_allocator.free(allocation);
                        if let Err(err) = result {
                            log::warn!("Failed to free buffer allocation: {err}");
                        }
                    }
                    super::BufferMemoryBacking::VulkanMemory { memory, .. } => unsafe {
                        self.shared.raw.free_memory(memory, None);
                    },
                }
            }
            super::BufferOwnership::RawHandle => {
                unsafe { self.shared.raw.destroy_buffer(buffer.raw, None) };
            }
            super::BufferOwnership::External(_drop_guard) => {
                // The caller owns the `vk::Buffer` and its memory. Dropping
                // `_drop_guard` at the end of this arm runs the cleanup callback.
            }
        }

        self.counters.buffers.sub(1);
    }

    unsafe fn add_raw_buffer(&self, _buffer: &super::Buffer) {
        self.counters.buffers.add(1);
    }

    unsafe fn map_buffer(
        &self,
        buffer: &super::Buffer,
        range: crate::MemoryRange,
    ) -> Result<crate::BufferMapping, crate::DeviceError> {
        let super::BufferOwnership::Managed(ref allocation) = buffer.ownership else {
            crate::hal_usage_error("tried to map external buffer")
        };
        let mut allocation = allocation.lock();
        let super::BufferMemoryBacking::Managed(ref mut allocation) = *allocation else {
            crate::hal_usage_error("tried to map externally created buffer")
        };
        let is_coherent = allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        Ok(crate::BufferMapping {
            ptr: unsafe {
                allocation
                    .mapped_ptr()
                    .unwrap()
                    .cast()
                    .offset(range.start as isize)
            },
            is_coherent,
        })
    }

    unsafe fn unmap_buffer(&self, buffer: &super::Buffer) {
        match buffer.ownership {
            super::BufferOwnership::Managed(_) => {
                // gpu-allocator maps the buffer when allocated and unmaps it when free'd
            }
            super::BufferOwnership::RawHandle | super::BufferOwnership::External(_) => {
                crate::hal_usage_error("tried to unmap external buffer")
            }
        }
    }

    unsafe fn flush_mapped_ranges<I>(&self, buffer: &super::Buffer, ranges: I)
    where
        I: Iterator<Item = crate::MemoryRange>,
    {
        if let Some(vk_ranges) = self.shared.make_memory_ranges(buffer, ranges) {
            unsafe {
                self.shared
                    .raw
                    .flush_mapped_memory_ranges(
                        &smallvec::SmallVec::<[vk::MappedMemoryRange; 32]>::from_iter(vk_ranges),
                    )
            }
            .unwrap();
        }
    }
    unsafe fn invalidate_mapped_ranges<I>(&self, buffer: &super::Buffer, ranges: I)
    where
        I: Iterator<Item = crate::MemoryRange>,
    {
        if let Some(vk_ranges) = self.shared.make_memory_ranges(buffer, ranges) {
            unsafe {
                self.shared
                    .raw
                    .invalidate_mapped_memory_ranges(&smallvec::SmallVec::<
                        [vk::MappedMemoryRange; 32],
                    >::from_iter(vk_ranges))
            }
            .unwrap();
        }
    }

    unsafe fn create_texture(
        &self,
        desc: &crate::TextureDescriptor,
    ) -> Result<super::Texture, crate::DeviceError> {
        let image = self.create_image_without_memory(desc, None)?;

        self.error_if_would_oom_on_resource_allocation(
            gpu_allocator::MemoryLocation::GpuOnly,
            &image.requirements,
        )
        .inspect_err(|_| {
            unsafe { self.shared.raw.destroy_image(image.raw, None) };
        })?;

        let name = desc.label.unwrap_or("Unlabeled texture");

        let allocation = self
            .mem_allocator
            .allocate(
                super::MemoryPool::from_memory_flags(desc.memory_flags),
                &gpu_allocator::vulkan::AllocationCreateDesc {
                    name,
                    requirements: vk::MemoryRequirements {
                        memory_type_bits: image.requirements.memory_type_bits
                            & self.valid_ash_memory_types,
                        ..image.requirements
                    },
                    location: gpu_allocator::MemoryLocation::GpuOnly,
                    linear: false,
                    allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
                },
            )
            .inspect_err(|_| {
                unsafe { self.shared.raw.destroy_image(image.raw, None) };
            })?;

        unsafe {
            self.shared
                .raw
                .bind_image_memory(image.raw, allocation.memory(), allocation.offset())
        }
        .map_err(super::map_host_device_oom_err)
        .inspect_err(|_| {
            unsafe { self.shared.raw.destroy_image(image.raw, None) };
        })?;

        self.counters.texture_memory.add(allocation.size() as isize);
        self.counters.textures.add(1);

        Ok(unsafe {
            self.texture_from_raw(
                image.raw,
                desc,
                None,
                super::TextureMemory::Allocation(allocation),
            )
        })
    }

    unsafe fn destroy_texture(&self, texture: super::Texture) {
        if texture.drop_guard.is_none() {
            unsafe { self.shared.raw.destroy_image(texture.raw, None) };
        }

        match texture.memory {
            super::TextureMemory::Allocation(allocation) => {
                self.counters.texture_memory.sub(allocation.size() as isize);
                let result = self.mem_allocator.free(allocation);
                if let Err(err) = result {
                    log::warn!("Failed to free texture allocation: {err}");
                }
            }
            super::TextureMemory::DeviceMemory(memories) => {
                for memory in memories {
                    unsafe { self.shared.raw.free_memory(memory, None) };
                }
            }
            super::TextureMemory::External => {}
        }

        self.counters.textures.sub(1);
    }

    unsafe fn add_raw_texture(&self, _texture: &super::Texture) {
        self.counters.textures.add(1);
    }

    unsafe fn create_texture_view(
        &self,
        texture: &super::Texture,
        desc: &crate::TextureViewDescriptor,
    ) -> Result<super::TextureView, crate::DeviceError> {
        let mut swizzle = desc.swizzle;

        // https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#textures-component-swizzle
        // If the image view has a depth/stencil format and the VkComponentSwizzle is VK_COMPONENT_SWIZZLE_ONE,
        // and VkPhysicalDeviceMaintenance5Properties::depthStencilSwizzleOneSupport is not VK_TRUE,
        // the value of the texel after swizzle is undefined.
        //
        // We convert `One` to `A` which should sample as 1.0,
        // according to https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#images-component-substitution
        if texture.format.is_depth_stencil_format()
            && !self.shared.private_caps.depth_stencil_swizzle_one_support
        {
            for component in [
                &mut swizzle.r,
                &mut swizzle.g,
                &mut swizzle.b,
                &mut swizzle.a,
            ] {
                if *component == wgt::ComponentSwizzle::One {
                    *component = wgt::ComponentSwizzle::A;
                }
            }
        }

        let subresource_range = conv::map_subresource_range(&desc.range, texture.format);
        let raw_format = self.shared.private_caps.map_texture_format(desc.format);
        let mut vk_info = vk::ImageViewCreateInfo::default()
            .flags(vk::ImageViewCreateFlags::empty())
            .image(texture.raw)
            .view_type(conv::map_view_dimension(desc.dimension))
            .format(raw_format)
            .subresource_range(subresource_range)
            .components(conv::map_texture_component_swizzle(swizzle));
        let layers =
            NonZeroU32::new(subresource_range.layer_count).expect("Unexpected zero layer count");

        let mut image_view_info;
        if self.shared.private_caps.image_view_usage && !desc.usage.is_empty() {
            image_view_info =
                vk::ImageViewUsageCreateInfo::default().usage(conv::map_texture_usage(desc.usage));
            vk_info = vk_info.push_next(&mut image_view_info);
        }

        let raw = unsafe { self.shared.raw.create_image_view(&vk_info, None) }
            .map_err(super::map_host_device_oom_and_ioca_err)?;

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        let identity = self.shared.texture_view_identity_factory.next();

        self.counters.texture_views.add(1);

        Ok(super::TextureView {
            raw_texture: texture.raw,
            raw,
            _layers: layers,
            format: desc.format,
            raw_format,
            base_mip_level: desc.range.base_mip_level,
            dimension: desc.dimension,
            texture_identity: texture.identity,
            view_identity: identity,
        })
    }
    unsafe fn destroy_texture_view(&self, view: super::TextureView) {
        unsafe { self.shared.raw.destroy_image_view(view.raw, None) };

        self.counters.texture_views.sub(1);
    }

    unsafe fn create_sampler(
        &self,
        desc: &crate::SamplerDescriptor,
    ) -> Result<super::Sampler, crate::DeviceError> {
        let mut create_info = vk::SamplerCreateInfo::default()
            .flags(vk::SamplerCreateFlags::empty())
            .mag_filter(conv::map_filter_mode(desc.mag_filter))
            .min_filter(conv::map_filter_mode(desc.min_filter))
            .mipmap_mode(conv::map_mip_filter_mode(desc.mipmap_filter))
            .address_mode_u(conv::map_address_mode(desc.address_modes[0]))
            .address_mode_v(conv::map_address_mode(desc.address_modes[1]))
            .address_mode_w(conv::map_address_mode(desc.address_modes[2]))
            .min_lod(desc.lod_clamp.start)
            .max_lod(desc.lod_clamp.end);

        if let Some(fun) = desc.compare {
            create_info = create_info
                .compare_enable(true)
                .compare_op(conv::map_comparison(fun));
        }

        if desc.anisotropy_clamp != 1 {
            // We only enable anisotropy if it is supported, and wgpu-hal interface guarantees
            // the clamp is in the range [1, 16] which is always supported if anisotropy is.
            create_info = create_info
                .anisotropy_enable(true)
                .max_anisotropy(desc.anisotropy_clamp as f32);
        }

        if let Some(color) = desc.border_color {
            create_info = create_info.border_color(conv::map_border_color(color));
        }

        let mut sampler_cache_guard = self.shared.sampler_cache.lock();

        let raw = sampler_cache_guard.create_sampler(&self.shared.raw, create_info)?;

        // Note: Cached samplers will just continually overwrite the label
        //
        // https://github.com/gfx-rs/wgpu/issues/6867
        if let Some(label) = desc.label {
            // SAFETY: we are holding a lock on the sampler cache,
            // so we can only be setting the name from one thread.
            unsafe { self.shared.set_object_name(raw, label) };
        }

        drop(sampler_cache_guard);

        self.counters.samplers.add(1);

        Ok(super::Sampler { raw, create_info })
    }
    unsafe fn destroy_sampler(&self, sampler: super::Sampler) {
        self.shared.sampler_cache.lock().destroy_sampler(
            &self.shared.raw,
            sampler.create_info,
            sampler.raw,
        );

        self.counters.samplers.sub(1);
    }

    unsafe fn create_command_encoder(
        &self,
        desc: &crate::CommandEncoderDescriptor<super::Queue>,
    ) -> Result<super::CommandEncoder, crate::DeviceError> {
        let vk_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(desc.queue.family_index)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);

        let raw = unsafe {
            self.shared
                .raw
                .create_command_pool(&vk_info, None)
                .map_err(super::map_host_device_oom_err)?
        };

        self.counters.command_encoders.add(1);

        Ok(super::CommandEncoder {
            raw,
            device: Arc::clone(&self.shared),
            active: vk::CommandBuffer::null(),
            bind_point: vk::PipelineBindPoint::default(),
            temp: super::Temp::default(),
            free: Vec::new(),
            discarded: Vec::new(),
            rpass_debug_marker_active: false,
            end_of_pass_timer_query: None,
            framebuffers: Default::default(),
            temp_texture_views: Default::default(),
            counters: Arc::clone(&self.counters),
            current_pipeline_is_multiview: false,
        })
    }

    unsafe fn create_bind_group_layout(
        &self,
        desc: &crate::BindGroupLayoutDescriptor,
    ) -> Result<super::BindGroupLayout, crate::DeviceError> {
        // Iterate through the entries and accumulate our Vulkan
        // DescriptorSetLayoutBindings and DescriptorBindingFlags, as well as
        // our binding map and our descriptor counts.
        // Note: not bothering with on stack arrays here as it's low frequency
        let mut vk_bindings = Vec::new();
        let mut binding_flags = Vec::new();
        let mut binding_map = Vec::new();
        let mut next_binding = 0;
        let mut contains_binding_arrays = false;
        let mut desc_count = DescriptorCounts::default();
        for entry in desc.entries {
            if entry.count.is_some() {
                contains_binding_arrays = true;
            }

            let partially_bound = desc
                .flags
                .contains(crate::BindGroupLayoutFlags::PARTIALLY_BOUND);
            let mut flags = vk::DescriptorBindingFlags::empty();
            if partially_bound && entry.count.is_some() {
                flags |= vk::DescriptorBindingFlags::PARTIALLY_BOUND;
            }
            if entry.count.is_some() {
                flags |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            }

            let count = entry.count.map_or(1, |c| c.get());
            match entry.ty {
                wgt::BindingType::ExternalTexture => {
                    assert!(
                        count == 1 && entry.count.is_none() && flags.is_empty(),
                        "ExternalTexture binding arrays are not supported"
                    );
                    vk_bindings.extend((next_binding..next_binding + 3).map(|binding| {
                        vk::DescriptorSetLayoutBinding {
                            binding,
                            descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
                            descriptor_count: 1,
                            stage_flags: conv::map_shader_stage(entry.visibility),
                            p_immutable_samplers: ptr::null(),
                            _marker: Default::default(),
                        }
                    }));
                    vk_bindings.push(vk::DescriptorSetLayoutBinding {
                        binding: next_binding + 3,
                        descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                        descriptor_count: 1,
                        stage_flags: conv::map_shader_stage(entry.visibility),
                        p_immutable_samplers: ptr::null(),
                        _marker: Default::default(),
                    });
                    binding_flags.extend(core::iter::repeat_n(flags, 4));
                    binding_map.push((
                        entry.binding,
                        super::BindingInfo {
                            binding: next_binding,
                            binding_array_size: None,
                            external_texture: true,
                        },
                    ));
                    next_binding += 4;
                }
                _ => {
                    vk_bindings.push(vk::DescriptorSetLayoutBinding {
                        binding: next_binding,
                        descriptor_type: conv::map_binding_type(entry.ty),
                        descriptor_count: count,
                        stage_flags: conv::map_shader_stage(entry.visibility),
                        p_immutable_samplers: ptr::null(),
                        _marker: Default::default(),
                    });
                    binding_flags.push(flags);
                    binding_map.push((
                        entry.binding,
                        super::BindingInfo {
                            binding: next_binding,
                            binding_array_size: entry.count,
                            external_texture: false,
                        },
                    ));
                    next_binding += 1;
                }
            }

            match entry.ty {
                wgt::BindingType::Buffer {
                    ty,
                    has_dynamic_offset,
                    ..
                } => match ty {
                    wgt::BufferBindingType::Uniform => {
                        if has_dynamic_offset {
                            desc_count.uniform_buffer_dynamic += count;
                        } else {
                            desc_count.uniform_buffer += count;
                        }
                    }
                    wgt::BufferBindingType::Storage { .. } => {
                        if has_dynamic_offset {
                            desc_count.storage_buffer_dynamic += count;
                        } else {
                            desc_count.storage_buffer += count;
                        }
                    }
                },
                wgt::BindingType::Sampler { .. } => {
                    desc_count.sampler += count;
                }
                wgt::BindingType::Texture { .. } => {
                    desc_count.sampled_image += count;
                }
                wgt::BindingType::StorageTexture { .. } => {
                    desc_count.storage_image += count;
                }
                wgt::BindingType::AccelerationStructure { .. } => {
                    desc_count.acceleration_structure += count;
                }
                wgt::BindingType::ExternalTexture => {
                    desc_count.sampled_image += 3;
                    desc_count.uniform_buffer += 1;
                }
            }
        }

        let vk_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&vk_bindings)
            .flags(if contains_binding_arrays {
                vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
            } else {
                vk::DescriptorSetLayoutCreateFlags::empty()
            });

        let mut binding_flag_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let vk_info = vk_info.push_next(&mut binding_flag_info);

        let raw = unsafe {
            self.shared
                .raw
                .create_descriptor_set_layout(&vk_info, None)
                .map_err(super::map_host_device_oom_err)?
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        let layout = super::BindGroupLayout {
            raw,
            desc_count,
            entries: desc.entries.into(),
            binding_map,
            contains_binding_arrays,
        };

        let result = self
            .desc_allocator
            .lock()
            .register_layout(&self.shared.raw, &layout);
        if let Err(err) = result {
            unsafe {
                self.shared
                    .raw
                    .destroy_descriptor_set_layout(layout.raw, None)
            };
            return Err(err);
        }

        self.counters.bind_group_layouts.add(1);

        Ok(layout)
    }
    unsafe fn destroy_bind_group_layout(&self, bg_layout: super::BindGroupLayout) {
        self.desc_allocator
            .lock()
            .unregister_layout(&self.shared.raw, &bg_layout);

        unsafe {
            self.shared
                .raw
                .destroy_descriptor_set_layout(bg_layout.raw, None)
        };

        self.counters.bind_group_layouts.sub(1);
    }

    unsafe fn create_pipeline_layout(
        &self,
        desc: &crate::PipelineLayoutDescriptor<super::BindGroupLayout>,
    ) -> Result<super::PipelineLayout, crate::DeviceError> {
        //Note: not bothering with on stack array here as it's low frequency
        let vk_set_layouts = desc
            .bind_group_layouts
            .iter()
            .map(|bgl| match bgl {
                Some(bgl) => bgl.raw,
                None => {
                    // `VUID-VkPipelineLayoutCreateInfo-pSetLayouts-parameter`
                    // says `VK_NULL_HANDLE` is allowed but
                    // `VUID-VkPipelineLayoutCreateInfo-graphicsPipelineLibrary-06753`
                    // says it's not, unless the `graphicsPipelineLibrary`
                    // feature is enabled.
                    //
                    // We use an empty descriptor set layout to work around this.
                    self.shared.empty_descriptor_set_layout
                }
            })
            .collect::<Vec<_>>();
        let buffer_sizes = self
            .shared
            .workarounds
            .contains(super::Workarounds::BUFFER_SIZES_IN_PUSH_CONSTANTS)
            .then(|| self.buffer_sizes_layout(desc));
        // Vulkan keeps descriptor sets bound across pipeline layouts only if their
        // push constant ranges match, so every layout gets the whole range.
        let push_constant_size = if buffer_sizes.is_some() {
            self.shared.private_caps.max_push_constants_size
        } else {
            desc.immediate_size
        };
        let vk_immediates_ranges: Option<vk::PushConstantRange> = if push_constant_size != 0 {
            Some(vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::ALL,
                offset: 0,
                size: push_constant_size,
            })
        } else {
            None
        };

        let vk_info = vk::PipelineLayoutCreateInfo::default()
            .flags(vk::PipelineLayoutCreateFlags::empty())
            .set_layouts(&vk_set_layouts)
            .push_constant_ranges(vk_immediates_ranges.as_slice());

        let raw = {
            profiling::scope!("vkCreatePipelineLayout");
            unsafe {
                self.shared
                    .raw
                    .create_pipeline_layout(&vk_info, None)
                    .map_err(super::map_host_device_oom_err)?
            }
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        let mut binding_map = BTreeMap::new();
        for (group, layout) in desc.bind_group_layouts.iter().enumerate() {
            let Some(layout) = layout else {
                continue;
            };

            for &(binding, binding_info) in &layout.binding_map {
                binding_map.insert(
                    naga::ResourceBinding {
                        group: group as u32,
                        binding,
                    },
                    naga::back::spv::BindingInfo {
                        descriptor_set: group as u32,
                        binding: binding_info.binding,
                        binding_array_size: binding_info.binding_array_size.map(NonZeroU32::get),
                        external_texture: binding_info.external_texture,
                    },
                );
            }
        }

        self.counters.pipeline_layouts.add(1);
        Ok(super::PipelineLayout {
            raw,
            binding_map,
            buffer_sizes,
        })
    }
    unsafe fn destroy_pipeline_layout(&self, pipeline_layout: super::PipelineLayout) {
        unsafe {
            self.shared
                .raw
                .destroy_pipeline_layout(pipeline_layout.raw, None)
        };

        self.counters.pipeline_layouts.sub(1);
    }

    unsafe fn create_bind_group(
        &self,
        desc: &crate::BindGroupDescriptor<
            super::BindGroupLayout,
            super::Buffer,
            super::Sampler,
            super::TextureView,
            super::AccelerationStructure,
        >,
    ) -> Result<super::BindGroup, crate::DeviceError> {
        let set = unsafe {
            self.desc_allocator
                .lock()
                .alloc(&self.shared.raw, desc.layout)?
        };

        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(set.raw(), label) };
        }

        /// Helper for splitting off and initializing a given number of elements on a pre-allocated
        /// stack, based on items returned from an [`ExactSizeIterator`].  Typically created from a
        /// [`MaybeUninit`] slice (see [`Vec::spare_capacity_mut()`]).
        /// The updated [`ExtensionStack`] of remaining uninitialized elements is returned, safely
        /// representing that the initialized and remaining elements are two independent mutable
        /// borrows.
        struct ExtendStack<'a, T> {
            remainder: &'a mut [MaybeUninit<T>],
        }

        impl<'a, T> ExtendStack<'a, T> {
            fn from_vec_capacity(vec: &'a mut Vec<T>) -> Self {
                Self {
                    remainder: vec.spare_capacity_mut(),
                }
            }

            fn extend_one(self, value: T) -> (Self, &'a mut T) {
                let (to_init, remainder) = self.remainder.split_first_mut().unwrap();
                let init = to_init.write(value);
                (Self { remainder }, init)
            }

            fn extend(
                self,
                iter: impl IntoIterator<Item = T> + ExactSizeIterator,
            ) -> (Self, &'a mut [T]) {
                let (to_init, remainder) = self.remainder.split_at_mut(iter.len());

                for (value, to_init) in iter.into_iter().zip(to_init.iter_mut()) {
                    to_init.write(value);
                }

                // we can't use the safe (yet unstable) MaybeUninit::write_slice() here because of having an iterator to write

                let init = {
                    // SAFETY: The loop above has initialized exactly as many items as to_init is
                    // long, so it is safe to cast away the MaybeUninit<T> wrapper into T.

                    // Additional safety docs from unstable slice_assume_init_mut
                    // SAFETY: similar to safety notes for `slice_get_ref`, but we have a
                    // mutable reference which is also guaranteed to be valid for writes.
                    unsafe { mem::transmute::<&mut [MaybeUninit<T>], &mut [T]>(to_init) }
                };
                (Self { remainder }, init)
            }
        }

        let mut writes = Vec::with_capacity(desc.entries.len());
        let mut buffer_infos =
            Vec::with_capacity(desc.buffers.len() + desc.external_textures.len());
        let mut buffer_infos = ExtendStack::from_vec_capacity(&mut buffer_infos);
        let mut image_infos = Vec::with_capacity(
            desc.samplers.len() + desc.textures.len() + 3 * desc.external_textures.len(),
        );
        let mut image_infos = ExtendStack::from_vec_capacity(&mut image_infos);
        // TODO: This length could be reduced to just the number of top-level acceleration
        // structure bindings, where multiple consecutive TLAS bindings that are set via
        // one `WriteDescriptorSet` count towards one "info" struct, not the total number of
        // acceleration structure bindings to write:
        let mut acceleration_structure_infos =
            Vec::with_capacity(desc.acceleration_structures.len());
        let mut acceleration_structure_infos =
            ExtendStack::from_vec_capacity(&mut acceleration_structure_infos);
        let mut raw_acceleration_structures =
            Vec::with_capacity(desc.acceleration_structures.len());
        let mut raw_acceleration_structures =
            ExtendStack::from_vec_capacity(&mut raw_acceleration_structures);

        let layout_and_entry_iter = desc.entries.iter().map(|entry| {
            let layout = desc
                .layout
                .entries
                .iter()
                .find(|layout_entry| layout_entry.binding == entry.binding)
                .expect("internal error: no layout entry found with binding slot");
            (layout, entry)
        });
        let mut next_binding = 0;
        for (layout, entry) in layout_and_entry_iter {
            let dst_set = set.raw();

            fn add_image_descriptor_writes<'a>(
                mut infos: ExtendStack<'a, vk::DescriptorImageInfo>,
                writes: &mut Vec<vk::WriteDescriptorSet<'a>>,
                dst_set: vk::DescriptorSet,
                next_binding: &mut u32,
                add_infos: &'a [crate::TextureBinding<super::TextureView>],
                add_ty: vk::DescriptorType,
            ) -> ExtendStack<'a, vk::DescriptorImageInfo> {
                let local_image_infos;
                (infos, local_image_infos) = infos.extend(add_infos.iter().map(|binding| {
                    let layout = conv::derive_image_layout(binding.usage, binding.view.format);
                    vk::DescriptorImageInfo::default()
                        .image_view(binding.view.raw)
                        .image_layout(layout)
                }));
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(dst_set)
                        .dst_binding(*next_binding)
                        .descriptor_type(add_ty)
                        .image_info(local_image_infos),
                );
                *next_binding += 1;
                infos
            }

            fn add_buffer_descriptor_writes<'a>(
                mut infos: ExtendStack<'a, vk::DescriptorBufferInfo>,
                writes: &mut Vec<vk::WriteDescriptorSet<'a>>,
                dst_set: vk::DescriptorSet,
                next_binding: &mut u32,
                add_infos: &'a [crate::BufferBinding<super::Buffer, wgt::BufferSize>],
                add_ty: vk::DescriptorType,
            ) -> ExtendStack<'a, vk::DescriptorBufferInfo> {
                let local_buffer_infos;
                (infos, local_buffer_infos) = infos.extend(add_infos.iter().map(|binding| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(binding.buffer.raw)
                        .offset(binding.offset)
                        .range(binding.size.get())
                }));
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(dst_set)
                        .dst_binding(*next_binding)
                        .descriptor_type(add_ty)
                        .buffer_info(local_buffer_infos),
                );
                *next_binding += 1;
                infos
            }

            match layout.ty {
                wgt::BindingType::Sampler(_) => {
                    let start = entry.resource_index;
                    let end = start + entry.count;
                    let local_image_infos;
                    (image_infos, local_image_infos) =
                        image_infos.extend(desc.samplers[start as usize..end as usize].iter().map(
                            |sampler| vk::DescriptorImageInfo::default().sampler(sampler.raw),
                        ));
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(dst_set)
                            .dst_binding(next_binding)
                            .descriptor_type(conv::map_binding_type(layout.ty))
                            .image_info(local_image_infos),
                    );
                    next_binding += 1;
                }
                wgt::BindingType::Texture { .. } | wgt::BindingType::StorageTexture { .. } => {
                    let start = entry.resource_index;
                    let end = start + entry.count;
                    image_infos = add_image_descriptor_writes(
                        image_infos,
                        &mut writes,
                        dst_set,
                        &mut next_binding,
                        &desc.textures[start as usize..end as usize],
                        conv::map_binding_type(layout.ty),
                    );
                }
                wgt::BindingType::Buffer { .. } => {
                    let start = entry.resource_index;
                    let end = start + entry.count;
                    buffer_infos = add_buffer_descriptor_writes(
                        buffer_infos,
                        &mut writes,
                        dst_set,
                        &mut next_binding,
                        &desc.buffers[start as usize..end as usize],
                        conv::map_binding_type(layout.ty),
                    );
                }
                wgt::BindingType::AccelerationStructure { .. } => {
                    let start = entry.resource_index;
                    let end = start + entry.count;

                    let local_raw_acceleration_structures;
                    (
                        raw_acceleration_structures,
                        local_raw_acceleration_structures,
                    ) = raw_acceleration_structures.extend(
                        desc.acceleration_structures[start as usize..end as usize]
                            .iter()
                            .map(|acceleration_structure| acceleration_structure.raw),
                    );

                    let local_acceleration_structure_infos;
                    (
                        acceleration_structure_infos,
                        local_acceleration_structure_infos,
                    ) = acceleration_structure_infos.extend_one(
                        vk::WriteDescriptorSetAccelerationStructureKHR::default()
                            .acceleration_structures(local_raw_acceleration_structures),
                    );

                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(dst_set)
                            .dst_binding(next_binding)
                            .descriptor_type(conv::map_binding_type(layout.ty))
                            .descriptor_count(entry.count)
                            .push_next(local_acceleration_structure_infos),
                    );
                    next_binding += 1;
                }
                wgt::BindingType::ExternalTexture => {
                    assert!(
                        entry.count == 1,
                        "ExternalTexture binding arrays are not supported"
                    );
                    let index = entry.resource_index as usize;
                    for plane in &desc.external_textures[index].planes {
                        image_infos = add_image_descriptor_writes(
                            image_infos,
                            &mut writes,
                            dst_set,
                            &mut next_binding,
                            core::slice::from_ref(plane),
                            vk::DescriptorType::SAMPLED_IMAGE,
                        );
                    }
                    buffer_infos = add_buffer_descriptor_writes(
                        buffer_infos,
                        &mut writes,
                        dst_set,
                        &mut next_binding,
                        core::slice::from_ref(&desc.external_textures[index].params),
                        vk::DescriptorType::UNIFORM_BUFFER,
                    )
                }
            }
        }

        unsafe { self.shared.raw.update_descriptor_sets(&writes, &[]) };

        self.counters.bind_groups.add(1);

        let buffer_sizes = if self
            .shared
            .workarounds
            .contains(super::Workarounds::BUFFER_SIZES_IN_PUSH_CONSTANTS)
        {
            desc.layout
                .entries
                .iter()
                .filter(|entry| is_sized_storage_buffer(entry))
                .map(|layout_entry| {
                    desc.entries
                        .iter()
                        .find(|entry| entry.binding == layout_entry.binding)
                        .map_or(0, |entry| {
                            let size = desc.buffers[entry.resource_index as usize].size.get();
                            u32::try_from(size).unwrap_or(u32::MAX)
                        })
                })
                .collect()
        } else {
            Box::default()
        };

        Ok(super::BindGroup { set, buffer_sizes })
    }

    unsafe fn destroy_bind_group(&self, group: super::BindGroup) {
        unsafe { self.desc_allocator.lock().free(&self.shared.raw, group.set) };

        self.counters.bind_groups.sub(1);
    }

    unsafe fn create_shader_module(
        &self,
        desc: &crate::ShaderModuleDescriptor,
        shader: crate::ShaderInput,
    ) -> Result<super::ShaderModule, crate::ShaderError> {
        let shader_module = match shader {
            crate::ShaderInput::Naga(naga_shader)
                if self
                    .shared
                    .workarounds
                    .contains(super::Workarounds::SEPARATE_ENTRY_POINTS)
                    || !naga_shader.module.overrides.is_empty() =>
            {
                super::ShaderModule::Intermediate {
                    naga_shader,
                    runtime_checks: desc.runtime_checks,
                }
            }
            crate::ShaderInput::Naga(naga_shader) => {
                let mut naga_options = self.naga_options.clone();
                naga_options.debug_info =
                    naga_shader
                        .debug_source
                        .as_ref()
                        .map(|d| naga::back::spv::DebugInfo {
                            source_code: d.source_code.as_ref(),
                            file_name: d.file_name.as_ref(),
                            language: naga::back::spv::SourceLanguage::WGSL,
                        });
                if !desc.runtime_checks.bounds_checks {
                    naga_options.bounds_check_policies = naga::proc::BoundsCheckPolicies {
                        index: naga::proc::BoundsCheckPolicy::Unchecked,
                        buffer: naga::proc::BoundsCheckPolicy::Unchecked,
                        image_load: naga::proc::BoundsCheckPolicy::Unchecked,
                        binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
                    };
                }
                let spv = naga::back::spv::write_vec(
                    &naga_shader.module,
                    &naga_shader.info,
                    &naga_options,
                    None,
                )
                .map_err(|e| crate::ShaderError::Compilation(format!("{e}")))?;
                super::ShaderModule::Raw(self.create_shader_module_impl(&spv, &desc.label)?)
            }
            crate::ShaderInput::SpirV(data) => {
                super::ShaderModule::Raw(self.create_shader_module_impl(data, &desc.label)?)
            }
            crate::ShaderInput::MetalLib { .. }
            | crate::ShaderInput::Msl { .. }
            | crate::ShaderInput::Dxil { .. }
            | crate::ShaderInput::Hlsl { .. }
            | crate::ShaderInput::Glsl { .. } => unreachable!(),
        };

        self.counters.shader_modules.add(1);

        Ok(shader_module)
    }

    unsafe fn destroy_shader_module(&self, module: super::ShaderModule) {
        match module {
            super::ShaderModule::Raw(raw) => {
                unsafe { self.shared.raw.destroy_shader_module(raw, None) };
            }
            super::ShaderModule::Intermediate { .. } => {}
        }

        self.counters.shader_modules.sub(1);
    }

    unsafe fn create_render_pipeline(
        &self,
        desc: &crate::RenderPipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::RenderPipeline, crate::PipelineError> {
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let mut compatible_rp_key = super::RenderPassKey {
            sample_count: desc.multisample.count,
            multiview_mask: desc.multiview_mask,
            ..Default::default()
        };
        let mut stages = ArrayVec::<_, { crate::MAX_CONCURRENT_SHADER_STAGES }>::new();
        let mut vertex_buffers = Vec::new();
        let mut vertex_attributes = Vec::new();

        if let crate::VertexProcessor::Standard {
            vertex_buffers: desc_vertex_buffers,
            vertex_stage: _,
        } = &desc.vertex_processor
        {
            vertex_buffers = Vec::with_capacity(desc_vertex_buffers.len());
            for (i, vb) in desc_vertex_buffers.iter().enumerate() {
                let Some(vb) = vb else {
                    continue;
                };
                vertex_buffers.push(vk::VertexInputBindingDescription {
                    binding: i as u32,
                    stride: vb.array_stride as u32,
                    input_rate: match vb.step_mode {
                        wgt::VertexStepMode::Vertex => vk::VertexInputRate::VERTEX,
                        wgt::VertexStepMode::Instance => vk::VertexInputRate::INSTANCE,
                    },
                });
                for at in vb.attributes {
                    vertex_attributes.push(vk::VertexInputAttributeDescription {
                        location: at.shader_location,
                        binding: i as u32,
                        format: conv::map_vertex_format(at.format),
                        offset: at.offset as u32,
                    });
                }
            }
        }

        let vk_vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_buffers)
            .vertex_attribute_descriptions(&vertex_attributes);

        let vk_input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(conv::map_topology(desc.primitive.topology))
            .primitive_restart_enable(desc.primitive.strip_index_format.is_some());

        let mut compiled_vs = None;
        let mut compiled_ms = None;
        let mut compiled_ts = None;
        match &desc.vertex_processor {
            crate::VertexProcessor::Standard {
                vertex_buffers: _,
                vertex_stage,
            } => {
                compiled_vs = Some(self.compile_stage(
                    vertex_stage,
                    naga::ShaderStage::Vertex,
                    &desc.layout.binding_map,
                    desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
                )?);
                stages.push(compiled_vs.as_ref().unwrap().create_info);
            }
            crate::VertexProcessor::Mesh {
                task_stage,
                mesh_stage,
            } => {
                if let Some(t) = task_stage.as_ref() {
                    compiled_ts = Some(self.compile_stage(
                        t,
                        naga::ShaderStage::Task,
                        &desc.layout.binding_map,
                        desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
                    )?);
                    stages.push(compiled_ts.as_ref().unwrap().create_info);
                }
                compiled_ms = Some(self.compile_stage(
                    mesh_stage,
                    naga::ShaderStage::Mesh,
                    &desc.layout.binding_map,
                    desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
                )?);
                stages.push(compiled_ms.as_ref().unwrap().create_info);
            }
        }
        let compiled_fs = match desc.fragment_stage {
            Some(ref stage) => {
                let compiled = self.compile_stage(
                    stage,
                    naga::ShaderStage::Fragment,
                    &desc.layout.binding_map,
                    desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
                )?;
                stages.push(compiled.create_info);
                Some(compiled)
            }
            None => None,
        };

        let mut vk_rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(conv::map_polygon_mode(desc.primitive.polygon_mode))
            .front_face(conv::map_front_face(desc.primitive.front_face))
            .line_width(1.0)
            .depth_clamp_enable(desc.primitive.unclipped_depth);
        if let Some(face) = desc.primitive.cull_mode {
            vk_rasterization = vk_rasterization.cull_mode(conv::map_cull_face(face))
        }
        let mut vk_rasterization_conservative_state =
            vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
                .conservative_rasterization_mode(
                    vk::ConservativeRasterizationModeEXT::OVERESTIMATE,
                );
        if desc.primitive.conservative {
            vk_rasterization = vk_rasterization.push_next(&mut vk_rasterization_conservative_state);
        }

        let mut vk_depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(ref ds) = desc.depth_stencil {
            (
                compatible_rp_key.depth_read_only,
                compatible_rp_key.stencil_read_only,
            ) = (
                ds.is_depth_read_only(),
                ds.is_stencil_read_only(desc.primitive.cull_mode),
            );
            let vk_format = self.shared.private_caps.map_texture_format(ds.format);
            let vk_layout = match (
                compatible_rp_key.depth_read_only,
                compatible_rp_key.stencil_read_only,
            ) {
                (true, true) => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                (true, false) => vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
                (false, true) => vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
                (false, false) => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            };
            compatible_rp_key.depth_stencil = Some(super::DepthStencilAttachmentKey {
                base: super::AttachmentKey::compatible(vk_format, vk_layout),
                stencil_ops: crate::AttachmentOps::all(),
            });

            if ds.is_depth_enabled() {
                vk_depth_stencil = vk_depth_stencil
                    .depth_test_enable(true)
                    .depth_write_enable(ds.depth_write_enabled.unwrap_or_default())
                    .depth_compare_op(conv::map_comparison(ds.depth_compare.unwrap_or_default()));
            }
            if ds.stencil.is_enabled() {
                let s = &ds.stencil;
                let front = conv::map_stencil_face(&s.front, s.read_mask, s.write_mask);
                let back = conv::map_stencil_face(&s.back, s.read_mask, s.write_mask);
                vk_depth_stencil = vk_depth_stencil
                    .stencil_test_enable(true)
                    .front(front)
                    .back(back);
            }

            if ds.bias.is_enabled() {
                vk_rasterization = vk_rasterization
                    .depth_bias_enable(true)
                    .depth_bias_constant_factor(ds.bias.constant as f32)
                    .depth_bias_clamp(ds.bias.clamp)
                    .depth_bias_slope_factor(ds.bias.slope_scale);
            }
        }

        let vk_viewport = vk::PipelineViewportStateCreateInfo::default()
            .flags(vk::PipelineViewportStateCreateFlags::empty())
            .scissor_count(1)
            .viewport_count(1);

        let vk_sample_mask = [
            desc.multisample.mask as u32,
            (desc.multisample.mask >> 32) as u32,
        ];
        let vk_multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(desc.multisample.count))
            .alpha_to_coverage_enable(desc.multisample.alpha_to_coverage_enabled)
            .sample_mask(&vk_sample_mask);

        let mut vk_attachments = Vec::with_capacity(desc.color_targets.len());
        for cat in desc.color_targets {
            let (key, attarchment) = if let Some(cat) = cat.as_ref() {
                let mut vk_attachment = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(cat.write_mask.bits()));
                if let Some(ref blend) = cat.blend {
                    let (color_op, color_src, color_dst) = conv::map_blend_component(&blend.color);
                    let (alpha_op, alpha_src, alpha_dst) = conv::map_blend_component(&blend.alpha);
                    vk_attachment = vk_attachment
                        .blend_enable(true)
                        .color_blend_op(color_op)
                        .src_color_blend_factor(color_src)
                        .dst_color_blend_factor(color_dst)
                        .alpha_blend_op(alpha_op)
                        .src_alpha_blend_factor(alpha_src)
                        .dst_alpha_blend_factor(alpha_dst);
                }

                let vk_format = self.shared.private_caps.map_texture_format(cat.format);
                (
                    Some(super::ColorAttachmentKey {
                        base: super::AttachmentKey::compatible(
                            vk_format,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        ),
                        resolve: None,
                    }),
                    vk_attachment,
                )
            } else {
                (None, vk::PipelineColorBlendAttachmentState::default())
            };

            compatible_rp_key.colors.push(key);
            vk_attachments.push(attarchment);
        }

        let vk_color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&vk_attachments);

        let vk_dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let raw_pass = self.shared.make_render_pass(compatible_rp_key)?;

        let vk_infos = [{
            vk::GraphicsPipelineCreateInfo::default()
                .layout(desc.layout.raw)
                .stages(&stages)
                .vertex_input_state(&vk_vertex_input)
                .input_assembly_state(&vk_input_assembly)
                .rasterization_state(&vk_rasterization)
                .viewport_state(&vk_viewport)
                .multisample_state(&vk_multisample)
                .depth_stencil_state(&vk_depth_stencil)
                .color_blend_state(&vk_color_blend)
                .dynamic_state(&vk_dynamic_state)
                .render_pass(raw_pass)
        }];

        let pipeline_cache = desc
            .cache
            .map(|it| it.raw)
            .unwrap_or(vk::PipelineCache::null());

        let mut raw_vec = {
            profiling::scope!("vkCreateGraphicsPipelines");
            unsafe {
                self.shared
                    .raw
                    .create_graphics_pipelines(pipeline_cache, &vk_infos, None)
                    .map_err(|(_, e)| super::map_pipeline_err(e))
            }?
        };

        let raw = raw_vec.pop().unwrap();
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_vs
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }
        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_ts
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }
        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_ms
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }
        if let Some(CompiledStage {
            temp_raw_module: Some(raw_module),
            ..
        }) = compiled_fs
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        self.counters.render_pipelines.add(1);

        Ok(super::RenderPipeline {
            raw,
            is_multiview: desc.multiview_mask.is_some(),
        })
    }

    unsafe fn destroy_render_pipeline(&self, pipeline: super::RenderPipeline) {
        unsafe { self.shared.raw.destroy_pipeline(pipeline.raw, None) };

        self.counters.render_pipelines.sub(1);
    }

    unsafe fn create_compute_pipeline(
        &self,
        desc: &crate::ComputePipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::ComputePipeline, crate::PipelineError> {
        let compiled = self.compile_stage(
            &desc.stage,
            naga::ShaderStage::Compute,
            &desc.layout.binding_map,
            desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
        )?;

        let vk_infos = [{
            vk::ComputePipelineCreateInfo::default()
                .layout(desc.layout.raw)
                .stage(compiled.create_info)
        }];

        let pipeline_cache = desc
            .cache
            .map(|it| it.raw)
            .unwrap_or(vk::PipelineCache::null());

        let mut raw_vec = {
            profiling::scope!("vkCreateComputePipelines");
            unsafe {
                self.shared
                    .raw
                    .create_compute_pipelines(pipeline_cache, &vk_infos, None)
                    .map_err(|(_, e)| super::map_pipeline_err(e))
            }?
        };

        let raw = raw_vec.pop().unwrap();
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        if let Some(raw_module) = compiled.temp_raw_module {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        self.counters.compute_pipelines.add(1);

        Ok(super::ComputePipeline { raw })
    }

    unsafe fn destroy_compute_pipeline(&self, pipeline: super::ComputePipeline) {
        unsafe { self.shared.raw.destroy_pipeline(pipeline.raw, None) };

        self.counters.compute_pipelines.sub(1);
    }

    unsafe fn create_ray_tracing_pipeline(
        &self,
        desc: &crate::RayTracingPipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::RayTracingPipeline, crate::PipelineError> {
        let mut stages = Vec::new();
        let mut groups = Vec::new();

        let compiled_ray_gen = self.compile_stage(
            &desc.ray_generation,
            naga::ShaderStage::RayGeneration,
            &desc.layout.binding_map,
            desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
        )?;

        groups.push(
            vk::RayTracingShaderGroupCreateInfoKHR::default()
                .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                .any_hit_shader(vk::SHADER_UNUSED_KHR)
                .intersection_shader(vk::SHADER_UNUSED_KHR)
                .general_shader(0) // stages is empty so next index is 0.
                .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL),
        );

        stages.push(compiled_ray_gen.create_info);

        let compiled_miss = self.compile_stage(
            &desc.miss,
            naga::ShaderStage::Miss,
            &desc.layout.binding_map,
            desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
        )?;

        groups.push(
            vk::RayTracingShaderGroupCreateInfoKHR::default()
                .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                .any_hit_shader(vk::SHADER_UNUSED_KHR)
                .intersection_shader(vk::SHADER_UNUSED_KHR)
                .general_shader(1) // stages always has one element so next index is 1.
                .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL),
        );

        stages.push(compiled_miss.create_info);

        // This is to keep alive the CStrings, as the ones in the loop would be deallocated
        // causing UB otherwise.
        let mut compiled_stages = Vec::new();

        for group in desc.intersection {
            let compiled_closest_hits = self.compile_stage(
                &group.closest_hit,
                naga::ShaderStage::ClosestHit,
                &desc.layout.binding_map,
                desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
            )?;

            let closest_idx = stages.len();

            stages.push(compiled_closest_hits.create_info);

            compiled_stages.push(compiled_closest_hits);

            let mut raw_hit: vk::RayTracingShaderGroupCreateInfoKHR<'_> =
                vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .closest_hit_shader(closest_idx as _)
                    .any_hit_shader(vk::SHADER_UNUSED_KHR)
                    .intersection_shader(vk::SHADER_UNUSED_KHR)
                    .general_shader(vk::SHADER_UNUSED_KHR)
                    .ty(vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP);

            if let Some(any_hit) = &group.any_hit {
                let compiled_any_hit = self.compile_stage(
                    any_hit,
                    naga::ShaderStage::AnyHit,
                    &desc.layout.binding_map,
                    desc.layout.buffer_sizes.as_ref().map(|sizes| &sizes.naga),
                )?;

                let any_idx = stages.len();

                stages.push(compiled_any_hit.create_info);

                compiled_stages.push(compiled_any_hit);

                raw_hit = raw_hit.any_hit_shader(any_idx as _);
            }

            groups.push(raw_hit);
        }

        let create_infos = [{
            vk::RayTracingPipelineCreateInfoKHR::default()
                .layout(desc.layout.raw)
                .max_pipeline_ray_recursion_depth(desc.max_recursion_depth)
                .stages(&stages)
                .groups(&groups)
        }];

        let pipeline_cache = desc
            .cache
            .map(|it| it.raw)
            .unwrap_or(vk::PipelineCache::null());

        let fns = self
            .shared
            .extension_fns
            .ray_tracing_pipelines
            .as_ref()
            .unwrap();
        let pipelines = unsafe {
            fns.create_ray_tracing_pipelines(
                vk::DeferredOperationKHR::null(),
                pipeline_cache,
                &create_infos,
                None,
            )
            .map_err(|(_, e)| super::map_pipeline_err(e))
        }?;

        if let Some(raw_module) = compiled_ray_gen.temp_raw_module {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        if let Some(raw_module) = compiled_miss.temp_raw_module {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        for raw_module in compiled_stages
            .into_iter()
            .flat_map(|stage| stage.temp_raw_module)
        {
            unsafe { self.shared.raw.destroy_shader_module(raw_module, None) };
        }

        self.counters.ray_tracing_pipelines.add(1);

        Ok(super::RayTracingPipeline { raw: pipelines[0] })
    }

    unsafe fn destroy_ray_tracing_pipeline(&self, pipeline: super::RayTracingPipeline) {
        unsafe { self.shared.raw.destroy_pipeline(pipeline.raw, None) };

        self.counters.ray_tracing_pipelines.sub(1);
    }

    unsafe fn get_raytracing_pipeline_group_data(
        &self,
        pipeline: &super::RayTracingPipeline,
        groups: core::ops::Range<u32>,
    ) -> Result<Vec<u8>, crate::DeviceError> {
        let fns = self
            .shared
            .extension_fns
            .ray_tracing_pipelines
            .as_ref()
            .unwrap();

        let num = groups.end - groups.start;

        unsafe {
            fns.get_ray_tracing_shader_group_handles(
                pipeline.raw,
                groups.start,
                num,
                (num * self
                    .shared
                    .private_caps
                    .ray_tracing_pipeline_group_data_size) as usize,
            )
        }
        .map_err(super::map_host_device_oom_err)
    }

    unsafe fn create_pipeline_cache(
        &self,
        desc: &crate::PipelineCacheDescriptor<'_>,
    ) -> Result<super::PipelineCache, crate::PipelineCacheError> {
        let mut info = vk::PipelineCacheCreateInfo::default();
        if let Some(data) = desc.data {
            info = info.initial_data(data)
        }
        profiling::scope!("vkCreatePipelineCache");
        let raw = unsafe { self.shared.raw.create_pipeline_cache(&info, None) }
            .map_err(super::map_host_device_oom_err)?;

        Ok(super::PipelineCache { raw })
    }
    fn pipeline_cache_validation_key(&self) -> Option<[u8; 16]> {
        Some(self.shared.pipeline_cache_validation_key)
    }
    unsafe fn destroy_pipeline_cache(&self, cache: super::PipelineCache) {
        unsafe { self.shared.raw.destroy_pipeline_cache(cache.raw, None) }
    }
    unsafe fn create_query_set(
        &self,
        desc: &wgt::QuerySetDescriptor<crate::Label>,
    ) -> Result<super::QuerySet, crate::DeviceError> {
        // Assume each query is 256 bytes. This is the case for occlusion
        // queries on an AMD W6800 with driver version 32.0.12030.9. The
        // size and allocation policy may vary; this is an approximate
        // check only.
        self.error_if_would_oom_on_resource_allocation(
            gpu_allocator::MemoryLocation::GpuToCpu,
            &vk::MemoryRequirements {
                size: desc.count as u64 * 256,
                alignment: 256,
                memory_type_bits: self.valid_ash_memory_types,
            },
        )?;

        let (vk_type, pipeline_statistics) = match desc.ty {
            wgt::QueryType::Occlusion => (
                vk::QueryType::OCCLUSION,
                vk::QueryPipelineStatisticFlags::empty(),
            ),
            wgt::QueryType::PipelineStatistics(statistics) => (
                vk::QueryType::PIPELINE_STATISTICS,
                conv::map_pipeline_statistics(statistics),
            ),
            wgt::QueryType::Timestamp => (
                vk::QueryType::TIMESTAMP,
                vk::QueryPipelineStatisticFlags::empty(),
            ),
        };

        let vk_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk_type)
            .query_count(desc.count)
            .pipeline_statistics(pipeline_statistics);

        let raw = unsafe { self.shared.raw.create_query_pool(&vk_info, None) }
            .map_err(super::map_host_device_oom_err)?;
        if let Some(label) = desc.label {
            unsafe { self.shared.set_object_name(raw, label) };
        }

        self.counters.query_sets.add(1);

        Ok(super::QuerySet { raw })
    }

    unsafe fn destroy_query_set(&self, set: super::QuerySet) {
        unsafe { self.shared.raw.destroy_query_pool(set.raw, None) };

        self.counters.query_sets.sub(1);
    }

    unsafe fn create_fence(&self) -> Result<super::Fence, crate::DeviceError> {
        self.counters.fences.add(1);

        Ok(if self.shared.private_caps.timeline_semaphores {
            let raw = self
                .shared
                .new_timeline_semaphore("wgpu-hal device fence")?;
            super::Fence::TimelineSemaphore(raw)
        } else {
            super::Fence::FencePool(RwLock::new(super::FencePool {
                last_completed: 0,
                active: Vec::new(),
                free: Vec::new(),
            }))
        })
    }
    unsafe fn destroy_fence(&self, fence: super::Fence) {
        match fence {
            super::Fence::TimelineSemaphore(raw) => {
                unsafe { self.shared.raw.destroy_semaphore(raw, None) };
            }
            super::Fence::FencePool(pool) => {
                let super::FencePool {
                    active,
                    free,
                    last_completed: _,
                } = pool.into_inner();

                for (_, raw) in active {
                    unsafe {
                        self.shared.raw.destroy_fence(Arc::into_inner(raw).expect("Fence should have its reference count be one by the end of each function"), None)
                    };
                }
                for raw in free {
                    unsafe { self.shared.raw.destroy_fence(raw, None) };
                }
            }
        }

        self.counters.fences.sub(1);
    }
    unsafe fn get_fence_value(
        &self,
        fence: &super::Fence,
    ) -> Result<crate::FenceValue, crate::DeviceError> {
        fence.get_latest(
            &self.shared.raw,
            self.shared.extension_fns.timeline_semaphore.as_ref(),
        )
    }
    unsafe fn wait(
        &self,
        fence: &super::Fence,
        wait_value: crate::FenceValue,
        timeout: Option<Duration>,
    ) -> Result<bool, crate::DeviceError> {
        let timeout_ns = timeout
            .unwrap_or(Duration::MAX)
            .as_nanos()
            .min(u64::MAX as _) as u64;
        self.shared.wait_for_fence(fence, wait_value, timeout_ns)
    }

    unsafe fn start_graphics_debugger_capture(&self) -> bool {
        #[cfg(feature = "renderdoc")]
        {
            // Renderdoc requires us to give us the pointer that vkInstance _points to_.
            let raw_vk_instance =
                vk::Handle::as_raw(self.shared.instance.raw.handle()) as *mut *mut _;
            let raw_vk_instance_dispatch_table = unsafe { *raw_vk_instance };
            unsafe {
                self.render_doc
                    .start_frame_capture(raw_vk_instance_dispatch_table, ptr::null_mut())
            }
        }
        #[cfg(not(feature = "renderdoc"))]
        false
    }
    unsafe fn stop_graphics_debugger_capture(&self) {
        #[cfg(feature = "renderdoc")]
        {
            // Renderdoc requires us to give us the pointer that vkInstance _points to_.
            let raw_vk_instance =
                vk::Handle::as_raw(self.shared.instance.raw.handle()) as *mut *mut _;
            let raw_vk_instance_dispatch_table = unsafe { *raw_vk_instance };

            unsafe {
                self.render_doc
                    .end_frame_capture(raw_vk_instance_dispatch_table, ptr::null_mut())
            }
        }
    }

    unsafe fn pipeline_cache_get_data(&self, cache: &super::PipelineCache) -> Option<Vec<u8>> {
        let data = unsafe { self.raw_device().get_pipeline_cache_data(cache.raw) };
        data.ok()
    }

    unsafe fn get_acceleration_structure_build_sizes<'a>(
        &self,
        desc: &crate::GetAccelerationStructureBuildSizesDescriptor<'a, super::Buffer>,
    ) -> crate::AccelerationStructureBuildSizes {
        const CAPACITY: usize = 8;

        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        let (geometries, primitive_counts) = match *desc.entries {
            crate::AccelerationStructureEntries::Instances(ref instances) => {
                let instance_data = vk::AccelerationStructureGeometryInstancesDataKHR::default();

                let geometry = vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        instances: instance_data,
                    });

                (
                    smallvec::smallvec![geometry],
                    smallvec::smallvec![instances.count],
                )
            }
            crate::AccelerationStructureEntries::Triangles(ref in_geometries) => {
                let mut primitive_counts =
                    smallvec::SmallVec::<[u32; CAPACITY]>::with_capacity(in_geometries.len());
                let mut geometries = smallvec::SmallVec::<
                    [vk::AccelerationStructureGeometryKHR; CAPACITY],
                >::with_capacity(in_geometries.len());

                for triangles in in_geometries {
                    let mut triangle_data =
                        vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                            .index_type(vk::IndexType::NONE_KHR)
                            .vertex_format(conv::map_vertex_format(triangles.vertex_format))
                            .max_vertex(triangles.vertex_count)
                            .vertex_stride(triangles.vertex_stride)
                            // The vulkan spec suggests we could pass a non-zero invalid address here if fetching
                            // the real address has significant overhead, but we pass the real one to be on the
                            // safe side for now.
                            // from https://registry.khronos.org/vulkan/specs/latest/man/html/vkGetAccelerationStructureBuildSizesKHR.html
                            // > The srcAccelerationStructure, dstAccelerationStructure, and mode members
                            // > of pBuildInfo are ignored. Any VkDeviceOrHostAddressKHR or VkDeviceOrHostAddressConstKHR
                            // > members of pBuildInfo are ignored by this command, except that the hostAddress
                            // > member of VkAccelerationStructureGeometryTrianglesDataKHR::transformData will
                            // > be examined to check if it is NULL.
                            .transform_data(vk::DeviceOrHostAddressConstKHR {
                                device_address: if desc
                                    .flags
                                    .contains(wgt::AccelerationStructureFlags::USE_TRANSFORM)
                                {
                                    unsafe {
                                        ray_tracing_functions
                                            .buffer_device_address
                                            .get_buffer_device_address(
                                                &vk::BufferDeviceAddressInfo::default().buffer(
                                                    triangles
                                                        .transform
                                                        .as_ref()
                                                        .unwrap()
                                                        .buffer
                                                        .raw,
                                                ),
                                            )
                                    }
                                } else {
                                    0
                                },
                            });

                    let pritive_count = if let Some(ref indices) = triangles.indices {
                        triangle_data =
                            triangle_data.index_type(conv::map_index_format(indices.format));
                        indices.count / 3
                    } else {
                        triangles.vertex_count / 3
                    };

                    let geometry = vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR {
                            triangles: triangle_data,
                        })
                        .flags(conv::map_acceleration_structure_geometry_flags(
                            triangles.flags,
                        ));

                    geometries.push(geometry);
                    primitive_counts.push(pritive_count);
                }
                (geometries, primitive_counts)
            }
            crate::AccelerationStructureEntries::AABBs(ref in_geometries) => {
                let mut primitive_counts =
                    smallvec::SmallVec::<[u32; CAPACITY]>::with_capacity(in_geometries.len());
                let mut geometries = smallvec::SmallVec::<
                    [vk::AccelerationStructureGeometryKHR; CAPACITY],
                >::with_capacity(in_geometries.len());
                for aabb in in_geometries {
                    let aabbs_data = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                        .stride(aabb.stride);

                    let geometry = vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::AABBS)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: aabbs_data })
                        .flags(conv::map_acceleration_structure_geometry_flags(aabb.flags));

                    geometries.push(geometry);
                    primitive_counts.push(aabb.count);
                }
                (geometries, primitive_counts)
            }
        };

        let ty = match *desc.entries {
            crate::AccelerationStructureEntries::Instances(_) => {
                vk::AccelerationStructureTypeKHR::TOP_LEVEL
            }
            _ => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        };

        let geometry_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty)
            .flags(conv::map_acceleration_structure_flags(desc.flags))
            .geometries(&geometries);

        let mut raw = Default::default();
        unsafe {
            ray_tracing_functions
                .acceleration_structure
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &geometry_info,
                    &primitive_counts,
                    &mut raw,
                )
        }

        crate::AccelerationStructureBuildSizes {
            acceleration_structure_size: raw.acceleration_structure_size,
            update_scratch_size: raw.update_scratch_size,
            build_scratch_size: raw.build_scratch_size,
        }
    }

    unsafe fn get_acceleration_structure_device_address(
        &self,
        acceleration_structure: &super::AccelerationStructure,
    ) -> wgt::BufferAddress {
        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        unsafe {
            ray_tracing_functions
                .acceleration_structure
                .get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(acceleration_structure.raw),
                )
        }
    }

    unsafe fn create_acceleration_structure(
        &self,
        desc: &crate::AccelerationStructureDescriptor,
    ) -> Result<super::AccelerationStructure, crate::DeviceError> {
        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        let vk_buffer_info = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        unsafe {
            let raw_buffer = self
                .shared
                .raw
                .create_buffer(&vk_buffer_info, None)
                .map_err(super::map_host_device_oom_and_ioca_err)?;

            let requirements = self.shared.raw.get_buffer_memory_requirements(raw_buffer);

            self.error_if_would_oom_on_resource_allocation(
                gpu_allocator::MemoryLocation::GpuOnly,
                &requirements,
            )
            .inspect_err(|_| {
                self.shared.raw.destroy_buffer(raw_buffer, None);
            })?;

            let name = desc
                .label
                .unwrap_or("Unlabeled acceleration structure buffer");

            let pool = if desc.allow_compaction {
                super::MemoryPool::Transient
            } else {
                super::MemoryPool::General
            };
            let allocation = self
                .mem_allocator
                .allocate(
                    pool,
                    &gpu_allocator::vulkan::AllocationCreateDesc {
                        name,
                        requirements,
                        location: gpu_allocator::MemoryLocation::GpuOnly,
                        linear: true, // Buffers are always linear
                        allocation_scheme:
                            gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
                    },
                )
                .inspect_err(|_| {
                    self.shared.raw.destroy_buffer(raw_buffer, None);
                })?;

            self.shared
                .raw
                .bind_buffer_memory(raw_buffer, allocation.memory(), allocation.offset())
                .map_err(super::map_host_device_oom_and_ioca_err)
                .inspect_err(|_| {
                    self.shared.raw.destroy_buffer(raw_buffer, None);
                })?;

            if let Some(label) = desc.label {
                self.shared.set_object_name(raw_buffer, label);
            }

            let vk_info = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(raw_buffer)
                .offset(0)
                .size(desc.size)
                .ty(conv::map_acceleration_structure_format(desc.format));

            let raw_acceleration_structure = ray_tracing_functions
                .acceleration_structure
                .create_acceleration_structure(&vk_info, None)
                .map_err(super::map_host_oom_and_ioca_err)
                .inspect_err(|_| {
                    self.shared.raw.destroy_buffer(raw_buffer, None);
                })?;

            if let Some(label) = desc.label {
                self.shared
                    .set_object_name(raw_acceleration_structure, label);
            }

            let pool = if desc.allow_compaction {
                let vk_info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                    .query_count(1);

                let raw = self
                    .shared
                    .raw
                    .create_query_pool(&vk_info, None)
                    .map_err(super::map_host_device_oom_err)
                    .inspect_err(|_| {
                        ray_tracing_functions
                            .acceleration_structure
                            .destroy_acceleration_structure(raw_acceleration_structure, None);
                        self.shared.raw.destroy_buffer(raw_buffer, None);
                    })?;
                Some(raw)
            } else {
                None
            };

            Ok(super::AccelerationStructure {
                raw: raw_acceleration_structure,
                buffer: raw_buffer,
                allocation,
                compacted_size_query: pool,
            })
        }
    }

    unsafe fn destroy_acceleration_structure(
        &self,
        acceleration_structure: super::AccelerationStructure,
    ) {
        let ray_tracing_functions = self
            .shared
            .extension_fns
            .ray_tracing
            .as_ref()
            .expect("Feature `RAY_TRACING` not enabled");

        unsafe {
            ray_tracing_functions
                .acceleration_structure
                .destroy_acceleration_structure(acceleration_structure.raw, None);
            self.shared
                .raw
                .destroy_buffer(acceleration_structure.buffer, None);
            let result = self.mem_allocator.free(acceleration_structure.allocation);
            if let Err(err) = result {
                log::warn!("Failed to free buffer acceleration structure: {err}");
            }
            if let Some(query) = acceleration_structure.compacted_size_query {
                self.shared.raw.destroy_query_pool(query, None)
            }
        }
    }

    fn get_internal_counters(&self) -> wgt::HalCounters {
        self.counters
            .memory_allocations
            .set(self.shared.memory_allocations_counter.read());

        self.counters.as_ref().clone()
    }

    fn generate_allocator_report(&self) -> Option<wgt::AllocatorReport> {
        Some(self.mem_allocator.generate_report())
    }

    fn tlas_instance_to_bytes(&self, instance: TlasInstance, to_extend: &mut Vec<u8>) {
        const MAX_U24: u32 = (1u32 << 24u32) - 1u32;
        let temp = RawTlasInstance {
            transform: instance.transform,
            custom_data_and_mask: (instance.custom_data & MAX_U24)
                | (u32::from(instance.mask) << 24),
            shader_binding_table_record_offset_and_flags: (instance
                .pipeline_intersection_data_offset
                & MAX_U24)
                | (conv::map_acceleration_structure_instance_flags(&instance.flags).as_raw() << 24),
            acceleration_structure_reference: instance.blas_address,
        };
        to_extend.extend_from_slice(bytemuck::bytes_of(&temp))
    }

    fn check_if_oom(&self) -> Result<(), crate::DeviceError> {
        let Some(threshold) = self
            .shared
            .instance
            .memory_budget_thresholds
            .for_device_loss
        else {
            return Ok(());
        };

        let Some(memory_properties) = self.get_memory_properties() else {
            return Ok(());
        };

        for i in 0..memory_properties.heaps().len() {
            let heap_usage = memory_properties.heap_usage()[i];
            let heap_budget = memory_properties.heap_budget()[i];

            if heap_usage >= heap_budget / 100 * threshold as u64 {
                return Err(crate::DeviceError::OutOfMemory);
            }
        }

        Ok(())
    }
}

impl super::DeviceShared {
    pub(super) fn new_binary_semaphore(
        &self,
        name: &str,
    ) -> Result<vk::Semaphore, crate::DeviceError> {
        unsafe {
            let semaphore = self
                .raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .map_err(super::map_host_device_oom_err)?;

            if !self
                .instance
                .flags
                .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS)
            {
                self.set_object_name(semaphore, name);
            }

            Ok(semaphore)
        }
    }

    /// Creates a timeline semaphore with an initial value of 0.
    pub(super) fn new_timeline_semaphore(
        &self,
        name: &str,
    ) -> Result<vk::Semaphore, crate::DeviceError> {
        let mut type_info =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let semaphore = unsafe { self.raw.create_semaphore(&info, None) }
            .map_err(super::map_host_device_oom_err)?;
        unsafe { self.set_object_name(semaphore, name) };
        Ok(semaphore)
    }

    /// Imports a shared D3D11/D3D12 fence (an `ID3D11Fence`/`ID3D12Fence` NT handle) into an
    /// existing timeline `semaphore`, so the same monotonic counter is visible to both APIs.
    ///
    /// # Safety
    ///
    /// - `handle` must be a valid shared NT handle to an `ID3D11Fence`/`ID3D12Fence`.
    /// - `semaphore` must be a timeline semaphore with no pending operations.
    #[cfg(windows)]
    pub(super) unsafe fn import_timeline_semaphore_d3d12_fence(
        &self,
        semaphore: vk::Semaphore,
        handle: windows::Win32::Foundation::HANDLE,
    ) -> Result<(), crate::DeviceError> {
        let ext = self
            .extension_fns
            .external_semaphore_win32
            .as_ref()
            .ok_or_else(|| {
                log::error!("Vulkan driver does not support VK_KHR_external_semaphore_win32");
                crate::DeviceError::Unexpected
            })?;

        let import_info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
            .semaphore(semaphore)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE)
            .handle(handle.0 as _);

        unsafe { ext.import_semaphore_win32_handle(&import_info) }
            .map_err(super::map_host_device_oom_err)?;
        Ok(())
    }
    pub(super) fn wait_for_fence(
        &self,
        fence: &super::Fence,
        wait_value: crate::FenceValue,
        timeout_ns: u64,
    ) -> Result<bool, crate::DeviceError> {
        profiling::scope!("Device::wait");
        match *fence {
            super::Fence::TimelineSemaphore(raw) => {
                let semaphores = [raw];
                let values = [wait_value];
                let vk_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&semaphores)
                    .values(&values);
                let result = match self.extension_fns.timeline_semaphore {
                    Some(super::ExtensionFn::Extension(ref ext)) => unsafe {
                        ext.wait_semaphores(&vk_info, timeout_ns)
                    },
                    Some(super::ExtensionFn::Promoted) => unsafe {
                        self.raw.wait_semaphores(&vk_info, timeout_ns)
                    },
                    None => unreachable!(),
                };
                match result {
                    Ok(()) => Ok(true),
                    Err(vk::Result::TIMEOUT) => Ok(false),
                    Err(other) => Err(super::map_host_device_oom_and_lost_err(other)),
                }
            }
            super::Fence::FencePool(ref pool) => {
                let pool = pool.read();
                let super::FencePool {
                    last_completed,
                    ref active,
                    free: _,
                } = *pool;
                if wait_value <= last_completed {
                    Ok(true)
                } else {
                    match active.iter().find(|&&(value, _)| value >= wait_value) {
                        Some((_, fence)) => {
                            // clone to show we are using this fence while the pool is unlocked.
                            let fence = fence.clone();
                            drop(pool);
                            match unsafe {
                                self.raw.wait_for_fences(
                                    core::slice::from_ref(&fence),
                                    true,
                                    timeout_ns,
                                )
                            } {
                                Ok(()) => Ok(true),
                                Err(vk::Result::TIMEOUT) => Ok(false),
                                Err(other) => Err(super::map_host_device_oom_and_lost_err(other)),
                            }
                        }
                        None => {
                            crate::hal_usage_error(format!(
                                "no signals reached value {wait_value}"
                            ));
                        }
                    }
                }
            }
        }
    }
}

/// Parameters for creating a [`vk::Image`], computed by [`super::Device::vk_image_params`].
struct VkImageParams {
    flags: vk::ImageCreateFlags,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    /// Contents of `VkImageFormatListCreateInfo`, if non-empty.
    view_formats: Vec<vk::Format>,
}

struct ImageWithoutMemory {
    raw: vk::Image,
    requirements: vk::MemoryRequirements,
}

/// Whether `entry` is a storage buffer whose size shaders may need for
/// [`super::Workarounds::BUFFER_SIZES_IN_PUSH_CONSTANTS`].
/// Assigns each sized storage buffer of a pipeline layout a `u32` slot after the
/// immediates, in bind group and binding order. Storage buffers that don't fit in
/// `max_push_constants_size` get no slot and keep using `OpArrayLength`.
fn buffer_sizes_layout(
    immediate_size: u32,
    max_push_constants_size: u32,
    bind_groups: &[&[wgt::BindGroupLayoutEntry]],
) -> super::BufferSizesLayout {
    let base = immediate_size.next_multiple_of(4);
    let available = (max_push_constants_size.saturating_sub(base) / 4) as usize;
    let mut offsets = BTreeMap::new();
    let mut groups = Vec::with_capacity(bind_groups.len());
    let mut slot = 0usize;
    let mut dropped = 0usize;
    for (group, entries) in bind_groups.iter().enumerate() {
        let first_slot = slot;
        for entry in entries
            .iter()
            .filter(|entry| is_sized_storage_buffer(entry))
        {
            if slot == available {
                dropped += 1;
                continue;
            }
            offsets.insert(
                naga::ResourceBinding {
                    group: group as u32,
                    binding: entry.binding,
                },
                base + 4 * slot as u32,
            );
            slot += 1;
        }
        groups.push((base + 4 * first_slot as u32, slot - first_slot));
    }
    if dropped != 0 {
        log::warn!(
            "{dropped} storage buffers of a pipeline layout have no room for their size in \
             push constants and use OpArrayLength, which can crash Adreno 5xx drivers"
        );
    }
    super::BufferSizesLayout {
        naga: naga::back::spv::BufferSizes {
            push_constant_size: base + 4 * slot as u32,
            offsets,
        },
        groups,
    }
}

fn is_sized_storage_buffer(entry: &wgt::BindGroupLayoutEntry) -> bool {
    entry.count.is_none()
        && matches!(
            entry.ty,
            wgt::BindingType::Buffer {
                ty: wgt::BufferBindingType::Storage { .. },
                ..
            }
        )
}

#[cfg(test)]
mod tests {
    use super::buffer_sizes_layout;

    fn entry(binding: u32, ty: wgt::BindingType) -> wgt::BindGroupLayoutEntry {
        wgt::BindGroupLayoutEntry {
            binding,
            visibility: wgt::ShaderStages::all(),
            ty,
            count: None,
        }
    }

    fn storage(binding: u32) -> wgt::BindGroupLayoutEntry {
        entry(
            binding,
            wgt::BindingType::Buffer {
                ty: wgt::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        )
    }

    fn uniform(binding: u32) -> wgt::BindGroupLayoutEntry {
        entry(
            binding,
            wgt::BindingType::Buffer {
                ty: wgt::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        )
    }

    fn offset(layout: &super::super::BufferSizesLayout, group: u32, binding: u32) -> Option<u32> {
        layout
            .naga
            .offsets
            .get(&naga::ResourceBinding { group, binding })
            .copied()
    }

    #[test]
    fn buffer_size_slots_follow_immediates_in_binding_order() {
        let group0 = [storage(0), uniform(1), storage(3)];
        let group1 = [uniform(0)];
        let group2 = [storage(2)];
        let layout = buffer_sizes_layout(6, 128, &[&group0, &group1, &group2]);
        assert_eq!(offset(&layout, 0, 0), Some(8));
        assert_eq!(offset(&layout, 0, 1), None);
        assert_eq!(offset(&layout, 0, 3), Some(12));
        assert_eq!(offset(&layout, 2, 2), Some(16));
        assert_eq!(layout.groups, [(8, 2), (16, 0), (16, 1)]);
        assert_eq!(layout.naga.push_constant_size, 20);
    }

    #[test]
    fn buffer_size_slots_keep_offsets_across_layouts() {
        let group0 = [storage(0), storage(1)];
        let short = buffer_sizes_layout(0, 128, &[&group0]);
        let long = buffer_sizes_layout(0, 128, &[&group0, &[storage(0)]]);
        assert_eq!(short.groups[0], long.groups[0]);
        assert_eq!(offset(&short, 0, 1), offset(&long, 0, 1));
    }

    #[test]
    fn buffer_size_slots_stop_at_push_constant_limit() {
        let group0 = [storage(0), storage(1), storage(2)];
        let layout = buffer_sizes_layout(8, 16, &[&group0, &[storage(0)]]);
        assert_eq!(offset(&layout, 0, 0), Some(8));
        assert_eq!(offset(&layout, 0, 1), Some(12));
        assert_eq!(offset(&layout, 0, 2), None);
        assert_eq!(offset(&layout, 1, 0), None);
        assert_eq!(layout.groups, [(8, 2), (16, 0)]);
        assert_eq!(layout.naga.push_constant_size, 16);
    }
}
