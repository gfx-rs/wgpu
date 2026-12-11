use alloc::{borrow::Cow, format};

use alloc::sync::Arc;

#[cfg(feature = "experimental-ray-queries")]
use wgpu_core::device::{Device, MissingFeatures};
use wgpu_core_remote_types::DeviceDescriptor;
use wgpu_core_remote_types::Label;
use wgpu_core_remote_types::RequestAdapterOptions;
use wgpu_core_remote_types::RequestDeviceError;
use wgt::Backends;

use crate::global::Global;
use crate::hub::Hub;
use crate::id::{AdapterId, DeviceId, QueueId};

#[cfg(feature = "experimental-ray-queries")]
fn experimental_ray_queries_enabled(instance_flags: wgt::InstanceFlags) -> bool {
    instance_flags.contains(wgt::InstanceFlags::ALLOW_EXPERIMENTAL_RAY_QUERY)
}

impl Global {
    #[cfg(feature = "experimental-ray-queries")]
    pub(super) fn experimental_ray_queries_enabled(&self) -> bool {
        experimental_ray_queries_enabled(self.instance.flags)
    }

    #[cfg(feature = "experimental-ray-queries")]
    pub(super) fn require_experimental_ray_queries(
        &self,
        device: &Device,
    ) -> Result<(), MissingFeatures> {
        let feature = wgt::Features::EXPERIMENTAL_RAY_QUERY;
        if !self.experimental_ray_queries_enabled() {
            return Err(MissingFeatures(feature));
        }
        device.require_features(feature)
    }

    pub fn request_adapter(
        &self,
        desc: &RequestAdapterOptions,
        apply_limit_buckets: bool,
        backends: Backends,
        id_in: AdapterId,
    ) -> Result<AdapterId, wgt::RequestAdapterError> {
        let mut hub = self.hub.borrow_mut();
        let desc = wgt::RequestAdapterOptions {
            power_preference: desc.power_preference,
            force_fallback_adapter: desc.force_fallback_adapter,
            compatible_surface: None,
            apply_limit_buckets,
        };
        let adapter = self.instance.request_adapter(&desc, backends)?;
        let id = hub.adapters.assign(id_in, adapter);
        Ok(id)
    }

    /// Create an adapter from a HAL adapter.
    ///
    /// The HAL adapter may be obtained e.g. by calling `enumerate_adapters` on
    /// the HAL directly.
    ///
    /// If [limit bucketing][lt] is desired, [`wgpu_core::limits::apply_limit_buckets`]
    /// should be called with the HAL adapter before calling this function.
    ///
    /// # Safety
    ///
    /// `hal_adapter` must be created from this global internal instance handle.
    ///
    /// [lt]: wgpu_core::limits#Limit-bucketing
    pub unsafe fn create_adapter_from_hal(
        &self,
        hal_adapter: hal::DynExposedAdapter,
        id_in: AdapterId,
    ) -> AdapterId {
        let mut hub = self.hub.borrow_mut();
        hub.adapters.assign(id_in, unsafe {
            self.instance.create_adapter_from_hal(hal_adapter)
        })
    }

    pub fn adapter_get_info(&self, adapter_id: AdapterId) -> wgt::AdapterInfo {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter.get_info()
    }

    pub fn adapter_get_texture_format_features(
        &self,
        adapter_id: AdapterId,
        format: wgt::TextureFormat,
    ) -> wgt::TextureFormatFeatures {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter.get_texture_format_features(format)
    }

    pub fn adapter_features(&self, adapter_id: AdapterId) -> wgt::Features {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        let features = adapter.features();
        #[cfg(feature = "experimental-ray-queries")]
        if self.experimental_ray_queries_enabled() {
            return features;
        }
        features.difference(wgt::Features::EXPERIMENTAL_RAY_QUERY)
    }

    pub fn adapter_limits(&self, adapter_id: AdapterId) -> wgt::Limits {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter.limits()
    }

    pub fn adapter_downlevel_capabilities(
        &self,
        adapter_id: AdapterId,
    ) -> wgt::DownlevelCapabilities {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter.downlevel_capabilities()
    }

    pub fn adapter_get_presentation_timestamp(
        &self,
        adapter_id: AdapterId,
    ) -> wgt::PresentationTimestamp {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter.get_presentation_timestamp()
    }

    pub fn adapter_cooperative_matrix_properties(
        &self,
        adapter_id: AdapterId,
    ) -> Vec<wgt::CooperativeMatrixProperties> {
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter.cooperative_matrix_properties()
    }

    pub fn adapter_remove(&self, adapter_id: AdapterId) -> Arc<wgpu_core::instance::Adapter> {
        let mut hub = self.hub.borrow_mut();
        hub.adapters.remove(adapter_id)
    }
}

fn map_request_device_error(err: wgpu_core::instance::RequestDeviceError) -> RequestDeviceError {
    match err {
        e @ wgpu_core::instance::RequestDeviceError::LimitsExceeded(_) => {
            RequestDeviceError::FailedLimit(e.to_string())
        }
        e @ wgpu_core::instance::RequestDeviceError::UnsupportedFeature(_) => {
            RequestDeviceError::UnsupportedFeature(e.to_string())
        }
        e => RequestDeviceError::Other(e.to_string()),
    }
}

/// Accepts a `DeviceDescriptor` from the content process
/// and accepts other parameters from trusted process.
pub fn map_device_descriptor<'a>(
    desc: &'a DeviceDescriptor<'a>,
    trace: wgt::Trace,
    additional_features: wgt::Features,
    instance_flags: wgt::InstanceFlags,
) -> Result<wgt::DeviceDescriptor<Label<'a>>, RequestDeviceError> {
    // Validate requested features against trusted browser policy.
    let allowed_features =
        wgt::FeaturesWebGPU::all().difference(wgt::FeaturesWebGPU::EXPERIMENTAL_RAY_QUERY);
    #[cfg(feature = "experimental-ray-queries")]
    let allowed_features = if experimental_ray_queries_enabled(instance_flags) {
        wgt::FeaturesWebGPU::all()
    } else {
        allowed_features
    };
    #[cfg(not(feature = "experimental-ray-queries"))]
    let _ = instance_flags;
    let disallowed_features = desc.required_features.difference(allowed_features);
    if !disallowed_features.is_empty() {
        return Err(RequestDeviceError::UnsupportedFeature(format!(
            "Requested features are disabled by browser policy: {disallowed_features:?}"
        )));
    }
    let required_features = wgt::Features::from(desc.required_features)
        | additional_features.difference(wgt::Features::EXPERIMENTAL_RAY_QUERY);
    let experimental_features = wgt::ExperimentalFeatures::disabled();
    #[cfg(feature = "experimental-ray-queries")]
    let experimental_features = if desc
        .required_features
        .contains(wgt::FeaturesWebGPU::EXPERIMENTAL_RAY_QUERY)
    {
        // Browser policy above authorizes this experimental device.
        unsafe { wgt::ExperimentalFeatures::enabled() }
    } else {
        experimental_features
    };
    Ok(wgt::DeviceDescriptor {
        label: desc.label.as_ref().map(|l| Cow::Borrowed(l.as_ref())),
        required_features,
        required_limits: desc.required_limits.clone(),
        default_queue: wgt::QueueDescriptor {
            label: desc
                .default_queue
                .label
                .as_ref()
                .map(|l| Cow::Borrowed(l.as_ref())),
        },
        experimental_features,
        memory_hints: wgt::MemoryHints::MemoryUsage,
        trace,
    })
}

impl Global {
    pub fn adapter_request_device(
        &self,
        adapter_id: AdapterId,
        desc: &DeviceDescriptor,
        trace: wgt::Trace,
        additional_features: wgt::Features,
        device_id_in: DeviceId,
        queue_id_in: QueueId,
    ) -> Result<(DeviceId, QueueId), RequestDeviceError> {
        let mut hub = self.hub.borrow_mut();
        let Hub {
            adapters,
            devices,
            queues,
            ..
        } = &mut *hub;

        let adapter = adapters.get(adapter_id);
        let desc = map_device_descriptor(desc, trace, additional_features, self.instance.flags)?;
        let (device, queue) = adapter
            .request_device(&desc)
            .map_err(map_request_device_error)?;

        let device_id = devices.assign(device_id_in, device);

        let queue_id = queues.assign(queue_id_in, queue);

        Ok((device_id, queue_id))
    }

    pub fn adapter_validate_device_descriptor<'a>(
        &self,
        adapter_id: AdapterId,
        desc: &mut wgt::DeviceDescriptor<Label<'a>>,
    ) -> Result<(), RequestDeviceError> {
        self.validate_ray_query_device_features(desc.required_features)?;
        let hub = self.hub.borrow();
        let adapter = hub.adapters.get(adapter_id);
        adapter
            .validate_device_descriptor(desc)
            .map_err(map_request_device_error)
    }

    /// # Safety
    ///
    /// - `hal_device` must be created from `adapter_id` or its internal handle.
    /// - `desc` must be a subset of `hal_device` features and limits.
    pub unsafe fn create_device_from_hal<'a>(
        &self,
        adapter_id: AdapterId,
        hal_device: hal::DynOpenDevice,
        desc: &wgt::DeviceDescriptor<Label<'a>>,
        device_id_in: DeviceId,
        queue_id_in: QueueId,
    ) -> Result<(DeviceId, QueueId), RequestDeviceError> {
        self.validate_ray_query_device_features(desc.required_features)?;
        let mut hub = self.hub.borrow_mut();
        let Hub {
            adapters,
            devices,
            queues,
            ..
        } = &mut *hub;

        let adapter = adapters.get(adapter_id);
        let (device, queue) = unsafe { adapter.create_device_and_queue_from_hal(hal_device, desc) }
            .map_err(map_request_device_error)?;

        let device_id = devices.assign(device_id_in, device);

        let queue_id = queues.assign(queue_id_in, queue);

        Ok((device_id, queue_id))
    }

    fn validate_ray_query_device_features(
        &self,
        features: wgt::Features,
    ) -> Result<(), RequestDeviceError> {
        #[cfg(feature = "experimental-ray-queries")]
        if self.experimental_ray_queries_enabled() {
            return Ok(());
        }
        if features.contains(wgt::Features::EXPERIMENTAL_RAY_QUERY) {
            return Err(RequestDeviceError::UnsupportedFeature(format!(
                "Requested features are disabled by browser policy: {:?}",
                wgt::FeaturesWebGPU::EXPERIMENTAL_RAY_QUERY
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_query_request_requires_build_feature_and_instance_permission() {
        let desc = DeviceDescriptor {
            required_features: wgt::FeaturesWebGPU::EXPERIMENTAL_RAY_QUERY,
            ..Default::default()
        };
        let map =
            |flags| map_device_descriptor(&desc, wgt::Trace::Off, wgt::Features::empty(), flags);

        assert!(matches!(
            map(wgt::InstanceFlags::empty()),
            Err(RequestDeviceError::UnsupportedFeature(_))
        ));

        let result = map(wgt::InstanceFlags::ALLOW_EXPERIMENTAL_RAY_QUERY);
        #[cfg(feature = "experimental-ray-queries")]
        {
            let mapped = result.unwrap();
            assert!(mapped
                .required_features
                .contains(wgt::Features::EXPERIMENTAL_RAY_QUERY));
            assert!(mapped.experimental_features.is_enabled());
        }
        #[cfg(not(feature = "experimental-ray-queries"))]
        assert!(matches!(
            result,
            Err(RequestDeviceError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn additional_features_cannot_opt_in_to_ray_queries() {
        let desc = DeviceDescriptor::default();
        let mapped = map_device_descriptor(
            &desc,
            wgt::Trace::Off,
            wgt::Features::EXPERIMENTAL_RAY_QUERY | wgt::Features::CLEAR_TEXTURE,
            wgt::InstanceFlags::ALLOW_EXPERIMENTAL_RAY_QUERY,
        )
        .unwrap();

        assert_eq!(mapped.required_features, wgt::Features::CLEAR_TEXTURE);
        assert!(!mapped.experimental_features.is_enabled());
    }
}
