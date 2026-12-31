use windows::Win32::{Foundation, Graphics::Dxgi};

pub(crate) trait HResult<O> {
    fn into_device_result(self, description: &str) -> Result<O, crate::DeviceError>;
    /// Like [`HResult::into_device_result`], except that only device removal
    /// is a device error. Any other failure, including out of memory, fails
    /// the pipeline and leaves the device usable.
    #[cfg(dx12)]
    fn into_pipeline_result(
        self,
        description: &str,
        stages: wgt::ShaderStages,
    ) -> Result<O, crate::PipelineError>;
}
impl<T> HResult<T> for windows::core::Result<T> {
    fn into_device_result(self, description: &str) -> Result<T, crate::DeviceError> {
        self.map_err(|err| device_error(&err, description))
    }

    #[cfg(dx12)]
    fn into_pipeline_result(
        self,
        description: &str,
        stages: wgt::ShaderStages,
    ) -> Result<T, crate::PipelineError> {
        self.map_err(|err| match err.code() {
            Dxgi::DXGI_ERROR_DEVICE_RESET | Dxgi::DXGI_ERROR_DEVICE_REMOVED => {
                device_error(&err, description).into()
            }
            _ => {
                crate::PipelineError::Linkage(stages, alloc::format!("{description} failed: {err}"))
            }
        })
    }
}

fn device_error(err: &windows::core::Error, description: &str) -> crate::DeviceError {
    #![allow(unreachable_code)]

    log::error!("{description} failed: {err}");

    match err.code() {
        Foundation::E_OUTOFMEMORY => crate::DeviceError::OutOfMemory,
        Dxgi::DXGI_ERROR_DEVICE_RESET | Dxgi::DXGI_ERROR_DEVICE_REMOVED => {
            #[cfg(feature = "device_lost_panic")]
            panic!("{description} failed: Device lost ({err})");
            crate::DeviceError::Lost
        }
        _ => {
            #[cfg(feature = "unexpected_error_panic")]
            panic!("{description} failed: {err}");
            crate::DeviceError::Unexpected
        }
    }
}
