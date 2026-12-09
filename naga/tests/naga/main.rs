mod example_wgsl;
mod snapshots;
mod spirv_capabilities;
mod spirv_debug_info;
mod spirv_layout;
mod spirv_matrix_parameters;
mod spirv_roundtrip;
mod validation;
mod wgsl_errors;

#[cfg(all(feature = "wgsl-in", spv_out))]
#[track_caller]
pub(crate) fn validate_spirv_words(words: &[u32], environment: &str, context: &str) {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let mut child = Command::new("spirv-val")
        .args(["--target-env", environment])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect(
            "Failed to execute spirv-val. It can be installed \
            by installing the Vulkan SDK and adding it to your path.",
        );
    let write_result = {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(bytemuck::cast_slice(words))
    };
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{context}: {}",
        String::from_utf8_lossy(&output.stderr),
    );
    if let Err(err) = write_result {
        panic!("{context}: failed to write SPIR-V module to spirv-val stdin: {err}");
    }
}
