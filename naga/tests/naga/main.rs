mod example_wgsl;
mod snapshots;
mod spirv_capabilities;
mod spirv_debug_info;
mod spirv_layout;
mod spirv_logical_copy;
mod spirv_roundtrip;
mod validation;
mod wgsl_errors;

#[cfg(any(feature = "spv-in", all(feature = "wgsl-in", spv_out)))]
#[track_caller]
pub(crate) fn validate_spirv_words(words: &[u32], environment: &str, context: &str) {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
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
        stdin.write_all(&bytes)
    };
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{context}: {}",
        String::from_utf8_lossy(&output.stderr),
    );
    write_result.unwrap_or_else(|err| {
        panic!("{context}: failed to write SPIR-V module to spirv-val stdin: {err}")
    });
}
