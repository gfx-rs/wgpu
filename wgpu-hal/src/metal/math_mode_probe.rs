//! One-off diagnostic: which compile options let a float-atomic kernel build a pipeline?
//! Run with `cargo test -p wgpu-hal --features metal math_mode_probe -- --nocapture`.

use alloc::{
    format,
    string::{String, ToString},
};

use objc2::{available, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLMathMode,
};

const ATOMIC_FLOAT: &str = r#"
#include <metal_stdlib>
using metal::uint;
kernel void k(device metal::atomic<float>* out [[buffer(0)]]) {
    metal::atomic_store_explicit(out, 0.0, metal::memory_order_relaxed);
    metal::atomic_fetch_add_explicit(out, -0.5, metal::memory_order_relaxed);
    metal::atomic_fetch_add_explicit(out, 1.75, metal::memory_order_relaxed);
}
"#;

const ATOMIC_UINT: &str = r#"
#include <metal_stdlib>
using metal::uint;
kernel void k(device metal::atomic_uint* out [[buffer(0)]]) {
    metal::atomic_fetch_add_explicit(out, 1u, metal::memory_order_relaxed);
}
"#;

const PLAIN_FLOAT: &str = r#"
#include <metal_stdlib>
using metal::uint;
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = out[i] * 1.75 + metal::sqrt(out[i]);
}
"#;

#[derive(Clone, Copy, Debug)]
enum Math {
    Unset,
    Fast,
    Relaxed,
    Safe,
    LegacyFastFalse,
    LegacyFastTrue,
}

fn describe(error: &objc2_foundation::NSError) -> String {
    format!(
        "code={} domain={} desc={:?} reason={:?} userInfo={:?}",
        error.code(),
        error.domain(),
        error.localizedDescription().to_string(),
        error.localizedFailureReason().map(|s| s.to_string()),
        error.userInfo(),
    )
}

fn attempt(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
    version: MTLLanguageVersion,
    math: Math,
    invariance: bool,
) -> String {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(version);
    options.setPreserveInvariance(invariance);
    #[allow(deprecated)]
    match math {
        Math::Unset => {}
        Math::Fast => {
            if available!(macos = 15.0) {
                options.setMathMode(MTLMathMode::Fast)
            }
        }
        Math::Relaxed => {
            if available!(macos = 15.0) {
                options.setMathMode(MTLMathMode::Relaxed)
            }
        }
        Math::Safe => {
            if available!(macos = 15.0) {
                options.setMathMode(MTLMathMode::Safe)
            }
        }
        Math::LegacyFastFalse => options.setFastMathEnabled(false),
        Math::LegacyFastTrue => options.setFastMathEnabled(true),
    }
    let library = match device.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options)) {
        Ok(library) => library,
        Err(error) => return format!("LIBRARY FAILED: {}", describe(&error)),
    };
    let Some(function) = library.newFunctionWithName(&NSString::from_str("k")) else {
        return "FUNCTION MISSING".into();
    };
    match device.newComputePipelineStateWithFunction_error(&function) {
        Ok(_) => "ok".into(),
        Err(error) => format!("PIPELINE FAILED: {}", describe(&error)),
    }
}

#[test]
fn math_mode_probe() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        println!("PROBE: no Metal device");
        return;
    };
    println!("PROBE device: {}", device.name());
    println!(
        "PROBE sw_vers: {:?}",
        std::process::Command::new("sw_vers").output().map(|o| String::from_utf8_lossy(&o.stdout).replace('\n', " | "))
    );
    let versions = [
        ("3.0", MTLLanguageVersion::Version3_0),
        ("3.1", MTLLanguageVersion::Version3_1),
        ("3.2", MTLLanguageVersion::Version3_2),
        ("4.0", MTLLanguageVersion::Version4_0),
    ];
    let maths = [
        Math::Unset,
        Math::Fast,
        Math::Relaxed,
        Math::Safe,
        Math::LegacyFastFalse,
        Math::LegacyFastTrue,
    ];
    for (kernel_name, source) in [
        ("atomic_float", ATOMIC_FLOAT),
        ("atomic_uint", ATOMIC_UINT),
        ("plain_float", PLAIN_FLOAT),
    ] {
        for (version_name, version) in versions {
            for math in maths {
                for invariance in [true, false] {
                    if let Ok(only) = std::env::var("PROBE_ONLY") {
                        if only != format!("{kernel_name},{version_name},{math:?},{invariance}") {
                            continue;
                        }
                    }
                    let result = attempt(&device, source, version, math, invariance);
                    println!(
                        "PROBE {kernel_name:12} msl={version_name} math={math:?} invariance={invariance}: {result}"
                    );
                }
            }
        }
    }
}
