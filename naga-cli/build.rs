//! Links an installed SPIRV-Tools when the `static-spirv-tools` feature is enabled.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=SPIRV_TOOLS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    // mach-dxcompiler needs libc++ but does not link it.
    if env::var_os("CARGO_FEATURE_STATIC_DXC").is_some()
        && env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos"
    {
        println!("cargo:rustc-link-lib=c++");
    }
    if env::var_os("CARGO_FEATURE_STATIC_SPIRV_TOOLS").is_none() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let lib_dir = env::var_os("SPIRV_TOOLS_LIB_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("VULKAN_SDK").map(|sdk| {
                let sdk = PathBuf::from(sdk);
                if target_os == "windows" {
                    sdk.join("Lib")
                } else {
                    sdk.join("lib")
                }
            })
        })
        .unwrap_or_else(|| {
            panic!(
                "the `static-spirv-tools` feature needs the SPIRV-Tools static libraries: set \
                 SPIRV_TOOLS_LIB_DIR to their directory, or VULKAN_SDK to a Vulkan SDK"
            )
        });

    let (prefix, suffix) = if env::var("CARGO_CFG_TARGET_ENV").unwrap() == "msvc" {
        ("", ".lib")
    } else {
        ("lib", ".a")
    };
    for lib in ["SPIRV-Tools-opt", "SPIRV-Tools"] {
        let file = lib_dir.join(format!("{prefix}{lib}{suffix}"));
        if !file.exists() {
            panic!(
                "`static-spirv-tools`: {} not found (set SPIRV_TOOLS_LIB_DIR or VULKAN_SDK)",
                file.display()
            );
        }
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=SPIRV-Tools-opt");
    println!("cargo:rustc-link-lib=static=SPIRV-Tools");
    match target_os.as_str() {
        "macos" | "ios" => println!("cargo:rustc-link-lib=c++"),
        "windows" => {}
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }
}
