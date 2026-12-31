//! Sets the `static_dxc` and `static_spirv_tools` cfgs, and links an installed SPIRV-Tools.
//!
//! Workspace builds with `--all-features` (CI, `cargo xtask test`) enable both features on
//! every target, so each one falls back to the external tools where it cannot be linked.

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(static_dxc)");
    println!("cargo::rustc-check-cfg=cfg(static_spirv_tools)");
    println!("cargo:rerun-if-env-changed=SPIRV_TOOLS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if env::var_os("CARGO_FEATURE_STATIC_DXC").is_some() {
        if mach_dxcompiler_target(&target_os, &target_arch, &target_env) {
            println!("cargo:rustc-cfg=static_dxc");
            // mach-dxcompiler needs libc++ but does not link it.
            if target_os == "macos" {
                println!("cargo:rustc-link-lib=c++");
            }
        } else {
            println!(
                "cargo:warning=`static-dxc` is not available for this target; `--dxc` will \
                 use a `dxc` executable"
            );
        }
    }

    if env::var_os("CARGO_FEATURE_STATIC_SPIRV_TOOLS").is_some() {
        match spirv_tools_lib_dir(&target_os, &target_env) {
            Some(lib_dir) => link_spirv_tools(&lib_dir, &target_os),
            None => println!(
                "cargo:warning=`static-spirv-tools`: SPIRV-Tools static libraries not found (set \
                 SPIRV_TOOLS_LIB_DIR, or VULKAN_SDK when building for the host); the SPIR-V \
                 tool hooks will use the executables"
            ),
        }
    }
}

/// The targets mach-dxcompiler publishes prebuilt libraries for.
///
/// Keep in sync with the target-specific `mach-dxcompiler-rs` dependency in Cargo.toml.
fn mach_dxcompiler_target(os: &str, arch: &str, env: &str) -> bool {
    match (os, arch) {
        ("linux", "x86_64" | "aarch64") => matches!(env, "gnu" | "musl"),
        ("windows", "x86_64") => matches!(env, "gnu" | "msvc"),
        ("windows", "aarch64") => env == "gnu",
        ("macos", "x86_64" | "aarch64") => true,
        _ => false,
    }
}

/// `SPIRV_TOOLS_LIB_DIR` must hold the libraries when set. The Vulkan SDK only has libraries
/// for the host, so it is used only when building for the host.
fn spirv_tools_lib_dir(target_os: &str, target_env: &str) -> Option<PathBuf> {
    if let Some(dir) = env::var_os("SPIRV_TOOLS_LIB_DIR") {
        let dir = PathBuf::from(dir);
        if let Some(missing) = missing_lib(&dir, target_env) {
            panic!(
                "`static-spirv-tools`: {} not found in SPIRV_TOOLS_LIB_DIR",
                missing.display()
            );
        }
        return Some(dir);
    }
    if env::var("TARGET").ok() != env::var("HOST").ok() {
        return None;
    }
    let sdk = PathBuf::from(env::var_os("VULKAN_SDK")?);
    let dir = sdk.join(if target_os == "windows" { "Lib" } else { "lib" });
    missing_lib(&dir, target_env).is_none().then_some(dir)
}

fn missing_lib(dir: &Path, target_env: &str) -> Option<PathBuf> {
    let (prefix, suffix) = if target_env == "msvc" {
        ("", ".lib")
    } else {
        ("lib", ".a")
    };
    ["SPIRV-Tools-opt", "SPIRV-Tools"]
        .into_iter()
        .map(|lib| dir.join(format!("{prefix}{lib}{suffix}")))
        .find(|file| !file.exists())
}

fn link_spirv_tools(lib_dir: &Path, target_os: &str) {
    println!("cargo:rustc-cfg=static_spirv_tools");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=SPIRV-Tools-opt");
    println!("cargo:rustc-link-lib=static=SPIRV-Tools");
    match target_os {
        "macos" | "ios" => println!("cargo:rustc-link-lib=c++"),
        "windows" => {}
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }
}
