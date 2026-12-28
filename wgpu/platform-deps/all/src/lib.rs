#![doc = include_str!("../README.md")]
#![no_std]

#[cfg(all(not(target_family = "wasm"), feature = "core"))]
pub extern crate wgpu_core;
#[cfg(all(not(target_family = "wasm"), feature = "core"))]
pub extern crate wgpu_hal;

#[cfg(all(
    target_family = "wasm",
    not(target_os = "emscripten"),
    any(feature = "glsl", feature = "spirv")
))]
pub extern crate naga;
