#![doc = include_str!("../README.md")]
#![no_std]

#[cfg(not(target_family = "wasm"))]
pub extern crate wgpu_core;
#[cfg(not(target_family = "wasm"))]
pub extern crate wgpu_hal;
