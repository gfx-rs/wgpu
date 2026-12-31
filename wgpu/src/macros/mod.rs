//! Convenience macros
#![cfg_attr(not(wgpu_core), expect(unused_macros, unused_imports))]

#[cfg(doc)]
use crate::{VertexAttribute, VertexBufferLayout, VertexFormat};

/// Macro to produce an array of [`VertexAttribute`].
///
/// The input is a sequence of pairs of shader locations (expression of type [`u32`]) and
/// variant names of [`VertexFormat`].
///
/// The return value has type `[VertexAttribute; N]`, where `N` is the number of inputs.
///
/// Offsets are calculated automatically,
/// using the assumption that there is no padding or other data between attributes.
///
/// # Example
///
/// ```
/// // Suppose that this is our vertex format:
/// #[repr(C, packed)]
/// struct Vertex {
///     foo: [f32; 2],
///     bar: f32,
///     baz: [u16; 4],
/// }
///
/// // Then these attributes match it:
/// let attrs = wgpu::vertex_attr_array![
///     0 => Float32x2,
///     1 => Float32,
///     2 => Uint16x4,
/// ];
///
/// // Here's the full data structure the macro produced:
/// use wgpu::{VertexAttribute as A, VertexFormat as F};
/// assert_eq!(attrs, [
///     A { format: F::Float32x2, offset:  0, shader_location: 0, },
///     A { format: F::Float32,   offset:  8, shader_location: 1, },
///     A { format: F::Uint16x4,  offset: 12, shader_location: 2, },
/// ]);
/// ```
///
/// See [`VertexBufferLayout`] for an example building on this one.
#[macro_export]
macro_rules! vertex_attr_array {
    ($($location:expr => $format:ident),* $(,)?) => {
        $crate::_vertex_attr_array_helper!([] ; 0; $($location => $format ,)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _vertex_attr_array_helper {
    ([$($t:expr,)*] ; $off:expr ;) => { [$($t,)*] };
    ([$($t:expr,)*] ; $off:expr ; $location:expr => $format:ident, $($ll:expr => $ii:ident ,)*) => {
        $crate::_vertex_attr_array_helper!(
            [$($t,)*
            $crate::VertexAttribute {
                format: $crate::VertexFormat :: $format,
                offset: $off,
                shader_location: $location,
            },];
            $off + $crate::VertexFormat :: $format.size();
            $($ll => $ii ,)*
        )
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! include_spirv_source {
    ($($token:tt)*) => {
        {
            const SPIRV_SOURCE: [
                u8;
                $crate::__macro_helpers::include_bytes!($($token)*).len()
            ] = *$crate::__macro_helpers::include_bytes!($($token)*);
            const SPIRV_LEN: usize = SPIRV_SOURCE.len() / 4;
            const SPIRV_WORDS: [u32; SPIRV_LEN] = $crate::util::make_spirv_const(SPIRV_SOURCE);
            &SPIRV_WORDS
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_vertex_attr_array() {
        let attrs = vertex_attr_array![0 => Float32x2, 3 => Uint16x4];
        // VertexAttribute does not support PartialEq, so we cannot test directly
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs[0].offset, 0);
        assert_eq!(attrs[0].shader_location, 0);
        assert_eq!(attrs[1].offset, size_of::<(f32, f32)>() as u64);
        assert_eq!(attrs[1].shader_location, 3);
    }

    #[test]
    fn make_spirv_le_pass() {
        static SPIRV: &[u32] = include_spirv_source!("le-aligned.spv");
        assert_eq!(SPIRV, &[0x07230203, 0x11223344]);
    }

    #[test]
    fn make_spirv_be_pass() {
        static SPIRV: &[u32] = include_spirv_source!("be-aligned.spv");
        assert_eq!(SPIRV, &[0x07230203, 0x11223344]);
    }
}

/// Macro to load a SPIR-V module statically.
///
/// It ensures the word alignment as well as the magic number.
///
/// Return type: [`crate::ShaderModuleDescriptor`]
#[macro_export]
#[cfg(feature = "spirv")]
macro_rules! include_spirv {
    ($($token:tt)*) => {
        {
            $crate::ShaderModuleDescriptor {
                label: Some($($token)*),
                source: $crate::ShaderSource::SpirV(
                    $crate::__macro_helpers::Cow::Borrowed($crate::include_spirv_source!($($token)*))
                ),
            }
        }
    };
}

#[cfg(all(feature = "spirv", test))]
#[expect(dead_code)]
static SPIRV: crate::ShaderModuleDescriptor<'_> = include_spirv!("le-aligned.spv");

/// Macro to load raw SPIR-V data statically, for use with [`Features::PASSTHROUGH_SHADERS`].
///
/// It ensures the word alignment as well as the magic number.
///
/// [`Features::PASSTHROUGH_SHADERS`]: crate::Features::PASSTHROUGH_SHADERS
#[macro_export]
macro_rules! include_spirv_raw {
    ($($token:tt)*) => {
        {
            $crate::ShaderModuleDescriptorPassthrough {
                label: $crate::__macro_helpers::Some($($token)*),
                spirv: Some($crate::__macro_helpers::Cow::Borrowed($crate::include_spirv_source!($($token)*))),
                entry_points: $crate::__macro_helpers::Cow::Borrowed(&[$crate::PassthroughShaderEntryPoint {
                    name: $crate::__macro_helpers::Cow::Borrowed("main"),
                    // This is unused for SPIR-V
                    workgroup_size: (0, 0, 0),
                    clip_distance_count: 0,
                    texture_sampler_pairs: $crate::__macro_helpers::Cow::Borrowed(&[]),
                    metal: $crate::PassthroughMetalInfo {
                        sized_buffers: $crate::__macro_helpers::Cow::Borrowed(&[]),
                        threadgroup_memory_lengths: $crate::__macro_helpers::Cow::Borrowed(&[]),
                        vertex_buffers: $crate::__macro_helpers::Cow::Borrowed(&[]),
                    },
                    gl: $crate::PassthroughGlInfo {
                        resource_names: $crate::__macro_helpers::Cow::Borrowed(&[]),
                        immediates: $crate::__macro_helpers::Cow::Borrowed(&[]),
                    },
                    interface: None,
                }]),
                layout: None,
                dxil: None,
                metallib: None,
                msl: None,
                hlsl: None,
                glsl: None,
                wgsl: None,
            }
        }
    };
}

#[cfg(test)]
#[expect(dead_code)]
static SPIRV_RAW: crate::ShaderModuleDescriptorPassthrough<'_> =
    include_spirv_raw!("le-aligned.spv");

/// Load WGSL source code from a file at compile time.
///
/// The loaded path is relative to the path of the file containing the macro call, in the same way
/// as [`include_str!`] operates.
///
/// ```ignore
/// fn main() {
///     let module: ShaderModuleDescriptor = include_wgsl!("shader.wgsl");
/// }
/// ```
#[macro_export]
macro_rules! include_wgsl {
    ($($token:tt)*) => {
        {
            $crate::ShaderModuleDescriptor {
                label: $crate::__macro_helpers::Some($($token)*),
                source: $crate::ShaderSource::Wgsl($crate::__macro_helpers::Cow::Borrowed($crate::__macro_helpers::include_str!($($token)*))),
            }
        }
    };
}

// Macros which help us generate the documentation of which hal types correspond to which backend.
//
// Because all backends are not compiled into the program, we cannot link to them in all situations,
// we need to only link to the types if the backend is compiled in. These are used in #[doc] attributes
// so cannot have more than one line, so cannot use internal cfgs.

/// Helper macro to generate the documentation for dx12 hal methods, referencing the hal type.
#[cfg(dx12)]
macro_rules! hal_type_dx12 {
    ($ty: literal) => {
        concat!("- [`hal::api::Dx12`] uses [`hal::dx12::", $ty, "`]")
    };
}
/// Helper macro to generate the documentation for dx12 hal methods, referencing the hal type.
#[cfg(not(dx12))]
macro_rules! hal_type_dx12 {
    ($ty: literal) => {
        concat!("- `hal::api::Dx12` uses `hal::dx12::", $ty, "`")
    };
}
pub(crate) use hal_type_dx12;

/// Helper macro to generate the documentation for metal hal methods, referencing the hal type.
#[cfg(metal)]
macro_rules! hal_type_metal {
    ($ty: literal) => {
        concat!("- [`hal::api::Metal`] uses [`hal::metal::", $ty, "`]")
    };
}
/// Helper macro to generate the documentation for metal hal methods, referencing the hal type.
#[cfg(not(metal))]
macro_rules! hal_type_metal {
    ($ty: literal) => {
        concat!("- `hal::api::Metal` uses `hal::metal::", $ty, "`")
    };
}
pub(crate) use hal_type_metal;

/// Helper macro to generate the documentation for vulkan hal methods, referencing the hal type.
#[cfg(vulkan)]
macro_rules! hal_type_vulkan {
    ($ty: literal) => {
        concat!("- [`hal::api::Vulkan`] uses [`hal::vulkan::", $ty, "`]")
    };
}
/// Helper macro to generate the documentation for vulkan hal methods, referencing the hal type.
#[cfg(not(vulkan))]
macro_rules! hal_type_vulkan {
    ($ty: literal) => {
        concat!("- `hal::api::Vulkan` uses `hal::vulkan::", $ty, "`")
    };
}
pub(crate) use hal_type_vulkan;

/// Helper macro to generate the documentation for gles hal methods, referencing the hal type.
#[cfg(gles)]
macro_rules! hal_type_gles {
    ($ty: literal) => {
        concat!("- [`hal::api::Gles`] uses [`hal::gles::", $ty, "`]")
    };
}
/// Helper macro to generate the documentation for gles hal methods, referencing the hal type.
#[cfg(not(gles))]
macro_rules! hal_type_gles {
    ($ty: literal) => {
        concat!("- `hal::api::Gles` uses `hal::gles::", $ty, "`")
    };
}
pub(crate) use hal_type_gles;

// Reference an image from the crate's `src/documentation/images/` directory. Put
// the expansion in a `#[doc]` attribute and reference the image by file name
// elsewhere in the same docs:
//
//     #![doc = crate::macros::doc_image!("foo.png")]
//     //! ![alt text][foo.png]
//
// Local builds resolve the image from the on-disk `src/documentation/images/`
// directory (which, because it lives inside the crate, is also present when a
// downstream user builds `wgpu`'s docs as a dependency); `docsrs` builds resolve
// it from the repository over HTTP, pinned to the commit being built. Both base
// URLs are set in `build.rs`. The expansion must be a single line, as it is used
// in a `#[doc]` attribute.
//
// Place these attributes *before* the module's doc comment, as shown above.
// rustdoc strips trailing blank lines from each doc fragment and joins the
// fragments with a single newline, so a definition placed after a doc comment
// that ends in a paragraph is swallowed by that paragraph as a lazy
// continuation, and every image reference in the module silently fails to
// resolve.

/// Expands to a Markdown reference-style link definition for a `src/documentation/images/` image.
#[cfg(docsrs)]
macro_rules! doc_image {
    ($name:literal) => {
        concat!(
            "[",
            $name,
            "]: https://raw.githubusercontent.com/gfx-rs/wgpu/",
            env!("WGPU_DOCS_COMMIT"),
            "/wgpu/src/documentation/images/",
            $name
        )
    };
}
/// Expands to a Markdown reference-style link definition for a `src/documentation/images/` image.
#[cfg(not(docsrs))]
macro_rules! doc_image {
    ($name:literal) => {
        concat!("[", $name, "]: ", env!("WGPU_DOCS_URL_BASE"), "/", $name)
    };
}
pub(crate) use doc_image;

#[doc(hidden)]
pub mod helpers {
    pub use alloc::{borrow::Cow, string::String};
    pub use core::{include_bytes, include_str};
    pub use Some;
}
