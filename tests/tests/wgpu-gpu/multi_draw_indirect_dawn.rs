//! Ports of Dawn's end-to-end multi-draw indirect tests
//! (`src/dawn/tests/end2end/MultiDraw{,Indexed}IndirectTests.cpp`).
//!
//! Each case draws into a 4x4 target and checks one texel in the bottom-left
//! triangle and one in the top-right triangle, as Dawn does. Every case also
//! runs:
//!
//! - with a fragment shader that samples a texture, which Metal can't run
//!   from an indirect command buffer, so it takes the per-draw fallback;
//! - for fixed-count multi-draws, padded with empty draws to
//!   [`ICB_MULTI_DRAW_TEST_COUNT`], so Metal lowers it to an indirect command
//!   buffer instead of a per-draw loop.

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        MULTI_DRAW_INDIRECT_DAWN,
        MULTI_DRAW_INDIRECT_INDEX_BUFFER_OFFSET_DAWN,
        MULTI_DRAW_INDIRECT_COUNT_DAWN,
        MULTI_DRAW_INDIRECT_COUNT_CHUNKED,
        MULTI_DRAW_INDIRECT_COUNT_BUILTINS,
        MULTI_DRAW_INDIRECT_FIRST_INSTANCE_DAWN,
    ]);
}

/// Kept in sync with `ICB_MIN_DRAW_COUNT` in `wgpu-hal/src/metal/icb.rs`.
const ICB_MULTI_DRAW_TEST_COUNT: u32 = 512;

const SIZE: u32 = 4;
const FILLED: [u8; 4] = [0, 255, 0, 255];
const NOT_FILLED: [u8; 4] = [0, 0, 0, 0];

const DRAW_WORDS: usize = 4;
const DRAW_INDEXED_WORDS: usize = 5;

/// Two triangles: the bottom-left half of the target, then the top-right half.
const VERTICES: &[f32] = &[
    -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0, -1.0, 0.0, 1.0, //
    -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0,
];

/// Two quads. Indices `0, 1, 2` of the first quad cover the bottom-left
/// triangle and `0, 3, 1` the top-right one; with a base vertex of 4 the
/// second quad swaps them.
const INDEXED_VERTICES: &[f32] = &[
    -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, //
    -1.0, 1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, -1.0, -1.0, 0.0, 1.0,
];

#[derive(Clone, Copy)]
enum Fixture {
    NonIndexed,
    Indexed {
        indices: &'static [u32],
        index_offset: u64,
    },
}

const QUAD_INDICES: &[u32] = &[0, 1, 2, 0, 3, 1];
const BASE_VERTEX_INDICES: &[u32] = &[0, 1, 2, 0, 3, 1, 4, 5, 6, 4, 7, 5];
const VALIDATION_INDICES: &[u32] = &[0, 1, 2, 0, 3, 1, 0, 1, 2];

#[derive(Clone, Copy)]
enum Call {
    Multi {
        indexed: bool,
        buffer: usize,
        offset: u64,
        max_count: u32,
        count: Option<(usize, u64)>,
    },
    Single {
        indexed: bool,
        buffer: usize,
        offset: u64,
    },
}

const fn multi(buffer: usize, offset: u64, max_count: u32) -> Call {
    Call::Multi {
        indexed: false,
        buffer,
        offset,
        max_count,
        count: None,
    }
}

const fn multi_indexed(buffer: usize, offset: u64, max_count: u32) -> Call {
    Call::Multi {
        indexed: true,
        buffer,
        offset,
        max_count,
        count: None,
    }
}

const fn multi_count(
    indexed: bool,
    buffer: usize,
    offset: u64,
    max_count: u32,
    count: (usize, u64),
) -> Call {
    Call::Multi {
        indexed,
        buffer,
        offset,
        max_count,
        count: Some(count),
    }
}

/// One render pass.
struct Pass {
    name: &'static str,
    fixture: Fixture,
    buffers: &'static [&'static [u32]],
    calls: &'static [Call],
    bottom_left: [u8; 4],
    top_right: [u8; 4],
}

const fn pass(
    name: &'static str,
    fixture: Fixture,
    buffers: &'static [&'static [u32]],
    calls: &'static [Call],
    bottom_left: [u8; 4],
    top_right: [u8; 4],
) -> Pass {
    Pass {
        name,
        fixture,
        buffers,
        calls,
        bottom_left,
        top_right,
    }
}

impl Pass {
    const fn offsets_index_buffer(&self) -> bool {
        match self.fixture {
            Fixture::NonIndexed => false,
            Fixture::Indexed { index_offset, .. } => index_offset != 0,
        }
    }
}

const NON_INDEXED: Fixture = Fixture::NonIndexed;
const fn indexed(indices: &'static [u32], index_offset: u64) -> Fixture {
    Fixture::Indexed {
        indices,
        index_offset,
    }
}
const QUAD: Fixture = indexed(QUAD_INDICES, 0);
const NEG_FOUR: u32 = -4i32 as u32;

/// Fixed-count cases, run without `INDIRECT_FIRST_INSTANCE`.
const FIXED_COUNT_PASSES: &[Pass] = &[
    // MultiDrawIndirectTest.Uint32
    pass(
        "draw: empty",
        NON_INDEXED,
        &[&[0, 0, 0, 0]],
        &[multi(0, 0, 1)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "draw: bottom left",
        NON_INDEXED,
        &[&[3, 1, 0, 0]],
        &[multi(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "draw: top right",
        NON_INDEXED,
        &[&[3, 1, 3, 0]],
        &[multi(0, 0, 1)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "draw: both",
        NON_INDEXED,
        &[&[6, 1, 0, 0]],
        &[multi(0, 0, 1)],
        FILLED,
        FILLED,
    ),
    pass(
        "draw: two draws",
        NON_INDEXED,
        &[&[3, 1, 0, 0, 3, 1, 3, 0]],
        &[multi(0, 0, 2)],
        FILLED,
        FILLED,
    ),
    // MultiDrawIndirectTest.FirstInstanceRequiresFeature
    pass(
        "draw: first instance without feature",
        NON_INDEXED,
        &[&[3, 1, 0, 1, 3, 1, 3, 0]],
        &[multi(0, 0, 2)],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndirectTest.IndirectOffset
    pass(
        "draw: offset 0",
        NON_INDEXED,
        &[&[3, 1, 0, 0, 3, 1, 3, 0]],
        &[multi(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "draw: offset 16",
        NON_INDEXED,
        &[&[3, 1, 0, 0, 3, 1, 3, 0]],
        &[multi(0, 16, 1)],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.Uint32
    pass(
        "indexed: empty",
        QUAD,
        &[&[0, 0, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed: bottom left",
        QUAD,
        &[&[3, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed: top right",
        QUAD,
        &[&[3, 1, 3, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "indexed: both",
        QUAD,
        &[&[6, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.FirstInstanceRequiresFeature
    pass(
        "indexed: first instance without feature",
        QUAD,
        &[&[3, 1, 0, 0, 1, 3, 1, 3, 0, 0]],
        &[multi_indexed(0, 0, 2)],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.BaseVertex
    pass(
        "indexed: base vertex 4, first 3",
        indexed(BASE_VERTEX_INDICES, 0),
        &[&[3, 1, 0, 4, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "indexed: base vertex 4, last 3",
        indexed(BASE_VERTEX_INDICES, 0),
        &[&[3, 1, 3, 4, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed: base vertex -4, first 3",
        indexed(BASE_VERTEX_INDICES, 24),
        &[&[3, 1, 0, NEG_FOUR, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed: base vertex -4, last 3",
        indexed(BASE_VERTEX_INDICES, 24),
        &[&[3, 1, 3, NEG_FOUR, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "indexed: base vertex -4, indirect offset 4",
        indexed(BASE_VERTEX_INDICES, 24),
        &[&[0, 3, 1, 3, NEG_FOUR, 0]],
        &[multi_indexed(0, 4, 1)],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.IndirectOffset
    pass(
        "indexed: offset 0",
        indexed(BASE_VERTEX_INDICES, 0),
        &[&[3, 1, 0, 4, 0, 3, 1, 3, 4, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "indexed: offset 20",
        indexed(BASE_VERTEX_INDICES, 0),
        &[&[3, 1, 0, 4, 0, 3, 1, 3, 4, 0]],
        &[multi_indexed(0, 20, 1)],
        FILLED,
        NOT_FILLED,
    ),
    // MultiDrawIndexedIndirectTest.ValidateWithOffsets
    pass(
        "validate: in range after index offset",
        indexed(VALIDATION_INDICES, 24),
        &[&[3, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "validate: count past index offset",
        indexed(VALIDATION_INDICES, 24),
        &[&[4, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "validate: first index past index offset",
        indexed(VALIDATION_INDICES, 12),
        &[&[3, 1, 4, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "validate: indirect offset onto bad draw",
        indexed(VALIDATION_INDICES, 0),
        &[&[3, 1, 0, 0, 0, 1000, 1, 0, 0, 0]],
        &[multi_indexed(0, 16, 1)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "validate: bad draw past count",
        indexed(VALIDATION_INDICES, 0),
        &[&[3, 1, 0, 0, 0, 1000, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        NOT_FILLED,
    ),
];

/// `MultiDrawIndexedIndirectTest.ValidateMultiplePasses`: a mix of valid and
/// out-of-bounds draws. The tests that encode several command buffers before
/// submitting them use these, in this order.
const MULTIPLE_PASSES: &[Pass] = &[
    pass(
        "passes 0",
        indexed(VALIDATION_INDICES, 0),
        &[&[10, 1, 0, 0, 0, 3, 1, 9, 0, 0]],
        &[multi_indexed(0, 0, 2)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "passes 1",
        indexed(VALIDATION_INDICES, 0),
        &[&[3, 1, 6, 0, 0, 3, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 2)],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "passes 2",
        indexed(VALIDATION_INDICES, 0),
        &[&[4, 1, 6, 0, 0, 3, 1, 3, 0, 0]],
        &[multi_indexed(0, 0, 2)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "passes 3",
        indexed(VALIDATION_INDICES, 0),
        &[&[6, 1, 6, 0, 0, 6, 1, 6, 0, 0]],
        &[multi_indexed(0, 0, 2)],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "passes 4",
        indexed(VALIDATION_INDICES, 0),
        &[&[3, 1, 3, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        NOT_FILLED,
        FILLED,
    ),
    pass(
        "passes 5",
        indexed(VALIDATION_INDICES, 0),
        &[&[6, 1, 0, 0, 0]],
        &[multi_indexed(0, 0, 1)],
        FILLED,
        FILLED,
    ),
];

const COUNTS: &[u32] = &[0, 1, 2];
const TWO_DRAWS: &[u32] = &[3, 1, 0, 0, 3, 1, 3, 0];
const TWO_INDEXED_DRAWS: &[u32] = &[3, 1, 0, 0, 0, 3, 1, 3, 0, 0];

/// Cases that need `MULTI_DRAW_INDIRECT_COUNT`. In each, buffer 1 holds the
/// draw counts 0, 1 and 2.
const COUNT_PASSES: &[Pass] = &[
    // MultiDrawIndirectTest.DrawCount
    pass(
        "count: 0",
        NON_INDEXED,
        &[TWO_DRAWS, COUNTS],
        &[multi_count(false, 0, 0, 2, (1, 0))],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "count: 1 of max 2",
        NON_INDEXED,
        &[TWO_DRAWS, COUNTS],
        &[multi_count(false, 0, 0, 2, (1, 4))],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "count: 2 of max 1",
        NON_INDEXED,
        &[TWO_DRAWS, COUNTS],
        &[multi_count(false, 0, 0, 1, (1, 8))],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "count: 2 of max 2",
        NON_INDEXED,
        &[TWO_DRAWS, COUNTS],
        &[multi_count(false, 0, 0, 2, (1, 8))],
        FILLED,
        FILLED,
    ),
    pass(
        "count: first instance without feature",
        NON_INDEXED,
        &[&[3, 1, 0, 1, 3, 1, 3, 0], COUNTS],
        &[multi_count(false, 0, 0, 2, (1, 8))],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.DrawCount
    pass(
        "indexed count: 0",
        QUAD,
        &[TWO_INDEXED_DRAWS, COUNTS],
        &[multi_count(true, 0, 0, 2, (1, 0))],
        NOT_FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed count: 1 of max 2",
        QUAD,
        &[TWO_INDEXED_DRAWS, COUNTS],
        &[multi_count(true, 0, 0, 2, (1, 4))],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed count: 2 of max 2",
        QUAD,
        &[TWO_INDEXED_DRAWS, COUNTS],
        &[multi_count(true, 0, 0, 2, (1, 8))],
        FILLED,
        FILLED,
    ),
    pass(
        "indexed count: 2 of max 1",
        QUAD,
        &[TWO_INDEXED_DRAWS, COUNTS],
        &[multi_count(true, 0, 0, 1, (1, 8))],
        FILLED,
        NOT_FILLED,
    ),
    pass(
        "indexed count: first instance without feature",
        QUAD,
        &[&[3, 1, 0, 0, 1, 3, 1, 3, 0, 0], COUNTS],
        &[multi_count(true, 0, 0, 2, (1, 8))],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.ValidateMultiDrawMixed: the non-indexed
    // draw reads past the 8 vertices, so it is skipped.
    pass(
        "mixed multi-draws",
        indexed(QUAD_INDICES, 0),
        &[&[3, 1, 6, 0, 0, 0, 0, 0, 0, 0, 3, 1, 3, 0, 0], COUNTS],
        &[multi(0, 0, 2), multi_count(true, 0, 20, 2, (1, 8))],
        NOT_FILLED,
        FILLED,
    ),
    // MultiDrawIndexedIndirectTest.ValidateMultiAndSingleDrawsInSingleRenderPass
    pass(
        "multi and single draws",
        indexed(QUAD_INDICES, 0),
        &[&[3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 3, 0, 0], COUNTS],
        &[
            Call::Single {
                indexed: true,
                buffer: 0,
                offset: 0,
            },
            Call::Single {
                indexed: false,
                buffer: 0,
                offset: 16,
            },
            multi_count(true, 0, 20, 2, (1, 8)),
            multi(0, 28, 2),
        ],
        FILLED,
        FILLED,
    ),
];

/// With `INDIRECT_FIRST_INSTANCE`, the draws that the cases above skip for
/// their nonzero first instance run.
const FIRST_INSTANCE_PASSES: &[Pass] = &[
    pass(
        "draw: first instance with feature",
        NON_INDEXED,
        &[&[3, 1, 0, 1, 3, 1, 3, 0]],
        &[multi(0, 0, 2)],
        FILLED,
        FILLED,
    ),
    pass(
        "indexed: first instance with feature",
        QUAD,
        &[&[3, 1, 0, 0, 1, 3, 1, 3, 0, 0]],
        &[multi_indexed(0, 0, 2)],
        FILLED,
        FILLED,
    ),
];

#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_DAWN: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        let mut failures = Vec::new();
        for variant in Variant::ALL {
            for pass in FIXED_COUNT_PASSES
                .iter()
                .chain(MULTIPLE_PASSES)
                .filter(|pass| !pass.offsets_index_buffer())
            {
                check_pass(&ctx, pass, variant, &mut failures).await;
            }
            check_encode_then_submit(&ctx, variant, &mut failures).await;
        }
        report(failures);
        assert_icb_used(&ctx);
    });

#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_INDEX_BUFFER_OFFSET_DAWN: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .downlevel_flags(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
                .limits(wgpu::Limits::downlevel_defaults())
                // The GL backend ignores the index buffer's offset in indexed
                // indirect draws.
                .expect_fail(FailureCase::backend(wgpu::Backends::GL)),
        )
        .run_async(|ctx| async move {
            let mut failures = Vec::new();
            for variant in Variant::ALL {
                for pass in FIXED_COUNT_PASSES
                    .iter()
                    .filter(|pass| pass.offsets_index_buffer())
                {
                    check_pass(&ctx, pass, variant, &mut failures).await;
                }
            }
            report(failures);
        });

#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_COUNT_DAWN: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
            .features(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        let mut failures = Vec::new();
        for variant in Variant::ALL {
            for pass in COUNT_PASSES {
                check_pass(&ctx, pass, variant, &mut failures).await;
            }
            let variant = variant.via_count();
            for pass in FIXED_COUNT_PASSES.iter().chain(MULTIPLE_PASSES) {
                check_pass(&ctx, pass, variant, &mut failures).await;
            }
        }
        report(failures);
    });

/// Not from Dawn: a count draw whose draws don't fit in one of wgpu-core's
/// indirect validation buffers, so wgpu-core splits it and computes the count
/// of each part on the GPU.
#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_COUNT_CHUNKED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
            .features(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        const MAX_COUNT: u32 = 70_000;
        let mut failures = Vec::new();
        for indexed in [false, true] {
            let words = if indexed {
                DRAW_INDEXED_WORDS
            } else {
                DRAW_WORDS
            };
            // Draws the bottom-left triangle, or the top-right one from
            // vertex or index 3.
            let draw = |first: u32, first_instance: u32| {
                let mut draw = vec![3, 1, first, 0, first_instance];
                if !indexed {
                    draw.remove(3);
                }
                draw
            };
            let args = |draws: &[(u32, Vec<u32>)]| {
                let mut args = vec![0; MAX_COUNT as usize * words];
                for (index, draw) in draws {
                    let start = *index as usize * words;
                    args[start..start + words].copy_from_slice(draw);
                }
                args
            };
            let last_draws_top_right = args(&[(MAX_COUNT - 1, draw(3, 0))]);
            let skips_last_draw = args(&[(0, draw(0, 0)), (MAX_COUNT - 1, draw(3, 1))]);
            let cases = [
                (
                    "last draw",
                    &last_draws_top_right,
                    MAX_COUNT,
                    NOT_FILLED,
                    FILLED,
                ),
                (
                    "count past max",
                    &last_draws_top_right,
                    u32::MAX,
                    NOT_FILLED,
                    FILLED,
                ),
                (
                    "count before last draw",
                    &last_draws_top_right,
                    MAX_COUNT - 1,
                    NOT_FILLED,
                    NOT_FILLED,
                ),
                (
                    "skips invalid last draw",
                    &skips_last_draw,
                    MAX_COUNT,
                    FILLED,
                    NOT_FILLED,
                ),
            ];
            for (name, args, count, bottom_left, top_right) in cases {
                let name = format!(
                    "chunked {}: {name}",
                    if indexed { "indexed" } else { "draw" }
                );
                let pass = Pass {
                    name: "",
                    fixture: if indexed { QUAD } else { NON_INDEXED },
                    buffers: &[],
                    calls: &[],
                    bottom_left,
                    top_right,
                };
                let target = create_target(&ctx);
                let command_buffer =
                    encode_chunked_count_draw(&ctx, &pass, &target, args, count, MAX_COUNT);
                ctx.queue.submit([command_buffer]);
                check_target(
                    &ctx,
                    &target,
                    &pass,
                    &name,
                    Variant::new(false, false),
                    &mut failures,
                )
                .await;
            }
        }
        report(failures);
    });

/// Not from Dawn: count draws pass their first vertex and first instance to
/// `@builtin(vertex_index)` and `@builtin(instance_index)`.
#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_COUNT_BUILTINS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
            .features(
                wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | wgpu::Features::INDIRECT_FIRST_INSTANCE,
            )
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        // Vertices 3..6 are the top-right triangle, and only instance 1 is on
        // screen.
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(
                    "@vertex fn vs_main(
                        @builtin(vertex_index) vertex: u32,
                        @builtin(instance_index) instance: u32,
                    ) -> @builtin(position) vec4f {
                        var positions = array(
                            vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(-1.0, -1.0),
                            vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                        );
                        let position = positions[min(vertex, 5u)];
                        let offset = select(10.0, 0.0, instance == 1u);
                        return vec4f(position.x + offset, position.y, 0.0, 1.0);
                    }
                    @fragment fn fs_main() -> @location(0) vec4f {
                        return vec4f(0.0, 1.0, 0.0, 1.0);
                    }"
                    .into(),
                ),
            });
        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                }),
                multiview_mask: None,
                cache: None,
            });

        let mut failures = Vec::new();
        for indexed in [false, true] {
            let target = create_target(&ctx);
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            let index_buffer = create_buffer(&ctx, &[0, 1, 2], wgpu::BufferUsages::INDEX);
            // An empty draw, then the top-right triangle with a first vertex
            // or base vertex of 3 and a first instance of 1.
            let args: &[u32] = if indexed {
                &[0, 0, 0, 0, 0, 3, 1, 0, 3, 1]
            } else {
                &[0, 0, 0, 0, 3, 1, 3, 1]
            };
            let indirect_buffer = create_buffer(&ctx, args, wgpu::BufferUsages::INDIRECT);
            let count_buffer = create_buffer(&ctx, &[2], wgpu::BufferUsages::INDIRECT);

            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&pipeline);
                if indexed {
                    rpass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.multi_draw_indexed_indirect_count(
                        &indirect_buffer,
                        0,
                        &count_buffer,
                        0,
                        2,
                    );
                } else {
                    rpass.multi_draw_indirect_count(&indirect_buffer, 0, &count_buffer, 0, 2);
                }
            }
            ctx.queue.submit([encoder.finish()]);

            let pass = Pass {
                name: "",
                fixture: NON_INDEXED,
                buffers: &[],
                calls: &[],
                bottom_left: NOT_FILLED,
                top_right: FILLED,
            };
            let name = if indexed {
                "builtins: indexed"
            } else {
                "builtins: draw"
            };
            check_target(
                &ctx,
                &target,
                &pass,
                name,
                Variant::new(false, false),
                &mut failures,
            )
            .await;
        }
        report(failures);
    });

fn encode_chunked_count_draw(
    ctx: &TestingContext,
    pass: &Pass,
    target: &wgpu::Texture,
    args: &[u32],
    count: u32,
    max_count: u32,
) -> wgpu::CommandBuffer {
    let indexed = matches!(pass.fixture, Fixture::Indexed { .. });
    let vertex_buffer = create_buffer(
        ctx,
        bytemuck::cast_slice(if indexed { INDEXED_VERTICES } else { VERTICES }),
        wgpu::BufferUsages::VERTEX,
    );
    let index_buffer = create_buffer(ctx, QUAD_INDICES, wgpu::BufferUsages::INDEX);
    let indirect_buffer = create_buffer(ctx, args, wgpu::BufferUsages::INDIRECT);
    let count_buffer = create_buffer(ctx, &[count], wgpu::BufferUsages::INDIRECT);
    let (pipeline, _) = create_pipeline(ctx, false);
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&pipeline);
        rpass.set_vertex_buffer(0, vertex_buffer.slice(..));
        if indexed {
            rpass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            rpass.multi_draw_indexed_indirect_count(
                &indirect_buffer,
                0,
                &count_buffer,
                0,
                max_count,
            );
        } else {
            rpass.multi_draw_indirect_count(&indirect_buffer, 0, &count_buffer, 0, max_count);
        }
    }
    encoder.finish()
}

#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_FIRST_INSTANCE_DAWN: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
            .features(wgpu::Features::INDIRECT_FIRST_INSTANCE)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        let mut failures = Vec::new();
        for variant in Variant::ALL {
            for pass in FIRST_INSTANCE_PASSES {
                check_pass(&ctx, pass, variant, &mut failures).await;
            }
        }
        report(failures);
    });

#[derive(Clone, Copy, Debug)]
struct Variant {
    /// Sample a texture in the fragment shader.
    textured: bool,
    /// Pad fixed-count multi-draws to [`ICB_MULTI_DRAW_TEST_COUNT`] draws.
    padded: bool,
    /// Encode fixed-count multi-draws as count draws whose count is the
    /// maximum.
    via_count: bool,
}

impl Variant {
    const ALL: [Self; 4] = [
        Self::new(false, false),
        Self::new(false, true),
        Self::new(true, false),
        Self::new(true, true),
    ];

    const fn new(textured: bool, padded: bool) -> Self {
        Self {
            textured,
            padded,
            via_count: false,
        }
    }

    const fn via_count(self) -> Self {
        Self {
            via_count: true,
            ..self
        }
    }
}

/// Checks that the padded multi-draws took Metal's ICB path, where there is
/// one.
fn assert_icb_used(ctx: &TestingContext) {
    let has_icbs = ctx.adapter_info.backend == wgpu::Backend::Metal
        && ctx
            .adapter
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    if has_icbs {
        let icb_memory = ctx
            .device
            .get_internal_counters()
            .hal
            .indirect_command_buffer_memory
            .read();
        assert!(
            icb_memory > 0,
            "no multi-draw used an indirect command buffer"
        );
    }
}

fn report(failures: Vec<String>) {
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// `MultiDrawIndexedIndirectTest.ValidateEncodeMultipleThenSubmit*`: encode
/// every pass of [`MULTIPLE_PASSES`] before submitting any of them.
async fn check_encode_then_submit(
    ctx: &TestingContext,
    variant: Variant,
    failures: &mut Vec<String>,
) {
    let encode_all = || {
        MULTIPLE_PASSES
            .iter()
            .map(|pass| encode_pass(ctx, pass, variant))
            .collect::<Vec<_>>()
    };

    for (order_name, order) in [
        ("in order", [0, 1, 2, 3, 4, 5]),
        ("out of order", [0, 4, 2, 5, 1, 3]),
    ] {
        let mut encoded = encode_all().into_iter().map(Some).collect::<Vec<_>>();
        for index in order {
            let (command_buffer, target) = encoded[index].take().unwrap();
            ctx.queue.submit([command_buffer]);
            let pass = &MULTIPLE_PASSES[index];
            let name = format!("encode then submit {order_name}: {}", pass.name);
            check_target(ctx, &target, pass, &name, variant, failures).await;
        }
    }

    // Submitted at once, into one target, the last pass wins.
    let target = create_target(ctx);
    let command_buffers = MULTIPLE_PASSES[..5]
        .iter()
        .map(|pass| encode_pass_into(ctx, pass, variant, &target))
        .collect::<Vec<_>>();
    ctx.queue.submit(command_buffers);
    check_target(
        ctx,
        &target,
        &MULTIPLE_PASSES[4],
        "encode then submit at once",
        variant,
        failures,
    )
    .await;
}

async fn check_pass(
    ctx: &TestingContext,
    pass: &Pass,
    variant: Variant,
    failures: &mut Vec<String>,
) {
    let (command_buffer, target) = encode_pass(ctx, pass, variant);
    ctx.queue.submit([command_buffer]);
    check_target(ctx, &target, pass, pass.name, variant, failures).await;
}

fn create_target(ctx: &TestingContext) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn encode_pass(
    ctx: &TestingContext,
    pass: &Pass,
    variant: Variant,
) -> (wgpu::CommandBuffer, wgpu::Texture) {
    let target = create_target(ctx);
    let command_buffer = encode_pass_into(ctx, pass, variant, &target);
    (command_buffer, target)
}

fn create_buffer(ctx: &TestingContext, words: &[u32], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    ctx.device.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(words),
        usage,
    })
}

/// The indirect buffer for `call`. When padding, a fixed-count multi-draw
/// gets its own copy of its buffer, cut after the draws it reads and extended
/// with empty draws to [`ICB_MULTI_DRAW_TEST_COUNT`].
fn indirect_buffer_for(
    ctx: &TestingContext,
    pass: &Pass,
    call: Call,
    buffers: &[wgpu::Buffer],
    variant: Variant,
) -> (wgpu::Buffer, u32) {
    match call {
        Call::Multi {
            indexed,
            buffer,
            offset,
            max_count,
            count: None,
        } if variant.padded && max_count < ICB_MULTI_DRAW_TEST_COUNT => {
            let stride = if indexed {
                DRAW_INDEXED_WORDS
            } else {
                DRAW_WORDS
            };
            let end = offset as usize / 4 + max_count as usize * stride;
            let mut words = pass.buffers[buffer][..end].to_vec();
            words.resize(
                words.len() + (ICB_MULTI_DRAW_TEST_COUNT - max_count) as usize * stride,
                0,
            );
            (
                create_buffer(ctx, &words, wgpu::BufferUsages::INDIRECT),
                ICB_MULTI_DRAW_TEST_COUNT,
            )
        }
        Call::Multi {
            buffer, max_count, ..
        } => (buffers[buffer].clone(), max_count),
        Call::Single { buffer, .. } => (buffers[buffer].clone(), 1),
    }
}

fn encode_pass_into(
    ctx: &TestingContext,
    pass: &Pass,
    variant: Variant,
    target: &wgpu::Texture,
) -> wgpu::CommandBuffer {
    let indexed_fixture = matches!(pass.fixture, Fixture::Indexed { .. });
    let vertices = if indexed_fixture {
        INDEXED_VERTICES
    } else {
        VERTICES
    };
    let vertex_buffer = ctx.device.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let buffers = pass
        .buffers
        .iter()
        .map(|words| create_buffer(ctx, words, wgpu::BufferUsages::INDIRECT))
        .collect::<Vec<_>>();
    let (pipeline, bind_group) = create_pipeline(ctx, variant.textured);
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(pass.name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&pipeline);
        if let Some(bind_group) = &bind_group {
            rpass.set_bind_group(0, bind_group, &[]);
        }
        rpass.set_vertex_buffer(0, vertex_buffer.slice(..));
        let index_buffer;
        if let Fixture::Indexed {
            indices,
            index_offset,
        } = pass.fixture
        {
            index_buffer = create_buffer(ctx, indices, wgpu::BufferUsages::INDEX);
            rpass.set_index_buffer(
                index_buffer.slice(index_offset..),
                wgpu::IndexFormat::Uint32,
            );
        }
        for &call in pass.calls {
            let (indirect, max_count) = indirect_buffer_for(ctx, pass, call, &buffers, variant);
            match call {
                Call::Multi {
                    indexed,
                    offset,
                    count,
                    ..
                } => {
                    let max_count_buffer;
                    let count = match count {
                        None if variant.via_count => {
                            max_count_buffer =
                                create_buffer(ctx, &[max_count], wgpu::BufferUsages::INDIRECT);
                            Some((&max_count_buffer, 0))
                        }
                        count => count.map(|(buffer, offset)| (&buffers[buffer], offset)),
                    };
                    match (indexed, count) {
                        (false, None) => rpass.multi_draw_indirect(&indirect, offset, max_count),
                        (true, None) => {
                            rpass.multi_draw_indexed_indirect(&indirect, offset, max_count)
                        }
                        (false, Some((count_buffer, count_offset))) => rpass
                            .multi_draw_indirect_count(
                                &indirect,
                                offset,
                                count_buffer,
                                count_offset,
                                max_count,
                            ),
                        (true, Some((count_buffer, count_offset))) => rpass
                            .multi_draw_indexed_indirect_count(
                                &indirect,
                                offset,
                                count_buffer,
                                count_offset,
                                max_count,
                            ),
                    }
                }
                Call::Single {
                    indexed: false,
                    offset,
                    ..
                } => rpass.draw_indirect(&indirect, offset),
                Call::Single {
                    indexed: true,
                    offset,
                    ..
                } => rpass.draw_indexed_indirect(&indirect, offset),
            }
        }
    }
    encoder.finish()
}

fn create_pipeline(
    ctx: &TestingContext,
    textured: bool,
) -> (wgpu::RenderPipeline, Option<wgpu::BindGroup>) {
    let fragment = if textured {
        "@group(0) @binding(0) var color_texture: texture_2d<f32>;
        @group(0) @binding(1) var color_sampler: sampler;
        @fragment fn fs_main() -> @location(0) vec4f {
            return textureSample(color_texture, color_sampler, vec2f(0.5));
        }"
    } else {
        "@fragment fn fs_main() -> @location(0) vec4f {
            return vec4f(0.0, 1.0, 0.0, 1.0);
        }"
    };
    let source = format!(
        "@vertex fn vs_main(@location(0) pos: vec4f) -> @builtin(position) vec4f {{
            return pos;
        }}
        {fragment}"
    );
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    if !textured {
        return (pipeline, None);
    }

    let texture = ctx.device.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &FILLED,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = ctx
        .device
        .create_sampler(&wgpu::SamplerDescriptor::default());
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    (pipeline, Some(bind_group))
}

/// Checks the texel at (1, 3), in the bottom-left triangle, and the one at
/// (3, 1), in the top-right triangle.
async fn check_target(
    ctx: &TestingContext,
    target: &wgpu::Texture,
    pass: &Pass,
    name: &str,
    variant: Variant,
    failures: &mut Vec<String>,
) {
    const BYTES_PER_ROW: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(BYTES_PER_ROW * SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BYTES_PER_ROW),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    ctx.queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let bytes = readback.slice(..).get_mapped_range().unwrap().to_vec();
    let texel = |x: u32, y: u32| {
        let start = (y * BYTES_PER_ROW + x * 4) as usize;
        <[u8; 4]>::try_from(&bytes[start..start + 4]).unwrap()
    };
    let (bottom_left, top_right) = (texel(1, 3), texel(3, 1));
    if (bottom_left, top_right) != (pass.bottom_left, pass.top_right) {
        failures.push(format!(
            "{name} ({variant:?}): bottom left {bottom_left:?}, top right {top_right:?}; expected {:?}, {:?}",
            pass.bottom_left, pass.top_right
        ));
    }
}
