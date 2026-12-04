/*! `FPRoundingMode RTE` decorations on direct f16 storage narrowings. */

use naga::back::spv;
use naga::proc::BoundsCheckPolicy;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use rspirv::dr::{load_words, Operand};
use rspirv::spirv;

struct NarrowScan {
    version: (u8, u8),
    narrows: Vec<u32>,
    rte_targets: Vec<u32>,
    rte_target_uses: Vec<(usize, usize)>,
}

fn scan(words: &[u32]) -> NarrowScan {
    let module = load_words(words).expect("Produced invalid SPIR-V");
    let header = module.header.as_ref().expect("missing SPIR-V header");
    let bound = header.bound as usize;

    assert!(
        !module.capabilities.iter().any(|i| matches!(
            i.operands.as_slice(),
            [Operand::Capability(
                spirv::Capability::RoundingModeRTE | spirv::Capability::RoundingModeRTZ
            )]
        )) && !module.extensions.iter().any(|i| {
            matches!(
                i.operands.as_slice(),
                [Operand::LiteralString(s)] if s == "SPV_KHR_float_controls"
            )
        }) && !module.execution_modes.iter().any(|i| matches!(
            i.operands.as_slice(),
            [
                _,
                Operand::ExecutionMode(
                    spirv::ExecutionMode::RoundingModeRTE | spirv::ExecutionMode::RoundingModeRTZ
                ),
                ..
            ]
        )),
        "unexpected float-controls capability, extension, or execution mode",
    );

    let mut float_widths = vec![0u32; bound];
    let mut vec_components = vec![0u32; bound];
    let mut is_storage_ptr_ty = vec![false; bound];
    for inst in &module.types_global_values {
        match (inst.class.opcode, inst.result_id, inst.operands.as_slice()) {
            (spirv::Op::TypeFloat, Some(id), [Operand::LiteralBit32(width)]) => {
                float_widths[id as usize] = *width;
            }
            (spirv::Op::TypeVector, Some(id), [Operand::IdRef(comp), ..]) => {
                vec_components[id as usize] = *comp;
            }
            (
                spirv::Op::TypePointer,
                Some(id),
                [Operand::StorageClass(spirv::StorageClass::StorageBuffer), ..],
            ) => {
                is_storage_ptr_ty[id as usize] = true;
            }
            _ => {}
        }
    }

    let mut rte_targets = Vec::new();
    for inst in &module.annotations {
        let mentions_fp_rounding = inst
            .operands
            .iter()
            .any(|op| matches!(op, Operand::Decoration(spirv::Decoration::FPRoundingMode)));
        if !mentions_fp_rounding {
            continue;
        }
        match (inst.class.opcode, inst.operands.as_slice()) {
            (
                spirv::Op::Decorate,
                [Operand::IdRef(target), Operand::Decoration(spirv::Decoration::FPRoundingMode), Operand::FPRoundingMode(spirv::FPRoundingMode::RTE)],
            ) => {
                rte_targets.push(*target);
            }
            _ => panic!("unexpected FPRoundingMode annotation: {inst:?}"),
        }
    }

    let mut is_storage_ptr = vec![false; bound];
    let mut narrows = Vec::new();
    let mut rte_target_uses = vec![(0usize, 0usize); bound];

    for func in &module.functions {
        for block in &func.blocks {
            for inst in &block.instructions {
                if let (Some(ty), Some(id)) = (inst.result_type, inst.result_id) {
                    if is_storage_ptr_ty[ty as usize] {
                        is_storage_ptr[id as usize] = true;
                    }
                }
                if inst.class.opcode == spirv::Op::FConvert {
                    let ty = inst.result_type.unwrap() as usize;
                    let scalar_ty = if vec_components[ty] != 0 {
                        vec_components[ty] as usize
                    } else {
                        ty
                    };
                    if float_widths[scalar_ty] == 16 {
                        narrows.push(inst.result_id.unwrap());
                    }
                }
            }
        }
        for block in &func.blocks {
            for inst in &block.instructions {
                for op in &inst.operands {
                    if let Operand::IdRef(id)
                    | Operand::IdMemorySemantics(id)
                    | Operand::IdScope(id) = op
                    {
                        rte_target_uses[*id as usize].1 += 1;
                    }
                }
                if let (spirv::Op::Store, [Operand::IdRef(ptr), Operand::IdRef(obj), ..]) =
                    (inst.class.opcode, inst.operands.as_slice())
                {
                    if is_storage_ptr[*ptr as usize] {
                        rte_target_uses[*obj as usize].0 += 1;
                    }
                }
            }
        }
    }

    NarrowScan {
        version: header.version(),
        narrows,
        rte_targets,
        rte_target_uses,
    }
}

fn validate_spirv(name: &str, lang_version: (u8, u8), words: &[u32]) {
    if cfg!(miri) {
        return;
    }

    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let target_env = match lang_version {
        (1, 0) => "vulkan1.0",
        (1, 3) => "vulkan1.1",
        (1, 6) => "vulkan1.3",
        other => panic!("{name}: unsupported SPIR-V version {other:?}"),
    };

    let mut child = Command::new("spirv-val")
        .args(["--target-env", target_env, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect(
            "Failed to execute spirv-val. It can be installed \
            by installing the Vulkan SDK and adding it to your path.",
        );

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let write_res = child.stdin.take().unwrap().write_all(&bytes);
    let output = child
        .wait_with_output()
        .expect("failed to wait for spirv-val");
    assert!(
        output.status.success(),
        "{name} ({target_env}): spirv-val rejected naga output:\n{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout),
    );
    write_res.unwrap_or_else(|e| panic!("{name} ({target_env}): failed writing to spirv-val: {e}"));
}

fn check_module(
    name: &str,
    wgsl: &str,
    options: &spv::Options<'_>,
    expected_decorated: usize,
    expected_undecorated: usize,
) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("{name}: WGSL parse failed:\n{}", e.emit_to_string(wgsl)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: validation failed: {e:?}"));
    let words = spv::write_vec(&module, &info, options, None)
        .unwrap_or_else(|e| panic!("{name}: spv::write_vec failed: {e:?}"));
    validate_spirv(name, options.lang_version, &words);
    let scan = scan(&words);

    assert_eq!(scan.version, options.lang_version, "{name}: SPIR-V version");
    assert_eq!(
        scan.narrows.len(),
        expected_decorated + expected_undecorated,
        "{name}: unexpected f16 OpFConvert count: {:?} (decorated: {:?})",
        scan.narrows,
        scan.rte_targets,
    );
    assert_eq!(
        scan.rte_targets.len(),
        expected_decorated,
        "{name}: unexpected FPRoundingMode RTE count: {:?} (narrows: {:?})",
        scan.rte_targets,
        scan.narrows,
    );

    let mut unique = scan.rte_targets.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(
        unique.len(),
        scan.rte_targets.len(),
        "{name}: duplicate FPRoundingMode decorations: {:?}",
        scan.rte_targets,
    );
    for &target in &scan.rte_targets {
        assert!(
            scan.narrows.contains(&target),
            "{name}: FPRoundingMode RTE on non-narrowing %{target} (narrows: {:?})",
            scan.narrows,
        );
        assert_eq!(
            scan.rte_target_uses[target as usize],
            (1, 1),
            "{name}: decorated %{target} must have (1 StorageBuffer OpStore use, 1 total use)",
        );
    }
}

fn spv_options(
    lang_version: (u8, u8),
    buffer: BoundsCheckPolicy,
    flags: spv::WriterFlags,
) -> spv::Options<'static> {
    spv::Options {
        lang_version,
        flags,
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            buffer,
            ..Default::default()
        },
        ..Default::default()
    }
}

const POSITIVE_STORAGE_WGSL: &str = "
enable f16;
enable wgpu_f64;

struct Rec {
    pad: u32,
    h: f16,
}

@group(0) @binding(0) var<storage, read> f32s: array<f32>;
@group(0) @binding(1) var<storage, read> f64s: array<f64>;
@group(0) @binding(2) var<storage, read_write> out_s: array<f16>;
@group(0) @binding(3) var<storage, read_write> out_v2: array<vec2<f16>>;
@group(0) @binding(4) var<storage, read_write> out_v3: array<vec3<f16>>;
@group(0) @binding(5) var<storage, read_write> out_v4: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read_write> out_rec: Rec;
@group(0) @binding(7) var<storage, read_write> out_m: array<mat2x2<f16>>;

fn store_via_let_ptr(idx: u32, x: f32) {
    let p: ptr<storage, f16, read_write> = &out_s[idx];
    *p = f16(x);
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    out_s[g.x] = f16(f32s[g.x]);
    out_s[g.x + 1u] = f16(f64s[g.x]);
    out_v2[g.x] = vec2<f16>(vec2<f32>(f32s[g.x], f32s[g.x + 1u]));
    out_v2[g.x + 1u] = vec2<f16>(vec2<f64>(f64s[g.x], f64s[g.x + 1u]));
    out_v3[g.x] = vec3<f16>(vec3<f32>(f32s[g.x]));
    out_v4[g.x] = vec4<f16>(vec4<f32>(f32s[g.x]));
    out_v4[g.x][1] = f16(f32s[g.x + 2u]);
    out_v4[g.x][g.y] = f16(f32s[g.x + 3u]);
    out_rec.h = f16(f32s[0]);
    out_m[g.x][0] = vec2<f16>(vec2<f32>(f32s[g.x], f32s[0]));
    out_m[g.x][1][g.y] = f16(f32s[g.y]);
    let narrowed = f16(f32s[g.z]);
    out_s[g.z] = narrowed;
    store_via_let_ptr(g.x + 2u, f32s[g.x]);
}
";

const NEGATIVE_UNDECORATED_WGSL: &str = "
enable f16;

var<workgroup> wg_h: f16;
var<private> priv_h: f16;

@group(0) @binding(0) var<storage, read> i: array<f32>;
@group(0) @binding(1) var<storage, read> iv: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> im: array<mat2x2<f32>>;
@group(0) @binding(3) var<storage, read_write> o: array<f16>;
@group(0) @binding(4) var<storage, read_write> ov: array<vec2<f16>>;
@group(0) @binding(5) var<storage, read_write> om: array<mat2x2<f16>>;

fn store_fn_ptr(p: ptr<function, f16>, x: f32) {
    *p = f16(x);
}

fn discarded_tail(x: f32) {
    let dead = f16(x);
    {
        return;
    }
    o[0] = dead;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let reused = f16(i[0]);
    o[0] = reused;
    o[1] = reused;

    let mixed = f16(i[10]);
    o[6] = mixed;
    o[7] = mixed + 1.0h;

    o[2] = f16(i[1]) + 1.0h;

    wg_h = f16(i[2]);
    priv_h = f16(i[3]);
    var local_h = f16(i[4]);
    store_fn_ptr(&local_h, i[5]);
    o[3] = wg_h + priv_h + local_h;

    // `f16(h)` / `vec2<f16>(hv)` alias `h` / `hv` in `write_as_expression`,
    // so storing the identity cast must not decorate a reused narrowing.
    let h_id = f16(i[6]);
    o[4] = f16(h_id);
    o[5] = h_id * 2.0h;

    let hv_id = vec2<f16>(iv[0]);
    ov[0] = vec2<f16>(hv_id);
    ov[1] = hv_id * vec2<f16>(2.0h);

    ov[2] = vec2<f16>(f16(i[7]), f16(i[8]));
    om[g.x] = mat2x2<f16>(im[g.x]);

    discarded_tail(i[9]);
}
";

const NO_F16_NARROW_WGSL: &str = "
enable f16;
enable wgpu_f64;
enable wgpu_int16;

@group(0) @binding(0) var<storage, read> d: array<f64>;
@group(0) @binding(1) var<storage, read> h: array<f16>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> si: array<i32>;
@group(0) @binding(4) var<storage, read> ui: array<u32>;
@group(0) @binding(5) var<storage, read> sv: array<vec2<i32>>;
@group(0) @binding(6) var<storage, read> fv: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> of32: array<f32>;
@group(0) @binding(8) var<storage, read_write> of16: array<f16>;
@group(0) @binding(9) var<storage, read_write> ov16: array<vec2<f16>>;
@group(0) @binding(10) var<storage, read_write> oi16: array<i16>;
@group(0) @binding(11) var<storage, read_write> ou16: array<u16>;
@group(0) @binding(12) var<storage, read_write> ovi16: array<vec2<i16>>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    of32[g.x * 2u] = f32(d[g.x]);
    of32[g.x * 2u + 1u] = f32(h[g.x]);
    of16[g.x * 4u] = f16(h[g.x]);
    of16[g.x * 4u + 1u] = f16(si[g.x]);
    of16[g.x * 4u + 2u] = f16(ui[g.x]);
    of16[g.x * 4u + 3u] = f16(ui[g.x] != 0u);
    ov16[g.x * 3u] = vec2<f16>(sv[g.x]);
    ov16[g.x * 3u + 1u] = vec2<f16>(vec2<u32>(ui[g.x], ui[g.x + 1u]));
    ov16[g.x * 3u + 2u] = vec2<f16>(vec2<bool>(ui[g.x] != 0u, si[g.x] != 0i));
    oi16[g.x] = i16(x[g.x]);
    ou16[g.x] = u16(x[g.x]);
    ovi16[g.x] = vec2<i16>(fv[g.x]);
    return;
    of16[0] = f16(x[0]);
}
";

#[test]
fn direct_storage_narrowings_are_decorated() {
    let opts_10 = spv_options(
        (1, 0),
        BoundsCheckPolicy::Unchecked,
        spv::WriterFlags::DEBUG,
    );
    check_module("spv1.0 unchecked", POSITIVE_STORAGE_WGSL, &opts_10, 13, 0);

    let opts_rzsw = spv_options(
        (1, 0),
        BoundsCheckPolicy::ReadZeroSkipWrite,
        spv::WriterFlags::empty(),
    );
    check_module("spv1.0 rzsw", POSITIVE_STORAGE_WGSL, &opts_rzsw, 13, 0);

    let opts_13 = spv_options(
        (1, 3),
        BoundsCheckPolicy::Unchecked,
        spv::WriterFlags::empty(),
    );
    check_module("spv1.3 unchecked", POSITIVE_STORAGE_WGSL, &opts_13, 13, 0);

    let mut opts_16_restrict = spv_options(
        (1, 6),
        BoundsCheckPolicy::Restrict,
        spv::WriterFlags::empty(),
    );
    opts_16_restrict.use_storage_input_output_16 = false;
    check_module(
        "spv1.6 restrict",
        POSITIVE_STORAGE_WGSL,
        &opts_16_restrict,
        13,
        0,
    );
}

#[test]
fn non_qualifying_conversions_are_not_decorated() {
    let opts_rzsw = spv_options(
        (1, 0),
        BoundsCheckPolicy::ReadZeroSkipWrite,
        spv::WriterFlags::empty(),
    );
    check_module(
        "negative rzsw",
        NEGATIVE_UNDECORATED_WGSL,
        &opts_rzsw,
        0,
        14,
    );

    let opts_unchecked = spv_options(
        (1, 0),
        BoundsCheckPolicy::Unchecked,
        spv::WriterFlags::empty(),
    );
    check_module("no f16 narrow", NO_F16_NARROW_WGSL, &opts_unchecked, 0, 0);
}
