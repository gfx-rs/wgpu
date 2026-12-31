#![cfg(feature = "spv-in")]

use naga::valid::{
    Capabilities, GlobalVariableError, ModuleInfo, ValidationError, ValidationFlags, Validator,
};
use rspirv::binary::Assemble as _;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{
    AddressingModel, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl,
    MemoryModel, MemorySemantics, Op, Scope, StorageClass,
};

#[cfg(not(miri))]
#[track_caller]
fn validate_spirv_words(words: &[u32], environment: &str, context: &str) {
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

fn parse_spv(words: &[u32]) -> Result<naga::Module, naga::front::spv::Error> {
    naga::front::spv::parse_u8_slice(
        bytemuck::cast_slice(words),
        &naga::front::spv::Options::default(),
    )
}

fn validate_module(
    module: &naga::Module,
) -> Result<ModuleInfo, Box<naga::WithSpan<ValidationError>>> {
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(module)
}

fn new_compute_builder(version: (u8, u8)) -> (Builder, u32, u32) {
    let mut b = Builder::new();
    b.set_version(version.0, version.1);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    (b, void_ty, fn_ty)
}

fn finish_compute_entry(mut b: Builder, main_fn: u32, iface: impl AsRef<[u32]>) -> Vec<u32> {
    b.entry_point(ExecutionModel::GLCompute, main_fn, "main", iface);
    b.execution_mode(main_fn, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}

fn raw_type_struct(b: &mut Builder, members: impl IntoIterator<Item = u32>) -> u32 {
    let id = b.id();
    let ops = members.into_iter().map(Operand::IdRef).collect();
    b.module_mut()
        .types_global_values
        .push(Instruction::new(Op::TypeStruct, None, Some(id), ops));
    id
}

#[test]
fn workgroup_null_initializer_folds_to_none() {
    let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
    let u32_ty = b.type_int(32, 0);
    let s_a = raw_type_struct(&mut b, [u32_ty]);
    let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_a);
    let null_s = b.constant_null(s_a);
    let gv_wg = b.variable(ptr_wg, None, StorageClass::Workgroup, Some(null_s));
    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let words = finish_compute_entry(b, main_fn, [gv_wg]);

    #[cfg(not(miri))]
    validate_spirv_words(&words, "vulkan1.2", "Workgroup OpConstantNull initializer");

    let imported = parse_spv(&words).unwrap();
    validate_module(&imported).unwrap();
    assert_eq!(imported.global_variables.len(), 1);
    assert!(imported
        .global_variables
        .iter()
        .all(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup && gv.init.is_none()));
    assert!(imported
        .global_expressions
        .iter()
        .all(|(_, expr)| !matches!(*expr, naga::Expression::Constant(_))));

    // Sharing the same `OpConstantNull` between a `Workgroup` variable and a `Private` variable
    // (plus referencing it in a function body) must fold only the `Workgroup` initializer while
    // keeping the `Private` initializer intact.
    let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
    let u32_ty = b.type_int(32, 0);
    let s_a = raw_type_struct(&mut b, [u32_ty]);
    let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_a);
    let ptr_priv = b.type_pointer(None, StorageClass::Private, s_a);
    let null_s = b.constant_null(s_a);
    let gv_wg = b.variable(ptr_wg, None, StorageClass::Workgroup, Some(null_s));
    let gv_priv = b.variable(ptr_priv, None, StorageClass::Private, Some(null_s));
    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    b.store(gv_priv, null_s, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let shared_words = finish_compute_entry(b, main_fn, [gv_wg, gv_priv]);

    #[cfg(not(miri))]
    validate_spirv_words(
        &shared_words,
        "vulkan1.2",
        "Shared OpConstantNull between Workgroup and Private",
    );

    let shared = parse_spv(&shared_words).unwrap();
    validate_module(&shared).unwrap();
    let wg_inits: Vec<_> = shared
        .global_variables
        .iter()
        .filter(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup)
        .map(|(_, gv)| gv.init.is_some())
        .collect();
    let priv_inits: Vec<_> = shared
        .global_variables
        .iter()
        .filter(|(_, gv)| gv.space == naga::AddressSpace::Private)
        .map(|(_, gv)| gv.init.is_some())
        .collect();
    assert_eq!(wg_inits, [false]);
    assert_eq!(priv_inits, [true]);
}

#[test]
fn workgroup_null_initializer_allows_atomic_upgrade() {
    let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
    let u32_ty = b.type_int(32, 0);
    let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, u32_ty);
    let null_u32 = b.constant_null(u32_ty);
    let c_scope = b.constant_bit32(u32_ty, Scope::Workgroup as u32);
    let c_sem = b.constant_bit32(u32_ty, MemorySemantics::empty().bits());
    let c_one = b.constant_bit32(u32_ty, 1);
    let gv_wg = b.variable(ptr_wg, None, StorageClass::Workgroup, Some(null_u32));
    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    b.atomic_i_add(u32_ty, None, gv_wg, c_scope, c_sem, c_one)
        .unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let words = finish_compute_entry(b, main_fn, [gv_wg]);

    #[cfg(not(miri))]
    validate_spirv_words(&words, "vulkan1.2", "Workgroup OpConstantNull with atomic");

    let imported = parse_spv(&words).unwrap();
    validate_module(&imported).unwrap();
    assert_eq!(imported.global_variables.len(), 1);
    let (_, gv) = imported.global_variables.iter().next().unwrap();
    assert_eq!(gv.space, naga::AddressSpace::WorkGroup);
    assert!(gv.init.is_none());
    assert_eq!(
        imported.types[gv.ty].inner,
        naga::TypeInner::Atomic(naga::Scalar::U32),
    );
}

#[cfg(all(feature = "wgsl-in", feature = "spv-out"))]
#[test]
fn workgroup_native_zero_init_roundtrips_through_spv_in() {
    let source = r#"
        @group(0) @binding(0) var<storage, read_write> out: array<u32, 2>;
        var<workgroup> shared_val: u32;
        var<workgroup> shared_atomic: atomic<u32>;

        @compute @workgroup_size(1)
        fn main() {
            shared_val += 1u;
            let prev = atomicAdd(&shared_atomic, 2u);
            workgroupBarrier();
            out[0] = shared_val;
            out[1] = prev + atomicLoad(&shared_atomic);
        }
    "#;
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = validate_module(&module).unwrap();
    let options = naga::back::spv::Options {
        lang_version: (1, 6),
        zero_initialize_workgroup_memory:
            naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native,
        ..Default::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None).unwrap();

    // Ensure `spv-out` actually emitted `OpConstantNull` initializers on both `Workgroup` globals.
    let binary = rspirv::dr::load_words(&words).unwrap();
    let wg_init_count = binary
        .types_global_values
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Workgroup))
                && inst.operands.len() == 2
        })
        .count();
    assert_eq!(wg_init_count, 2);

    #[cfg(not(miri))]
    validate_spirv_words(&words, "vulkan1.3", "Native workgroup zero-init roundtrip");

    let imported = parse_spv(&words).unwrap();
    validate_module(&imported).unwrap();
    let wg_globals: Vec<_> = imported
        .global_variables
        .iter()
        .filter(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup)
        .collect();
    assert_eq!(wg_globals.len(), 2);
    assert!(wg_globals.iter().all(|(_, gv)| gv.init.is_none()));
}

#[test]
fn workgroup_invalid_initializers_are_rejected() {
    let build_wg_case = |build_var: fn(&mut Builder) -> u32| -> Vec<u32> {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
        let gv = build_var(&mut b);
        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        finish_compute_entry(b, main_fn, [gv])
    };

    let cases: [(&str, Vec<u32>); 7] = [
        (
            "type_id_mismatch",
            build_wg_case(|b| {
                let u32_ty = b.type_int(32, 0);
                let s_a = raw_type_struct(b, [u32_ty]);
                let s_b = raw_type_struct(b, [u32_ty]);
                let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_a);
                let init = b.constant_null(s_b);
                b.variable(ptr_wg, None, StorageClass::Workgroup, Some(init))
            }),
        ),
        (
            "scalar_zero_constant",
            build_wg_case(|b| {
                let u32_ty = b.type_int(32, 0);
                let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, u32_ty);
                let init = b.constant_bit32(u32_ty, 0);
                b.variable(ptr_wg, None, StorageClass::Workgroup, Some(init))
            }),
        ),
        (
            "bool_false_constant",
            build_wg_case(|b| {
                let bool_ty = b.type_bool();
                let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, bool_ty);
                let init = b.constant_false(bool_ty);
                b.variable(ptr_wg, None, StorageClass::Workgroup, Some(init))
            }),
        ),
        (
            "zero_composite",
            build_wg_case(|b| {
                let u32_ty = b.type_int(32, 0);
                let s_a = raw_type_struct(b, [u32_ty]);
                let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_a);
                let c0 = b.constant_bit32(u32_ty, 0);
                let init = b.constant_composite(s_a, [c0]);
                b.variable(ptr_wg, None, StorageClass::Workgroup, Some(init))
            }),
        ),
        (
            "undef",
            build_wg_case(|b| {
                let u32_ty = b.type_int(32, 0);
                let s_a = raw_type_struct(b, [u32_ty]);
                let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_a);
                let init = b.undef(s_a, None);
                b.variable(ptr_wg, None, StorageClass::Workgroup, Some(init))
            }),
        ),
        (
            "spec_id_null",
            build_wg_case(|b| {
                let u32_ty = b.type_int(32, 0);
                let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, u32_ty);
                let init = b.constant_null(u32_ty);
                b.decorate(init, Decoration::SpecId, [Operand::LiteralBit32(0)]);
                b.variable(ptr_wg, None, StorageClass::Workgroup, Some(init))
            }),
        ),
        (
            "mismatched_pointer_space",
            build_wg_case(|b| {
                let u32_ty = b.type_int(32, 0);
                let s_a = raw_type_struct(b, [u32_ty]);
                let ptr_priv = b.type_pointer(None, StorageClass::Private, s_a);
                let init = b.constant_null(s_a);
                b.variable(ptr_priv, None, StorageClass::Workgroup, Some(init))
            }),
        ),
    ];

    for (label, words) in cases {
        let imported = parse_spv(&words).unwrap();
        assert_eq!(imported.global_variables.len(), 1, "{label}");
        assert!(
            imported
                .global_variables
                .iter()
                .all(|(_, gv)| gv.init.is_some()),
            "{label}: invalid initializer must not fold to None",
        );
        let Err(err) = validate_module(&imported) else {
            panic!("{label}: expected validation failure");
        };
        assert!(
            matches!(
                err.as_inner(),
                ValidationError::GlobalVariable {
                    source: GlobalVariableError::InitializerNotAllowed(
                        naga::AddressSpace::WorkGroup,
                    ),
                    ..
                }
            ),
            "{label}: expected InitializerNotAllowed(WorkGroup), got {err:?}",
        );
    }

    // `OpConstantNull` on a non-`Workgroup` interface variable (e.g. `Uniform`) must not fold.
    let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
    let u32_ty = b.type_int(32, 0);
    let block_ty = raw_type_struct(&mut b, [u32_ty]);
    b.decorate(block_ty, Decoration::Block, []);
    b.member_decorate(block_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let ptr_ubo = b.type_pointer(None, StorageClass::Uniform, block_ty);
    let null_block = b.constant_null(block_ty);
    let gv_ubo = b.variable(ptr_ubo, None, StorageClass::Uniform, Some(null_block));
    b.decorate(
        gv_ubo,
        Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(gv_ubo, Decoration::Binding, [Operand::LiteralBit32(0)]);
    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let ubo_words = finish_compute_entry(b, main_fn, [gv_ubo]);

    let ubo_imported = parse_spv(&ubo_words).unwrap();
    assert!(ubo_imported
        .global_variables
        .iter()
        .all(|(_, gv)| gv.init.is_some()));
    let Err(err) = validate_module(&ubo_imported) else {
        panic!("uniform_null: expected validation failure");
    };
    assert!(
        matches!(
            err.as_inner(),
            ValidationError::GlobalVariable {
                source: GlobalVariableError::InitializerNotAllowed(naga::AddressSpace::Uniform),
                ..
            }
        ),
        "uniform_null: expected InitializerNotAllowed(Uniform), got {err:?}",
    );
}
