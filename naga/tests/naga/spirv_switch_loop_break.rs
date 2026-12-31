//! Regression tests for https://github.com/gfx-rs/wgpu/issues/11163:
//! A branch from inside a SPIR-V `OpSwitch` construct to an enclosing loop's
//! merge block must exit the loop, not just break out of the switch.

#![cfg(all(feature = "spv-in", feature = "wgsl-out", feature = "wgsl-in"))]

use rspirv::binary::Assemble as _;
use rspirv::dr::Builder;
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
    FunctionControl, LoopControl, MemoryModel, SelectionControl, StorageClass,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Returns `true` if `block` contains a `Statement::Break` that exits the
/// immediately enclosing `Loop` (i.e., without entering a `Switch` or nested `Loop`).
fn block_has_direct_break(block: &naga::Block) -> bool {
    for stmt in block.iter() {
        match *stmt {
            naga::Statement::Break => return true,
            naga::Statement::Block(ref inner) => {
                if block_has_direct_break(inner) {
                    return true;
                }
            }
            naga::Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                if block_has_direct_break(accept) || block_has_direct_break(reject) {
                    return true;
                }
            }
            naga::Statement::Loop { .. } | naga::Statement::Switch { .. } => {}
            _ => {}
        }
    }
    false
}

fn find_first_loop(block: &naga::Block) -> Option<(&naga::Block, &naga::Block)> {
    for stmt in block.iter() {
        match *stmt {
            naga::Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => return Some((body, continuing)),
            naga::Statement::Block(ref inner) => {
                if let Some(found) = find_first_loop(inner) {
                    return Some(found);
                }
            }
            naga::Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                if let Some(found) = find_first_loop(accept).or_else(|| find_first_loop(reject)) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_loop_function(module: &naga::Module) -> (&naga::Function, &naga::Block) {
    for (_, f) in module.functions.iter() {
        if let Some((loop_body, _)) = find_first_loop(&f.body) {
            return (f, loop_body);
        }
    }
    for ep in &module.entry_points {
        if let Some((loop_body, _)) = find_first_loop(&ep.function.body) {
            return (&ep.function, loop_body);
        }
    }
    panic!("expected a Loop statement in parsed module");
}

fn parse_validate_and_roundtrip_wgsl(words: &[u32]) -> (naga::Module, String) {
    let bytes = words_to_bytes(words);

    // If `spirv-val` is installed in the test environment, validate our test input too.
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write as _;
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "test SPIR-V input failed spirv-val:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let module = naga::front::spv::parse_u8_slice(
        &bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: false,
            block_ctx_dump_prefix: None,
        },
    )
    .expect("SPIR-V should parse");

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .expect("parsed SPIR-V module should validate");

    let wgsl =
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("WGSL emission should succeed");

    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("emitted WGSL failed to parse:\n{wgsl}\nerror: {e}"));
    validator
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("emitted WGSL failed validation:\n{wgsl}\nerror: {e:?}"));

    (module, wgsl)
}

/// Builds a compute shader header with a single `GlobalInvocationId` input so
/// conditions are runtime values rather than constants.
fn start_compute_shader() -> (Builder, u32, u32, u32, u32, u32, u32) {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, 0);
    let i32_ty = b.type_int(32, 1);
    let v3u32_ty = b.type_vector(u32_ty, 3);
    let ptr_in_v3u32 = b.type_pointer(None, StorageClass::Input, v3u32_ty);
    let ptr_in_u32 = b.type_pointer(None, StorageClass::Input, u32_ty);

    let gid = b.variable(ptr_in_v3u32, None, StorageClass::Input, None);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [BuiltIn::GlobalInvocationId.into()],
    );

    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.entry_point(ExecutionModel::GLCompute, main_fn, "main", [gid]);
    b.execution_mode(main_fn, ExecutionMode::LocalSize, [1, 1, 1]);

    b.begin_block(None).unwrap();
    let u32_0 = b.constant_bit32(u32_ty, 0);
    let gid_x_ptr = b.access_chain(ptr_in_u32, None, gid, [u32_0]).unwrap();
    let gid_x = b.load(u32_ty, None, gid_x_ptr, None, []).unwrap();

    (b, bool_ty, u32_ty, i32_ty, gid_x, u32_0, main_fn)
}

/// Reproduces the exact slangc pattern from #11163:
/// `loop { switch 0 { default: { if (cond) {} else { break_loop; } if (skip) { break_switch; } } } continue; }`
#[test]
fn loop_exit_from_one_case_switch() {
    let (mut b, bool_ty, u32_ty, i32_ty, gid_x, u32_0, _main_fn) = start_compute_shader();
    let i32_0 = b.constant_bit32(i32_ty, 0);
    let u32_1 = b.constant_bit32(u32_ty, 1);
    let u32_2 = b.constant_bit32(u32_ty, 2);

    let loop_hdr = b.id();
    let sw_hdr = b.id();
    let sw_body = b.id();
    let after_exit_check = b.id();
    let work_bb = b.id();
    let sw_merge = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_hdr)).unwrap();
    b.loop_merge(loop_merge, loop_cont, LoopControl::NONE, [])
        .unwrap();
    b.branch(sw_hdr).unwrap();

    b.begin_block(Some(sw_hdr)).unwrap();
    b.selection_merge(sw_merge, SelectionControl::NONE).unwrap();
    b.switch(i32_0, sw_body, []).unwrap();

    b.begin_block(Some(sw_body)).unwrap();
    let keep_going = b.u_less_than(bool_ty, None, gid_x, u32_2).unwrap();
    b.selection_merge(after_exit_check, SelectionControl::NONE)
        .unwrap();
    b.branch_conditional(keep_going, after_exit_check, loop_merge, [])
        .unwrap();

    b.begin_block(Some(after_exit_check)).unwrap();
    let skip = b.i_equal(bool_ty, None, gid_x, u32_0).unwrap();
    b.selection_merge(work_bb, SelectionControl::NONE).unwrap();
    b.branch_conditional(skip, sw_merge, work_bb, []).unwrap();

    b.begin_block(Some(work_bb)).unwrap();
    let _sum = b.i_add(u32_ty, None, gid_x, u32_1).unwrap();
    b.branch(sw_merge).unwrap();

    b.begin_block(Some(sw_merge)).unwrap();
    b.branch(loop_cont).unwrap();

    b.begin_block(Some(loop_cont)).unwrap();
    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let words = b.module().assemble();
    let (module, wgsl) = parse_validate_and_roundtrip_wgsl(&words);

    let (_, loop_body) = find_loop_function(&module);
    assert!(
        block_has_direct_break(loop_body),
        "loop body must contain a direct break exiting the loop, got WGSL:\n{wgsl}"
    );
}

/// A loop exit from inside a nested `OpSwitch` inside an outer `OpSwitch`
/// must propagate out of both switches and break the enclosing loop.
#[test]
fn loop_exit_from_nested_switch() {
    let (mut b, bool_ty, u32_ty, i32_ty, gid_x, _u32_0, _main_fn) = start_compute_shader();
    let i32_0 = b.constant_bit32(i32_ty, 0);
    let u32_1 = b.constant_bit32(u32_ty, 1);

    let loop_hdr = b.id();
    let outer_sw_hdr = b.id();
    let outer_sw_body = b.id();
    let inner_sw_body = b.id();
    let inner_after = b.id();
    let inner_sw_merge = b.id();
    let outer_sw_merge = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_hdr)).unwrap();
    b.loop_merge(loop_merge, loop_cont, LoopControl::NONE, [])
        .unwrap();
    b.branch(outer_sw_hdr).unwrap();

    b.begin_block(Some(outer_sw_hdr)).unwrap();
    b.selection_merge(outer_sw_merge, SelectionControl::NONE)
        .unwrap();
    b.switch(i32_0, outer_sw_body, []).unwrap();

    b.begin_block(Some(outer_sw_body)).unwrap();
    b.selection_merge(inner_sw_merge, SelectionControl::NONE)
        .unwrap();
    b.switch(i32_0, inner_sw_body, []).unwrap();

    b.begin_block(Some(inner_sw_body)).unwrap();
    let exit_loop = b.i_equal(bool_ty, None, gid_x, u32_1).unwrap();
    b.selection_merge(inner_after, SelectionControl::NONE)
        .unwrap();
    b.branch_conditional(exit_loop, loop_merge, inner_after, [])
        .unwrap();

    b.begin_block(Some(inner_after)).unwrap();
    b.branch(inner_sw_merge).unwrap();

    b.begin_block(Some(inner_sw_merge)).unwrap();
    b.branch(outer_sw_merge).unwrap();

    b.begin_block(Some(outer_sw_merge)).unwrap();
    b.branch(loop_cont).unwrap();

    b.begin_block(Some(loop_cont)).unwrap();
    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let words = b.module().assemble();
    let (module, wgsl) = parse_validate_and_roundtrip_wgsl(&words);

    let (_, loop_body) = find_loop_function(&module);
    assert!(
        block_has_direct_break(loop_body),
        "outer loop body must break after nested switches, got WGSL:\n{wgsl}"
    );
    let outer_switch = loop_body
        .iter()
        .find_map(|s| match *s {
            naga::Statement::Switch { ref cases, .. } => Some(cases),
            _ => None,
        })
        .expect("expected outer Switch");
    assert!(
        block_has_direct_break(&outer_switch.last().unwrap().body),
        "outer switch case must break after inner switch, got WGSL:\n{wgsl}"
    );
}

/// An `OpSwitch` whose `default` case branches unconditionally to the enclosing loop's merge block.
#[test]
fn loop_exit_from_switch_default_branch() {
    let (mut b, _bool_ty, _u32_ty, i32_ty, gid_x, _u32_0, _main_fn) = start_compute_shader();
    let sel = b.bitcast(i32_ty, None, gid_x).unwrap();

    let loop_hdr = b.id();
    let sw_hdr = b.id();
    let case0 = b.id();
    let default_bb = b.id();
    let sw_merge = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_hdr)).unwrap();
    b.loop_merge(loop_merge, loop_cont, LoopControl::NONE, [])
        .unwrap();
    b.branch(sw_hdr).unwrap();

    b.begin_block(Some(sw_hdr)).unwrap();
    b.selection_merge(sw_merge, SelectionControl::NONE).unwrap();
    b.switch(
        sel,
        default_bb,
        [(rspirv::dr::Operand::LiteralBit32(0), case0)],
    )
    .unwrap();

    b.begin_block(Some(case0)).unwrap();
    b.branch(sw_merge).unwrap();

    b.begin_block(Some(default_bb)).unwrap();
    b.branch(loop_merge).unwrap();

    b.begin_block(Some(sw_merge)).unwrap();
    b.branch(loop_cont).unwrap();

    b.begin_block(Some(loop_cont)).unwrap();
    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let words = b.module().assemble();
    let (module, wgsl) = parse_validate_and_roundtrip_wgsl(&words);

    let (_, loop_body) = find_loop_function(&module);
    assert!(
        block_has_direct_break(loop_body),
        "loop body must break when OpSwitch default branches to loop merge, got WGSL:\n{wgsl}"
    );
}

/// Negative control: a break targeting an inner loop inside a switch must NOT
/// allocate a break flag or propagate a break out of the switch / outer loop.
#[test]
fn inner_loop_break_inside_switch_does_not_exit_outer_loop() {
    let (mut b, bool_ty, u32_ty, i32_ty, gid_x, u32_0, _main_fn) = start_compute_shader();
    let i32_0 = b.constant_bit32(i32_ty, 0);
    let u32_1 = b.constant_bit32(u32_ty, 1);

    let outer_hdr = b.id();
    let sw_hdr = b.id();
    let sw_body = b.id();
    let inner_hdr = b.id();
    let inner_body = b.id();
    let inner_cont = b.id();
    let inner_merge = b.id();
    let sw_merge = b.id();
    let outer_cont = b.id();
    let outer_merge = b.id();

    b.branch(outer_hdr).unwrap();

    b.begin_block(Some(outer_hdr)).unwrap();
    b.loop_merge(outer_merge, outer_cont, LoopControl::NONE, [])
        .unwrap();
    b.branch(sw_hdr).unwrap();

    b.begin_block(Some(sw_hdr)).unwrap();
    b.selection_merge(sw_merge, SelectionControl::NONE).unwrap();
    b.switch(i32_0, sw_body, []).unwrap();

    b.begin_block(Some(sw_body)).unwrap();
    b.branch(inner_hdr).unwrap();

    b.begin_block(Some(inner_hdr)).unwrap();
    let inner_exit = b.i_equal(bool_ty, None, gid_x, u32_0).unwrap();
    b.loop_merge(inner_merge, inner_cont, LoopControl::NONE, [])
        .unwrap();
    b.branch_conditional(inner_exit, inner_merge, inner_body, [])
        .unwrap();

    b.begin_block(Some(inner_body)).unwrap();
    b.branch(inner_cont).unwrap();

    b.begin_block(Some(inner_cont)).unwrap();
    b.branch(inner_hdr).unwrap();

    b.begin_block(Some(inner_merge)).unwrap();
    b.branch(sw_merge).unwrap();

    b.begin_block(Some(sw_merge)).unwrap();
    let outer_exit = b.i_equal(bool_ty, None, gid_x, u32_1).unwrap();
    b.branch_conditional(outer_exit, outer_merge, outer_cont, [])
        .unwrap();

    b.begin_block(Some(outer_cont)).unwrap();
    b.branch(outer_hdr).unwrap();

    b.begin_block(Some(outer_merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let words = b.module().assemble();
    let (module, wgsl) = parse_validate_and_roundtrip_wgsl(&words);

    let (func, _) = find_loop_function(&module);
    assert_eq!(
        func.local_variables.len(),
        0,
        "no loop-break flag should be allocated when only an inner loop breaks, got WGSL:\n{wgsl}"
    );
}

/// Negative control: a switch inside a loop that never breaks out of the loop
/// must not allocate a loop-break flag variable.
#[test]
fn switch_in_loop_without_loop_break_allocates_no_flag() {
    let (mut b, bool_ty, _u32_ty, i32_ty, gid_x, u32_0, _main_fn) = start_compute_shader();
    let i32_0 = b.constant_bit32(i32_ty, 0);

    let loop_hdr = b.id();
    let sw_hdr = b.id();
    let sw_body = b.id();
    let sw_merge = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_hdr)).unwrap();
    b.loop_merge(loop_merge, loop_cont, LoopControl::NONE, [])
        .unwrap();
    b.branch(sw_hdr).unwrap();

    b.begin_block(Some(sw_hdr)).unwrap();
    b.selection_merge(sw_merge, SelectionControl::NONE).unwrap();
    b.switch(i32_0, sw_body, []).unwrap();

    b.begin_block(Some(sw_body)).unwrap();
    b.branch(sw_merge).unwrap();

    b.begin_block(Some(sw_merge)).unwrap();
    let done = b.i_equal(bool_ty, None, gid_x, u32_0).unwrap();
    b.branch_conditional(done, loop_merge, loop_cont, [])
        .unwrap();

    b.begin_block(Some(loop_cont)).unwrap();
    b.branch(loop_hdr).unwrap();

    b.begin_block(Some(loop_merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let words = b.module().assemble();
    let (module, wgsl) = parse_validate_and_roundtrip_wgsl(&words);

    let (func, _) = find_loop_function(&module);
    assert_eq!(
        func.local_variables.len(),
        0,
        "no loop-break flag should be allocated when switch does not break loop, got WGSL:\n{wgsl}"
    );
}
