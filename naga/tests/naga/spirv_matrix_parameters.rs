/*!
Test `spv::WriterFlags::COPY_MATRIX_PARAMETERS`.
*/

#![cfg(all(feature = "wgsl-in", spv_out))]

use alloc::borrow::Cow;

use naga::back::spv;

const SOURCE: &str = include_str!("../in/wgsl/spv-copy-matrix-parameters.wgsl");

/// The sorted opcodes of each function, in module order.
fn opcodes_per_function(flags: spv::WriterFlags) -> Vec<Vec<String>> {
    let module = naga::front::wgsl::parse_str(SOURCE).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let options = spv::Options {
        flags,
        ..Default::default()
    };
    let words = spv::write_vec(Cow::Borrowed(&module), &info, &options, None).unwrap();
    let module = rspirv::dr::load_words(words).unwrap();
    module
        .functions
        .iter()
        .map(|function| {
            let mut opcodes: Vec<String> = function
                .all_inst_iter()
                .map(|instruction| format!("{:?}", instruction.class.opcode))
                .collect();
            opcodes.sort();
            opcodes
        })
        .collect()
}

/// The only instructions the flag adds are a variable, a store and a load for each
/// matrix parameter that a function passes on, and it removes none.
#[test]
fn copies_only_forwarded_matrix_parameters() {
    let flags = spv::Options::default().flags;
    let without = opcodes_per_function(flags);
    let with = opcodes_per_function(flags | spv::WriterFlags::COPY_MATRIX_PARAMETERS);
    assert_eq!(without.len(), with.len());

    // `inner`, `outer`, `transformed`, `main`: only `outer` passes its two
    // matrix parameters on.
    let copies = [0, 2, 0, 0];
    for ((without, with), copies) in without.iter().zip(&with).zip(copies) {
        let mut expected = without.clone();
        for _ in 0..copies {
            expected.extend(["Variable", "Store", "Load"].map(String::from));
        }
        expected.sort();
        assert_eq!(with, &expected);
    }
}
