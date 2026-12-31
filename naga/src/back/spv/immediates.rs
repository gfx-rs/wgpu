/*!
Lowering of [`Immediate`] globals that contain `f16` values.

Vulkan does not permit 16-bit values in the `PushConstant` storage class unless the
`storagePushConstant16` device feature is enabled ([`VUID-RuntimeSpirv-storagePushConstant16-06333`]),
and a device can support `f16` arithmetic without that feature. So we declare these globals as an
array of `u32` words, and write a function that assembles the typed value from the words. For example:

```ignore
struct Immediates { a: f32, b: vec2<f16> }
var<immediate> im: Immediates;
```

is rendered as the equivalent of:

```ignore
struct Words { words: array<u32, 2> }
var<immediate> im: Words;

fn load_immediates() -> Immediates {
    return Immediates(
        bitcast<f32>(im.words[0]),
        vec2<f16>(bitcast<vec2<f16>>(im.words[1]).x, bitcast<vec2<f16>>(im.words[1]).y),
    );
}
```

`BlockContext::maybe_write_immediate_load` calls this function for each load, and applies
the indices to the result. Globals that do not contain `f16` values use their regular type.

[`Immediate`]: crate::AddressSpace::Immediate
[`VUID-RuntimeSpirv-storagePushConstant16-06333`]: https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-RuntimeSpirv-storagePushConstant16-06333
*/

use alloc::vec::Vec;

use spirv::Word;

use super::{Block, Error, GlobalVariable, Instruction, NumericType, Writer, WriterFlags};
use crate::{
    arena::{HandleSet, UniqueArena},
    proc::Alignment,
};

/// The largest immediate size that `wgpu` supports, in bytes.
const MAX_SIZE: u32 = 256;

/// Returns the types that contain `f16` values.
pub(super) fn types_with_f16(types: &UniqueArena<crate::Type>) -> HandleSet<crate::Type> {
    let mut set = HandleSet::for_arena(types);
    for (handle, ty) in types.iter() {
        let contains_f16 = match ty.inner {
            crate::TypeInner::Struct { ref members, .. } => {
                members.iter().any(|member| set.contains(member.ty))
            }
            ref inner => inner.scalar() == Some(crate::Scalar::F16),
        };
        if contains_f16 {
            set.insert(handle);
        }
    }
    set
}

/// Returns the byte offset of the element `index` in a value of type `ty`.
fn element_offset(ty: &crate::TypeInner, index: u32) -> Result<u32, Error> {
    match *ty {
        crate::TypeInner::Struct { ref members, .. } => Ok(members[index as usize].offset),
        crate::TypeInner::Matrix { rows, scalar, .. } => {
            Ok(Alignment::from(rows) * scalar.width as u32 * index)
        }
        crate::TypeInner::Vector { scalar, .. } => Ok(scalar.width as u32 * index),
        _ => Err(Error::Validation("Immediates cannot contain this type")),
    }
}

impl Writer {
    /// Writes an [`Immediate`] global that is declared as `u32` words.
    ///
    /// [`Immediate`]: crate::AddressSpace::Immediate
    pub(super) fn write_immediate_words_variable(
        &mut self,
        ir_module: &crate::Module,
        var: &crate::GlobalVariable,
    ) -> Result<GlobalVariable, Error> {
        // The load function has code for each scalar, and a short shader can nest structs
        // to declare a very large type. So limit the size of the output.
        let size = ir_module.types[var.ty].inner.size(ir_module.to_ctx());
        if size > MAX_SIZE {
            return Err(Error::Validation(
                "Immediates that contain f16 values cannot be larger than 256 bytes",
            ));
        }

        let u32_type_id = self.get_u32_type_id();
        let length_id = self.get_index_constant(size.div_ceil(4));

        let array_type_id = self.id_gen.next();
        self.decorate(array_type_id, spirv::Decoration::ArrayStride, &[4]);
        Instruction::type_array(array_type_id, u32_type_id, length_id)
            .to_words(&mut self.logical_layout.declarations);

        let block_type_id = self.id_gen.next();
        self.decorate(block_type_id, spirv::Decoration::Block, &[]);
        self.annotations.push(Instruction::member_decorate(
            block_type_id,
            0,
            spirv::Decoration::Offset,
            &[0],
        ));
        Instruction::type_struct(block_type_id, &[array_type_id])
            .to_words(&mut self.logical_layout.declarations);

        let class = spirv::StorageClass::PushConstant;
        let pointer_type_id = self.get_pointer_type_id(block_type_id, class);
        let id = self.id_gen.next();
        Instruction::variable(pointer_type_id, id, class, None)
            .to_words(&mut self.logical_layout.declarations);
        if self.flags.contains(WriterFlags::DEBUG) {
            if let Some(ref name) = var.name {
                self.debugs.push(Instruction::name(id, name));
            }
        }

        let result_type_id = self.get_handle_type_id(var.ty);
        let (mut function, load_function_id, []) =
            self.write_function_signature("load_immediates", &[], result_type_id);
        let mut block = Block::new(self.id_gen.next());
        let ty = &ir_module.types[var.ty].inner;
        let value_id =
            self.write_immediate_value(ir_module, id, ty, result_type_id, 0, &mut block)?;
        function.consume(block, Instruction::return_value(value_id));
        function.to_words(&mut self.logical_layout.function_definitions);

        Ok(GlobalVariable {
            load_function_id: Some(load_function_id),
            ..GlobalVariable::new(id)
        })
    }

    /// Writes code to load a `ty` value at the byte `offset` from the words in `var_id`.
    fn write_immediate_value(
        &mut self,
        ir_module: &crate::Module,
        var_id: Word,
        ty: &crate::TypeInner,
        type_id: Word,
        offset: u32,
        block: &mut Block,
    ) -> Result<Word, Error> {
        if let crate::TypeInner::Scalar(scalar) = *ty {
            return Ok(self.write_immediate_scalar(var_id, scalar, offset, block));
        }

        let constituent_ids = (0..ty.components().unwrap_or(0))
            .map(|i| {
                let component = ty.component_type(i as usize).unwrap();
                let component_type_id = self.get_expression_type_id(&component);
                let offset = offset + element_offset(ty, i)?;
                let ty = component.inner_with(&ir_module.types);
                self.write_immediate_value(ir_module, var_id, ty, component_type_id, offset, block)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let id = self.id_gen.next();
        block.body.push(Instruction::composite_construct(
            type_id,
            id,
            &constituent_ids,
        ));
        Ok(id)
    }

    /// Writes code to load a scalar at the byte `offset` from the words in `var_id`.
    fn write_immediate_scalar(
        &mut self,
        var_id: Word,
        scalar: crate::Scalar,
        offset: u32,
        block: &mut Block,
    ) -> Word {
        let type_id = self.get_numeric_type_id(NumericType::Scalar(scalar));
        let word_id = self.write_immediate_word(var_id, offset / 4, block);
        match scalar.width {
            // 16-bit values share a word with their neighbor.
            2 => {
                let pair_type_id = self.get_numeric_type_id(NumericType::Vector {
                    size: crate::VectorSize::Bi,
                    scalar,
                });
                let pair_id = self.write_bitcast(pair_type_id, word_id, block);
                let id = self.id_gen.next();
                block.body.push(Instruction::composite_extract(
                    type_id,
                    id,
                    pair_id,
                    &[offset % 4 / 2],
                ));
                id
            }
            // 64-bit values occupy two words, with the low word first.
            8 => {
                let high_id = self.write_immediate_word(var_id, offset / 4 + 1, block);
                let pair_type_id = self.get_numeric_type_id(NumericType::Vector {
                    size: crate::VectorSize::Bi,
                    scalar: crate::Scalar::U32,
                });
                let pair_id = self.id_gen.next();
                block.body.push(Instruction::composite_construct(
                    pair_type_id,
                    pair_id,
                    &[word_id, high_id],
                ));
                self.write_bitcast(type_id, pair_id, block)
            }
            _ if scalar == crate::Scalar::U32 => word_id,
            _ => self.write_bitcast(type_id, word_id, block),
        }
    }

    /// Writes code to load the word with the index `word` from the words in `var_id`.
    fn write_immediate_word(&mut self, var_id: Word, word: u32, block: &mut Block) -> Word {
        let u32_type_id = self.get_u32_type_id();
        let pointer_type_id =
            self.get_pointer_type_id(u32_type_id, spirv::StorageClass::PushConstant);
        let indices = [self.get_index_constant(0), self.get_index_constant(word)];

        let pointer_id = self.id_gen.next();
        block.body.push(Instruction::access_chain(
            pointer_type_id,
            pointer_id,
            var_id,
            &indices,
        ));
        let id = self.id_gen.next();
        block
            .body
            .push(Instruction::load(u32_type_id, id, pointer_id, None));
        id
    }

    fn write_bitcast(&mut self, type_id: Word, operand_id: Word, block: &mut Block) -> Word {
        let id = self.id_gen.next();
        block.body.push(Instruction::unary(
            spirv::Op::Bitcast,
            type_id,
            id,
            operand_id,
        ));
        id
    }
}

#[cfg(all(test, feature = "wgsl-in"))]
mod tests {
    use alloc::{format, string::String, vec::Vec};

    use crate::{
        back::spv::{write_vec, Error},
        valid::{Capabilities, ValidationFlags, Validator},
    };

    /// The SPIR-V for a struct with `count` members of type `mat4x4<f16>`, which is 32 bytes.
    fn write(count: usize) -> Result<Vec<u32>, Error> {
        let members: String = (0..count).map(|i| format!("m{i}: mat4x4<f16>, ")).collect();
        let module = crate::front::wgsl::parse_str(&format!(
            "enable f16;
            struct Immediates {{ {members} }}
            var<immediate> im: Immediates;
            @compute @workgroup_size(1) fn main() {{ let all = im; }}"
        ))
        .unwrap();
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
        write_vec(&module, &info, &Default::default(), None)
    }

    #[test]
    fn f16_immediates_size_limit() {
        assert!(write(8).is_ok());
        assert!(write(9).is_err());
    }
}
