use core::ops::Range;

use crate::gles::{BindTarget, MAX_TEXTURE_SLOTS};

#[derive(PartialEq)]
struct TextureBinding {
    raw: glow::Texture,
    target: BindTarget,
    aspects: crate::FormatAspects,
    mips: Range<u32>,
}

// Track commands emitted in this pass, before replay crosses the WebGL boundary.
#[derive(Default)]
pub(super) struct Bindings {
    index: Option<glow::Buffer>,
    uniforms: [Option<(glow::Buffer, i32, i32)>; 32],
    textures: [Option<TextureBinding>; MAX_TEXTURE_SLOTS],
    // Distinguish an uninitialized slot from an explicitly unbound sampler.
    samplers: [Option<Option<glow::Sampler>>; MAX_TEXTURE_SLOTS],
}

impl Bindings {
    pub(super) fn set_index(&mut self, raw: glow::Buffer) -> bool {
        self.index.replace(raw) != Some(raw)
    }

    pub(super) fn set_uniform(
        &mut self,
        slot: u32,
        raw: glow::Buffer,
        offset: i32,
        size: i32,
    ) -> bool {
        let Some(bound) = self.uniforms.get_mut(slot as usize) else {
            return true;
        };
        let binding = (raw, offset, size);
        bound.replace(binding) != Some(binding)
    }

    pub(super) fn set_sampler(&mut self, unit: usize, sampler: Option<glow::Sampler>) -> bool {
        self.samplers[unit].replace(sampler) != Some(sampler)
    }

    pub(super) fn set_texture(
        &mut self,
        slot: u32,
        raw: glow::Texture,
        target: BindTarget,
        aspects: crate::FormatAspects,
        mips: Range<u32>,
    ) -> bool {
        let binding = TextureBinding {
            raw,
            target,
            aspects,
            mips,
        };
        if self.textures[slot as usize].as_ref() == Some(&binding) {
            return false;
        }
        // The mip range and aspect are texture parameters shared across units.
        for other in &mut self.textures {
            if other
                .as_ref()
                .is_some_and(|old| old.raw == raw && *old != binding)
            {
                *other = None;
            }
        }
        self.textures[slot as usize] = Some(binding);
        true
    }
}

#[cfg(all(test, native))]
mod tests {
    use super::*;
    use crate::FormatAspects as Aspects;

    #[test]
    fn ranges_and_explicit_sampler_unbinds() {
        let mut state = Bindings::default();
        let a = glow::NativeBuffer(1.try_into().unwrap());
        let b = glow::NativeBuffer(2.try_into().unwrap());
        let sampler = glow::NativeSampler(1.try_into().unwrap());
        assert!(state.set_index(a));
        assert!(!state.set_index(a));
        assert!(state.set_index(b));
        assert!(state.set_uniform(0, a, 0, 16));
        assert!(!state.set_uniform(0, a, 0, 16));
        assert!(state.set_uniform(0, a, 256, 16));
        assert!(state.set_uniform(0, a, 256, 32));
        assert!(state.set_uniform(0, b, 256, 32));
        assert!(state.set_uniform(1, b, 256, 32));
        assert!(state.set_uniform(32, b, 256, 32));
        assert!(state.set_uniform(32, b, 256, 32));
        assert!(state.set_sampler(0, None));
        assert!(!state.set_sampler(0, None));
        assert!(state.set_sampler(0, Some(sampler)));
        assert!(state.set_sampler(1, Some(sampler)));
        assert!(state.set_sampler(0, None));
    }

    #[test]
    fn views_of_the_same_texture_share_parameters() {
        let mut state = Bindings::default();
        let t = glow::NativeTexture(1.try_into().unwrap());
        let mut bind =
            |unit, aspect, mips| state.set_texture(unit, t, glow::TEXTURE_2D, aspect, mips);
        assert!(bind(0, Aspects::DEPTH, 0..2));
        assert!(bind(1, Aspects::DEPTH, 0..2));
        assert!(!bind(0, Aspects::DEPTH, 0..2));
        assert!(bind(1, Aspects::DEPTH, 1..2));
        assert!(bind(0, Aspects::DEPTH, 0..2));
        assert!(bind(1, Aspects::STENCIL, 0..2));
        assert!(bind(0, Aspects::DEPTH, 0..2));
    }
}
