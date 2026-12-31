//! Translate HAL resource transitions into conservative Metal 4 queue barriers.
//!
//! Cross-queue handoffs and CPU mapping require events in addition to these
//! same-queue barriers. The encoder must intersect `before` with its supported
//! stages before emitting a consumer barrier.

use metal_rust::metal::Stages;
use metal_rust::metal4::VisibilityOptions;

/// A same-queue dependency and whether an external handoff is also required.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    /// Earlier queue stages that must finish.
    pub after: Stages,
    /// Later stages that must wait, before restriction to an encoder's stages.
    pub before: Stages,
    /// A previous write requires visibility to device memory.
    pub device_visibility: bool,
    /// The transition involves CPU, presentation, or an unknown external state.
    pub external: bool,
}

/// A checked consumer barrier scoped to the destination encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsumerBarrier {
    /// Earlier queue stages that must complete.
    pub after: Stages,
    /// Destination stages supported by the consuming encoder.
    pub before: Stages,
    /// Visibility requested when encoding the barrier.
    pub visibility: VisibilityOptions,
}

/// This transition needs a CPU, presentation, or external-queue handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalSynchronizationRequired;

impl Transition {
    /// Restricts the consumer to the stages supported by its encoder.
    ///
    /// An external transition must be resolved separately before emitting a
    /// same-queue barrier. Empty source or destination stages need no barrier.
    pub fn consumer_barrier(
        self,
        encoder_stages: Stages,
    ) -> Result<Option<ConsumerBarrier>, ExternalSynchronizationRequired> {
        if self.external {
            return Err(ExternalSynchronizationRequired);
        }
        let before = self.before & encoder_stages;
        if self.after == Stages::default() || before == Stages::default() {
            return Ok(None);
        }
        Ok(Some(ConsumerBarrier {
            after: self.after,
            before,
            visibility: if self.device_visibility {
                VisibilityOptions::VisibilityOptionDevice
            } else {
                VisibilityOptions::VisibilityOptionNone
            },
        }))
    }
}

const SHADER: Stages = Stages::from_bits(
    Stages::StageVertex.as_raw()
        | Stages::StageFragment.as_raw()
        | Stages::StageDispatch.as_raw()
        | Stages::StageObject.as_raw()
        | Stages::StageMesh.as_raw(),
)
.unwrap();
const DRAW: Stages = Stages::from_bits(
    Stages::StageVertex.as_raw() | Stages::StageObject.as_raw() | Stages::StageMesh.as_raw(),
)
.unwrap();

fn buffer_stages(uses: wgt::BufferUses) -> Stages {
    use wgt::BufferUses as U;
    let mut stages = Stages::default();
    if uses.intersects(U::COPY_SRC | U::COPY_DST | U::QUERY_RESOLVE) {
        stages = stages | Stages::StageBlit;
    }
    if uses.intersects(U::INDEX | U::VERTEX) {
        stages = stages | Stages::StageVertex;
    }
    if uses.intersects(
        U::UNIFORM
            | U::STORAGE_READ_ONLY
            | U::STORAGE_READ_WRITE
            | U::RAY_TRACING_PIPELINE_SHADER_DATA,
    ) {
        stages = stages | SHADER;
    }
    if uses.contains(U::INDIRECT) {
        stages = stages | DRAW | Stages::StageDispatch;
    }
    if uses.intersects(
        U::ACCELERATION_STRUCTURE_SCRATCH
            | U::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT
            | U::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT
            | U::ACCELERATION_STRUCTURE_QUERY,
    ) {
        stages = stages | Stages::StageAccelerationStructure;
    }
    stages
}

fn texture_stages(uses: wgt::TextureUses) -> Stages {
    use wgt::TextureUses as U;
    if uses.intersects(U::UNKNOWN | U::COMPLEX) {
        return Stages::StageAll;
    }
    let mut stages = Stages::default();
    if uses.intersects(U::COPY_SRC | U::COPY_DST) {
        stages = stages | Stages::StageBlit;
    }
    if uses.intersects(
        U::COLOR_TARGET | U::DEPTH_READ | U::DEPTH_WRITE | U::STENCIL_READ | U::STENCIL_WRITE,
    ) {
        stages = stages | Stages::StageFragment;
    }
    if uses.intersects(
        U::RESOURCE
            | U::STORAGE_READ_ONLY
            | U::STORAGE_WRITE_ONLY
            | U::STORAGE_READ_WRITE
            | U::STORAGE_ATOMIC
            | U::DEPTH_SAMPLED
            | U::STENCIL_SAMPLED,
    ) {
        stages = stages | SHADER;
    }
    stages
}

/// Translate buffer usages. A caller must separately synchronize CPU accesses.
#[must_use]
pub fn buffer_transition(from: wgt::BufferUses, to: wgt::BufferUses) -> Transition {
    use wgt::BufferUses as U;
    Transition {
        after: buffer_stages(from),
        before: buffer_stages(to),
        device_visibility: from.intersects(
            U::COPY_DST
                | U::STORAGE_READ_WRITE
                | U::QUERY_RESOLVE
                | U::ACCELERATION_STRUCTURE_SCRATCH
                | U::ACCELERATION_STRUCTURE_QUERY,
        ),
        external: (from | to).intersects(U::MAP_READ | U::MAP_WRITE),
    }
}

/// Translate texture usages. Presentation and unknown ownership require external synchronization.
#[must_use]
pub fn texture_transition(from: wgt::TextureUses, to: wgt::TextureUses) -> Transition {
    use wgt::TextureUses as U;
    Transition {
        after: texture_stages(from),
        before: texture_stages(to),
        device_visibility: from.intersects(
            U::COPY_DST
                | U::COLOR_TARGET
                | U::DEPTH_WRITE
                | U::STENCIL_WRITE
                | U::STORAGE_WRITE_ONLY
                | U::STORAGE_READ_WRITE
                | U::STORAGE_ATOMIC
                | U::UNKNOWN
                | U::COMPLEX,
        ),
        external: (from | to).intersects(U::PRESENT | U::UNKNOWN | U::COMPLEX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn write_copy_to_shader_requires_visibility() {
        let barrier = buffer_transition(
            wgt::BufferUses::COPY_DST,
            wgt::BufferUses::STORAGE_READ_ONLY,
        );
        assert_eq!(barrier.after, Stages::StageBlit);
        assert_eq!(
            barrier.before & Stages::StageDispatch,
            Stages::StageDispatch
        );
        assert!(barrier.device_visibility);
        assert!(!barrier.external);
    }
    #[test]
    fn render_to_sample_and_external_states_are_distinct() {
        let barrier =
            texture_transition(wgt::TextureUses::COLOR_TARGET, wgt::TextureUses::RESOURCE);
        assert_eq!(barrier.after, Stages::StageFragment);
        assert!(barrier.device_visibility);
        assert!(!barrier.external);
        assert!(texture_transition(wgt::TextureUses::UNKNOWN, wgt::TextureUses::PRESENT).external);
        assert!(buffer_transition(wgt::BufferUses::MAP_WRITE, wgt::BufferUses::COPY_SRC).external);
    }

    #[test]
    fn consumer_scope_and_external_handoff_are_checked() {
        let transition = buffer_transition(
            wgt::BufferUses::COPY_DST,
            wgt::BufferUses::STORAGE_READ_ONLY,
        );
        let barrier = transition
            .consumer_barrier(Stages::StageDispatch)
            .unwrap()
            .unwrap();
        assert_eq!(barrier.before, Stages::StageDispatch);
        assert_eq!(
            barrier.visibility,
            VisibilityOptions::VisibilityOptionDevice
        );
        assert!(transition
            .consumer_barrier(Stages::StageBlit)
            .unwrap()
            .is_none());
        assert_eq!(
            buffer_transition(wgt::BufferUses::MAP_WRITE, wgt::BufferUses::COPY_SRC)
                .consumer_barrier(Stages::StageBlit),
            Err(ExternalSynchronizationRequired)
        );
    }
}
