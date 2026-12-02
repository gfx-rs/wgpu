//! `VK_EXT_memory_budget` checks mirroring `gpu-allocator` 0.28 memory-type selection
//! (re-verify when upgrading `gpu-allocator`).
//!
//! `heapUsage` estimates the current process's allocations at `VkDeviceMemory` granularity
//! (other processes reduce `heapBudget`), so `heapUsage + size` does not account for free space
//! inside existing `gpu-allocator` blocks or new block allocations.

use ash::vk;
use gpu_allocator::MemoryLocation;

/// Flags `gpu-allocator` requires after dropping optional preferences (`DEVICE_LOCAL`
/// for `CpuToGpu`, `HOST_CACHED` for `GpuToCpu`).
fn required_flags(location: MemoryLocation) -> vk::MemoryPropertyFlags {
    match location {
        MemoryLocation::Unknown => unreachable!(),
        // Transient `LAZILY_ALLOCATED` types always include `DEVICE_LOCAL`.
        MemoryLocation::GpuOnly => vk::MemoryPropertyFlags::DEVICE_LOCAL,
        MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        }
    }
}

pub(super) struct MemoryProperties {
    base: vk::PhysicalDeviceMemoryProperties,
    heap_budget: [vk::DeviceSize; vk::MAX_MEMORY_HEAPS],
    heap_usage: [vk::DeviceSize; vk::MAX_MEMORY_HEAPS],
}

impl MemoryProperties {
    pub(super) fn new(
        base: vk::PhysicalDeviceMemoryProperties,
        heap_budget: [vk::DeviceSize; vk::MAX_MEMORY_HEAPS],
        heap_usage: [vk::DeviceSize; vk::MAX_MEMORY_HEAPS],
    ) -> Self {
        Self {
            base,
            heap_budget,
            heap_usage,
        }
    }

    fn types(&self) -> &[vk::MemoryType] {
        self.base.memory_types_as_slice()
    }

    fn heaps(&self) -> &[vk::MemoryHeap] {
        self.base.memory_heaps_as_slice()
    }

    pub(super) fn heap_budget(&self) -> &[vk::DeviceSize] {
        &self.heap_budget[..self.heaps().len()]
    }

    pub(super) fn heap_usage(&self) -> &[vk::DeviceSize] {
        &self.heap_usage[..self.heaps().len()]
    }

    /// Rejects `size > heap.size` (`VUID-vkAllocateMemory-pAllocateInfo-01713`, matching
    /// `gpu-allocator`'s pre-check). Strict `<` treats a `size == 0` probe at the limit as
    /// exhausted (used by [`Self::exhausted_device_loss_location`]). `VK_EXT_memory_budget`
    /// mandates `0 < heapBudget <= heap.size`; out-of-range driver values fall back to `heap.size`.
    fn heap_is_within_budget(
        &self,
        heap_index: usize,
        size: vk::DeviceSize,
        threshold: u8,
    ) -> bool {
        let heap = &self.heaps()[heap_index];
        if size > heap.size {
            return false;
        }
        let usage = self.heap_usage()[heap_index];
        let budget = self.heap_budget()[heap_index];
        let budget = if budget == 0 {
            heap.size
        } else {
            budget.min(heap.size)
        };
        let projected_usage = u128::from(usage) + u128::from(size);
        projected_usage * 100 < u128::from(budget) * u128::from(threshold)
    }

    /// Returns `None` if `allowed_bits` has no type compatible with `location`, `Some(0)` when
    /// the selected type (or every compatible `CpuToGpu` type) exceeds the budget, or `Some(mask)`
    /// (`CpuToGpu` narrowed to within-budget compatible types; other locations keep
    /// `allowed_bits` unchanged).
    #[must_use]
    pub(super) fn budgeted_memory_type_bits(
        &self,
        location: MemoryLocation,
        allowed_bits: u32,
        size: vk::DeviceSize,
        threshold: u8,
    ) -> Option<u32> {
        let required = required_flags(location);

        // `gpu-allocator` tries BAR first and falls back to host RAM; dropping over-budget types
        // steers both steps. Keeping only `required` types makes exhausted BAR + host yield
        // `Some(0)` (`OutOfMemory`) instead of leaving e.g. VRAM set and hitting
        // `NoCompatibleMemoryTypeFound` (`DeviceError::Lost`).
        if location == MemoryLocation::CpuToGpu {
            let mut found_compatible = false;
            let mut bits = 0;
            for (index, memory_type) in self.types().iter().enumerate() {
                let bit = 1 << index;
                if allowed_bits & bit != 0 && memory_type.property_flags.contains(required) {
                    found_compatible = true;
                    if self.heap_is_within_budget(memory_type.heap_index as usize, size, threshold)
                    {
                        bits |= bit;
                    }
                }
            }
            return found_compatible.then_some(bits);
        }

        // Other locations have no fallback on allocation failure, so only the type
        // `gpu-allocator` picks is checked. Narrowing would move `GpuOnly` from exhausted VRAM to
        // BAR (also `DEVICE_LOCAL`) or `GpuToCpu` from cached to uncached memory.
        let find_matching = |flags: vk::MemoryPropertyFlags| {
            self.types()
                .iter()
                .enumerate()
                .find(|&(index, memory_type)| {
                    allowed_bits & (1 << index) != 0 && memory_type.property_flags.contains(flags)
                })
        };

        let (_, preferred_type) = if location == MemoryLocation::GpuToCpu {
            find_matching(required | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|| find_matching(required))
        } else {
            find_matching(required)
        }?;

        Some(
            if self.heap_is_within_budget(preferred_type.heap_index as usize, size, threshold) {
                allowed_bits
            } else {
                0
            },
        )
    }

    /// Returns the first `wgpu-hal` location (`GpuOnly`, `GpuToCpu`) whose memory has reached or
    /// exceeded `threshold`% of its budget (`CpuToGpu` shares `GpuToCpu`'s required flags, so it
    /// cannot be exhausted unless `GpuToCpu` is too).
    ///
    /// Checking locations rather than heaps keeps the device alive when only BAR is full while
    /// host memory remains available. `LAZILY_ALLOCATED` types are skipped: they may precede the
    /// regular `DEVICE_LOCAL` type, yet only back transient images, which `create_texture`
    /// budget-checks.
    #[must_use]
    pub(super) fn exhausted_device_loss_location(
        &self,
        valid_memory_types: u32,
        threshold: u8,
    ) -> Option<MemoryLocation> {
        let non_lazy_bits = self
            .types()
            .iter()
            .enumerate()
            .fold(0, |bits, (index, ty)| {
                let bit = 1 << index;
                if valid_memory_types & bit != 0
                    && !ty
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
                {
                    bits | bit
                } else {
                    bits
                }
            });

        [MemoryLocation::GpuOnly, MemoryLocation::GpuToCpu]
            .into_iter()
            .find(|&location| {
                self.budgeted_memory_type_bits(location, non_lazy_bits, 0, threshold) == Some(0)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NON_COHERENT_HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_CACHED.as_raw(),
    );
    const LOCAL_NON_COHERENT_HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        NON_COHERENT_HOST.as_raw() | vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
    );
    const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );
    const LOCAL_HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        HOST.as_raw() | vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
    );
    const CACHED_HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        HOST.as_raw() | vk::MemoryPropertyFlags::HOST_CACHED.as_raw(),
    );
    const LOCAL_CACHED_HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        CACHED_HOST.as_raw() | vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
    );
    const LAZY_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
            | vk::MemoryPropertyFlags::LAZILY_ALLOCATED.as_raw(),
    );
    const PROTECTED_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
            | vk::MemoryPropertyFlags::PROTECTED.as_raw(),
    );
    const MIB: u64 = 1024 * 1024;

    const fn bit(index: u32) -> u32 {
        1 << index
    }

    fn all_types_mask(properties: &MemoryProperties) -> u32 {
        ((1u64 << properties.types().len()) - 1) as u32
    }

    /// Each heap entry is `(size, budget, usage)`.
    fn properties_with_sizes(
        types: &[(u32, vk::MemoryPropertyFlags)],
        heaps: &[(u64, u64, u64)],
    ) -> MemoryProperties {
        assert!(heaps.len() <= vk::MAX_MEMORY_HEAPS);
        assert!(types.len() <= vk::MAX_MEMORY_TYPES);
        let mut base = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            memory_heap_count: heaps.len() as u32,
            ..Default::default()
        };
        let mut heap_budget = [0; vk::MAX_MEMORY_HEAPS];
        let mut heap_usage = [0; vk::MAX_MEMORY_HEAPS];
        for (index, &(size, budget, usage)) in heaps.iter().enumerate() {
            base.memory_heaps[index].size = size;
            heap_budget[index] = budget;
            heap_usage[index] = usage;
        }
        for (slot, &(heap_index, property_flags)) in base.memory_types.iter_mut().zip(types) {
            assert!((heap_index as usize) < heaps.len());
            *slot = vk::MemoryType {
                property_flags,
                heap_index,
            };
        }
        MemoryProperties::new(base, heap_budget, heap_usage)
    }

    fn properties(
        types: &[(u32, vk::MemoryPropertyFlags)],
        budgets_and_usage: &[(u64, u64)],
    ) -> MemoryProperties {
        assert!(budgets_and_usage.len() <= vk::MAX_MEMORY_HEAPS);
        let mut heaps = [(0, 0, 0); vk::MAX_MEMORY_HEAPS];
        for (slot, &(budget, usage)) in heaps.iter_mut().zip(budgets_and_usage) {
            *slot = (budget.max(usage), budget, usage);
        }
        properties_with_sizes(types, &heaps[..budgets_and_usage.len()])
    }

    /// `NVIDIA GeForce RTX 2080 Ti` (`vulkaninfo`, driver `591.44`, without ReBAR):
    /// heap 0 = 10.77 GiB VRAM, heap 1 = 16.00 GiB host RAM, heap 2 = 214.00 MiB BAR.
    fn rtx_2080_ti_memory_properties(bar_budget: u64, bar_usage: u64) -> MemoryProperties {
        const BAR_SIZE: u64 = 0x0d60_0000; // 224_395_264 B (214 MiB)
        properties_with_sizes(
            &[
                (1, vk::MemoryPropertyFlags::empty()),
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (1, HOST),
                (1, CACHED_HOST),
                (2, LOCAL_HOST),
            ],
            &[
                (0x2_b130_0000, 0x2_8130_0000, 0),
                (0x3_ffcc_9000, 0x3_cfcc_9000, 0),
                (BAR_SIZE, bar_budget, bar_usage),
            ],
        )
    }

    /// `Intel(R) Arc(TM) 140V GPU (16GB)` (`vulkaninfo`, driver `101.8991`, Lunar Lake UMA):
    /// single 17.95 GiB `DEVICE_LOCAL` heap (`0x47c81268f` B, budget `0x44c81268f` B); `type 1`
    /// is buffer-only (`usable for: None` on optimal/linear images).
    fn arc_140v_memory_properties(usage: u64) -> MemoryProperties {
        properties_with_sizes(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (0, LOCAL_HOST),
                (0, LOCAL_CACHED_HOST),
            ],
            &[(0x4_7c81_268f, 0x4_4c81_268f, usage)],
        )
    }

    /// `Qualcomm Adreno (TM) 630` (`vkjson`, driver `512.415.0`, `sdm845` UMA):
    /// heap 0 = 3.59 GiB unified RAM, heap 1 = 256 MiB `PROTECTED` carveout; `type 1` is
    /// non-coherent cached (`0xB`), and cached `0xF` (`type 2`) precedes uncached `0x7` (`type 4`).
    fn adreno_630_memory_properties(main_budget: u64, main_usage: u64) -> MemoryProperties {
        properties_with_sizes(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (0, LOCAL_NON_COHERENT_HOST),
                (0, LOCAL_CACHED_HOST),
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (0, LOCAL_HOST),
                (1, PROTECTED_LOCAL),
            ],
            &[
                (0xe60e_3000, main_budget, main_usage),
                (0x1000_0000, 0x1000_0000, 0),
            ],
        )
    }

    #[test]
    fn cpu_upload_falls_back_to_host_when_bar_exceeds_budget() {
        let host_coherent = bit(3) | bit(4);

        // 214 MiB BAR snapshot from #9745 (NVIDIA reports BAR `heapBudget = heapSize - heapUsage`,
        // so `(usage + size) * 100 < budget * threshold` trips near half capacity).
        let half_bar = rtx_2080_ti_memory_properties(117_518_336, 106_876_928);
        assert_eq!(
            half_bar.budgeted_memory_type_bits(
                MemoryLocation::CpuToGpu,
                all_types_mask(&half_bar),
                16 * MIB,
                99,
            ),
            Some(host_coherent)
        );

        // `two_buffers` snapshot past 50% BAR (`usage > budget`, sum = 224_395_264 B).
        let over_half_bar = rtx_2080_ti_memory_properties(85_917_696, 138_477_568);
        let all = all_types_mask(&over_half_bar);
        assert_eq!(
            over_half_bar.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, all, 4096, 99),
            Some(host_coherent)
        );
        assert_eq!(over_half_bar.exhausted_device_loss_location(all, 99), None);

        // Idle RTX 2080 Ti BAR (`224_329_728` B budget, `64 KiB` usage): a 256 MiB staging buffer
        // exceeds the 214 MiB BAR `heap.size` even when `threshold` is > 100%.
        let idle = rtx_2080_ti_memory_properties(0x0d5f_0000, 0x0001_0000);
        assert_eq!(
            idle.budgeted_memory_type_bits(
                MemoryLocation::CpuToGpu,
                all_types_mask(&idle),
                256 * MIB,
                200,
            ),
            Some(host_coherent)
        );
    }

    #[test]
    fn cpu_upload_masks_out_over_budget_host_fallback() {
        let properties = properties(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (1, HOST),
                (1, CACHED_HOST),
                (2, LOCAL_HOST),
            ],
            &[
                (10 * 1024 * MIB, 0),
                (1000 * MIB, 995 * MIB),
                (214 * MIB, 0),
            ],
        );
        let all = all_types_mask(&properties);
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, all, 64 * MIB, 99),
            Some(bit(3))
        );
        // Oversized request (> 214 MiB BAR) also cannot spill into the over-budget host heap.
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, all, 256 * MIB, 120),
            Some(0)
        );
    }

    #[test]
    fn under_budget_choices_preserve_expected_masks() {
        let properties = rtx_2080_ti_memory_properties(0x0d5f_0000, 0x0001_0000);
        let all = all_types_mask(&properties);
        for location in [MemoryLocation::GpuOnly, MemoryLocation::GpuToCpu] {
            assert_eq!(
                properties.budgeted_memory_type_bits(location, all, 128 * MIB, 99),
                Some(all),
                "{location:?}"
            );
        }
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, all, 128 * MIB, 99),
            Some(bit(3) | bit(4) | bit(5))
        );
    }

    #[test]
    fn uma_layouts_intel_arc_140v_and_qualcomm_adreno_630() {
        // Intel Arc 140V idle snapshot (`usage = 4096`, `budget = 18_463_401_615`).
        let arc_idle = arc_140v_memory_properties(4096);
        let arc_all = all_types_mask(&arc_idle);
        let arc_image_bits = bit(0) | bit(2) | bit(3);
        assert_eq!(
            arc_idle.budgeted_memory_type_bits(
                MemoryLocation::GpuOnly,
                arc_image_bits,
                256 * MIB,
                99,
            ),
            Some(arc_image_bits)
        );
        assert_eq!(
            arc_idle.budgeted_memory_type_bits(MemoryLocation::GpuToCpu, arc_all, 1024 * MIB, 99),
            Some(arc_all)
        );
        assert_eq!(
            arc_idle.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, arc_all, 1024 * MIB, 99),
            Some(bit(2) | bit(3))
        );
        assert_eq!(arc_idle.exhausted_device_loss_location(arc_all, 99), None);

        // Near the 97% creation threshold (`budget * 0.97 = 17_909_499_566.55` B): a 16 MiB
        // allocation fails with recoverable OOM while `for_device_loss` at 97% stays alive.
        let arc_near_97 = arc_140v_memory_properties(17_900_000_000);
        assert_eq!(
            arc_near_97.budgeted_memory_type_bits(MemoryLocation::GpuOnly, arc_all, 16 * MIB, 97),
            Some(0)
        );
        assert_eq!(
            arc_near_97.exhausted_device_loss_location(arc_all, 97),
            None
        );

        // At `ceil(budget * 0.99)` (`18_278_767_599` B), `for_device_loss` triggers on `GpuOnly`.
        let arc_at_99 = arc_140v_memory_properties(18_278_767_599);
        assert_eq!(
            arc_at_99.exhausted_device_loss_location(arc_all, 99),
            Some(MemoryLocation::GpuOnly)
        );

        // Qualcomm Adreno 630 with `PROTECTED` (`type 5`) masked out by `valid_ash_memory_types`:
        // `type 1` (`0xB`, non-coherent cached) is rejected, and `type 2` (`0xF`) + `type 4` (`0x7`)
        // remain valid despite `0xF` preceding `0x7`.
        let adreno_healthy = adreno_630_memory_properties(3500 * MIB, 512 * MIB);
        let adreno_valid = all_types_mask(&adreno_healthy) & !bit(5);
        assert_eq!(
            adreno_healthy.budgeted_memory_type_bits(
                MemoryLocation::CpuToGpu,
                adreno_valid,
                64 * MIB,
                99,
            ),
            Some(bit(2) | bit(4))
        );
        assert_eq!(
            adreno_healthy.budgeted_memory_type_bits(
                MemoryLocation::GpuToCpu,
                adreno_valid,
                64 * MIB,
                99,
            ),
            Some(adreno_valid)
        );
        assert_eq!(
            adreno_healthy.exhausted_device_loss_location(adreno_valid, 99),
            None
        );

        let adreno_exhausted = adreno_630_memory_properties(3500 * MIB, 3465 * MIB);
        assert_eq!(
            adreno_exhausted.exhausted_device_loss_location(adreno_valid, 99),
            Some(MemoryLocation::GpuOnly)
        );
    }

    #[test]
    fn compatibility_mask_and_required_flags() {
        let properties = properties_with_sizes(
            &[
                (1, vk::MemoryPropertyFlags::empty()),
                (1, NON_COHERENT_HOST),
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (1, HOST),
                (1, CACHED_HOST),
                (2, LOCAL_HOST),
            ],
            &[
                (11 * 1024 * MIB, 10 * 1024 * MIB, 0),
                (16 * 1024 * MIB, 15 * 1024 * MIB, 0),
                (214 * MIB, 117_518_336, 106_876_928),
            ],
        );
        for location in [
            MemoryLocation::GpuOnly,
            MemoryLocation::CpuToGpu,
            MemoryLocation::GpuToCpu,
        ] {
            assert_eq!(
                properties.budgeted_memory_type_bits(location, 0, 16, 99),
                None,
                "{location:?}"
            );
            assert_eq!(
                properties.budgeted_memory_type_bits(location, bit(0) | bit(1), 16, 99),
                None,
                "{location:?}"
            );
        }
        assert_eq!(
            properties.budgeted_memory_type_bits(
                MemoryLocation::CpuToGpu,
                bit(0) | bit(1) | bit(2) | bit(5),
                16 * MIB,
                99,
            ),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(
                MemoryLocation::CpuToGpu,
                bit(1) | bit(4),
                128 * MIB,
                99,
            ),
            Some(bit(4))
        );
    }

    #[test]
    fn gpu_only_does_not_spill_into_bar_or_host() {
        // Healthy `empty()`/`HOST` before exhausted `DEVICE_LOCAL` catches `GpuOnly` matching
        // without `DEVICE_LOCAL`, and healthy `LOCAL_HOST` after it catches spilling onto BAR.
        let properties = properties(
            &[
                (1, vk::MemoryPropertyFlags::empty()),
                (1, HOST),
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (2, LOCAL_HOST),
            ],
            &[
                (10 * 1024 * MIB, 10 * 1024 * MIB),
                (15 * 1024 * MIB, 0),
                (256 * MIB, 0),
            ],
        );
        let all = all_types_mask(&properties);
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, all, 64 * MIB, 99),
            Some(0)
        );
    }

    #[test]
    fn readback_checks_cached_before_uncached_fallback() {
        // Place healthy uncached `LOCAL_HOST` (BAR) before exhausted `CACHED_HOST` (host RAM) so
        // dropping `HOST_CACHED` would pick BAR instead of rejecting exhausted cached host memory.
        let properties = properties(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (2, LOCAL_HOST),
                (1, CACHED_HOST),
            ],
            &[(1000, 0), (100, 90), (100, 0)],
        );
        let all = all_types_mask(&properties);
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuToCpu, all, 20, 100),
            Some(0)
        );

        let uncached_mask = bit(0) | bit(1);
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuToCpu, uncached_mask, 20, 100),
            Some(uncached_mask)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuToCpu, uncached_mask, 100, 100),
            Some(0)
        );
    }

    #[test]
    fn out_of_range_budget_falls_back_to_heap_size() {
        // Heap 2 models NVIDIA's `heapBudget = heapSize - heapUsage` (`0`) on a 100%-full BAR.
        let properties = properties_with_sizes(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (1, HOST),
                (2, LOCAL_HOST),
                (3, vk::MemoryPropertyFlags::DEVICE_LOCAL),
            ],
            &[
                (8 * 1024 * MIB, 0, 64 * MIB),
                (16 * 1024 * MIB, 15 * 1024 * MIB, 0),
                (214 * MIB, 0, 214 * MIB),
                (214 * MIB, 512 * MIB, 0),
            ],
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), 64 * MIB, 99),
            Some(bit(0))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(
                MemoryLocation::GpuOnly,
                bit(0),
                8 * 1024 * MIB,
                99,
            ),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, bit(1) | bit(2), 0, 99),
            Some(bit(1))
        );
        // Clamping `budget = 512 MiB` down to `heap.size = 214 MiB` accepts `211 MiB` and rejects
        // `212 MiB` at `99%` (`214 * 0.99 = 211.86`), while `size <= heap.size` accepts `214 MiB`
        // and rejects `214 MiB + 1` at `200%`.
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(3), 211 * MIB, 99),
            Some(bit(3))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(3), 212 * MIB, 99),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(3), 214 * MIB, 200),
            Some(bit(3))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(
                MemoryLocation::GpuOnly,
                bit(3),
                214 * MIB + 1,
                200,
            ),
            Some(0)
        );
    }

    #[test]
    fn threshold_boundary_and_percentage_math() {
        let properties = properties(
            &[(0, vk::MemoryPropertyFlags::DEVICE_LOCAL), (1, HOST)],
            &[(100, 90), (199, 0)],
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, bit(1), 0, 0),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), 8, 99),
            Some(bit(0))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), 9, 99),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), 9, 100),
            Some(bit(0))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), 10, 100),
            Some(0)
        );
        // `50%` of `199` bytes is `99.5` bytes: `99` fits (`49.75% < 50%`), `100` does not.
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, bit(1), 99, 50),
            Some(bit(1))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, bit(1), 100, 50),
            Some(0)
        );
    }

    #[test]
    fn projected_usage_and_large_percentages_do_not_overflow() {
        let properties = properties(
            &[(0, vk::MemoryPropertyFlags::DEVICE_LOCAL), (1, HOST)],
            &[(u64::MAX, u64::MAX), (1024, 0)],
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), 1, 100),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), u64::MAX, 200),
            Some(0)
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), u64::MAX, 201),
            Some(bit(0))
        );
    }

    #[test]
    fn max_memory_types_and_heaps_indices() {
        let mut types = [(0u32, vk::MemoryPropertyFlags::DEVICE_LOCAL); vk::MAX_MEMORY_TYPES];
        types[30] = (14, LOCAL_HOST);
        types[31] = (15, CACHED_HOST);

        let mut heaps = [(1024u64, 0u64); vk::MAX_MEMORY_HEAPS];
        heaps[14] = (256, 256);
        heaps[15] = (1024, 0);

        let properties = properties(&types, &heaps);
        assert_eq!(
            properties.budgeted_memory_type_bits(MemoryLocation::CpuToGpu, u32::MAX, 64, 99),
            Some(bit(31))
        );
        assert_eq!(
            properties.budgeted_memory_type_bits(
                MemoryLocation::GpuToCpu,
                bit(30) | bit(31),
                64,
                99,
            ),
            Some(bit(30) | bit(31))
        );
        assert_eq!(
            properties.exhausted_device_loss_location(u32::MAX, 99),
            None
        );
    }

    #[test]
    fn device_loss_checks_allocation_classes() {
        // Full zero-budget BAR (`CpuToGpu` still fits in host).
        let healthy = properties_with_sizes(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (1, HOST),
                (1, CACHED_HOST),
                (2, LOCAL_HOST),
            ],
            &[
                (10 * 1024 * MIB, 10 * 1024 * MIB, 2 * 1024 * MIB),
                (16 * 1024 * MIB, 15 * 1024 * MIB, 3 * 1024 * MIB),
                (214 * MIB, 0, 214 * MIB),
            ],
        );
        assert_eq!(
            healthy.exhausted_device_loss_location(all_types_mask(&healthy), 99),
            None
        );

        // Tile-based UMA without a plain `DEVICE_LOCAL` type, so the lazy type may come first:
        // full lazy heap is budget-checked for transient images, yet does not trip device loss,
        // while an exhausted unified heap behind a healthy lazy heap still reports `GpuOnly`.
        let lazy_full = properties(
            &[(1, LAZY_LOCAL), (0, LOCAL_HOST), (0, LOCAL_CACHED_HOST)],
            &[(1000 * MIB, 0), (32 * MIB, 32 * MIB)],
        );
        assert_eq!(
            lazy_full.budgeted_memory_type_bits(MemoryLocation::GpuOnly, bit(0), MIB, 99),
            Some(0)
        );
        assert_eq!(
            lazy_full.exhausted_device_loss_location(all_types_mask(&lazy_full), 99),
            None
        );
        let primary_exhausted_behind_lazy = properties(
            &[(1, LAZY_LOCAL), (0, LOCAL_HOST), (0, LOCAL_CACHED_HOST)],
            &[(1000 * MIB, 990 * MIB), (32 * MIB, 0)],
        );
        assert_eq!(
            primary_exhausted_behind_lazy.exhausted_device_loss_location(
                all_types_mask(&primary_exhausted_behind_lazy),
                99,
            ),
            Some(MemoryLocation::GpuOnly)
        );

        // UMA with a `PROTECTED` carveout preceding the unified `LOCAL_HOST` types:
        // `valid_ash_memory_types` masks out `PROTECTED`, so device loss checks heap 0.
        let protected_first = properties(
            &[
                (1, PROTECTED_LOCAL),
                (0, LOCAL_HOST),
                (0, LOCAL_CACHED_HOST),
            ],
            &[(1000 * MIB, 990 * MIB), (64 * MIB, 0)],
        );
        let valid_without_protected = all_types_mask(&protected_first) & !bit(0);
        assert_eq!(
            protected_first.exhausted_device_loss_location(valid_without_protected, 99),
            Some(MemoryLocation::GpuOnly)
        );

        // Missing host-visible types in `valid_memory_types` yield `None` rather than false OOM.
        assert_eq!(healthy.exhausted_device_loss_location(bit(0), 99), None);

        let host_heap_exhausted_bar_healthy = properties(
            &[
                (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
                (1, HOST),
                (1, CACHED_HOST),
                (2, LOCAL_HOST),
            ],
            &[
                (10 * 1024 * MIB, 0),
                (1000 * MIB, 990 * MIB),
                (256 * MIB, 0),
            ],
        );
        assert_eq!(
            host_heap_exhausted_bar_healthy.exhausted_device_loss_location(
                all_types_mask(&host_heap_exhausted_bar_healthy),
                99,
            ),
            Some(MemoryLocation::GpuToCpu)
        );
    }
}
