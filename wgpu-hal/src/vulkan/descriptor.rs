use alloc::vec::Vec;
use arrayvec::ArrayVec;
use ash::vk;
use hashbrown::{HashMap, HashSet};

const POOL_MIN_SETS: u32 = 64;
const POOL_MAX_SETS: u32 = 512;
const LARGE_UPDATE_AFTER_BIND_DESCRIPTOR_THRESHOLD: u32 = 256;
const LARGE_UPDATE_AFTER_BIND_MIN_SETS: u32 = 4;
const LARGE_UPDATE_AFTER_BIND_MAX_SETS: u32 = 32;

fn pool_set_bounds(key: &BucketKey) -> (u32, u32) {
    // Large `UPDATE_AFTER_BIND` (bindless) descriptor sets allocate hundreds or
    // thousands of descriptors per set. Keeping their pool capacity smaller
    // (4..=32 sets instead of 64..=512) significantly reduces descriptor pool
    // memory usage and allows fragmented bindless pools to drain and reset faster.
    if key.update_after_bind
        && key.counts.total() > u64::from(LARGE_UPDATE_AFTER_BIND_DESCRIPTOR_THRESHOLD)
    {
        (
            LARGE_UPDATE_AFTER_BIND_MIN_SETS,
            LARGE_UPDATE_AFTER_BIND_MAX_SETS,
        )
    } else {
        (POOL_MIN_SETS, POOL_MAX_SETS)
    }
}

fn should_destroy_last_pool(
    pool_count: usize,
    last_available: u32,
    last_capacity: u32,
    last_fragmented: bool,
    available_sets: u32,
) -> bool {
    if pool_count <= 1 || last_available != last_capacity {
        return false;
    }
    // Keep 1 standby pool for small pools so ping-pong resets do not
    // repeatedly recreate Vulkan pools.
    if last_capacity <= 16 && pool_count <= 2 {
        return false;
    }
    // Only a non-fragmented pool contributes its capacity to `available_sets`.
    let last_contribution = if last_fragmented { 0 } else { last_capacity };
    available_sets - last_contribution > last_capacity / 4
}

/// The dynamic counts are tracked separately since dynamic textures/buffers
/// have distinct descriptor types compared to their non-dynamic counterparts.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct DescriptorCounts {
    pub sampler: u32,
    pub sampled_image: u32,
    pub storage_image: u32,
    pub uniform_buffer: u32,
    pub uniform_buffer_dynamic: u32,
    pub storage_buffer: u32,
    pub storage_buffer_dynamic: u32,
    pub acceleration_structure: u32,
}

impl DescriptorCounts {
    fn total(&self) -> u64 {
        u64::from(self.sampler)
            + u64::from(self.sampled_image)
            + u64::from(self.storage_image)
            + u64::from(self.uniform_buffer)
            + u64::from(self.uniform_buffer_dynamic)
            + u64::from(self.storage_buffer)
            + u64::from(self.storage_buffer_dynamic)
            + u64::from(self.acceleration_structure)
    }
}

#[derive(Debug)]
pub struct DescriptorSet {
    raw: vk::DescriptorSet,
    bucket_key: BucketKey,
    pool_index: usize,
}

impl DescriptorSet {
    pub fn raw(&self) -> vk::DescriptorSet {
        self.raw
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct BucketKey {
    counts: DescriptorCounts,
    update_after_bind: bool,
}

struct Pool {
    raw: vk::DescriptorPool,
    capacity: u32,
    available: u32,
    /// Set when the driver refused to allocate from this pool despite it
    /// having free capacity, making `alloc` skip it until the pool is empty
    /// again and can be reset.
    fragmented: bool,
    /// Number of allocations served since the pool was created or last reset.
    allocs_since_reset: u32,
}

/// Keeps track of all pools created with this bucket's [`BucketKey`].
#[derive(Default)]
struct Bucket {
    /// We keep track of all descriptor set layouts that might use this bucket.
    /// If the set becomes empty, the bucket is destroyed.
    layouts: HashSet<vk::DescriptorSetLayout>,
    pools: Vec<Pool>,
    available_sets: u32,
    allocated_sets: u32,
}

impl Bucket {
    fn create_pool(
        &mut self,
        device: &ash::Device,
        key: &BucketKey,
        capacity_hint: u32,
    ) -> Result<(usize, &mut Pool), crate::DeviceError> {
        let index = self.pools.len();
        let pool = create_descriptor_pool(device, key, capacity_hint)?;
        self.available_sets += pool.capacity;
        self.pools.push(pool);
        Ok((index, self.pools.last_mut().unwrap()))
    }
}

pub struct DescriptorAllocator {
    buckets: HashMap<BucketKey, Bucket>,
    max_update_after_bind_descriptors_in_all_pools: u32,
    update_after_bind_descriptors_in_all_pools: u32,
}

impl super::BindGroupLayout {
    fn bucket_key(&self) -> BucketKey {
        let update_after_bind = self.contains_binding_arrays;
        let counts = self.desc_count.clone();
        BucketKey {
            counts,
            update_after_bind,
        }
    }
}

impl DescriptorAllocator {
    pub fn new(max_update_after_bind_descriptors_in_all_pools: u32) -> Self {
        DescriptorAllocator {
            buckets: HashMap::default(),
            max_update_after_bind_descriptors_in_all_pools,
            update_after_bind_descriptors_in_all_pools: 0,
        }
    }

    pub fn register_layout(
        &mut self,
        device: &ash::Device,
        layout: &super::BindGroupLayout,
    ) -> Result<(), crate::DeviceError> {
        let key = layout.bucket_key();
        let bucket = match self.buckets.entry(key) {
            hashbrown::hash_map::Entry::Occupied(occupied_entry) => occupied_entry.into_mut(),
            hashbrown::hash_map::Entry::Vacant(vacant_entry) => {
                let mut bucket = Bucket::default();
                // Create at least 1 pool upfront instead of doing this when
                // creating the first bind group.
                let (min_sets, _) = pool_set_bounds(vacant_entry.key());
                bucket.create_pool(device, vacant_entry.key(), min_sets)?;
                vacant_entry.insert(bucket)
            }
        };

        assert!(bucket.layouts.insert(layout.raw));

        Ok(())
    }

    pub fn unregister_layout(&mut self, device: &ash::Device, layout: &super::BindGroupLayout) {
        let key = layout.bucket_key();
        let bucket = self.buckets.get_mut(&key).unwrap();

        assert!(bucket.layouts.remove(&layout.raw));

        if bucket.layouts.is_empty() {
            // Remove the bucket and destroy any remaining pools.
            let bucket = self.buckets.remove(&key).unwrap();
            for pool in bucket.pools {
                assert_eq!(
                    pool.available, pool.capacity,
                    "pool is not empty, at least one DescriptorSet has not been freed"
                );
                unsafe { device.destroy_descriptor_pool(pool.raw, None) };
            }
        }
    }

    pub unsafe fn alloc(
        &mut self,
        device: &ash::Device,
        layout: &super::BindGroupLayout,
    ) -> Result<DescriptorSet, crate::DeviceError> {
        let update_after_bind = layout.contains_binding_arrays;
        let total_descriptors = layout.desc_count.total();

        if update_after_bind
            && u64::from(
                self.max_update_after_bind_descriptors_in_all_pools
                    - self.update_after_bind_descriptors_in_all_pools,
            ) < total_descriptors
        {
            return Err(crate::DeviceError::OutOfMemory);
        }

        let key = layout.bucket_key();
        let bucket = self.buckets.get_mut(&key).unwrap();

        // Prefer smaller/older/fuller pools for new allocations to prevent
        // fragmentation and possibly fragmentation of hardware resources
        // (VK_ERROR_FRAGMENTATION)
        let mut candidate = bucket
            .pools
            .iter()
            .position(|pool| !pool.fragmented && pool.available != 0);
        let mut retired_fragmented_pool = false;

        let (raw, pool_index) = loop {
            let index = match candidate {
                Some(index) => index,
                None => {
                    // Avoid growing to oversized pools when falling back from
                    // driver pool fragmentation; smaller pools reduce memory
                    // pressure and drain/reset faster.
                    let (min_sets, _) = pool_set_bounds(&key);
                    let capacity_hint = if retired_fragmented_pool {
                        min_sets
                    } else {
                        bucket.allocated_sets
                    };
                    bucket.create_pool(device, &key, capacity_hint)?.0
                }
            };
            let created_pool = candidate.is_none();

            let vk_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(bucket.pools[index].raw)
                .set_layouts(core::slice::from_ref(&layout.raw));

            // From https://docs.vulkan.org/refpages/latest/refpages/source/VkDescriptorPoolCreateInfo.html#_description
            // > if all sets allocated from the pool since it was created or
            // > most recently reset use the same number of descriptors
            // > (of each type) and the requested allocation also uses that
            // > same number of descriptors (of each type), then
            // > fragmentation must not cause an allocation failure
            //
            // These pools satisfy that condition, but some drivers (e.g.
            // Mali) fail such allocations anyway once a pool has served
            // a number of allocations; freeing sets does not make the
            // pool usable again, only resetting it does.
            //
            // Recover instead of failing: reset a pool that has no live sets,
            // otherwise mark the pool `fragmented` so that allocations skip
            // it. A fragmented pool is reset once its last set is freed.
            //
            // See https://github.com/gfx-rs/wgpu/pull/10264
            match unsafe { device.allocate_descriptor_sets(&vk_info) } {
                Ok(sets) => break (sets[0], index),
                Err(vk::Result::ERROR_FRAGMENTED_POOL | vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                    if created_pool {
                        // A fresh pool failing to allocate even a single set leaves
                        // no pool left to fall back to, so drop it and give up.
                        let pool = bucket.pools.pop().unwrap();
                        bucket.available_sets -= pool.capacity;
                        unsafe { device.destroy_descriptor_pool(pool.raw, None) };
                        log::error!(
                            "descriptor set allocation from a fresh pool failed unexpectedly"
                        );
                        return Err(crate::DeviceError::OutOfMemory);
                    }

                    // Resetting a pool restores the spec guarantee that
                    // fragmentation cannot cause an allocation failure, but it
                    // implicitly frees all of the pool's sets, so only reset a
                    // pool that has no live sets.
                    let pool = &bucket.pools[index];
                    if pool.available == pool.capacity {
                        unsafe {
                            device.reset_descriptor_pool(
                                pool.raw,
                                vk::DescriptorPoolResetFlags::empty(),
                            )
                        }
                        .map_err(super::map_host_device_oom_err)?;
                        bucket.pools[index].allocs_since_reset = 0;
                        match unsafe { device.allocate_descriptor_sets(&vk_info) } {
                            Ok(sets) => break (sets[0], index),
                            Err(
                                vk::Result::ERROR_FRAGMENTED_POOL
                                | vk::Result::ERROR_OUT_OF_POOL_MEMORY,
                            ) => {
                                // Replacing the empty pool in-place avoids stranding an empty
                                // fragmented pool (which `free` would never visit again).
                                let (min_sets, _) = pool_set_bounds(&key);
                                let new_pool = create_descriptor_pool(device, &key, min_sets)?;
                                let old_pool =
                                    core::mem::replace(&mut bucket.pools[index], new_pool);
                                bucket.available_sets = bucket.available_sets - old_pool.capacity
                                    + bucket.pools[index].capacity;
                                unsafe { device.destroy_descriptor_pool(old_pool.raw, None) };

                                let retry_info = vk::DescriptorSetAllocateInfo::default()
                                    .descriptor_pool(bucket.pools[index].raw)
                                    .set_layouts(core::slice::from_ref(&layout.raw));
                                match unsafe { device.allocate_descriptor_sets(&retry_info) } {
                                    Ok(sets) => break (sets[0], index),
                                    Err(
                                        vk::Result::ERROR_FRAGMENTED_POOL
                                        | vk::Result::ERROR_OUT_OF_POOL_MEMORY,
                                    ) => {
                                        log::error!(
                                            "descriptor set allocation from a replacement pool failed unexpectedly"
                                        );
                                        return Err(crate::DeviceError::OutOfMemory);
                                    }
                                    Err(err) => return Err(super::map_host_device_oom_err(err)),
                                }
                            }
                            Err(err) => return Err(super::map_host_device_oom_err(err)),
                        }
                    }

                    let available = bucket.pools[index].available;
                    let capacity = bucket.pools[index].capacity;
                    bucket.pools[index].fragmented = true;
                    retired_fragmented_pool = true;
                    bucket.available_sets -= available;
                    log::debug!(
                        "Retiring fragmented descriptor pool ({available}/{capacity} sets free), retrying on another pool"
                    );
                    candidate = bucket
                        .pools
                        .iter()
                        .position(|pool| !pool.fragmented && pool.available != 0);
                }
                Err(err) => return Err(super::map_host_device_oom_err(err)),
            }
        };

        let pool = &mut bucket.pools[pool_index];
        pool.available -= 1;
        pool.allocs_since_reset = pool.allocs_since_reset.saturating_add(1);
        bucket.available_sets -= 1;
        bucket.allocated_sets += 1;
        if update_after_bind {
            self.update_after_bind_descriptors_in_all_pools += total_descriptors as u32;
        }

        Ok(DescriptorSet {
            raw,
            bucket_key: key,
            pool_index,
        })
    }

    pub unsafe fn free(&mut self, device: &ash::Device, set: DescriptorSet) {
        let bucket = self.buckets.get_mut(&set.bucket_key).unwrap();
        let pool_count = bucket.pools.len();
        let pool = bucket.pools.get_mut(set.pool_index).unwrap();

        let result =
            unsafe { device.free_descriptor_sets(pool.raw, core::slice::from_ref(&set.raw())) };
        if let Err(err) = result {
            // vkFreeDescriptorSets is documented to return:
            // - VK_ERROR_UNKNOWN
            // - VK_ERROR_VALIDATION_FAILED (we shouldn't encounter this one)
            // wgpu-hal doesn't currently report errors in destroy functions.
            // Panic here for now. It might be ok to ignore the error but the
            // proper solution would probably be to lose the device.
            panic!("vkFreeDescriptorSets error: {err}, please report this error");
        }

        pool.available += 1;

        if !pool.fragmented {
            bucket.available_sets += 1;
        }
        let will_destroy_this_pool = set.pool_index + 1 == pool_count
            && should_destroy_last_pool(
                pool_count,
                pool.available,
                pool.capacity,
                pool.fragmented,
                bucket.available_sets,
            );
        // Reset completely empty pools when fragmented, or proactively after a
        // full capacity's worth of allocation churn so drivers with internal
        // pool fragmentation (e.g. Mali) stay defragmented without hitting
        // allocation failures or recreating pools.
        if !will_destroy_this_pool
            && pool.available == pool.capacity
            && (pool.fragmented || pool.allocs_since_reset >= pool.capacity)
        {
            let reset_result = unsafe {
                device.reset_descriptor_pool(pool.raw, vk::DescriptorPoolResetFlags::empty())
            };
            if reset_result.is_ok() {
                if pool.fragmented {
                    pool.fragmented = false;
                    bucket.available_sets += pool.capacity;
                }
                pool.allocs_since_reset = 0;
            }
        }
        bucket.allocated_sets -= 1;
        if set.bucket_key.update_after_bind {
            self.update_after_bind_descriptors_in_all_pools -= set.bucket_key.counts.total() as u32;
        }

        // Do not immediately destroy empty pools since they might have
        // been recently created.
        // Destroy trailing empty pools only if we have sufficient headroom
        // in remaining pools. Note that this logic will never destroy the last pool.
        while let Some(last) = bucket.pools.last() {
            let last_contribution = if last.fragmented { 0 } else { last.capacity };
            if !should_destroy_last_pool(
                bucket.pools.len(),
                last.available,
                last.capacity,
                last.fragmented,
                bucket.available_sets,
            ) {
                break;
            }
            let pool = bucket.pools.pop().unwrap();
            unsafe { device.destroy_descriptor_pool(pool.raw, None) };
            bucket.available_sets -= last_contribution;
        }
    }
}

impl Drop for DescriptorAllocator {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            assert!(
                self.buckets.is_empty(),
                "buckets are not empty, at least one BGL has not been unregistered"
            )
        }
    }
}

fn create_descriptor_pool(
    device: &ash::Device,
    key: &BucketKey,
    capacity_hint: u32,
) -> Result<Pool, crate::DeviceError> {
    let counts = &key.counts;

    const NR_OF_DESCRIPTOR_TYPES: usize = 8;

    use vk::DescriptorType as Dt;
    let counts: [_; NR_OF_DESCRIPTOR_TYPES] = [
        (Dt::SAMPLER, counts.sampler),
        (Dt::SAMPLED_IMAGE, counts.sampled_image),
        (Dt::STORAGE_IMAGE, counts.storage_image),
        (Dt::UNIFORM_BUFFER, counts.uniform_buffer),
        (Dt::UNIFORM_BUFFER_DYNAMIC, counts.uniform_buffer_dynamic),
        (Dt::STORAGE_BUFFER, counts.storage_buffer),
        (Dt::STORAGE_BUFFER_DYNAMIC, counts.storage_buffer_dynamic),
        (
            Dt::ACCELERATION_STRUCTURE_KHR,
            counts.acceleration_structure,
        ),
    ];

    // bounded doubling growth strategy
    let (min_sets, max_sets) = pool_set_bounds(key);
    let mut capacity = capacity_hint.clamp(min_sets, max_sets).next_power_of_two();

    // Lower capacity to avoid overflowing `count * capacity` calculations
    // below. The resulting `capacity` might not be a power of 2 but that's
    // ok.
    for (_, count) in counts {
        capacity = (u32::MAX / count.max(1)).min(capacity);
    }

    let pool_sizes = counts
        .into_iter()
        .filter(|&(_, count)| count != 0)
        .map(|(ty, count)| vk::DescriptorPoolSize {
            ty,
            descriptor_count: count * capacity,
        })
        .collect::<ArrayVec<_, NR_OF_DESCRIPTOR_TYPES>>();

    // Prior to Vulkan 1.3.215 `poolSizeCount` was required to be non-zero, so
    // add a single small sampler entry if `pool_sizes` would otherwise be
    // empty.
    let mut pool_sizes = pool_sizes;
    if pool_sizes.is_empty() {
        pool_sizes.push(vk::DescriptorPoolSize {
            ty: Dt::SAMPLER,
            descriptor_count: 1,
        });
    }

    let mut flags = vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET;
    if key.update_after_bind {
        flags |= vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
    };

    let vk_info = vk::DescriptorPoolCreateInfo::default()
        .flags(flags)
        .max_sets(capacity)
        .pool_sizes(&pool_sizes);

    let raw = unsafe { device.create_descriptor_pool(&vk_info, None) }
        .map_err(super::map_host_device_oom_and_fragmentation_err)?;

    Ok(Pool {
        raw,
        capacity,
        available: capacity,
        fragmented: false,
        allocs_since_reset: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_set_bounds_for_large_update_after_bind() {
        let small_bindless = BucketKey {
            counts: DescriptorCounts {
                sampled_image: LARGE_UPDATE_AFTER_BIND_DESCRIPTOR_THRESHOLD,
                ..Default::default()
            },
            update_after_bind: true,
        };
        assert_eq!(
            pool_set_bounds(&small_bindless),
            (POOL_MIN_SETS, POOL_MAX_SETS)
        );

        let large_bindless = BucketKey {
            counts: DescriptorCounts {
                sampled_image: LARGE_UPDATE_AFTER_BIND_DESCRIPTOR_THRESHOLD + 1,
                ..Default::default()
            },
            update_after_bind: true,
        };
        assert_eq!(
            pool_set_bounds(&large_bindless),
            (
                LARGE_UPDATE_AFTER_BIND_MIN_SETS,
                LARGE_UPDATE_AFTER_BIND_MAX_SETS
            )
        );

        let large_regular = BucketKey {
            counts: DescriptorCounts {
                sampled_image: LARGE_UPDATE_AFTER_BIND_DESCRIPTOR_THRESHOLD + 1,
                ..Default::default()
            },
            update_after_bind: false,
        };
        assert_eq!(
            pool_set_bounds(&large_regular),
            (POOL_MIN_SETS, POOL_MAX_SETS)
        );
    }

    #[test]
    fn destroy_last_pool_keeps_one_standby_for_small_pools() {
        // [4, 4] empty: retain 1 standby pool.
        assert!(!should_destroy_last_pool(2, 4, 4, false, 8));
        // [4, 4, 8] empty: destroy the 8-set pool, shrinking back toward [4, 4].
        assert!(should_destroy_last_pool(3, 8, 8, false, 16));
        // [4, 4, 8, 16] empty: destroy the 16-set pool.
        assert!(should_destroy_last_pool(4, 16, 16, false, 32));
        // [64, 64] empty: standard pools still destroy the extra empty pool.
        assert!(should_destroy_last_pool(2, 64, 64, false, 128));
        // Single pool is never destroyed.
        assert!(!should_destroy_last_pool(1, 64, 64, false, 64));
        // Non-empty pool is never destroyed.
        assert!(!should_destroy_last_pool(3, 7, 8, false, 15));

        // Multiple trailing empty pools shrink all the way down to standby bounds.
        let mut small_pools = alloc::vec![4_u32, 4, 8, 16, 32];
        let mut available: u32 = small_pools.iter().sum();
        while let Some(&cap) = small_pools.last() {
            if !should_destroy_last_pool(small_pools.len(), cap, cap, false, available) {
                break;
            }
            small_pools.pop();
            available -= cap;
        }
        assert_eq!(small_pools, [4, 4]);
        assert_eq!(available, 8);
    }

    #[test]
    fn descriptor_counts_total_does_not_overflow() {
        let counts = DescriptorCounts {
            sampler: u32::MAX,
            sampled_image: u32::MAX,
            ..Default::default()
        };
        assert_eq!(counts.total(), u64::from(u32::MAX) * 2);
    }
}
