struct Structure {
    uint num_subgroups;
    uint subgroup_size;
};

struct ComputeInput_main {
    uint local_invocation_index : SV_GroupIndex;
};

[numthreads(1, 1, 1)]
void main(ComputeInput_main computeinput_main)
{
    Structure sizes = { (1u + WaveGetLaneCount() - 1u) / WaveGetLaneCount(), WaveGetLaneCount() };
    uint subgroup_id = computeinput_main.local_invocation_index / WaveGetLaneCount();
    uint subgroup_invocation_id = WaveGetLaneIndex();
    const uint4 _e7 = WaveActiveBallot(((subgroup_invocation_id & 1u) == 1u));
    const uint4 _e9 = WaveActiveBallot(true);
    const bool _e12 = WaveActiveAllTrue((subgroup_invocation_id != 0u));
    const bool _e15 = WaveActiveAnyTrue((subgroup_invocation_id == 0u));
    const uint _e16 = WaveActiveSum(subgroup_invocation_id);
    const uint _e17 = WaveActiveProduct(subgroup_invocation_id);
    const uint _e18 = WaveActiveMin(subgroup_invocation_id);
    const uint _e19 = WaveActiveMax(subgroup_invocation_id);
    const uint _e20 = WaveActiveBitAnd(subgroup_invocation_id);
    const uint _e21 = WaveActiveBitOr(subgroup_invocation_id);
    const uint _e22 = WaveActiveBitXor(subgroup_invocation_id);
    const uint _e23 = WavePrefixSum(subgroup_invocation_id);
    const uint _e24 = WavePrefixProduct(subgroup_invocation_id);
    const uint _e25 = subgroup_invocation_id + WavePrefixSum(subgroup_invocation_id);
    const uint _e26 = subgroup_invocation_id * WavePrefixProduct(subgroup_invocation_id);
    const uint _e27 = WaveReadLaneFirst(subgroup_invocation_id);
    const uint _e29 = WaveReadLaneAt(subgroup_invocation_id, 4u);
    const uint _e34 = WaveReadLaneAt(subgroup_invocation_id, ((sizes.subgroup_size - 1u) - subgroup_invocation_id));
    const uint _e36 = WaveReadLaneAt(subgroup_invocation_id, WaveGetLaneIndex() + 1u);
    const uint _e38 = WaveReadLaneAt(subgroup_invocation_id, WaveGetLaneIndex() - 1u);
    const uint _e42 = WaveReadLaneAt(subgroup_invocation_id, WaveGetLaneIndex() ^ (sizes.subgroup_size - 1u));
    const uint _e44 = QuadReadLaneAt(subgroup_invocation_id, 4u);
    const uint _e45 = QuadReadAcrossX(subgroup_invocation_id);
    const uint _e46 = QuadReadAcrossY(subgroup_invocation_id);
    const uint _e47 = QuadReadAcrossDiagonal(subgroup_invocation_id);
    return;
}
