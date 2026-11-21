static uint global = (uint)0;
static uint global_1 = (uint)0;
static uint global_2 = (uint)0;
static uint global_3 = (uint)0;

struct ComputeInput_main {
    uint local_invocation_index : SV_GroupIndex;
};

[numthreads(1, 1, 1)]
void main(ComputeInput_main computeinput_main)
{
    uint param = (1u + WaveGetLaneCount() - 1u) / WaveGetLaneCount();
    uint param_1 = computeinput_main.local_invocation_index / WaveGetLaneCount();
    uint param_2 = WaveGetLaneCount();
    uint param_3 = WaveGetLaneIndex();
    global = param;
    global_1 = param_1;
    global_2 = param_2;
    global_3 = param_3;
    uint _e14 = global_2;
    uint _e15 = global_3;
    const uint4 _e18 = WaveActiveBallot(((_e15 & 1u) == 1u));
    const uint4 _e19 = WaveActiveBallot(true);
    const bool _e21 = WaveActiveAllTrue((_e15 != 0u));
    const bool _e23 = WaveActiveAnyTrue((_e15 == 0u));
    const uint _e24 = WaveActiveSum(_e15);
    const uint _e25 = WaveActiveProduct(_e15);
    const uint _e26 = WaveActiveMin(_e15);
    const uint _e27 = WaveActiveMax(_e15);
    const uint _e28 = WaveActiveBitAnd(_e15);
    const uint _e29 = WaveActiveBitOr(_e15);
    const uint _e30 = WaveActiveBitXor(_e15);
    const uint _e31 = WavePrefixSum(_e15);
    const uint _e32 = WavePrefixProduct(_e15);
    const uint _e33 = _e15 + WavePrefixSum(_e15);
    const uint _e34 = _e15 * WavePrefixProduct(_e15);
    const uint _e35 = WaveReadLaneFirst(_e15);
    const uint _e36 = WaveReadLaneAt(_e15, 4u);
    const uint _e39 = WaveReadLaneAt(_e15, ((_e14 - 1u) - _e15));
    const uint _e40 = WaveReadLaneAt(_e15, WaveGetLaneIndex() + 1u);
    const uint _e41 = WaveReadLaneAt(_e15, WaveGetLaneIndex() - 1u);
    const uint _e43 = WaveReadLaneAt(_e15, WaveGetLaneIndex() ^ (_e14 - 1u));
}
