static uint global = (uint)0;
static uint global_1 = (uint)0;
static uint global_2 = (uint)0;
static uint global_3 = (uint)0;

struct ComputeInput_main {
    uint local_invocation_index : SV_GroupIndex;
};

void function()
{
    uint _e6 = global_2;
    uint _e7 = global_3;
    const uint4 _e10 = WaveActiveBallot(((_e7 & 1u) == 1u));
    const uint4 _e11 = WaveActiveBallot(true);
    const bool _e13 = WaveActiveAllTrue((_e7 != 0u));
    const bool _e15 = WaveActiveAnyTrue((_e7 == 0u));
    const uint _e16 = WaveActiveSum(_e7);
    const uint _e17 = WaveActiveProduct(_e7);
    const uint _e18 = WaveActiveMin(_e7);
    const uint _e19 = WaveActiveMax(_e7);
    const uint _e20 = WaveActiveBitAnd(_e7);
    const uint _e21 = WaveActiveBitOr(_e7);
    const uint _e22 = WaveActiveBitXor(_e7);
    const uint _e23 = WavePrefixSum(_e7);
    const uint _e24 = WavePrefixProduct(_e7);
    const uint _e25 = _e7 + WavePrefixSum(_e7);
    const uint _e26 = _e7 * WavePrefixProduct(_e7);
    const uint _e27 = WaveReadLaneFirst(_e7);
    const uint _e28 = WaveReadLaneAt(_e7, 4u);
    const uint _e31 = WaveReadLaneAt(_e7, ((_e6 - 1u) - _e7));
    const uint _e32 = WaveReadLaneAt(_e7, WaveGetLaneIndex() + 1u);
    const uint _e33 = WaveReadLaneAt(_e7, WaveGetLaneIndex() - 1u);
    const uint _e35 = WaveReadLaneAt(_e7, WaveGetLaneIndex() ^ (_e6 - 1u));
    return;
}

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
    function();
}
