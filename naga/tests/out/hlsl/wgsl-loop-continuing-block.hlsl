struct _atomic_compare_exchange_result_Uint_4_ {
    uint old_value;
    bool exchanged;
};

struct Pair {
    int a;
    int _pad1_0;
    float2 b;
};

Texture2D<float4> tex : register(t0);
RWByteAddressBuffer v0_ : register(u1);
static int counter = int(0);
RWByteAddressBuffer atom : register(u2);
groupshared uint wg;

int f(int x)
{
    return asint(asuint(x) * asuint(int(2)));
}

void named()
{
    int a = int(0);

    bool cmp = (bool)0;
    uint2 loop_bound = uint2(4294967295u, 4294967295u);
    bool loop_init = true;
    while(true) {
        if (all(loop_bound == uint2(0u, 0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            if (cmp) {
                break;
            }
        }
        loop_init = false;
        int _e2 = a;
        cmp = (_e2 < int(8));
        if (cmp) {
            int _e5 = a;
            a = asint(asuint(_e5) + asuint(int(1)));
        }
    }
    return;
}

void call_result()
{
    int a_1 = int(0);

    int _e3 = (int)0;
    uint2 loop_bound_1 = uint2(4294967295u, 4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (all(loop_bound_1 == uint2(0u, 0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            if ((_e3 > int(10))) {
                break;
            }
        }
        loop_init_1 = false;
        int _e2 = a_1;
        _e3 = f(_e2);
        int _e4 = a_1;
        a_1 = asint(asuint(_e4) + asuint(int(1)));
    }
    return;
}

typedef int ret_Constructarray4_int_[4];
ret_Constructarray4_int_ Constructarray4_int_(int arg0, int arg1, int arg2, int arg3) {
    int ret[4] = { arg0, arg1, arg2, arg3 };
    return ret;
}

void through_pointer()
{
    int arr[4] = Constructarray4_int_(int(0), int(1), int(2), int(3));
    int i = int(0);

    int _e8 = (int)0;
    uint2 loop_bound_2 = uint2(4294967295u, 4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (all(loop_bound_2 == uint2(0u, 0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            int _e13 = arr[min(uint(_e8), 3u)];
            if ((_e13 > int(2))) {
                break;
            }
        }
        loop_init_2 = false;
        _e8 = i;
        int _e10 = i;
        i = asint(asuint(_e10) + asuint(int(1)));
    }
    return;
}

void nested()
{
    int a_2 = int(0);

    bool outer = (bool)0;
    uint2 loop_bound_3 = uint2(4294967295u, 4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (all(loop_bound_3 == uint2(0u, 0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            if (outer) {
                break;
            }
        }
        loop_init_3 = false;
        int _e2 = a_2;
        outer = (_e2 < int(8));
        bool inner = (bool)0;
        uint2 loop_bound_4 = uint2(4294967295u, 4294967295u);
        bool loop_init_4 = true;
        while(true) {
            if (all(loop_bound_4 == uint2(0u, 0u))) { break; }
            loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
            if (!loop_init_4) {
                if (inner) {
                    break;
                }
            }
            loop_init_4 = false;
            int _e5 = a_2;
            inner = (_e5 < int(4));
            int _e8 = a_2;
            a_2 = asint(asuint(_e8) + asuint(int(1)));
        }
    }
    return;
}

void dead_use()
{
    int a_3 = int(0);

    int _e3 = (int)0;
    int w = (int)0;
    uint2 loop_bound_5 = uint2(4294967295u, 4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (all(loop_bound_5 == uint2(0u, 0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_5) {
            int _e10 = a_3;
            if ((_e10 > int(5))) {
                int dead = asint(asuint(_e3) + asuint(w));
            }
            int _e14 = a_3;
            if ((_e14 > int(10))) {
                break;
            }
        }
        loop_init_5 = false;
        int _e2 = a_3;
        _e3 = f(_e2);
        int _e4 = a_3;
        w = asint(asuint(_e4) * asuint(int(2)));
        int _e7 = a_3;
        a_3 = asint(asuint(_e7) + asuint(int(1)));
    }
    return;
}

void restricted_image_load()
{
    int i_1 = int(0);

    float val = (float)0;
    uint2 loop_bound_6 = uint2(4294967295u, 4294967295u);
    bool loop_init_6 = true;
    while(true) {
        if (all(loop_bound_6 == uint2(0u, 0u))) { break; }
        loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
        if (!loop_init_6) {
            if ((val > 0.0)) {
                break;
            }
        }
        loop_init_6 = false;
        int _e3 = i_1;
        float4 _e7 = tex.Load(int3(int2(_e3, int(0)), int(0)));
        val = _e7.x;
        int _e9 = i_1;
        i_1 = asint(asuint(_e9) + asuint(int(1)));
    }
    return;
}

uint one()
{
    return 1u;
}

void call_result_as_index()
{
    float v1_ = (float)0;
    uint2 loop_bound_7 = uint2(4294967295u, 4294967295u);
    bool loop_init_7 = true;
    while(true) {
        if (all(loop_bound_7 == uint2(0u, 0u))) { break; }
        loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
        if (!loop_init_7) {
            if ((v1_ > 0.0)) {
                break;
            }
        }
        loop_init_7 = false;
        const uint _e1 = one();
        v1_ = asfloat(v0_.Load(_e1*4));
    }
    return;
}

void break_if_uses_continuing()
{
    uint2 loop_bound_8 = uint2(4294967295u, 4294967295u);
    bool loop_init_8 = true;
    while(true) {
        if (all(loop_bound_8 == uint2(0u, 0u))) { break; }
        loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
        if (!loop_init_8) {
            int seen = counter;
            int _e3 = counter;
            counter = asint(asuint(_e3) + asuint(int(1)));
            if ((seen > int(3))) {
                break;
            }
        }
        loop_init_8 = false;
    }
    return;
}

void name_reuse()
{
    float a_4 = 0.0;
    int a_5 = (int)0;
    float b = (float)0;

    uint2 loop_bound_9 = uint2(4294967295u, 4294967295u);
    bool loop_init_9 = true;
    while(true) {
        if (all(loop_bound_9 == uint2(0u, 0u))) { break; }
        loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
        if (!loop_init_9) {
            int _e7 = a_5;
            if ((_e7 == int(2))) {
                break;
            }
        }
        loop_init_9 = false;
        a_5 = int(1);
        int _e4 = a_5;
        a_5 = asint(asuint(_e4) + asuint(int(1)));
    }
    float _e10 = a_4;
    b = cos(_e10);
    return;
}

void atomic_result()
{
    uint _e2 = (uint)0;
    uint2 loop_bound_10 = uint2(4294967295u, 4294967295u);
    bool loop_init_10 = true;
    while(true) {
        if (all(loop_bound_10 == uint2(0u, 0u))) { break; }
        loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
        if (!loop_init_10) {
            if ((_e2 > 3u)) {
                break;
            }
        }
        loop_init_10 = false;
        atom.InterlockedAdd(0, 1u, _e2);
    }
    return;
}

void atomic_exchange_result()
{
    _atomic_compare_exchange_result_Uint_4_ _e3 = (_atomic_compare_exchange_result_Uint_4_)0;
    uint2 loop_bound_11 = uint2(4294967295u, 4294967295u);
    bool loop_init_11 = true;
    while(true) {
        if (all(loop_bound_11 == uint2(0u, 0u))) { break; }
        loop_bound_11 -= uint2(loop_bound_11.y == 0u, 1u);
        if (!loop_init_11) {
            if (_e3.exchanged) {
                break;
            }
        }
        loop_init_11 = false;
        atom.InterlockedCompareExchange(0, 4u, 0u, _e3.old_value);
        _e3.exchanged = (_e3.old_value == 4u);
    }
    return;
}

void atomic_load()
{
    uint seen_1 = (uint)0;
    uint2 loop_bound_12 = uint2(4294967295u, 4294967295u);
    bool loop_init_12 = true;
    while(true) {
        if (all(loop_bound_12 == uint2(0u, 0u))) { break; }
        loop_bound_12 -= uint2(loop_bound_12.y == 0u, 1u);
        if (!loop_init_12) {
            if ((seen_1 > 3u)) {
                break;
            }
        }
        loop_init_12 = false;
        atom.InterlockedOr(0, 0, seen_1);
        { uint dummy = 0; atom.InterlockedExchange(0, (seen_1 + 1u), dummy); }
    }
    return;
}

void workgroup_uniform_load()
{
    uint _e1 = (uint)0;
    uint2 loop_bound_13 = uint2(4294967295u, 4294967295u);
    bool loop_init_13 = true;
    while(true) {
        if (all(loop_bound_13 == uint2(0u, 0u))) { break; }
        loop_bound_13 -= uint2(loop_bound_13.y == 0u, 1u);
        if (!loop_init_13) {
            if ((_e1 > 3u)) {
                break;
            }
        }
        loop_init_13 = false;
        GroupMemoryBarrierWithGroupSync();
        _e1 = wg;
        GroupMemoryBarrierWithGroupSync();
        uint _e3 = wg;
        wg = (_e3 + 1u);
    }
    return;
}

typedef int ret_Constructarray2_int_[2];
ret_Constructarray2_int_ Constructarray2_int_(int arg0, int arg1) {
    int ret[2] = { arg0, arg1 };
    return ret;
}

Pair ConstructPair(int arg0, float2 arg1) {
    Pair ret = (Pair)0;
    ret.a = arg0;
    ret.b = arg1;
    return ret;
}

float2 ZeroValuefloat2() {
    return (float2)0;
}

void composites()
{
    int arr_1[2] = Constructarray2_int_(int(0), int(1));
    Pair pair = ConstructPair(int(0), ZeroValuefloat2());

    int old_arr[2] = (int[2])0;
    Pair old_pair = (Pair)0;
    uint2 loop_bound_14 = uint2(4294967295u, 4294967295u);
    bool loop_init_14 = true;
    while(true) {
        if (all(loop_bound_14 == uint2(0u, 0u))) { break; }
        loop_bound_14 -= uint2(loop_bound_14.y == 0u, 1u);
        if (!loop_init_14) {
            if ((asint(asuint(old_arr[1]) + asuint(old_pair.a)) > int(4))) {
                break;
            }
        }
        loop_init_14 = false;
        old_arr = arr_1;
        old_pair = pair;
        int _e11 = arr_1[1];
        arr_1[1] = asint(asuint(_e11) + asuint(int(1)));
        int _e15 = pair.a;
        pair.a = asint(asuint(_e15) + asuint(int(1)));
    }
    return;
}

[numthreads(1, 1, 1)]
void main(uint local_invocation_index : SV_GroupIndex)
{
    if (local_invocation_index == 0) {
        wg = (uint)0;
    }
    GroupMemoryBarrierWithGroupSync();
    named();
    call_result();
    through_pointer();
    nested();
    dead_use();
    restricted_image_load();
    call_result_as_index();
    break_if_uses_continuing();
    name_reuse();
    atomic_result();
    atomic_exchange_result();
    atomic_load();
    workgroup_uniform_load();
    composites();
    return;
}
