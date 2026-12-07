// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;
struct DefaultConstructible {
    template<typename T>
    operator T() && {
        return T {};
    }
};

struct _mslBufferSizes {
    uint size0;
};

struct type_1 {
    float inner[10];
};
typedef float type_4[1];
struct Globals {
    type_1 a;
    char _pad1[8];
    metal::float4 v;
    metal::float3x4 m;
    type_4 d;
    char _pad4[12];
};
int naga_f2i32(float value) {
    return static_cast<int>(metal::clamp(value, -2147483600.0, 2147483500.0));
}


kernel void main_(
  device Globals& globals [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    int i = {};
    float local = {};
    int i_1 = {};
    float local_1 = {};
    int i_2 = {};
    float local_2 = {};
    metal::float4 v = {};
    int i_3 = {};
    float local_3 = {};
    int i_4 = {};
    metal::float4 local_4 = {};
    int i_5 = {};
    int j = {};
    float local_5 = {};
    int i_6 = {};
    float local_6 = {};
    float local_7 = {};
    int i_7 = {};
    float v_1 = {};
    int i_8 = {};
    float v_2 = {};
    int i_9 = {};
    float v_3 = {};
    int i_10 = {};
    metal::float4 v_4 = {};
    int i_11 = {};
    int j_1 = {};
    float v_5 = {};
    int i_12 = {};
    float v_6 = {};
    float v_7 = {};
    float local_8 = {};
    float v_8 = {};
    i = 1;
    int _e33 = i;
    float _e37 = uint(_e33) < 10 ? globals.a.inner[_e33] : DefaultConstructible();
    local = _e37;
    i_1 = 1;
    int _e40 = i_1;
    float _e44 = uint(_e40) < 1 + (_buffer_sizes.size0 - 112 - 4) / 4 ? globals.d[_e40] : DefaultConstructible();
    local_1 = _e44;
    i_2 = 1;
    int _e47 = i_2;
    float _e51 = uint(_e47) < 4 ? globals.v[_e47] : DefaultConstructible();
    local_2 = _e51;
    v = metal::float4(2.0, 3.0, 4.0, 5.0);
    metal::float4 _e54 = v;
    i_3 = 6;
    int _e56 = i_3;
    local_3 = uint(_e56) < 4 ? _e54[_e56] : DefaultConstructible();
    i_4 = 1;
    int _e60 = i_4;
    metal::float4 _e64 = uint(_e60) < 3 ? globals.m[_e60] : DefaultConstructible();
    local_4 = _e64;
    i_5 = 1;
    int _e67 = i_5;
    j = 2;
    int _e69 = j;
    float _e74 = uint(_e69) < 4 && uint(_e67) < 3 ? globals.m[_e67][_e69] : DefaultConstructible();
    local_5 = _e74;
    i_6 = 1;
    int _e77 = i_6;
    int _e86 = naga_f2i32(metal::sin(static_cast<float>(_e77) / 100.0) * 100.0);
    float _e88 = uint(_e86) < 10 ? globals.a.inner[_e86] : DefaultConstructible();
    local_6 = _e88;
    float _e93 = globals.a.inner[9];
    float _e97 = globals.v.w;
    float _e103 = globals.m[2].w;
    local_7 = (_e93 + _e97) + _e103;
    i_7 = 1;
    int _e107 = i_7;
    v_1 = 2.0;
    float _e109 = v_1;
    if (uint(_e107) < 10) {
        globals.a.inner[_e107] = _e109;
    }
    i_8 = 1;
    int _e114 = i_8;
    v_2 = 2.0;
    float _e116 = v_2;
    if (uint(_e114) < 1 + (_buffer_sizes.size0 - 112 - 4) / 4) {
        globals.d[_e114] = _e116;
    }
    i_9 = 1;
    int _e121 = i_9;
    v_3 = 2.0;
    float _e123 = v_3;
    if (uint(_e121) < 4) {
        globals.v[_e121] = _e123;
    }
    i_10 = 1;
    int _e128 = i_10;
    v_4 = metal::float4(2.0, 3.0, 4.0, 5.0);
    metal::float4 _e130 = v_4;
    if (uint(_e128) < 3) {
        globals.m[_e128] = _e130;
    }
    i_11 = 1;
    int _e135 = i_11;
    j_1 = 2;
    int _e137 = j_1;
    v_5 = 1.0;
    float _e139 = v_5;
    if (uint(_e137) < 4 && uint(_e135) < 3) {
        globals.m[_e135][_e137] = _e139;
    }
    i_12 = 1;
    int _e145 = i_12;
    v_6 = 1.0;
    float _e147 = v_6;
    int _e156 = naga_f2i32(metal::sin(static_cast<float>(_e145) / 100.0) * 100.0);
    if (uint(_e156) < 10) {
        globals.a.inner[_e156] = _e147;
    }
    v_7 = 1.0;
    float _e159 = v_7;
    globals.a.inner[9] = _e159;
    globals.v.w = _e159;
    globals.m[2].w = _e159;
    float _e173 = uint(1000) < 1 + (_buffer_sizes.size0 - 112 - 4) / 4 ? globals.d[1000] : DefaultConstructible();
    local_8 = _e173;
    v_8 = 1.0;
    float _e176 = v_8;
    if (uint(1000) < 1 + (_buffer_sizes.size0 - 112 - 4) / 4) {
        globals.d[1000] = _e176;
    }
    return;
}
