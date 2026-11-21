typedef struct { float2 _0; float2 _1; float2 _2; float2 _3; } __mat4x2_f32;
float2 __get_col_of_mat4x2_f32(__mat4x2_f32 mat, uint idx) {
    switch(idx) {
    case 0: { return mat._0; }
    case 1: { return mat._1; }
    case 2: { return mat._2; }
    case 3: { return mat._3; }
    default: { return (float2)0; }
    }
}

struct R {
    float2 M_0; float2 M_1;
    float2 Minv_0; float2 Minv_1;
};

struct Wide {
    float2 d_0; float2 d_1; float2 d_2; float2 d_3;
    float2 b_0; float2 b_1; float2 b_2;
};

struct Outer {
    R inner;
    Wide arr[2];
};

struct WithMatArray {
    __mat4x2_f32 am[2];
};

RWByteAddressBuffer o : register(u0);
static R p = (R)0;
groupshared Wide w;

R ZeroValueR() {
    return (R)0;
}

Wide ZeroValueWide() {
    return (Wide)0;
}

Outer ZeroValueOuter() {
    return (Outer)0;
}

float ZeroValuefloat() {
    return (float)0;
}

WithMatArray ZeroValueWithMatArray() {
    return (WithMatArray)0;
}

float2x2 GetMatMOnR(R obj) {
    return float2x2(obj.M_0, obj.M_1);
}

float2x2 GetMatMinvOnR(R obj) {
    return float2x2(obj.Minv_0, obj.Minv_1);
}

float4x2 GetMatdOnWide(Wide obj) {
    return float4x2(obj.d_0, obj.d_1, obj.d_2, obj.d_3);
}

float3x2 GetMatbOnWide(Wide obj) {
    return float3x2(obj.b_0, obj.b_1, obj.b_2);
}

[numthreads(1, 1, 1)]
void main(uint li : SV_GroupIndex)
{
    float a = (float)0;
    R r = (R)0;
    R local = (R)0;
    int idx = (int)0;
    Wide t = (Wide)0;
    Wide local_1 = (Wide)0;
    int idx_1 = (int)0;
    Outer n = (Outer)0;
    float x = (float)0;
    Outer local_2 = (Outer)0;
    int idx_2 = (int)0;
    WithMatArray m = (WithMatArray)0;
    WithMatArray local_3 = (WithMatArray)0;

    if ((li == 0u)) {
        w = ZeroValueWide();
    }
    GroupMemoryBarrierWithGroupSync();
    int idx_3 = int(li);
    a = 0.5;
    float _e6 = a;
    r = ZeroValueR();
    {
        float2x2 mat = float2x2(float2(1.0, 2.0), float2(3.0, _e6));
        r.M_0 = mat[0];
        r.M_1 = mat[1];
    }
    {
        float2x2 mat_1 = float2x2(float2(5.0, 6.0), float2(7.0, 8.0));
        r.Minv_0 = mat_1[0];
        r.Minv_1 = mat_1[1];
    }
    R _e23 = r;
    local = _e23;
    R r_1 = local;
    o.Store(0, asuint(GetMatMOnR(r_1)[0].x));
    o.Store(4, asuint(GetMatMinvOnR(r_1)[1].y));
    idx = idx_3;
    int _e37 = idx;
    t = ZeroValueWide();
    {
        float4x2 mat_2 = float4x2(float2(1.0, 2.0), float2(3.0, 4.0), float2(5.0, 6.0), float2(7.0, 8.0));
        t.d_0 = mat_2[0];
        t.d_1 = mat_2[1];
        t.d_2 = mat_2[2];
        t.d_3 = mat_2[3];
    }
    {
        float3x2 mat_3 = float3x2(float2(9.0, 10.0), float2(11.0, 12.0), float2(13.0, 14.0));
        t.b_0 = mat_3[0];
        t.b_1 = mat_3[1];
        t.b_2 = mat_3[2];
    }
    switch(_e37) {
    case 0: { t.d_0 = float2(20.0, 21.0); break; }
    case 1: { t.d_1 = float2(20.0, 21.0); break; }
    case 2: { t.d_2 = float2(20.0, 21.0); break; }
    case 3: { t.d_3 = float2(20.0, 21.0); break; }
    }
    switch(_e37) {
    case 0: { t.b_0[1] = 30.0; break; }
    case 1: { t.b_1[1] = 30.0; break; }
    case 2: { t.b_2[1] = 30.0; break; }
    }
    switch(_e37) {
    case 0: { t.b_0[_e37] = 31.0; break; }
    case 1: { t.b_1[_e37] = 31.0; break; }
    case 2: { t.b_2[_e37] = 31.0; break; }
    }
    Wide _e75 = t;
    local_1 = _e75;
    Wide t_1 = local_1;
    o.Store(8, asuint(GetMatdOnWide(t_1)[0].x));
    o.Store(12, asuint(GetMatbOnWide(t_1)[0].y));
    idx_1 = idx_3;
    int _e89 = idx_1;
    n = ZeroValueOuter();
    x = ZeroValuefloat();
    {
        float2x2 mat_4 = float2x2(float2(1.0, 2.0), float2(3.0, 4.0));
        n.inner.M_0 = mat_4[0];
        n.inner.M_1 = mat_4[1];
    }
    switch(_e89) {
    case 0: { n.inner.Minv_0 = float2(5.0, 6.0); break; }
    case 1: { n.inner.Minv_1 = float2(5.0, 6.0); break; }
    }
    {
        float4x2 mat_5 = float4x2(float2(1.0, 2.0), float2(3.0, 4.0), float2(5.0, 6.0), float2(7.0, 8.0));
        n.arr[min(uint(_e89), 1u)].d_0 = mat_5[0];
        n.arr[min(uint(_e89), 1u)].d_1 = mat_5[1];
        n.arr[min(uint(_e89), 1u)].d_2 = mat_5[2];
        n.arr[min(uint(_e89), 1u)].d_3 = mat_5[3];
    }
    switch(_e89) {
    case 0: { n.arr[1].b_0 = float2(9.0, 10.0); break; }
    case 1: { n.arr[1].b_1 = float2(9.0, 10.0); break; }
    case 2: { n.arr[1].b_2 = float2(9.0, 10.0); break; }
    }
    switch(_e89) {
    case 0: { n.arr[0].b_0[_e89] = 11.0; break; }
    case 1: { n.arr[0].b_1[_e89] = 11.0; break; }
    case 2: { n.arr[0].b_2[_e89] = 11.0; break; }
    }
    x = 12.0;
    float _e136 = x;
    {
        float2x2 mat_6 = float2x2(float2(_e136, _e136), float2(_e136, _e136));
        n.inner.M_0 = mat_6[0];
        n.inner.M_1 = mat_6[1];
    }
    Outer _e141 = n;
    local_2 = _e141;
    Outer n_1 = local_2;
    o.Store(16, asuint(GetMatMOnR(n_1.inner)[0].x));
    o.Store(20, asuint(GetMatbOnWide(n_1.arr[0])[0].x));
    idx_2 = idx_3;
    int _e158 = idx_2;
    m = ZeroValueWithMatArray();
    switch(_e158) {
    case 0: { m.am[0]._0 = float2(1.0, 2.0); break; }
    case 1: { m.am[0]._1 = float2(1.0, 2.0); break; }
    case 2: { m.am[0]._2 = float2(1.0, 2.0); break; }
    case 3: { m.am[0]._3 = float2(1.0, 2.0); break; }
    }
    switch(_e158) {
    case 0: { m.am[1]._0[_e158] = 3.0; break; }
    case 1: { m.am[1]._1[_e158] = 3.0; break; }
    case 2: { m.am[1]._2[_e158] = 3.0; break; }
    case 3: { m.am[1]._3[_e158] = 3.0; break; }
    }
    WithMatArray _e170 = m;
    local_3 = _e170;
    WithMatArray m_1 = local_3;
    o.Store(24, asuint(m_1.am[1]._0.x));
    {
        float2x2 mat_7 = float2x2(float2(1.0, 2.0), float2(3.0, 4.0));
        p.M_0 = mat_7[0];
        p.M_1 = mat_7[1];
    }
    switch(idx_3) {
    case 0: { p.Minv_0 = float2(5.0, 6.0); break; }
    case 1: { p.Minv_1 = float2(5.0, 6.0); break; }
    }
    float _e200 = GetMatMOnR(p)[0].x;
    float _e205 = GetMatMinvOnR(p)[0].x;
    o.Store(28, asuint((_e200 + _e205)));
    {
        float4x2 mat_8 = float4x2(float2(1.0, 2.0), float2(3.0, 4.0), float2(5.0, 6.0), float2(7.0, 8.0));
        w.d_0 = mat_8[0];
        w.d_1 = mat_8[1];
        w.d_2 = mat_8[2];
        w.d_3 = mat_8[3];
    }
    switch(idx_3) {
    case 0: { w.b_0[idx_3] = 9.0; break; }
    case 1: { w.b_1[idx_3] = 9.0; break; }
    case 2: { w.b_2[idx_3] = 9.0; break; }
    }
    GroupMemoryBarrierWithGroupSync();
    float _e232 = GetMatdOnWide(w)[0].x;
    float _e237 = GetMatbOnWide(w)[0].x;
    o.Store(32, asuint((_e232 + _e237)));
    return;
}
