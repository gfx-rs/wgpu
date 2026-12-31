struct NagaConstants {
    int first_vertex;
    int first_instance;
    uint other;
};
ConstantBuffer<NagaConstants> _NagaConstants: register(b0, space1);

struct UniformCompatible {
    uint val_u32_;
    int val_i32_;
    float val_f32_;
    float16_t val_f16_;
    float16_t2 val_f16_2_;
    int _pad5_0;
    float16_t3 val_f16_3_;
    float16_t4 val_f16_4_;
    float16_t final_value;
    float16_t2 val_mat2x2__0; float16_t2 val_mat2x2__1;
    int _pad9_0;
    row_major float16_t2x3 val_mat2x3_;
    row_major float16_t2x4 val_mat2x4_;
    float16_t2 val_mat3x2__0; float16_t2 val_mat3x2__1; float16_t2 val_mat3x2__2;
    int _pad12_0;
    row_major float16_t3x3 val_mat3x3_;
    row_major float16_t3x4 val_mat3x4_;
    float16_t2 val_mat4x2__0; float16_t2 val_mat4x2__1; float16_t2 val_mat4x2__2; float16_t2 val_mat4x2__3;
    row_major float16_t4x3 val_mat4x3_;
    row_major float16_t4x4 val_mat4x4_;
};

struct StorageCompatible {
    float16_t val_f16_array_2_[2];
};

struct LayoutTest {
    float16_t scalar1_;
    float16_t scalar2_;
    int _pad2_0;
    float16_t3 v3_;
    float16_t tuck_in;
    float16_t scalar4_;
    uint larger;
};

static const float16_t constant_variable = 15.203125h;

static float16_t private_variable = 1.0h;
cbuffer input_uniform : register(b0) { UniformCompatible input_uniform; }
ByteAddressBuffer input_storage : register(t1);
ByteAddressBuffer input_arrays : register(t2);
RWByteAddressBuffer output : register(u3);
RWByteAddressBuffer output_arrays : register(u4);

float16_t2x2 GetMatval_mat2x2_OnUniformCompatible(UniformCompatible obj) {
    return float16_t2x2(obj.val_mat2x2__0, obj.val_mat2x2__1);
}

void SetMatval_mat2x2_OnUniformCompatible(UniformCompatible obj, float16_t2x2 mat) {
    obj.val_mat2x2__0 = mat[0];
    obj.val_mat2x2__1 = mat[1];
}

void SetMatVecval_mat2x2_OnUniformCompatible(UniformCompatible obj, float16_t2 vec, uint mat_idx) {
    switch(mat_idx) {
    case 0: { obj.val_mat2x2__0 = vec; break; }
    case 1: { obj.val_mat2x2__1 = vec; break; }
    }
}

void SetMatScalarval_mat2x2_OnUniformCompatible(UniformCompatible obj, float16_t scalar, uint mat_idx, uint vec_idx) {
    switch(mat_idx) {
    case 0: { obj.val_mat2x2__0[vec_idx] = scalar; break; }
    case 1: { obj.val_mat2x2__1[vec_idx] = scalar; break; }
    }
}

float16_t3x2 GetMatval_mat3x2_OnUniformCompatible(UniformCompatible obj) {
    return float16_t3x2(obj.val_mat3x2__0, obj.val_mat3x2__1, obj.val_mat3x2__2);
}

void SetMatval_mat3x2_OnUniformCompatible(UniformCompatible obj, float16_t3x2 mat) {
    obj.val_mat3x2__0 = mat[0];
    obj.val_mat3x2__1 = mat[1];
    obj.val_mat3x2__2 = mat[2];
}

void SetMatVecval_mat3x2_OnUniformCompatible(UniformCompatible obj, float16_t2 vec, uint mat_idx) {
    switch(mat_idx) {
    case 0: { obj.val_mat3x2__0 = vec; break; }
    case 1: { obj.val_mat3x2__1 = vec; break; }
    case 2: { obj.val_mat3x2__2 = vec; break; }
    }
}

void SetMatScalarval_mat3x2_OnUniformCompatible(UniformCompatible obj, float16_t scalar, uint mat_idx, uint vec_idx) {
    switch(mat_idx) {
    case 0: { obj.val_mat3x2__0[vec_idx] = scalar; break; }
    case 1: { obj.val_mat3x2__1[vec_idx] = scalar; break; }
    case 2: { obj.val_mat3x2__2[vec_idx] = scalar; break; }
    }
}

float16_t4x2 GetMatval_mat4x2_OnUniformCompatible(UniformCompatible obj) {
    return float16_t4x2(obj.val_mat4x2__0, obj.val_mat4x2__1, obj.val_mat4x2__2, obj.val_mat4x2__3);
}

void SetMatval_mat4x2_OnUniformCompatible(UniformCompatible obj, float16_t4x2 mat) {
    obj.val_mat4x2__0 = mat[0];
    obj.val_mat4x2__1 = mat[1];
    obj.val_mat4x2__2 = mat[2];
    obj.val_mat4x2__3 = mat[3];
}

void SetMatVecval_mat4x2_OnUniformCompatible(UniformCompatible obj, float16_t2 vec, uint mat_idx) {
    switch(mat_idx) {
    case 0: { obj.val_mat4x2__0 = vec; break; }
    case 1: { obj.val_mat4x2__1 = vec; break; }
    case 2: { obj.val_mat4x2__2 = vec; break; }
    case 3: { obj.val_mat4x2__3 = vec; break; }
    }
}

void SetMatScalarval_mat4x2_OnUniformCompatible(UniformCompatible obj, float16_t scalar, uint mat_idx, uint vec_idx) {
    switch(mat_idx) {
    case 0: { obj.val_mat4x2__0[vec_idx] = scalar; break; }
    case 1: { obj.val_mat4x2__1[vec_idx] = scalar; break; }
    case 2: { obj.val_mat4x2__2[vec_idx] = scalar; break; }
    case 3: { obj.val_mat4x2__3[vec_idx] = scalar; break; }
    }
}

typedef float16_t ret_Constructarray2_float16_t_[2];
ret_Constructarray2_float16_t_ Constructarray2_float16_t_(float16_t arg0, float16_t arg1) {
    float16_t ret[2] = { arg0, arg1 };
    return ret;
}

float16_t f16_function(float16_t x)
{
    LayoutTest l = (LayoutTest)0;
    float16_t val = 15.203125h;

    float16_t phony = private_variable;
    float16_t _e5 = val;
    val = (_e5 + -33344.0h);
    float16_t _e8 = val;
    float16_t _e9 = val;
    val = (_e8 + (_e9 + 5.0h));
    float16_t _e13 = val;
    float _e16 = input_uniform.val_f32_;
    float16_t _e17 = val;
    val = (_e13 + float16_t((_e16 + float(_e17))));
    float16_t _e22 = val;
    float16_t _e25 = input_uniform.val_f16_;
    val = (_e22 + (_e25).xxx.z);
    output.Store(4, asuint(int(65504)));
    output.Store(4, asuint(int(-65504)));
    output.Store(0, asuint(65504u));
    output.Store(0, asuint(0u));
    output.Store(8, asuint(65504.0));
    output.Store(8, asuint(-65504.0));
    float16_t _e51 = input_uniform.val_f16_;
    float16_t _e54 = input_storage.Load<float16_t>(12);
    output.Store(12, (_e51 + _e54));
    float16_t2 _e60 = input_uniform.val_f16_2_;
    float16_t2 _e63 = input_storage.Load<float16_t2>(16);
    output.Store(16, (_e60 + _e63));
    float16_t3 _e69 = input_uniform.val_f16_3_;
    float16_t3 _e72 = input_storage.Load<float16_t3>(24);
    output.Store(24, (_e69 + _e72));
    float16_t4 _e78 = input_uniform.val_f16_4_;
    float16_t4 _e81 = input_storage.Load<float16_t4>(32);
    output.Store(32, (_e78 + _e81));
    float16_t2x2 _e87 = GetMatval_mat2x2_OnUniformCompatible(input_uniform);
    float16_t2x2 _e90 = float16_t2x2(input_storage.Load<float16_t2>(44+0), input_storage.Load<float16_t2>(44+4));
    {
        float16_t2x2 _value2 = (_e87 + _e90);
        output.Store(44+0, _value2[0]);
        output.Store(44+4, _value2[1]);
    }
    float16_t2x3 _e96 = input_uniform.val_mat2x3_;
    float16_t2x3 _e99 = float16_t2x3(input_storage.Load<float16_t3>(56+0), input_storage.Load<float16_t3>(56+8));
    {
        float16_t2x3 _value2 = (_e96 + _e99);
        output.Store(56+0, _value2[0]);
        output.Store(56+8, _value2[1]);
    }
    float16_t2x4 _e105 = input_uniform.val_mat2x4_;
    float16_t2x4 _e108 = float16_t2x4(input_storage.Load<float16_t4>(72+0), input_storage.Load<float16_t4>(72+8));
    {
        float16_t2x4 _value2 = (_e105 + _e108);
        output.Store(72+0, _value2[0]);
        output.Store(72+8, _value2[1]);
    }
    float16_t3x2 _e114 = GetMatval_mat3x2_OnUniformCompatible(input_uniform);
    float16_t3x2 _e117 = float16_t3x2(input_storage.Load<float16_t2>(88+0), input_storage.Load<float16_t2>(88+4), input_storage.Load<float16_t2>(88+8));
    {
        float16_t3x2 _value2 = (_e114 + _e117);
        output.Store(88+0, _value2[0]);
        output.Store(88+4, _value2[1]);
        output.Store(88+8, _value2[2]);
    }
    float16_t3x3 _e123 = input_uniform.val_mat3x3_;
    float16_t3x3 _e126 = float16_t3x3(input_storage.Load<float16_t3>(104+0), input_storage.Load<float16_t3>(104+8), input_storage.Load<float16_t3>(104+16));
    {
        float16_t3x3 _value2 = (_e123 + _e126);
        output.Store(104+0, _value2[0]);
        output.Store(104+8, _value2[1]);
        output.Store(104+16, _value2[2]);
    }
    float16_t3x4 _e132 = input_uniform.val_mat3x4_;
    float16_t3x4 _e135 = float16_t3x4(input_storage.Load<float16_t4>(128+0), input_storage.Load<float16_t4>(128+8), input_storage.Load<float16_t4>(128+16));
    {
        float16_t3x4 _value2 = (_e132 + _e135);
        output.Store(128+0, _value2[0]);
        output.Store(128+8, _value2[1]);
        output.Store(128+16, _value2[2]);
    }
    float16_t4x2 _e141 = GetMatval_mat4x2_OnUniformCompatible(input_uniform);
    float16_t4x2 _e144 = float16_t4x2(input_storage.Load<float16_t2>(152+0), input_storage.Load<float16_t2>(152+4), input_storage.Load<float16_t2>(152+8), input_storage.Load<float16_t2>(152+12));
    {
        float16_t4x2 _value2 = (_e141 + _e144);
        output.Store(152+0, _value2[0]);
        output.Store(152+4, _value2[1]);
        output.Store(152+8, _value2[2]);
        output.Store(152+12, _value2[3]);
    }
    float16_t4x3 _e150 = input_uniform.val_mat4x3_;
    float16_t4x3 _e153 = float16_t4x3(input_storage.Load<float16_t3>(168+0), input_storage.Load<float16_t3>(168+8), input_storage.Load<float16_t3>(168+16), input_storage.Load<float16_t3>(168+24));
    {
        float16_t4x3 _value2 = (_e150 + _e153);
        output.Store(168+0, _value2[0]);
        output.Store(168+8, _value2[1]);
        output.Store(168+16, _value2[2]);
        output.Store(168+24, _value2[3]);
    }
    float16_t4x4 _e159 = input_uniform.val_mat4x4_;
    float16_t4x4 _e162 = float16_t4x4(input_storage.Load<float16_t4>(200+0), input_storage.Load<float16_t4>(200+8), input_storage.Load<float16_t4>(200+16), input_storage.Load<float16_t4>(200+24));
    {
        float16_t4x4 _value2 = (_e159 + _e162);
        output.Store(200+0, _value2[0]);
        output.Store(200+8, _value2[1]);
        output.Store(200+16, _value2[2]);
        output.Store(200+24, _value2[3]);
    }
    float16_t _e168[2] = Constructarray2_float16_t_(input_arrays.Load<float16_t>(0+0), input_arrays.Load<float16_t>(0+2));
    {
        float16_t _value2[2] = _e168;
        output_arrays.Store(0+0, _value2[0]);
        output_arrays.Store(0+2, _value2[1]);
    }
    float16_t _e169 = val;
    float16_t _e170 = val;
    val = (_e169 + abs(_e170));
    float16_t _e173 = val;
    float16_t _e174 = val;
    float16_t _e175 = val;
    float16_t _e176 = val;
    val = (_e173 + clamp(_e174, _e175, _e176));
    float16_t _e179 = val;
    float16_t _e180 = val;
    float16_t _e182 = val;
    val = (_e179 + dot((_e180).xx, (_e182).xx));
    float16_t _e186 = val;
    float16_t _e187 = val;
    float16_t _e188 = val;
    val = (_e186 + max(_e187, _e188));
    float16_t _e191 = val;
    float16_t _e192 = val;
    float16_t _e193 = val;
    val = (_e191 + min(_e192, _e193));
    float16_t _e196 = val;
    float16_t _e197 = val;
    val = (_e196 + float16_t(sign(_e197)));
    float16_t _e200 = val;
    val = (_e200 + 1.0h);
    float16_t2 _e205 = input_uniform.val_f16_2_;
    float2 float_vec2_ = float2(_e205);
    output.Store(16, float16_t2(float_vec2_));
    float16_t3 _e212 = input_uniform.val_f16_3_;
    float3 float_vec3_ = float3(_e212);
    output.Store(24, float16_t3(float_vec3_));
    float16_t4 _e219 = input_uniform.val_f16_4_;
    float4 float_vec4_ = float4(_e219);
    output.Store(32, float16_t4(float_vec4_));
    float16_t2x2 _e228 = GetMatval_mat2x2_OnUniformCompatible(input_uniform);
    {
        float16_t2x2 _value2 = float16_t2x2(float2x2(_e228));
        output.Store(44+0, _value2[0]);
        output.Store(44+4, _value2[1]);
    }
    float16_t2x3 _e235 = input_uniform.val_mat2x3_;
    {
        float16_t2x3 _value2 = float16_t2x3(float2x3(_e235));
        output.Store(56+0, _value2[0]);
        output.Store(56+8, _value2[1]);
    }
    float16_t2x4 _e242 = input_uniform.val_mat2x4_;
    {
        float16_t2x4 _value2 = float16_t2x4(float2x4(_e242));
        output.Store(72+0, _value2[0]);
        output.Store(72+8, _value2[1]);
    }
    float16_t3x2 _e249 = GetMatval_mat3x2_OnUniformCompatible(input_uniform);
    {
        float16_t3x2 _value2 = float16_t3x2(float3x2(_e249));
        output.Store(88+0, _value2[0]);
        output.Store(88+4, _value2[1]);
        output.Store(88+8, _value2[2]);
    }
    float16_t3x3 _e256 = input_uniform.val_mat3x3_;
    {
        float16_t3x3 _value2 = float16_t3x3(float3x3(_e256));
        output.Store(104+0, _value2[0]);
        output.Store(104+8, _value2[1]);
        output.Store(104+16, _value2[2]);
    }
    float16_t3x4 _e263 = input_uniform.val_mat3x4_;
    {
        float16_t3x4 _value2 = float16_t3x4(float3x4(_e263));
        output.Store(128+0, _value2[0]);
        output.Store(128+8, _value2[1]);
        output.Store(128+16, _value2[2]);
    }
    float16_t4x2 _e270 = GetMatval_mat4x2_OnUniformCompatible(input_uniform);
    {
        float16_t4x2 _value2 = float16_t4x2(float4x2(_e270));
        output.Store(152+0, _value2[0]);
        output.Store(152+4, _value2[1]);
        output.Store(152+8, _value2[2]);
        output.Store(152+12, _value2[3]);
    }
    float16_t4x3 _e277 = input_uniform.val_mat4x3_;
    {
        float16_t4x3 _value2 = float16_t4x3(float4x3(_e277));
        output.Store(168+0, _value2[0]);
        output.Store(168+8, _value2[1]);
        output.Store(168+16, _value2[2]);
        output.Store(168+24, _value2[3]);
    }
    float16_t4x4 _e284 = input_uniform.val_mat4x4_;
    {
        float16_t4x4 _value2 = float16_t4x4(float4x4(_e284));
        output.Store(200+0, _value2[0]);
        output.Store(200+8, _value2[1]);
        output.Store(200+16, _value2[2]);
        output.Store(200+24, _value2[3]);
    }
    float16_t _e287 = val;
    return _e287;
}

[numthreads(1, 1, 1)]
void main()
{
    const float16_t _e3 = f16_function(2.0h);
    output.Store(40, _e3);
    return;
}
