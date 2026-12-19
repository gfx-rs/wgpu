struct Values {
    float s32_;
    int _pad1_0;
    int _pad1_1;
    int _pad1_2;
    float4 v32_;
    half s16_;
    int _pad3_0;
    half4 v16_;
};

RWByteAddressBuffer data : register(u0);

float naga_asinh(float arg) {
    float abs_arg = abs(arg);
    float res = abs_arg >= 4096.0 ? log(abs_arg) + 0.69314718 : log(abs_arg + sqrt(abs_arg * abs_arg + 1.0));
    return arg < 0.0 ? -res : res;
}

float naga_acosh(float arg) {
    return arg >= 4096.0 ? log(arg) + 0.69314718 : log(arg + sqrt(arg - 1.0) * sqrt(arg + 1.0));
}

float4 naga_asinh(float4 arg) {
    float4 abs_arg = abs(arg);
    float4 res = abs_arg >= 4096.0 ? log(abs_arg) + 0.69314718 : log(abs_arg + sqrt(abs_arg * abs_arg + 1.0));
    return arg < 0.0 ? -res : res;
}

float4 naga_acosh(float4 arg) {
    return arg >= 4096.0 ? log(arg) + 0.69314718 : log(arg + sqrt(arg - 1.0) * sqrt(arg + 1.0));
}

half naga_asinh(half arg) {
    half abs_arg = abs(arg);
    half res = abs_arg >= 64.0h ? log(abs_arg) + 0.693359375h : log(abs_arg + sqrt(abs_arg * abs_arg + 1.0h));
    return arg < 0.0h ? -res : res;
}

half naga_acosh(half arg) {
    return arg >= 64.0h ? log(arg) + 0.693359375h : log(arg + sqrt(arg - 1.0h) * sqrt(arg + 1.0h));
}

half4 naga_asinh(half4 arg) {
    half4 abs_arg = abs(arg);
    half4 res = abs_arg >= 64.0h ? log(abs_arg) + 0.693359375h : log(abs_arg + sqrt(abs_arg * abs_arg + 1.0h));
    return arg < 0.0h ? -res : res;
}

half4 naga_acosh(half4 arg) {
    return arg >= 64.0h ? log(arg) + 0.693359375h : log(arg + sqrt(arg - 1.0h) * sqrt(arg + 1.0h));
}

[numthreads(1, 1, 1)]
void main()
{
    float _e4 = asfloat(data.Load(0));
    float _e8 = asfloat(data.Load(0));
    data.Store(0, asuint((naga_asinh(_e4) + naga_acosh(_e8))));
    float4 _e15 = asfloat(data.Load4(16));
    float4 _e19 = asfloat(data.Load4(16));
    data.Store4(16, asuint((naga_asinh(_e15) + naga_acosh(_e19))));
    half _e26 = data.Load<half>(32);
    half _e30 = data.Load<half>(32);
    data.Store(32, (naga_asinh(_e26) + naga_acosh(_e30)));
    half4 _e37 = data.Load<half4>(40);
    half4 _e41 = data.Load<half4>(40);
    data.Store(40, (naga_asinh(_e37) + naga_acosh(_e41)));
    return;
}
