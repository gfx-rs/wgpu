## --hlsl-shader-model

```console
$ naga --shader-model 60 tests/in/tri.wgsl - --output-kind hlsl
cbuffer tint : register(b0) { float4 tint; }

float4 vs_main(uint i : SV_VertexID) : SV_Position
{
    return float4(float(i), 0.0, 0.0, 1.0);
}

float4 fs_main() : SV_Target0
{
    float4 _e1 = tint;
    return _e1;
}

$ naga --hlsl-shader-model 69 tests/in/compute.wgsl - --output-kind hlsl
[numthreads(1, 1, 1)]
void main()
{
    return;
}

$ naga --hlsl-shader-model 6.8 tests/in/compute.wgsl - --output-kind hlsl
[numthreads(1, 1, 1)]
void main()
{
    return;
}

$ naga --hlsl-shader-model 70 tests/in/compute.wgsl - --output-kind hlsl
? 2
error: invalid value '70' for '--hlsl-shader-model <HLSL_SHADER_MODEL>'
  [possible values: 50, 51, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69]

For more information, try '--help'.

```

## --hlsl-multisampled

```console
$ naga tests/in/early-depth.wgsl - --output-kind hlsl
struct FragmentInput_main {
    noperspective centroid float4 pos_1 : SV_Position;
};

float main(FragmentInput_main fragmentinput_main) : SV_DepthGreaterEqual
{
    float4 pos = float4(fragmentinput_main.pos_1.xyz, 1.0 / fragmentinput_main.pos_1.w);
    return pos.z;
}

$ naga --hlsl-multisampled tests/in/early-depth.wgsl - --output-kind hlsl
struct FragmentInput_main {
    float4 pos_1 : SV_Position;
};

float main(FragmentInput_main fragmentinput_main) : SV_Depth
{
    float4 pos = float4(fragmentinput_main.pos_1.xyz, 1.0 / fragmentinput_main.pos_1.w);
    return pos.z;
}

$ naga tests/in/early-depth.wgsl - --config-json '{"output_kind": "hlsl", "hlsl_multisampled": true}'
struct FragmentInput_main {
    float4 pos_1 : SV_Position;
};

float main(FragmentInput_main fragmentinput_main) : SV_Depth
{
    float4 pos = float4(fragmentinput_main.pos_1.xyz, 1.0 / fragmentinput_main.pos_1.w);
    return pos.z;
}

```

## --hlsl-fragment-entry-point

```console
$ naga --entry-point vs tests/in/fragment-entry-point.wgsl - --output-kind hlsl
struct V {
    float4 p : SV_Position;
    float4 a : LOC0;
    float4 b : LOC1;
};

struct VertexOutput_vs {
    float4 a_1 : LOC0;
    float4 b : LOC1;
    float4 p : SV_Position;
};

V ConstructV(float4 arg0, float4 arg1, float4 arg2) {
    V ret = (V)0;
    ret.p = arg0;
    ret.a = arg1;
    ret.b = arg2;
    return ret;
}

VertexOutput_vs vs()
{
    const V v = ConstructV((0.0).xxxx, (1.0).xxxx, (2.0).xxxx);
    const VertexOutput_vs v_1 = { v.a, v.b, v.p };
    return v_1;
}


$ naga --entry-point vs --hlsl-fragment-entry-point fs tests/in/fragment-entry-point.wgsl - --output-kind hlsl
struct V {
    float4 p : SV_Position;
    float4 a : LOC0;
    float4 b : LOC1;
};

struct VertexOutput_vs {
    float4 a_1 : LOC0;
    float4 p : SV_Position;
};

V ConstructV(float4 arg0, float4 arg1, float4 arg2) {
    V ret = (V)0;
    ret.p = arg0;
    ret.a = arg1;
    ret.b = arg2;
    return ret;
}

VertexOutput_vs vs()
{
    const V v = ConstructV((0.0).xxxx, (1.0).xxxx, (2.0).xxxx);
    const VertexOutput_vs v_1 = { v.a, v.p };
    return v_1;
}


$ naga --hlsl-fragment-entry-point nope tests/in/fragment-entry-point.wgsl - --output-kind hlsl
? 1
error: --hlsl-fragment-entry-point: no fragment entry point `nope`

```
