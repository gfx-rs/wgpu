struct D {
    float4 a;
};

struct Uniforms {
    uint D_1;
    int _pad1_0;
    int _pad1_1;
    int _pad1_2;
    D j[12];
};

cbuffer u : register(b0) { Uniforms u; }

[numthreads(1, 1, 1)]
void main()
{
    float _e5 = u.j[0].a.x;
    uint _e8 = u.D_1;
    float x = (_e5 + float(_e8));
    if ((x < 0.0)) {
        return;
    } else {
        return;
    }
}
