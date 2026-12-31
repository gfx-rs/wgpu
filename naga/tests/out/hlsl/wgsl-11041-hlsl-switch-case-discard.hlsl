struct FragmentInput_default_discards {
    nointerpolation uint selector_2 : LOC0;
};

struct FragmentInput_case_discards {
    nointerpolation uint selector_3 : LOC0;
};

float4 default_discards(FragmentInput_default_discards fragmentinput_default_discards) : SV_Target0
{
    uint selector = fragmentinput_default_discards.selector_2;
    float4 c = float4(0.0, 0.0, 0.0, 1.0);

    switch(selector) {
        case 1u: {
            c = float4(1.0, 0.0, 0.0, 1.0);
            break;
        }
        default: {
            discard;
            break;
        }
    }
    float4 _e12 = c;
    return _e12;
}

float4 case_discards(FragmentInput_case_discards fragmentinput_case_discards) : SV_Target0
{
    uint selector_1 = fragmentinput_case_discards.selector_3;
    float4 c_1 = float4(0.0, 0.0, 0.0, 1.0);

    switch(selector_1) {
        case 1u:
        case 2u: {
            c_1.x = 1.0;
            discard;
            break;
        }
        case 3u: {
            float4 _e9 = c_1;
            return _e9;
        }
        default: {
            c_1.y = 1.0;
            break;
        }
    }
    float4 _e12 = c_1;
    return _e12;
}
