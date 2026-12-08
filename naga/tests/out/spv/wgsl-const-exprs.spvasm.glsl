#version 460
layout(local_size_x = 2, local_size_y = 3, local_size_z = 1) in;

const int _63[9] = int[](1, 2, 3, 4, 5, 6, 7, 8, 9);

void main()
{
    uint _145 = 0u;
    float _138[2] = float[](0.0, 0.0);
    int _132 = 0;
    uint _126 = 0u;
    bool _120 = false;
    bool _114 = false;
    bool _108 = false;
    ivec3 _101 = ivec3(0);
    bool _92 = false;
    ivec4 _85 = ivec4(0);
    int _79 = 0;
    int _73 = 0;
    ivec4 _65 = ivec4(0);
    int _147 = 0;
    uint _140 = 0u;
    uint _134 = 0u;
    int _128 = 0;
    bool _122 = false;
    bool _116 = false;
    bool _110 = false;
    ivec3 _104 = ivec3(0);
    vec4 _95 = vec4(0.0);
    int _87 = 0;
    ivec4 _81 = ivec4(0);
    int _75 = 0;
    int _68 = 0;
    int _149 = 0;
    float _142 = 0.0;
    int _136 = 0;
    uint _130 = 0u;
    int _124 = 0;
    bool _118 = false;
    bool _112 = false;
    ivec3 _106 = ivec3(0);
    float _98[2] = float[](0.0, 0.0);
    uint _89 = 0u;
    ivec4 _83 = ivec4(0);
    int _77 = 0;
    int _71 = 0;
    _65 = ivec4(4, 3, 2, 1);
    _68 = 2;
    _71 = 6;
    _73 = 30;
    _75 = 0;
    _77 = 0;
    _79 = 70;
    _81 = ivec4(0);
    _75 = _73;
    _77 = _75;
    _81 = ivec4(_73, _75, _77, _79);
    _83 = ivec4(-4);
    _85 = ivec4(-4);
    _87 = 1;
    do
    {
        _92 = false;
        switch (_87)
        {
            case 0:
            {
                _89 = 10u;
                _92 = true;
                break;
            }
            case 1:
            {
                _89 = 20u;
                _92 = true;
                break;
            }
            case 2:
            {
                _89 = 30u;
                _92 = true;
                break;
            }
            default:
            {
                _89 = 0u;
                _92 = true;
                break;
            }
        }
        if (_92)
        {
            break;
        }
        break;
    } while(false);
    _95 = vec4(2.0, 1.0, 1.0, 1.0);
    _98 = float[](0.0, 0.0);
    _101 = ivec3(1);
    _104 = ivec3(0, 1, 2);
    _106 = ivec3(1, 0, 2);
    _108 = false;
    _110 = true;
    _112 = false;
    _114 = true;
    _116 = false;
    _118 = true;
    _120 = false;
    _122 = true;
    _124 = 4;
    _126 = 4u;
    _128 = 12;
    _130 = 12u;
    _132 = 70;
    _134 = 70u;
    _136 = -4;
    _138 = float[](0.0, 0.0);
    _140 = 1u;
    _142 = 1.0;
    _145 = 1u;
    _147 = 0;
    _149 = 0;
    _147 = _63[_140];
    _149 = ivec4(1, 2, 3, 4)[_140];
}

