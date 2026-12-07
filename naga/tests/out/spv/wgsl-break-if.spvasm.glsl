#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main()
{
    uvec2 _37 = uvec2(4294967295u);
    bool _25 = false;
    bool _18 = false;
    uvec2 _38 = uvec2(4294967295u);
    uvec2 _34 = uvec2(4294967295u);
    bool _27 = false;
    uvec2 _36 = uvec2(4294967295u);
    do
    {
        uvec2 _46 = _34;
        _34 = _46 - uvec2(uint(_46.y == 0u), 1u);
        if (all(equal(_46, uvec2(0u))))
        {
            break;
        }
    } while (!true);
    _18 = false;
    bool _21 = false;
    bool _23 = false;
    for (;;)
    {
        uvec2 _64 = _36;
        _36 = _64 - uvec2(uint(_64.y == 0u), 1u);
        if (all(equal(_64, uvec2(0u))))
        {
            break;
        }
        _21 = _18;
        _23 = _18 != _21;
        if (_18 == _23)
        {
            break;
        }
        else
        {
            continue;
        }
    }
    _25 = false;
    _27 = false;
    bool _29 = false;
    do
    {
        uvec2 _85 = _37;
        _37 = _85 - uvec2(uint(_85.y == 0u), 1u);
        if (all(equal(_85, uvec2(0u))))
        {
            break;
        }
        _27 = _25;
        _29 = _25 != _27;
    } while (!(_25 == _29));
    uint _31 = 0u;
    do
    {
        uvec2 _105 = _38;
        _38 = _105 - uvec2(uint(_105.y == 0u), 1u);
        if (all(equal(_105, uvec2(0u))))
        {
            break;
        }
        _31++;
    } while (!(_31 == 5u));
}

