#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main()
{
    uvec2 _20 = uvec2(4294967295u);
    int _17 = 0;
    for (;;)
    {
        uvec2 _29 = _20;
        _20 = _29 - uvec2(uint(_29.y == 0u), 1u);
        if (all(equal(_29, uvec2(0u))))
        {
            break;
        }
        if (!(_17 < 4))
        {
            break;
        }
        break;
    }
}

