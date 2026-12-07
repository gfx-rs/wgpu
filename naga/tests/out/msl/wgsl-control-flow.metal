// language: metal1.2
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


kernel void main_(
) {
    int pos = {};
    bool local = {};
    int i = {};
    bool local_1 = {};
    bool local_2 = {};
    int x = {};
    int x_1 = {};
    int y = {};
    int z = {};
    int x_2 = {};
    int y_1 = {};
    int z_1 = {};
    int w = {};
    int pos_1 = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    metal::uint2 loop_bound_1 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_2 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_3 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_4 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_5 = metal::uint2(4294967295u);
    switch(0) {
        default: {
            pos = int {};
            local = false;
            metal::threadgroup_barrier(metal::mem_flags::mem_device);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::threadgroup_barrier(metal::mem_flags::mem_texture);
            switch(1) {
                default: {
                    pos = 1;
                    break;
                }
            }
            int _e12 = pos;
            switch(_e12) {
                case 1: {
                    pos = 0;
                    break;
                }
                case 2: {
                    pos = 1;
                    break;
                }
                case 3:
                case 4: {
                    pos = 2;
                    break;
                }
                case 5: {
                    pos = 3;
                    break;
                }
                default:
                case 6: {
                    pos = 4;
                    break;
                }
            }
            switch(0u) {
                case 0u: {
                    break;
                }
                default: {
                    break;
                }
            }
            int _e19 = pos;
            switch(_e19) {
                case 1: {
                    pos = 0;
                    break;
                }
                case 2: {
                    pos = 1;
                    break;
                }
                case 3: {
                    pos = 2;
                    break;
                }
                case 4: {
                    break;
                }
                default: {
                    pos = 3;
                    break;
                }
            }
            int _e24 = pos;
            switch(_e24) {
                case 1: {
                    pos = 0;
                    local = true;
                    break;
                }
                case 2: {
                    pos = 1;
                    local = true;
                    break;
                }
                case 3:
                case 4: {
                    pos = 2;
                    local = true;
                    break;
                }
                case 5:
                case 6: {
                    pos = 3;
                    local = true;
                    break;
                }
                default: {
                    pos = 4;
                    local = true;
                    break;
                }
            }
            bool _e35 = local;
            if (_e35) {
                break;
            }
            break;
        }
    }
    i = 1;
    int _e38 = i;
    switch(_e38) {
        default: {
            break;
        }
    }
    switch(0) {
        case 0: {
            break;
        }
        default: {
            break;
        }
    }
    switch(0) {
        default: {
            local_1 = false;
            switch(0u) {
                case 0u: {
                    break;
                }
                default: {
                    break;
                }
            }
            switch(0u) {
                case 0u: {
                    local_1 = true;
                    break;
                }
                default: {
                    local_1 = true;
                    break;
                }
            }
            bool _e45 = local_1;
            if (_e45) {
                break;
            }
            break;
        }
    }
    switch(0) {
        default: {
            local_2 = false;
            switch(0) {
                case 0: {
                    local_2 = true;
                    break;
                }
                case 1: {
                    local_2 = true;
                    break;
                }
                case 2: {
                    local_2 = true;
                    break;
                }
                case 3: {
                    local_2 = true;
                    break;
                }
                case 4: {
                    local_2 = true;
                    break;
                }
                default: {
                    local_2 = true;
                    break;
                }
            }
            bool _e51 = local_2;
            if (_e51) {
                break;
            }
            break;
        }
    }
    x = 1;
    int _e54 = x;
    while(true) {
        {
            metal::uint2 _e78 = loop_bound;
            loop_bound = _e78 - metal::uint2((_e78.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e78 == metal::uint2(0u))) {
                break;
            }
        }
        switch(_e54) {
            case 1: {
                continue;
            }
            default: {
                break;
            }
        }
    }
    x_1 = 1;
    int _e56 = x_1;
    y = 2;
    int _e58 = y;
    z = 3;
    int _e60 = z;
    while(true) {
        {
            metal::uint2 _e105 = loop_bound_1;
            loop_bound_1 = _e105 - metal::uint2((_e105.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e105 == metal::uint2(0u))) {
                break;
            }
        }
        switch(_e56) {
            case 1: {
                continue;
            }
            case 2: {
                switch(_e58) {
                    case 1: {
                        continue;
                    }
                    default: {
                        loop_bound_2 = metal::uint2(4294967295u);
                        while(true) {
                            {
                                metal::uint2 _e93 = loop_bound_2;
                                loop_bound_2 = _e93 - metal::uint2((_e93.y == 0u) ? 1u : 0u, 1u);
                                if (metal::all(_e93 == metal::uint2(0u))) {
                                    break;
                                }
                            }
                            switch(_e60) {
                                case 1: {
                                    continue;
                                }
                                default: {
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
                break;
            }
            default: {
                break;
            }
        }
        switch(_e58) {
            default: {
                continue;
            }
        }
    }
    while(true) {
        {
            metal::uint2 _e117 = loop_bound_3;
            loop_bound_3 = _e117 - metal::uint2((_e117.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e117 == metal::uint2(0u))) {
                break;
            }
        }
        switch(_e58) {
            case 1:
            default: {
                switch(_e60) {
                    default: {
                        continue;
                    }
                }
                break;
            }
        }
    }
    x_2 = 1;
    int _e62 = x_2;
    y_1 = 2;
    int _e64 = y_1;
    z_1 = 3;
    int _e66 = z_1;
    w = 4;
    pos_1 = 0;
    while(true) {
        {
            metal::uint2 _e129 = loop_bound_4;
            loop_bound_4 = _e129 - metal::uint2((_e129.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e129 == metal::uint2(0u))) {
                break;
            }
        }
        switch(_e62) {
            case 1: {
                pos_1 = 1;
                break;
            }
            default: {
                break;
            }
        }
    }
    while(true) {
        {
            metal::uint2 _e141 = loop_bound_5;
            loop_bound_5 = _e141 - metal::uint2((_e141.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e141 == metal::uint2(0u))) {
                break;
            }
        }
        switch(_e62) {
            case 1: {
                break;
            }
            case 2: {
                switch(_e64) {
                    case 1: {
                        continue;
                    }
                    default: {
                        switch(_e66) {
                            case 1: {
                                pos_1 = 2;
                                break;
                            }
                            default: {
                                break;
                            }
                        }
                        break;
                    }
                }
                break;
            }
            default: {
                break;
            }
        }
    }
    return;
}
