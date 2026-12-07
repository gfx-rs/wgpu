#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main()
{
    uvec2 _59 = uvec2(4294967295u);
    uvec2 _56 = uvec2(4294967295u);
    int _51 = 0;
    int _45 = 0;
    int _39 = 0;
    bool _33 = false;
    bool _26 = false;
    uvec2 _58 = uvec2(4294967295u);
    uvec2 _55 = uvec2(4294967295u);
    int _49 = 0;
    int _43 = 0;
    int _37 = 0;
    bool _31 = false;
    int _23 = 0;
    uvec2 _57 = uvec2(4294967295u);
    uvec2 _53 = uvec2(4294967295u);
    int _47 = 0;
    int _41 = 0;
    int _35 = 0;
    int _29 = 0;
    do
    {
        _23 = 0;
        _26 = false;
        memoryBarrierBuffer();
        barrier();
        barrier();
        groupMemoryBarrier();
        barrier();
        do
        {
            _23 = 1;
            break;
        } while(false);
        switch (_23)
        {
            case 1:
            {
                _23 = 0;
                break;
            }
            case 2:
            {
                _23 = 1;
                break;
            }
            case 3:
            case 4:
            {
                _23 = 2;
                break;
            }
            case 5:
            {
                _23 = 3;
                break;
            }
            default:
            {
                _23 = 4;
                break;
            }
        }
        switch (0u)
        {
            case 0u:
            {
                break;
            }
            default:
            {
                break;
            }
        }
        switch (_23)
        {
            case 1:
            {
                _23 = 0;
                break;
            }
            case 2:
            {
                _23 = 1;
                break;
            }
            case 3:
            {
                _23 = 2;
                break;
            }
            case 4:
            {
                break;
            }
            default:
            {
                _23 = 3;
                break;
            }
        }
        switch (_23)
        {
            case 1:
            {
                _23 = 0;
                _26 = true;
                break;
            }
            case 2:
            {
                _23 = 1;
                _26 = true;
                break;
            }
            case 3:
            case 4:
            {
                _23 = 2;
                _26 = true;
                break;
            }
            case 5:
            case 6:
            {
                _23 = 3;
                _26 = true;
                break;
            }
            default:
            {
                _23 = 4;
                _26 = true;
                break;
            }
        }
        if (_26)
        {
            break;
        }
        break;
    } while(false);
    _29 = 1;
    do
    {
        break;
    } while(false);
    switch (0)
    {
        case 0:
        {
            break;
        }
        default:
        {
            break;
        }
    }
    do
    {
        _31 = false;
        switch (0u)
        {
            case 0u:
            {
                break;
            }
            default:
            {
                break;
            }
        }
        switch (0u)
        {
            case 0u:
            {
                _31 = true;
                break;
            }
            default:
            {
                _31 = true;
                break;
            }
        }
        if (_31)
        {
            break;
        }
        break;
    } while(false);
    do
    {
        _33 = false;
        switch (0)
        {
            case 0:
            {
                _33 = true;
                break;
            }
            case 1:
            {
                _33 = true;
                break;
            }
            case 2:
            {
                _33 = true;
                break;
            }
            case 3:
            {
                _33 = true;
                break;
            }
            case 4:
            {
                _33 = true;
                break;
            }
            default:
            {
                _33 = true;
                break;
            }
        }
        if (_33)
        {
            break;
        }
        break;
    } while(false);
    _35 = 1;
    for (;;)
    {
        uvec2 _132 = _53;
        _53 = _132 - uvec2(uint(_132.y == 0u), 1u);
        if (all(equal(_132, uvec2(0u))))
        {
            break;
        }
        switch (_35)
        {
            case 1:
            {
                continue;
            }
            default:
            {
                break;
            }
        }
        continue;
    }
    _37 = 1;
    _39 = 2;
    _41 = 3;
    for (;;)
    {
        uvec2 _155 = _55;
        _55 = _155 - uvec2(uint(_155.y == 0u), 1u);
        if (all(equal(_155, uvec2(0u))))
        {
            break;
        }
        switch (_37)
        {
            case 1:
            {
                continue;
            }
            case 2:
            {
                switch (_39)
                {
                    case 1:
                    {
                        continue;
                    }
                    default:
                    {
                        _56 = uvec2(4294967295u);
                        for (;;)
                        {
                            uvec2 _178 = _56;
                            _56 = _178 - uvec2(uint(_178.y == 0u), 1u);
                            if (all(equal(_178, uvec2(0u))))
                            {
                                break;
                            }
                            switch (_41)
                            {
                                case 1:
                                {
                                    continue;
                                }
                                default:
                                {
                                    break;
                                }
                            }
                            continue;
                        }
                        break;
                    }
                }
                break;
            }
            default:
            {
                break;
            }
        }
        do
        {
            continue;
        } while(false);
        continue;
    }
    for (;;)
    {
        uvec2 _199 = _57;
        _57 = _199 - uvec2(uint(_199.y == 0u), 1u);
        if (all(equal(_199, uvec2(0u))))
        {
            break;
        }
        switch (_39)
        {
            default:
            {
                do
                {
                    continue;
                } while(false);
                break;
            }
        }
        continue;
    }
    _43 = 1;
    _45 = 2;
    _47 = 3;
    _49 = 4;
    _51 = 0;
    for (;;)
    {
        uvec2 _222 = _58;
        _58 = _222 - uvec2(uint(_222.y == 0u), 1u);
        if (all(equal(_222, uvec2(0u))))
        {
            break;
        }
        switch (_43)
        {
            case 1:
            {
                _51 = 1;
                break;
            }
            default:
            {
                break;
            }
        }
        continue;
    }
    for (;;)
    {
        uvec2 _241 = _59;
        _59 = _241 - uvec2(uint(_241.y == 0u), 1u);
        if (all(equal(_241, uvec2(0u))))
        {
            break;
        }
        switch (_43)
        {
            case 1:
            {
                break;
            }
            case 2:
            {
                switch (_45)
                {
                    case 1:
                    {
                        continue;
                    }
                    default:
                    {
                        switch (_47)
                        {
                            case 1:
                            {
                                _51 = 2;
                                break;
                            }
                            default:
                            {
                                break;
                            }
                        }
                        break;
                    }
                }
                break;
            }
            default:
            {
                break;
            }
        }
        continue;
    }
}

