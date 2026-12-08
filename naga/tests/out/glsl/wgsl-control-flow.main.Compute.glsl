#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    int pos = 0;
    bool local = false;
    int i = 0;
    bool local_1 = false;
    bool local_2 = false;
    int x = 0;
    int x_1 = 0;
    int y = 0;
    int z = 0;
    int x_2 = 0;
    int y_1 = 0;
    int z_1 = 0;
    int w = 0;
    int pos_1 = 0;
    do {
        pos = 0;
        local = false;
        memoryBarrierBuffer();
        barrier();
        memoryBarrierShared();
        barrier();
        memoryBarrierImage();
        barrier();
        do {
            pos = 1;
        } while(false);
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
    } while(false);
    i = 1;
    int _e38 = i;
    do {
        break;
    } while(false);
    switch(0) {
        case 0: {
            break;
        }
        default: {
            break;
        }
    }
    do {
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
    } while(false);
    do {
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
    } while(false);
    x = 1;
    int _e54 = x;
    while(true) {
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
                        while(true) {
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
        bool should_continue = false;
        do {
            should_continue = true;
            break;
        } while(false);
        if (should_continue) {
            continue;
        }
    }
    while(true) {
        bool should_continue_1 = false;
        do {
            do {
                should_continue_1 = true;
                break;
            } while(false);
            if (should_continue_1) {
                break;
            }
        } while(false);
        if (should_continue_1) {
            continue;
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

