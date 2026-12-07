#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    bool a = false;
    bool b = false;
    bool c = false;
    bool a_1 = false;
    bool d = false;
    bool e = false;
    uint counter = 0u;
    bool loop_init = true;
    while(true) {
        if (!loop_init) {
            if (true) {
                break;
            }
        }
        loop_init = false;
    }
    a = false;
    bool _e4 = a;
    b = false;
    c = false;
    bool loop_init_1 = true;
    while(true) {
        if (!loop_init_1) {
            b = _e4;
            bool _e6 = b;
            c = (_e4 != _e6);
            bool _e9 = c;
            if ((_e4 == _e9)) {
                break;
            }
        }
        loop_init_1 = false;
    }
    a_1 = false;
    bool _e16 = a_1;
    d = false;
    e = false;
    bool loop_init_2 = true;
    while(true) {
        if (!loop_init_2) {
            bool _e21 = e;
            if ((_e16 == _e21)) {
                break;
            }
        }
        loop_init_2 = false;
        d = _e16;
        bool _e18 = d;
        e = (_e16 != _e18);
    }
    counter = 0u;
    bool loop_init_3 = true;
    while(true) {
        if (!loop_init_3) {
            uint _e32 = counter;
            if ((_e32 == 5u)) {
                break;
            }
        }
        loop_init_3 = false;
        uint _e29 = counter;
        counter = (_e29 + 1u);
    }
    return;
}

