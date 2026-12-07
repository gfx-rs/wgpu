#version 310 es

precision highp float;
precision highp int;


void main() {
    bool param = false;
    param = false;
    param = false;
    bool loop_init = true;
    while(true) {
        if (!loop_init) {
            bool _e2 = param;
            if (!(_e2)) {
                break;
            }
        }
        loop_init = false;
        continue;
    }
}

