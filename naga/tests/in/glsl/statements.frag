#version 460 core

void switchEmpty(int a) {
    switch (a) {}

    return;
}

void switchNoDefault(int a) {
    switch (a) {
        case 0:
            break;
    }

    return;
}

void switchCaseImplConv(uint a) {
    switch (a) {
        case 0:
            break;
    }

    return;
}

void switchNoLastBreak(int a) {
    switch (a) {
        default:
            int b = a;
    }

    return;
}

int switchScopedCases(int a) {
    switch (a) {
        case 0: {
            int b = a + 1;
            break;
        }
        case 1: {
            int b = a + 2;
            return b;
        }
        default: {
            break;
        }
    }

    return 0;
}

int switchReturnCase(int a) {
    switch (a) {
        case 0:
            return 1;
        default:
            break;
    }

    return 0;
}

void main() {
    switchEmpty(1);
    switchNoDefault(2);
    switchCaseImplConv(3);
    switchNoLastBreak(4);
    switchScopedCases(5);
    switchReturnCase(6);
}
