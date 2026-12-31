#version 460

// In a do-while loop, `continue` jumps to the condition.

int continueInIf() {
    int i = 0;
    do {
        i++;
        if (i == 2) continue;
    } while (i < 2);
    return i;
}

int endsInContinue() {
    int i = 0;
    do {
        i++;
        continue;
    } while (i < 3);
    return i;
}

int breakAndNested() {
    int total = 0;
    int i = 0;
    do {
        int j = 0;
        do {
            j++;
            if (j == 2) continue;
            if (j > 3) break;
            total += j;
        } while (j < 5);
        i++;
        if (i == 4) break;
    } while (true);
    return total;
}

void endsInReturn(inout int i) {
    do {
        i++;
        return;
    } while (i < 10);
}

void main() {
    int i = continueInIf() + endsInContinue() + breakAndNested();
    endsInReturn(i);
}
