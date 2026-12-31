fn switchEmpty(a: i32) {
    var a_1: i32;

    a_1 = a;
    let _e2 = a_1;
    switch _e2 {
        default: {
        }
    }
    return;
}

fn switchNoDefault(a_2: i32) {
    var a_3: i32;

    a_3 = a_2;
    let _e2 = a_3;
    switch _e2 {
        case 0: {
        }
        default: {
        }
    }
    return;
}

fn switchCaseImplConv(a_4: u32) {
    var a_5: u32;

    a_5 = a_4;
    let _e2 = a_5;
    switch _e2 {
        case 0u: {
        }
        default: {
        }
    }
    return;
}

fn switchNoLastBreak(a_6: i32) {
    var a_7: i32;
    var b: i32;

    a_7 = a_6;
    let _e2 = a_7;
    switch _e2 {
        default: {
            let _e3 = a_7;
            b = _e3;
        }
    }
    return;
}

fn switchScopedCases(a_8: i32) -> i32 {
    var a_9: i32;
    var b_1: i32;
    var b_2: i32;

    a_9 = a_8;
    let _e2 = a_9;
    switch _e2 {
        case 0: {
            {
                let _e3 = a_9;
                b_1 = (_e3 + 1i);
                break;
            }
        }
        case 1: {
            {
                let _e7 = a_9;
                b_2 = (_e7 + 2i);
                let _e11 = b_2;
                return _e11;
            }
        }
        default: {
            {
                break;
            }
        }
    }
    return 0i;
}

fn switchReturnCase(a_10: i32) -> i32 {
    var a_11: i32;

    a_11 = a_10;
    let _e2 = a_11;
    switch _e2 {
        case 0: {
            return 1i;
        }
        default: {
        }
    }
    return 0i;
}

fn main_1() {
    switchEmpty(1i);
    switchNoDefault(2i);
    switchCaseImplConv(3u);
    switchNoLastBreak(4i);
    let _e5 = switchScopedCases(5i);
    let _e7 = switchReturnCase(6i);
    return;
}

@fragment
fn main() {
    main_1();
    return;
}
