fn continueInIf() -> i32 {
    var i: i32 = 0i;

    loop {
        {
            let _e2 = i;
            i = (_e2 + 1i);
            let _e5 = i;
            if (_e5 == 2i) {
                continue;
            }
        }
        continuing {
            let _e8 = i;
            break if !((_e8 < 2i));
        }
    }
    let _e12 = i;
    return _e12;
}

fn endsInContinue() -> i32 {
    var i_1: i32 = 0i;

    loop {
        {
            let _e2 = i_1;
            i_1 = (_e2 + 1i);
            continue;
        }
        continuing {
            let _e5 = i_1;
            break if !((_e5 < 3i));
        }
    }
    let _e9 = i_1;
    return _e9;
}

fn breakAndNested() -> i32 {
    var total: i32 = 0i;
    var i_2: i32 = 0i;
    var j: i32;

    loop {
        {
            j = 0i;
            loop {
                {
                    let _e6 = j;
                    j = (_e6 + 1i);
                    let _e9 = j;
                    if (_e9 == 2i) {
                        continue;
                    }
                    let _e12 = j;
                    if (_e12 > 3i) {
                        break;
                    }
                    let _e15 = total;
                    let _e16 = j;
                    total = (_e15 + _e16);
                }
                continuing {
                    let _e18 = j;
                    break if !((_e18 < 5i));
                }
            }
            let _e22 = i_2;
            i_2 = (_e22 + 1i);
            let _e25 = i_2;
            if (_e25 == 4i) {
                break;
            }
        }
        continuing {
            break if false;
        }
    }
    let _e29 = total;
    return _e29;
}

fn endsInReturn(i_3: ptr<function, i32>) {
    loop {
        {
            let _e1 = (*i_3);
            (*i_3) = (_e1 + 1i);
            return;
        }
        continuing {
            let _e4 = (*i_3);
            break if !((_e4 < 10i));
        }
    }
    return;
}

fn main_1() {
    var i_4: i32;

    let _e0 = continueInIf();
    let _e1 = endsInContinue();
    let _e3 = breakAndNested();
    i_4 = ((_e0 + _e1) + _e3);
    endsInReturn((&i_4));
    return;
}

@fragment
fn main() {
    main_1();
    return;
}
