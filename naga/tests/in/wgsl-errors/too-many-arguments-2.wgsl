// Despite the name, this checks a wrong argument type rather than an extra argument.

fn foo() -> f32 {
            return distance(vec2<f32>(), 0i);
        }
