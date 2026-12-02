// Assigning to a member of a `let` struct.

        struct S { a: i32 }

        fn f() {
            let a = S(10);
	        a.a = 20;
        }
