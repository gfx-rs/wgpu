+++
category = "changes"
area = "general"
pr = 11044
author = "inner-daemons"
+++

Pipeline creation fails with an internal error for an entry point that exceeds 128Mi statements and expressions with all calls inlined, which could stall shader compilers. Direct naga users can call `FunctionInfo::check_inlined_size`.
