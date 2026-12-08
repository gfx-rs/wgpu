+++
category = "added"
area = "naga"
+++

`naga::compact::compact` now accepts functions whose expression arenas contain forward references (an expression referring to a later one), and renumbers the function's expressions so that every expression precedes its users. It also accepts functions that call later functions, and moves callees before their callers. This lets passes that rewrite a module append expressions and functions freely and run compaction afterwards. Modules without forward references are compacted exactly as before.
