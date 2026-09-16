+++
category = "added"
area = "naga"
+++

`naga::compact::compact` now accepts functions whose expression arenas contain forward references (an expression referring to a later one), and renumbers the function's expressions so that every expression precedes its users. This lets passes that rewrite function bodies append expressions freely and run compaction afterwards. Modules without forward references are compacted exactly as before.
