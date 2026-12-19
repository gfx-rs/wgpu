+++
category = "bug-fixes"
area = "general"
+++

The trace format has changed and now ends each action with an ASCII record separator character (`0x1E`), so the player can replay a trace that was cut short (for example, because the traced program crashed) up to its last complete action, instead of failing on the missing closing `]`.
