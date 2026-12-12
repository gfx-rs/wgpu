+++
category = "bug-fixes"
area = "metal"
+++

Fix a GPU timeout of about 6 seconds on every second device opened in a process on Intel Macs such as those with the Iris Plus 655, and use indirect command buffers for multi-draws there, including on macOS 15, whose driver otherwise runs none of their draws.
