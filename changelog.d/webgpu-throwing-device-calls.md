+++
category = "bug-fixes"
area = "webgpu"
+++

Report browser device calls that throw, for example after Safari's GPU process dies, through the uncaptured error handler and fire the device-lost callback, instead of panicking.
