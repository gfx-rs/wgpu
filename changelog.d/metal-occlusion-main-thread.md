+++
category = "bug-fixes"
area = "metal"
+++

`Surface::get_current_texture` no longer reads the window's occlusion state, which is main-thread-only, when called on another thread. There, it no longer returns `CurrentSurfaceTexture::Occluded` for an occluded window.
