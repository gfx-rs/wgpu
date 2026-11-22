+++
category = "bug-fixes"
area = "gles"
+++

Fix multiview by reporting `Limits::max_multiview_view_count` from `GL_MAX_VIEWS_OVR` instead of 0, and implement multiview render passes on native OpenGL and OpenGL ES with `GL_OVR_multiview2`. Multi-layer multiview attachments must be of textures whose `texture_binding_view_dimension` is `D2Array`.
