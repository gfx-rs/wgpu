+++
category = "bug-fixes"
area = "general"
+++

Fix GPU memory growing with each burst of `Queue::write_buffer` or `Queue::write_texture` calls. The internal command encoders that record these writes keep the memory of their largest batch, and are no longer reused for other command encoders.
