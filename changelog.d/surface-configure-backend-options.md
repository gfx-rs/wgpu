+++
category = "major"
+++

#### `Surface::configure` now accepts backend options

`Surface::configure` now has a third argument `backend_options` that may contain platform-specific configuration.

To maintain current behavior, pass `Default::default()`.

```diff
-surface.configure(&device, &config)
+surface.configure(&device, &config, Default::default())
```
