//! Surface tests that need a real window.
//!
//! These cannot live in the `wgpu-gpu` harness: that harness runs each test on a
//! worker thread, and `winit` requires the main thread. This binary therefore
//! forces `libtest-mimic` to run trials inline on the main thread.
//!
//! For web, this is covered by an ordinary gpu test,
//! `tests/tests/wgpu-gpu/surface_configure_web.rs`.
//!
//! This test only supports environments where creating a window and running
//! integration tests is readily supported, meaning it:
//!  - does not build for wasm,
//!  - does not build for iOS, tvOS, watchOS, or Android,
//!  - marks itself as "ignored" on Linux if none of `WAYLAND_DISPLAY`, `WAYLAND_SOCKET`, or
//!    `DISPLAY` is set.

#[cfg(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos")),
    target_os = "android",
))]
fn main() {}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(not(target_vendor = "apple"), target_os = "macos"),
    not(target_os = "android"),
))]
fn main() {
    native::main();
}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(not(target_vendor = "apple"), target_os = "macos"),
    not(target_os = "android"),
))]
mod native {
    use std::sync::Arc;

    use winit::{
        application::ApplicationHandler,
        event_loop::{ActiveEventLoop, EventLoop, OwnedDisplayHandle},
        platform::run_on_demand::EventLoopExtRunOnDemand,
        window::{Window, WindowAttributes},
    };

    struct Harness {
        failure: Option<String>,
    }

    impl ApplicationHandler for Harness {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            let window = Arc::new(
                event_loop
                    .create_window(WindowAttributes::default().with_visible(false))
                    .expect("failed to create window"),
            );
            let display_handle = event_loop.owned_display_handle();
            if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                surface_configure(window.clone(), display_handle.clone());
                surface_frames_can_be_dropped(window.clone(), display_handle.clone());
                surface_frames_race_configures(window, display_handle);
            })) {
                let message = if let Some(s) = e.downcast_ref::<&str>() {
                    (*s).to_owned()
                } else if let Some(s) = e.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "panic with non-string payload".to_owned()
                };
                self.failure = Some(message);
            }
            event_loop.exit();
        }

        fn window_event(
            &mut self,
            _: &ActiveEventLoop,
            _: winit::window::WindowId,
            _: winit::event::WindowEvent,
        ) {
        }
    }

    fn surface_configure(window: Arc<Window>, display_handle: OwnedDisplayHandle) {
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(display_handle)),
        );

        let surface = instance.create_surface(window).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("no adapter supports the window surface");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits:
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .unwrap();

        let mut config = surface.get_default_config(&adapter, 256, 256).unwrap();
        surface.configure(&device, &config);

        // Reconfigure the surface (regression test for https://github.com/gfx-rs/wgpu/issues/10410).
        config.width = 512;
        config.height = 512;
        surface.configure(&device, &config);

        let current = surface.get_current_texture();
        // Suboptimal frames remain usable for this reconfiguration regression.
        let (wgpu::CurrentSurfaceTexture::Success(frame)
        | wgpu::CurrentSurfaceTexture::Suboptimal(frame)) = current
        else {
            panic!("Unexpected get_current_texture result: {:?}", current);
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::GREEN),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        queue.submit(Some(enc.finish()));
        queue.present(frame);
    }

    /// Check that frames can be acquired and presented after others were dropped.
    fn surface_frames_can_be_dropped(window: Arc<Window>, display_handle: OwnedDisplayHandle) {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(display_handle)),
        );
        let surface = instance.create_surface(window).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("no adapter supports the window surface");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits:
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .unwrap();
        // Windows drivers report surfaces that don't match the window's size as outdated.
        let mut config = surface
            .get_default_config(&adapter, size.width, size.height)
            .unwrap();
        let writable = surface
            .get_capabilities(&adapter)
            .usages
            .contains(wgpu::TextureUsages::COPY_DST);
        if writable {
            config.usage |= wgpu::TextureUsages::COPY_DST;
        }
        surface.configure(&device, &config);

        for index in 0..40 {
            let current = surface.get_current_texture();
            let (wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame)) = current
            else {
                panic!("unexpected get_current_texture result for frame {index}: {current:?}");
            };
            // Frames can be dropped before and after work on them is submitted.
            if index % 4 != 0 {
                let view = frame.texture.create_view(&Default::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations::default(),
                    })],
                    ..Default::default()
                });
                queue.submit([encoder.finish()]);
            }
            if writable && index % 3 == 0 {
                queue.write_texture(
                    frame.texture.as_image_copy(),
                    &[0; 16],
                    wgpu::TexelCopyBufferLayout::default(),
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
            match index % 8 {
                1 => {
                    frame.texture.destroy();
                    drop(frame);
                }
                2 => {
                    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _frame = frame;
                        std::panic::resume_unwind(Box::new(()));
                    }));
                    assert!(unwound.is_err());
                }
                3 | 7 => queue.present(frame),
                _ => drop(frame),
            }
            // Writes to the dropped frame must not run after this destroys the image.
            if index % 5 == 0 {
                surface.configure(&device, &config);
                queue.submit([]);
            }
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

        let errors = wgpu::hal::VALIDATION_CANARY.get_and_reset();
        assert!(errors.is_empty(), "validation errors: {errors:#?}");
    }

    /// Check that threads can acquire and present frames while another configures the surface.
    fn surface_frames_race_configures(window: Arc<Window>, display_handle: OwnedDisplayHandle) {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(display_handle)),
        );
        let surface = instance.create_surface(window).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("no adapter supports the window surface");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits:
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .unwrap();
        // Threads can acquire a frame while another has one, which is a validation error.
        device.on_uncaptured_error(Arc::new(|error| {
            assert!(
                matches!(error, wgpu::Error::Validation { .. }),
                "unexpected error: {error}"
            );
        }));
        // Windows drivers report surfaces that don't match the window's size as outdated.
        let config = surface
            .get_default_config(&adapter, size.width, size.height)
            .unwrap();
        surface.configure(&device, &config);

        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for thread in 0..2 {
                let (surface, queue, done) = (&surface, &queue, &done);
                s.spawn(move || {
                    let mut index = thread;
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        if let wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) =
                            surface.get_current_texture()
                        {
                            if index % 3 == 0 {
                                drop(frame);
                            } else {
                                queue.present(frame);
                            }
                        }
                        index += 1;
                    }
                });
            }
            for _ in 0..60 {
                surface.configure(&device, &config);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            done.store(true, std::sync::atomic::Ordering::Release);
        });

        surface.configure(&device, &config);
        for index in 0..8 {
            let current = surface.get_current_texture();
            let (wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame)) = current
            else {
                panic!("unexpected get_current_texture result for frame {index}: {current:?}");
            };
            queue.present(frame);
        }

        let errors = wgpu::hal::VALIDATION_CANARY.get_and_reset();
        assert!(errors.is_empty(), "validation errors: {errors:#?}");
    }

    pub fn main() {
        let mut args = libtest_mimic::Arguments::from_args();
        // `winit` requires the main thread; this makes libtest-mimic run inline.
        args.test_threads = Some(1);

        let trial = libtest_mimic::Trial::test("surface_configure", || {
            let mut builder = EventLoop::builder();
            #[cfg(target_os = "macos")]
            {
                use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
                // Keep the test process out of the Dock and stop it stealing focus.
                builder.with_activation_policy(ActivationPolicy::Prohibited);
            }

            let mut event_loop = match builder.build() {
                Ok(event_loop) => event_loop,
                Err(e) => panic!("could not create event loop (no display?): {e}"),
            };

            let mut harness = Harness { failure: None };
            event_loop.run_app_on_demand(&mut harness).unwrap();
            match harness.failure {
                Some(failure) => Err(libtest_mimic::Failed::from(failure)),
                None => Ok(()),
            }
        });
        // Similar to logic in [`winit::event_loop::EventLoop::new`][winit], but we do it
        // up front so we can mark the test as ignored if there is no display.
        //
        // [winit]: <https://github.com/rust-windowing/winit/blob/2fd05d48b521846c5ae22c6f0a66e10bc0c91ca6/winit/src/platform_impl/linux/mod.rs#L89>.
        #[cfg(any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd"
        ))]
        let trial = {
            let have_display = ["WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY"]
                .iter()
                .any(|var| std::env::var(var).is_ok_and(|s| !s.is_empty()));
            trial.with_ignored_flag(!have_display)
        };

        libtest_mimic::run(&args, vec![trial]).exit_if_failed();
    }
}
