//! On-screen Metal window fixture. Reports real drawable presentation and Metal 4 submissions.
#[cfg(target_os = "macos")]
mod macos {
    use std::sync::Arc;

    use winit::{
        application::ApplicationHandler,
        event::WindowEvent,
        event_loop::{ActiveEventLoop, ControlFlow, EventLoop, OwnedDisplayHandle},
        window::{Window, WindowId},
    };

    struct State {
        instance: wgpu::Instance,
        window: Arc<Window>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        size: winit::dpi::PhysicalSize<u32>,
        surface: wgpu::Surface<'static>,
        surface_format: wgpu::TextureFormat,
        pipeline: wgpu::RenderPipeline,
        render_count: u32,
    }

    impl State {
        async fn new(display: OwnedDisplayHandle, window: Arc<Window>) -> State {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
                Box::new(display),
            ));
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .unwrap();

            // SAFETY: the queue guard is scoped to this synchronous instrumentation call.
            unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .enable_present_feedback();
            let size = window.inner_size();

            let surface = instance.create_surface(window.clone()).unwrap();
            let cap = surface.get_capabilities(&adapter);
            let surface_format = cap.formats[0];
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("window fixture triangle"),
                source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { let p = array<vec2<f32>,3>(vec2(-0.7,-0.6),vec2(0.7,-0.6),vec2(0.0,0.7)); return vec4(p[i],0.0,1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0,0.0,0.0,1.0); }".into()),
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("window fixture pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: std::env::var_os("WGPU_WINDOW_DEPTH").map(|_| {
                    wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }
                }),
                multisample: wgpu::MultisampleState {
                    count: if std::env::var_os("WGPU_WINDOW_MSAA").is_some() {
                        4
                    } else {
                        1
                    },
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format.add_srgb_suffix(),
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });

            let state = State {
                instance,
                window,
                device,
                queue,
                size,
                surface,
                surface_format,
                pipeline,
                render_count: 0,
            };

            // Configure surface for the first time
            state.configure_surface();

            state
        }

        fn get_window(&self) -> &Window {
            &self.window
        }

        fn configure_surface(&self) {
            let surface_config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.surface_format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                // Request compatibility with the sRGB-format texture view we‘re going to create later.
                view_formats: vec![self.surface_format.add_srgb_suffix()],
                alpha_mode: wgpu::CompositeAlphaMode::Auto,
                width: self.size.width,
                height: self.size.height,
                desired_maximum_frame_latency: 2,
                present_mode: wgpu::PresentMode::AutoVsync,
            };
            self.surface.configure(&self.device, &surface_config);
        }

        fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
            self.size = new_size;

            // reconfigure the surface
            self.configure_surface();
        }

        fn submit(&self, command: wgpu::CommandBuffer) {
            if std::env::var_os("WGPU_WINDOW_WORKER_SUBMIT").is_some() {
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| self.queue.submit([command]).unwrap())
                        .join()
                        .unwrap();
                });
            } else {
                self.queue.submit([command]).unwrap();
            }
        }

        fn render(&mut self) {
            // Create texture view.
            // NOTE: We must handle Timeout because the surface may be unavailable
            // (e.g., when the window is occluded on macOS).
            let surface_texture = match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(texture) => texture,
                wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout => {
                    return
                }
                wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                    drop(texture);
                    self.configure_surface();
                    return;
                }
                wgpu::CurrentSurfaceTexture::Outdated => {
                    self.configure_surface();
                    return;
                }
                wgpu::CurrentSurfaceTexture::Validation => {
                    unreachable!("No error scope registered, so validation errors will panic")
                }
                wgpu::CurrentSurfaceTexture::Lost => {
                    self.surface = self.instance.create_surface(self.window.clone()).unwrap();
                    self.configure_surface();
                    return;
                }
            };
            let texture_view = surface_texture
                .texture
                .create_view(&wgpu::TextureViewDescriptor {
                    // Without add_srgb_suffix() the image we will be working with
                    // might not be "gamma correct".
                    format: Some(self.surface_format.add_srgb_suffix()),
                    ..Default::default()
                });

            let multisampled = std::env::var_os("WGPU_WINDOW_MSAA").map(|_| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("window fixture MSAA"),
                    size: wgpu::Extent3d {
                        width: self.size.width,
                        height: self.size.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 4,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.surface_format.add_srgb_suffix(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            });
            let multisampled_view = multisampled
                .as_ref()
                .map(|texture| texture.create_view(&Default::default()));
            let depth = std::env::var_os("WGPU_WINDOW_DEPTH").map(|_| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("window fixture depth"),
                    size: wgpu::Extent3d {
                        width: self.size.width,
                        height: self.size.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: if multisampled.is_some() { 4 } else { 1 },
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            });
            let depth_view = depth
                .as_ref()
                .map(|texture| texture.create_view(&Default::default()));
            let reload_msaa = multisampled_view.is_some()
                && std::env::var_os("WGPU_WINDOW_MSAA_RELOAD").is_some();
            // Renders a GREEN screen
            let mut encoder = self.device.create_command_encoder(&Default::default());
            // Create the renderpass which will clear the screen.
            let mut renderpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: multisampled_view.as_ref().unwrap_or(&texture_view),
                    depth_slice: None,
                    resolve_target: multisampled_view.as_ref().map(|_| &texture_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::GREEN),
                        store: if multisampled_view.is_some() && !reload_msaa {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            renderpass.set_pipeline(&self.pipeline);
            renderpass.draw(0..3, 0..1);

            // End the renderpass.
            drop(renderpass);

            // Submit the command in the queue to execute
            self.submit(encoder.finish());
            // A second submission targets the same drawable and must load the
            // previous contents before a single final presentation signal.
            let mut second = self.device.create_command_encoder(&Default::default());
            {
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view: if reload_msaa {
                        multisampled_view.as_ref().unwrap()
                    } else {
                        &texture_view
                    },
                    depth_slice: None,
                    resolve_target: if reload_msaa {
                        Some(&texture_view)
                    } else {
                        None
                    },
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: if reload_msaa {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })];
                let mut pass = second.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &attachments,
                    ..Default::default()
                });
                if std::env::var_os("WGPU_WINDOW_MIXED_LEGACY").is_some() {
                    pass.set_blend_constant(wgpu::Color::WHITE);
                }
            }
            self.submit(second.finish());
            self.render_count += 1;
            if std::env::var_os("WGPU_WINDOW_DISCARD").is_some()
                && self.render_count.is_multiple_of(10)
            {
                drop(surface_texture);
            } else {
                self.window.pre_present_notify();
                self.queue.present(surface_texture);
            }
        }
    }

    #[derive(Default)]
    struct App {
        state: Option<State>,
        frames: u32,
        frame_limit: u32,
        started: Option<std::time::Instant>,
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            // Create window object
            let window = Arc::new(
                event_loop
                    .create_window(Window::default_attributes())
                    .unwrap(),
            );

            let state = pollster::block_on(State::new(
                event_loop.owned_display_handle(),
                window.clone(),
            ));
            self.state = Some(state);
            self.started = Some(std::time::Instant::now());
            self.frame_limit = std::env::var("WGPU_WINDOW_FRAMES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(180);

            window.request_redraw();
        }

        fn window_event(
            &mut self,
            event_loop: &ActiveEventLoop,
            _id: WindowId,
            event: WindowEvent,
        ) {
            let state = self.state.as_mut().unwrap();
            match event {
                WindowEvent::CloseRequested => {
                    println!("The close button was pressed; stopping");
                    event_loop.exit();
                }
                WindowEvent::RedrawRequested => {
                    state.render();
                    self.frames += 1;
                    if std::env::var_os("WGPU_WINDOW_RECONFIGURE").is_some()
                        && self.frames.is_multiple_of(45)
                    {
                        state.configure_surface();
                    }
                    // SAFETY: this guard is only used for the lifetime of this synchronous read.
                    let queue = unsafe { state.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                    let presented = queue.presented_drawables();
                    let callbacks = queue.present_callbacks();
                    let metal4 = queue.metal4_render_submissions();
                    if self.frames == 10 {
                        println!("WINDOW_PROGRESS callbacks={} presented={} metal4_render_submissions={}", callbacks, presented, metal4);
                    }
                    if (presented > 0 && self.frames >= 3) || self.frames >= self.frame_limit {
                        if std::env::var_os("WGPU_METAL4_REQUIRED").is_some() {
                            assert!(
                                metal4 > 0,
                                "no Metal 4 render submission reached the window"
                            );
                        }
                        println!(
                            "WINDOW_FIXTURE frames={} callbacks={} presented={} metal4_render_submissions={}",
                            self.frames, callbacks, presented, metal4
                        );
                        event_loop.exit();
                    } else {
                        assert!(
                            self.started.unwrap().elapsed() < std::time::Duration::from_secs(15),
                            "window presentation timed out: frames={} callbacks={} presented={} metal4={} visible={:?}",
                            self.frames, callbacks, presented, metal4, state.window.is_visible()
                        );
                        state.get_window().request_redraw();
                    }
                }
                WindowEvent::Resized(size) => {
                    // Reconfigures the size of the surface. We do not re-render
                    // here as this event is always followed up by redraw request.
                    state.resize(size);
                }
                _ => (),
            }
        }
    }

    pub fn run() {
        // wgpu uses `log` for all of our logging, so we initialize a logger with the `env_logger` crate.
        //
        // To change the log level, set the `RUST_LOG` environment variable. See the `env_logger`
        // documentation for more information.
        env_logger::init();

        let event_loop = EventLoop::new().unwrap();

        // When the current loop iteration finishes, immediately begin a new
        // iteration regardless of whether or not new events are available to
        // process. Preferred for applications that want to render as fast as
        // possible, like games.
        event_loop.set_control_flow(ControlFlow::Poll);

        // When the current loop iteration finishes, suspend the thread until
        // another event arrives. Helps keeping CPU utilization low if nothing
        // is happening, which is preferred if the application might be idling in
        // the background.
        // event_loop.set_control_flow(ControlFlow::Wait);

        let mut app = App::default();
        event_loop.run_app(&mut app).unwrap();
    }
}
#[cfg(target_os = "macos")]
fn main() {
    macos::run();
}
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This fixture requires macOS Metal");
}
