use wgpu::util::DeviceExt as _;
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([CLEAR_SMALL_RANGES, CLEAR_PAST_512_MIB]);
}

const MIB: u64 = 1 << 20;
const SIZE: u64 = 520 * MIB;

/// Fills `size` bytes of a buffer with 0xff, clears `ranges` of it, and checks
/// that exactly those bytes are zero.
async fn clear_and_check(ctx: &wgpu_test::TestingContext, size: u64, ranges: &[(u64, u64)]) {
    let buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &vec![0xff; size as usize],
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for &(start, len) in ranges {
        encoder.clear_buffer(&buffer, start, Some(len));
    }
    encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, size);
    ctx.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, Result::unwrap);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    for (i, &byte) in data.iter().enumerate() {
        let i = i as u64;
        let cleared = ranges
            .iter()
            .any(|&(start, len)| (start..start + len).contains(&i));
        assert_eq!(byte, if cleared { 0 } else { 0xff }, "byte {i}");
    }
}

/// Clears small ranges, including ones that Qualcomm's `vkCmdFillBuffer` got
/// wrong, and checks that exactly those bytes were zeroed.
#[apply(gpu_test!)]
static CLEAR_SMALL_RANGES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(|ctx| async move {
        clear_and_check(
            &ctx,
            8 * MIB,
            &[(MIB, 4096), (2 * MIB + 8, MIB + 12), (4 * MIB + 4, 12)],
        )
        .await;
        clear_and_check(&ctx, 136 * 1024, &[(4096, 65536)]).await;
    });

/// Clears ranges that end past the first 512 MiB of a buffer, a large one and a
/// small one, and checks that only those ranges were zeroed.
#[apply(gpu_test!)]
static CLEAR_PAST_512_MIB: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().limits(wgpu::Limits {
        max_buffer_size: SIZE,
        ..wgpu::Limits::downlevel_defaults()
    }))
    .run_async(|ctx| async move {
        let ranges = [(501 * MIB + 256, 9 * MIB + 12), (516 * MIB, 4)];
        let window = 64 * 1024;

        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: SIZE,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ones = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &vec![0xff; (20 * MIB) as usize],
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&ones, 0, &buffer, 500 * MIB, 20 * MIB);
        for (start, size) in ranges {
            encoder.clear_buffer(&buffer, start, Some(size));
        }
        let readbacks = ranges.map(|(start, size)| {
            let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 3 * window,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let head = size.min(window);
            encoder.copy_buffer_to_buffer(&buffer, start - window, &readback, 0, window);
            encoder.copy_buffer_to_buffer(&buffer, start, &readback, window, head);
            encoder.copy_buffer_to_buffer(&buffer, start + size, &readback, 2 * window, window);
            readback
        });
        ctx.queue.submit([encoder.finish()]);

        for readback in &readbacks {
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, Result::unwrap);
        }
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        for ((start, size), readback) in ranges.into_iter().zip(&readbacks) {
            let data = readback.slice(..).get_mapped_range().unwrap();
            let head = size.min(window) as usize;
            let window = window as usize;
            let (before, rest) = data.split_at(window);
            let (cleared, after) = rest.split_at(window);
            assert!(before.iter().all(|&b| b == 0xff), "before {start}");
            assert!(cleared[..head].iter().all(|&b| b == 0), "start of {start}");
            assert!(
                after[..window].iter().all(|&b| b == 0xff),
                "after {start}+{size}"
            );
        }
    });
