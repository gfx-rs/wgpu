//! Tests for reading `trace.ron` files with `player::parse_trace`.

#![cfg(not(target_arch = "wasm32"))]

extern crate wgpu_core as wgc;

use wgc::device::trace::{Action, DiskTrace, Trace, FILE_NAME, RECORD_SEPARATOR};

const CREATE_BUFFER: &str = r#"CreateBuffer(
    PointerId(0x10),
    (
        label: Some("dummy"),
        size: 16,
        usage: "MAP_READ | COPY_DST | VERTEX",
        mapped_at_creation: false,
    ),
)"#;
const SUBMIT: &str = "Submit(1, [])";

fn assert_create_then_submit(actions: &[Action<'_, wgc::command::PointerReferences>]) {
    assert_eq!(actions.len(), 2);
    assert!(matches!(actions[0], Action::CreateBuffer(..)));
    assert!(matches!(actions[1], Action::Submit(..)));
}

#[test]
fn actions_end_with_record_separator() {
    let content = format!("{CREATE_BUFFER}\n{RECORD_SEPARATOR}\n{SUBMIT}\n{RECORD_SEPARATOR}\n");
    assert_create_then_submit(&player::parse_trace(&content).unwrap());
}

#[test]
fn incomplete_last_action_is_skipped() {
    // A trace cut short while the last action was being written.
    let partial = &CREATE_BUFFER[..CREATE_BUFFER.len() / 2];
    let content =
        format!("{CREATE_BUFFER}\n{RECORD_SEPARATOR}\n{SUBMIT}\n{RECORD_SEPARATOR}\n{partial}");
    assert_create_then_submit(&player::parse_trace(&content).unwrap());
}

#[test]
fn comments_are_ignored() {
    let content = format!(
        "// Annotation\n{CREATE_BUFFER} // Trailing\n{RECORD_SEPARATOR}\n  // Only a comment\n{RECORD_SEPARATOR}\n{SUBMIT}\n{RECORD_SEPARATOR}\n// End of trace\n"
    );
    assert_create_then_submit(&player::parse_trace(&content).unwrap());
}

#[test]
fn complete_action_that_fails_to_parse_is_an_error() {
    let content = format!(
        "{CREATE_BUFFER}\n{RECORD_SEPARATOR}\nNotAnAction(1)\n{RECORD_SEPARATOR}\n// End of trace\n"
    );
    let error = player::parse_trace(&content).unwrap_err();
    // `NotAnAction` is on line 11, after the 9 lines of `CREATE_BUFFER` and the separator.
    assert!(error.contains(" 11:1-"), "unexpected error: {error}");
}

#[test]
fn old_format_is_an_error() {
    let content = format!("[\n{CREATE_BUFFER},\n{SUBMIT},\n]\n");
    let error = player::parse_trace(&content).unwrap_err();
    assert!(error.contains("old"), "unexpected error: {error}");
}

/// Write `source` with a [`DiskTrace`], and return the file as it was before and
/// after the trace was dropped.
fn write_with_disk_trace(source: &str) -> (String, String) {
    let dir = tempfile::tempdir().unwrap();
    let mut trace = DiskTrace::new(dir.path().to_path_buf()).unwrap();
    for action in player::parse_trace(source).unwrap() {
        trace.add(action);
    }
    // Read the file while the trace is still alive, as if the program had crashed.
    let interrupted = std::fs::read_to_string(dir.path().join(FILE_NAME)).unwrap();
    drop(trace);
    let closed = std::fs::read_to_string(dir.path().join(FILE_NAME)).unwrap();
    (interrupted, closed)
}

#[test]
fn disk_trace_round_trip() {
    let source = format!("{CREATE_BUFFER}\n{RECORD_SEPARATOR}\n{SUBMIT}\n{RECORD_SEPARATOR}\n");
    let (interrupted, closed) = write_with_disk_trace(&source);

    assert_eq!(interrupted.matches(RECORD_SEPARATOR).count(), 2);
    assert!(
        interrupted.lines().count() > 4,
        "actions should be pretty-printed"
    );
    assert_create_then_submit(&player::parse_trace(&interrupted).unwrap());

    assert_eq!(closed.lines().last(), Some("// End of trace"));
    assert_create_then_submit(&player::parse_trace(&closed).unwrap());
}

#[test]
fn record_separator_in_label_is_escaped() {
    let label = format!("before{RECORD_SEPARATOR}after");
    let source = format!(
        "{}\n{RECORD_SEPARATOR}\n",
        CREATE_BUFFER.replace("dummy", &label.escape_debug().to_string())
    );
    let (_, closed) = write_with_disk_trace(&source);

    assert_eq!(closed.matches(RECORD_SEPARATOR).count(), 1);
    let actions = player::parse_trace(&closed).unwrap();
    let [Action::CreateBuffer(_, desc)] = &actions[..] else {
        panic!("expected a single `CreateBuffer`, got {actions:?}");
    };
    assert_eq!(desc.label.as_deref(), Some(label.as_str()));
}
