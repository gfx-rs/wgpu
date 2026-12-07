use std::io;

use anyhow::bail;
use pico_args::Arguments;
use xshell::Shell;

mod fragments;

pub(crate) fn print_help() {
    use fragments::{AREAS, CATEGORIES};

    println!(
        "\
Usage: cargo xtask changelog <COMMAND>

Commands:
  new [--category <category>] [--area <area>] [--slug <slug>] [--entry <entry>]
    Create changelog.d/<slug>.md. Prompt for missing arguments.
    Omit --area for the major category. For major, <entry> is the heading.

    Categories: {CATEGORIES}
    Areas: {AREAS}

  edit <slug>
    Open the fragment in $VISUAL or $EDITOR, then validate it.

  preview <slug> [--slugs]
  preview [--slugs] [--trunk <ref>]
    Validate and print one fragment, or all fragments as the Unreleased section.
    Use `gh` to find PRs and authors. Fragments that are not on `trunk` and do not
    set `pr` show placeholders.
    Sort entries by trunk history. Fragments that are not on `trunk` come last.
    --slugs  Print the slug after each entry.

  check [<base-ref>] [--allow-released-changes]
    Validate the fragments and CHANGELOG.md. Fail if the Unreleased section of
    CHANGELOG.md has entries. Fail if CHANGELOG.md changed since the
    merge base with <base-ref> (default: `trunk`), unless --allow-released-changes is set.

  release <vX.Y.Z> [--trunk <ref>]
    Add a vX.Y.Z section with today's date to CHANGELOG.md and delete the fragments.
    Commit all fragments first. A fragment that is not on `trunk` must set `pr`.
    Use `gh` to find PRs and authors.

Arguments:
  <slug>         A slug, or the path changelog.d/<slug>.md.
  --trunk <ref>  The ref for trunk history (default: `trunk`).

Options:
  -h, --help     Print help"
    );
}

pub(crate) fn run(shell: Shell, mut args: Arguments) -> anyhow::Result<()> {
    match args.subcommand()?.as_deref() {
        Some("check") => fragments::check(&shell, args),
        Some("edit") => fragments::edit(&shell, args),
        Some("new") => fragments::new(&shell, args, io::stdin().lock(), io::stderr().lock()),
        Some("preview") => fragments::preview(&shell, args),
        Some("release") => fragments::release(&shell, args),
        None if args.finish().is_empty() => {
            print_help();
            Ok(())
        }
        _ => bail!("expected a changelog command; see `cargo xtask changelog --help`"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OddCharacter {
    line: u64,
    column: u64,
    character: char,
}

impl std::fmt::Display for OddCharacter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "- line {}, column {}: {}",
            self.line,
            self.column,
            self.character.escape_unicode(),
        )
    }
}

fn find_odd_characters(changelog_contents: &str) -> Vec<OddCharacter> {
    let mut odd_characters = vec![];

    let mut line = 1;
    let mut column = 1;
    for character in changelog_contents.chars() {
        if is_odd_character(character) {
            odd_characters.push(OddCharacter {
                line,
                column,
                character,
            });
        }

        if character == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }

    odd_characters
}

fn is_odd_character(character: char) -> bool {
    match character {
        ' ' | '\t' | '\n' | '\r' => false,
        _ => {
            character.is_control()
                || character.is_whitespace()
                || matches!(
                    character,
                    '\u{00AD}' // soft hyphen
                        | '\u{200B}'..='\u{200F}' // zero-width characters and directional marks
                        | '\u{2028}'..='\u{202E}' // separators and bidi overrides
                        | '\u{2060}'..='\u{2064}' // invisible operators and joins
                        | '\u{FEFF}' // zero-width no-break space / byte order mark
                )
        }
    }
}

#[cfg(test)]
mod test_find_odd_characters {
    use super::{find_odd_characters, is_odd_character, OddCharacter};

    #[test]
    fn accepts_regular_text() {
        assert_eq!(
            find_odd_characters(
                "# Changelog\n\n- Em dashes—curly quotes'… accents é and emoji 🎉 are fine.\n"
            ),
            []
        );
    }

    #[test]
    fn accepts_ordinary_whitespace() {
        for character in [' ', '\t', '\n', '\r'] {
            assert!(!is_odd_character(character));
        }
    }

    #[test]
    fn rejects_invisible_characters() {
        for character in [
            '\u{00A0}', '\u{00AD}', '\u{200B}', '\u{200E}', '\u{202A}', '\u{2060}', '\u{FEFF}',
            '\u{0000}',
        ] {
            assert!(is_odd_character(character));
        }
    }

    #[test]
    fn reports_line_and_column() {
        assert_eq!(
            find_odd_characters("first line\nse\u{00A0}cond line"),
            [OddCharacter {
                line: 2,
                column: 3,
                character: '\u{00A0}',
            }],
        );
    }
}
