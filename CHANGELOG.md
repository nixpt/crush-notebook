# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- On Unix, a cell's `io.read` / `io.read_line` no longer reads the kernel's MCP
  request stream: they see end of input (`""` and `null`), and a delegation
  command gets an empty stdin too (#5).

## [0.4.1] - 2026-12-26

- feat: crush-notebook 0.4.0 on crush-ast 0.15.0
- Merge pull request #2 from nixpt/agent/vega/crush-0.9
- feat: crush-notebook 0.3.0 on crush-ast 0.9.0


### Security

- `serde_json` 1.0.150 -> 1.0.157 in `Cargo.lock` (fixes RUSTSEC-2026-0649,
  -0650 and -0659). Version 0.4.2.

## [0.4.0] - 2026-12-24

### Changed

- Built on crush-ast **0.15.0** (crates.io), up from 0.9.0. No kernel source changes
  were needed. Cells get the language as of 0.15.0; differences a notebook can hit:
  - A capability that fails, such as `caison.parse` on malformed text, now ends the
    cell. `try`/`catch` no longer catches it.
  - `arr_get(a, i)` counts a negative index from the end, and an out-of-range index is
    an error instead of `null`.
  - `Array`, `List`, `Set` and `Map` can be written as type annotations.
  - See the [crush-ast changelog](https://github.com/nixpt/crush-ast/blob/main/CHANGELOG.md)
    for the rest.

## [0.3.0] - 2026-10-31

### Changed

- Built on crush-ast **0.9.0** (crates.io), up from 0.8.0, so cells get the 0.9.0 language:
  string and list slices (`s[a:b]`, `s[::step]`), hex and binary integer literals
  (`0xff`, `0b101`), `@bash` blocks that read the Crush variables they name, and the
  0.9.0 diagnostics. Every chapter notebook of the Crush language guide (32 notebooks,
  134 cells) runs clean in this kernel.

## [0.2.0] - 2026-10-30

### Changed
- Built on crush-ast 0.8.0 (crates.io), up from 0.3.9: cells get the language
  as it is today (closures, struct methods, green tasks, declared polyglot
  outputs, …).
- A cell that can reach a capability its run does not grant is refused before
  any of it runs, as `crush run` does, with the flag that would grant it
  (`--fs: fs.read`). Before, it ran until the call and then failed with
  `unknown capability`.
- Struct instances cross cell boundaries as instances of their struct, not
  as maps of their fields.
- `cson.parse` is `caison.parse` (crush-ast renamed CSON to CAISON).

### Fixed
- Cells get the standard library (`str.*`, `math.*`, `conv.*`, `json.*`, …)
  that `crush run` registers with no flags. 0.1.1 had only the VM built-ins.
- A polyglot block whose outputs can't be bound is a compile error in the
  cell, instead of being ignored.

## [0.1.1] - 2026-10-07

### Fixed
- Crush cells can print. 0.1.0 assembled cells without declaring any
  capability, so every `print` failed with `capability not declared in
  manifest: io.print`.
- Crush cells compile and lower through crush-ast's own pipeline
  (`crush-frontend`, then `crush-lang-sdk`'s lowering, as `crush run` does)
  instead of the kernel's own CASM-to-assembly translation, which rejected
  `true`/`false`, `try`/`catch`, structs and other constructs.
- With `--features jit`, standalone `fn main` cells that print run on CVM1
  instead of the JIT, which printed nothing.

### Added
- Functions and structs declared in one cell can be used in later cells.
- Cells run with the capabilities `crush run` grants by default (`print`, the
  `str.*`/`conv.*` built-ins, `cson.parse`) and nothing else. The README
  documents the grant.

### Changed
- Cells are parsed as scripts, so a cell can mix top-level `fn`/`struct`
  declarations with statements.
- The kernel depends on `crush-lang-sdk` (without default features).
- A standalone `fn main` cell can now call functions defined in earlier cells.

## [0.1.0] - 2026-10-07

First public release.

### Added
- `crush-notebook-core`: the `.crush-nb` document model (cells, kinds, states,
  outputs, execution stats, `@wip`/`@temporary`/`@decision` annotations) and
  its JSON Schema (`schemas/notebook.schema.json`).
- `crush-notebook-kernel`: an MCP server over stdio with 12 tools to open,
  evaluate, edit, save and reload notebooks, plus agent coordination
  (`@wip` claims, checklists, releases, delegation cells).
- Crush, Sona-tagged and Nepali-tagged cells compile with `crush-frontend` and
  run on CVM1. Variables persist across cells.
- Optional Cranelift JIT tier for standalone `fn main` cells (`--features jit`).
- Shared notebooks: atomic saves under a cross-process `.lock` sidecar, and
  reloading when the file changes on disk.
- `crush-notebook-render`: a self-contained HTML page for a notebook, as a
  library function and a CLI.

### Known limitations
- Python and JavaScript cells are not executed; they finish with an error that
  says so.
- AI query and AI-generated cells are stored and rendered, not executed.
- The rendered page's toolbar has no backend yet: there is no browser gateway.
- The default build fetches ONNX Runtime binaries at build time (through
  `crush-vm`'s `native-plugins` feature).

[0.2.0]: https://github.com/nixpt/crush-notebook/releases/tag/v0.2.0
[0.1.1]: https://github.com/nixpt/crush-notebook/releases/tag/v0.1.1
[0.1.0]: https://github.com/nixpt/crush-notebook/releases/tag/v0.1.0
