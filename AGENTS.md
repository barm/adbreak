# adbreak agent guide

Commercial break detection for TV recordings: a model, the Rust code to run it in a recorder, and the tools and
labelled data to train it. Recorders use the crates as Cargo git dependencies pinned by rev, so a change reaches
them only when their pin moves. adbreak depends on no recorder, at build time or run time: recordings arrive as
import directories.

**This repository is public.** Don't mention private projects, hosts, people's machines or paths in code, docs,
data or commit messages. A recording's source is `"recorder"`.

- `rust/` Cargo workspace (run cargo there):
  - `crates/adbreak-model` the model (`model.json` from `ml/`): per-second `Row`s to probabilities and breaks.
  - `crates/adbreak-py` the Python module `adbreak_rs` (PyO3, built by `uv sync` in `ml/`): the model's table, breaks,
    kinds, caption parsing and text tokens for the training code. Anything a recorder and training must compute
    alike lives in Rust and is called from Python through it; don't add a Python copy.
    Pure Rust. Its test checks it against the Python export (`ADBREAK_MODEL_DIR` with model.json and
    test_vector.json from `uv run adbreak-ml export DIR`): keep them identical; change both sides together.
  - `crates/adbreak-features` the per-second inputs from decoded pictures, sound and captions; Core ML embeddings
    with the `coreml` feature (avkit's `apple-coreml`). Training and recorders both use it.
  - `crates/adbreak-captions` WebVTT, `at_seconds` (the model's caption inputs) and caption hints.
  - `crates/adbreak` black, silence, edges and the first logo-based detector. Pure Rust, no dependencies,
    `#![forbid(unsafe_code)]`; keep it that way.
  - `crates/adbreak-labels` dataset format and `score`; `crates/adbreak-cli` the `adbreak` command (`import`,
    `suggest`, `features`, `label`, `eval`); macOS, decoding through barm/avkit (pinned by rev). No ffmpeg.
    Install with `scripts/install.sh`, not a bare `cargo install`: it signs the binary with a development
    identity and a fixed identifier (`ADBREAK_SIGN_ID`), so macOS privacy grants (Network Volumes for a media store
    on a network share) survive reinstalls. Ad-hoc signed, reads from the share hang rather than fail.
  - New self-contained functionality gets its own crate.
- `ml/` Python (uv): `evaluate` and `export` (the shipped model, on the Rust-computed `rust-v1` features, and `full-v1` from the full-resolution recording where ingest had it). See `ml/README.md`.
- `web/` the Adbreak app: Recordings (labelling; each recording's scores; by channel), Models (the installed model's
  headline scores against the one it replaced, every version with Reinstall, the learning curve) and Runs (start a
  run of `adbreak-ml` in `ml/` through uv, follow it, and every past run: `adbreak label --ml`, `--model`;
  `src/model.rs` in the CLI). `web/src/model.ts` holds the shared data and `useModel`. React + Vite on the Astryx design system (follow `web/AGENTS.md`). Optional and
  decoupled from Rust: `adbreak label` serves its build from `web/dist` at run time (`--web`), and says how to build
  it when there is none. `src/editor/engine.ts` is the editing engine (canvas timeline, keys, undo, saving), ported
  from the plain-JS page; its `rows()` lists the timeline's tracks (labels over what the model finds of the same, from
  the `model` source and `/api/recordings/<id>/found`), and a new kind of label needs its track there; the React components around it are Astryx. Before committing web changes:
  `cd web && npm run typecheck && npm run build` (Node comes from `flake.nix`: run `nix develop` first).
- A fixed **held-out set** (`adbreak holdout add/remove`, table `holdout`) is never trained on, the installed model included; every model is scored on it (`evaluate` trains once on the rest; `adbreak eval` and the app score only it). Without one, scoring falls back to leave-one-recording-out. The headline score is `model-cv`: `evaluate` also scores every labelled recording, held out or not, by 5-fold cross-validation by recording, and `model-new-network` by leave-one-network-out; `adbreak eval` and the app score those two over every labelled recording (rows from an older `evaluate` run than the recording's `model` source are left out).
- The dataset is a SQLite database (`crates/adbreak-db`; `ADBREAK_DB`, default
  `~/Library/Application Support/adbreak/adbreak.db`): recordings, labels (with every save in `label_history`) and
  sources, shared by the app and `ml/` (WAL, so both can write). Don't commit day-to-day changes: `dataset/` is a
  snapshot (`adbreak dataset export` / `import`), committed when a versioned or public copy is wanted. New recordings: `adbreak ingest <dir>` (import, suggest, features, the model's draft), which `adbreak label` also runs on each import directory dropped into its inbox (`--inbox`). Backups: `adbreak dataset backup` (local, dated) and `scripts/backup.sh` (nightly; also pushes a snapshot to the `dataset-snapshots` branch). Never rewrite that branch's history. Label kinds
  and how to place them: `docs/labels.md`; keep it, `adbreak-labels`' `Kind`, `ml/adbreak_ml/data.py` and
  `web/src/editor/engine.ts` (KINDS, OPTIONAL_KINDS) in step; optional kinds (bumper, credits) are learned only from recordings listing them in `labelled_kinds`. Intermissions are a layer of their own (`Labels.intermissions`; absent: nobody has looked, empty: not a game); they are found as the long gaps in live play (`adbreak-model`'s `intermission`, the model's `play`). So are a game's lead-ins (`Labels.lead_ins`: from the end of the last play before a break to the break), learned as part of what is around a break. `Labels.show_start` is where the show begins (0: already on when the recording started) and `Labels.show_end` where it gives way to something else (the recording's own end: still on when it stopped); nothing learns them yet. What is around a break besides the show (`Model::around`, `adbreak-model`'s `around`, `ml/adbreak_ml/around.py`) is found shot by shot, from the breaks and the other outputs: retraining those means exporting it again too. Labels versions and the fingerprint are FNV-1a 64 over the stored labels
  JSON (`adbreak_db`, `ml/adbreak_ml/data.py`): keep both sides the same. The copy
  (`media.mp4`, `index.m3u8`), captions and features live in the media store (`ADBREAK_MEDIA`, default
  `~/Movies/adbreak`) and are never committed: broadcasts can't be redistributed.
- Before committing (in `rust/`): `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`.
- Land changes through squash-merged PRs. GitHub Actions checks the formatting and the labelling page. Clippy and the
  tests need a Mac: `scripts/check.sh` runs them before every push (once per clone: `git config core.hooksPath .githooks`).
  Say in the PR that they passed.
