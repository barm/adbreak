//! Media work for `import` and `suggest`, with avkit's hardware decoding: the copy, and the detector's pictures and sound.

use adbreak::{Config, Detector, Frame};
use adbreak_labels::Span;
use anyhow::{Context, Result};
use std::path::Path;

/// The picture size and rate the detector is tuned for.
const W: usize = 480;
const H: usize = 270;
const FPS: f64 = 10.0;

/// Hands what avkit decodes to the detector.
struct Feed(Detector);

impl fmp4_scan::Sink for Feed {
    fn picture(&mut self, pts: f64, width: usize, height: usize, luma: &[u8]) {
        self.0.push_frame(Frame { pts, width, height, luma });
    }
    fn sound(&mut self, pts: f64, rate: u32, samples: &[f32]) {
        self.0.push_audio(pts, rate, samples);
    }
}

/// Runs the adbreak detector over a recording (a fragmented MP4: HEVC, AAC).
pub fn detect(media: &Path) -> Result<Vec<Span>> {
    let mut feed = Feed(Detector::new(Config::default()));
    fmp4_scan::scan_file(media, W, H, FPS, &mut feed).with_context(|| format!("decoding {}", media.display()))?;
    feed.0.finish();
    Ok(feed.0.breaks().into_iter().map(|b| Span::new(b.start, b.end)).collect())
}

/// Makes the dataset's copy of a recording (a fragmented MP4: HEVC, AAC) in `out`: `height` lines, every picture
/// (break edges are a few pictures long), mono sound; `media.mp4` with `index.m3u8` to seek by. Returns its length.
pub fn shrink(input: &Path, out: &Path, height: u32) -> Result<f64> {
    let settings = fmp4_shrink::Settings { height, ..Default::default() };
    let started = std::time::Instant::now();
    let mut shown = 0.0;
    let s = fmp4_shrink::shrink(input, out, &settings, &mut |secs| {
        if secs - shown >= 1200.0 {
            shown = secs;
            eprintln!("  {:.0} min, {:.0}x real time", secs / 60.0, secs / started.elapsed().as_secs_f64().max(0.001));
        }
    })
    .with_context(|| format!("making the copy of {}", input.display()))?;
    let kbps = s.bytes as f64 * 8.0 / s.duration.max(1.0) / 1000.0;
    eprintln!("  {}x{}, {} MB, {kbps:.0} kbit/s, in {:.0} s", s.width, s.height, s.bytes / 1_000_000, started.elapsed().as_secs_f64());
    Ok(s.duration)
}
