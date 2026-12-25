//! What there is around a commercial break that isn't the show: the network's bumper, a sponsor card, a look at the
//! stadium. After a break it goes on until the show is back; before one, it starts where the show stops.
//!
//! Such a stretch has no look of its own that a single second could be told by, and it ends in a cut, a dissolve or a
//! wipe. So the time around each break is split into shots where one second's picture differs from the next, each shot
//! is scored for being filler rather than show (its picture, the other outputs' scores, how much it looks like what
//! surrounds the recording's other breaks and like the rest of the show, and the shots either side of it), and then the
//! one moment is chosen that best divides filler from show ([`choose`]).
//!
//! Training computes the shots, their columns and the choice with these functions (through adbreak-py).

use crate::{Columns, window_mean};
use serde::Deserialize;

/// Two seconds' pictures further apart than this (1 - cosine) are different shots.
const CHANGE: f64 = 0.2;
/// How far from a break to look, seconds. Never past the next break.
pub const REACH: f64 = 90.0;
/// A shot this close to a break's edge, or closer, is what the recording's breaks have around them; one further away
/// than `FAR` is usually the show again.
const NEAR: f64 = 25.0;
const FAR: f64 = 60.0;
/// The rest of the show: every `EVERY`th second at least `AWAY` seconds from any break (every second, in a recording
/// with less than `ENOUGH` such seconds), and not within `SELF` seconds of the shot compared with it.
const EVERY: usize = 4;
const AWAY: usize = 60;
const ENOUGH: usize = 600;
const SELF: f64 = 30.0;
/// The shot's likeness to the rest of the show: the best, the 3rd best, ....
const RANKS: [usize; 6] = [0, 2, 7, 25, 75, 250];

/// What the model says about each second.
#[derive(Clone, Debug, Default)]
pub struct Scores {
    pub ad: Vec<f64>,
    pub bumper: Vec<f64>,
    pub ad_read: Vec<f64>,
    /// Live play, from the picture alone (not averaged).
    pub play: Vec<f64>,
}

/// One shot near a break.
#[derive(Clone, Debug)]
pub struct Shot {
    pub start: f64,
    pub end: f64,
    /// The mean of its pictures' embeddings (each of length 1).
    pub embedding: Vec<f32>,
    /// Its own columns ([`COLUMNS`]).
    pub row: Vec<f64>,
}

/// One side of a break: its shots, from the break outwards.
#[derive(Clone, Debug)]
pub struct Side {
    /// Which break, and whether this is what follows it (else what comes before it).
    pub index: usize,
    pub after: bool,
    /// The break's edge on this side.
    pub edge: f64,
    pub shots: Vec<Shot>,
}

/// A shot's own columns, in order. [`rows`] adds the picture score, and the same of the shots either side.
pub const COLUMNS: [&str; 41] = [
    "ad",
    "ad_max",
    "ad_min",
    "bumper",
    "bumper_max",
    "bumper_min",
    "ad_read",
    "ad_read_max",
    "ad_read_min",
    "play",
    "play_max",
    "play_min",
    "play_next",
    "play_share",
    "length",
    "number",
    "from_break",
    "to_break",
    "has_captions",
    "visible",
    "roll_up",
    "new_cue",
    "black",
    "silent",
    "at_edge",
    "since_start",
    "until_end",
    "change_in",
    "change_out",
    "change",
    "near",
    "near3",
    "far",
    "far3",
    "near_far",
    "show1",
    "show3",
    "show8",
    "show26",
    "show76",
    "show251",
];

/// Every column the trees read, in order: what the model file must list.
pub fn column_names() -> Vec<String> {
    let own = || COLUMNS.iter().copied().chain(["picture"]);
    own().map(String::from).chain(own().map(|c| format!("prev_{c}"))).chain(own().map(|c| format!("next_{c}"))).chain(["after".into()]).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    // Eight sums side by side, which the compiler turns into vector instructions; f32 is precise enough for a likeness.
    let (a8, ar) = a.as_chunks::<8>();
    let (b8, br) = b.as_chunks::<8>();
    let mut s = [0f32; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    f64::from(s.iter().sum::<f32>() + ar.iter().zip(br).map(|(x, y)| x * y).sum::<f32>())
}

fn unit(v: &[f32]) -> Vec<f32> {
    let len = dot(v, v).sqrt();
    if len > 0.0 { v.iter().map(|x| (f64::from(*x) / len) as f32).collect() } else { v.to_vec() }
}

/// The recording as the shots are cut from it.
struct Seconds {
    /// Each second's picture, length 1; the last one's again for a second without one.
    x: Vec<Vec<f32>>,
    /// How different each second's picture is from the one before.
    change: Vec<f64>,
    /// Where shots start: between two seconds that differ, and at the black-and-silent edges.
    cuts: Vec<f64>,
}

impl Seconds {
    fn new<'a>(pictures: impl Iterator<Item = &'a [f32]>, edges: &[f64]) -> Self {
        let mut x: Vec<Vec<f32>> = vec![];
        for p in pictures {
            let v = if p.is_empty() || p[0].is_nan() { x.last().cloned().unwrap_or_default() } else { unit(p) };
            x.push(v);
        }
        let change: Vec<f64> = (0..x.len()).map(|t| if t == 0 || x[t].len() != x[t - 1].len() { 0.0 } else { 1.0 - dot(&x[t], &x[t - 1]) }).collect();
        // An edge is exact; a change is between two pictures a second apart.
        let mut cuts: Vec<f64> =
            (1..x.len()).filter(|&t| change[t] > CHANGE).map(|t| t as f64 - 0.5).filter(|c| edges.iter().all(|e| (e - c).abs() > 1.0)).collect();
        cuts.extend(edges);
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        Seconds { x, change, cuts }
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
fn most(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}
fn least(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

/// The shots on both sides of every break, with their columns. `pictures` are the seconds' embeddings (empty, or
/// starting with NaN: none that second), `c`, `edges` and `s` the recording's other inputs and scores, all as long.
pub fn sides<'a>(pictures: impl Iterator<Item = &'a [f32]>, c: &Columns, edges: &[f64], s: &Scores, breaks: &[(f64, f64)]) -> Vec<Side> {
    let r = Seconds::new(pictures, edges);
    let n = r.x.len();
    if n == 0 || [&c.has_captions, &c.visible, &c.roll_up, &c.new_cue, &c.black, &c.silent, &s.ad, &s.bumper, &s.ad_read, &s.play].iter().any(|v| v.len() != n)
    {
        return vec![];
    }
    let play = window_mean(&s.play, 2);
    let play_share = s.play.iter().filter(|&&p| p > 0.5).count() as f64 / n as f64;
    let end = n as f64;
    let mut out = vec![];
    for (index, &(a, z)) in breaks.iter().enumerate() {
        let next = breaks.get(index + 1).map_or(end, |b| b.0);
        let previous = if index == 0 { 0.0 } else { breaks[index - 1].1 };
        for (after, edge, lo, hi) in [(true, z, z, next.min(z + REACH).min(end)), (false, a, previous.max(a - REACH).max(0.0), a)] {
            // Too little there to judge by, or to skip.
            if hi - lo <= 1.0 || (after && edge > end - 8.0) || (!after && edge < 8.0) {
                continue;
            }
            let mut at = vec![lo];
            // A change this close to an end is that end: a break's edge is often to the second.
            at.extend(r.cuts.iter().copied().filter(|&t| t > lo + 0.9 && t < hi - 0.9));
            at.push(hi);
            let mut spans: Vec<(f64, f64)> = at.windows(2).map(|w| (w[0], w[1])).collect();
            if !after {
                spans.reverse();
            }
            let shots = spans
                .into_iter()
                .enumerate()
                .map(|(number, (start, stop))| {
                    let s0 = ((start + 0.5) as usize).min(n - 1);
                    let s1 = ((stop + 0.5) as usize).max(s0 + 1).min(n);
                    let mut embedding = vec![0f32; r.x[s0].len()];
                    for x in &r.x[s0..s1] {
                        for (e, v) in embedding.iter_mut().zip(x) {
                            *e += v / (s1 - s0) as f32;
                        }
                    }
                    let mut row = Vec::with_capacity(COLUMNS.len());
                    for v in [&s.ad, &s.bumper, &s.ad_read, &play] {
                        row.extend([mean(&v[s0..s1]), most(&v[s0..s1]), least(&v[s0..s1])]);
                    }
                    let (near, far) = if after { (start, stop) } else { (stop, start) };
                    row.extend([mean(&play[s1 - 1..(s1 + 8).min(n)]), play_share]);
                    row.extend([stop - start, number as f64, (near - edge).abs(), (far - edge).abs()]);
                    row.extend([&c.has_captions, &c.visible, &c.roll_up, &c.new_cue].map(|v| mean(&v[s0..s1])));
                    row.extend([most(&c.black[s0..s1]), most(&c.silent[s0..s1])]);
                    row.push(f64::from(u8::from(edges.iter().any(|e| (e - near).abs() < 1.5))));
                    row.extend([start.min(600.0), (end - stop).min(600.0)]);
                    row.extend([r.change[s0], r.change[s1.min(n - 1)], mean(&r.change[s0..s1])]);
                    Shot { start, end: stop, embedding, row }
                })
                .collect();
            out.push(Side { index, after, edge, shots });
        }
    }
    likeness(&mut out, &r, breaks);
    out
}

/// Adds the columns that compare each shot with the shots around the recording's other breaks (on the same side), and
/// with the rest of the show.
fn likeness(sides: &mut [Side], r: &Seconds, breaks: &[(f64, f64)]) {
    let n = r.x.len();
    let mut away = vec![true; n];
    for &(a, z) in breaks {
        let (lo, hi) = ((a.max(0.0) as usize).saturating_sub(AWAY), (z.max(0.0) as usize + AWAY + 1).min(n));
        away[lo.min(hi)..hi].fill(false);
    }
    let mut show: Vec<usize> = (0..n).filter(|&t| away[t]).collect();
    if show.len() <= ENOUGH {
        show = (0..n).collect();
    }
    let show: Vec<usize> = show.into_iter().step_by(EVERY).collect();
    // Every shot: its side, how far from its break it starts, its picture.
    let all: Vec<(usize, bool, f64, Vec<f32>)> = sides
        .iter()
        .enumerate()
        .flat_map(|(i, s)| s.shots.iter().map(move |q| (i, s.after, ((if s.after { q.start } else { q.end }) - s.edge).abs(), q.embedding.clone())))
        .collect();
    let ranked = |mut v: Vec<f64>| {
        v.sort_by(|a, b| b.total_cmp(a));
        v
    };
    for (i, side) in sides.iter_mut().enumerate() {
        for shot in &mut side.shots {
            let me = unit(&shot.embedding);
            let mut compare = |pick: &dyn Fn(f64) -> bool| {
                let v = ranked(all.iter().filter(|(j, after, d, _)| *j != i && *after == side.after && pick(*d)).map(|(.., x)| dot(x, &me)).collect());
                let (one, three) = if v.is_empty() { (0.0, 0.0) } else { (v[0], mean(&v[..v.len().min(3)])) };
                shot.row.extend([one, three]);
                one
            };
            let near = compare(&|d| d < NEAR);
            let far = compare(&|d| d > FAR);
            shot.row.push(near - far);
            let (from, to) = (shot.start - SELF, shot.end + SELF);
            let v = ranked(show.iter().filter(|&&t| (t as f64) < from || (t as f64) > to).map(|&t| dot(&r.x[t], &me)).collect());
            shot.row.extend(RANKS.map(|k| if v.is_empty() { 0.0 } else { v[k.min(v.len() - 1)] }));
        }
    }
}

/// The trees' table for one side: each shot's columns and its `picture` score, the same of the shot nearer the break
/// (in time order: the one before it on the way out) and the one after, and which side. NaN where there is no such shot.
pub fn rows(side: &Side, picture: &[f64]) -> Vec<Vec<f64>> {
    let own: Vec<Vec<f64>> = side.shots.iter().zip(picture).map(|(s, p)| s.row.iter().copied().chain([*p]).collect()).collect();
    let none = vec![f64::NAN; COLUMNS.len() + 1];
    (0..own.len())
        .map(|i| {
            let before = if i > 0 { &own[i - 1] } else { &none };
            let next = own.get(i + 1).unwrap_or(&none);
            // As in the breaks' table: f32, so a last bit doesn't send a value to the other side of a threshold.
            own[i].iter().chain(before).chain(next).copied().chain([f64::from(u8::from(side.after))]).map(|v| f64::from(v as f32)).collect()
        })
        .collect()
}

/// How the shots' scores are read. In the model file, set by the training code.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Post {
    /// How many seconds of filler watched are worth one second of show skipped.
    pub lose: f64,
    /// How far a run of scores is believed: under 1, since neighbouring shots say the same thing twice.
    pub trust: f64,
    /// Shorter than this isn't worth offering, seconds.
    pub min_len: f64,
}

/// Where the show is back (or, before a break, where it stopped), from each shot's probability of being filler: a moment
/// between two shots, or the break's own edge for nowhere else. Each moment is as likely as its division of the shots into
/// filler and show; the one chosen has the most filler skipped, less `lose` times the show skipped, on average.
pub fn choose(edge: f64, after: bool, spans: &[(f64, f64)], filler: &[f64], post: &Post) -> f64 {
    let at: Vec<f64> = [edge].into_iter().chain(spans.iter().map(|s| if after { s.1 } else { s.0 })).collect();
    let mut odds = vec![0.0];
    for (s, p) in spans.iter().zip(filler) {
        let p = p.clamp(0.02, 0.98);
        odds.push(odds[odds.len() - 1] + post.trust * (p / (1.0 - p)).ln() * (s.1 - s.0).min(4.0).sqrt());
    }
    let top = most(&odds);
    let likely: Vec<f64> = odds.iter().map(|o| (o - top).exp()).collect();
    let away = |t: f64| (t - edge).abs();
    let worth = |t: f64| likely.iter().zip(&at).map(|(q, &back)| q * (away(t).min(away(back)) - post.lose * (away(t) - away(back)).max(0.0))).sum::<f64>();
    let mut best = (f64::NEG_INFINITY, edge);
    for &t in at.iter().take(odds.len()) {
        let w = worth(t);
        if w > best.0 {
            best = (w, t);
        }
    }
    // Filler as far as was looked: the show wasn't found, and [`REACH`] is no moment of its own.
    let found = away(best.1) < REACH - 0.5;
    if found && away(best.1) >= post.min_len { best.1 } else { edge }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POST: Post = Post { lose: 4.0, trust: 0.6, min_len: 4.0 };

    /// A recording of `n` seconds showing picture `f(t)`, one of four that look nothing alike.
    fn pictures(n: usize, f: impl Fn(usize) -> usize) -> Vec<Vec<f32>> {
        (0..n).map(|t| (0..4).map(|i| if i == f(t) { 2.0 } else { 0.0 }).collect()).collect()
    }

    fn quiet(n: usize) -> (Columns, Scores) {
        let zero = vec![0.0; n];
        let c = Columns {
            has_captions: zero.clone(),
            visible: zero.clone(),
            roll_up: zero.clone(),
            new_cue: zero.clone(),
            black: zero.clone(),
            silent: zero.clone(),
        };
        (c, Scores { ad: zero.clone(), bumper: zero.clone(), ad_read: zero.clone(), play: zero })
    }

    fn col(s: &Shot, name: &str) -> f64 {
        s.row[COLUMNS.iter().position(|c| *c == name).unwrap()]
    }

    #[test]
    fn shots_go_outwards_from_each_break_and_stop_at_the_next() {
        // Show (0), a sting (2) before the break and after it, commercials (1).
        let kind = |t: usize| match t % 1000 {
            295..300 | 420..430 => 2,
            300..420 => 1,
            _ => 0,
        };
        let x = pictures(2000, kind);
        let (c, s) = quiet(2000);
        let breaks = [(300.0, 420.0), (460.0, 500.0), (1300.0, 1420.0)];
        let got = sides(x.iter().map(Vec::as_slice), &c, &[420.2], &s, &breaks);
        let spans = |i: usize| got[i].shots.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>();
        assert_eq!(got.iter().map(|s| (s.index, s.after)).collect::<Vec<_>>(), [(0, true), (0, false), (1, true), (1, false), (2, true), (2, false)]);
        assert_eq!(spans(0), [(420.0, 429.5), (429.5, 460.0)], "up to the next break");
        assert_eq!(spans(1), [(294.5, 300.0), (210.0, 294.5)], "from the break back");
        assert_eq!(spans(3), [(429.5, 460.0), (420.0, 429.5)]);
        assert_eq!(spans(4), [(1420.0, 1429.5), (1429.5, 1510.0)], "90 s at most");
        assert!(got.iter().flat_map(|s| &s.shots).all(|s| s.row.len() == COLUMNS.len()));
        // The sting is what follows another break too, and not what the show looks like.
        let (sting, show) = (&got[0].shots[0], &got[0].shots[1]);
        assert!(col(sting, "near") > 0.99 && col(sting, "show1") < 0.01, "{:?}", sting.row);
        assert!(col(show, "show251") > 0.99, "{:?}", show.row);
        assert_eq!((col(show, "from_break"), col(show, "number")), (9.5, 1.0));
    }

    #[test]
    fn a_second_without_a_picture_is_the_last_one_again() {
        let mut x = pictures(200, |_| 0);
        x[130] = vec![];
        x[131] = vec![f32::NAN; 4];
        let (c, s) = quiet(200);
        let got = sides(x.iter().map(Vec::as_slice), &c, &[], &s, &[(60.0, 120.0)]);
        assert_eq!(got[0].shots.len(), 1);
    }

    #[test]
    fn nothing_from_inputs_of_different_lengths_or_none() {
        let (c, s) = quiet(10);
        assert!(sides(pictures(9, |_| 0).iter().map(Vec::as_slice), &c, &[], &s, &[(2.0, 5.0)]).is_empty());
        assert!(sides(std::iter::empty(), &Columns::default(), &[], &Scores::default(), &[(2.0, 5.0)]).is_empty());
    }

    #[test]
    fn the_table_has_the_shots_either_side() {
        let x = pictures(400, |t| usize::from(t >= 130) + usize::from(t >= 140));
        let (c, s) = quiet(400);
        let got = sides(x.iter().map(Vec::as_slice), &c, &[], &s, &[(60.0, 120.0)]);
        let t = rows(&got[0], &[0.5, 0.25, 0.75]);
        let w = COLUMNS.len() + 1;
        assert_eq!((t.len(), t[0].len()), (3, column_names().len()));
        assert_eq!((t[1][w - 1], t[1][2 * w - 1], t[1][3 * w - 1], t[1][3 * w]), (0.25, 0.5, 0.75, 1.0));
        assert!(t[0][w..2 * w].iter().all(|v| v.is_nan()) && t[2][2 * w..3 * w].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn chooses_the_moment_that_divides_filler_from_show() {
        let spans = [(100.0, 104.0), (104.0, 110.0), (110.0, 150.0), (150.0, 190.0)];
        assert_eq!(choose(100.0, true, &spans, &[0.95, 0.95, 0.05, 0.05], &POST), 110.0);
        assert_eq!(choose(100.0, true, &spans, &[0.05, 0.05, 0.05, 0.05], &POST), 100.0, "straight back to the show");
        assert_eq!(choose(100.0, true, &spans, &[0.4, 0.5, 0.5, 0.4], &POST), 100.0, "not sure enough to skip");
        // One doubtful shot between two sure ones doesn't end it.
        assert_eq!(choose(100.0, true, &spans, &[0.95, 0.4, 0.97, 0.02], &POST), 150.0);
        // Before a break, going back.
        assert_eq!(choose(200.0, false, &[(194.0, 200.0), (150.0, 194.0)], &[0.95, 0.03], &POST), 194.0);
        assert_eq!(choose(200.0, false, &[(197.0, 200.0), (150.0, 197.0)], &[0.98, 0.02], &POST), 200.0, "too short to offer");
        assert_eq!(choose(200.0, true, &[], &[], &POST), 200.0);
        // As far as was looked, all of it like filler: where the show is back wasn't found.
        assert_eq!(choose(100.0, true, &spans, &[0.95; 4], &POST), 100.0);
        assert_eq!(choose(100.0, true, &spans[..3], &[0.95; 3], &POST), 150.0, "up to the next break it is");
    }
}
