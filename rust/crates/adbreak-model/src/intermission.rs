//! Intermissions (halftime, the break between periods): the long stretch of a game without live play.
//!
//! They have commercials, studio talk, highlights and shows of their own inside, so no single picture says
//! "intermission". What does is that play stops for ten minutes or more, with play for most of the time on both sides.
//! The model scores each second for being live play; this finds the stretches.

use crate::Break;
use serde::Deserialize;

/// How the play scores are read. In the model file, set by the training code.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Post {
    /// A second scoring this or more is live play.
    pub threshold: f64,
    /// The share of play an intermission may have (highlights look like play): the stretch chosen is the one with the
    /// most time without play, each second of play counting `1 - allow` against it and any other `allow` for it.
    pub allow: f64,
    /// Shortest and longest, seconds.
    pub min_len: usize,
    pub max_len: usize,
    /// At least `side_play` of the `side` seconds before it and after it must be play. Half an hour, not less: two
    /// commercial breaks late in a half are a third of its last fifteen minutes, and a true start turned down for
    /// that leaves an earlier one, before them.
    pub side: usize,
    pub side_play: f64,
    /// Play for `edge_play` seconds or more within `edge` seconds of an end is the game, not a highlight: the
    /// intermission ends there. A kick-off is over in ten seconds, and a sideline report often follows it.
    pub edge: usize,
    pub edge_play: usize,
}

/// The least time there must be before an intermission and after it: too little to judge by otherwise.
const MIN_SIDE: usize = 300;
/// More than any game has (hockey has two).
const MOST: usize = 3;

/// The intermissions in a recording, from each second's score for being live play. One is found only once play has been
/// back for five minutes, so not while it is on.
pub fn find(play: &[f64], post: &Post) -> Vec<Break> {
    let n = play.len();
    let on: Vec<bool> = play.iter().map(|&p| p >= post.threshold).collect();
    let mut plays = vec![0usize; n + 1];
    for (i, &p) in on.iter().enumerate() {
        plays[i + 1] = plays[i] + usize::from(p);
    }
    let share = |a: usize, b: usize| (plays[b] - plays[a]) as f64 / (b - a).max(1) as f64;
    let mut found: Vec<(usize, usize)> = vec![];
    // The best stretch, then the best of what is left either side of it, and so on.
    while found.len() < MOST {
        let mut best = (post.allow * post.min_len as f64 / 2.0, 0, 0);
        for a in MIN_SIDE..n.saturating_sub(post.min_len + MIN_SIDE) {
            // From one second of play to the next.
            if !on[a - 1] || share(a.saturating_sub(post.side), a) < post.side_play {
                continue;
            }
            for b in a + post.min_len..=(a + post.max_len).min(n - MIN_SIDE) {
                let len = (b - a) as f64;
                let score = post.allow * len - (plays[b] - plays[a]) as f64;
                if on[b] && score > best.0 && share(b, (b + post.side).min(n)) >= post.side_play && !found.iter().any(|&(s, e)| a < e && s < b) {
                    best = (score, a, b);
                }
            }
        }
        if best.2 == 0 {
            break;
        }
        found.push((best.1, best.2));
    }
    found.sort_unstable();
    found.into_iter().map(|(a, b)| to_play(&on, a, b, post)).map(|(a, b)| Break { start: a as f64, end: b as f64 }).collect()
}

/// `a..b` without the play near its ends ([`Post::edge`]).
fn to_play(on: &[bool], a: usize, b: usize, post: &Post) -> (usize, usize) {
    // The first and last seconds of each run of play that is long enough and clear of the middle.
    let runs = |from: usize, to: usize| {
        let mut runs = vec![];
        let mut start = None;
        for (t, &play) in on.iter().enumerate().take(to).skip(from) {
            match start {
                None if play => start = Some(t),
                Some(s) if !play => {
                    if t - s >= post.edge_play {
                        runs.push((s, t));
                    }
                    start = None;
                }
                _ => {}
            }
        }
        runs
    };
    // Play already going on where the look begins is not a restart.
    let end = runs(b - post.edge, b).into_iter().map(|(s, _)| s).find(|&s| s > b - post.edge).unwrap_or(b);
    let start = runs(a, a + post.edge).last().map_or(a, |&(_, t)| t);
    (start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    const POST: Post = Post { threshold: 0.5, allow: 0.3, min_len: 540, max_len: 2100, side: 1800, side_play: 0.5, edge: 45, edge_play: 5 };

    /// Seconds of play (1) and not (0), as (play, seconds).
    fn game(parts: &[(f64, usize)]) -> Vec<f64> {
        parts.iter().flat_map(|&(p, n)| std::iter::repeat_n(p, n)).collect()
    }

    /// A stretch of play as games have it: 90 s of it, then 30 s of breaks and replays.
    fn half(n: usize) -> Vec<(f64, usize)> {
        (0..n / 120).flat_map(|_| [(0.9, 90), (0.1, 30)]).collect()
    }

    fn spans(b: &[Break]) -> Vec<(f64, f64)> {
        b.iter().map(|b| (b.start, b.end)).collect()
    }

    #[test]
    fn halftime_with_highlights_in_it() {
        let g = [half(3600), vec![(0.9, 90)], vec![(0.1, 300), (0.9, 60), (0.1, 500)], half(3600)].concat();
        assert_eq!(spans(&find(&game(&g), &POST)), [(3690.0, 4550.0)]);
    }

    #[test]
    fn it_ends_at_the_kick_off_not_after_the_report_that_follows() {
        // Ten seconds of kick-off, a report, then the half; and a last short play just after the first half's end.
        let g = |kick, play| [half(3600), vec![(0.9, 90), (0.1, 20), (0.9, play), (0.1, 800), (0.9, kick), (0.1, 25)], half(3600)].concat();
        assert_eq!(spans(&find(&game(&g(10, 8)), &POST)), [(3718.0, 4518.0)]);
        assert_eq!(spans(&find(&game(&g(4, 4)), &POST)), [(3690.0, 4543.0)], "a moment that looks like play isn't");
    }

    #[test]
    fn breaks_just_before_it_do_not_move_its_start() {
        // The half ends with two long breaks and little play around them, under half of its last fifteen minutes.
        let end = vec![(0.9, 90), (0.1, 250), (0.9, 120), (0.1, 250), (0.9, 200), (0.1, 800)];
        let g = game(&[half(3600), end, half(3600)].concat());
        assert_eq!(spans(&find(&g, &POST)), [(4510.0, 5310.0)]);
        assert_eq!(spans(&find(&g, &Post { side: 900, ..POST })), [(4060.0, 5310.0)], "what fifteen minutes would do");
    }

    #[test]
    fn two_in_one_game() {
        let g = [half(2400), vec![(0.9, 90), (0.1, 1000)], half(2400), vec![(0.9, 90), (0.1, 1000)], half(2400)].concat();
        assert_eq!(spans(&find(&game(&g), &POST)), [(2490.0, 3490.0), (5980.0, 6980.0)]);
    }

    #[test]
    fn not_a_break_the_end_or_another_show() {
        assert!(find(&game(&[half(3600), vec![(0.9, 90), (0.1, 240)], half(3600)].concat()), &POST).is_empty(), "a commercial break");
        assert!(find(&game(&[half(3600), vec![(0.9, 90), (0.1, 1200)]].concat()), &POST).is_empty(), "play never came back");
        assert!(find(&game(&[half(3600), vec![(0.9, 90), (0.1, 1200), (0.9, 200)]].concat()), &POST).is_empty(), "or only just has");
        assert!(find(&game(&[(0.1, 7200)]), &POST).is_empty(), "no play at all");
        assert!(find(&[], &POST).is_empty());
    }
}
