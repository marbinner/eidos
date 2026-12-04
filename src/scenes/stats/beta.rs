//! Beta: a distribution of probabilities.
//!
//! The beta (a, b) lives on 0 to 1, with density in proportion to x^(a − 1) (1 − x)^(b − 1).
//! The top chart is the distribution itself: its curve, its middle 95 %, its mean, median
//! and peak, a handle for its mean and a ruler for its count a + b. The chart under it is
//! one of six faces of it, each a mechanism that runs by chance and whose results pile
//! up under the curve above:
//!
//! - the map of shapes: every beta as a point, a across and b up;
//! - a belief about a chance: chances drawn flat and tossed, kept only when the tosses
//!   come out as the ones seen (Bayes' rule, done by simulation);
//! - order: the k-th smallest of n uniform numbers;
//! - urns that feed themselves (Pólya's urn), whose shares of red settle, each to a value
//!   of its own;
//! - the tie with the binomial: "the k-th smallest is below p" is "at least k are below p";
//! - fair random walks and the share of the time each spends ahead (the arcsine law).
//!
//! What the scene says is worked out by the functions of the first section and held by
//! the tests at the end.

use super::plot::{self, button, even_row, line_of, Axis, Bars, Film, Glide, Label, Labels, Plot, Rect, AXES, BUTTONS, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{BetaBinomial, Law};
use crate::math::stats::{normal_cdf, unit, Dist, Histogram};
use std::f64::consts::PI as PI64;

pub const DEF: SceneDef = SceneDef {
    id: "beta",
    title: "Beta: a distribution of probabilities",
    group: EACH,
    blurb: "A distribution on the numbers from 0 to 1, seen as a belief about a chance, as the $k$-th smallest of some uniform numbers, and as a share of a random total.",
    make: |_| Box::new(BetaScene::create()),
};

/// The least and greatest a shape (a or b) can be given.
const SHAPE: [f64; 2] = [0.1, 100.0];
/// The count a + b's ruler, from end to end.
const COUNT: [f64; 2] = [0.2, 200.0];
/// The top chart's range across: 0 to 1, with room for the walks' bins, which reach half a
/// bin beyond either end.
const X_RANGE: [f64; 2] = [-0.012, 1.012];
/// The middle share of the distribution that is shaded.
const LEVEL: f64 = 0.95;
/// Bins of the histograms of values that can be anything from 0 to 1.
const BINS: usize = 40;
/// At most this many trials a second are shown one by one; faster than that, the picture
/// shows the newest at this pace.
const SHOW_RATE: f32 = 5.0;
/// Trials come at `FIRST_RATE` a second, the first `GROW` of them; then at a rate in
/// proportion to how many there are (so that each tenfold takes as long: 0.92 seconds), up
/// to `FASTEST`. (At first as fast as they are shown, so that there is always a new one to
/// show when one is due.)
const FIRST_RATE: f32 = SHOW_RATE;
const GROW: f32 = 2.0;
const FASTEST: f32 = 20_000.0;
/// How many runs of the order, the tie and the walks are made.
const RUNS: usize = 4000;
/// How many chances are kept in the belief, and how many are drawn at most.
const KEPT: usize = 2000;
const CANDIDATES: usize = 200_000;
/// The urns: how many, how many of them are drawn as paths, and how many draws each.
const URNS: usize = 2000;
const PATHS: usize = 40;
const DRAWS: usize = 1000;
/// Seconds of the scene's time the urns' film lasts.
const URN_SECONDS: f64 = 9.0;
/// The walks' lengths to choose from (each has n + 1 possible shares, n = steps / 2, which
/// fall into equal groups: 51 bins of 1, 43 of 7, 77 of 13).
const STEPS: [usize; 3] = [100, 600, 2000];
/// The most tries in the belief, numbers in the order, balls in the urn.
const TRIES_MOST: usize = 40;
const ORDER_MOST: usize = 40;
const BALLS_MOST: usize = 50;

// ----- the mathematics -------------------------------------------------------------------

/// The beta law with these shapes (its methods through the trait: `Law::cdf(&d, x)`).
fn beta(a: f64, b: f64) -> Dist {
    Dist::Beta { a, b }
}

fn mean_of(a: f64, b: f64) -> f64 {
    a / (a + b)
}

/// The variance, m (1 − m) / (a + b + 1) with m the mean.
fn variance_of(a: f64, b: f64) -> f64 {
    let m = mean_of(a, b);
    m * (1.0 - m) / (a + b + 1.0)
}

/// The peak, (a − 1)/(a + b − 2), where both shapes exceed 1 (elsewhere the density is
/// highest at an end, or is flat).
fn peak_of(a: f64, b: f64) -> Option<f64> {
    (a > 1.0 && b > 1.0).then(|| (a - 1.0) / (a + b - 2.0))
}

/// Whether a shape is 1 (as the experiments and whole numbers set it).
fn is_one(v: f64) -> bool {
    (v - 1.0).abs() < 1e-9
}

/// The shape in words.
fn shape_words(a: f64, b: f64) -> &'static str {
    if is_one(a) && is_one(b) {
        "flat"
    } else if a < 1.0 && b < 1.0 {
        "piled up at both ends"
    } else if a > 1.0 && b > 1.0 {
        if (a - b).abs() < 1e-9 {
            "one hump, symmetric"
        } else if a < b {
            "one hump, its long side to the right"
        } else {
            "one hump, its long side to the left"
        }
    } else if is_one(a) {
        "highest at 0, falling to 1"
    } else if is_one(b) {
        "rising to its highest at 1"
    } else if a < 1.0 {
        "piled up against 0"
    } else {
        "piled up against 1"
    }
}

/// A shape as written in a name: whole, or to three figures.
fn shape_name(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v >= 1.0 {
        num_count(v.round() as i64)
    } else if (v - 0.5).abs() < 1e-12 {
        r"\tfrac12".to_string()
    } else {
        num_short(v, 3)
    }
}

/// "Beta(a, b)" as markup (without the dollars).
fn beta_name(a: f64, b: f64) -> String {
    format!(r"\mathrm{{Beta}}({}, {})", shape_name(a), shape_name(b))
}

/// The middle `LEVEL` of the law: its 2.5 % and 97.5 % quantiles.
fn band(a: f64, b: f64) -> (f64, f64) {
    let d = beta(a, b);
    let out = (1.0 - LEVEL) / 2.0;
    (Law::quantile(&d, out), Law::upper_quantile(&d, out))
}

/// The chance a fair walk is back at 0 after 2m steps, C(2m, m)/4^m, for m = 0 … n.
fn level_chances(n: usize) -> Vec<f64> {
    let mut u = Vec::with_capacity(n + 1);
    u.push(1.0);
    for m in 1..=n {
        let last = u[m - 1];
        u.push(last * (2 * m - 1) as f64 / (2 * m) as f64);
    }
    u
}

/// The exact law of the number of steps ahead in a fair walk of 2n steps (a step is ahead
/// when the walk is above 0 over it): 2k of them with chance u_k u_{n−k}, k = 0 … n.
fn walk_law(n: usize) -> Vec<f64> {
    let u = level_chances(n);
    (0..=n).map(|k| u[k] * u[n - k]).collect()
}

/// The arcsine law's cumulative curve: the beta (1/2, 1/2)'s, (2/π) asin √x.
fn arcsine_cdf(x: f64) -> f64 {
    2.0 / PI64 * x.max(0.0).min(1.0).sqrt().asin()
}

/// The largest gap between the cumulative curve of a law with these atoms (at `points`,
/// rising, with these chances) and a continuous one `cdf`: at each atom, before and after
/// its step.
fn step_gap(points: &[f64], chances: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
    let mut below = 0.0;
    let mut most: f64 = 0.0;
    for (&x, &p) in points.iter().zip(chances) {
        let f = cdf(x);
        let after = below + p;
        most = most.max((below - f).abs()).max((after - f).abs());
        below = after;
    }
    most
}

/// For walks of 2n steps: the largest gap between the cumulative curve of the share of
/// the time ahead and the arcsine law's (the limit).
fn walk_gap(n: usize) -> f64 {
    let points: Vec<f64> = (0..=n).map(|k| k as f64 / n as f64).collect();
    step_gap(&points, &walk_law(n), arcsine_cdf)
}

/// The share of red in an urn begun with `red` and `blue` balls, after `draws` draws: its
/// possible values and their chances (the red drawn is beta-binomial (draws, red, blue)).
fn urn_law(red: f64, blue: f64, draws: usize) -> (Vec<f64>, Vec<f64>) {
    let law = BetaBinomial { n: draws as u32, a: red, b: blue };
    let total = red + blue + draws as f64;
    (0..=draws).map(|r| ((red + r as f64) / total, Law::density(&law, r as f64))).unzip()
}

/// The largest gap between the cumulative curve of that share and the beta (red, blue)'s.
fn urn_gap(red: f64, blue: f64, draws: usize) -> f64 {
    let (points, chances) = urn_law(red, blue, draws);
    let d = beta(red, blue);
    step_gap(&points, &chances, |x| Law::cdf(&d, x))
}

/// The largest gap between the beta's cumulative curve and that of the bell with the same
/// mean and standard deviation (on a grid of 400 points, refined round the largest).
fn bell_gap(a: f64, b: f64) -> f64 {
    let d = beta(a, b);
    let (m, s) = (mean_of(a, b), variance_of(a, b).sqrt());
    let gap = |x: f64| (Law::cdf(&d, x) - normal_cdf((x - m) / s)).abs();
    // (beyond 0 and 1 the beta's is 0 or 1, and the bell's tails are what is left)
    let ends = gap(0.0).max(gap(1.0));
    let n = 400;
    let (mut best, mut at) = (0.0, 0.0);
    for i in 0..=n {
        let x = i as f64 / n as f64;
        let g = gap(x);
        if g > best {
            best = g;
            at = x;
        }
    }
    // golden-section search either side of the best grid point
    let (mut lo, mut hi) = ((at - 1.0 / n as f64).max(0.0), (at + 1.0 / n as f64).min(1.0));
    let r = 0.618_033_988_749_894_9;
    for _ in 0..60 {
        let (x1, x2) = (hi - r * (hi - lo), lo + r * (hi - lo));
        if gap(x1) > gap(x2) {
            hi = x2;
        } else {
            lo = x1;
        }
    }
    best.max(gap(0.5 * (lo + hi))).max(ends)
}

/// The chance that at least k of n uniform numbers fall below p: the binomial (n, p)'s
/// upper tail at k.
fn at_least(k: usize, n: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    Law::survival(&Dist::Binomial { n: n as u32, p: p.max(0.0).min(1.0) }, k as f64 - 1.0)
}

/// The chance that the k-th smallest of n uniform numbers is below p: the beta
/// (k, n − k + 1)'s cumulative curve at p.
fn kth_below(k: usize, n: usize, p: f64) -> f64 {
    Law::cdf(&beta(k as f64, (n + 1 - k) as f64), p)
}

/// The exact (Clopper–Pearson) limits for a chance, from x successes in n tries, at the
/// level `LEVEL`: the beta quantiles (x, n − x + 1) at 2.5 % and (x + 1, n − x) at 97.5 %
/// (0 and 1 where there is no success or no failure).
fn exact_limits(x: usize, n: usize) -> (f64, f64) {
    let out = (1.0 - LEVEL) / 2.0;
    let lo = if x == 0 { 0.0 } else { Law::quantile(&beta(x as f64, (n - x + 1) as f64), out) };
    let hi = if x >= n { 1.0 } else { Law::upper_quantile(&beta((x + 1) as f64, (n - x) as f64), out) };
    (lo, hi)
}

// ----- the mechanisms -----------------------------------------------------------------------

/// One chance drawn flat (the start of the belief) and tossed n times, and once more.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cand {
    p: f64,
    /// The tosses, one bit each (1 a success), the first in the lowest bit.
    tosses: u64,
    count: u32,
    /// Whether one more toss succeeded.
    next: bool,
    /// Where in its row of the picture it is drawn (0 to 1).
    jitter: f32,
}

fn candidate(rng: &mut Rng, n: usize) -> Cand {
    let p = unit(rng);
    let (mut tosses, mut count) = (0u64, 0u32);
    for i in 0..n.min(63) {
        if unit(rng) < p {
            tosses |= 1 << i;
            count += 1;
        }
    }
    let next = unit(rng) < p;
    Cand { p, tosses, count, next, jitter: rng.f32() }
}

/// n numbers drawn uniformly from 0 to 1, sorted.
fn sorted_uniforms(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|_| unit(rng)).collect();
    v.sort_by(f64::total_cmp);
    v
}

/// A fair walk of `len` steps from 0: its positions (len + 1 of them) and how many of its
/// steps it is ahead over (above 0 all along the step; the two ends of a step are never
/// both 0, so each step is wholly above or wholly below).
fn walk(rng: &mut Rng, len: usize) -> (Vec<i32>, usize) {
    let mut pos = Vec::with_capacity(len + 1);
    pos.push(0i32);
    let (mut s, mut ahead, mut bits) = (0i32, 0usize, 0u64);
    for t in 0..len {
        if t % 64 == 0 {
            bits = rng.next_u64();
        }
        let next = s + if bits & 1 == 1 { 1 } else { -1 };
        bits >>= 1;
        if s + next > 0 {
            ahead += 1;
        }
        s = next;
        pos.push(s);
    }
    (pos, ahead)
}

/// The draw count at which each point of an urn's drawn path stands: every one up to 24,
/// then a twentieth further each time, to the last.
fn checkpoints(draws: usize) -> Vec<usize> {
    let mut t: Vec<usize> = (0..=draws.min(24)).collect();
    while let Some(&last) = t.last() {
        if last >= draws {
            break;
        }
        t.push(((last as f64 * 1.05).ceil() as usize).max(last + 1).min(draws));
    }
    t
}

/// Pólya's urns: each begun with `red` red and `blue` blue balls; a draw takes a ball at
/// random and puts it back with another of its colour.
struct Urns {
    red: u32,
    blue: u32,
    /// Draws made in every urn.
    t: usize,
    /// The red balls drawn so far, in each urn.
    reds: Vec<u32>,
    /// Each urn's own random numbers (so that what an urn does does not depend on how the
    /// draws fell into frames).
    rngs: Vec<Rng>,
    /// The first `PATHS` urns, drawn to the end at once: the red drawn after each draw.
    histories: Vec<Vec<u32>>,
}

impl Urns {
    fn new(red: u32, blue: u32, seed: u64) -> Urns {
        let mut rngs: Vec<Rng> = (0..URNS as u64).map(|u| Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(u))).collect();
        let histories = rngs
            .iter_mut()
            .take(PATHS)
            .map(|rng| {
                let mut h = Vec::with_capacity(DRAWS + 1);
                h.push(0u32);
                let mut drawn = 0u32;
                for t in 0..DRAWS {
                    if Self::red_drawn(rng, red, blue, drawn, t) {
                        drawn += 1;
                    }
                    h.push(drawn);
                }
                h
            })
            .collect();
        Urns { red, blue, t: 0, reds: vec![0; URNS], rngs, histories }
    }

    /// One draw from an urn that has had `t` draws, `drawn` of them red: red?
    fn red_drawn(rng: &mut Rng, red: u32, blue: u32, drawn: u32, t: usize) -> bool {
        unit(rng) * (((red + blue) as usize + t) as f64) < (red + drawn) as f64
    }

    /// Every urn to `t` draws (at most `DRAWS`).
    fn advance_to(&mut self, t: usize) {
        let t = t.min(DRAWS);
        while self.t < t {
            for u in PATHS..URNS {
                if Self::red_drawn(&mut self.rngs[u], self.red, self.blue, self.reds[u], self.t) {
                    self.reds[u] += 1;
                }
            }
            self.t += 1;
        }
        for u in 0..PATHS.min(URNS) {
            self.reds[u] = self.histories[u][self.t];
        }
    }

    /// Each urn's share of red now.
    fn shares(&self) -> Vec<f64> {
        let total = (self.red + self.blue) as f64 + self.t as f64;
        self.reds.iter().map(|&r| (self.red + r) as f64 / total).collect()
    }
}

// ----- the faces, and what can be chosen ------------------------------------------------------

/// What the chart under the distribution shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Story {
    /// The map of every beta, a across and b up.
    Shapes,
    /// Chances drawn flat, tossed, and kept when the tosses come out as seen.
    Belief,
    /// The k-th smallest of n uniform numbers.
    Order,
    /// Urns that feed themselves.
    Urn,
    /// The k-th smallest below p, and at least k of n below p.
    Tie,
    /// Fair walks and the share of the time each is ahead.
    Walk,
}

const STORIES: [Story; 6] = [Story::Shapes, Story::Belief, Story::Order, Story::Urn, Story::Tie, Story::Walk];

impl Story {
    /// Its name on the tabs over the picture and in the panel.
    fn tab(self) -> &'static str {
        match self {
            Story::Shapes => "shapes",
            Story::Belief => "tosses",
            Story::Order => "$k$-th of $n$",
            Story::Urn => "urns",
            Story::Tie => "binomial",
            Story::Walk => "walks",
        }
    }

    fn index(self) -> usize {
        STORIES.iter().position(|s| *s == self).unwrap_or(0)
    }

    /// Whether its shapes are counts of something (whole numbers, at least 1).
    fn whole(self) -> bool {
        matches!(self, Story::Belief | Story::Order | Story::Urn | Story::Tie)
    }

    /// The largest count a + b it allows.
    fn most_count(self) -> f64 {
        match self {
            Story::Belief => (TRIES_MOST + 2) as f64,
            Story::Order | Story::Tie => (ORDER_MOST + 1) as f64,
            Story::Urn => BALLS_MOST as f64,
            _ => COUNT[1],
        }
    }

    /// The shapes it opens with from its tab.
    fn first_shapes(self) -> (f64, f64) {
        match self {
            Story::Shapes => (2.0, 5.0),
            Story::Belief => (3.0, 9.0),
            Story::Order | Story::Tie => (3.0, 8.0),
            Story::Urn => (1.0, 1.0),
            Story::Walk => (0.5, 0.5),
        }
    }

    /// Whether values pile up under the curve in it.
    fn piles(self) -> bool {
        matches!(self, Story::Belief | Story::Order | Story::Urn | Story::Walk)
    }
}

/// The nearest shapes this face allows: anything from 0.1 to 100 for the map; whole
/// numbers of at least 1 with the mean kept as near as can be, for the faces that count;
/// one half and one half for the walks.
fn snap(story: Story, a: f64, b: f64) -> (f64, f64) {
    let ok = |v: f64| if v.is_finite() && v > 0.0 { v } else { 1.0 };
    let (a, b) = (ok(a), ok(b));
    if story.whole() {
        let c = (a + b).round().max(2.0).min(story.most_count());
        let k = (a / (a + b) * c).round().max(1.0).min(c - 1.0);
        (k, c - k)
    } else if story == Story::Walk {
        (0.5, 0.5)
    } else {
        (a.max(SHAPE[0]).min(SHAPE[1]), b.max(SHAPE[0]).min(SHAPE[1]))
    }
}

/// An ordinal: 1st, 2nd, 3rd, 4th, 11th, 22nd.
fn ordinal(k: usize) -> String {
    let tail = match (k % 10, k % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    format!("{k}{tail}")
}

/// One of the "things to try": every setting its lesson depends on.
struct Trial {
    button: &'static str,
    caption: &'static str,
    story: Story,
    a: f64,
    b: f64,
    /// The tie's p.
    p: f64,
    /// The walks' length, as a place in `STEPS`.
    steps: usize,
    /// Counts a + b of further curves drawn with the same mean.
    ghosts: &'static [f64],
    bell: bool,
    seed: u64,
}

const TRIALS: [Trial; 6] = [
    Trial {
        button: "the gallery of shapes",
        caption: r"Every beta is a point of the map below, $a$ across and $b$ up, and its shape depends on which side of 1 each lies. Both 1: flat. Both above 1: one hump, here $\mathrm{Beta}(2, 5)$, which leans, so that its peak $(a - 1)/(a + b - 2) = 0.2$, median 0.264 and mean 0.286 come apart. Both below 1: piled up at both ends. One below and one above: piled up against one end. On the diagonal $a = b$: symmetric. Click the small curves on the map, or drag the green dot. Both large, a narrow hump close to a bell: the cumulative curve of $\mathrm{Beta}(30, 30)$ is never more than 0.0023 from that of the bell with its mean and standard deviation.",
        story: Story::Shapes,
        a: 2.0,
        b: 5.0,
        p: 0.3,
        steps: 2,
        ghosts: &[],
        bell: false,
        seed: 1,
    },
    Trial {
        button: "the same mean, more or less sure",
        caption: r"Three betas with the same mean, 0.25, and counts $a + b$ of 4, 12 and 100: the larger the count, the narrower the curve (standard deviations 0.19, 0.12 and 0.043; the variance is $m(1 - m)/(a + b + 1)$). The count acts as a number of tries: from a flat start, 2 successes and 8 failures give $\mathrm{Beta}(1 + 2, 1 + 8) = \mathrm{Beta}(3, 9)$. Below, that belief made by chance: each dot is a chance drawn flat and tossed 10 times, at the height of its successes; those with exactly 2 (the yellow row) are kept, and pile up under $\mathrm{Beta}(3, 9)$ (these 2 000 kept average 0.250). Its mean $(2 + 1)/(10 + 2) = 0.25$ is the chance the next toss succeeds (for 25 % of these, it did). After $n$ successes in $n$ tries that chance is $(n + 1)/(n + 2)$, not 1.",
        story: Story::Belief,
        a: 3.0,
        b: 9.0,
        p: 0.3,
        steps: 2,
        ghosts: &[4.0, 100.0],
        bell: false,
        seed: 3,
    },
    Trial {
        button: "the $k$-th of $n$",
        caption: r"Ten numbers drawn uniformly from 0 to 1 and sorted, a run to a row; the 3rd smallest of each (yellow) piles up above, under $\mathrm{Beta}(3, 8)$. For the 3rd smallest to be near $x$, 2 of the others must fall below $x$ and 7 above it, so its density is in proportion to $x^{2}(1 - x)^{7}$: the $k$-th smallest of $n$ is $\mathrm{Beta}(k, n - k + 1)$, with mean $k/(n + 1)$, here $3/11 = 0.273$ (these 4 000 runs: 0.272). Any continuous sample put through its own cumulative curve becomes uniform numbers, so this holds for the 3rd smallest of 10 values from any continuous distribution: 95 % of the time it lies between that distribution's 6.7 % and 56 % points.",
        story: Story::Order,
        a: 3.0,
        b: 8.0,
        p: 0.3,
        steps: 2,
        ghosts: &[],
        bell: false,
        seed: 5,
    },
    Trial {
        button: "urns that feed themselves",
        caption: r"Each urn starts with 1 red and 1 blue ball; a ball is drawn at random and put back with another of its colour, 1 000 times. An urn's share of red wanders at first and then settles (the draws go up the chart on a scale of ratios), but each urn settles at a value of its own, and the values are spread as $\mathrm{Beta}(1, 1)$: flat, any share as likely as any other. Exactly: for this urn the largest gap between the share's cumulative curve and the beta's after $N$ draws is $1/(N + 2)$: 0.083 after 10 draws, 0.0098 after 100, 0.0010 after 1 000. The red balls drawn are beta-binomial, and spread far more than a binomial count: by variance, $(a + b + N)/(a + b + 1) = 334$ times as much as 1 000 tosses of a fair coin.",
        story: Story::Urn,
        a: 1.0,
        b: 1.0,
        p: 0.3,
        steps: 2,
        ghosts: &[],
        bell: false,
        seed: 5,
    },
    Trial {
        button: "equal areas with the binomial",
        caption: r"The 3rd smallest of 10 uniform numbers is below $p$ exactly when at least 3 of the 10 are below $p$: one event, said two ways. So the beta's area left of $p$ (pink, above) equals the binomial's chance of 3 or more (pink, below): both 0.617 at $p = 0.3$, and they stay equal as $p$ is dragged. In these 4 000 runs both happened in the same 2 469 runs. This is why the usual “exact” (Clopper–Pearson) confidence limits for a chance, which cover it at least 95 % of the time, are beta quantiles: from 3 successes in 10 tries, the lower 95 % limit is the $p$ at which 3 or more has chance 2.5 %, the 2.5 % point of $\mathrm{Beta}(3, 8)$, 0.067; the upper is the 97.5 % point of $\mathrm{Beta}(4, 7)$, 0.652.",
        story: Story::Tie,
        a: 3.0,
        b: 8.0,
        p: 0.3,
        steps: 2,
        ghosts: &[],
        bell: false,
        seed: 5,
    },
    Trial {
        button: "ahead nearly always, or nearly never",
        caption: r"A fair coin tossed 2 000 times; the walk goes up one on heads and down one on tails. The share of its steps it spends above 0 is, for long walks, spread as $\mathrm{Beta}(\tfrac12, \tfrac12)$, piled up at both ends. Of these 4 000 walks, 41 % were ahead for under 10 % or over 90 % of their steps, and 13 % for 40 % to 60 % of them: half and half is the least likely (the limit gives 41 % and 13 % too). Exactly, $2k$ of $2n$ steps are ahead with chance $u_k u_{n-k}$, where $u_m = \binom{2m}{m}/4^m$ is the chance of being back at 0 after $2m$ steps; for 2 000 steps that law's cumulative curve is within 0.018 of the limit's, the gap being the chance of never once being ahead.",
        story: Story::Walk,
        a: 0.5,
        b: 0.5,
        p: 0.3,
        steps: 2,
        ghosts: &[],
        bell: false,
        seed: 4,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

/// The small curves on the map: (name, a, b).
const GALLERY: [(&str, f64, f64); 6] = [("flat", 1.0, 1.0), ("both ends", 0.5, 0.5), ("one end", 0.5, 3.0), ("leaning", 2.0, 5.0), ("symmetric", 5.0, 5.0), ("near a bell", 30.0, 30.0)];

// ----- a run of the mechanism ----------------------------------------------------------------

/// How many chances are drawn in the belief's picture (the first so many: a dot, once
/// drawn, stays where it is).
const SCATTER: usize = 3000;
/// Rows of runs shown in the order's picture, and walks in the walks'.
const ORDER_ROWS: usize = 8;
const WALKS_SHOWN: usize = 12;
/// Slots of the shown trials: more than are seen, so that one goes out of sight before
/// it is used again.
const SLOTS: usize = 14;

/// What a shown trial was: a chance and its tosses, a run's numbers, a walk.
#[derive(Clone, Debug, PartialEq)]
enum Item {
    Cand(Cand),
    Numbers(Vec<f64>),
    Walk(Vec<i32>, usize),
}

/// The trials shown one at a time: at a tick, the newest made, ticks at most `SHOW_RATE`
/// a second (and only when there is a new one). Each has a slot of its own (its tick's
/// number, round the ring), so that it stays the same points of the picture for as long
/// as it is seen.
#[derive(Clone, Debug, Default)]
struct Shown {
    ticks: usize,
    since: f32,
    period: f32,
    last: Option<usize>,
    /// How far the newest has come in: 0 at its tick, 1 a tick's time later.
    share: f32,
    /// For each slot: its tick and what it shows.
    slots: Vec<Option<(usize, Item)>>,
}

impl Shown {
    fn clear(&mut self) {
        *self = Shown { slots: vec![None; SLOTS], share: 1.0, ..Default::default() };
    }

    /// `dt` seconds of the scene's time on, trials coming at `rate` a second, the newest
    /// made being trial `newest`, which is `item`. Says whether it ticked.
    fn advance(&mut self, dt: f32, rate: f32, newest: Option<usize>, item: impl FnOnce() -> Option<Item>) -> bool {
        if self.slots.len() != SLOTS {
            self.slots = vec![None; SLOTS];
        }
        self.period = 1.0 / rate.min(SHOW_RATE).max(0.5);
        self.since += dt.max(0.0);
        let mut ticked = false;
        if let Some(n) = newest {
            // (a hair's tolerance: time added up frame by frame falls a rounding short of a
            // whole period, and the tick would come a frame late, with nothing moving in it)
            if self.last != Some(n) && (self.last.is_none() || self.since >= self.period - 1e-5) {
                if let Some(item) = item() {
                    self.since = if self.last.is_none() { 0.0 } else { (self.since - self.period).max(0.0).min(self.period) };
                    self.ticks += 1;
                    self.last = Some(n);
                    let slot = self.ticks % SLOTS;
                    self.slots[slot] = Some((self.ticks, item));
                    ticked = true;
                }
            }
        }
        self.share = (self.since / self.period).min(1.0);
        ticked
    }

    /// The slots in use: each slot's place in the ring, how many ticks old it is (0 the
    /// newest), and what it shows.
    fn each(&self) -> impl Iterator<Item = (usize, usize, &Item)> + '_ {
        self.slots.iter().enumerate().filter_map(move |(s, slot)| slot.as_ref().map(|(tick, item)| (s, self.ticks - tick, item)))
    }

    /// The two newest, each in the place its tick's parity gives it (0 or 1), with how
    /// much it is seen: the newest coming in, the one before going out. A place that
    /// gets a new one has been out of use for a tick, so nothing is seen to jump there.
    fn two(&self) -> [Option<(&Item, f32)>; 2] {
        let mut out = [None, None];
        for (_, age, item) in self.each() {
            if age <= 1 {
                let tick = self.ticks - age;
                // (the one going out is gone by half a tick: its place is away before it is
                // used again)
                let seen = if age == 0 { self.share } else { (1.0 - 2.0 * self.share).max(0.0) };
                out[tick % 2] = Some((item, seen));
            }
        }
        out
    }

    /// The newest shown.
    fn newest(&self) -> Option<&Item> {
        self.slots.get(self.ticks % SLOTS).and_then(|s| s.as_ref()).map(|(_, item)| item)
    }
}

/// What has come of the mechanism so far.
struct Run {
    rng: Rng,
    running: bool,
    /// Trials made: chances drawn, runs of uniform numbers, walks.
    made: usize,
    pace: Pace,
    /// The values that pile up under the curve: the chances kept, the k-th smallest
    /// values, the shares of the time ahead.
    values: Vec<f64>,
    /// The belief: the first `SCATTER` chances drawn, and how many of those kept had their
    /// next toss succeed.
    cands: Vec<Cand>,
    hits: usize,
    /// The order and the tie: every run's numbers, sorted.
    runs: Vec<Vec<f64>>,
    /// The walks: each one's steps ahead; and what the newest trial was.
    ahead: Vec<usize>,
    last: Option<Item>,
    urns: Option<Urns>,
    film: Film,
    shown: Shown,
}

impl Run {
    fn new(seed: u64) -> Run {
        let mut shown = Shown::default();
        shown.clear();
        Run {
            rng: Rng::new(seed),
            running: false,
            made: 0,
            pace: Pace::default(),
            values: Vec::new(),
            cands: Vec::new(),
            hits: 0,
            runs: Vec::new(),
            ahead: Vec::new(),
            last: None,
            urns: None,
            film: Film::default(),
            shown,
        }
    }
}

/// The settings a run depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    story: Story,
    a: f64,
    b: f64,
    steps: usize,
}

impl Setup {
    /// The belief's tries and successes, the order's n and k (whole numbers from the shapes).
    fn tries(&self) -> usize {
        (self.a + self.b - 2.0).round().max(0.0) as usize
    }
    fn successes(&self) -> usize {
        (self.a - 1.0).round().max(0.0) as usize
    }
    fn n(&self) -> usize {
        (self.a + self.b - 1.0).round().max(1.0) as usize
    }
    fn k(&self) -> usize {
        (self.a.round().max(1.0) as usize).min(self.n())
    }
    fn len(&self) -> usize {
        STEPS[self.steps.min(STEPS.len() - 1)]
    }
    /// Trials a second when `made` have been made.
    fn rate(&self, made: usize) -> f32 {
        (FIRST_RATE * (made as f32 / GROW).max(1.0)).min(FASTEST)
    }
    /// Whether the run has all it is to have.
    fn done(&self, run: &Run) -> bool {
        match self.story {
            Story::Shapes => true,
            Story::Belief => run.values.len() >= KEPT || run.made >= CANDIDATES,
            Story::Order | Story::Tie | Story::Walk => run.made >= RUNS,
            Story::Urn => run.film.ended() && run.urns.as_ref().is_some_and(|u| u.t >= DRAWS),
        }
    }

    /// One trial more.
    fn trial(&self, run: &mut Run) {
        match self.story {
            Story::Belief => {
                let c = candidate(&mut run.rng, self.tries());
                if c.count as usize == self.successes() {
                    run.values.push(c.p);
                    run.hits += c.next as usize;
                }
                if run.cands.len() < SCATTER {
                    run.cands.push(c);
                }
                run.last = Some(Item::Cand(c));
            }
            Story::Order | Story::Tie => {
                let v = sorted_uniforms(&mut run.rng, self.n());
                run.values.push(v[self.k() - 1]);
                run.last = Some(Item::Numbers(v.clone()));
                run.runs.push(v);
            }
            Story::Walk => {
                let (pos, ahead) = walk(&mut run.rng, self.len());
                run.values.push(ahead as f64 / self.len() as f64);
                run.ahead.push(ahead);
                run.last = Some(Item::Walk(pos, ahead));
            }
            Story::Shapes | Story::Urn => {}
        }
        run.made += 1;
    }

    /// Start again from `seed`.
    fn start(&self, run: &mut Run, seed: u64) {
        *run = Run::new(seed);
        if self.story == Story::Urn {
            run.urns = Some(Urns::new(self.a as u32, self.b as u32, seed));
            run.film = Film::log(DRAWS as f64, URN_SECONDS);
            run.film.play();
        }
        run.running = self.story != Story::Shapes;
    }

    /// The scene's `dt` seconds of time on: the trials owed (within the frame's allowance
    /// of `real_dt`), or the urns' film.
    fn work(&self, run: &mut Run, dt: f32, real_dt: f32) {
        if self.story == Story::Urn {
            run.film.advance(dt);
            let t = run.film.at().floor() as usize;
            if let Some(u) = run.urns.as_mut() {
                u.advance_to(t);
            }
            run.running = run.film.playing;
            return;
        }
        if run.running && dt > 0.0 && !self.done(run) {
            let rate = self.rate(run.made);
            let mut turn = scene_turn(&mut run.pace, rate, dt, real_dt);
            while !self.done(run) && turn.next() {
                self.trial(run);
            }
            run.pace.end(turn);
        }
        if self.done(run) {
            run.running = false;
        }
        let rate = self.rate(run.made);
        let newest = run.made.checked_sub(1);
        let last = &run.last;
        run.shown.advance(dt, rate, newest, || last.clone());
    }

    /// The run to its end at once (the tests).
    #[cfg(test)]
    fn finish(&self, run: &mut Run) {
        if self.story == Story::Urn {
            if let Some(u) = run.urns.as_mut() {
                u.advance_to(DRAWS);
            }
            run.film.seek(DRAWS as f64);
            run.film.pause();
        } else {
            while !self.done(run) {
                self.trial(run);
            }
        }
        run.running = false;
    }

    /// The values piled up now (the urns' shares as they stand).
    fn pile(&self, run: &Run) -> Vec<f64> {
        match self.story {
            Story::Urn => run.urns.as_ref().map(|u| u.shares()).unwrap_or_default(),
            Story::Belief | Story::Order | Story::Walk => run.values.clone(),
            _ => Vec::new(),
        }
    }

    /// The histogram's bins: where the first starts, how wide each is, how many. The walks'
    /// shares k/n are grouped, a whole number of them to a bin, each bin centred on its
    /// group.
    fn bins(&self) -> (f64, f64, usize) {
        if self.story == Story::Walk {
            let n = self.len() / 2;
            let g = walk_group(n);
            let w = g as f64 / n as f64;
            (-0.5 / n as f64, w, (n + 1) / g)
        } else {
            (0.0, 1.0 / BINS as f64, BINS)
        }
    }

    /// The pile's counts in the bins.
    fn counts(&self, run: &Run) -> (Vec<u64>, usize) {
        let (lo, w, bins) = self.bins();
        let mut counts = vec![0u64; bins];
        let values = self.pile(run);
        if self.story == Story::Walk {
            let n = self.len() / 2;
            let g = walk_group(n);
            for &ahead in &run.ahead {
                // (2k steps ahead: k in group k / g)
                let i = (ahead / 2) / g;
                if let Some(c) = counts.get_mut(i) {
                    *c += 1;
                }
            }
            return (counts, run.ahead.len());
        }
        let h = Histogram::of(&values, lo, lo + w * bins as f64, bins);
        for (c, &v) in counts.iter_mut().zip(&h.counts) {
            *c = v as u64;
        }
        (counts, values.len())
    }
}

/// How many of a walk's n + 1 shares go in one bin: 1 up to 60 of them, else the divisor
/// of n + 1 that makes between 30 and 90 bins (1 if there is none).
fn walk_group(n: usize) -> usize {
    if n < 60 {
        return 1;
    }
    (2..=n + 1).filter(|g| (n + 1).is_multiple_of(*g)).find(|g| (n + 1) / g <= 90 && (n + 1) / g >= 30).unwrap_or(1)
}

// ----- the scene -----------------------------------------------------------------------------

/// What is worked out of a law for its marks: kept for the last few shapes asked about.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Marks {
    mean: f64,
    median: f64,
    peak: Option<f64>,
    band: (f64, f64),
    sd: f64,
    /// The height the chart needs for its curve.
    top: f64,
}

fn marks_of(a: f64, b: f64) -> Marks {
    let d = beta(a, b);
    Marks { mean: mean_of(a, b), median: Law::median(&d), peak: peak_of(a, b), band: band(a, b), sd: variance_of(a, b).sqrt(), top: curve_top(a, b) }
}

/// How high the curve goes: at its peak, or at an end where it is finite there; piled up
/// at an end where it rises without limit, as high as it is from 4 % of the way in.
fn curve_top(a: f64, b: f64) -> f64 {
    let d = beta(a, b);
    if a >= 1.0 && b >= 1.0 {
        let x = peak_of(a, b).unwrap_or(if a <= b { 0.0 } else { 1.0 });
        Law::density(&d, x)
    } else {
        (0..=48).map(|i| 0.04 + 0.92 * i as f64 / 48.0).map(|x| Law::density(&d, x)).fold(0.0, f64::max)
    }
}

/// The count a + b of a ghost curve and its shapes, with the mean m.
fn ghost_shapes(m: f64, count: f64) -> (f64, f64) {
    (m * count, (1.0 - m) * count)
}

/// Kinds of line of this scene's own (see `plot::apart`).
const GHOSTS: u8 = OWN;
const LEADERS_A: u8 = OWN + 1;
const LEADERS_B: u8 = OWN + 2;
const STORY_LINES: u8 = OWN + 3;
const STORY_MORE: u8 = OWN + 4;
const RULER: u8 = OWN + 5;
const SCALE: u8 = OWN + 6;
const LINES: [u8; 11] = [AXES, CURVES, MARKS, BUTTONS, GHOSTS, LEADERS_A, LEADERS_B, STORY_LINES, STORY_MORE, RULER, SCALE];
/// Dot batches: the peak and the tie's strip; the belief's chances; the order's numbers;
/// what is newest.
const DOT_MARKS: u8 = 0;
const DOT_CHANCES: u8 = 1;
const DOT_ORDER: u8 = 2;
const DOT_NEW: u8 = 3;

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    text: f32,
    small: f32,
    tabs: [Rect; 6],
    play: Rect,
    again: Rect,
    /// The count's ruler (its track).
    ruler: Rect,
    /// The distribution's chart, and the face's under it.
    a: Rect,
    b: Rect,
    /// The sentence under them.
    note: Rect,
    /// Too small a canvas for the charts.
    compact: bool,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 640.0;
        let two_rows = view.x < 880.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 11.5) };
        let side = if narrow { 8.0 } else { 18.0 };
        // room at the left for the y axis's numbers, and at the right for a count scale
        let (left, right) = if narrow { (36.0, 34.0) } else { (46.0, 40.0) };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let bh = 24.0;
        let (tabs, play, again, head_end) = if two_rows {
            let r1 = even_row(4, side, view.x - side, top, bh, 5.0);
            let r2 = even_row(4, side, view.x - side, top + bh + 5.0, bh, 5.0);
            ([r1[0], r1[1], r1[2], r1[3], r2[0], r2[1]], r2[2], r2[3], top + 2.0 * bh + 5.0)
        } else {
            let t = even_row(6, side, side + 6.0 * 94.0, top, bh, 5.0);
            let pr = even_row(2, view.x - side - 2.0 * 92.0 - 5.0, view.x - side, top, bh, 5.0);
            ([t[0], t[1], t[2], t[3], t[4], t[5]], pr[0], pr[1], top + bh)
        };
        // each chart has its title and its y axis's name above it, and its x axis under it
        let above = 46.0;
        let under = if narrow { 30.0 } else { 34.0 };
        let note_h = if narrow { 4.0 * (small + 4.0) + 4.0 } else { 3.0 * (small + 4.0) + 6.0 };
        let a_top = head_end + 8.0 + above;
        let bottom = view.y - note_h - 4.0;
        let avail = (bottom - a_top - 2.0 * under - above).max(0.0);
        let a_h = avail * 0.46;
        let (x0, x1) = (side + left, (view.x - side - right).max(side + left + 1.0));
        let a = (Vec2::new(x0, a_top), Vec2::new(x1, a_top + a_h));
        let b_top = a.1.y + under + above;
        let b = (Vec2::new(x0, b_top), Vec2::new(x1, (bottom - under).max(b_top + 1.0)));
        let note = (Vec2::new(side, bottom + 2.0), Vec2::new(view.x - side, view.y - 2.0));
        let rw = ((x1 - x0) * 0.42).min(220.0).max(60.0);
        let ruler = (Vec2::new(x1 - rw, a_top - 42.0), Vec2::new(x1, a_top - 20.0));
        let compact = a_h < 60.0 || b.1.y - b.0.y < 60.0 || x1 - x0 < 150.0;
        Layout { view, narrow, text, small, tabs, play, again, ruler, a, b, note, compact }
    }
}

/// The picture as drawn, following the settings.
#[derive(Default)]
struct Look {
    /// ln a and ln b.
    shapes: Glide,
    /// The tops of the two charts.
    top: Glide,
    /// How much the bell and the ghost curves are seen, and the tie's p.
    fades: Glide,
    bars: Bars,
    bars_b: Bars,
    axes_a: [Axis; 2],
    axes_b: [Axis; 2],
    labels_a: Labels,
    labels_b: Labels,
    moving: bool,
}

/// What the picture glides to.
struct Goals {
    shapes: [f32; 2],
    top: [f32; 2],
    fades: [f32; 3],
    heights: Vec<f64>,
    heights_b: Vec<f64>,
}

/// The urns' shapes (their bits) and draws: what their exact gap was worked out for.
type UrnKey = (u64, u64, usize);

pub struct BetaScene {
    setup: Setup,
    p: f64,
    bell: bool,
    ghosts: Vec<f64>,
    seed: u64,
    run: Run,
    look: Look,
    canvas: Option<Vec2>,
    held: bool,
    /// Marks worked out lately, by the shapes' bits.
    marks: std::cell::RefCell<Vec<((u64, u64), Marks)>>,
    /// The bell's gap, for the shapes it was worked out for.
    gap: std::cell::RefCell<Option<((u64, u64), f64)>>,
    /// The urns' exact gap from their beta, for the shapes and the draws it was worked out for.
    urn_gap: std::cell::RefCell<Option<(UrnKey, f64)>>,
}

impl BetaScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> BetaScene {
        let mut s = BetaScene {
            setup: Setup { story: Story::Shapes, a: 2.0, b: 5.0, steps: 2 },
            p: 0.3,
            bell: false,
            ghosts: Vec::new(),
            seed: 1,
            run: Run::new(1),
            look: Look::default(),
            canvas: None,
            held: false,
            marks: Default::default(),
            gap: Default::default(),
            urn_gap: Default::default(),
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k.min(TRIALS.len() - 1)];
        self.setup = Setup { story: t.story, a: t.a, b: t.b, steps: t.steps };
        self.p = t.p;
        self.bell = t.bell;
        self.ghosts = t.ghosts.to_vec();
        self.seed = t.seed;
        self.restart();
    }

    /// The run from the start, with the seed as it is.
    fn restart(&mut self) {
        self.setup.start(&mut self.run, self.seed);
    }

    /// Another face, from its own first shapes (the map keeps the shapes as they are).
    fn choose(&mut self, story: Story) {
        if story == self.setup.story {
            return;
        }
        let (a, b) = if story == Story::Shapes { (self.setup.a, self.setup.b) } else { story.first_shapes() };
        self.setup.story = story;
        (self.setup.a, self.setup.b) = snap(story, a, b);
        self.ghosts.clear();
        self.restart();
    }

    /// New shapes (made fit for the face first); the run starts again if they changed.
    fn set_shapes(&mut self, a: f64, b: f64) {
        let (a, b) = snap(self.setup.story, a, b);
        if (a, b) != (self.setup.a, self.setup.b) {
            self.setup.a = a;
            self.setup.b = b;
            self.restart();
        }
    }

    /// The shapes with mean m and count c.
    fn set_mean_count(&mut self, m: f64, c: f64) {
        if !(m.is_finite() && c.is_finite()) {
            return;
        }
        let m = m.max(0.001).min(0.999);
        let c = c.max(COUNT[0]).min(COUNT[1]);
        self.set_shapes(m * c, (1.0 - m) * c);
    }

    fn marks(&self, a: f64, b: f64) -> Marks {
        let key = (a.to_bits(), b.to_bits());
        let mut kept = self.marks.borrow_mut();
        if let Some((_, m)) = kept.iter().find(|(k, _)| *k == key) {
            return *m;
        }
        let m = marks_of(a, b);
        if kept.len() >= 16 {
            kept.remove(0);
        }
        kept.push((key, m));
        m
    }

    /// The largest gap from the bell with the same mean and spread, for the shapes as set.
    fn bell_gap(&self) -> f64 {
        let key = (self.setup.a.to_bits(), self.setup.b.to_bits());
        let mut kept = self.gap.borrow_mut();
        if let Some((k, g)) = *kept {
            if k == key {
                return g;
            }
        }
        let g = bell_gap(self.setup.a, self.setup.b);
        *kept = Some((key, g));
        g
    }

    /// The shapes as drawn (gliding to those set).
    fn shown(&self) -> (f64, f64) {
        if self.look.shapes.shown.len() < 2 {
            return (self.setup.a, self.setup.b);
        }
        ((self.look.shapes.get(0) as f64).exp(), (self.look.shapes.get(1) as f64).exp())
    }

    fn goals(&self) -> Goals {
        let (a, b) = (self.setup.a, self.setup.b);
        let story = self.setup.story;
        let m = self.marks(a, b);
        let (_, w, _) = self.setup.bins();
        let (counts, total) = self.setup.counts(&self.run);
        let heights: Vec<f64> = counts.iter().map(|&c| if total > 0 { c as f64 / (total as f64 * w) } else { 0.0 }).collect();
        // the chart's top: the curve's and the ghosts', with room for the pile's ups and downs
        // (it does not follow the pile, which would set the chart shaking as values come; a bar
        // that rises higher, against an end where the curve rises without limit or in a pile
        // of a few, is cut at the top)
        let mut top = m.top;
        if !self.ghosts.is_empty() {
            for &c in &self.ghosts {
                let (ga, gb) = ghost_shapes(m.mean, c);
                top = top.max(curve_top(ga, gb));
            }
        }
        let top_a = (top * 1.22).max(1.3) as f32;
        let n = self.setup.n();
        let heights_b: Vec<f64> = if story == Story::Tie {
            let d = Dist::Binomial { n: n as u32, p: self.p };
            (0..=n).map(|c| Law::density(&d, c as f64)).collect()
        } else {
            Vec::new()
        };
        let top_b = (heights_b.iter().copied().fold(0.0, f64::max).max(0.05) * 1.18) as f32;
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        Goals {
            shapes: [a.ln() as f32, b.ln() as f32],
            top: [top_a, top_b],
            fades: [on(self.bell), on(!self.ghosts.is_empty()), self.p as f32],
            heights,
            heights_b,
        }
    }
}

impl Look {
    fn follow(&mut self, g: &Goals, dt: f32, snap: bool) {
        let dt = if snap { 1e6 } else { dt };
        let mut moving = false;
        moving |= self.shapes.follow(&g.shapes, dt, false);
        moving |= self.top.follow(&g.top, dt, false);
        moving |= self.fades.follow(&g.fades, dt, false);
        moving |= self.bars.follow(0, &g.heights, dt);
        moving |= self.bars_b.follow(0, &g.heights_b, dt);
        self.moving = moving;
    }
}

// ----- what the picture shows -------------------------------------------------------------------

/// A place far off the picture: a point drawn there is no point of it (`eidos motion`
/// does not follow it), so a slot can be put there while out of use and come back
/// anywhere.
const AWAY: Vec2 = Vec2::new(-10_000.0, -10_000.0);

/// A dashed line through screen points, in the dashed batch of `kind`.
fn dashed_line(f: &mut Frame, kind: u8, pts: &[Vec2], width: f32, color: Color) {
    let points: Vec<Vec3> = pts.iter().map(|p| f.hud(if p.is_finite() { *p } else { AWAY })).collect();
    plot::apart(f, kind, true).polyline(points, width, color);
}

/// `count` points of a line, all away (a line out of use that keeps its batch's count).
fn away_line(f: &mut Frame, kind: u8, count: usize) {
    let p = f.hud(AWAY);
    let batch = plot::apart(f, kind, false);
    batch.brk();
    for _ in 0..count {
        batch.push(p, 1.0, Color::CLEAR);
    }
    batch.brk();
}

/// A dot in dot batch `k` at a screen point (away if it is not a number).
fn dot_at(f: &mut Frame, k: u8, at: Vec2, size: f32, color: Color) {
    let p = f.hud(if at.is_finite() { at } else { AWAY });
    plot::dot_batch(f, k).push(p, size, color);
}

/// The draw count's place on the urns' chart: log₁₀ of draws + 1, so that 0 is at the
/// bottom and each tenfold beyond takes the same height.
fn draws_y(t: f64) -> f64 {
    (t.max(0.0) + 1.0).log10()
}

/// A count of things, with the word in the singular for one: "1 run", "4 000 runs".
fn counted(n: usize, one: &str, many: &str) -> String {
    format!("{} {}", num_count(n), if n == 1 { one } else { many })
}

/// A share as a percentage, to whole numbers.
fn percent(v: f64) -> String {
    num(100.0 * v, 0)
}

impl BetaScene {
    fn plot_a(&self, lay: &Layout) -> Plot {
        let top = if self.look.top.shown.is_empty() { 1.0 } else { self.look.top.get(0) as f64 };
        Plot::new(lay.a, X_RANGE, [0.0, top.max(1e-6)])
    }

    fn ruler_plot(lay: &Layout) -> Plot {
        Plot::new(lay.ruler, [COUNT[0].log10(), COUNT[1].log10()], [0.0, 1.0])
    }

    fn map_plot(lay: &Layout) -> Plot {
        let (min, max) = lay.b;
        let w = if lay.narrow { max.x - min.x } else { (max.x - min.x).min((max.y - min.y) * 1.5) };
        Plot::new((min, Vec2::new(min.x + w, max.y)), [-1.0, 2.0], [-1.0, 2.0])
    }

    /// The buttons over the picture: the faces, and what the run is to do.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        for (i, s) in STORIES.iter().enumerate() {
            if button(f, lay.tabs[i], s.tab(), lay.small, self.setup.story == *s) {
                self.choose(*s);
            }
        }
        if self.setup.story == Story::Shapes {
            return;
        }
        let done = self.setup.done(&self.run);
        let word = if self.run.running {
            "❚❚ pause"
        } else if done {
            "▶ again"
        } else {
            "▶ go on"
        };
        if button(f, lay.play, word, lay.small, self.run.running) {
            if self.run.running {
                self.run.running = false;
                self.run.film.pause();
            } else if done {
                self.seed = self.seed.wrapping_add(1);
                self.restart();
            } else {
                self.run.running = true;
                self.run.film.play();
                self.run.pace.reset();
            }
        }
        if button(f, lay.again, "new draws", lay.small, false) {
            self.seed = self.seed.wrapping_add(1);
            self.restart();
        }
    }

    /// The handles: the mean on the distribution's axis, the count on its ruler, the
    /// point on the map, the tie's p.
    fn handles(&mut self, f: &mut Frame, lay: &Layout) {
        let story = self.setup.story;
        let (a, b) = (self.setup.a, self.setup.b);
        let (m, c) = (mean_of(a, b), a + b);
        let mut held = false;
        if story != Story::Walk {
            let pa = self.plot_a(lay);
            if let Some((x, _)) = pa.handle(f, 1, m, 0.0, TRUTH) {
                self.set_mean_count(x, c);
                held = true;
            }
            let pr = Self::ruler_plot(lay);
            if let Some((x, _)) = pr.handle(f, 2, c.log10(), 0.5, TRUTH) {
                self.set_mean_count(m, 10f64.powf(x));
                held = true;
            }
        }
        match story {
            Story::Shapes => {
                let pm = Self::map_plot(lay);
                if let Some((x, y)) = pm.handle(f, 3, a.log10(), b.log10(), TRUTH) {
                    self.set_shapes(10f64.powf(x), 10f64.powf(y));
                    held = true;
                }
            }
            Story::Tie => {
                let pa = self.plot_a(lay);
                let top = pa.y[1];
                if let Some((x, _)) = pa.handle(f, 4, self.p, top, pal::BLUE) {
                    self.p = x.max(0.0).min(1.0);
                    held = true;
                }
            }
            _ => {}
        }
        self.held = held;
    }

    /// The sentence under the charts: what the face shows, measured where it is measured.
    fn note(&self) -> String {
        let (a, b) = (self.setup.a, self.setup.b);
        let run = &self.run;
        let name = beta_name(a, b);
        match self.setup.story {
            Story::Shapes => {
                let m = self.marks(a, b);
                let peak = match m.peak {
                    Some(x) => format!("peak ${}$", num_sig(x, 3)),
                    None => "no peak inside".to_string(),
                };
                format!(
                    "${name}$ is {}: mean ${}$, median ${}$, {peak}; standard deviation ${}$; its middle 95 % from ${}$ to ${}$. Drag the green dot over the map, or click a small curve.",
                    shape_words(a, b),
                    num_sig(m.mean, 3),
                    num_sig(m.median, 3),
                    num_sig(m.sd, 3),
                    num_sig(m.band.0, 2),
                    num_sig(m.band.1, 2)
                )
            }
            Story::Belief => {
                let (n, h) = (self.setup.tries(), self.setup.successes());
                let kept = run.values.len();
                if kept == 0 {
                    return format!("Chances drawn flat, each tossed {n} times; one is kept when exactly {h} of its tosses succeed. None kept yet ({} drawn).", num_count(run.made));
                }
                let mean = run.values.iter().sum::<f64>() / kept as f64;
                format!(
                    "{} drawn, {} kept: one in {} (from a flat start each count from 0 to {n} is equally likely, one in {}). The kept chances average ${}$; ${name}$'s mean is ${}$. For {} % of those kept, one more toss succeeded: $(h + 1)/(n + 2)$ is {} %.",
                    counted(run.made, "chance", "chances"),
                    num_count(kept),
                    num_sig(run.made as f64 / kept as f64, 3),
                    n + 1,
                    num_sig(mean, 3),
                    num_sig(mean_of(a, b), 3),
                    percent(run.hits as f64 / kept as f64),
                    percent(mean_of(a, b))
                )
            }
            Story::Order => {
                let (n, k) = (self.setup.n(), self.setup.k());
                let runs = run.values.len();
                if runs == 0 {
                    return String::new();
                }
                let mean = run.values.iter().sum::<f64>() / runs as f64;
                format!(
                    "{} of {n} uniform numbers: the {} smallest averaged ${}$; ${name}$'s mean is $k/(n + 1) = {}$.",
                    counted(runs, "run", "runs"),
                    ordinal(k),
                    num_sig(mean, 3),
                    num_sig(mean_of(a, b), 3)
                )
            }
            Story::Urn => {
                let Some(u) = run.urns.as_ref() else { return String::new() };
                let shares = u.shares();
                let mean = shares.iter().sum::<f64>() / shares.len().max(1) as f64;
                let so_far = format!("{} urns after {} each: their shares of red average ${}$.", num_count(URNS), counted(u.t, "draw", "draws"), num_sig(mean, 3));
                // (the exact gap once the film stands still: it takes a beta's cumulative value
                // for every count of red, too much to work out in every frame)
                if run.film.playing {
                    return so_far;
                }
                let key = (a.to_bits(), b.to_bits(), u.t);
                let mut kept = self.urn_gap.borrow_mut();
                let gap = match *kept {
                    Some((k, g)) if k == key => g,
                    _ => {
                        let g = urn_gap(a, b, u.t);
                        *kept = Some((key, g));
                        g
                    }
                };
                format!("{so_far} After that many draws the largest gap between the cumulative curve of one urn's share and that of ${name}$ is ${}$.", num_sig(gap, 2))
            }
            Story::Tie => {
                let (n, k) = (self.setup.n(), self.setup.k());
                let (below, at_least_k) = tallies(&run.runs, k, self.p);
                format!(
                    "{}: the {} smallest was below $p$ in {}, and at least {k} of the {n} were below $p$ in {} (the same runs, every one). Both chances: ${}$.",
                    counted(run.runs.len(), "run", "runs"),
                    ordinal(k),
                    num_count(below),
                    num_count(at_least_k),
                    num_sig(kth_below(k, n, self.p), 3)
                )
            }
            Story::Walk => {
                let len = self.setup.len();
                let w = run.ahead.len();
                if w == 0 {
                    return String::new();
                }
                let (ends, middle) = walk_shares(&run.ahead, len);
                format!(
                    "{}: ahead for under 10 % or over 90 % of the time in {} %, for 40 % to 60 % in {} %. For walks of {} steps the exact law is within ${}$ of the limit's cumulative curve.",
                    counted(w, "walk", "walks"),
                    percent(ends),
                    percent(middle),
                    num_count(len),
                    num_sig(walk_gap(len / 2), 2)
                )
            }
        }
    }
}

/// Of these runs (sorted numbers), how many had their k-th smallest below p, and how
/// many had at least k numbers below p.
fn tallies(runs: &[Vec<f64>], k: usize, p: f64) -> (usize, usize) {
    let below = runs.iter().filter(|r| r.get(k.max(1) - 1).is_some_and(|v| *v <= p)).count();
    let at_least_k = runs.iter().filter(|r| r.iter().filter(|v| **v <= p).count() >= k).count();
    (below, at_least_k)
}

/// Of these walks (steps ahead of `len`), the share ahead for under 10 % or over 90 % of
/// the time, and for 40 % to 60 % of it.
fn walk_shares(ahead: &[usize], len: usize) -> (f64, f64) {
    let n = ahead.len().max(1) as f64;
    let share = |s: usize| s as f64 / len as f64;
    let ends = ahead.iter().filter(|s| share(**s) < 0.1 || share(**s) > 0.9).count() as f64 / n;
    let middle = ahead.iter().filter(|s| (0.4..=0.6).contains(&share(**s))).count() as f64 / n;
    (ends, middle)
}

impl BetaScene {
    /// The distribution: its curve, its middle 95 % (or the tie's area), its marks, the
    /// pile of values under it, and the count's ruler.
    fn draw_top(&mut self, f: &mut Frame, lay: &Layout) {
        let story = self.setup.story;
        let (a, b) = self.shown();
        let (ga, gb) = (self.setup.a, self.setup.b);
        let m = self.marks(a, b);
        let goal = self.marks(ga, gb);
        let p = self.plot_a(lay);
        let top = p.y[1];
        let (min, max) = lay.a;
        let (left, right) = if lay.narrow { (40.0, 32.0) } else { (52.0, 40.0) };
        hud_panel(f, min - Vec2::new(left, 52.0), max + Vec2::new(right, if lay.narrow { 30.0 } else { 34.0 }));
        let name = beta_name(ga, gb);
        let title = if lay.narrow { format!("${name}$") } else { format!("${name}$: {}", shape_words(ga, gb)) };
        p.title(f, &title, lay.text);
        let (n, k) = (self.setup.n(), self.setup.k());
        let x_name = match story {
            Story::Shapes => "$x$".to_string(),
            Story::Belief => "the chance $p$".to_string(),
            Story::Order | Story::Tie => format!("the {} smallest of {n} uniform numbers", ordinal(k)),
            Story::Urn => "an urn's share of red".to_string(),
            Story::Walk => "a walk's share of the time ahead".to_string(),
        };
        self.look.axes_a[0].x(f, &p, X_RANGE, &x_name, lay.small);
        let goal_top = if self.look.top.shown.is_empty() { top } else { self.goals_top() };
        self.look.axes_a[1].y(f, &p, [0.0, goal_top], "density", lay.small);

        // the pile, under the curve
        let small = lay.small - 1.0;
        if story.piles() {
            let (lo, w, _) = self.setup.bins();
            let (counts, total) = self.setup.counts(&self.run);
            let heights = self.look.bars.heights();
            // (no counts written while the pile is a handful: each new value then halves or
            // doubles the bars, and the numbers over them would race up and down)
            let written: &[u64] = if total >= 40 { &counts } else { &[] };
            // (and its scale of counts once the pile stands still, to be read: while values pour
            // in, its ticks would come and go in every frame; the urns' pile is always 2 000)
            let still = !self.run.running || story == Story::Urn;
            if !p.histogram(f, lo, w, &heights, written, DATA.a(0.42), small) && still && total >= 40 {
                p.count_scale(f, SCALE, 1.0 / (total as f64 * w), small);
            }
        }

        // the curve with its middle 95 % shaded (the tie: its area left of p)
        let d = beta(a, b);
        let pdf = move |x: f64| Law::density(&d, x);
        let p_shown = self.look.fades.get(2) as f64;
        let between = match story {
            Story::Tie => Some([0.0, p_shown]),
            Story::Walk => None,
            _ => Some([m.band.0, m.band.1]),
        };
        let shade = if story == Story::Tie { ALARM.a(0.26) } else { TRUTH.a(0.075) };
        p.density(f, CURVES, pdf, between, 2.4, TRUTH, shade);

        // the ghosts: the same mean at other counts
        let ghost_seen = self.look.fades.get(1);
        let mut ghost_tops = Vec::new();
        for slot in 0..2 {
            match self.ghosts.get(slot) {
                Some(&c) => {
                    let (ga2, gb2) = ghost_shapes(goal.mean, c);
                    let gd = beta(ga2, gb2);
                    let pts: Vec<(f64, f64)> = (0..=320).map(|i| i as f64 / 320.0).map(|x| (x, Law::density(&gd, x))).collect();
                    p.path_even(f, GHOSTS, pts, 260, 1.5, TRUTH.mix(pal::WHITE, 0.35).a(0.6 * ghost_seen));
                    let x = peak_of(ga2, gb2).unwrap_or(if ga2 <= gb2 { 0.02 } else { 0.98 });
                    ghost_tops.push((c, p.at(x, Law::density(&gd, x).min(top))));
                }
                None => p.path_even(f, GHOSTS, [(0.0, 0.0), (1.0, 0.0)], 260, 1.5, Color::CLEAR),
            }
        }

        // the bell with the same mean and standard deviation, dashed
        let bell_seen = self.look.fades.get(0);
        let bell: Vec<Vec2> = (0..=240)
            .map(|i| {
                let x = X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * i as f64 / 240.0;
                let z = (x - m.mean) / m.sd;
                let y = (-0.5 * z * z).exp() / (m.sd * (2.0 * PI64).sqrt());
                p.at(x, if y.is_finite() { y.min(top) } else { 0.0 })
            })
            .collect();
        dashed_line(f, MARKS, &bell, 1.8, OTHER.a(0.95 * bell_seen));

        // the mean, the median and the peak
        let height = |x: f64| pdf(x).min(top);
        line_of(f, MARKS, p.at(m.mean, 0.0), p.at(m.mean, height(m.mean)), 1.6, pal::WHITE.a(0.8));
        plot::dashed_of(f, MARKS, p.at(m.median, 0.0), p.at(m.median, height(m.median)), 1.3, pal::WHITE.a(0.6));
        let peak_at = m.peak.map_or(AWAY, |x| p.at(x, height(x)));
        dot_at(f, DOT_MARKS, peak_at, 8.0, TRUTH.mix(pal::WHITE, 0.4));

        let mut labels = Vec::new();
        let on_curve = |x: f64| p.at(x, height(x));
        // (a mark's name goes along the chart's top, clear of the pile and the counts
        // written over it, with a line down to the curve)
        let over = |x: f64| p.at(x, top) + Vec2::new(0.0, 18.0);
        let (at, from) = (on_curve(m.mean), over(m.mean));
        labels.push(Label::new(from + Vec2::new(5.0, -8.0), Align2::LEFT_BOTTOM, format!("mean ${}$", num_sig(goal.mean, 3)), pal::WHITE).or(from + Vec2::new(-5.0, -8.0), Align2::RIGHT_BOTTOM).leader(at));
        let (at, from) = (on_curve(m.median), over(m.median));
        labels.push(Label::new(from + Vec2::new(-5.0, -8.0), Align2::RIGHT_BOTTOM, format!("median ${}$", num_sig(goal.median, 3)), pal::WHITE.a(0.8)).or(from + Vec2::new(5.0, -8.0), Align2::LEFT_BOTTOM).leader(at));
        if let (Some(x), Some(gx)) = (m.peak, goal.peak) {
            let (at, from) = (on_curve(x), over(x));
            labels.push(Label::new(from + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, format!("peak ${}$", num_sig(gx, 3)), TRUTH.mix(pal::WHITE, 0.4)).leader(at));
        }
        match story {
            Story::Tie => {
                let v = kth_below(k, n, self.p);
                let x = (0.5 * p_shown).max(0.01);
                let at = p.at(x, 0.0) + Vec2::new(0.0, -6.0);
                labels.push(Label::new(at, Align2::CENTER_BOTTOM, format!("{} smallest below $p$: ${}$", ordinal(k), num_sig(v, 3)), ALARM.mix(pal::WHITE, 0.3)).key("tie"));
                let px = p.px_x(p_shown);
                line_of(f, MARKS, Vec2::new(px, min.y), Vec2::new(px, max.y), 1.4, pal::BLUE.a(0.9));
                labels.push(Label::new(Vec2::new(px + 12.0, min.y + 4.0), Align2::LEFT_TOP, format!("$p = {}$", num(self.p, 2)), pal::BLUE.mix(pal::TEXT, 0.35)).or(Vec2::new(px - 12.0, min.y + 4.0), Align2::RIGHT_TOP));
            }
            Story::Walk => {}
            _ => {
                let mid = 0.5 * (m.band.0 + m.band.1);
                let at = p.at(mid, 0.0) + Vec2::new(0.0, -5.0);
                let words = if lay.narrow { "middle 95 %".to_string() } else { format!("middle 95 %: ${}$ to ${}$", num_sig(goal.band.0, 2), num_sig(goal.band.1, 2)) };
                labels.push(Label::new(at, Align2::CENTER_BOTTOM, words, TRUTH.mix(pal::WHITE, 0.3)).key("band"));
            }
        }
        if ghost_seen > 0.0 {
            labels.push(Label::new(on_curve(m.peak.unwrap_or(m.mean)) + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, format!("$a + b = {}$", shape_name(ga + gb)), TRUTH).key("count main"));
            for (i, (c, at)) in ghost_tops.iter().enumerate() {
                labels.push(Label::new(*at + Vec2::new(8.0, 2.0), Align2::LEFT_TOP, format!("$a + b = {}$", shape_name(*c)), TRUTH.mix(pal::WHITE, 0.35)).key(("count", i as u32)));
            }
        }
        self.look.labels_a.place(f, lay.a, lay.small, LEADERS_A, labels);

        // the tie: the newest run's numbers along the axis
        if story == Story::Tie {
            self.draw_tie_strip(f, &p);
        }

        // the count's ruler
        if story != Story::Walk {
            self.draw_ruler(f, lay);
        } else {
            for _ in 0..4 {
                away_line(f, RULER, 2);
            }
        }
    }

    /// The top the chart is gliding to.
    fn goals_top(&self) -> f64 {
        self.goals().top[0] as f64
    }

    /// The ruler of the count a + b, on a scale of ratios, with its handle.
    fn draw_ruler(&self, f: &mut Frame, lay: &Layout) {
        let r = Self::ruler_plot(lay);
        let y = 0.5;
        line_of(f, RULER, r.at(r.x[0], y), r.at(r.x[1], y), 2.0, pal::DIM.a(0.6));
        for v in [1.0f64, 10.0, 100.0] {
            let at = r.at(v.log10(), y);
            line_of(f, RULER, at - Vec2::new(0.0, 4.0), at + Vec2::new(0.0, 4.0), 1.0, pal::DIM.a(0.8));
            f.text_px(at + Vec2::new(0.0, 6.0), num_count(v as i64), lay.small - 1.5, pal::DIM, Align2::CENTER_TOP);
        }
        let c = self.setup.a + self.setup.b;
        f.text_px(r.at(r.x[0], y) - Vec2::new(14.0, 0.0), format!("$a + b = {}$", shape_name(c)), lay.small, pal::TEXT, Align2::RIGHT_CENTER);
    }

    /// The tie: the newest run's numbers as dots along the distribution's axis, the k-th
    /// in yellow (in two places in turn, so that a new run comes in where it is).
    fn draw_tie_strip(&self, f: &mut Frame, p: &Plot) {
        let (n, k) = (self.setup.n(), self.setup.k());
        let y = p.y[1] * 0.035;
        for place in self.run.shown.two() {
            let (found, alpha) = match place {
                Some((Item::Numbers(v), seen)) => (Some(v), seen),
                _ => (None, 0.0),
            };
            for i in 0..n {
                let at = match found {
                    Some(v) if alpha > 0.0 => v.get(i).map_or(AWAY, |x| p.at(*x, y)),
                    _ => AWAY,
                };
                let color = if i + 1 == k { ESTIMATE } else { DATA };
                dot_at(f, DOT_MARKS, at, 7.0, color.a(alpha));
            }
        }
    }

    /// The map of shapes: a across, b up, both on scales of ratios.
    fn draw_map(&mut self, f: &mut Frame, lay: &Layout) {
        let p = Self::map_plot(lay);
        let (min, max) = lay.b;
        let (left, right) = if lay.narrow { (40.0, 32.0) } else { (52.0, 40.0) };
        hud_panel(f, min - Vec2::new(left, 52.0), max + Vec2::new(right, if lay.narrow { 30.0 } else { 34.0 }));
        let title = if lay.narrow { "every beta is a point: $a$ across, $b$ up" } else { "every beta is a point of this map: $a$ across, $b$ up (scales of ratios)" };
        p.title(f, title, lay.text);
        self.look.axes_b[0].log_x(f, &p, p.x, "$a$", lay.small);
        self.look.axes_b[1].log_y(f, &p, p.y, "$b$", lay.small);
        // the lines a = 1, b = 1 and a = b
        let dim = pal::DIM.a(0.7);
        plot::dashed_of(f, MARKS, p.at(0.0, -1.0), p.at(0.0, 2.0), 1.2, dim);
        plot::dashed_of(f, MARKS, p.at(-1.0, 0.0), p.at(2.0, 0.0), 1.2, dim);
        line_of(f, MARKS, p.at(-1.0, -1.0), p.at(2.0, 2.0), 1.0, pal::DIM.a(0.45));
        // the regions' names
        let size = lay.small - 0.5;
        let names = [
            (-0.97, -0.97, Align2::LEFT_BOTTOM, "both below 1: piled up at both ends"),
            (-0.97, 1.97, Align2::LEFT_TOP, "piled up against 0"),
            (1.97, -0.97, Align2::RIGHT_BOTTOM, "piled up against 1"),
            (0.06, 1.97, Align2::LEFT_TOP, "both above 1: one hump"),
        ];
        let symmetric = (1.97, 1.25, Align2::RIGHT_TOP, "$a = b$: symmetric");
        for (x, y, align, words) in names.into_iter().chain([symmetric]) {
            let at = p.at(x, y);
            f.text_px(at, words, size, pal::DIM.mix(pal::TEXT, 0.2), align);
            // (the labels of the lines through the point keep clear of these)
            let wide = f.text_size(words, size);
            let corner = at - Vec2::new(wide.x * align.x().to_factor(), wide.y * align.y().to_factor());
            self.look.labels_b.avoid((corner - Vec2::splat(2.0), corner + wide + Vec2::splat(2.0)));
        }
        // the lines through the point: the same mean, and the same count
        let (a, b) = (self.setup.a, self.setup.b);
        let mean = mean_of(a, b);
        let lift = ((1.0 - mean) / mean).log10();
        p.path_even(f, STORY_LINES, [(-1.0, -1.0 + lift), (2.0, 2.0 + lift)], 80, 1.3, pal::WHITE.a(0.5));
        let c = a + b;
        let count_line: Vec<(f64, f64)> = if c > 0.2 {
            let (l0, l1) = (-1.0, (c - 0.1).log10());
            (0..=120).map(|i| l0 + (l1 - l0) * i as f64 / 120.0).map(|la| (la, (c - 10f64.powf(la)).max(1e-9).log10())).collect()
        } else {
            vec![(-1.0, -1.0), (-1.0, -1.0)]
        };
        p.path_even(f, STORY_MORE, count_line, 120, 1.3, OTHER.a(if c > 0.2 { 0.55 } else { 0.0 }));
        // the gallery, each a small curve at its point
        let (w, h) = if lay.narrow { (34.0, 20.0) } else { (44.0, 25.0) };
        for &(_, ga, gb) in GALLERY.iter() {
            let at = p.at(ga.log10(), gb.log10());
            let r = (at + Vec2::new(-0.5 * w, -h - 6.0), at + Vec2::new(0.5 * w, -6.0));
            let on = (a - ga).abs() < 1e-9 && (b - gb).abs() < 1e-9;
            if button(f, r, "", size, on) {
                self.set_shapes(ga, gb);
            }
            let d = beta(ga, gb);
            let top = curve_top(ga, gb) * 1.12;
            let pts: Vec<Vec2> = (0..=28)
                .map(|i| {
                    let x = i as f64 / 28.0;
                    let y = (Law::density(&d, x) / top).min(1.0);
                    let y = if y.is_finite() { y } else { 1.0 };
                    Vec2::new(r.0.x + 3.0 + (w - 6.0) * x as f32, r.1.y - 3.0 - (h - 6.0) * y as f32)
                })
                .collect();
            plot::path_of(f, CURVES, &pts, 1.3, TRUTH.a(0.9));
            dot_at(f, DOT_MARKS, at, 5.0, TRUTH.mix(pal::WHITE, 0.3).a(0.8));
        }
        // what the lines through the point are
        let mut labels = Vec::new();
        // (the line of the same mean leaves the map at its top or at its right)
        let x_end = if lift > 0.0 { 2.0 - lift } else { 2.0 };
        let mean_at = p.at(x_end - 0.15, x_end - 0.15 + lift);
        labels.push(Label::new(mean_at + Vec2::new(-6.0, 0.0), Align2::RIGHT_CENTER, format!("mean ${}$", num_sig(mean, 2)), pal::WHITE).key("mean line"));
        if c > 0.2 {
            let la = (0.5 * c).log10() - 0.15;
            let count_at = p.at(la, (c - 10f64.powf(la)).log10());
            labels.push(Label::new(count_at + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, format!("$a + b = {}$", shape_name(c)), OTHER).key("count line"));
        }
        self.look.labels_b.place(f, p.rect, lay.small, LEADERS_B, labels);

        // beside the map, where there is room: the shape and its numbers
        let x0 = p.rect.1.x + 34.0;
        if !lay.narrow && max.x - x0 > 190.0 {
            let m = self.marks(a, b);
            let mut y = min.y;
            let line = lay.small + 7.0;
            let rows = [
                (format!("${}$", beta_name(a, b)), pal::TEXT),
                (shape_words(a, b).to_string(), TRUTH.mix(pal::TEXT, 0.4)),
                (format!("mean $a/(a + b) = {}$", num_sig(m.mean, 3)), pal::DIM),
                (format!("median ${}$", num_sig(m.median, 3)), pal::DIM),
                (
                    match m.peak {
                        Some(x) => format!("peak $(a - 1)/(a + b - 2) = {}$", num_sig(x, 3)),
                        None => "peak: none inside".to_string(),
                    },
                    pal::DIM,
                ),
                (format!("standard deviation ${}$", num_sig(m.sd, 3)), pal::DIM),
                (format!("middle 95 %: ${}$ to ${}$", num_sig(m.band.0, 2), num_sig(m.band.1, 2)), pal::DIM),
            ];
            for (text, color) in rows {
                f.text_px(Vec2::new(x0, y), text, lay.small, color, Align2::LEFT_TOP);
                y += line;
            }
        }
    }
}

impl BetaScene {
    /// The backing and title of the face's chart.
    fn frame_b(&self, f: &mut Frame, lay: &Layout, p: &Plot, title: &str) {
        let (min, max) = lay.b;
        let (left, right) = if lay.narrow { (40.0, 32.0) } else { (52.0, 40.0) };
        hud_panel(f, min - Vec2::new(left, 52.0), max + Vec2::new(right, if lay.narrow { 30.0 } else { 34.0 }));
        p.title(f, title, lay.text);
    }

    /// The belief: every chance drawn, at its count of successes; the row of those kept.
    fn draw_belief(&mut self, f: &mut Frame, lay: &Layout) {
        let (n, h) = (self.setup.tries(), self.setup.successes());
        let p = Plot::new(lay.b, X_RANGE, [-0.6, n as f64 + 0.6]);
        let title = if lay.narrow { format!("chances drawn flat, each tossed {n} times") } else { format!("chances drawn flat, each tossed {n} times; kept when exactly {h} succeed") };
        self.frame_b(f, lay, &p, &title);
        self.look.axes_b[0].x(f, &p, X_RANGE, "the chance $p$, drawn flat (any value as likely as any other)", lay.small);
        self.look.axes_b[1].y(f, &p, p.y, "successes", lay.small);
        // the row kept
        plot::fill(f, (p.at(X_RANGE[0], h as f64 + 0.5), p.at(X_RANGE[1], h as f64 - 0.5)), ESTIMATE.a(0.06));
        let size = if lay.narrow { 2.6 } else { 3.2 };
        for c in &self.run.cands {
            let y = c.count as f64 + (c.jitter as f64 - 0.5) * 0.7;
            let kept = c.count as usize == h;
            dot_at(f, DOT_CHANCES, p.at(c.p, y), size, if kept { DATA.a(0.9) } else { ASSUMED.a(0.38) });
        }
        // the newest shown, ringed (two slots in turn); its tosses written over the chart
        for place in self.run.shown.two() {
            let (found, alpha) = match place {
                Some((Item::Cand(c), seen)) => (Some(*c), seen),
                _ => (None, 0.0),
            };
            let at = match found {
                Some(c) if alpha > 0.0 => p.at(c.p, c.count as f64 + (c.jitter as f64 - 0.5) * 0.7),
                _ => AWAY,
            };
            let kept = found.is_some_and(|c| c.count as usize == h);
            dot_at(f, DOT_NEW, at, 11.0, if kept { ESTIMATE } else { pal::WHITE }.a(0.55 * alpha));
        }
        let mut labels = Vec::new();
        let row_end = p.at(X_RANGE[1], h as f64);
        labels.push(Label::new(row_end + Vec2::new(-6.0, 0.0), Align2::RIGHT_CENTER, format!("kept: {h} of {n}"), ESTIMATE).key("kept"));
        if let Some(Item::Cand(c)) = self.run.shown.newest() {
            if !lay.narrow {
                let cells = (0..n).map(|i| if c.tosses >> i & 1 == 1 { "●" } else { "○" }).collect::<String>();
                let words = format!("newest: $p = {}$  {}  {} of {n}", num(c.p, 2), cells, c.count);
                let at = Vec2::new(lay.b.1.x, lay.b.0.y - 6.0);
                f.text_px(at, words, lay.small, pal::DIM.mix(pal::TEXT, 0.4), Align2::RIGHT_BOTTOM);
            }
        }
        self.look.labels_b.place(f, p.rect, lay.small, LEADERS_B, labels);
    }

    /// The order: the newest runs, a row each, newest at the top, the k-th smallest in
    /// yellow.
    fn draw_order(&mut self, f: &mut Frame, lay: &Layout) {
        let (n, k) = (self.setup.n(), self.setup.k());
        let rows = ORDER_ROWS as f64;
        let p = Plot::new(lay.b, X_RANGE, [0.0, rows]);
        let title = if lay.narrow { format!("{n} uniform numbers a run, sorted") } else { format!("runs of {n} numbers drawn uniformly from 0 to 1, sorted: the {} smallest in yellow", ordinal(k)) };
        self.frame_b(f, lay, &p, &title);
        self.look.axes_b[0].x(f, &p, X_RANGE, "each number", lay.small);
        let share = self.run.shown.share as f64;
        let size = if lay.narrow { 6.0 } else { 7.0 };
        let mut placed = vec![None; SLOTS];
        for (s, age, item) in self.run.shown.each() {
            if let Item::Numbers(v) = item {
                // the row from the top: the newest slides in from above
                let row = age as f64 - 1.0 + share;
                if row > -1.0 && row < rows - 0.5 {
                    let alpha = (row + 1.0).min(1.0).min(2.0 * (rows - 0.5 - row)).max(0.0) as f32;
                    placed[s] = Some((rows - 0.5 - row, alpha, v.clone()));
                }
            }
        }
        for slot in placed {
            match slot {
                Some((y, alpha, v)) => {
                    line_of(f, STORY_LINES, p.at(0.0, y), p.at(1.0, y), 1.0, pal::DIM.a(0.35 * alpha));
                    for i in 0..n {
                        let color = if i + 1 == k { ESTIMATE } else { DATA.a(0.75) };
                        dot_at(f, DOT_ORDER, v.get(i).map_or(AWAY, |x| p.at(*x, y)), size, color.a(alpha * if i + 1 == k { 1.0 } else { 0.75 }));
                    }
                }
                None => {
                    away_line(f, STORY_LINES, 2);
                    for _ in 0..n {
                        dot_at(f, DOT_ORDER, AWAY, size, Color::CLEAR);
                    }
                }
            }
        }
        let mut labels = Vec::new();
        if let Some(Item::Numbers(v)) = self.run.shown.newest() {
            if let Some(x) = v.get(k - 1) {
                // (where the newest row comes to rest: the label stays put as rows slide by)
                let at = p.at(X_RANGE[0], rows - 0.5);
                labels.push(Label::new(at + Vec2::new(4.0, -6.0), Align2::LEFT_BOTTOM, format!("newest: the {} smallest is ${}$", ordinal(k), num(*x, 2)), ESTIMATE).key("kth"));
            }
        }
        self.look.labels_b.place(f, p.rect, lay.small, LEADERS_B, labels);
    }

    /// The urns: the share of red in each of the first few, against the draws made (on a
    /// scale of ratios), up to the film's time.
    fn draw_urns(&mut self, f: &mut Frame, lay: &Layout) {
        let Some(u) = self.run.urns.as_ref() else { return };
        let top = draws_y(DRAWS as f64);
        let p = Plot::new(lay.b, X_RANGE, [0.0, top]);
        let title = if lay.narrow {
            format!("urns begun with {} red, {} blue", u.red, u.blue)
        } else {
            format!("urns begun with {} red and {} blue balls: a ball drawn goes back with one more of its colour", u.red, u.blue)
        };
        self.frame_b(f, lay, &p, &title);
        self.look.axes_b[0].x(f, &p, X_RANGE, "the share of red in an urn", lay.small);
        // the draws, up the side (a scale of ratios of draws + 1)
        let (min, max) = p.rect;
        line_of(f, AXES, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(0.8));
        for t in [0usize, 1, 10, 100, 1000] {
            let y = p.px_y(draws_y(t as f64));
            line_of(f, AXES, Vec2::new(min.x - 4.0, y), Vec2::new(min.x, y), 1.0, pal::DIM.a(0.8));
            f.text_px(Vec2::new(min.x - 6.0, y), num_count(t), lay.small, pal::DIM, Align2::RIGHT_CENTER);
        }
        f.text_px(Vec2::new(min.x - 30.0, min.y - 6.0), "draws", lay.small, pal::DIM, Align2::LEFT_BOTTOM);
        let now = self.run.film.at();
        let marks = checkpoints(DRAWS);
        let upto = match marks.iter().position(|&t| t as f64 > now) {
            Some(0) => 0.0,
            Some(j) => (j - 1) as f64 + (now - marks[j - 1] as f64) / (marks[j] - marks[j - 1]) as f64,
            None => (marks.len() - 1) as f64,
        };
        let total = |t: usize| (u.red + u.blue) as f64 + t as f64;
        for history in &u.histories {
            let pts: Vec<(f64, f64)> = marks.iter().map(|&t| ((u.red + history[t]) as f64 / total(t), draws_y(t as f64))).collect();
            p.reveal(f, STORY_LINES, &pts, upto, false, 150, 1.1, DATA.a(0.55));
        }
        // now
        let y_now = draws_y(now);
        line_of(f, STORY_MORE, p.at(X_RANGE[0], y_now), p.at(X_RANGE[1], y_now), 1.0, pal::WHITE.a(0.35));
        let start = u.red as f64 / (u.red + u.blue) as f64;
        dot_at(f, DOT_MARKS, p.at(start, 0.0), 8.0, pal::WHITE.a(0.8));
        let labels = vec![Label::new(p.at(X_RANGE[1], y_now) + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, format!("after {} draws", num_count(u.t)), pal::WHITE.a(0.8)).key("now")];
        self.look.labels_b.place(f, p.rect, lay.small, LEADERS_B, labels);
    }

    /// The tie's binomial: how many of the n numbers fall below p, with k or more lit.
    fn draw_binomial(&mut self, f: &mut Frame, lay: &Layout) {
        let (n, k) = (self.setup.n(), self.setup.k());
        let top = if self.look.top.shown.len() < 2 { 1.0 } else { self.look.top.get(1) as f64 };
        let p = Plot::new(lay.b, [-0.5, n as f64 + 0.5], [0.0, top.max(1e-6)]);
        let title = if lay.narrow { format!("how many of the {n} fall below $p$") } else { format!("how many of the {n} numbers fall below $p$: the binomial $({n}, p)$") };
        self.frame_b(f, lay, &p, &title);
        let goal = self.goals().top[1] as f64;
        self.look.axes_b[0].x(f, &p, p.x, "how many below $p$", lay.small);
        self.look.axes_b[1].y(f, &p, [0.0, goal], "chance", lay.small);
        let heights = self.look.bars_b.heights();
        p.pmf(f, self.look.bars_b.first(), &heights, |c| c >= k as i64, TRUTH.a(0.28), ALARM.a(0.6));
        // the newest run's count, under its bar (two slots in turn)
        for place in self.run.shown.two() {
            let (found, alpha) = match place {
                Some((Item::Numbers(v), seen)) => (Some(v.iter().filter(|x| **x <= self.p).count()), seen),
                _ => (None, 0.0),
            };
            let at = match found {
                Some(c) if alpha > 0.0 => p.at(c as f64, 0.0) + Vec2::new(0.0, -6.0),
                _ => AWAY,
            };
            dot_at(f, DOT_NEW, at, 9.0, pal::WHITE.a(0.8 * alpha));
        }
        let v = at_least(k, n, self.p);
        let x = (k as f64 + n as f64) * 0.5;
        let hx = heights.get(k).copied().unwrap_or(0.0);
        let labels = vec![Label::new(p.at(x, hx.min(top)) + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, format!("{k} or more below $p$: ${}$", num_sig(v, 3)), ALARM.mix(pal::WHITE, 0.3)).key("tie b")];
        self.look.labels_b.place(f, p.rect, lay.small, LEADERS_B, labels);
    }

    /// The walks: the newest few, the newest drawn as it goes; and along the top, the
    /// steps on which the newest is ahead.
    fn draw_walks(&mut self, f: &mut Frame, lay: &Layout) {
        let len = self.setup.len();
        let reach = (2.6 * (len as f64).sqrt()).ceil();
        let p = Plot::new(lay.b, [0.0, len as f64], [-reach, reach]);
        let title = if lay.narrow { format!("fair walks of {} steps", num_count(len)) } else { format!("fair walks of {} steps: up one on heads, down one on tails", num_count(len)) };
        self.frame_b(f, lay, &p, &title);
        self.look.axes_b[0].x(f, &p, p.x, "steps", lay.small);
        self.look.axes_b[1].y(f, &p, p.y, "position", lay.small);
        line_of(f, MARKS, p.at(0.0, 0.0), p.at(len as f64, 0.0), 1.2, pal::WHITE.a(0.45));
        let share = self.run.shown.share as f64;
        let columns = (p.width().max(1.0).ceil() as usize).min(8192);
        let mut slots: Vec<Option<(usize, Vec<f64>, usize)>> = vec![None; SLOTS];
        for (s, age, item) in self.run.shown.each() {
            if let Item::Walk(pos, ahead) = item {
                if age < WALKS_SHOWN {
                    slots[s] = Some((age, pos.iter().map(|v| *v as f64).collect(), *ahead));
                }
            }
        }
        // (in the order of their slots, so that each walk keeps its place in the batch; the
        // older ones are faint enough for the newest to show through)
        for slot in &slots {
            match slot {
                Some((age, values, _)) => {
                    let (upto, color, width) = if *age == 0 {
                        (share * len as f64, DATA, 1.8)
                    } else {
                        (f64::INFINITY, DATA.mix(pal::DIM, 0.4).a(0.55 * (1.0 - *age as f32 / WALKS_SHOWN as f32)), 1.1)
                    };
                    p.envelope(f, STORY_LINES, values, |i| i as f64, upto, width, color);
                }
                None => away_line(f, STORY_LINES, 2 * columns),
            }
        }
        // along the top: the newest walk's steps ahead, as far as it has been drawn
        let mut labels = Vec::new();
        if let Some(Item::Walk(pos, ahead)) = self.run.shown.newest() {
            let (min, max) = p.rect;
            let upto = (share * len as f64).floor() as usize;
            let band = (min.y + 2.0, min.y + 8.0);
            let mut run_start: Option<usize> = None;
            for t in 0..=upto.min(len) {
                let on = t < upto.min(len) && pos[t] + pos[t + 1] > 0;
                match (on, run_start) {
                    (true, None) => run_start = Some(t),
                    (false, Some(s)) => {
                        plot::fill(f, (Vec2::new(p.px_x(s as f64), band.0), Vec2::new(p.px_x(t as f64), band.1)), ESTIMATE.a(0.85));
                        run_start = None;
                    }
                    _ => {}
                }
            }
            let words = if share >= 1.0 { format!("yellow: the newest walk ahead, {} % of its steps", percent(*ahead as f64 / len as f64)) } else { "yellow: the newest walk ahead".to_string() };
            labels.push(Label::new(Vec2::new(max.x - 4.0, band.1 + 4.0), Align2::RIGHT_TOP, words, ESTIMATE).key("ahead"));
        }
        self.look.labels_b.place(f, p.rect, lay.small, LEADERS_B, labels);
    }
}

impl Scene for BetaScene {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.run.running || self.run.film.playing || self.look.moving || self.run.shown.share < 1.0 || self.held || self.look.labels_a.gliding() || self.look.labels_b.gliding()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("green dots: drag (the mean on the axis, the count on its ruler, a point of the map)    blue dot: drag $p$    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(ui, r"A distribution of a number between 0 and 1, most often a chance or a share that is not known. Its density is in proportion to $x^{a-1}(1-x)^{b-1}$: $a$ shapes it near 0 and $b$ near 1. The chart on top is the distribution itself. The chart under it is one of six faces of it, most of them a mechanism run by chance whose results (cyan) pile up under the curve.");
        ui::equation(ui, r"f(x) = \frac{x^{a-1}(1-x)^{b-1}}{B(a, b)}, \qquad 0 < x < 1");
        ui::note(ui, r"$B(a, b)$ is the number that makes the area 1. The mean is $m = a/(a + b)$ and the variance $m(1 - m)/(a + b + 1)$: the larger the count $a + b$, the tighter it is round its mean.");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The face below");
        let names: Vec<&str> = STORIES.iter().map(|s| s.tab()).collect();
        let mut which = self.setup.story.index();
        if ui::choice(ui, &names, &mut which) {
            self.choose(STORIES[which]);
        }
        match self.setup.story {
            Story::Shapes => {
                let (mut a, mut b) = (self.setup.a as f32, self.setup.b as f32);
                let changed = ui::slider_log(ui, "$a$", &mut a, SHAPE[0] as f32..=SHAPE[1] as f32) | ui::slider_log(ui, "$b$", &mut b, SHAPE[0] as f32..=SHAPE[1] as f32);
                if changed {
                    self.set_shapes(a as f64, b as f64);
                }
                ui::note(ui, "Or drag on the picture: the green dot on the map, the mean's dot on the axis, the count's dot on its ruler.");
            }
            Story::Belief => {
                let (mut n, mut h) = (self.setup.tries(), self.setup.successes());
                let changed = ui::slider_int(ui, "tries $n$", &mut n, 0..=TRIES_MOST) | ui::slider_int(ui, "successes $h$", &mut h, 0..=n);
                if changed {
                    let h = h.min(n);
                    self.set_shapes((h + 1) as f64, (n - h + 1) as f64);
                }
                ui::note(ui, r"From a flat start, $h$ successes in $n$ tries make the belief $\mathrm{Beta}(h + 1, n - h + 1)$.");
            }
            Story::Order | Story::Tie => {
                let (mut n, mut k) = (self.setup.n(), self.setup.k());
                let changed = ui::slider_int(ui, "numbers $n$", &mut n, 1..=ORDER_MOST) | ui::slider_int(ui, "the $k$-th smallest", &mut k, 1..=n);
                if changed {
                    let k = k.max(1).min(n);
                    self.set_shapes(k as f64, (n + 1 - k) as f64);
                }
                if self.setup.story == Story::Tie {
                    let mut p = self.p as f32;
                    if ui::slider(ui, "$p$", &mut p, 0.0..=1.0) {
                        self.p = p as f64;
                    }
                }
                ui::note(ui, r"The $k$-th smallest of $n$ is $\mathrm{Beta}(k, n - k + 1)$.");
            }
            Story::Urn => {
                let (mut red, mut blue) = (self.setup.a as usize, self.setup.b as usize);
                let changed = ui::slider_int(ui, "red balls at the start", &mut red, 1..=BALLS_MOST - 1) | ui::slider_int(ui, "blue balls at the start", &mut blue, 1..=BALLS_MOST - 1);
                if changed {
                    self.set_shapes(red as f64, blue.min(BALLS_MOST - red) as f64);
                }
                ui::note(ui, r"Begun with $a$ red and $b$ blue balls, the share of red settles in each urn, and the shares settled on are spread as $\mathrm{Beta}(a, b)$.");
                ui::note(ui, r"The same spread comes from a share of a random total: $X/(X + Y)$, with $X$ and $Y$ independent gamma amounts of shapes $a$ and $b$ and one rate, is $\mathrm{Beta}(a, b)$, whatever the rate.");
            }
            Story::Walk => {
                let words: Vec<String> = STEPS.iter().map(|s| format!("{} steps", num_count(*s))).collect();
                let labels: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
                let mut k = self.setup.steps.min(STEPS.len() - 1);
                if ui::choice(ui, &labels, &mut k) {
                    self.setup.steps = k;
                    self.restart();
                }
                ui::note(ui, r"The share of the time a long fair walk spends above 0 is, in the limit, spread as $\mathrm{Beta}(\tfrac12, \tfrac12)$. A step counts as ahead when the walk is never below 0 along it (its two ends are never both 0), so each step is ahead or behind.");
            }
        }
        ui::checkbox(ui, &mut self.bell, "the bell with the same mean and standard deviation (orange)");
        if self.setup.story != Story::Shapes && ui::buttons(ui, &["new draws"]).is_some() {
            self.seed = self.seed.wrapping_add(1);
            self.restart();
        }

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, r"green: the distribution, $\mathrm{Beta}(a, b)$; shaded, its middle 95 %; thin, others with the same mean (drag the green dots)"),
                (pal::WHITE, "white: its mean (solid line) and median (dashed), the dot on the curve its peak; on the map, the line of the same mean"),
                (DATA, "cyan: values the face below has made, piling up under the curve"),
                (ESTIMATE, "yellow: what is picked out of each run (the chances kept, the $k$-th smallest, the time ahead)"),
                (ASSUMED, "purple: chances drawn from the flat start and not kept"),
                (ALARM, "pink: equal areas, the beta's and the binomial's"),
                (pal::BLUE, "blue: the value $p$ of the binomial face (drag it)"),
                (OTHER, "orange: the bell with the same mean and standard deviation; on the map, the line of the same count"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Count:", r"$a + b$ (some books call it the precision or the concentration). The larger it is, the narrower the distribution: from a flat start, $h$ successes and $t$ failures give $\mathrm{Beta}(1 + h, 1 + t)$, a count of $h + t + 2$.");
        ui::term(ui, "Median, peak:", "the value with half below it; where the density is highest (also called the mode).");
        ui::term(ui, "Middle 95 %:", "the values between the 2.5 % and the 97.5 % points.");
        ui::term(ui, "Uniform:", r"every value between 0 and 1 as likely as every other: $\mathrm{Beta}(1, 1)$.");
        ui::term(ui, "Beta-binomial:", "a binomial count whose chance is itself drawn from a beta: it spreads more than a binomial count with the same mean (for two or more tries). The red balls drawn from an urn are one.");
        ui::term(ui, "Arcsine law:", r"$\mathrm{Beta}(\tfrac12, \tfrac12)$, named after its cumulative curve $\tfrac{2}{\pi} \arcsin \sqrt{x}$.");
        ui::term(ui, "Dirichlet:", "several shares adding up to 1; each share alone is a beta.");
        ui::term(ui, "Largest entropy:", r"of all densities on 0 to 1 with given means of $\ln x$ and $\ln(1 - x)$, the beta has the largest entropy.");

        ui::section(ui, "Numbers");
        let (a, b) = (self.setup.a, self.setup.b);
        let m = self.marks(a, b);
        ui::readout(ui, "the distribution", format!("${}$", beta_name(a, b)));
        ui::readout(ui, "mean", num_sig(m.mean, 3));
        ui::readout(ui, "median", num_sig(m.median, 3));
        ui::readout(ui, "peak", m.peak.map_or("none inside".to_string(), |x| num_sig(x, 3)));
        ui::readout(ui, "standard deviation", num_sig(m.sd, 3));
        ui::readout(ui, "middle 95 %", format!("{} to {}", num_sig(m.band.0, 3), num_sig(m.band.1, 3)));
        if let Some(s) = Law::skewness(&beta(a, b)) {
            ui::readout(ui, "skewness", num_sig(s, 3));
        }
        if self.bell {
            ui::readout(ui, "largest gap from the bell", num_sig(self.bell_gap(), 2));
        }
        if self.setup.story == Story::Tie {
            let (n, k) = (self.setup.n(), self.setup.k());
            ui::readout(ui, "both chances", num_sig(kth_below(k, n, self.p), 3));
            let (lo, hi) = exact_limits(k, n);
            ui::readout(ui, &format!("exact 95 % limits from {k} successes in {n}"), format!("{} to {}", num_sig(lo, 3), num_sig(hi, 3)));
            ui::note(ui, r"The lower limit is the 2.5 % point of the beta drawn, $\mathrm{Beta}(k, n - k + 1)$; the upper, the 97.5 % point of $\mathrm{Beta}(k + 1, n - k)$.");
        }
        ui::see_also(
            ui,
            &[
                ("bayes", "a beta belief about a coin, updated toss by toss"),
                ("uniform", "the uniform numbers the order is made of"),
                ("gamma", "a share of two gammas is a beta"),
                ("bernoulli", "binomial counts, and the beta-binomial"),
                ("conjugate", "why a beta prior stays a beta"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        if !tiny && !lay.compact {
            plot::hold(f, &LINES, &[MARKS], &[DOT_MARKS, DOT_CHANCES, DOT_ORDER, DOT_NEW]);
            self.buttons(f, &lay);
            self.handles(f, &lay);
        } else {
            self.held = false;
        }
        self.setup.work(&mut self.run, f.dt, f.real_dt);
        let goals = self.goals();
        let snap = self.canvas != Some(lay.view) || self.look.shapes.shown.is_empty();
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.look.follow(&goals, f.real_dt, snap);
        // (what the hand moves is drawn where the hand puts it)
        if self.held {
            self.look.shapes.snap(&goals.shapes);
            let mut fades = self.look.fades.shown.clone();
            if fades.len() == 3 {
                fades[2] = goals.fades[2];
                self.look.fades.snap(&fades);
            }
        }
        if tiny {
            return;
        }
        if lay.compact {
            let (a, b) = (self.setup.a, self.setup.b);
            let m = self.marks(a, b);
            let x = 8.0;
            let mut y = f.top_inset + 8.0;
            for line in [format!("${}$", beta_name(a, b)), format!("mean ${}$", num_sig(m.mean, 3)), format!("standard deviation ${}$", num_sig(m.sd, 3))] {
                f.text_px(Vec2::new(x, y), line, lay.small, pal::TEXT, Align2::LEFT_TOP);
                y += lay.small + 6.0;
            }
            return;
        }
        self.draw_top(f, &lay);
        match self.setup.story {
            Story::Shapes => self.draw_map(f, &lay),
            Story::Belief => self.draw_belief(f, &lay),
            Story::Order => self.draw_order(f, &lay),
            Story::Urn => self.draw_urns(f, &lay),
            Story::Tie => self.draw_binomial(f, &lay),
            Story::Walk => self.draw_walks(f, &lay),
        }
        let note = self.note();
        let (min, max) = lay.note;
        wrapped_px(f, min + Vec2::new(4.0, 6.0), max.x - min.x - 8.0, &note, lay.small, pal::DIM.mix(pal::TEXT, 0.35));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::laws::{expect, integrate, Dirichlet};

    /// An experiment as its button sets it up, run to its end.
    fn run(k: usize) -> BetaScene {
        let mut s = BetaScene::create();
        s.set_up(k);
        let setup = s.setup;
        setup.finish(&mut s.run);
        s
    }

    /// The largest gap between a sample's cumulative curve and a continuous one.
    fn ks(values: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len() as f64;
        v.iter().enumerate().map(|(i, &x)| (cdf(x) - i as f64 / n).abs().max((cdf(x) - (i + 1) as f64 / n).abs())).fold(0.0, f64::max)
    }

    /// The largest gap between a sample of whole numbers' cumulative curve and a count's,
    /// whose chances of 0, 1, 2, ... are `chances`.
    fn ks_count(values: &[usize], chances: &[f64]) -> f64 {
        let n = values.len() as f64;
        let mut counts = vec![0usize; chances.len()];
        for &v in values {
            if let Some(c) = counts.get_mut(v) {
                *c += 1;
            }
        }
        let (mut seen, mut want, mut most) = (0.0, 0.0, 0.0f64);
        for (c, p) in counts.iter().zip(chances) {
            seen += *c as f64 / n;
            want += p;
            most = most.max((seen - want).abs());
        }
        most
    }

    /// The gap a sample of n from the law itself stays under in 999 samples of 1000 (the
    /// Kolmogorov distribution's 99.9 % point, 1.95, over √n).
    fn ks_bound(n: usize) -> f64 {
        1.95 / (n as f64).sqrt()
    }

    fn sig(v: f64, figures: usize) -> String {
        num_sig(v, figures)
    }

    /// The captions of the "things to try", held to account.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // the gallery: Beta(2, 5), its peak, median and mean apart; Beta(30, 30) near a bell
        let s = run(0);
        assert_eq!((s.setup.story, s.setup.a, s.setup.b), (Story::Shapes, 2.0, 5.0));
        let m = marks_of(2.0, 5.0);
        assert_eq!(m.peak, Some(0.2));
        assert_eq!([sig(m.median, 3), sig(m.mean, 3)], ["0.264", "0.286"]);
        assert!(m.peak.unwrap_or(1.0) < m.median && m.median < m.mean);
        let g = bell_gap(30.0, 30.0);
        assert!(sig(g, 2) == "0.0023" && g < 0.0023 + 5e-5, "{g}");
        assert_eq!(shape_words(1.0, 1.0), "flat");
        assert!(shape_words(0.5, 0.5) == "piled up at both ends" && shape_words(0.5, 3.0) == "piled up against 0" && shape_words(5.0, 5.0).ends_with("symmetric"));

        // the same mean: counts 4, 12, 100 at mean 0.25; standard deviations 0.19, 0.12,
        // 0.043; Beta(3, 9) from 2 of 10; 2 000 kept averaging 0.250, 25 % next-toss successes
        let s = run(1);
        assert_eq!((s.setup.story, s.setup.a, s.setup.b, s.setup.tries(), s.setup.successes()), (Story::Belief, 3.0, 9.0, 10, 2));
        assert_eq!(s.ghosts, [4.0, 100.0]);
        let sds: Vec<String> = [4.0, 12.0, 100.0].iter().map(|&c| ghost_shapes(0.25, c)).map(|(a, b)| sig(variance_of(a, b).sqrt(), 2)).collect();
        assert_eq!(sds, ["0.19", "0.12", "0.043"]);
        assert_eq!(ghost_shapes(mean_of(3.0, 9.0), 100.0), (25.0, 75.0));
        assert_eq!(s.run.values.len(), KEPT);
        let mean = s.run.values.iter().sum::<f64>() / KEPT as f64;
        assert_eq!(sig(mean, 3), "0.250");
        assert_eq!(percent(s.run.hits as f64 / KEPT as f64), "25");
        assert_eq!(mean_of(3.0, 9.0), (2.0 + 1.0) / (10.0 + 2.0));

        // the k-th of n: Beta(3, 8), mean 3/11 = 0.273, these runs 0.272; its 6.7 % and 56 % points
        let s = run(2);
        assert_eq!((s.setup.n(), s.setup.k(), s.setup.a, s.setup.b), (10, 3, 3.0, 8.0));
        assert_eq!(s.run.values.len(), RUNS);
        let mean = s.run.values.iter().sum::<f64>() / RUNS as f64;
        assert_eq!((sig(3.0 / 11.0, 3), sig(mean, 3)), ("0.273".to_string(), "0.272".to_string()));
        let (lo, hi) = band(3.0, 8.0);
        assert_eq!((num(100.0 * lo, 1), num(100.0 * hi, 0)), ("6.7".to_string(), "56".to_string()));

        // the urns: 1 red and 1 blue, 1 000 draws; exact gaps 0.083, 0.0098, 0.0010; 334 times the variance
        let s = run(3);
        let u = s.run.urns.as_ref().expect("urns");
        assert_eq!((u.red, u.blue, u.t, u.reds.len()), (1, 1, DRAWS, URNS));
        assert_eq!([sig(urn_gap(1.0, 1.0, 10), 2), sig(urn_gap(1.0, 1.0, 100), 2), sig(urn_gap(1.0, 1.0, 1000), 2)], ["0.083", "0.0098", "0.0010"]);
        let bb = Law::variance(&BetaBinomial { n: 1000, a: 1.0, b: 1.0 }).unwrap_or(0.0);
        let bin = Law::variance(&Dist::Binomial { n: 1000, p: 0.5 }).unwrap_or(1.0);
        assert!((bb / bin - 334.0).abs() < 1e-9 && ((1.0 + 1.0 + 1000.0) / (1.0 + 1.0 + 1.0) - 334.0f64).abs() < 1e-12, "{}", bb / bin);

        // the tie: both 0.617 at p = 0.3, the same runs; the exact limits 0.067 and 0.652
        let s = run(4);
        assert_eq!((s.setup.n(), s.setup.k(), s.p), (10, 3, 0.3));
        let (beta_side, binomial_side) = (kth_below(3, 10, 0.3), at_least(3, 10, 0.3));
        assert!((beta_side - binomial_side).abs() < 1e-14 && sig(beta_side, 3) == "0.617", "{beta_side} {binomial_side}");
        let (below, at_least_k) = tallies(&s.run.runs, 3, 0.3);
        assert_eq!((s.run.runs.len(), below, at_least_k), (RUNS, 2469, 2469));
        let (lo, hi) = exact_limits(3, 10);
        assert_eq!((sig(lo, 2), sig(hi, 3)), ("0.067".to_string(), "0.652".to_string()));
        // (what the limits are: where 3 or more, and 3 or fewer, have chance 2.5 %)
        assert!((at_least(3, 10, lo) - 0.025).abs() < 1e-10 && (1.0 - at_least(4, 10, hi) - 0.025).abs() < 1e-10);

        // the walks: 41 % at the ends, 13 % in the middle; the limit's 41 % and 13 %; the gap 0.018,
        // which is the chance of never being ahead
        let s = run(5);
        assert_eq!((s.setup.len(), s.run.ahead.len()), (2000, RUNS));
        let (ends, middle) = walk_shares(&s.run.ahead, 2000);
        assert_eq!((percent(ends), percent(middle)), ("41".to_string(), "13".to_string()));
        let limit_ends = 2.0 * arcsine_cdf(0.1);
        let limit_middle = arcsine_cdf(0.6) - arcsine_cdf(0.4);
        assert_eq!((percent(limit_ends), percent(limit_middle)), ("41".to_string(), "13".to_string()));
        let gap = walk_gap(1000);
        assert!(sig(gap, 2) == "0.018" && (gap - level_chances(1000)[1000]).abs() < 1e-12 && (walk_law(1000)[0] - gap).abs() < 1e-12, "{gap}");
    }

    /// The mean, the variance and the peak are what the density says, added up; the band
    /// holds 95 %; and the shapes have the names they are given.
    #[test]
    fn the_formulas_agree_with_the_density() {
        for (a, b) in [(2.0, 5.0), (0.5, 0.5), (0.5, 3.0), (3.0, 0.5), (1.0, 1.0), (30.0, 30.0), (1.0, 3.0), (25.0, 75.0), (0.1, 0.1), (100.0, 100.0), (0.1, 100.0)] {
            let d = beta(a, b);
            let pdf = |x: f64| Law::density(&d, x);
            // (the library's integral over the law, which splits the range at its quantiles and
            // reaches into an end where the density rises without limit)
            let total = expect(&d, |_| 1.0);
            let mean = expect(&d, |x| x);
            let var = expect(&d, |x| (x - mean) * (x - mean));
            let tol = if a < 1.0 || b < 1.0 { 1e-7 } else { 1e-9 };
            assert!((total - 1.0).abs() < tol, "{a} {b}: area {total}");
            assert!((mean - mean_of(a, b)).abs() < tol && (var - variance_of(a, b)).abs() < tol * (1.0 + var), "{a} {b}: {mean} {var}");
            let (lo, hi) = band(a, b);
            // (the top end from its own side: Beta(0.1, 0.1)'s is 1 − 8.459e-14, which a double
            // can hold only to within 1e-16, a thousandth of its distance from 1)
            assert!((Law::cdf(&d, lo) - 0.025).abs() < 1e-7 && (Law::survival(&d, hi) - 0.025).abs() < 1e-5, "{a} {b}: {lo} {hi}");
            if let Some(x) = peak_of(a, b) {
                // the highest point of the density on a fine grid
                let best = (1..10_000).map(|i| i as f64 / 10_000.0).fold((0.0, 0.0), |acc, x| if pdf(x) > acc.1 { (x, pdf(x)) } else { acc });
                assert!((best.0 - x).abs() < 2e-4, "{a} {b}: peak {x} against {}", best.0);
            }
            let m = marks_of(a, b);
            assert!([m.mean, m.median, m.sd, m.band.0, m.band.1, m.top].iter().all(|v| v.is_finite()) && m.top > 0.0, "{a} {b}: {m:?}");
        }
        // only where both exceed 1 is there a peak inside
        assert!(peak_of(1.0, 3.0).is_none() && peak_of(0.5, 0.5).is_none() && peak_of(1.5, 1.5) == Some(0.5));
        // the gallery's names
        for (name, a, b) in GALLERY {
            let words = shape_words(a, b);
            let fits = match name {
                "flat" => words == "flat",
                "both ends" => words == "piled up at both ends",
                "one end" => words.starts_with("piled up against"),
                "symmetric" | "near a bell" => words.ends_with("symmetric"),
                _ => words.starts_with("one hump"),
            };
            assert!(fits, "{name}: {words}");
        }
        assert_eq!(shape_words(1.0, 4.0), "highest at 0, falling to 1");
        assert_eq!(shape_words(4.0, 1.0), "rising to its highest at 1");
        // the bell's gap, against a dense grid without the search
        for (a, b) in [(30.0, 30.0), (2.0, 5.0), (0.5, 0.5)] {
            let d = beta(a, b);
            let (m, sd) = (mean_of(a, b), variance_of(a, b).sqrt());
            let grid = (0..=200_000).map(|i| i as f64 / 200_000.0).map(|x| (Law::cdf(&d, x) - normal_cdf((x - m) / sd)).abs()).fold(0.0, f64::max);
            let g = bell_gap(a, b);
            assert!(g >= grid - 1e-12 && g - grid < 1e-6, "{a} {b}: {g} against {grid}");
        }
    }

    /// The k-th smallest below p is at least k below p: the beta's cumulative curve is the
    /// binomial's upper tail, at every setting, and in every run the two happen together.
    #[test]
    fn the_tie_with_the_binomial_is_exact() {
        for n in [1usize, 2, 5, 10, 17, 40] {
            for k in 1..=n {
                for p in [0.0, 0.01, 0.2, 0.3, 0.5, 0.77, 0.999, 1.0] {
                    let (x, y) = (kth_below(k, n, p), at_least(k, n, p));
                    assert!((x - y).abs() < 1e-12, "{k} of {n} at {p}: {x} against {y}");
                }
            }
        }
        let mut s = BetaScene::create();
        s.set_up(4);
        let setup = s.setup;
        setup.finish(&mut s.run);
        for p in [0.05, 0.3, 0.5, 0.9] {
            for k in [1usize, 3, 10] {
                let together = s.run.runs.iter().all(|r| (r[k - 1] <= p) == (r.iter().filter(|v| **v <= p).count() >= k));
                assert!(together, "{k} at {p}");
            }
        }
        // the exact limits at the ends: no success, every one a success
        assert_eq!(exact_limits(0, 10).0, 0.0);
        assert_eq!(exact_limits(10, 10).1, 1.0);
        assert!((at_least(1, 10, exact_limits(0, 10).1) - 0.975).abs() < 1e-10);
    }

    /// Each mechanism gives the beta it is said to: the k-th smallest of n uniform numbers
    /// (and of any continuous law, through its cumulative curve), the chances kept after
    /// their tosses, the urns' shares, the walks' shares.
    #[test]
    fn the_mechanisms_give_their_betas() {
        // the order
        for (k, n) in [(3usize, 10usize), (1, 1), (1, 5), (5, 5), (5, 9), (20, 40)] {
            let mut rng = Rng::new(7 + k as u64 * 31 + n as u64);
            let values: Vec<f64> = (0..4000).map(|_| sorted_uniforms(&mut rng, n)[k - 1]).collect();
            let d = beta(k as f64, (n - k + 1) as f64);
            let gap = ks(&values, |x| Law::cdf(&d, x));
            assert!(gap < ks_bound(4000), "{k} of {n}: {gap}");
        }
        // the 3rd smallest of 10 exponential waits, through the exponential's cumulative curve
        let mut rng = Rng::new(11);
        let e = Dist::Exponential { rate: 2.0 };
        let values: Vec<f64> = (0..4000)
            .map(|_| {
                let mut v: Vec<f64> = (0..10).map(|_| e.sample(&mut rng)).collect();
                v.sort_by(f64::total_cmp);
                Law::cdf(&e, v[2])
            })
            .collect();
        let d = beta(3.0, 8.0);
        assert!(ks(&values, |x| Law::cdf(&d, x)) < ks_bound(4000));
        // the belief: kept chances are Beta(h + 1, n − h + 1); one in n + 1 is kept; the next
        // toss succeeds for (h + 1)/(n + 2) of them
        for (h, n) in [(2usize, 10usize), (0, 0), (0, 5), (5, 5), (7, 20)] {
            let setup = Setup { story: Story::Belief, a: (h + 1) as f64, b: (n - h + 1) as f64, steps: 0 };
            let mut r = Run::new(5 + h as u64 + 100 * n as u64);
            setup.finish(&mut r);
            assert_eq!(r.values.len(), KEPT);
            let d = beta((h + 1) as f64, (n - h + 1) as f64);
            let gap = ks(&r.values, |x| Law::cdf(&d, x));
            assert!(gap < ks_bound(KEPT), "{h} of {n}: {gap}");
            let kept = KEPT as f64 / r.made as f64;
            let sd = (1.0 / (n + 1) as f64 * (1.0 - 1.0 / (n + 1) as f64) / r.made as f64).sqrt();
            assert!((kept - 1.0 / (n + 1) as f64).abs() < 4.0 * sd + 1e-12, "{h} of {n}: kept {kept}");
            let rule = (h + 1) as f64 / (n + 2) as f64;
            let hits = r.hits as f64 / KEPT as f64;
            assert!((hits - rule).abs() < 4.0 * (rule * (1.0 - rule) / KEPT as f64).sqrt(), "{h} of {n}: {hits} against {rule}");
        }
        // the urns: the red drawn is beta-binomial exactly, and the shares near the beta
        for (red, blue) in [(1u32, 1u32), (2, 3), (5, 1)] {
            let mut u = Urns::new(red, blue, 3);
            u.advance_to(DRAWS);
            let law = BetaBinomial { n: DRAWS as u32, a: red as f64, b: blue as f64 };
            let reds: Vec<usize> = u.reds.iter().map(|&r| r as usize).collect();
            let chances: Vec<f64> = (0..=DRAWS).map(|r| Law::density(&law, r as f64)).collect();
            let gap = ks_count(&reds, &chances);
            assert!(gap < ks_bound(URNS), "{red} {blue}: {gap}");
            let d = beta(red as f64, blue as f64);
            assert!(ks(&u.shares(), |x| Law::cdf(&d, x)) < ks_bound(URNS) + urn_gap(red as f64, blue as f64, DRAWS));
            // the drawn urns' histories end where the urns are, and only ever gain a red ball or keep
            for (i, h) in u.histories.iter().enumerate() {
                assert!(h.len() == DRAWS + 1 && h[DRAWS] == u.reds[i] && h.windows(2).all(|w| w[1] == w[0] || w[1] == w[0] + 1));
            }
        }
        // the walks: the shares against the exact law
        for len in STEPS {
            let n = len / 2;
            let mut rng = Rng::new(len as u64);
            let ahead: Vec<usize> = (0..4000).map(|_| walk(&mut rng, len).1 / 2).collect();
            let gap = ks_count(&ahead, &walk_law(n));
            assert!(gap < ks_bound(4000), "{len}: {gap}");
        }
    }

    /// The walks' exact law, by counting every walk of 12 steps; and the steps ahead are
    /// always even.
    #[test]
    fn the_walk_law_is_exact() {
        let len = 12;
        let n = len / 2;
        let mut counts = vec![0u64; n + 1];
        for bits in 0u32..(1 << len) {
            let (mut s, mut ahead) = (0i32, 0usize);
            for t in 0..len {
                let next = s + if bits >> t & 1 == 1 { 1 } else { -1 };
                if s + next > 0 {
                    ahead += 1;
                }
                s = next;
            }
            assert_eq!(ahead % 2, 0);
            counts[ahead / 2] += 1;
        }
        let law = walk_law(n);
        for k in 0..=n {
            assert!((counts[k] as f64 / 4096.0 - law[k]).abs() < 1e-15, "{k}: {} against {}", counts[k], law[k]);
        }
        for n in [10usize, 50, 300, 1000] {
            assert!((walk_law(n).iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!((walk_gap(n) - level_chances(n)[n]).abs() < 1e-12, "{n}");
        }
        // the gap shrinks like one over the root of the length
        assert!(walk_gap(50) > walk_gap(300) && walk_gap(300) > walk_gap(1000));
        // the bins: equal groups of shares, each centred on its group, together exactly the shares
        for len in STEPS {
            let n = len / 2;
            let g = walk_group(n);
            assert_eq!((n + 1) % g, 0);
            let setup = Setup { story: Story::Walk, a: 0.5, b: 0.5, steps: STEPS.iter().position(|s| *s == len).unwrap_or(0) };
            let (lo, w, bins) = setup.bins();
            assert!((30..=90).contains(&bins) || g == 1);
            assert!((lo + 0.5 / n as f64).abs() < 1e-15 && (lo + w * bins as f64 - (1.0 + 0.5 / n as f64)).abs() < 1e-12);
            assert!(lo >= X_RANGE[0] && lo + w * bins as f64 <= X_RANGE[1], "{len}");
        }
    }

    /// Its relatives: a share of two gammas of one rate, one share of a Dirichlet, and the
    /// largest entropy for its means of ln x and ln(1 − x).
    #[test]
    fn its_relatives() {
        let mut rng = Rng::new(2024);
        for (a, b) in [(2.0, 3.0), (0.5, 0.5), (7.0, 1.5)] {
            let (x, y) = (Dist::Gamma { shape: a, rate: 3.0 }, Dist::Gamma { shape: b, rate: 3.0 });
            let shares: Vec<f64> = (0..4000)
                .map(|_| {
                    let (u, v) = (x.sample(&mut rng), y.sample(&mut rng));
                    u / (u + v)
                })
                .collect();
            let d = beta(a, b);
            assert!(ks(&shares, |v| Law::cdf(&d, v)) < ks_bound(4000), "{a} {b}");
        }
        let dir = Dirichlet::new(&[2.0, 3.0, 4.5]);
        let first: Vec<f64> = (0..4000).map(|_| dir.sample(&mut rng)[0]).collect();
        let d = beta(2.0, 7.5);
        assert!(ks(&first, |v| Law::cdf(&d, v)) < ks_bound(4000));
        // the largest entropy: q = p (1 + e g), with g a polynomial that keeps the area and
        // both means of ln x and ln(1 − x), has less entropy than p, by exactly the
        // Kullback–Leibler divergence of q from p (ln p is a line in ln x and ln(1 − x))
        for (a, b) in [(2.0, 5.0), (0.5, 0.5), (3.0, 1.0)] {
            let d = beta(a, b);
            let pdf = |x: f64| Law::density(&d, x);
            let fs: [&dyn Fn(f64) -> f64; 3] = [&|_| 1.0, &|x: f64| x.ln(), &|x: f64| (-x).ln_1p()];
            let mut m = [[0.0; 3]; 3];
            let mut r = [0.0; 3];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] = integrate(|x| pdf(x) * fs[i](x) * x.powi(j as i32), 0.0, 1.0);
                }
                r[i] = -integrate(|x| pdf(x) * fs[i](x) * x.powi(3), 0.0, 1.0);
            }
            let c = solve3(m, r);
            let g = |x: f64| x.powi(3) + c[2] * x * x + c[1] * x + c[0];
            for f in fs {
                assert!(integrate(|x| pdf(x) * f(x) * g(x), 0.0, 1.0).abs() < 1e-7, "{a} {b}");
            }
            let most = (0..=1000).map(|i| g(i as f64 / 1000.0).abs()).fold(0.0, f64::max);
            let h0 = Law::entropy(&d).unwrap_or(f64::NAN);
            for e in [-0.6 / most, 0.6 / most] {
                let q = |x: f64| pdf(x) * (1.0 + e * g(x));
                let h = integrate(|x| { let v = q(x); if v > 0.0 { -v * v.ln() } else { 0.0 } }, 0.0, 1.0);
                let kl = integrate(|x| { let v = q(x); if v > 0.0 { v * (1.0 + e * g(x)).ln() } else { 0.0 } }, 0.0, 1.0);
                assert!(h < h0 - 1e-5 && kl > 1e-5, "{a} {b} {e}: {h} against {h0}");
                assert!((h0 - h - kl).abs() < 1e-6, "{a} {b} {e}: {} against {kl}", h0 - h);
            }
        }
    }

    /// A 3 × 3 system by Cramer's rule.
    fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> [f64; 3] {
        let det = |m: [[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let d = det(m);
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            let mut mk = m;
            for i in 0..3 {
                mk[i][k] = r[i];
            }
            *o = det(mk) / d;
        }
        out
    }

    /// Every face's shapes are what it can show: whole numbers of at least 1 for the faces
    /// that count, within the map, one half for the walks; and the mean is kept as nearly as
    /// whole numbers allow.
    #[test]
    fn the_shapes_fit_each_face() {
        assert_eq!(snap(Story::Walk, 3.0, 9.0), (0.5, 0.5));
        assert_eq!(snap(Story::Shapes, 0.01, 500.0), (0.1, 100.0));
        assert_eq!(snap(Story::Order, 0.5, 0.5), (1.0, 1.0));
        assert_eq!(snap(Story::Belief, 2.6, 7.9), (3.0, 8.0));
        assert_eq!(snap(Story::Urn, 1000.0, 1.0), (49.0, 1.0));
        for story in STORIES {
            for (a, b) in [(0.1, 0.1), (100.0, 0.1), (3.3, 8.8), (f64::NAN, 2.0), (1e9, 1e9), (0.0, -1.0)] {
                let (x, y) = snap(story, a, b);
                assert!(x.is_finite() && y.is_finite() && x > 0.0 && y > 0.0, "{story:?} {a} {b}");
                if story.whole() {
                    assert!(x >= 1.0 && y >= 1.0 && x.fract() == 0.0 && y.fract() == 0.0 && x + y <= story.most_count(), "{story:?} {a} {b}: {x} {y}");
                }
            }
        }
        // the panel's whole numbers: tries and successes, n and k
        let setup = Setup { story: Story::Belief, a: 3.0, b: 9.0, steps: 0 };
        assert_eq!((setup.tries(), setup.successes()), (10, 2));
        let setup = Setup { story: Story::Order, a: 3.0, b: 8.0, steps: 0 };
        assert_eq!((setup.n(), setup.k()), (10, 3));
        assert_eq!([ordinal(1), ordinal(2), ordinal(3), ordinal(4), ordinal(11), ordinal(12), ordinal(13), ordinal(21), ordinal(22)], ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]);
    }

    /// The ends of every control: the shapes at their extremes, every face, every
    /// experiment; nothing drawn or said is not a number.
    #[test]
    fn degenerate_cases_are_finite() {
        for story in STORIES {
            for (a, b) in [(0.1, 0.1), (100.0, 100.0), (0.1, 100.0), (100.0, 0.1), (1.0, 1.0), (1.0, 40.0)] {
                let mut s = BetaScene::create();
                s.choose(story);
                s.set_shapes(a, b);
                s.bell = true;
                s.ghosts = vec![4.0, 100.0];
                let setup = s.setup;
                setup.finish(&mut s.run);
                let g = s.goals();
                assert!(g.shapes.iter().chain(&g.top).chain(&g.fades).all(|v| v.is_finite()), "{story:?} {a} {b}");
                assert!(g.heights.iter().chain(&g.heights_b).all(|v| v.is_finite()));
                let m = marks_of(s.setup.a, s.setup.b);
                assert!([m.mean, m.median, m.sd, m.band.0, m.band.1, m.top].iter().all(|v| v.is_finite()), "{story:?} {a} {b}: {m:?}");
                assert!(bell_gap(s.setup.a, s.setup.b).is_finite());
                let note = s.note();
                assert!(!note.contains("NaN") && !note.contains('?'), "{note}");
                s.look.follow(&g, 1.0 / 60.0, true);
                let (x, y) = s.shown();
                assert!(x.is_finite() && y.is_finite());
            }
        }
        // the tie's p at its ends
        let mut s = run(4);
        for p in [0.0, 1.0] {
            s.p = p;
            let (n, k) = (s.setup.n(), s.setup.k());
            assert!(kth_below(k, n, p).is_finite() && at_least(k, n, p).is_finite() && !s.note().contains('?'));
        }
        // a run of nothing yet says so
        let mut s = BetaScene::create();
        s.set_up(1);
        assert!(s.note().contains("None kept yet"));
    }

    /// The layout of every window: finite, inside the canvas, the tabs above the charts,
    /// the distribution above the face, and the sentence under both.
    #[test]
    fn the_layout_fits_every_window() {
        for (w, h, inset) in [(1075.0, 1000.0, 0.0), (1400.0, 760.0, 0.0), (1600.0, 1000.0, 0.0), (390.0, 756.0, 44.0), (390.0, 800.0, 44.0), (700.0, 500.0, 0.0), (3000.0, 2000.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), inset);
            let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= inset && b.x <= w + 0.5 && b.y <= h + 0.5 && b.x >= a.x && b.y >= a.y;
            assert!(!lay.compact, "{w}x{h}");
            for r in [lay.a, lay.b, lay.note, lay.ruler, lay.play, lay.again].iter().chain(&lay.tabs) {
                assert!(inside(*r), "{w}x{h}: {r:?}");
            }
            assert!(lay.tabs.iter().chain([&lay.play, &lay.again]).all(|t| t.1.y < lay.ruler.0.y), "{w}x{h}");
            assert!(lay.a.1.y + 60.0 < lay.b.0.y && lay.b.1.y + 20.0 < lay.note.0.y, "{w}x{h}");
            let (ta, tb) = if h >= 640.0 { (120.0, 140.0) } else { (80.0, 90.0) };
            assert!(lay.a.1.y - lay.a.0.y > ta && lay.b.1.y - lay.b.0.y > tb, "{w}x{h}: {:?} {:?}", lay.a, lay.b);
            // the charts share their x range on the screen
            assert!(lay.a.0.x == lay.b.0.x && lay.a.1.x == lay.b.1.x);
            // the buttons do not overlap
            let mut all: Vec<Rect> = lay.tabs.to_vec();
            all.extend([lay.play, lay.again]);
            for i in 0..all.len() {
                for j in i + 1..all.len() {
                    let (p, q) = (all[i], all[j]);
                    assert!(p.1.x <= q.0.x || q.1.x <= p.0.x || p.1.y <= q.0.y || q.1.y <= p.0.y, "{w}x{h}: {i} {j}");
                }
            }
        }
        let lay = Layout::of(Vec2::new(240.0, 180.0), 44.0);
        assert!(lay.compact);
        let lay = Layout::of(Vec2::new(1.0, 1.0), 0.0);
        assert!([lay.a, lay.b, lay.note].iter().all(|(a, b)| a.is_finite() && b.is_finite()));
    }

    /// After a change, the picture glides to the new one and comes to rest exactly there.
    #[test]
    fn glides_arrive_and_stop() {
        for hz in [30.0f32, 60.0, 144.0] {
            let mut s = run(0);
            s.look.follow(&s.goals(), 0.0, true);
            assert!(!s.look.moving);
            s.set_shapes(30.0, 30.0);
            let mut frames = 0;
            loop {
                let g = s.goals();
                s.look.follow(&g, 1.0 / hz, false);
                frames += 1;
                if !s.look.moving {
                    assert_eq!(s.look.shapes.shown, g.shapes.to_vec());
                    break;
                }
                assert!((frames as f32) < 2.0 * hz, "still gliding after two seconds at {hz} Hz");
            }
            assert!(frames as f32 > 0.15 * hz, "arrived in {frames} frames at {hz} Hz: no glide");
        }
    }

    /// Trials come at their rate in the scene's time (each tenfold taking as long), none
    /// while the time stands still, and the run stops at its end; the newest is shown at most
    /// `SHOW_RATE` times a second.
    #[test]
    fn a_run_comes_at_its_rate() {
        let mut s = BetaScene::create();
        s.set_up(2);
        let dt = 1.0 / 60.0;
        let setup = s.setup;
        let (mut t, mut at) = (0.0f32, [0.0f32; 3]);
        let mut ticks = 0;
        while s.run.running {
            let before = s.run.shown.ticks;
            setup.work(&mut s.run, dt, dt);
            ticks += s.run.shown.ticks - before;
            t += dt;
            for (i, n) in [20usize, 200, 2000].iter().enumerate() {
                if s.run.made >= *n && at[i] == 0.0 {
                    at[i] = t;
                }
            }
            assert!(t < 30.0);
        }
        assert_eq!(s.run.made, RUNS);
        let (first, second) = (at[1] - at[0], at[2] - at[1]);
        assert!((first / second - 1.0).abs() < 0.15 && (first - 0.92).abs() < 0.15, "{first} s and {second} s");
        assert!(ticks as f32 <= SHOW_RATE * t + 2.0, "{ticks} ticks in {t} s");
        let made = s.run.made;
        setup.work(&mut s.run, 0.0, dt);
        assert_eq!(s.run.made, made);
        // the urns' film comes to its end and stops
        let mut s = BetaScene::create();
        s.set_up(3);
        let setup = s.setup;
        let mut t = 0.0;
        while s.run.running {
            setup.work(&mut s.run, dt, dt);
            t += dt;
            assert!(t < URN_SECONDS as f32 + 1.0);
        }
        assert_eq!(s.run.urns.as_ref().map(|u| u.t), Some(DRAWS));
    }

    /// The handles' arithmetic: the mean and the count set the shapes, and the faces that
    /// count keep whole numbers.
    #[test]
    fn mean_and_count_set_the_shapes() {
        let mut s = run(0);
        s.set_mean_count(0.25, 12.0);
        assert!((s.setup.a - 3.0).abs() < 1e-12 && (s.setup.b - 9.0).abs() < 1e-12);
        s.set_mean_count(0.5, 1000.0);
        assert_eq!((s.setup.a, s.setup.b), (100.0, 100.0));
        s.set_mean_count(f64::NAN, 3.0);
        assert_eq!((s.setup.a, s.setup.b), (100.0, 100.0));
        let mut s = run(2);
        s.set_mean_count(0.5, 11.0);
        assert_eq!((s.setup.a, s.setup.b), (6.0, 5.0));
        assert_eq!(s.run.made, 0, "a new setting starts the run again");
    }

    /// Print the numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for k in 0..TRIALS.len() {
            let s = run(k);
            println!("{}: {}", TRIALS[k].button, s.note());
        }
    }
}
