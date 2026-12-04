//! Gamma: the wait for the k-th event of a stream of random events.
//!
//! Events come at random at a steady rate λ, each regardless of the others (a Poisson
//! stream). The wait from one to the next is exponential, and the wait for the k-th is
//! the sum of k such waits: a gamma with shape k and rate λ. The scene runs that story
//! (rows of streams, a cursor sweeping time, each stream's k-th event dropping into a
//! histogram under the curve), shows what the two numbers do (the shape need not be
//! whole: the gamma function fills in between the factorials), and two exact ties: the
//! k-th event comes after t exactly when fewer than k have come by t (the gamma's tail
//! is the Poisson's), and for two gammas with one rate the share X/(X + Y) is a beta that
//! does not depend on the total.
//!
//! The library's convention throughout: shape α and rate λ (`Dist::Gamma { shape, rate
//! }`); the books that use a scale θ have θ = 1/λ.

use super::plot::{self, button, Axis, Bars, Glide, Label, Labels, Plot, Rain, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::Law;
use crate::math::stats::{ln_gamma, normal_cdf, unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "gamma",
    title: "Gamma: waiting for several events",
    group: EACH,
    blurb: r"The wait for the $k$-th event, the sum of exponential waits, with a shape that need not be a whole number: its relatives, its additions, and its place as a belief about a rate.",
    make: |_| Box::new(GammaScene::create()),
};

/// How many waits the first picture draws, and how many streams the second counts
/// (the same streams).
const WAITS: usize = 2000;
/// How many pairs the third draws.
const PAIRS: usize = 3000;
/// How many of the streams are drawn as rows of events.
const ROWS: usize = 6;
/// The seed of the streams, and of the pairs.
const SEED: u64 = 7;
const PAIR_SEED: u64 = 1_000_003;
/// The shapes and rates the controls reach.
const SHAPES: [f64; 2] = [0.2, 100.0];
const RATES: [f64; 2] = [0.05, 20.0];
/// The shapes of the pairs.
const PAIR_SHAPES: [f64; 2] = [0.2, 20.0];
/// The share of the second of two gammas' rate to the first's, in the pair at two rates.
const SECOND_RATE: f64 = 3.0;

// ----- the mathematics -------------------------------------------------------------------

/// The gamma of this shape and rate.
fn gamma(shape: f64, rate: f64) -> Dist {
    Dist::Gamma { shape, rate }
}

/// The shape as a whole number of events, if it is one.
fn whole(shape: f64) -> Option<usize> {
    let k = shape.round();
    ((1.0..=SHAPES[1]).contains(&k) && (shape - k).abs() < 1e-9).then_some(k as usize)
}

/// A shape within the controls' reach, taken to the whole number (or the half) it is
/// near: within 4 % of it. From 12.5 up every shape is that near a whole number, so a
/// hand on the spread's handle can always land on a whole number of events.
fn snap_shape(shape: f64) -> f64 {
    if shape.is_nan() {
        return 1.0;
    }
    let a = shape.max(SHAPES[0]).min(SHAPES[1]);
    for r in [0.5, a.round().max(1.0)] {
        if (a - r).abs() <= 0.04 * r.max(1.0) {
            return r;
        }
    }
    a
}

/// Γ(x) for x > 0.
fn gamma_fn(x: f64) -> f64 {
    ln_gamma(x).exp()
}

/// The largest gap between the cumulative curves of the gamma of this shape and the
/// normal with its mean and standard deviation (the same at every rate: both are
/// stretched alike), and where it is, at rate 1. On 600 points from 0 to 12 standard
/// deviations past the mean, refined round the largest; at 0 the gap is the normal's
/// share below 0, where the gamma has none. About a millisecond: worked out when the
/// shape changes.
fn bell_gap(shape: f64) -> (f64, f64) {
    let law = gamma(shape, 1.0);
    let (m, s) = (shape, shape.sqrt());
    let gap = |x: f64| (Law::cdf(&law, x) - normal_cdf((x - m) / s)).abs();
    let hi = m + 12.0 * s;
    let (mut best, mut at) = (normal_cdf(-m / s), 0.0);
    let n = 600;
    let mut i_best = 0;
    for i in 1..=n {
        let x = hi * i as f64 / n as f64;
        let g = gap(x);
        if g > best {
            (best, at, i_best) = (g, x, i);
        }
    }
    if i_best > 0 {
        // (golden-section search between the neighbours of the best point)
        let (mut a, mut b) = (hi * (i_best - 1) as f64 / n as f64, hi * (i_best + 1) as f64 / n as f64);
        let r = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..60 {
            let (c, d) = (b - r * (b - a), a + r * (b - a));
            if gap(c) > gap(d) {
                b = d;
            } else {
                a = c;
            }
        }
        let x = 0.5 * (a + b);
        if gap(x) > best {
            (best, at) = (gap(x), x);
        }
    }
    (best, at)
}

/// The largest gap between the cumulative curves of two samples (the two-sample
/// Kolmogorov–Smirnov distance).
fn sample_gap(a: &[f64], b: &[f64]) -> f64 {
    let (a, b) = (crate::math::stats::sorted(a), crate::math::stats::sorted(b));
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (mut i, mut j, mut best) = (0usize, 0usize, 0.0f64);
    while i < a.len() && j < b.len() {
        let x = a[i].min(b[j]);
        while i < a.len() && a[i] <= x {
            i += 1;
        }
        while j < b.len() && b[j] <= x {
            j += 1;
        }
        best = best.max((i as f64 / na - j as f64 / nb).abs());
    }
    best
}

/// The gap between two samples of m and n values from one distribution that chance
/// alone exceeds one time in 20, as m and n grow (Kolmogorov and Smirnov's limit).
fn chance_gap(m: usize, n: usize) -> f64 {
    if m == 0 || n == 0 {
        return f64::NAN;
    }
    (-(0.025f64).ln() / 2.0).sqrt() * ((m + n) as f64 / (m as f64 * n as f64)).sqrt()
}

/// The largest gap between a sample's cumulative curve and a law's (the one-sample
/// Kolmogorov–Smirnov distance).
#[cfg(test)]
fn sample_law_gap<L: Law>(sample: &[f64], law: &L) -> f64 {
    let sorted = crate::math::stats::sorted(sample);
    let n = sorted.len() as f64;
    sorted.iter().enumerate().map(|(i, &x)| {
        let f = law.cdf(x);
        (f - i as f64 / n).abs().max((f - (i + 1) as f64 / n).abs())
    }).fold(0.0, f64::max)
}

/// The cumulative curve of the sum of two independent exponential waits at the rates
/// `a` and `b` (which differ): 1 − (b e^{−at} − a e^{−bt})/(b − a).
#[cfg(test)]
fn two_rates_cdf(a: f64, b: f64, t: f64) -> f64 {
    if t.is_nan() || t <= 0.0 {
        return 0.0;
    }
    1.0 - (b * (-a * t).exp() - a * (-b * t).exp()) / (b - a)
}

/// The sum of two exponential waits at rates `a` and `b` against the gamma with the same
/// mean and variance: that gamma's shape and rate, and the largest gap between the two
/// cumulative curves (on a fine grid, refined).
#[cfg(test)]
fn two_rates_gap(a: f64, b: f64) -> (f64, f64, f64) {
    let (mean, var) = (1.0 / a + 1.0 / b, 1.0 / (a * a) + 1.0 / (b * b));
    let (shape, rate) = (mean * mean / var, mean / var);
    let g = gamma(shape, rate);
    let end = mean + 20.0 * var.sqrt();
    let gap = (0..=200_000).map(|i| end * i as f64 / 200_000.0).map(|t| (two_rates_cdf(a, b, t) - Law::cdf(&g, t)).abs()).fold(0.0, f64::max);
    (shape, rate, gap)
}

// ----- the streams -----------------------------------------------------------------------

/// One stream of events at rate 1, with random numbers of its own: the times of its
/// events, E₁, E₁ + E₂, ..., each Eⱼ exponential with mean 1. Stream i is the same in
/// every frame and under every setting (at rate λ its events come at these times over
/// λ), so that a setting moved changes the picture smoothly.
struct Stream {
    rng: Rng,
    at: f64,
}

impl Iterator for Stream {
    type Item = f64;
    fn next(&mut self) -> Option<f64> {
        self.at += -unit(&mut self.rng).ln();
        Some(self.at)
    }
}

fn stream(i: usize) -> Stream {
    Stream { rng: Rng::new(SEED.wrapping_mul(1_000_033).wrapping_add(i as u64)), at: 0.0 }
}

/// The waits at rate 1 for this shape: for a whole shape k, the time of each stream's
/// k-th event (the sum of its first k waits); for any other shape, a draw from the gamma
/// itself (Marsaglia and Tsang's method, in the library), from the stream's numbers.
fn unit_waits(shape: f64, n: usize) -> Vec<f64> {
    match whole(shape) {
        Some(k) => (0..n).map(|i| stream(i).nth(k - 1).unwrap_or(f64::NAN)).collect(),
        None => (0..n).map(|i| gamma(shape, 1.0).sample(&mut stream(i).rng)).collect(),
    }
}

/// The first `ROWS` streams' events at rate 1 up to time `reach` (and at least the
/// first `k`).
fn row_events(k: usize, reach: f64) -> Vec<Vec<f64>> {
    (0..ROWS)
        .map(|i| {
            let mut out = Vec::new();
            for (j, e) in stream(i).enumerate() {
                if (e > reach && j >= k) || j >= 4000 {
                    break;
                }
                out.push(e);
            }
            out
        })
        .collect()
}

/// "The k-th event after t" and "fewer than k by t", each worked out on its own: the
/// gamma's tail beyond t, the Poisson's chance of k − 1 or fewer (its bars added up),
/// and in the streams, how many had not had their k-th event by t and how many had had
/// fewer than k events by t.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tie {
    k: usize,
    rate: f64,
    t: f64,
    /// P(T_k > t), from the gamma.
    tail: f64,
    /// P(N(t) ≤ k − 1), the Poisson's bars for 0 to k − 1 added up.
    fewer: f64,
    /// Streams whose k-th event came after t.
    late: usize,
    /// Streams with fewer than k events by t.
    short: usize,
}

fn tie(k: usize, rate: f64, t: f64, runs: usize) -> Tie {
    let k = k.max(1);
    let tail = Law::survival(&gamma(k as f64, rate), t);
    let count = Dist::Poisson { mean: rate * t };
    let fewer = if rate * t > 0.0 { (0..k).map(|j| Law::density(&count, j as f64)).sum() } else { 1.0 };
    let (mut late, mut short) = (0, 0);
    let horizon = rate * t;
    for i in 0..runs {
        let (mut by_t, mut kth) = (0usize, f64::NAN);
        for (j, e) in stream(i).enumerate() {
            if j + 1 == k {
                kth = e;
            }
            if e <= horizon {
                by_t += 1;
            }
            if e > horizon && j + 1 >= k {
                break;
            }
        }
        late += (kth > horizon) as usize;
        short += (by_t < k) as usize;
    }
    Tie { k, rate, t, tail, fewer, late, short }
}

// ----- pairs -----------------------------------------------------------------------------

/// What the two numbers of a pair are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    /// Gammas with one rate, of the two shapes chosen.
    Gammas,
    /// Two uniform numbers from 0 to 1.
    Uniform,
    /// Two log-normal numbers (their logarithms standard normal).
    LogNormal,
    /// Gammas of the two shapes, the second at three times the first's rate.
    TwoRates,
}

/// The contrasts to choose from: (name, kind).
const CONTRASTS: [(&str, Pair); 3] = [("two uniform numbers", Pair::Uniform), ("two log-normal numbers", Pair::LogNormal), ("gammas at two rates", Pair::TwoRates)];

/// `n` pairs of this kind as (total X + Y, share X/(X + Y)). Each number of each pair
/// has random numbers of its own, so that a shape moved moves the points smoothly
/// (one number's draw does not change the next one's).
fn make_pairs(kind: Pair, shapes: [f64; 2], rate: f64, n: usize) -> Vec<(f64, f64)> {
    pairs_seeded(kind, shapes, rate, n, PAIR_SEED)
}

/// The same from another seed (the tests' repeated samples).
fn pairs_seeded(kind: Pair, shapes: [f64; 2], rate: f64, n: usize, seed: u64) -> Vec<(f64, f64)> {
    let rng = |i: usize, j: u64| Rng::new(seed.wrapping_add(1_000_000 * kind as u64).wrapping_add(2 * i as u64 + j));
    (0..n)
        .map(|i| {
            let (mut r, mut q) = (rng(i, 0), rng(i, 1));
            let (x, y) = match kind {
                Pair::Gammas => (gamma(shapes[0], rate).sample(&mut r), gamma(shapes[1], rate).sample(&mut q)),
                Pair::Uniform => (unit(&mut r), unit(&mut q)),
                Pair::LogNormal => (crate::math::stats::normal(&mut r).exp(), crate::math::stats::normal(&mut q).exp()),
                Pair::TwoRates => (gamma(shapes[0], rate).sample(&mut r), gamma(shapes[1], SECOND_RATE * rate).sample(&mut q)),
            };
            let total = x + y;
            (total, if total > 0.0 { x / total } else { 0.5 })
        })
        .collect()
}

/// What the pairs say about share and total: their correlation, the totals that cut
/// them into thirds, the shares of the third with the smallest totals and of the third
/// with the largest, and the largest gap between those two shares' cumulative curves.
#[derive(Clone, Debug, PartialEq)]
struct Split {
    correlation: f64,
    cut: [f64; 2],
    small: Vec<f64>,
    large: Vec<f64>,
    gap: f64,
}

fn split(pairs: &[(f64, f64)]) -> Split {
    let totals: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let shares: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let correlation = crate::math::stats::correlation(&totals, &shares);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    order.sort_by(|&i, &j| pairs[i].0.total_cmp(&pairs[j].0));
    let third = pairs.len() / 3;
    let small: Vec<f64> = order[..third].iter().map(|&i| pairs[i].1).collect();
    let large: Vec<f64> = order[pairs.len() - third..].iter().map(|&i| pairs[i].1).collect();
    let cut = if third > 0 { [pairs[order[third - 1]].0, pairs[order[pairs.len() - third]].0] } else { [0.0, 0.0] };
    let gap = sample_gap(&small, &large);
    Split { correlation, cut, small, large, gap }
}

// ----- what can be chosen ------------------------------------------------------------------

/// The three pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Picture {
    /// The waits: streams of events, the wait for the k-th, piling up under the curve.
    Waits,
    /// The k-th event after t, or fewer than k by t: the gamma's tail and the Poisson's.
    Tie,
    /// Share and total of two gammas, against a pair that is not.
    Share,
}

const PICTURES: [(&str, Picture); 3] = [("the waits", Picture::Waits), (r"the $k$-th after $t$", Picture::Tie), ("share and total", Picture::Share)];

/// What the waits' chart compares the gamma with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compare {
    Nothing,
    /// The normal with the same mean and standard deviation.
    Bell,
    /// The gammas with the same mean and a quarter of the shape, and four times it.
    Shapes,
}

const COMPARES: [(&str, Compare); 3] = [("nothing", Compare::Nothing), ("the normal, same mean and sd", Compare::Bell), ("a quarter and four times the shape, same mean", Compare::Shapes)];

/// The shapes compared with α at its mean: a quarter of it and four times it (within
/// the controls' reach).
fn other_shapes(shape: f64) -> [f64; 2] {
    [(shape / 4.0).max(SHAPES[0]), (shape * 4.0).min(SHAPES[1])]
}

/// One of the "things to try": every setting its lesson depends on.
struct Trial {
    button: &'static str,
    caption: &'static str,
    picture: Picture,
    shape: f64,
    rate: f64,
    compare: Compare,
    t: f64,
    pair: [f64; 2],
    contrast: usize,
}

const TRIALS: [Trial; 6] = [
    Trial {
        button: "three waits, end to end",
        caption: r"Events come at random, one per unit of time on average, each regardless of the others. In each row (one stream of them) the three waits from event to event, end to end in cyan, make up the wait for the 3rd event (the large dot); as the cursor passes it, that wait drops into the histogram. 2 000 such waits pile up under the gamma with shape 3 and rate 1 (green): highest at 2, median 2.67, mean 3. The waits themselves: mean 3.02, standard deviation 1.83 (the curve's: 1.73).",
        picture: Picture::Waits,
        shape: 3.0,
        rate: 1.0,
        compare: Compare::Nothing,
        t: 3.0,
        pair: [2.0, 3.0],
        contrast: 0,
    },
    Trial {
        button: "a shape below one",
        caption: r"Shape $\tfrac12$, rate $\tfrac12$: not a whole number of events, so no stream gives this wait, and the 2 000 are drawn from the gamma itself. Its density runs up to infinity at 0, yet its area is 1: half of it lies below 0.455 while the mean is 1, and 504 of the draws fall below 0.1 (the curve says 24.8 %). In the formula $\Gamma(\tfrac12) = \sqrt{\pi} = 1.77$ stands in for a factorial (right). This gamma is the chi-square with 1 degree of freedom: the square of one standard normal number.",
        picture: Picture::Waits,
        shape: 0.5,
        rate: 0.5,
        compare: Compare::Nothing,
        t: 3.0,
        pair: [2.0, 3.0],
        contrast: 0,
    },
    Trial {
        button: "one mean, three shapes",
        caption: r"Three gammas with mean 4: shapes 1, 4 and 16 (rates $\tfrac14$, 1 and 4). The standard deviation is the mean over $\sqrt{\alpha}$: 4, 2 and 1. Shape 1 is the exponential, highest at 0. As the shape grows the curve narrows and leans less (its skewness, $2/\sqrt{\alpha}$, is 2, 1 and 0.5), and its peak, $(\alpha - 1)/\lambda$, moves up towards the mean: 0, 3 and 3.75.",
        picture: Picture::Waits,
        shape: 4.0,
        rate: 1.0,
        compare: Compare::Shapes,
        t: 3.0,
        pair: [2.0, 3.0],
        contrast: 0,
    },
    Trial {
        button: r"the $k$-th after $t$, or fewer than $k$ by $t$",
        caption: r"Waiting for the 4th event at rate 1. It comes after $t = 3$ exactly when 3 or fewer events have come by $t = 3$: one statement, said twice. So the gamma's area beyond 3 (pink, left) equals the Poisson's bars from 0 to 3 (pink, right): both 0.6472, and they stay equal whatever $t$ (drag the white dot), $k$ and $\lambda$. In these 2 000 streams the 1 285 still waiting at $t$ are exactly those with 3 or fewer events by then.",
        picture: Picture::Tie,
        shape: 4.0,
        rate: 1.0,
        compare: Compare::Nothing,
        t: 3.0,
        pair: [2.0, 3.0],
        contrast: 0,
    },
    Trial {
        button: "share and total do not know each other",
        caption: r"Left: 3 000 pairs of independent gammas with one rate, shapes 2 and 3. Their share $X/(X + Y)$ does not depend on their total: no slope (correlation $-0.03$), and the shares of the third of pairs with the smallest totals (cyan) and of the third with the largest (orange) have one histogram, the beta $(2, 3)$; their largest gap, 0.046, is within what chance alone gives (over 0.061 less than one time in 20). Right: two uniform numbers. No slope either (correlation $-0.01$), but a large total needs both numbers large, so their share is crowded round one half: a gap of 0.235.",
        picture: Picture::Share,
        shape: 3.0,
        rate: 1.0,
        compare: Compare::Nothing,
        t: 3.0,
        pair: [2.0, 3.0],
        contrast: 0,
    },
    Trial {
        button: "a large shape: a bell",
        caption: r"The wait for the 64th event at rate 8 is a sum of 64 waits, and close to a bell: the normal with the same mean, 8, and standard deviation, 1 (orange). The largest gap between their cumulative curves is 0.017, and the gamma's skewness, $2/\sqrt{\alpha}$, is 0.25. The gap halves each time the shape is multiplied by four: 0.067 at shape 4, 0.033 at 16, 0.017 at 64.",
        picture: Picture::Waits,
        shape: 64.0,
        rate: 8.0,
        compare: Compare::Bell,
        t: 3.0,
        pair: [2.0, 3.0],
        contrast: 0,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

// ----- the film of the waits -----------------------------------------------------------

/// Seconds the cursor takes across the streams.
const SWEEP: f64 = 4.0;
/// Seconds a wait takes to fall into its bar.
const FALL: f64 = 0.5;
/// Waits a second falling in after the sweep.
const RAIN_RATE: f64 = 400.0;
/// Bins of the waits' histogram, and of the shares'.
const BINS: usize = 40;
const SHARE_BINS: usize = 20;

/// The film of the waits: for a whole shape, a cursor sweeps the streams and each
/// stream's k-th event drops into the histogram as the cursor passes it; then the rest
/// of the waits fall in (for any other shape, only that). By the scene's clock.
#[derive(Clone, Copy, Debug)]
struct Story {
    clock: f64,
    playing: bool,
    /// Whether the streams are swept first, and the end of the time axis they are swept to.
    rows: bool,
    reach: f64,
    rain: Rain,
}

impl Story {
    fn ended() -> Story {
        let mut s = Story { clock: 0.0, playing: false, rows: false, reach: 1.0, rain: Rain::new(RAIN_RATE, FALL, WAITS) };
        s.finish();
        s
    }

    fn start(&mut self, rows: bool, reach: f64) {
        self.clock = 0.0;
        self.playing = true;
        self.rows = rows;
        self.reach = if reach > 0.0 && reach.is_finite() { reach } else { 1.0 };
        self.rain = Rain::new(RAIN_RATE, FALL, WAITS - if rows { ROWS } else { 0 });
    }

    /// Everything landed at once.
    fn finish(&mut self) {
        self.playing = false;
        self.clock = 1e9;
        self.rain.advance(1e9);
    }

    fn sweep_end(&self) -> f64 {
        if self.rows {
            SWEEP
        } else {
            0.0
        }
    }

    /// `dt` seconds of the scene's time on. Says whether it still plays.
    fn advance(&mut self, dt: f32) -> bool {
        if !self.playing || dt.is_nan() || dt <= 0.0 {
            return self.playing;
        }
        let before = self.clock;
        self.clock += dt as f64;
        let end = self.sweep_end();
        if self.clock > end {
            self.rain.advance((self.clock - before.max(end)) as f32);
        }
        if !self.rain.busy() && self.clock >= end + FALL {
            self.playing = false;
        }
        self.playing
    }

    /// How far across the cursor is, as a share of the way (1 once it has swept).
    fn cursor(&self) -> f64 {
        if self.rows {
            (self.clock / SWEEP).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// How far a stream's wait `w` has fallen: below 0 not yet reached by the cursor, 0
    /// to 1 on its way, 1 or more landed.
    fn drop(&self, w: f64) -> f64 {
        if !self.rows {
            return 1e9;
        }
        let w = if w.is_finite() { (w / self.reach).clamp(0.0, 1.0) } else { 1.0 };
        (self.clock - SWEEP * w) / FALL
    }

    /// How much each wait counts in the histogram now (0 to 1: the one landing now in
    /// part), and how many have landed in all.
    fn weights(&self, n: usize, waits: &[f64]) -> (Vec<f64>, f64) {
        let offset = if self.rows { ROWS } else { 0 };
        let landing = self.rain.landing();
        let mut total = 0.0;
        let out: Vec<f64> = (0..n)
            .map(|i| {
                let w = if i < offset {
                    if self.drop(waits.get(i).copied().unwrap_or(f64::NAN)) >= 1.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (landing - (i - offset) as f64).clamp(0.0, 1.0)
                };
                total += w;
                w
            })
            .collect();
        (out, total)
    }
}

// ----- the scene ---------------------------------------------------------------------------

/// What the pairs of the third picture were made for, and what they say.
struct PairsKept {
    key: ([u64; 2], u64, usize),
    pairs: [Vec<(f64, f64)>; 2],
    splits: [Split; 2],
    /// Each scatter's end (past nearly all the totals), and the heights of each
    /// histogram of shares (the smallest third's and the largest's), and its top.
    ends: [f64; 2],
    steps: [[Vec<f64>; 2]; 2],
    tops: [f64; 2],
}

pub struct GammaScene {
    picture: Picture,
    shape: f64,
    rate: f64,
    compare: Compare,
    /// The time of the second picture.
    t: f64,
    /// The shapes of the pair of gammas, and which contrast stands beside them.
    pair: [f64; 2],
    contrast: usize,
    /// The waits at rate 1 for `units_for`'s shape (the waits are these over the rate).
    units: Vec<f64>,
    units_for: f64,
    story: Story,
    look: Look,
    /// The waits' histogram and the Poisson's bars, gliding.
    hist: Bars,
    counts: Bars,
    labels: [Labels; 6],
    axes: [Axis; 14],
    /// The handle being dragged.
    held: Option<u32>,
    /// The canvas and picture last drawn (a new one is drawn at once, without gliding).
    canvas: Option<(Vec2, Picture)>,
    /// Worked out when what they depend on changes.
    bell: Option<(f64, (f64, f64))>,
    tie: Option<Tie>,
    pairs: Option<PairsKept>,
    goals: Option<(Key, Goals)>,
    /// The goals in force: the ranges a handle is held on stay as they were.
    ranges: Option<Goals>,
    moving: bool,
}

/// What the goals of the glides are worked out from.
type Key = [u64; 7];

/// Where the pictures' ranges are gliding to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Goals {
    /// The waits' chart: the end of the time axis and the top.
    waits: [f64; 2],
    /// The gamma function's chart: the end of its x axis and the bottom and top of its
    /// (logarithmic) y axis.
    gf: [f64; 3],
    /// The tie: the end of the time axis, the top, the last count shown and the bars' top.
    tie: [f64; 4],
}

/// The pictures as drawn, gliding to their goals.
#[derive(Default)]
struct Look {
    /// ln of the shape and of the rate as drawn.
    law: Glide,
    waits: Glide,
    gf: Glide,
    tie: Glide,
    /// How much of the normal and of the other shapes is shown.
    fade: Glide,
    /// The times of the drawn streams' k-th events.
    kth: Glide,
    /// The share pictures' ranges: each scatter's end and each histogram's top.
    share: Glide,
}

impl GammaScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> GammaScene {
        let mut s = GammaScene {
            picture: Picture::Waits,
            shape: 3.0,
            rate: 1.0,
            compare: Compare::Nothing,
            t: 3.0,
            pair: [2.0, 3.0],
            contrast: 0,
            units: Vec::new(),
            units_for: f64::NAN,
            story: Story::ended(),
            look: Look::default(),
            hist: Bars::default(),
            counts: Bars::default(),
            labels: Default::default(),
            axes: Default::default(),
            held: None,
            canvas: None,
            bell: None,
            tie: None,
            pairs: None,
            goals: None,
            ranges: None,
            moving: false,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k.min(TRIALS.len() - 1)];
        self.picture = t.picture;
        self.shape = t.shape;
        self.rate = t.rate;
        self.compare = t.compare;
        self.t = t.t;
        self.pair = t.pair;
        self.contrast = t.contrast;
        self.refresh();
        self.again();
        // (the new picture at once: a curve gliding from one shape to another across
        // shape 1, where it turns from 0 to infinite at 0, would race about)
        self.canvas = None;
        self.labels = Default::default();
        self.hist.snap(0, &[]);
        self.counts.snap(0, &[]);
    }

    /// The waits made again if the shape has changed.
    fn refresh(&mut self) {
        self.shape = self.shape.max(SHAPES[0]).min(SHAPES[1]);
        self.rate = self.rate.max(RATES[0]).min(RATES[1]);
        if self.units_for != self.shape {
            self.units = unit_waits(self.shape, WAITS);
            self.units_for = self.shape;
        }
    }

    /// The film of the waits from its start.
    fn again(&mut self) {
        let reach = self.goals().waits[0];
        self.story.start(whole(self.shape).is_some(), reach);
    }

    /// A setting changed by hand: the waits made for it, all of them there at once.
    fn changed(&mut self) {
        self.refresh();
        self.story.finish();
    }

    /// The waits at the rate set.
    fn waits(&self) -> Vec<f64> {
        self.units.iter().map(|u| u / self.rate).collect()
    }

    /// The whole number of events the second picture waits for.
    fn k(&self) -> usize {
        (self.shape.round() as usize).clamp(1, 40)
    }

    /// The largest gap between the gamma's cumulative curve and the bell's.
    fn bell_gap(&mut self) -> (f64, f64) {
        match self.bell {
            Some((s, g)) if s == self.shape => g,
            _ => {
                let g = bell_gap(self.shape);
                self.bell = Some((self.shape, g));
                g
            }
        }
    }

    fn tie(&mut self) -> Tie {
        let (k, rate, t) = (self.k(), self.rate, self.t);
        match self.tie {
            Some(kept) if kept.k == k && kept.rate == rate && kept.t == t => kept,
            _ => {
                let made = tie(k, rate, t, WAITS);
                self.tie = Some(made);
                made
            }
        }
    }

    /// The pairs of the third picture, made again if their settings have changed.
    fn pairs(&mut self) -> &PairsKept {
        let key = ([self.pair[0].to_bits(), self.pair[1].to_bits()], self.rate.to_bits(), self.contrast);
        if self.pairs.as_ref().is_none_or(|p| p.key != key) {
            let kinds = [Pair::Gammas, CONTRASTS[self.contrast.min(CONTRASTS.len() - 1)].1];
            let pairs = kinds.map(|kind| make_pairs(kind, self.pair, self.rate, PAIRS));
            let splits = [split(&pairs[0]), split(&pairs[1])];
            let ends = [0, 1].map(|c| {
                let totals: Vec<f64> = pairs[c].iter().map(|p| p.0).collect();
                nice_up(crate::math::stats::quantile_sorted(&crate::math::stats::sorted(&totals), 0.99))
            });
            let steps = [0, 1].map(|c| [shares_density(&splits[c].small), shares_density(&splits[c].large)]);
            let beta = Dist::Beta { a: self.pair[0], b: self.pair[1] };
            let beta_top = (1..200).map(|i| Law::density(&beta, i as f64 / 200.0)).filter(|y| y.is_finite()).fold(0.0, f64::max);
            let tops = [0, 1].map(|c| {
                let bars = steps[c].iter().flatten().fold(0.0f64, |a, b| a.max(*b));
                1.15 * if c == 0 { bars.max(beta_top) } else { bars }.max(1e-9)
            });
            self.pairs = Some(PairsKept { key, pairs, splits, ends, steps, tops });
        }
        self.pairs.as_ref().expect("made above")
    }

    /// The split of the pairs of one column (0 the gammas, 1 the contrast).
#[cfg(test)]
    fn pairs_for(&mut self, c: usize) -> Split {
        self.pairs().splits[c.min(1)].clone()
    }

    fn key(&self) -> Key {
        [self.shape.to_bits(), self.rate.to_bits(), self.compare as u64, self.t.to_bits(), self.k() as u64, 0, 0]
    }

    /// Where the ranges are gliding to (kept while what they depend on stays).
    fn goals(&mut self) -> Goals {
        let key = self.key();
        if let Some((k, g)) = self.goals {
            if k == key {
                return g;
            }
        }
        let g = Goals { waits: self.waits_goal(), gf: gf_goal(self.shape), tie: self.tie_goal() };
        self.goals = Some((key, g));
        g
    }

    /// The ranges in force (the goals, but for those a held handle keeps).
    fn in_force(&mut self) -> Goals {
        match self.ranges {
            Some(r) => r,
            None => self.goals(),
        }
    }

    /// The laws the waits' chart draws: the gamma, and what it is compared with.
    fn laws(&self) -> (Dist, [Dist; 3]) {
        let main = gamma(self.shape, self.rate);
        let mean = self.shape / self.rate;
        let [a, b] = other_shapes(self.shape);
        (main, [Dist::Normal { mean, sd: self.shape.sqrt() / self.rate }, gamma(a, a / mean), gamma(b, b / mean)])
    }

    /// The waits' chart's range: to a round number past nearly all of the gamma (and of
    /// what it is compared with), and up to above its histogram's tallest bar and its
    /// curves (a curve that is infinite at 0 runs off the top).
    fn waits_goal(&self) -> [f64; 2] {
        let (main, others) = self.laws();
        let shown: Vec<&Dist> = match self.compare {
            Compare::Nothing => vec![],
            Compare::Bell => vec![&others[0]],
            Compare::Shapes => vec![&others[1], &others[2]],
        };
        let mut reach = Law::upper_quantile(&main, 0.0015);
        for d in &shown {
            reach = reach.max(Law::upper_quantile(*d, 0.01));
        }
        let xmax = nice_up(reach);
        let w = xmax / BINS as f64;
        let mut top: f64 = 0.0;
        for b in 0..BINS {
            let (lo, hi) = (b as f64 * w, (b + 1) as f64 * w);
            top = top.max((Law::cdf(&main, hi) - Law::cdf(&main, lo)) / w);
        }
        for d in std::iter::once(&main).chain(shown.iter().copied()) {
            for i in 1..=240 {
                let x = xmax * i as f64 / 240.0;
                if x >= w {
                    let y = Law::density(d, x);
                    if y.is_finite() {
                        top = top.max(y);
                    }
                }
            }
        }
        [xmax, if top > 0.0 && top.is_finite() { 1.12 * top } else { 1.0 }]
    }

    /// The tie's ranges: the time axis to past nearly all of the gamma and past t, the
    /// counts to past nearly all of the Poisson's and past k.
    fn tie_goal(&self) -> [f64; 4] {
        let (k, rate, t) = (self.k(), self.rate, self.t);
        let law = gamma(k as f64, rate);
        let xmax = nice_up(Law::upper_quantile(&law, 0.0015).max(1.15 * t));
        let peak = Law::mode(&law).map_or(rate, |m| Law::density(&law, m));
        let count = Dist::Poisson { mean: (rate * t).max(1e-9) };
        let last = Law::upper_quantile(&count, 0.001).max(k as f64 + 1.0).max(4.0).min(400.0);
        let tallest = (0..=last as usize).map(|j| Law::density(&count, j as f64)).fold(0.0, f64::max);
        [xmax, 1.15 * peak.max(1e-9), last, 1.15 * tallest.max(1e-9)]
    }
}

/// The gamma function's chart's range for a shape: x to past it (a round number, at
/// least 6), y from a half to past Γ there (in powers of ten).
fn gf_goal(shape: f64) -> [f64; 3] {
    let xmax = if shape <= 5.0 { 6.0 } else { nice_up(1.25 * shape) };
    let top = (ln_gamma(xmax) / std::f64::consts::LN_10).max(1.5);
    [xmax, -0.35, top + 0.25 + 0.08 * top]
}

/// The shares' histogram as a density, in `SHARE_BINS` bins from 0 to 1.
fn shares_density(shares: &[f64]) -> Vec<f64> {
    let mut counts = [0.0; SHARE_BINS];
    for s in shares {
        if (0.0..=1.0).contains(s) {
            counts[((s * SHARE_BINS as f64) as usize).min(SHARE_BINS - 1)] += 1.0;
        }
    }
    let per = SHARE_BINS as f64 / shares.len().max(1) as f64;
    counts.iter().map(|c| c * per).collect()
}

/// A round number at or above v for the end of an axis: 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6
/// or 8 times a power of ten.
fn nice_up(v: f64) -> f64 {
    if !(v > 0.0 && v.is_finite()) {
        return 1.0;
    }
    let p = 10f64.powf(v.log10().floor());
    for m in [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0] {
        if m * p >= v * (1.0 - 1e-9) {
            return m * p;
        }
    }
    10.0 * p
}

/// 1st, 2nd, 3rd, 4th, ...
fn ordinal(k: usize) -> String {
    let suffix = match (k % 10, k % 100) {
        (1, n) if n != 11 => "st",
        (2, n) if n != 12 => "nd",
        (3, n) if n != 13 => "rd",
        _ => "th",
    };
    format!("{k}{suffix}")
}

/// Γ(α) as its label says it: with the factorial it is for a whole shape, √π for one
/// half.
fn gamma_words(shape: f64) -> String {
    if shape == 0.5 {
        return format!(r"\Gamma(\tfrac12) = \sqrt{{\pi}} = {}", num_sig(gamma_fn(0.5), 3));
    }
    match whole(shape) {
        Some(1) => r"\Gamma(1) = 0! = 1".to_string(),
        Some(k) => format!(r"\Gamma({k}) = {}! = {}", k - 1, num_sig(gamma_fn(k as f64), 3)),
        None => format!(r"\Gamma({}) = {}", num_short(shape, 3), num_sig(gamma_fn(shape), 3)),
    }
}

// ----- where everything goes -----------------------------------------------------------------

/// Kinds of line of this scene's own (see `plot::apart`).
const SWEPT: u8 = OWN;
const CURVE: u8 = OWN + 1;
const OTHERS: u8 = OWN + 2;
const SCALE: u8 = OWN + 3;
const LEADERS: u8 = OWN + 4;
const GF: u8 = OWN + 5;
const LINES: u8 = OWN + 6;
const STEPS: u8 = OWN + 7;
const CUTS: u8 = OWN + 8;
const KINDS: [u8; 13] = [AXES, CURVES, MARKS, plot::BUTTONS, SWEPT, CURVE, OTHERS, SCALE, LEADERS, GF, LINES, STEPS, CUTS];
const DASHED: [u8; 2] = [MARKS, CUTS];
/// Dot batches: the streams' events, their k-th events, the waits dropping, the
/// factorials, the two scatters.
const EVENTS: u8 = 0;
const KTH: u8 = 1;
const DROPS: u8 = 2;
const FACTORIALS: u8 = 3;
const SCATTER: [u8; 2] = [4, 5];
const DOTS: [u8; 6] = [EVENTS, KTH, DROPS, FACTORIALS, SCATTER[0], SCATTER[1]];

/// Where a mark that is not shown is put: off the picture, so that it comes and goes
/// there and not from somewhere on it (to `eidos motion`, a point off the picture is
/// nowhere).
const AWAY: Vec2 = Vec2::new(-10_000.0, -10_000.0);

/// An empty rectangle: nothing goes there.
const NONE: Rect = (Vec2::ZERO, Vec2::ZERO);

fn has_room(r: Rect) -> bool {
    r.1.x - r.0.x > 2.0 && r.1.y - r.0.y > 2.0
}

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Text sizes: words, small print.
    text: f32,
    small: f32,
    tabs: [Rect; 3],
    again: Rect,
    /// The streams, the chart under them, and the strip under that with the handles.
    rows: Rect,
    chart: Rect,
    strip: Rect,
    /// The gamma function's chart (the waits) or the Poisson's bars (the tie).
    side: Rect,
    /// The formulas beside the waits' chart, or the sentence under the tie's.
    card: Rect,
    /// The third picture: each pair's scatter and the histogram of its shares.
    scatter: [Rect; 2],
    hist: [Rect; 2],
    /// Too small a canvas for the charts.
    compact: bool,
}

impl Layout {
    fn of(view: Vec2, inset: f32, picture: Picture) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 640.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 12.0) };
        let m = if narrow { 8.0 } else { 20.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 12.0 };
        let bh = 24.0;
        let tabs: [Rect; 3] = if narrow {
            let r = plot::even_row(3, m, view.x - m, top, bh, 6.0);
            [r[0], r[1], r[2]]
        } else {
            let mut x = m;
            let mut out = [NONE; 3];
            for (i, (word, _)) in PICTURES.iter().enumerate() {
                let w = text_width(word, small) + 24.0;
                out[i] = (Vec2::new(x, top), Vec2::new(x + w, top + bh));
                x += w + 6.0;
            }
            out
        };
        let head = top + bh + if narrow { 8.0 } else { 14.0 };
        let mut lay = Layout { view, narrow, text, small, tabs, again: NONE, rows: NONE, chart: NONE, strip: NONE, side: NONE, card: NONE, scatter: [NONE; 2], hist: [NONE; 2], compact: false };
        match picture {
            Picture::Share => lay.share(head, m),
            _ => lay.charts(head, m, picture),
        }
        lay
    }

    /// The first two pictures: the streams, the chart under them, the strip; the side
    /// chart beside them on a wide canvas, under them otherwise.
    fn charts(&mut self, head: f32, m: f32, picture: Picture) {
        let (view, narrow) = (self.view, self.narrow);
        let column = if !narrow && view.x >= 900.0 { (view.x * 0.28).clamp(250.0, 340.0) } else { 0.0 };
        let left = if narrow { 40.0 } else { 54.0 };
        let x0 = m + left;
        // (room at the right of the waits' chart for its scale of counts)
        let scale = if picture == Picture::Waits { if column > 0.0 { 44.0 } else { 30.0 } } else { 0.0 };
        let x1 = view.x - m - if column > 0.0 { column + 20.0 + scale } else { 8.0 + scale };
        let row_h = if narrow { 11.0 } else { 15.0 };
        // (the streams' title: two lines on a narrow canvas)
        let title = if narrow { 2.0 * (self.small + 4.0) } else { self.text };
        let rows_top = head + title + if narrow { 8.0 } else { 12.0 };
        self.rows = (Vec2::new(x0, rows_top), Vec2::new(x1, rows_top + ROWS as f32 * row_h));
        if picture == Picture::Waits {
            let w = text_width("▶ again", self.small) + 22.0;
            let h = if narrow { 20.0 } else { 22.0 };
            let right = view.x - m - if column > 0.0 { column + 20.0 } else { 4.0 };
            self.again = (Vec2::new(right - w, head - 4.0), Vec2::new(right, head - 4.0 + h));
        }
        let chart_top = self.rows.1.y + if narrow { 40.0 } else { 52.0 };
        let strip_h = if narrow { 22.0 } else { 26.0 };
        let axis = if narrow { 36.0 } else { 44.0 };
        let sentence = match (picture, narrow) {
            (Picture::Tie, true) => 4.0 * (self.small + 5.0) + 6.0,
            (Picture::Tie, false) => 2.0 * (self.text + 7.0) + 14.0,
            _ => 0.0,
        };
        let room = view.y - chart_top - strip_h - axis - sentence - 6.0;
        // under the chart on a narrow canvas: the side chart, with its title and axis
        let (side_h, side_extra) = if column > 0.0 {
            (0.0, 0.0)
        } else {
            let (share, least, most) = if picture == Picture::Tie { (0.42, 70.0, 220.0) } else { (0.3, 60.0, 150.0) };
            let h = (room * share).clamp(least, most);
            // (its title above, its axis's numbers and name below)
            let extra = 40.0 + axis;
            if room - h - extra >= 90.0 {
                (h, extra)
            } else {
                (0.0, 0.0)
            }
        };
        let chart_bottom = chart_top + room - side_h - side_extra;
        self.chart = (Vec2::new(x0, chart_top), Vec2::new(x1, chart_bottom.max(chart_top + 1.0)));
        self.strip = (Vec2::new(x0, self.chart.1.y + 4.0), Vec2::new(x1, self.chart.1.y + 4.0 + strip_h));
        if column > 0.0 {
            let c0 = view.x - m - column + 50.0;
            let c1 = view.x - m - 4.0;
            if picture == Picture::Waits {
                let top = rows_top + 26.0;
                let h = (0.3 * (view.y - top)).clamp(120.0, 220.0);
                self.side = (Vec2::new(c0, top), Vec2::new(c1, top + h));
                self.card = (Vec2::new(view.x - m - column, top + h + 46.0), Vec2::new(c1, view.y - m));
            } else {
                self.side = (Vec2::new(c0, chart_top), Vec2::new(c1, self.chart.1.y));
            }
        } else if side_h > 0.0 {
            let top = self.strip.1.y + axis + 40.0;
            self.side = (Vec2::new(x0, top), Vec2::new(x1, top + side_h));
        }
        if picture == Picture::Tie {
            self.card = (Vec2::new(m, view.y - sentence), Vec2::new(view.x - m, view.y - 4.0));
        }
        self.compact = self.chart.1.y - self.chart.0.y < 60.0 || x1 - x0 < 120.0;
    }

    /// The third picture: the two pairs side by side on a wide canvas, one above the
    /// other otherwise, each a scatter and under it the histogram of its shares.
    fn share(&mut self, head: f32, m: f32) {
        let (view, narrow) = (self.view, self.narrow);
        let left = if narrow { 40.0 } else { 50.0 };
        let axis = if narrow { 30.0 } else { 34.0 };
        // (two lines of numbers under each histogram: three on a narrow canvas, where they wrap)
        let numbers = if narrow { 3.0 * (self.small + 4.0) + 4.0 } else { 2.0 * (self.small + 5.0) + 4.0 };
        if narrow {
            let block = (view.y - head - 4.0) / 2.0;
            for c in 0..2 {
                let top = head + c as f32 * block + self.text + 26.0;
                let room = block - (self.text + 26.0) - 2.0 * axis - 22.0 - numbers - 6.0;
                let h1 = (room * 0.6).max(1.0);
                let h2 = (room - h1).max(1.0);
                self.scatter[c] = (Vec2::new(m + left, top), Vec2::new(view.x - m - 4.0, top + h1));
                let hist_top = top + h1 + axis + 22.0;
                self.hist[c] = (Vec2::new(m + left, hist_top), Vec2::new(view.x - m - 4.0, hist_top + h2));
            }
        } else {
            let gap = 40.0;
            let w = (view.x - 2.0 * m - gap) / 2.0;
            let top = head + 2.0 * (self.text + 5.0) + 30.0;
            let room = view.y - top - 2.0 * axis - 34.0 - numbers - 10.0;
            let h1 = (room * 0.58).max(1.0);
            let h2 = (room - h1).max(1.0);
            for c in 0..2 {
                let x0 = m + c as f32 * (w + gap);
                self.scatter[c] = (Vec2::new(x0 + left, top), Vec2::new(x0 + w, top + h1));
                let hist_top = top + h1 + axis + 34.0;
                self.hist[c] = (Vec2::new(x0 + left, hist_top), Vec2::new(x0 + w, hist_top + h2));
            }
        }
        self.compact = self.scatter.iter().chain(&self.hist).any(|r| r.1.y - r.0.y < 40.0 || r.1.x - r.0.x < 100.0);
    }
}

/// Dots on the screen, each its own size and colour, in dot batch `k` (one whose count
/// is fixed from frame to frame, the unseen ones drawn clear in their places).
fn push_dots(f: &mut Frame, k: u8, dots: &[(Vec2, f32, Color)]) {
    let placed: Vec<(Vec3, f32, Color)> = dots.iter().map(|&(p, s, c)| (f.hud(if p.is_finite() { p } else { Vec2::ZERO }), s, c)).collect();
    let batch = plot::dot_batch(f, k);
    for (p, s, c) in placed {
        batch.push(p, s, c);
    }
}

/// A density across a chart as points on the screen at fixed places across it (from a
/// thousandth of the way, not 0, where a gamma of shape below 1 is infinite), each
/// `scale` times as high as the density, held inside the chart (a curve that runs off
/// the top runs along it): the same number of points in every frame, each moving
/// smoothly with the shape, which a curve resampled along its length would not do as a
/// spike at 0 comes and goes.
fn curve_points(p: &Plot, pdf: impl Fn(f64) -> f64, scale: f64) -> Vec<Vec2> {
    let n = 400;
    let [a, b] = p.x;
    (0..=n)
        .map(|i| {
            let x = a + (b - a) * (0.001 + 0.999 * i as f64 / n as f64);
            // (not worked out at all where it is not shown)
            let y = if scale == 0.0 { 0.0 } else { scale * pdf(x) };
            let y = if y.is_finite() { y.max(p.y[0]).min(p.y[1]) } else if y > 0.0 { p.y[1] } else { p.y[0] };
            p.at(x, y)
        })
        .collect()
}

/// The density of a gamma (or of any other law) as a function, with what does not
/// depend on x worked out once: a curve evaluates it at hundreds of points a frame.
fn fast_density(law: &Dist) -> impl Fn(f64) -> f64 + '_ {
    let gamma = match *law {
        Dist::Gamma { shape, rate } if law.valid() => Some((shape, rate, shape * rate.ln() - ln_gamma(shape))),
        _ => None,
    };
    move |x: f64| match gamma {
        Some((shape, rate, front)) if x > 0.0 && x.is_finite() => (front + (shape - 1.0) * x.ln() - rate * x).exp(),
        _ => Law::density(law, x),
    }
}

/// A point of a chart on the screen, held inside it, and whether it was inside.
fn held_in(p: &Plot, x: f64, y: f64) -> (Vec2, bool) {
    let at = p.at(x, y);
    if !at.is_finite() {
        return (p.rect.0, false);
    }
    let inside = plot::within(at, p.rect, 0.5);
    (at.max(p.rect.0).min(p.rect.1), inside)
}

impl Scene for GammaScene {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.story.playing || self.moving || self.held.is_some()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("green dots under the chart: drag the mean and the spread    white dot: drag the time $t$    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(ui, r"Events come at random at a steady rate $\lambda$, each regardless of the others. The wait from one to the next is exponential, and the wait for the $k$-th is the sum of $k$ of those waits: a gamma distribution with shape $k$ and rate $\lambda$. Its density, for $x > 0$:");
        ui::equation(ui, r"f(x) = \frac{\lambda^{\alpha} x^{\alpha - 1} e^{-\lambda x}}{\Gamma(\alpha)}");
        ui::note(ui, r"Here the two numbers are the shape $\alpha$ and the rate $\lambda$. Many books use the scale $\theta = 1/\lambda$ in place of the rate, writing $\mathrm{Gamma}(\alpha, \theta)$: check which one a book means. The shape need not be whole: $\Gamma(\alpha)$, which is $(\alpha - 1)!$ at whole numbers, fills in between. It is a common model for positive amounts that lean to the right, waiting times above all; what makes it fit a wait is that the wait is a total of several independent exponential pieces at one rate.");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The gamma");
        let mut which = PICTURES.iter().position(|p| p.1 == self.picture).unwrap_or(0);
        let names: Vec<&str> = PICTURES.iter().map(|p| p.0).collect();
        if ui::choice(ui, &names, &mut which) {
            self.picture = PICTURES[which].1;
        }
        let mut shape = self.shape as f32;
        if ui::slider_log(ui, r"shape $\alpha$", &mut shape, SHAPES[0] as f32..=SHAPES[1] as f32) {
            self.shape = snap_shape(shape as f64);
            self.changed();
        }
        let mut rate = self.rate as f32;
        if ui::slider_log(ui, r"rate $\lambda$", &mut rate, RATES[0] as f32..=RATES[1] as f32) {
            self.rate = rate as f64;
            self.changed();
        }
        match self.picture {
            Picture::Waits => {
                ui::note(ui, r"Or drag the green dots under the chart. The one at the mean moves the mean $\alpha/\lambda$ and keeps the shape: time is stretched, and only the rate changes. The one a standard deviation above it sets the spread $\sqrt{\alpha}/\lambda$, and with it the shape, which lands on a whole number when it comes near one: a number of events, and the streams of events are drawn.");
                let mut c = COMPARES.iter().position(|p| p.1 == self.compare).unwrap_or(0);
                let names: Vec<&str> = COMPARES.iter().map(|p| p.0).collect();
                ui::words(ui, "compare with", 12.5, pal::DIM);
                if ui::choice(ui, &names, &mut c) {
                    self.compare = COMPARES[c].1;
                }
                if ui::buttons(ui, &["run the streams again"]).is_some() {
                    self.again();
                }
                ui::note(ui, r"Waits at different rates do not add to a gamma. One wait at rate 1 and one at rate 3 add to a total with mean $4/3$ and variance $10/9$; the one gamma with that mean and variance (shape 1.6, rate 1.2) differs from it by up to 0.018 in cumulative probability.");
            }
            Picture::Tie => {
                let mut t = self.t as f32;
                if ui::slider(ui, r"time $t$", &mut t, 0.05..=60.0) {
                    self.t = (t as f64).max(0.01);
                }
                ui::note(ui, r"Or drag the white dot under the chart. The number of events waited for, $k$, is the shape rounded to a whole number.");
            }
            Picture::Share => {
                let mut a = self.pair[0] as f32;
                if ui::slider_log(ui, r"first shape $a$", &mut a, PAIR_SHAPES[0] as f32..=PAIR_SHAPES[1] as f32) {
                    self.pair[0] = a as f64;
                }
                let mut b = self.pair[1] as f32;
                if ui::slider_log(ui, r"second shape $b$", &mut b, PAIR_SHAPES[0] as f32..=PAIR_SHAPES[1] as f32) {
                    self.pair[1] = b as f64;
                }
                let names: Vec<&str> = CONTRASTS.iter().map(|p| p.0).collect();
                ui::words(ui, "beside them, a pair that is not", 12.5, pal::DIM);
                ui::choice(ui, &names, &mut self.contrast);
                ui::note(ui, r"Gammas at two rates: the first at $\lambda$, the second at $3\lambda$. The left pair's totals are gammas too, of shape $a + b$: gammas with one rate add, and their shapes add.");
            }
        }

        ui::section(ui, "Reading the picture");
        match self.picture {
            Picture::Waits => ui::key(
                ui,
                &[
                    (TRUTH, r"green: the gamma's density, its peak, median and mean; under the chart, the mean $\pm$ one standard deviation (drag the dots)"),
                    (DATA, r"cyan: the waits (each the time of a stream's $k$-th event), their histogram, and in the streams the waits from event to event, end to end"),
                    (ESTIMATE, "yellow, under the chart: the mean of the waits, once they have all landed"),
                    (OTHER, "orange: what the gamma is compared with"),
                    (pal::BLUE, r"blue: the gamma function $\Gamma(x)$, the white dots on it the factorials"),
                ],
            ),
            Picture::Tie => ui::key(
                ui,
                &[
                    (TRUTH, r"green: the gamma's density (the wait for the $k$-th event), and the Poisson's bars (the count by $t$)"),
                    (ALARM, r"pink: the wait past $t$, and the equal probabilities: the gamma's area beyond $t$, the Poisson's bars below $k$"),
                    (DATA, r"cyan: the streams' waits, end to end, up to the $k$-th event"),
                    (pal::WHITE, r"white: the time $t$ (drag the dot under the chart)"),
                ],
            ),
            Picture::Share => ui::key(
                ui,
                &[
                    (DATA, "cyan: the third of the pairs with the smallest totals, and the histogram of their shares"),
                    (OTHER, "orange: the third with the largest totals, and their shares"),
                    (pal::DIM, "grey: the middle third"),
                    (TRUTH, r"green: the beta $(a, b)$ density, what the share of two gammas with one rate must be"),
                ],
            ),
        }
        ui::section(ui, "Words");
        ui::term(ui, "Rate:", r"$\lambda$, the events per unit of time; the scale $1/\lambda$ stretches the curve without changing its form.");
        ui::term(ui, "Shape:", r"$\alpha$, the number of events waited for when it is whole; it sets the form of the curve: the spread over the mean is $1/\sqrt{\alpha}$.");
        ui::term(ui, "Exponential distribution:", r"the wait for one event, the gamma with shape 1: density $\lambda e^{-\lambda x}$.");
        ui::term(ui, "Gamma function:", r"$\Gamma(\alpha) = \int_0^\infty x^{\alpha - 1} e^{-x}\,dx$. It is $(k - 1)!$ at whole $k$, and $\Gamma(\alpha + 1) = \alpha\,\Gamma(\alpha)$ for every $\alpha > 0$.");
        ui::term(ui, "Skewness:", r"how lopsided a distribution is: 0 for a symmetric one; $2/\sqrt{\alpha}$ for the gamma.");
        ui::term(ui, "Chi-square:", r"with $\nu$ degrees of freedom, the sum of the squares of $\nu$ independent standard normal numbers: the gamma with shape $\nu/2$ and rate $1/2$. So the variance $s^2$ of $n$ independent values from a bell of spread $\sigma$ is a gamma, with shape $(n - 1)/2$ and rate $(n - 1)/(2\sigma^2)$.");
        ui::term(ui, "Beta distribution:", r"on 0 to 1, with density in proportion to $x^{a-1}(1-x)^{b-1}$: the share $X/(X + Y)$ of two independent gammas with one rate, of shapes $a$ and $b$. Several such gammas, each divided by their total, make a Dirichlet distribution.");
        ui::term(ui, "Negative binomial:", r"a Poisson count whose mean is drawn from a gamma (shape $r$, rate $\beta$): the number of failures before the $r$-th success, at a chance of success $\beta/(1 + \beta)$.");
        ui::term(ui, "Conjugate prior:", r"a gamma belief about a rate stays a gamma after Poisson counts or exponential waits are seen: its shape gains the events counted, its rate the time watched.");
        ui::term(ui, "Maximum entropy:", r"of all distributions on the positive numbers with a given mean and a given mean of $\ln x$, the gamma has the largest entropy: in that sense it adds the least beyond those two.");
        ui::term(ui, "Largest gap:", "the greatest distance between two cumulative curves: no interval's probability differs between them by more than twice it.");

        ui::section(ui, "Numbers");
        match self.picture {
            Picture::Waits => self.numbers_waits(ui),
            Picture::Tie => self.numbers_tie(ui),
            Picture::Share => self.numbers_share(ui),
        }
        ui::see_also(
            ui,
            &[
                ("exponential", "the wait for one event"),
                ("poisson", "the count of events in a stretch of time"),
                ("beta", "the share of two gammas"),
                ("chisqf", "sums of squares: chi-square, a gamma"),
                ("conjugate", "a gamma belief about a rate"),
                ("maxent", "the gamma as the most spread-out"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        plot::hold(f, &KINDS, &DASHED, &DOTS);
        let mut lay = Layout::of(f.view_size(), f.top_inset, self.picture);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0 || lay.compact;
        if !tiny && self.tabs(f, &lay) {
            lay = Layout::of(f.view_size(), f.top_inset, self.picture);
        }
        self.story.advance(f.dt);
        if !f.handles.dragging() {
            self.held = None;
        }
        let snap = self.canvas != Some((lay.view, self.picture));
        if snap && !tiny {
            self.canvas = Some((lay.view, self.picture));
        }
        self.follow(f.real_dt, snap);
        if tiny || lay.compact {
            self.held = None;
            return;
        }
        match self.picture {
            Picture::Waits => self.draw_waits(f, &lay),
            Picture::Tie => self.draw_tie(f, &lay),
            Picture::Share => self.draw_share(f, &lay),
        }
    }
}

impl GammaScene {
    /// The buttons over the picture: the three pictures (and, in the first, the film's).
    /// Says whether the picture changed.
    fn tabs(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let mut changed = false;
        for (r, (word, picture)) in lay.tabs.iter().zip(PICTURES) {
            if button(f, *r, word, lay.small, self.picture == picture) && self.picture != picture {
                self.picture = picture;
                changed = true;
            }
        }
        if !changed && self.picture == Picture::Waits && has_room(lay.again) && button(f, lay.again, "▶ again", lay.small, self.story.playing) {
            self.again();
        }
        changed
    }

    /// The shape and rate the curves are drawn with: gliding to the ones set (exactly
    /// those once there).
    fn drawn(&self) -> (f64, f64) {
        let goal = [self.shape.ln() as f32, self.rate.ln() as f32];
        if self.look.law.shown == goal || self.look.law.shown.len() != 2 {
            (self.shape, self.rate)
        } else {
            ((self.look.law.get(0) as f64).exp(), (self.look.law.get(1) as f64).exp())
        }
    }

    /// Everything that glides, `dt` seconds nearer its goal (there at once with `snap`).
    /// A range on which a handle is held stays where it is while it is held.
    fn follow(&mut self, dt: f32, snap: bool) {
        let goals = self.goals();
        let dt = if snap { 1e6 } else { dt };
        let f32s = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
        let mut moving = false;
        // (while a handle is held too: the shape it sets lands on whole numbers, and the
        // curve glides there rather than jumping)
        let law = [self.shape.ln() as f32, self.rate.ln() as f32];
        moving |= self.look.law.follow(&law, dt, false);
        let mut ranges = goals;
        if let (Some(_), Some(kept)) = (self.held, self.ranges) {
            ranges.waits = kept.waits;
            ranges.tie[..2].copy_from_slice(&kept.tie[..2]);
        }
        self.ranges = Some(ranges);
        moving |= self.look.waits.follow(&f32s(&ranges.waits), dt, false);
        moving |= self.look.tie.follow(&f32s(&ranges.tie), dt, false);
        moving |= self.look.gf.follow(&f32s(&ranges.gf), dt, false);
        let fade = [(self.compare == Compare::Bell) as u8 as f32, (self.compare == Compare::Shapes) as u8 as f32];
        moving |= self.look.fade.follow(&fade, dt, false);
        if self.picture == Picture::Share {
            let kept = self.pairs();
            let share = [kept.ends[0], kept.tops[0], kept.ends[1], kept.tops[1]].map(|v| v as f32);
            moving |= self.look.share.follow(&share, dt, false);
        }
        self.moving = moving;
    }

    // ----- the first picture: the waits ----------------------------------------------------

    fn draw_waits(&mut self, f: &mut Frame, lay: &Layout) {
        let goals = self.in_force();
        let (xmax, ymax) = (self.look.waits.get(0) as f64, self.look.waits.get(1) as f64);
        let chart = Plot::new(lay.chart, [0.0, xmax], [0.0, ymax]);
        let rows = Plot::new(lay.rows, [0.0, xmax], [0.0, ROWS as f64]);
        let strip = Plot::new(lay.strip, [0.0, xmax], [0.0, 1.0]);
        self.waits_handles(f, &strip);
        let (shape, rate) = self.drawn();
        let law = gamma(shape, rate);
        let pdf = |x: f64| Law::density(&law, x);
        let size = lay.small;

        // the streams
        let k = whole(self.shape);
        let what = match k {
            Some(k) => format!(r"{} of the {} streams, events at rate $\lambda = {}$: {} {} end to end to the {} event", ROWS, num_count(WAITS), num_short(self.rate, 3), if k == 1 { "one wait".to_string() } else { format!("{k} waits") }, "(cyan)", ordinal(k)),
            None => format!(r"shape $\alpha = {}$: not a whole number of events", num_short(self.shape, 3)),
        };
        self.streams_title(f, lay, &what);
        if k.is_none() {
            let words = format!("No stream of events gives this wait: the {} below are drawn from the gamma itself. At a whole shape the streams come back.", num_count(WAITS));
            wrapped_px(f, lay.rows.0 + Vec2::new(0.0, 4.0), lay.rows.1.x - lay.rows.0.x, &words, lay.small, pal::DIM);
        }
        let cursor = (self.story.playing && self.story.rows && self.story.cursor() < 1.0).then(|| self.story.cursor() * self.story.reach);
        self.draw_streams(f, &rows, k, rate, cursor, None, lay);

        // the histogram of the waits landed, and those on their way
        let waits = self.waits();
        let (weights, _) = self.story.weights(WAITS, &waits);
        let end = goals.waits[0];
        let w = end / BINS as f64;
        let mut counts = vec![0.0f64; BINS];
        for (x, wt) in waits.iter().zip(&weights) {
            if *wt > 0.0 && *x >= 0.0 && *x < end {
                counts[((x / w) as usize).min(BINS - 1)] += wt;
            }
        }
        // (scaled as a density of all the waits, so that the bars pile up to the curve as
        // the waits land, and the scale of counts holds still)
        let per = 1.0 / (WAITS as f64 * w);
        let heights: Vec<f64> = counts.iter().map(|c| c * per).collect();
        self.moving |= self.hist.follow(0, &heights, f.real_dt);
        let shown = self.hist.heights();
        let whole_counts: Vec<u64> = counts.iter().map(|c| c.round() as u64).collect();
        if !chart.histogram(f, 0.0, w, &shown, &whole_counts, DATA.a(0.42), size) {
            chart.count_scale(f, SCALE, per, size);
        }
        let bar_top = |x: f64| if x >= 0.0 && x < end { shown.get(((x / w) as usize).min(BINS - 1)).copied().unwrap_or(0.0) } else { 0.0 };
        let offset = if self.story.rows { ROWS } else { 0 };
        if self.story.playing {
            self.story.rain.draw(f, &chart, &waits[offset.min(waits.len())..], bar_top, 6.0, DATA);
        }
        // the streams' waits dropping from their rows into their bars (one not falling
        // is put off the picture: it comes and goes there, not from a corner)
        let mut drops = Vec::with_capacity(ROWS);
        for (i, &x) in waits.iter().take(ROWS).enumerate() {
            let p = if self.story.playing && self.story.rows { self.story.drop(x) } else { -1.0 };
            let row = ROWS as f64 - i as f64 - 0.5;
            if (0.0..1.0).contains(&p) && x <= xmax {
                let (from, _) = held_in(&rows, x, row);
                let (to, _) = held_in(&chart, x, bar_top(x));
                drops.push((from.lerp(to, (p * p) as f32), 7.0, DATA));
            } else {
                drops.push((AWAY, 7.0, Color::CLEAR));
            }
        }
        push_dots(f, DROPS, &drops);

        // the curves (what is compared with the gamma rises from the axis as it comes)
        plot::path_of(f, CURVE, &curve_points(&chart, fast_density(&law), 1.0), 2.2, TRUTH);
        let (_, others) = self.laws();
        let fade = [self.look.fade.get(0).clamp(0.0, 1.0), self.look.fade.get(1).clamp(0.0, 1.0)];
        for (i, d) in others.iter().enumerate() {
            let seen = if i == 0 { fade[0] } else { fade[1] };
            plot::path_of(f, OTHERS, &curve_points(&chart, fast_density(d), seen as f64), 1.8, OTHER.a(0.95 * seen));
        }
        // the peak, the median and the mean
        let mode = Law::mode(&law).unwrap_or(0.0);
        let median = Law::median(&law);
        let mean = shape / rate;
        for x in [mode, median, mean] {
            let top = pdf(x).min(ymax);
            let (a, _) = held_in(&chart, x, 0.0);
            let (b, _) = held_in(&chart, x, if top.is_finite() { top } else { ymax });
            plot::line_of(f, MARKS, a, b, 1.3, TRUTH.a(0.8));
        }

        // the labels of the chart
        let name_x = Law::quantile(&law, 0.8);
        let at = |x: f64, y: f64| chart.at(x, y.min(ymax));
        let peak_word = if shape < 1.0 {
            "highest at 0, where the density is infinite".to_string()
        } else {
            format!("peak {}", num_sig(mode, 3))
        };
        let mut labels = vec![
            Label::new(at(name_x, pdf(name_x)) + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!(r"gamma, $\alpha = {}$, $\lambda = {}$", num_short(shape, 3), num_short(rate, 3)), TRUTH)
                .key("curve")
                .leader(at(name_x, pdf(name_x))),
            Label::new(at(mode, pdf(mode)) + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, peak_word, TRUTH).or(at(mode, pdf(mode)) + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).key("peak").leader(at(mode, pdf(mode))),
            Label::new(at(median, pdf(median)) + Vec2::new(6.0, -14.0), Align2::LEFT_BOTTOM, format!("median {}", num_sig(median, 3)), TRUTH).key("median").leader(at(median, pdf(median))),
            Label::new(at(mean, pdf(mean)) + Vec2::new(8.0, 2.0), Align2::LEFT_TOP, format!("mean {}", num_sig(mean, 3)), TRUTH).key("mean").leader(at(mean, pdf(mean))),
        ];
        // what it is compared with: named on their curves (unseen while they are not shown)
        let mut compare_labels = Vec::new();
        {
            let d = &others[0];
            let p = if fade[0] > 0.5 {
                let x = Law::quantile(d, 0.25);
                at(x, Law::density(d, x))
            } else {
                Vec2::NAN
            };
            // (the gap is a search of its own: worked out only while it is shown)
            let gap = if fade[0] > 0.0 { num_sig(self.bell_gap().0, 2) } else { "?".to_string() };
            compare_labels.push(Label::new(p + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, format!("normal, same mean and sd: largest gap {gap}"), OTHER).key("bell").leader(p));
            for (i, d) in others[1..].iter().enumerate() {
                let Dist::Gamma { shape: s, .. } = *d else { continue };
                let p = if fade[1] > 0.5 {
                    let x = Law::quantile(d, if i == 0 { 0.7 } else { 0.2 });
                    at(x, Law::density(d, x))
                } else {
                    Vec2::NAN
                };
                let word = if s == 1.0 { r"$\alpha = 1$, the exponential".to_string() } else { format!(r"$\alpha = {}$", num_short(s, 3)) };
                let (off, align) = if i == 0 { (Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM) } else { (Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM) };
                compare_labels.push(Label::new(p + off, align, word, OTHER).key(("shape", i as u32)).leader(p));
            }
        }
        labels.extend(compare_labels);
        self.moving |= self.labels[0].place(f, lay.chart, size, LEADERS, labels);

        // the strip: the mean, a standard deviation either side, the waits' mean
        let sd = shape.sqrt() / rate;
        let (lo, _) = held_in(&strip, (mean - sd).max(0.0), 0.5);
        let (hi, _) = held_in(&strip, mean + sd, 0.5);
        plot::line_of(f, MARKS, lo, hi, 4.0, TRUTH.a(0.5));
        let landed_waits: Vec<f64> = waits.iter().zip(&weights).filter(|(_, w)| **w >= 1.0).map(|(x, _)| *x).collect();
        let sample_mean = (!landed_waits.is_empty()).then(|| crate::math::stats::mean(&landed_waits));
        // (the waits' mean, once they have all landed: while they land it leaps about)
        let (m0, seen) = held_in(&strip, sample_mean.unwrap_or(mean), 0.0);
        let (m0, tick) = if !self.story.playing && sample_mean.is_some() && seen { (m0, ESTIMATE) } else { (AWAY, Color::CLEAR) };
        plot::line_of(f, MARKS, m0, m0 - Vec2::new(0.0, lay.strip.1.y - lay.strip.0.y), 2.0, tick);
        // (named in the margin at its left, where the bar never goes)
        let name = if lay.narrow { r"$\pm$ sd" } else { r"mean $\pm$ sd" };
        f.text_px(Vec2::new(lay.strip.0.x - 6.0, 0.5 * (lay.strip.0.y + lay.strip.1.y)), name, size, pal::DIM, Align2::RIGHT_CENTER);
        // (the handles are drawn by `waits_handles`, above)
        self.axes[0].x(f, &strip, [0.0, goals.waits[0]], r"time $x$: the wait", size);
        self.axes[1].y(f, &chart, [0.0, goals.waits[1]], "density", size);
        let title = match k {
            Some(k) => format!(r"the wait for the {} event: {} waits (cyan) and the gamma (green)", ordinal(k), num_count(WAITS)),
            None => format!(r"{} draws (cyan) and the gamma (green)", num_count(WAITS)),
        };
        chart.title(f, &title, if lay.narrow { size } else { lay.text });

        if has_room(lay.side) {
            self.draw_gamma_fn(f, lay);
        }
        if has_room(lay.card) {
            self.draw_card(f, lay, sample_mean, &landed_waits);
        }
    }

    /// The mean moved to `x`, the shape kept: time stretched, only the rate changes.
    fn set_mean(&mut self, x: f64) {
        if x > 0.0 && x.is_finite() {
            self.rate = (self.shape / x).max(RATES[0]).min(RATES[1]);
            self.changed();
        }
    }

    /// One standard deviation above the mean moved to `x`, the mean kept: the shape is
    /// (mean / sd)², taken to a whole number (or a half) where it is near one.
    fn set_spread(&mut self, x: f64) {
        let mean = self.shape / self.rate;
        if !x.is_finite() {
            return;
        }
        let sd = (x - mean).max(mean / SHAPES[1].sqrt());
        let shape = snap_shape((mean / sd).powi(2));
        self.shape = shape;
        self.rate = (shape / mean).max(RATES[0]).min(RATES[1]);
        self.changed();
    }

    /// The words over the streams: a line on a wide canvas, up to two on a narrow one (as
    /// far as the film's button).
    fn streams_title(&self, f: &mut Frame, lay: &Layout, text: &str) {
        let left = lay.rows.0.x - if lay.narrow { 32.0 } else { 44.0 };
        if lay.narrow {
            let right = if has_room(lay.again) { lay.again.0.x - 6.0 } else { lay.view.x - 8.0 };
            let top = lay.rows.0.y - 8.0 - 2.0 * (lay.small + 4.0);
            wrapped_px(f, Vec2::new(left, top), right - left, text, lay.small, pal::TEXT);
        } else {
            f.text_px(Vec2::new(left, lay.rows.0.y - 8.0), text, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        }
    }

    /// The mean's handle and the spread's, on the strip under the waits' chart.
    fn waits_handles(&mut self, f: &mut Frame, strip: &Plot) {
        let mean = self.shape / self.rate;
        let sd = self.shape.sqrt() / self.rate;
        if let Some((x, _)) = strip.handle(f, 1, mean, 0.5, TRUTH) {
            self.held = Some(1);
            self.set_mean(x.max(1e-3 * strip.x[1]));
        }
        if let Some((x, _)) = strip.handle(f, 2, mean + sd, 0.5, TRUTH) {
            self.held = Some(2);
            self.set_spread(x);
        }
    }

    /// The streams: each row one stream of events at the rate set, its first `k` waits
    /// end to end in alternating shades of cyan up to its k-th event (a larger dot), its
    /// later events faint; shown as far as `cursor` (a time) while the film sweeps.
    /// With `t`: the line at t, each stream's count of events by t at its left, and the
    /// part of its wait past t in pink.
    #[allow(clippy::too_many_arguments)]
    fn draw_streams(&mut self, f: &mut Frame, rows: &Plot, k: Option<usize>, rate: f64, cursor: Option<f64>, t: Option<f64>, lay: &Layout) {
        let xmax = rows.x[1];
        let shown_to = cursor.unwrap_or(f64::INFINITY);
        let size = lay.small;
        let mut events = Vec::new();
        let mut kths = Vec::with_capacity(ROWS);
        let streams = k.map(|k| row_events(k, xmax * rate));
        // the k-th events' times, gliding when k steps (a hand on the spread moves it one
        // event on at a time), at once when the streams come or go
        let goal: Vec<f32> = (0..ROWS)
            .map(|i| match (&streams, k) {
                (Some(s), Some(k)) => s.get(i).and_then(|s| s.get(k - 1)).map_or(-1.0, |e| (e / rate) as f32),
                _ => -1.0,
            })
            .collect();
        let snap = self.look.kth.shown.len() != goal.len() || self.look.kth.shown.iter().chain(&goal).any(|v| *v < 0.0);
        if snap {
            self.look.kth.snap(&goal);
        } else {
            self.moving |= self.look.kth.follow(&goal, f.real_dt, false);
        }
        for i in 0..ROWS {
            let y = ROWS as f64 - i as f64 - 0.5;
            let (a, _) = held_in(rows, 0.0, y);
            let (b, _) = held_in(rows, xmax, y);
            plot::line_of(f, LINES, a, b, 1.0, if k.is_some() { pal::DIM.a(0.3) } else { Color::CLEAR });
            let Some(stream) = streams.as_ref().and_then(|s| s.get(i)) else {
                kths.push((AWAY, 9.0, Color::CLEAR));
                continue;
            };
            let k = k.unwrap_or(1);
            let mut before = 0.0;
            for (j, e) in stream.iter().enumerate() {
                let x = e / rate;
                if j < k {
                    // the j-th wait, as far as the cursor has gone
                    let end = x.min(shown_to).min(xmax);
                    if end > before {
                        let (p, _) = held_in(rows, before, y);
                        let (q, _) = held_in(rows, end, y);
                        let shade = if j % 2 == 0 { DATA } else { DATA.a(0.45) };
                        plot::line_of(f, SWEPT, p, q, if lay.narrow { 2.6 } else { 3.4 }, shade);
                    }
                    before = x;
                }
                let (p, inside) = held_in(rows, x, y);
                let seen = inside && x <= shown_to;
                if j + 1 == k {
                    let x = self.look.kth.get(i) as f64;
                    let (p, inside) = held_in(rows, x, y);
                    let seen = inside && x <= shown_to;
                    kths.push((p, if lay.narrow { 7.5 } else { 9.0 }, if seen { DATA } else { Color::CLEAR }));
                } else {
                    let c = if j < k { pal::WHITE.a(0.85) } else { pal::DIM.a(0.55) };
                    events.push((p, if j < k { 4.0 } else { 3.2 }, if seen { c } else { Color::CLEAR }));
                }
            }
            if let Some(t) = t {
                // the part of the wait past t, and the count by t
                let kth = stream.get(k - 1).map_or(f64::NAN, |e| e / rate);
                if kth > t && t < xmax {
                    let (p, _) = held_in(rows, t, y);
                    let (q, _) = held_in(rows, kth.min(xmax), y);
                    plot::line_of(f, SWEPT, p, q, if lay.narrow { 2.6 } else { 3.4 }, ALARM);
                }
                let by_t = stream.iter().take_while(|e| **e / rate <= t).count();
                let (p, _) = held_in(rows, 0.0, y);
                let color = if by_t < k { ALARM } else { DATA };
                f.text_px(p - Vec2::new(8.0, 0.0), num_count(by_t), size, color, Align2::RIGHT_CENTER);
            }
        }
        push_dots(f, EVENTS, &events);
        push_dots(f, KTH, &kths);
        // the cursor, and the line at t
        let line_at = cursor.or(t);
        let (a, seen) = held_in(rows, line_at.unwrap_or(0.0), ROWS as f64);
        let (b, _) = held_in(rows, line_at.unwrap_or(0.0), 0.0);
        let (a, b, color) = if line_at.is_some() && seen { (a, b, pal::WHITE.a(0.8)) } else { (AWAY, AWAY, Color::CLEAR) };
        plot::line_of(f, LINES, a - Vec2::new(0.0, 3.0), b + Vec2::new(0.0, 3.0), 1.4, color);
    }

    /// The gamma function, through the factorials, and where the shape is on it.
    fn draw_gamma_fn(&mut self, f: &mut Frame, lay: &Layout) {
        let goals = self.in_force();
        let (gx, lo, hi) = (self.look.gf.get(0) as f64, self.look.gf.get(1) as f64, self.look.gf.get(2) as f64);
        let p = Plot::new(lay.side, [0.0, gx], [lo, hi]);
        let size = lay.small;
        p.title(f, r"the gamma function $\Gamma(x)$: $(x - 1)!$ at whole $x$", size);
        let lg = |x: f64| ln_gamma(x) / std::f64::consts::LN_10;
        let pts = (1..=480).map(|i| {
            let x = gx * i as f64 / 480.0;
            (x, lg(x))
        });
        p.path_even(f, GF, pts, 300, 1.8, pal::BLUE);
        let mut dots: Vec<(Vec2, f32, Color)> = Vec::with_capacity(102);
        for j in 1..=100 {
            let (at, inside) = held_in(&p, j as f64, lg(j as f64));
            dots.push((at, 4.5, if inside && (j as f64) <= gx { pal::WHITE.a(0.9) } else { Color::CLEAR }));
        }
        let (shape, _) = self.drawn();
        let (at, inside) = held_in(&p, shape, lg(shape));
        dots.push((at, 9.0, if inside { TRUTH } else { Color::CLEAR }));
        push_dots(f, FACTORIALS, &dots);
        let label = Label::new(at + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!("${}$", gamma_words(self.shape)), TRUTH).or(at + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).key("gamma").leader(at);
        self.moving |= self.labels[1].place(f, lay.side, size, LEADERS, vec![label]);
        self.axes[2].x(f, &p, [0.0, goals.gf[0]], "$x$", size);
        self.axes[3].log_y(f, &p, [goals.gf[1], goals.gf[2]], "", size);
    }

    /// The formulas beside the waits' chart, with the numbers as they are.
    fn draw_card(&self, f: &mut Frame, lay: &Layout, sample_mean: Option<f64>, landed: &[f64]) {
        let (a, l) = (self.shape, self.rate);
        let size = lay.small;
        let mut lines = vec![
            (format!(r"shape $\alpha = {}$, rate $\lambda = {}$ (scale $1/\lambda = {}$)", num_short(a, 3), num_short(l, 3), num_short(1.0 / l, 3)), pal::TEXT),
            (format!(r"mean $\alpha/\lambda = {}$", num_sig(a / l, 3)), TRUTH),
            (format!(r"standard deviation $\sqrt{{\alpha}}/\lambda = {}$", num_sig(a.sqrt() / l, 3)), TRUTH),
            (format!(r"spread over mean $1/\sqrt{{\alpha}} = {}$", num_sig(1.0 / a.sqrt(), 3)), TRUTH),
            (format!(r"skewness $2/\sqrt{{\alpha}} = {}$", num_sig(2.0 / a.sqrt(), 3)), TRUTH),
            (format!(r"as a chi-square: $\nu = 2\alpha = {}$ degrees of freedom, divided by $2\lambda = {}$", num_short(2.0 * a, 3), num_short(2.0 * l, 3)), pal::DIM),
        ];
        if let Some(m) = sample_mean {
            let sd = crate::math::stats::sd(landed);
            lines.push((format!("the {} waits landed: mean {}, sd {}", num_count(landed.len()), num_sig(m, 3), num_sig(sd, 3)), DATA));
        }
        let mut y = lay.card.0.y;
        let width = lay.card.1.x - lay.card.0.x;
        for (text, color) in lines {
            if y + size > lay.card.1.y {
                break;
            }
            y += wrapped_px(f, Vec2::new(lay.card.0.x, y), width, &text, size, color) + 4.0;
        }
    }

    // ----- the second picture: the k-th after t, or fewer than k by t ------------------------

    fn draw_tie(&mut self, f: &mut Frame, lay: &Layout) {
        let goals = self.in_force();
        let (xmax, ymax, last, top) = (self.look.tie.get(0) as f64, self.look.tie.get(1) as f64, self.look.tie.get(2) as f64, self.look.tie.get(3) as f64);
        let chart = Plot::new(lay.chart, [0.0, xmax], [0.0, ymax]);
        let rows = Plot::new(lay.rows, [0.0, xmax], [0.0, ROWS as f64]);
        let strip = Plot::new(lay.strip, [0.0, xmax], [0.0, 1.0]);
        if let Some((x, _)) = strip.handle(f, 3, self.t, 0.5, pal::WHITE) {
            self.held = Some(3);
            self.t = x.max(0.01 * xmax).max(0.01);
        }
        let tie = self.tie();
        let (k, rate, t) = (tie.k, tie.rate, tie.t);
        let size = lay.small;
        let law = gamma(k as f64, rate);
        let text_size = if lay.narrow { size } else { lay.text };
        let what = format!(r"{} of the {} streams at rate $\lambda = {}$; at the left, the events by $t = {}$", ROWS, num_count(WAITS), num_short(rate, 3), num_short(t, 3));
        self.streams_title(f, lay, &what);
        self.draw_streams(f, &rows, Some(k), rate, None, Some(t), lay);
        // the gamma, its tail beyond t
        chart.density(f, CURVE, |x| Law::density(&law, x), Some([t, xmax.max(t)]), 2.2, TRUTH, ALARM.a(0.4));
        let (foot, _) = held_in(&chart, t, Law::density(&law, t).min(ymax));
        let label = Label::new(foot + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, format!(r"$P(T_{{{k}}} > {}) = {}$", num_short(t, 3), num_sig(tie.tail, 4)), ALARM).or(foot + Vec2::new(-8.0, -8.0), Align2::RIGHT_BOTTOM).key("tail").leader(foot);
        self.moving |= self.labels[2].place(f, lay.chart, size, LEADERS, vec![label]);
        chart.title(f, &format!(r"the wait $T_{{{k}}}$ for the {} event: gamma, shape {k}, rate {}", ordinal(k), num_short(rate, 3)), text_size);
        self.axes[4].x(f, &strip, [0.0, goals.tie[0]], "time", size);
        self.axes[5].y(f, &chart, [0.0, goals.tie[1]], "density", size);
        f.text_px(Vec2::new(lay.strip.0.x - 6.0, 0.5 * (lay.strip.0.y + lay.strip.1.y)), "$t$", size, pal::DIM, Align2::RIGHT_CENTER);

        // the count by t: the Poisson's bars, those below k in pink
        if has_room(lay.side) {
            let count = Dist::Poisson { mean: (rate * t).max(1e-12) };
            let n = (goals.tie[2].max(last) as usize).min(400);
            let probs: Vec<f64> = (0..=n).map(|j| Law::density(&count, j as f64)).collect();
            self.moving |= self.counts.follow(0, &probs, f.real_dt);
            let bars = Plot::new(lay.side, [-0.5, last + 0.5], [0.0, top]);
            bars.pmf(f, self.counts.first(), &self.counts.heights(), |j| j < k as i64, TRUTH.a(0.5), ALARM.a(0.85));
            let j = (k - 1) as f64;
            let (foot, _) = held_in(&bars, j, Law::density(&count, j).min(top));
            let label = Label::new(foot + Vec2::new(-6.0, -8.0), Align2::RIGHT_BOTTOM, format!(r"$P(N({}) \le {}) = {}$", num_short(t, 3), k - 1, num_sig(tie.fewer, 4)), ALARM).or(foot + Vec2::new(6.0, -8.0), Align2::LEFT_BOTTOM).key("count").leader(foot);
            self.moving |= self.labels[3].place(f, lay.side, size, LEADERS, vec![label]);
            bars.title(f, &format!(r"the count $N({})$ by $t$: Poisson, mean $\lambda t = {}$", num_short(t, 3), num_short(rate * t, 3)), text_size);
            self.axes[6].x(f, &bars, [-0.5, goals.tie[2] + 0.5], r"events by $t$", size);
            self.axes[7].y(f, &bars, [0.0, goals.tie[3]], "probability", size);
        }
        if has_room(lay.card) {
            let kth = ordinal(k);
            let text = format!(
                r"The {kth} event comes after $t = {t}$ exactly when {few} or fewer events have come by then: one statement said twice, so $P(T_{{{k}}} > {t}) = {p} = P(N({t}) \le {few})$. In these {n} streams, {late} had not had their {kth} event by $t$, and the same {late} had had {few} or fewer events.",
                t = num_short(t, 3),
                few = k - 1,
                p = num_sig(tie.tail, 4),
                n = num_count(WAITS),
                late = num_count(tie.late),
            );
            wrapped_px(f, lay.card.0, lay.card.1.x - lay.card.0.x, &text, if lay.narrow { size } else { lay.text }, pal::TEXT);
        }
    }

    // ----- the third picture: share and total ------------------------------------------------

    fn draw_share(&mut self, f: &mut Frame, lay: &Layout) {
        self.pairs();
        let Some(kept) = self.pairs.take() else { return };
        let size = lay.small;
        let text_size = if lay.narrow { size } else { lay.text };
        let [a, b] = self.pair;
        let contrast = CONTRASTS[self.contrast.min(CONTRASTS.len() - 1)].1;
        let beta = Dist::Beta { a, b };
        for c in 0..2 {
            let (end, top) = (self.look.share.get(2 * c) as f64, self.look.share.get(2 * c + 1) as f64);
            let scatter = Plot::new(lay.scatter[c], [0.0, end.max(1e-9)], [0.0, 1.0]);
            let hist = Plot::new(lay.hist[c], [0.0, 1.0], [0.0, top.max(1e-9)]);
            let split = &kept.splits[c];
            let kind = if c == 0 { Pair::Gammas } else { contrast };
            let title = match kind {
                Pair::Gammas => format!(r"$X$, $Y$: gammas with one rate, shapes $a = {}$ and $b = {}$", num_short(a, 3), num_short(b, 3)),
                Pair::Uniform => r"$X$, $Y$: two uniform numbers from 0 to 1".to_string(),
                Pair::LogNormal => r"$X$, $Y$: two log-normal numbers ($\ln X$, $\ln Y$ standard normal)".to_string(),
                Pair::TwoRates => format!(r"$X$, $Y$: gammas, shapes {} and {}, $Y$ at {} times the rate", num_short(a, 3), num_short(b, 3), num_short(SECOND_RATE, 2)),
            };
            let at = Vec2::new(lay.scatter[c].0.x - 40.0, lay.scatter[c].0.y - 26.0);
            wrapped_px(f, at - Vec2::new(0.0, if lay.narrow { text_size + 2.0 } else { 2.0 * text_size + 8.0 }), lay.scatter[c].1.x - at.x, &title, text_size, pal::TEXT);
            let dots: Vec<(Vec2, f32, Color)> = kept.pairs[c]
                .iter()
                .map(|&(total, share)| {
                    let (p, inside) = held_in(&scatter, total, share);
                    let color = if total <= split.cut[0] {
                        DATA
                    } else if total >= split.cut[1] {
                        OTHER
                    } else {
                        pal::DIM.a(0.55)
                    };
                    (p, if lay.narrow { 2.2 } else { 2.8 }, if inside { color.a(0.8) } else { Color::CLEAR })
                })
                .collect();
            push_dots(f, SCATTER[c], &dots);
            for x in split.cut {
                let (p, seen) = held_in(&scatter, x, 0.0);
                let (q, _) = held_in(&scatter, x, 1.0);
                if seen {
                    plot::dashed_of(f, CUTS, p, q, 1.0, pal::WHITE.a(0.45));
                } else {
                    plot::dashed_of(f, CUTS, p, q, 1.0, Color::CLEAR);
                }
            }
            self.axes[8 + 2 * c].x(f, &scatter, [0.0, kept.ends[c]], r"total $X + Y$", size);
            self.axes[9 + 2 * c].y(f, &scatter, [0.0, 1.0], r"share $X/(X + Y)$", size);
            // the histograms of the shares of the smallest and the largest third
            let w = 1.0 / SHARE_BINS as f64;
            for (heights, color) in kept.steps[c].iter().zip([DATA, OTHER]) {
                let mut pts = vec![(0.0, 0.0)];
                for (i, h) in heights.iter().enumerate() {
                    pts.push((i as f64 * w, *h));
                    pts.push(((i + 1) as f64 * w, *h));
                }
                pts.push((1.0, 0.0));
                hist.path_even(f, STEPS, pts, 240, 1.8, color);
            }
            let curve = (1..=400).map(|i| {
                let x = i as f64 / 401.0;
                (x, Law::density(&beta, x))
            });
            hist.path_even(f, STEPS, curve, 240, 2.0, if c == 0 { TRUTH } else { Color::CLEAR });
            let words = [
                format!("correlation of share and total {}", num(split.correlation, 2)),
                format!("largest gap between the two thirds' share curves {}; chance alone gives over {} less than one time in 20", num_short(split.gap, 3), num_sig(chance_gap(split.small.len(), split.large.len()), 2)),
            ];
            let mut y = lay.hist[c].1.y + if lay.narrow { 26.0 } else { 30.0 };
            for (i, wd) in words.iter().enumerate() {
                let color = if i == 1 && split.gap > chance_gap(split.small.len(), split.large.len()) { ALARM } else { pal::TEXT };
                y += wrapped_px(f, Vec2::new(lay.hist[c].0.x - 40.0, y), lay.hist[c].1.x - lay.hist[c].0.x + 40.0, wd, size, color) + 1.0;
            }
            let label_at = |x: f64, y: f64| hist.at(x, y.min(top));
            let peak = |h: &Vec<f64>| h.iter().enumerate().fold((0usize, 0.0f64), |best, (i, v)| if *v > best.1 { (i, *v) } else { best });
            let (i_small, h_small) = peak(&kept.steps[c][0]);
            let (i_large, h_large) = peak(&kept.steps[c][1]);
            let mut labels = vec![
                Label::new(label_at((i_small as f64 + 0.5) * w, h_small) + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, "smallest totals", DATA).or(label_at((i_small as f64 + 0.5) * w, h_small) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM).key("small"),
                Label::new(label_at((i_large as f64 + 0.5) * w, h_large) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, "largest totals", OTHER).or(label_at((i_large as f64 + 0.5) * w, h_large) + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM).key("large"),
            ];
            let bx = 0.92;
            let bp = if c == 0 { label_at(bx, Law::density(&beta, bx)) } else { Vec2::NAN };
            labels.push(Label::new(bp + Vec2::new(-4.0, -8.0), Align2::RIGHT_BOTTOM, format!(r"beta $({}, {})$", num_short(a, 3), num_short(b, 3)), TRUTH).key("beta").leader(bp));
            self.moving |= self.labels[4 + c].place(f, lay.hist[c], size, LEADERS, labels);
            self.axes[12].x(f, &hist, [0.0, 1.0], r"share $X/(X + Y)$", size);
            self.axes[13].y(f, &hist, [0.0, kept.tops[c]], "density", size);
        }
        self.pairs = Some(kept);
    }

    // ----- the numbers in the panel ---------------------------------------------------------

    fn numbers_waits(&mut self, ui: &mut egui::Ui) {
        let (a, l) = (self.shape, self.rate);
        let law = gamma(a, l);
        ui::readout(ui, r"shape $\alpha$", num_short(a, 4));
        ui::readout(ui, r"rate $\lambda$ (scale $1/\lambda$)", format!("{} ({})", num_short(l, 3), num_short(1.0 / l, 3)));
        ui::readout(ui, r"mean $\alpha/\lambda$", num_sig(a / l, 3));
        ui::readout(ui, r"standard deviation $\sqrt{\alpha}/\lambda$", num_sig(a.sqrt() / l, 3));
        ui::readout(ui, r"sd over mean $1/\sqrt{\alpha}$", num_sig(1.0 / a.sqrt(), 3));
        ui::readout(ui, r"peak $(\alpha - 1)/\lambda$", if a < 1.0 { "at 0 (infinite)".to_string() } else { num_sig(Law::mode(&law).unwrap_or(0.0), 3) });
        ui::readout(ui, "median", num_sig(Law::median(&law), 3));
        ui::readout(ui, r"skewness $2/\sqrt{\alpha}$", num_sig(2.0 / a.sqrt(), 3));
        ui::readout(ui, r"$\Gamma(\alpha)$", format!("${}$", num_sig(gamma_fn(a), 4)));
        if self.compare == Compare::Bell {
            ui::readout(ui, "largest gap to the normal", num_sig(self.bell_gap().0, 3));
        }
        let waits = self.waits();
        ui::readout(ui, "waits", num_count(waits.len()));
        ui::readout(ui, "their mean, sd", format!("{}, {}", num_sig(crate::math::stats::mean(&waits), 3), num_sig(crate::math::stats::sd(&waits), 3)));
    }

    fn numbers_tie(&mut self, ui: &mut egui::Ui) {
        let tie = self.tie();
        ui::readout(ui, r"events waited for, $k$", num_count(tie.k));
        ui::readout(ui, r"$P(T_k > t)$, the gamma's tail", num_sig(tie.tail, 6));
        ui::readout(ui, r"$P(N(t) \le k - 1)$, the Poisson's bars", num_sig(tie.fewer, 6));
        ui::readout(ui, r"streams still waiting at $t$", num_count(tie.late));
        ui::readout(ui, r"streams with fewer than $k$ by $t$", num_count(tie.short));
    }

    fn numbers_share(&mut self, ui: &mut egui::Ui) {
        let kept = self.pairs();
        let names = ["gammas", CONTRASTS[kept.key.2.min(CONTRASTS.len() - 1)].0];
        let rows: Vec<(String, String)> = (0..2)
            .flat_map(|c| {
                let s = &kept.splits[c];
                [
                    (format!("{}: correlation", names[c]), num(s.correlation, 3)),
                    (format!("{}: largest gap", names[c]), num_short(s.gap, 3)),
                    (format!("{}: mean share, small and large totals", names[c]), format!("{}, {}", num(crate::math::stats::mean(&s.small), 3), num(crate::math::stats::mean(&s.large), 3))),
                ]
            })
            .collect();
        let chance = chance_gap(PAIRS / 3, PAIRS / 3);
        for (name, value) in rows {
            ui::readout(ui, &name, value);
        }
        ui::readout(ui, "gap exceeded by chance one time in 20", num_sig(chance, 3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::laws;
    use crate::math::stats::{mean, sd};

    /// The largest gap a sample of n from the law itself exceeds one time in 20 (the
    /// one-sample Kolmogorov–Smirnov limit).
    fn chance_one(n: usize) -> f64 {
        (-(0.025f64).ln() / 2.0).sqrt() / (n as f64).sqrt()
    }

    /// The captions of the "things to try", held to account: each set up by the
    /// function its button calls.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // three waits, end to end: each wait is its stream's third event; 2 000 of them
        // under the gamma (3, 1): highest at 2, median 2.67, mean 3; the waits' mean
        // 3.02 and sd 1.83, the curve's sd 1.73
        let mut s = GammaScene::create();
        s.set_up(0);
        assert_eq!((s.picture, s.shape, s.rate, s.compare), (Picture::Waits, 3.0, 1.0, Compare::Nothing));
        assert!(s.story.playing && s.story.rows, "the film plays, with the streams");
        let w = s.waits();
        assert_eq!(w.len(), 2000);
        for (i, x) in w.iter().enumerate().take(50) {
            let events: Vec<f64> = stream(i).take(3).collect();
            assert!((x - events[2]).abs() < 1e-12 && events[0] < events[1] && events[1] < events[2]);
        }
        let law = gamma(3.0, 1.0);
        assert_eq!(Law::mode(&law), Some(2.0));
        assert_eq!(num_sig(Law::median(&law), 3), "2.67");
        assert_eq!(Law::mean(&law), Some(3.0));
        assert_eq!(num_sig(Law::sd(&law).unwrap_or(0.0), 3), "1.73");
        assert_eq!((num_sig(mean(&w), 3), num_sig(sd(&w), 3)), ("3.02".to_string(), "1.83".to_string()));
        assert!(sample_law_gap(&w, &law) < chance_one(w.len()), "the waits are the gamma's: {}", sample_law_gap(&w, &law));

        // a shape below one: no streams; infinite at 0, area 1; median 0.455, mean 1;
        // 504 draws below 0.1, the curve's 24.8 %; Γ(½) = √π = 1.77; the chi-square
        // with 1 degree of freedom, the square of one standard normal number
        s.set_up(1);
        assert!(whole(s.shape).is_none() && !s.story.rows);
        let law = gamma(0.5, 0.5);
        assert!(Law::density(&law, 1e-12) > 1e5 && Law::density(&law, 1e-14) > Law::density(&law, 1e-12));
        let area = laws::integrate(|x| Law::density(&law, x), 0.0, f64::INFINITY);
        assert!((area - 1.0).abs() < 1e-9, "{area}");
        assert_eq!((num_sig(Law::median(&law), 3), Law::mean(&law)), ("0.455".to_string(), Some(1.0)));
        let w = s.waits();
        assert_eq!(w.iter().filter(|&&x| x < 0.1).count(), 504);
        assert_eq!(num(100.0 * Law::cdf(&law, 0.1), 1), "24.8");
        assert!((gamma_fn(0.5) - std::f64::consts::PI.sqrt()).abs() < 1e-12);
        assert_eq!(gamma_words(0.5), r"\Gamma(\tfrac12) = \sqrt{\pi} = 1.77");
        for x in [0.01f64, 0.1, 0.455, 1.0, 3.0, 9.0] {
            let z2 = 2.0 * normal_cdf(x.sqrt()) - 1.0;
            assert!((Law::cdf(&law, x) - z2).abs() < 1e-12 && (Law::cdf(&Dist::ChiSquare { df: 1.0 }, x) - z2).abs() < 1e-12, "at {x}");
        }
        assert!(sample_law_gap(&w, &law) < chance_one(w.len()));

        // one mean, three shapes: shapes 1, 4, 16 at rates ¼, 1, 4, all of mean 4; sd 4,
        // 2, 1; skewness 2, 1, 0.5; peaks 0, 3, 3.75; shape 1 the exponential
        s.set_up(2);
        assert_eq!((s.shape, s.rate, s.compare), (4.0, 1.0, Compare::Shapes));
        let (main, others) = s.laws();
        let three = [others[1], main, others[2]];
        let want = [(1.0, 0.25, 4.0, 2.0, 0.0), (4.0, 1.0, 2.0, 1.0, 3.0), (16.0, 4.0, 1.0, 0.5, 3.75)];
        for (d, (a, r, sdv, skew, peak)) in three.iter().zip(want) {
            assert_eq!(*d, gamma(a, r));
            assert!((Law::mean(d).unwrap_or(0.0) - 4.0).abs() < 1e-12);
            assert!((Law::sd(d).unwrap_or(0.0) - sdv).abs() < 1e-12 && (Law::skewness(d).unwrap_or(0.0) - skew).abs() < 1e-12);
            assert!((Law::mode(d).unwrap_or(-1.0) - peak).abs() < 1e-12);
        }
        for x in [0.0, 0.5, 3.0, 11.0] {
            assert!((Law::density(&others[1], x) - Law::density(&Dist::Exponential { rate: 0.25 }, x)).abs() < 1e-14);
        }

        // the k-th after t: k = 4, rate 1, t = 3: both 0.6472; 1 285 streams still
        // waiting at t, and the same 1 285 with 3 or fewer events
        s.set_up(3);
        assert_eq!((s.picture, s.k(), s.rate, s.t), (Picture::Tie, 4, 1.0, 3.0));
        let tie = s.tie();
        assert!((tie.tail - tie.fewer).abs() < 1e-12);
        assert_eq!(num_sig(tie.tail, 4), "0.6472");
        assert_eq!((tie.late, tie.short), (1285, 1285));
        // (and run by run: the same streams)
        for i in 0..WAITS {
            let events: Vec<f64> = stream(i).take_while(|e| *e <= 60.0).collect();
            let fourth = events.get(3).copied().unwrap_or(f64::INFINITY);
            assert_eq!(fourth > 3.0, events.iter().filter(|e| **e <= 3.0).count() <= 3);
        }

        // share and total: gammas with one rate, shapes 2 and 3: correlation −0.03, gap
        // 0.046, under the 0.061 chance gives one time in 20, both thirds on the beta
        // (2, 3); two uniform numbers: correlation −0.01, gap 0.235
        s.set_up(4);
        assert_eq!((s.picture, s.pair, CONTRASTS[s.contrast].1), (Picture::Share, [2.0, 3.0], Pair::Uniform));
        let (g, u) = (s.pairs_for(0), s.pairs_for(1));
        assert_eq!(s.pairs().pairs[0].len(), 3000);
        assert_eq!((num(g.correlation, 2), num_short(g.gap, 3)), ("−0.03".to_string(), "0.046".to_string()));
        let chance = chance_gap(g.small.len(), g.large.len());
        assert_eq!((g.small.len(), num_sig(chance, 2)), (1000, "0.061".to_string()));
        assert!(g.gap < chance && u.gap > 3.0 * chance);
        let beta = Dist::Beta { a: 2.0, b: 3.0 };
        assert!(sample_law_gap(&g.small, &beta) < chance_one(1000) && sample_law_gap(&g.large, &beta) < chance_one(1000));
        assert_eq!((num(u.correlation, 2), num_short(u.gap, 3)), ("−0.01".to_string(), "0.235".to_string()));
        // a large total needs both large: the uniform pair's share is crowded round ½
        let spread = |v: &[f64]| sd(v);
        assert!(spread(&u.large) < 0.6 * spread(&u.small) && (mean(&u.large) - 0.5).abs() < 0.02);

        // a large shape: a bell: mean 8, sd 1; gap 0.017, skewness 0.25; the gap halves
        // each time the shape is multiplied by four: 0.067, 0.033, 0.017
        s.set_up(5);
        assert_eq!((s.shape, s.rate, s.compare, whole(s.shape)), (64.0, 8.0, Compare::Bell, Some(64)));
        let law = gamma(64.0, 8.0);
        assert_eq!((Law::mean(&law), Law::sd(&law)), (Some(8.0), Some(1.0)));
        assert_eq!(num_sig(Law::skewness(&law).unwrap_or(0.0), 2), "0.25");
        let gaps = [4.0, 16.0, 64.0].map(|a| bell_gap(a).0);
        assert_eq!(gaps.map(|g| num_sig(g, 2)), ["0.067", "0.033", "0.017"]);
        assert!((gaps[0] / gaps[1] - 2.0).abs() < 0.02 && (gaps[1] / gaps[2] - 2.0).abs() < 0.02, "{gaps:?}");
        // (the gap is the same at every rate, and the library's search agrees)
        let lib = laws::largest_cdf_gap(&law, &Dist::Normal { mean: 8.0, sd: 1.0 }).0;
        assert!((lib - gaps[2]).abs() < 1e-9, "{lib} {}", gaps[2]);
    }

    /// The tie is exact: the gamma's tail found by integrating its density, and the
    /// Poisson's chance of k − 1 or fewer added up term by term, agree to rounding at
    /// every setting; and in the streams the two counts are always one.
    #[test]
    fn the_tie_holds_at_every_setting() {
        for k in 1..=12usize {
            for rate in [0.3, 1.0, 2.5] {
                for t in [0.1, 1.0, 3.0, 7.5] {
                    let law = gamma(k as f64, rate);
                    let tail = laws::integrate(|x| Law::density(&law, x), t, f64::INFINITY);
                    let mu: f64 = rate * t;
                    let (mut term, mut sum) = ((-mu).exp(), 0.0);
                    for j in 0..k {
                        sum += term;
                        term *= mu / (j + 1) as f64;
                    }
                    assert!((tail - sum).abs() < 1e-10 * sum.max(1e-300) + 1e-14, "k {k} rate {rate} t {t}: {tail} {sum}");
                    let tie = tie(k, rate, t, 200);
                    assert!((tie.tail - sum).abs() < 1e-11 && (tie.fewer - sum).abs() < 1e-11);
                    assert_eq!(tie.late, tie.short);
                }
            }
        }
    }

    /// What the panel and the picture say of the gamma itself.
    #[test]
    fn the_gamma_is_what_the_panel_says() {
        for (a, r) in [(0.5, 0.5), (1.0, 2.0), (2.5, 0.7), (9.0, 3.0)] {
            let law = gamma(a, r);
            let m = laws::expect(&law, |x| x);
            let v = laws::expect(&law, |x| (x - m).powi(2));
            let m3 = laws::expect(&law, |x| (x - m).powi(3));
            assert!((m - a / r).abs() < 1e-9 && (v - a / (r * r)).abs() < 1e-9, "{a} {r}");
            assert!((v.sqrt() / m - 1.0 / a.sqrt()).abs() < 1e-9);
            assert!((m3 / v.powf(1.5) - 2.0 / a.sqrt()).abs() < 1e-8);
            // the density, written out
            for x in [0.3f64, 1.0, 4.0] {
                let f = r.powf(a) * x.powf(a - 1.0) * (-r * x).exp() / gamma_fn(a);
                assert!((Law::density(&law, x) - f).abs() < 1e-12 * f.max(1.0));
            }
            // the peak at (α − 1)/λ for α ≥ 1
            if a > 1.0 {
                let p = (a - 1.0) / r;
                assert!(Law::density(&law, p) > Law::density(&law, p * 1.01) && Law::density(&law, p) > Law::density(&law, p * 0.99));
            }
            // time stretched by c: the rate over c, the shape the same
            let c = 2.5;
            for x in [0.2, 1.0, 3.0] {
                assert!((Law::cdf(&gamma(a, r / c), c * x) - Law::cdf(&law, x)).abs() < 1e-13);
            }
            // a chi-square with 2α degrees of freedom, divided by 2λ
            for x in [0.2, 1.0, 3.0] {
                assert!((Law::cdf(&Dist::ChiSquare { df: 2.0 * a }, 2.0 * r * x) - Law::cdf(&law, x)).abs() < 1e-12);
            }
        }
        // the gamma function: the factorials, its rule, its integral
        let mut fact = 1.0;
        for k in 1..=12 {
            assert!((gamma_fn(k as f64) - fact).abs() < 1e-9 * fact, "{k}");
            fact *= k as f64;
        }
        for a in [0.3, 2.7, 6.5] {
            assert!((gamma_fn(a + 1.0) - a * gamma_fn(a)).abs() < 1e-11 * gamma_fn(a + 1.0));
            let integral = laws::integrate(|x| x.powf(a - 1.0) * (-x).exp(), 0.0, f64::INFINITY);
            assert!((integral - gamma_fn(a)).abs() < 1e-9 * gamma_fn(a));
        }
        assert_eq!(gamma_words(3.0), r"\Gamma(3) = 2! = 2.00");
        // shape 1: the exponential
        for x in [0.0, 0.4, 2.0] {
            assert!((Law::density(&gamma(1.0, 1.5), x) - 1.5 * (-1.5 * x).exp()).abs() < 1e-14);
        }
    }

    /// The relatives the panel names.
    #[test]
    fn the_relatives_are_as_the_panel_says() {
        // the variance of n = 5 values from a bell of spread 2: shape 2, rate 4/8
        let mut rng = Rng::new(11);
        let s2: Vec<f64> = (0..4000)
            .map(|_| {
                let v: Vec<f64> = (0..5).map(|_| 2.0 * crate::math::stats::normal(&mut rng)).collect();
                crate::math::stats::variance(&v)
            })
            .collect();
        assert!(sample_law_gap(&s2, &gamma(2.0, 0.5)) < chance_one(4000));
        // a Poisson count whose mean is a gamma (shape 2.5, rate 1.5): the negative
        // binomial, failures before the 2.5th success at chance 1.5/2.5
        let prior = gamma(2.5, 1.5);
        let nb = laws::NegativeBinomial { r: 2.5, p: 1.5 / 2.5 };
        for k in 0..12 {
            let mixed = laws::integrate(|m| Law::density(&prior, m) * Law::density(&Dist::Poisson { mean: m.max(1e-300) }, k as f64), 0.0, f64::INFINITY);
            assert!((mixed - Law::density(&nb, k as f64)).abs() < 1e-10, "{k}");
        }
        // a gamma prior on a rate, then Poisson counts (7 in 3 counts) or exponential
        // waits (4 adding up to 2.6): the posterior, prior times likelihood rescaled, is a
        // gamma whose shape gains the events and whose rate the time watched
        let (a0, b0) = (2.0, 1.0);
        let posterior = |like: &dyn Fn(f64) -> f64, l: f64| {
            let z = laws::integrate(|m| Law::density(&gamma(a0, b0), m) * like(m), 0.0, f64::INFINITY);
            Law::density(&gamma(a0, b0), l) * like(l) / z
        };
        let counts = [2.0f64, 4.0, 1.0];
        let poisson = |l: f64| counts.iter().map(|c| (-l).exp() * l.powf(*c)).product::<f64>();
        let waits = [0.5f64, 1.1, 0.3, 0.7];
        let exponential = |l: f64| waits.iter().map(|w| l * (-l * w).exp()).product::<f64>();
        for l in [0.3, 1.0, 2.2, 4.0] {
            assert!((posterior(&poisson, l) - Law::density(&gamma(a0 + 7.0, b0 + 3.0), l)).abs() < 1e-9);
            assert!((posterior(&exponential, l) - Law::density(&gamma(a0 + 4.0, b0 + 2.6), l)).abs() < 1e-9);
        }
        // the largest entropy for a given mean and mean of ln x: against the log-normal
        // and the Weibull with the same two
        for (a, r) in [(0.5, 1.0), (2.0, 1.0), (5.0, 2.0)] {
            let law = gamma(a, r);
            let (m, ml) = (a / r, laws::digamma(a) - r.ln());
            let h = Law::entropy(&law).unwrap_or(f64::NAN);
            let lognormal = Dist::LogNormal { mu: ml, sigma: (2.0 * (m.ln() - ml)).sqrt() };
            assert!((Law::mean(&lognormal).unwrap_or(0.0) - m).abs() < 1e-9);
            assert!(h > Law::entropy(&lognormal).unwrap_or(f64::INFINITY), "{a}");
            // the Weibull's shape k from ln Γ(1 + 1/k) + γ/k = ln m − E[ln x]
            let k = laws::find_root(|k| crate::math::stats::ln_gamma(1.0 + 1.0 / k) + laws::EULER_GAMMA / k - (m.ln() - ml), 0.05, 50.0).unwrap_or(f64::NAN);
            let scale = m / gamma_fn(1.0 + 1.0 / k);
            let weibull = laws::Weibull { scale, shape: k };
            assert!((Law::mean(&weibull).unwrap_or(0.0) - m).abs() < 1e-8);
            assert!((laws::expect(&weibull, f64::ln) - ml).abs() < 1e-8);
            assert!(h > Law::entropy(&weibull).unwrap_or(f64::INFINITY), "{a}");
        }
        // several gammas with one rate over their total: the Dirichlet's means and
        // covariances
        let alpha = [1.5, 2.0, 3.5];
        let d = laws::Dirichlet::new(&alpha);
        let mut rng = Rng::new(5);
        let n = 40_000;
        let shares: Vec<[f64; 3]> = (0..n)
            .map(|_| {
                let g = alpha.map(|a| gamma(a, 2.0).sample(&mut rng));
                let t: f64 = g.iter().sum();
                g.map(|x| x / t)
            })
            .collect();
        for i in 0..3 {
            let col: Vec<f64> = shares.iter().map(|s| s[i]).collect();
            assert!((mean(&col) - d.mean()[i]).abs() < 0.004, "{i}");
            assert!((crate::math::stats::variance(&col) - d.covariance()[4 * i]).abs() < 0.002, "{i}");
        }
        // gammas with one rate add, their shapes adding: the left pairs' totals
        let mut s = GammaScene::create();
        s.set_up(4);
        let totals: Vec<f64> = s.pairs().pairs[0].iter().map(|p| p.0).collect();
        assert!(sample_law_gap(&totals, &gamma(5.0, 1.0)) < chance_one(totals.len()));
        for x in [0.5, 2.0, 5.0, 9.0] {
            let conv = laws::integrate(|y| Law::density(&gamma(2.0, 1.0), y) * Law::density(&gamma(3.0, 1.0), x - y), 0.0, x);
            assert!((conv - Law::density(&gamma(5.0, 1.0), x)).abs() < 1e-10);
        }
        // and at different rates they do not: waits at 1 and 3 against the gamma with
        // their mean 4/3 and variance 10/9, shape 1.6, rate 1.2: 0.018 apart
        let (shape, rate, gap) = two_rates_gap(1.0, 3.0);
        assert!((shape - 1.6).abs() < 1e-12 && (rate - 1.2).abs() < 1e-12);
        assert_eq!(num_sig(gap, 2), "0.018");
        for t in [0.2, 1.0, 2.5] {
            let conv = laws::integrate(|y| (-y).exp() * (1.0 - (-3.0 * (t - y)).exp()), 0.0, t);
            assert!((conv - two_rates_cdf(1.0, 3.0, t)).abs() < 1e-12);
        }
    }

    /// "Chance alone gives over 0.061 less than one time in 20": for two samples of 1 000
    /// from one continuous distribution, the chance that the largest gap between their
    /// cumulative curves reaches 61/1000 (the least gap above 0.0607 there is) is 0.0484,
    /// by the exact count of paths (P(D ≥ h/n) = 2 Σⱼ (−1)ʲ⁺¹ C(2n, n − jh) / C(2n, n));
    /// and in 600 samples of 3 000 pairs of gammas from other seeds, about that many.
    #[test]
    fn chance_alone_rarely_gives_the_gap() {
        let n = 1000usize;
        let h = (chance_gap(n, n) * n as f64).ceil() as usize;
        assert_eq!(h, 61);
        let ln_c = |a: usize, b: usize| ln_gamma(a as f64 + 1.0) - ln_gamma(b as f64 + 1.0) - ln_gamma((a - b) as f64 + 1.0);
        let mut p = 0.0;
        let mut j = 1;
        while j * h <= n {
            p += if j % 2 == 1 { 2.0 } else { -2.0 } * (ln_c(2 * n, n - j * h) - ln_c(2 * n, n)).exp();
            j += 1;
        }
        assert_eq!(num_sig(p, 3), "0.0484");
        let over = (0..600u64)
            .filter(|seed| {
                let pairs = pairs_seeded(Pair::Gammas, [2.0, 3.0], 1.0, PAIRS, 77 + 10_000 * seed);
                let s = split(&pairs);
                s.gap > chance_gap(s.small.len(), s.large.len())
            })
            .count();
        assert!(over > 12 && over < 48, "{over} of 600");
    }

    /// The density curves are drawn with: the library's, to rounding.
    #[test]
    fn the_fast_density_is_the_density() {
        for d in [gamma(0.5, 0.5), gamma(3.0, 1.0), gamma(64.0, 8.0), Dist::Normal { mean: 2.0, sd: 1.5 }] {
            let f = fast_density(&d);
            for x in [0.0, 1e-6, 0.3, 1.0, 2.5, 8.0, 40.0] {
                let (a, b) = (f(x), Law::density(&d, x));
                assert!(a == b || (a - b).abs() <= 1e-12 * b.abs(), "{d:?} at {x}: {a} {b}");
            }
        }
    }

    /// A shape near a whole number (or a half) is taken as it.
    #[test]
    fn shapes_snap_to_whole_numbers() {
        assert_eq!([0.49, 0.53, 0.9, 1.03, 2.07, 2.5, 13.4, 99.7, 250.0, 0.01].map(snap_shape), [0.5, 0.5, 0.9, 1.0, 2.0, 2.5, 13.0, 100.0, 100.0, 0.2]);
        assert_eq!(snap_shape(f64::NAN), 1.0);
        assert_eq!((whole(3.0), whole(2.5), whole(0.5), whole(100.0)), (Some(3), None, None, Some(100)));
    }

    /// The handles: the mean moves with the shape kept; the spread moves with the mean
    /// kept, and lands on whole shapes.
    #[test]
    fn the_handles_keep_what_they_say() {
        let mut s = GammaScene::create();
        s.set_mean(6.0);
        assert_eq!(s.shape, 3.0);
        assert!((s.rate - 0.5).abs() < 1e-12);
        let mean = s.shape / s.rate;
        s.set_spread(mean + mean / 2.0);
        assert_eq!(s.shape, 4.0);
        assert!((s.shape / s.rate - mean).abs() < 1e-12);
        s.set_spread(mean + mean / 2.5);
        assert!((s.shape - 6.25).abs() < 1e-9 && (s.shape / s.rate - mean).abs() < 1e-12);
        // to either end: within reach, finite
        for x in [-5.0, 0.0, 1e-9, 1e9, f64::NAN, f64::INFINITY] {
            s.set_spread(x);
            s.set_mean(x);
            assert!(s.shape >= SHAPES[0] && s.shape <= SHAPES[1] && s.rate >= RATES[0] && s.rate <= RATES[1], "{x}");
            assert!(s.waits().iter().all(|w| w.is_finite() && *w >= 0.0));
        }
    }

    /// The film: the cursor sweeps, the streams' waits drop as it passes them, the rest
    /// fall in, and it comes to rest with every wait counted.
    #[test]
    fn the_film_runs_and_rests() {
        let mut s = GammaScene::create();
        let w = s.waits();
        let (_, at_start) = s.story.weights(WAITS, &w);
        assert_eq!(at_start, 0.0);
        let mut frames = 0;
        let mut last = 0.0;
        while s.story.advance(1.0 / 60.0) {
            frames += 1;
            let (_, landed) = s.story.weights(WAITS, &w);
            assert!(landed >= last - 1e-9);
            last = landed;
            assert!(frames < 60 * 20, "the film does not end");
        }
        let seconds = frames as f64 / 60.0;
        assert!(seconds > SWEEP && seconds < SWEEP + FALL + WAITS as f64 / RAIN_RATE + 1.0, "{seconds}");
        let (weights, landed) = s.story.weights(WAITS, &w);
        assert!(weights.iter().all(|x| *x == 1.0) && landed == WAITS as f64);
        // a hand on a setting: all there at once
        s.again();
        s.set_mean(4.0);
        assert!(!s.story.playing && s.story.weights(WAITS, &s.waits()).1 == WAITS as f64);
    }

    /// Every setting the controls reach gives finite ranges and numbers.
    #[test]
    fn the_ends_of_the_controls_are_fine() {
        let mut s = GammaScene::create();
        for shape in [SHAPES[0], 0.5, 1.0, 37.3, SHAPES[1]] {
            for rate in [RATES[0], 1.0, RATES[1]] {
                for compare in [Compare::Nothing, Compare::Bell, Compare::Shapes] {
                    s.shape = shape;
                    s.rate = rate;
                    s.compare = compare;
                    s.changed();
                    let g = s.goals();
                    assert!(g.waits.iter().chain(&g.gf).chain(&g.tie).all(|v| v.is_finite() && *v > -1.0), "{shape} {rate} {compare:?}: {g:?}");
                    assert!(g.waits[0] > 0.0 && g.waits[1] > 0.0);
                    assert!(s.bell_gap().0.is_finite());
                }
                for t in [0.01, 1.0, 60.0] {
                    s.t = t;
                    let tie = s.tie();
                    assert!(tie.tail.is_finite() && tie.fewer.is_finite() && (tie.tail - tie.fewer).abs() < 1e-9, "{shape} {rate} {t}");
                }
            }
        }
        for a in [PAIR_SHAPES[0], 1.0, PAIR_SHAPES[1]] {
            for c in 0..CONTRASTS.len() {
                s.pair = [a, PAIR_SHAPES[1] / a.max(1.0)];
                s.contrast = c;
                let kept = s.pairs();
                assert!(kept.ends.iter().chain(&kept.tops).all(|v| v.is_finite() && *v > 0.0));
                assert!(kept.pairs.iter().flatten().all(|p| p.0.is_finite() && (0.0..=1.0).contains(&p.1)));
            }
        }
    }

    /// Nothing falls outside the window, from a phone to a desktop.
    #[test]
    fn the_layout_fits_every_window() {
        for size in [Vec2::new(1078.0, 1000.0), Vec2::new(1600.0, 1000.0), Vec2::new(390.0, 755.0), Vec2::new(700.0, 500.0), Vec2::new(240.0, 180.0)] {
            for picture in [Picture::Waits, Picture::Tie, Picture::Share] {
                let lay = Layout::of(size, 0.0, picture);
                if lay.compact {
                    continue;
                }
                let rects = [lay.rows, lay.chart, lay.strip, lay.side, lay.card, lay.scatter[0], lay.scatter[1], lay.hist[0], lay.hist[1]];
                for r in rects.iter().chain(&lay.tabs).filter(|r| has_room(**r)) {
                    assert!(r.0.x >= 0.0 && r.0.y >= 0.0 && r.1.x <= size.x + 0.5 && r.1.y <= size.y + 0.5, "{size} {picture:?}: {r:?}");
                }
            }
        }
    }
}

