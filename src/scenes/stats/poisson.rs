//! The Poisson distribution: the count of events that come one at a time, at random, at
//! a steady rate, each unaware of the others.
//!
//! A stream of events runs along a timeline cut into windows of length t, and the count
//! in each window drops into a histogram under the bars of the Poisson distribution with
//! mean μ = λt (λ events a unit of time on average). The stream can be made seven ways:
//! scattered at random (the Poisson process: independent exponential gaps); each window
//! cut into n slices that each hold an event with chance μ/n (a binomial count, which
//! tends to the Poisson as n grows); two independent streams merged; one stream thinned
//! by a coin for each event; and three streams that each break one of the three
//! conditions under which a count must be Poisson. Events that come in clumps (several
//! at the same instant; the clump sizes follow the logarithmic series, which makes the
//! count exactly negative binomial); events that keep their distance (a dead time after
//! each, so that neighbouring windows are not independent); and a rate that rises and
//! falls. Each broken stream runs beside a true one with the same mean.
//!
//! Every curve and number of a law comes from `math::laws`; every sample from a seeded
//! generator, made a window at a time as the film shows it.

use super::plot::{self, Axis, Bars, Film, Glide, Label, Labels, Plot, Rect, Ticks, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, Law, NegativeBinomial};
use crate::math::stats::{gamma_p, unit, Dist};
use std::f64::consts::TAU as TAU64;

pub const DEF: SceneDef = SceneDef {
    id: "poisson",
    title: "Poisson: counting rare events",
    group: EACH,
    blurb: "Events scattered at random at a steady rate: how many fall in a window, why the mean and the variance are the same number, and how thinning, adding and clustering change the count.",
    make: |_| Box::new(Counting::create()),
};

// ----- what can be set ---------------------------------------------------------------------

/// The windows a run counts.
const WINDOWS: usize = 1000;
/// How long a run's film lasts, in seconds of the scene's time (on a logarithmic clock:
/// the first windows one by one, each tenfold more in the same time).
const FILM_SECONDS: f64 = 9.0;
/// The most windows the timeline shows (the layout chooses how many, by its width).
const MOST_SHOWN: usize = 12;
/// A histogram is scaled by at least this many windows, so that its first few windows
/// do not make bars that leap up and down.
const HOLD: f64 = 30.0;
/// The drifting rate rises and falls once every this many windows.
const PERIOD: f64 = 40.0;
/// How long each rung of the slices' ladder is shown (seconds).
const RUNG: f64 = 0.9;
/// The ranges of the controls.
const RATE: [f64; 2] = [0.1, 50.0];
const LENGTH: [f64; 2] = [0.1, 4.0];
const MOST_SLICES: usize = 10_000;
const SPREAD: [f64; 2] = [1.0, 5.0];
const DEAD: [f64; 2] = [0.0, 0.9];
/// The seed every experiment uses.
const SEED: u64 = 1;

/// How the stream is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Story {
    /// At random at a steady rate: the Poisson process.
    Scattered,
    /// Each window cut into n slices, each holding an event with chance μ/n.
    Slices,
    /// Two independent streams on one timeline.
    Merged,
    /// One stream, each event kept or dropped by a coin of its own.
    Thinned,
    /// Clumps of events at one instant, the clumps at random at a steady rate.
    Clustered,
    /// After each event a dead time in which no event can come.
    Spaced,
    /// A rate that rises and falls.
    Drifting,
}

impl Story {
    const ALL: [Story; 7] = [Story::Scattered, Story::Slices, Story::Merged, Story::Thinned, Story::Clustered, Story::Spaced, Story::Drifting];

    fn button(self) -> &'static str {
        match self {
            Story::Scattered => "scattered",
            Story::Slices => "in slices",
            Story::Merged => "merged",
            Story::Thinned => "thinned",
            Story::Clustered => "clusters",
            Story::Spaced => "dead time",
            Story::Drifting => "drifting",
        }
    }

    /// Breaks one of the conditions: runs beside a true stream.
    fn broken(self) -> bool {
        matches!(self, Story::Clustered | Story::Spaced | Story::Drifting)
    }

    /// Two counts a window, drawn against each other.
    fn paired(self) -> bool {
        matches!(self, Story::Merged | Story::Thinned)
    }

    /// A second chart beside the first: the pairs, or the gap against n.
    fn side(self) -> bool {
        self.paired() || self == Story::Slices
    }

    fn rows(self) -> usize {
        if self.broken() {
            2
        } else {
            1
        }
    }

    fn index(self) -> usize {
        Story::ALL.iter().position(|s| *s == self).unwrap_or(0)
    }

    /// What the broken stream is called on the picture.
    fn name(self) -> &'static str {
        match self {
            Story::Clustered => "in clusters",
            Story::Spaced => "with a dead time",
            Story::Drifting => "a drifting rate",
            _ => "",
        }
    }
}

/// Everything a run depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    story: Story,
    /// λ: events a unit of time (the first stream's; every broken stream's on average).
    rate: f64,
    /// t: the windows' length.
    length: f64,
    /// n: the slices of a window.
    slices: usize,
    /// The second stream's rate (merged).
    rate2: f64,
    /// q: the chance that an event is kept (thinned).
    keep: f64,
    /// The clustered counts' variance over their mean.
    spread: f64,
    /// The dead time after each event, as a share of the mean gap 1/λ.
    dead: f64,
    /// a: the drifting rate goes from λ(1 − a) to λ(1 + a) and back.
    swing: f64,
    /// The bell with the same mean and variance is drawn.
    bell: bool,
    seed: u64,
}

impl Setup {
    /// What the scene opens with: a stream of 4 a unit of time, windows of length 1.
    fn base() -> Setup {
        Setup {
            story: Story::Scattered,
            rate: 4.0,
            length: 1.0,
            slices: 1000,
            rate2: 2.5,
            keep: 0.5,
            spread: 2.0,
            dead: 0.5,
            swing: 0.75,
            bell: false,
            seed: SEED,
        }
    }

    /// Kept to the controls' ranges (a value that is not a number takes the base's).
    fn kept(self) -> Setup {
        let base = Setup::base();
        let fix = |v: f64, [lo, hi]: [f64; 2], or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        Setup {
            rate: fix(self.rate, RATE, base.rate),
            length: fix(self.length, LENGTH, base.length),
            slices: self.slices.clamp(1, MOST_SLICES),
            rate2: fix(self.rate2, RATE, base.rate2),
            keep: fix(self.keep, [0.0, 1.0], base.keep),
            spread: fix(self.spread, SPREAD, base.spread),
            dead: fix(self.dead, DEAD, base.dead),
            swing: fix(self.swing, [0.0, 1.0], base.swing),
            ..self
        }
    }

    /// What the sample depends on: the settings of other stories, and the bell, put
    /// back to the base's, so that changing them does not make a new sample.
    fn key(&self) -> Setup {
        let base = Setup::base();
        let s = self.kept();
        Setup {
            slices: if s.story == Story::Slices { s.slices_used() } else { base.slices },
            rate2: if s.story == Story::Merged { s.rate2 } else { base.rate2 },
            keep: if s.story == Story::Thinned { s.keep } else { base.keep },
            spread: if s.story == Story::Clustered { s.spread } else { base.spread },
            dead: if s.story == Story::Spaced { s.dead } else { base.dead },
            swing: if s.story == Story::Drifting { s.swing } else { base.swing },
            bell: false,
            ..s
        }
    }

    /// μ = λt: the first stream's mean count in a window.
    fn mu(&self) -> f64 {
        self.rate * self.length
    }

    /// The mean of the count the chart's bars are for: the first stream's, the
    /// merged stream's, or the kept events'.
    fn mean(&self) -> f64 {
        match self.story {
            Story::Merged => (self.rate + self.rate2) * self.length,
            Story::Thinned => self.keep * self.mu(),
            _ => self.mu(),
        }
    }

    /// The slices in a window: at least μ, so that the chance in each is at most 1.
    fn slices_used(&self) -> usize {
        self.slices.max(self.mu().ceil() as usize).clamp(1, MOST_SLICES)
    }

    /// The chance that a slice holds an event.
    fn chance(&self) -> f64 {
        (self.mu() / self.slices_used() as f64).min(1.0)
    }

    /// The clumps' θ: the logarithmic series with θ gives counts whose variance is
    /// 1/(1 − θ) times their mean.
    fn theta(&self) -> f64 {
        (1.0 - 1.0 / self.spread.max(1.0)).max(0.0)
    }

    /// The dead time itself, in units of time.
    fn dead_time(&self) -> f64 {
        self.dead / self.rate
    }

    /// The drifting stream's mean count in each window of a period:
    /// ∫ λ(1 + a sin(2πs/(Pt))) ds over the window.
    fn drift_means(&self) -> Vec<f64> {
        let (mu, a) = (self.mu(), self.swing);
        (0..PERIOD as usize)
            .map(|w| {
                let (c0, c1) = ((TAU64 * w as f64 / PERIOD).cos(), (TAU64 * (w + 1) as f64 / PERIOD).cos());
                mu + mu * a * PERIOD / TAU64 * (c0 - c1)
            })
            .collect()
    }

    /// The law the orange stream's counts (or the slices' counts) follow, where it is
    /// not the Poisson and is known.
    fn other_law(&self) -> Other {
        match self.story {
            Story::Slices => Other::Binomial { n: self.slices_used() as u32, p: self.chance() },
            Story::Clustered if self.theta() > 1e-9 => {
                let theta = self.theta();
                Other::NegBin(NegativeBinomial { r: self.mu() * (1.0 - theta) / theta, p: 1.0 - theta })
            }
            Story::Drifting => Other::Mixture(self.drift_means()),
            Story::Spaced if self.dead > 0.0 => Other::Dead { rate: self.rate, length: self.length, share: self.dead },
            _ => Other::None,
        }
    }

    /// The two counts of a pair, as (mean of the first, mean of the second).
    fn pair_means(&self) -> [f64; 2] {
        match self.story {
            Story::Merged => [self.mu(), self.rate2 * self.length],
            Story::Thinned => [self.keep * self.mu(), (1.0 - self.keep) * self.mu()],
            _ => [self.mu(), 0.0],
        }
    }
}

// ----- the laws ------------------------------------------------------------------------------

/// P(X = k) for the Poisson of mean `mu` (of mean 0: certainly 0).
fn poisson(mu: f64, k: i64) -> f64 {
    if k < 0 || mu.is_nan() || mu < 0.0 {
        return 0.0;
    }
    if mu == 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    Law::density(&Dist::Poisson { mean: mu }, k as f64)
}

/// The least and the greatest count the Poisson of mean `mu` gives with more than a
/// chance in ten thousand in the tails beyond.
fn poisson_range(mu: f64) -> (i64, i64) {
    if mu.is_nan() || mu <= 0.0 {
        return (0, 1);
    }
    let d = Dist::Poisson { mean: mu };
    let lo = Law::quantile(&d, 1e-4);
    let hi = Law::upper_quantile(&d, 1e-4);
    (if lo.is_finite() { lo as i64 } else { 0 }, if hi.is_finite() { (hi as i64).max(1) } else { 1 })
}

/// A law the counts are compared with.
#[derive(Clone, Debug, PartialEq)]
enum Other {
    None,
    /// n slices with chance p each.
    Binomial { n: u32, p: f64 },
    /// The clusters' count.
    NegBin(NegativeBinomial),
    /// The drifting stream's: the Poisson of each window's mean, the windows of a period
    /// alike.
    Mixture(Vec<f64>),
    /// The stream with a dead time `share`/`rate` after each event, in windows of `length`.
    Dead { rate: f64, length: f64, share: f64 },
}

/// The chance that a window of length t holds at least n events of the stream with a
/// dead time d = f/λ after each event and then an exponential wait at rate ν = λ/(1 − f),
/// started as if it had always run. Its n-th event comes at A + (n − 1)d + Γ, where Γ is
/// the sum of n exponential waits (a gamma of shape n and rate ν) and A what is left of a
/// dead time at the start: uniform on 0 to d with chance f (the share of time the stream
/// is dead), else 0. With G the gamma's cumulative curve and c = t − (n − 1)d:
/// P(N ≥ n) = (1 − f) G(c) + (f/d) ∫ G over (c − d, c), and ∫₀ʸ G = y G_n(y) − (n/ν) G_{n+1}(y).
fn dead_at_least(n: i64, rate: f64, length: f64, share: f64) -> f64 {
    if n <= 0 {
        return 1.0;
    }
    let (d, nu) = (share / rate, rate / (1.0 - share));
    let n = n as f64;
    let g = |a: f64, y: f64| if y > 0.0 { gamma_p(a, nu * y) } else { 0.0 };
    let h = |a: f64, y: f64| if y > 0.0 { y * g(a, y) - a / nu * g(a + 1.0, y) } else { 0.0 };
    let c = length - (n - 1.0) * d;
    if d.is_nan() || d <= 0.0 {
        return g(n, c);
    }
    ((1.0 - share) * g(n, c) + share / d * (h(n, c) - h(n, c - d))).max(0.0).min(1.0)
}

impl Other {
    fn pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        match self {
            Other::None => f64::NAN,
            Other::Binomial { n, p } => {
                if *p >= 1.0 {
                    return if k == *n as i64 { 1.0 } else { 0.0 };
                }
                Law::density(&Dist::Binomial { n: *n, p: *p }, k as f64)
            }
            Other::NegBin(nb) => Law::density(nb, k as f64),
            Other::Mixture(means) => means.iter().map(|m| poisson(*m, k)).sum::<f64>() / means.len().max(1) as f64,
            Other::Dead { rate, length, share } => (dead_at_least(k, *rate, *length, *share) - dead_at_least(k + 1, *rate, *length, *share)).max(0.0),
        }
    }

    /// Its mean and variance.
    fn moments(&self) -> Option<(f64, f64)> {
        match self {
            Other::None => None,
            Other::Binomial { n, p } => Some((*n as f64 * p, *n as f64 * p * (1.0 - p))),
            Other::NegBin(nb) => Some((nb.mean()?, nb.variance()?)),
            Other::Mixture(means) => {
                let n = means.len().max(1) as f64;
                let m = means.iter().sum::<f64>() / n;
                let spread = means.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n;
                // (a mixture's variance: the mean of the variances and the variance of the means)
                Some((m, m + spread))
            }
            Other::Dead { .. } => {
                // (from 0, and well beyond the range shown, where the chances are below
                // any that count)
                let (_, hi) = self.range()?;
                let (mut m, mut second) = (0.0, 0.0);
                for k in 0..=hi + 60 {
                    let p = self.pmf(k);
                    m += k as f64 * p;
                    second += (k * k) as f64 * p;
                }
                Some((m, second - m * m))
            }
        }
    }

    /// The range of counts it gives with more than a chance in ten thousand beyond.
    fn range(&self) -> Option<(i64, i64)> {
        match self {
            Other::None => None,
            Other::Binomial { n, p } => {
                let d = Dist::Binomial { n: *n, p: *p };
                if *p >= 1.0 {
                    return Some((*n as i64, *n as i64));
                }
                Some((Law::quantile(&d, 1e-4) as i64, Law::upper_quantile(&d, 1e-4) as i64))
            }
            Other::NegBin(nb) => Some((Law::quantile(nb, 1e-4) as i64, Law::upper_quantile(nb, 1e-4) as i64)),
            Other::Mixture(means) => {
                let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = means.iter().copied().fold(0.0, f64::max);
                Some((poisson_range(lo).0, poisson_range(hi).1))
            }
            // (never more than one event a dead time, and one more at the start)
            Other::Dead { rate, length, share } => {
                let (lo, hi) = poisson_range(rate * length);
                let most = (length / (share / rate)).floor() as i64 + 1;
                Some((lo.min(most), hi.min(most)))
            }
        }
    }
}

/// The largest gap between the cumulative curves of the binomial of n tries with chance
/// μ/n and the Poisson of mean μ: max over k of |P(B ≤ k) − P(X ≤ k)| (both jump only at
/// whole numbers, so whole numbers are enough).
fn binomial_gap(n: usize, mu: f64) -> f64 {
    let b = Other::Binomial { n: n as u32, p: (mu / n as f64).min(1.0) };
    let (_, hi) = poisson_range(mu);
    let top = (hi + 10).max(n.min(100_000) as i64);
    let (mut fb, mut fp, mut most) = (0.0, 0.0, 0.0f64);
    for k in 0..=top {
        fb += b.pmf(k);
        fp += poisson(mu, k);
        most = most.max((fb - fp).abs());
        // (beyond both supports' bulk, the cumulative curves are both 1)
        if k > hi + 10 && k > n as i64 {
            break;
        }
    }
    most
}

/// The same between the Poisson of mean μ and the bell with mean and variance μ:
/// without a correction (the bell's cumulative curve at k and just below), and with one
/// (at k + ½, the bell's area up to the middle of the gap between two bars).
fn bell_gaps(mu: f64) -> (f64, f64) {
    if mu.is_nan() || mu <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let bell = Dist::Normal { mean: mu, sd: mu.sqrt() };
    let plain = laws::largest_cdf_gap(&Dist::Poisson { mean: mu }, &bell).0;
    let (lo, hi) = poisson_range(mu);
    let mut fp = (0..lo.max(0)).map(|k| poisson(mu, k)).sum::<f64>();
    let mut most = 0.0f64;
    for k in lo.max(0)..=hi + 5 {
        fp += poisson(mu, k);
        most = most.max((fp - Law::cdf(&bell, k as f64 + 0.5)).abs());
    }
    (plain, most)
}

/// The share of a Poisson sample's variance-to-mean ratio, n windows, that is expected
/// in the middle 95 %: the dispersion statistic Σ(x − x̄)²/x̄ is close to chi-square with
/// n − 1 degrees of freedom.
fn ratio_band(n: usize) -> Option<(f64, f64)> {
    if n < 2 {
        return None;
    }
    let df = (n - 1) as f64;
    let chi = Dist::ChiSquare { df };
    Some((Law::quantile(&chi, 0.025) / df, Law::quantile(&chi, 0.975) / df))
}

/// The slices' ladder: from the fewest slices there can be (each one certain) to a
/// thousand.
fn ladder(mu: f64) -> Vec<usize> {
    let first = (mu.ceil() as usize).max(1);
    let mut v = vec![first];
    for n in [5, 10, 20, 50, 100, 200, 500, 1000] {
        if n > first {
            v.push(n);
        }
    }
    v
}

// ----- the streams -----------------------------------------------------------------------------

/// How a stream makes its events.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// At a steady rate, each gap exponential.
    Steady { rate: f64 },
    /// Each window of `length` cut into n slices, each with an event with chance p.
    Slices { n: usize, p: f64, length: f64 },
    /// Clumps at a steady rate, `rate` events a unit of time on average, each clump of a
    /// logarithmic-series number of events at one instant.
    Clumps { rate: f64, theta: f64 },
    /// After each event a dead time, then an exponential wait at rate `nu`.
    Dead { dead: f64, nu: f64 },
    /// At the rate λ(1 + a sin(2πs/period)): candidates at λ(1 + a), each kept with
    /// chance λ(s)/(λ(1 + a)).
    Drift { rate: f64, swing: f64, period: f64 },
}

/// One stream of events, made in order of time from its own random numbers.
#[derive(Clone, Debug)]
struct Stream {
    kind: Kind,
    rng: Rng,
    /// The next event not yet handed out: its time and how many events come at that
    /// instant.
    next: Option<(f64, u32)>,
}

/// The mean of the logarithmic series with θ: −θ/((1 − θ) ln(1 − θ)) (1 at θ = 0).
fn clump_mean(theta: f64) -> f64 {
    if theta > 1e-12 {
        -theta / ((1.0 - theta) * (-theta).ln_1p())
    } else {
        1.0
    }
}

/// A draw from the logarithmic series with θ: P(S = s) = −θˢ/(s ln(1 − θ)), s = 1, 2, …
fn log_series(theta: f64, rng: &mut Rng) -> u32 {
    if theta.is_nan() || theta <= 1e-12 {
        return 1;
    }
    let u = unit(rng);
    let mut p = -theta / (-theta).ln_1p();
    let (mut s, mut below) = (1u32, p);
    while u > below && s < 100_000 && p > 0.0 {
        p *= theta * s as f64 / (s + 1) as f64;
        s += 1;
        below += p;
    }
    s
}

impl Stream {
    fn new(kind: Kind, seed: u64) -> Stream {
        Stream { kind, rng: Rng::new(seed), next: None }
    }

    /// An exponential wait at this rate.
    fn wait(&mut self, rate: f64) -> f64 {
        -unit(&mut self.rng).ln() / rate
    }

    /// The first event (after nothing), or the one after the event at `after`.
    fn after(&mut self, after: Option<f64>) -> (f64, u32) {
        let from = after.unwrap_or(0.0);
        match self.kind {
            Kind::Steady { rate } => (from + self.wait(rate), 1),
            Kind::Clumps { rate, theta } => {
                let at = from + self.wait(rate / clump_mean(theta));
                (at, log_series(theta, &mut self.rng))
            }
            Kind::Dead { dead, nu } => match after {
                Some(t) => (t + dead + self.wait(nu), 1),
                None => {
                    // started as if it had always run: at a moment chosen at random the
                    // stream is dead with the share of time it spends dead, for a
                    // uniform part of the dead time still to come
                    let share = dead / (dead + 1.0 / nu);
                    let rest = if unit(&mut self.rng) < share { dead * unit(&mut self.rng) } else { 0.0 };
                    (rest + self.wait(nu), 1)
                }
            },
            Kind::Drift { rate, swing, period } => {
                let top = rate * (1.0 + swing);
                let mut t = from;
                loop {
                    t += self.wait(top);
                    let here = 1.0 + swing * (TAU64 * t / period).sin();
                    if unit(&mut self.rng) * (1.0 + swing) < here {
                        return (t, 1);
                    }
                }
            }
            Kind::Slices { .. } => (f64::INFINITY, 0),
        }
    }

    /// The events of window `w` of length `length`, in order, into `out` as (time, how
    /// many at that instant). Windows are asked for in order.
    fn window(&mut self, w: usize, length: f64, out: &mut Vec<(f64, u32)>) {
        let (start, end) = (w as f64 * length, (w + 1) as f64 * length);
        if let Kind::Slices { n, p, length } = self.kind {
            let width = length / n as f64;
            if p >= 1.0 {
                for j in 0..n {
                    out.push((start + (j as f64 + unit(&mut self.rng)) * width, 1));
                }
            } else if p > 0.0 {
                // from one slice with an event to the next, the slices passed over are a
                // geometric number: the failures before a success
                let lq = (-p).ln_1p();
                let mut j = -1.0f64;
                loop {
                    j += 1.0 + (unit(&mut self.rng).ln() / lq).floor();
                    if j >= n as f64 {
                        break;
                    }
                    out.push((start + (j + unit(&mut self.rng)) * width, 1));
                }
            }
            return;
        }
        loop {
            let next = match self.next {
                Some(e) => e,
                None => {
                    let e = self.after(None);
                    self.next = Some(e);
                    e
                }
            };
            if next.0 >= end {
                return;
            }
            out.push(next);
            self.next = Some(self.after(Some(next.0)));
        }
    }
}

/// An event in the windows the timeline shows.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Spot {
    time: f64,
    /// 0 the upper row, 1 the lower.
    row: u8,
    /// Drawn in orange: the second stream, a dropped event, or the broken stream.
    other: bool,
    /// Its place in a clump at one instant, from the line up, and the clump's size.
    level: u16,
    size: u16,
}

/// The gaps between neighbouring events of the first stream.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Gaps {
    last: Option<f64>,
    n: usize,
    sum: f64,
    /// Longer than the mean gap, 1/λ.
    long: usize,
}

/// A run: the windows' counts as far as they are made, and the events of those the
/// timeline shows.
#[derive(Clone, Debug)]
struct Sample {
    setup: Setup,
    streams: Vec<Stream>,
    /// The thinning's coins.
    coins: Rng,
    made: usize,
    /// Per window: the first stream's count (the kept events', or the broken stream's),
    /// and the second's (the second stream's, the dropped events', the true stream's).
    a: Vec<u32>,
    b: Vec<u32>,
    spots: Vec<Spot>,
    gaps: Gaps,
    scratch: Vec<(f64, u32)>,
}

impl Sample {
    fn new(setup: &Setup) -> Sample {
        let s = setup.key();
        let seed = |k: u64| s.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(7919 * k + 13);
        // (the steady stream of rate λ is the same one in every story that has it)
        let steady = Stream::new(Kind::Steady { rate: s.rate }, seed(0));
        let streams = match s.story {
            Story::Scattered | Story::Thinned => vec![steady],
            Story::Slices => vec![Stream::new(Kind::Slices { n: s.slices_used(), p: s.chance(), length: s.length }, seed(1))],
            Story::Merged => vec![steady, Stream::new(Kind::Steady { rate: s.rate2 }, seed(2))],
            Story::Clustered => vec![Stream::new(Kind::Clumps { rate: s.rate, theta: s.theta() }, seed(3)), steady],
            Story::Spaced => {
                let dead = s.dead_time();
                vec![Stream::new(Kind::Dead { dead, nu: s.rate / (1.0 - s.dead) }, seed(4)), steady]
            }
            Story::Drifting => vec![Stream::new(Kind::Drift { rate: s.rate, swing: s.swing, period: PERIOD * s.length }, seed(5)), steady],
        };
        Sample {
            setup: s,
            streams,
            coins: Rng::new(seed(6)),
            made: 0,
            a: Vec::with_capacity(WINDOWS),
            b: Vec::with_capacity(WINDOWS),
            spots: Vec::new(),
            gaps: Gaps::default(),
            scratch: Vec::new(),
        }
    }

    /// Make windows until there are `upto` (at most `WINDOWS`).
    fn make(&mut self, upto: usize) {
        let s = self.setup;
        let Sample { streams, coins, made, a, b, spots, gaps, scratch, .. } = self;
        while *made < upto.min(WINDOWS) {
            let w = *made;
            let mut counts = [0u32; 2];
            for (i, stream) in streams.iter_mut().enumerate() {
                scratch.clear();
                stream.window(w, s.length, scratch);
                for &(time, many) in scratch.iter() {
                    let (row, other, slot) = match s.story {
                        Story::Thinned => {
                            let kept = unit(coins) < s.keep;
                            (0u8, !kept, if kept { 0 } else { 1 })
                        }
                        Story::Merged => (0, i == 1, i),
                        _ if s.story.broken() => (i as u8, i == 0, i),
                        _ => (0, false, 0),
                    };
                    counts[slot] += many;
                    if w < MOST_SHOWN {
                        for level in 0..many.min(60) {
                            spots.push(Spot { time, row, other, level: level as u16, size: many.min(60) as u16 });
                        }
                    }
                    // the gaps of the first stream, where it is the steady one
                    if i == 0 && matches!(stream.kind, Kind::Steady { .. }) {
                        if let Some(last) = gaps.last {
                            gaps.n += 1;
                            gaps.sum += time - last;
                            gaps.long += (time - last > 1.0 / s.rate) as usize;
                        }
                        gaps.last = Some(time);
                    }
                }
            }
            a.push(counts[0]);
            b.push(counts[1]);
            *made += 1;
        }
    }
}

/// What a list of counts comes to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Summary {
    n: usize,
    mean: f64,
    /// The sample variance (over n − 1).
    var: f64,
    zeros: usize,
}

impl Summary {
    fn of(counts: &[u32]) -> Summary {
        let n = counts.len();
        if n == 0 {
            return Summary::default();
        }
        let mean = counts.iter().map(|&c| c as f64).sum::<f64>() / n as f64;
        let var = if n > 1 { counts.iter().map(|&c| (c as f64 - mean).powi(2)).sum::<f64>() / (n - 1) as f64 } else { f64::NAN };
        Summary { n, mean, var, zeros: counts.iter().filter(|&&c| c == 0).count() }
    }

    /// The variance over the mean (none without spread to speak of, or no mean).
    fn ratio(&self) -> Option<f64> {
        (self.n >= 2 && self.mean > 0.0 && self.var.is_finite()).then(|| self.var / self.mean)
    }

    fn none(&self) -> Option<f64> {
        (self.n > 0).then(|| self.zeros as f64 / self.n as f64)
    }
}

/// The correlation of two lists of counts (none where either does not vary).
fn correlation(x: &[u32], y: &[u32]) -> Option<f64> {
    let n = x.len().min(y.len());
    if n < 3 {
        return None;
    }
    let (mx, my) = (x[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64, y[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (dx, dy) = (x[i] as f64 - mx, y[i] as f64 - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    (sxx > 0.0 && syy > 0.0).then(|| sxy / (sxx * syy).sqrt())
}

/// The mean of the first `landing` counts, the one landing counted in part (so that it
/// moves smoothly as they land); none before any has.
fn running_mean(counts: &[u32], landing: f64) -> Option<f64> {
    let landing = landing.max(0.0).min(counts.len() as f64);
    let whole = landing.floor() as usize;
    let part = landing - whole as f64;
    let sum = counts[..whole].iter().map(|&c| c as f64).sum::<f64>() + counts.get(whole).map_or(0.0, |&c| part * c as f64);
    (landing > 0.0).then(|| sum / landing)
}

/// The correlation of each window's count with the next one's.
fn neighbours(counts: &[u32]) -> Option<f64> {
    (counts.len() >= 4).then(|| correlation(&counts[..counts.len() - 1], &counts[1..])).flatten()
}

/// Of the windows whose two counts add up to `total`: how many there are, and the mean
/// of the first count among them.
fn given_total(a: &[u32], b: &[u32], total: u32) -> (usize, f64) {
    let (mut n, mut sum) = (0usize, 0u64);
    for (&x, &y) in a.iter().zip(b) {
        if x + y == total {
            n += 1;
            sum += x as u64;
        }
    }
    (n, if n > 0 { sum as f64 / n as f64 } else { f64::NAN })
}

/// The shares of the counts from `lo` to `hi`: the first `landing` windows (the one
/// landing counted in part), over that many (at least `HOLD`).
fn shares(counts: &[u32], landing: f64, lo: i64, hi: i64) -> Vec<f64> {
    let mut h = vec![0.0; (hi - lo + 1).max(0) as usize];
    let landing = landing.max(0.0).min(counts.len() as f64);
    let whole = landing.floor() as usize;
    let mut add = |c: u32, by: f64| {
        let i = c as i64 - lo;
        if i >= 0 && (i as usize) < h.len() {
            h[i as usize] += by;
        }
    };
    for &c in &counts[..whole] {
        add(c, 1.0);
    }
    if let Some(&c) = counts.get(whole) {
        add(c, landing - whole as f64);
    }
    let scale = landing.max(HOLD);
    h.iter_mut().for_each(|v| *v /= scale);
    h
}

// ----- the laws a setup draws, worked out when it changes ----------------------------------

#[derive(Clone, Debug)]
struct Laws {
    setup: Setup,
    /// The counts the chart shows, from `lo` to `hi`, and the bars' law there.
    lo: i64,
    hi: i64,
    poisson: Vec<f64>,
    /// The orange law there (empty where there is none).
    other: Other,
    other_pmf: Vec<f64>,
    /// The pair chart's reach in each count.
    pair: [i64; 2],
    /// The gap against n (log₁₀ of each), for the slices.
    gaps: Vec<(f64, f64)>,
    /// The gap at the slices used (slices), and the bell's two gaps (with the bell).
    gap_now: f64,
    bell: (f64, f64),
}

impl Laws {
    fn of(s: &Setup) -> Laws {
        let mean = s.mean();
        let (mut lo, mut hi) = poisson_range(mean);
        let other = s.other_law();
        if let Some((a, b)) = other.range() {
            lo = lo.min(a);
            hi = hi.max(b);
        }
        // (a dead time narrows the counts: the Poisson's range holds them)
        lo = (lo - 1).max(0);
        hi = (hi + 1).max(lo + 2);
        let poisson_pmf: Vec<f64> = (lo..=hi).map(|k| poisson(mean, k)).collect();
        let other_pmf: Vec<f64> = if other == Other::None { Vec::new() } else { (lo..=hi).map(|k| other.pmf(k)).collect() };
        let pm = s.pair_means();
        let pair = [poisson_range(pm[0]).1.max(2), poisson_range(pm[1]).1.max(2)];
        let gaps = if s.story == Story::Slices {
            let mu = s.mu();
            let first = (mu.ceil() as usize).max(1);
            let (a, b) = ((first as f64).log10(), (MOST_SLICES as f64).log10());
            let mut ns: Vec<usize> = (0..=48).map(|i| 10f64.powf(a + (b - a) * i as f64 / 48.0).round() as usize).collect();
            ns.dedup();
            ns.iter().map(|&n| ((n as f64).log10(), binomial_gap(n, mu).max(1e-12).log10())).collect()
        } else {
            Vec::new()
        };
        let gap_now = if s.story == Story::Slices { binomial_gap(s.slices_used(), s.mu()) } else { f64::NAN };
        let bell = if s.bell { bell_gaps(mean) } else { (f64::NAN, f64::NAN) };
        Laws { setup: *s, lo, hi, poisson: poisson_pmf, other, other_pmf, pair, gaps, gap_now, bell }
    }
}

// ----- the experiments -----------------------------------------------------------------------

struct Trial {
    button: &'static str,
    caption: &'static str,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "a great many tiny chances",
        caption: r"Each window is cut into $n$ slices, and each slice holds an event with chance $4/n$, independently of the others: the count is binomial, $n$ tries with chance $4/n$ (pale orange marks). With 4 slices each one is certain: always exactly 4. As the slices get finer the binomial's marks spread out and settle on the Poisson's bars (green), and the largest gap between their cumulative curves (second chart) falls: 0.21 at $n = 5$, 0.071 at 10, 0.0060 at 100 and 0.00059 at 1000, ten times the slices for a tenth of the gap. The variance, $4(1 - 4/n)$, rises to the mean, 4.",
    },
    Trial {
        button: "a longer window",
        caption: r"A stream of 1.5 events a unit of time, counted in windows of length 4 (the ticks mark each unit). A window's count is now the sum of four independent counts of windows of length 1, and is Poisson with mean $1.5 \times 4 = 6$: mean and variance both four times as large, so the spread, $\sqrt 6 = 2.4$, is only twice as wide, and the lean $1/\sqrt\mu$ halves, from 0.82 to 0.41. Empty windows go from 22 % of them to 0.25 %: 3 of these 1000 windows.",
    },
    Trial {
        button: "merge two streams",
        caption: r"Two independent streams on one timeline, 1.5 (cyan) and 2.5 (orange) events a unit of time. Together they are one stream of 4 a unit of time, and the total in a window is Poisson with mean $1.5 + 2.5 = 4$ (the bars): in these 1000 windows the totals have mean 4.14 and variance 4.19. In the second chart, each window's two counts against each other: no slope (correlation 0.024), as the streams know nothing of each other. Given the total, the split is binomial: in the 180 windows with 4 events in all, the cyan stream had 1.52 of them on average, where $4 \times 1.5/4 = 1.5$.",
    },
    Trial {
        button: "thin one: two independent counts",
        caption: r"A stream of 6 events a unit of time, each kept (cyan) or dropped (orange) by a fair coin of its own. The kept events are a Poisson stream of 3 a unit of time (the bars; in these 1000 windows mean 3.10 and variance 3.13), and so are the dropped ones (2.99 and 2.80). The surprise is in the second chart: a window with many kept events has no fewer dropped ones. The two counts are independent: their correlation here is 0.036, well inside $\pm 0.06$, where chance alone puts it 95 times in 100 with 1000 windows. Were there exactly 6 events in every window, it would be $-1$: each kept event one fewer dropped.",
    },
    Trial {
        button: "clusters: the variance outruns the mean",
        caption: r"Events now come in clumps (stacked dots): each arrival brings a random number of companions at the same instant, and the clumps come at random at a steady rate, so that there are still 4 events in a window on average. Two events now coincide: the third condition is broken. In these 1000 windows the counts' variance is 7.74, twice their mean, 3.95 (the ratio is 1.96; the steady stream's beside them, 1.03), and 70 windows are empty where $e^{-4}$ predicts 18. Their law is the negative binomial (pale orange marks), which predicts 62.5.",
    },
    Trial {
        button: "kept apart: the variance falls short",
        caption: r"After each event the stream is dead for half the mean gap, $1/8$ of a unit, and then waits at random at twice the rate, so that there are still 4 events in a window on average. Counts in windows side by side are no longer independent: an event holds the next one back, and the events fall more evenly than at random. The counts crowd round the mean: in these 1000 windows the variance is 1.10 and the mean 3.99 (the ratio is 0.27; the steady stream's, 1.03), and not one window is empty, where $e^{-4}$ predicts 18, and this stream's own law (pale orange marks) 0.46.",
    },
    Trial {
        button: "a large mean: a bell",
        caption: r"A mean of 50 events in a window. The lean, $1/\sqrt{50} = 0.14$, is small, and the bell with the same mean and variance (orange) runs over the bars. The largest gap between the two cumulative curves is 0.038, most of it the half bar by which a staircase and a smooth curve must miss each other: set against the bell's area up to $k + \frac12$, the middle between two bars, the gap is 0.0094. At a mean of 4 the two gaps are 0.13 and 0.032: both shrink nearly in proportion to $1/\sqrt\mu$.",
    },
];

/// The setup of experiment k, and whether the slices' ladder is run.
fn trial(k: usize) -> (Setup, bool) {
    let base = Setup::base();
    match k {
        0 => (Setup { story: Story::Slices, slices: 1000, ..base }, true),
        1 => (Setup { rate: 1.5, length: 4.0, ..base }, false),
        2 => (Setup { story: Story::Merged, rate: 1.5, rate2: 2.5, ..base }, false),
        3 => (Setup { story: Story::Thinned, rate: 6.0, keep: 0.5, ..base }, false),
        4 => (Setup { story: Story::Clustered, spread: 2.0, ..base }, false),
        5 => (Setup { story: Story::Spaced, dead: 0.5, ..base }, false),
        6 => (Setup { rate: 50.0, bell: true, ..base }, false),
        _ => (base, false),
    }
}

// ----- the scene -------------------------------------------------------------------------------

/// What is drawn, gliding to where it is going.
#[derive(Clone, Debug, Default)]
struct Look {
    /// The chart's range (x from and to, y's top), the bars' mean and its root, the
    /// sample's mean.
    frame: Glide,
    law: Bars,
    other: Bars,
    /// The histograms: the cyan sample's, and the orange's.
    cyan: Bars,
    orange: Bars,
    /// The pair chart's reach in each count; log₁₀ of the slices shown.
    side: Glide,
    /// The timeline's rows and whether a second chart stands beside the first (0 or 1).
    shape: Glide,
    /// The sample's mean; in a pair chart, the mean of the second count for each value
    /// of the first.
    estimates: Glide,
    moving: bool,
}

/// What the estimates' glide takes for a second (they follow about four times as
/// slowly as the rest of the picture).
const ESTIMATE_PACE: f32 = 0.28;

const X_LO: usize = 0;
const X_HI: usize = 1;
const Y_TOP: usize = 2;
const MEAN: usize = 3;
const ROOT: usize = 4;

pub struct Counting {
    setup: Setup,
    sample: Sample,
    laws: Laws,
    film: Film,
    /// The slices' ladder, while it runs: the time spent on it.
    sweep: Option<f64>,
    look: Look,
    labels: Labels,
    side_labels: Labels,
    y_axis: Axis,
    gap_axes: [Axis; 2],
    /// The chart's count axis, and the pair chart's two.
    count_axes: [CountAxis; 3],
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    dragging: bool,
    labels_moving: bool,
    /// The top the chart's range is gliding to (its axis is drawn with that range's ticks).
    top_goal: f64,
}

impl Counting {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Counting {
        let setup = Setup::base();
        let mut s = Counting {
            setup,
            sample: Sample::new(&setup),
            laws: Laws::of(&setup),
            film: Film::log(WINDOWS as f64, FILM_SECONDS),
            sweep: None,
            look: Look::default(),
            labels: Labels::default(),
            side_labels: Labels::default(),
            y_axis: Axis::default(),
            gap_axes: [Axis::default(); 2],
            count_axes: [CountAxis::default(); 3],
            canvas: None,
            dragging: false,
            labels_moving: false,
            top_goal: 0.25,
        };
        s.renew();
        s
    }

    /// Set up experiment k: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        let (setup, sweep) = trial(k);
        self.setup = setup;
        self.sweep = None;
        self.renew();
        if sweep {
            self.sweep = Some(0.0);
            self.setup.slices = ladder(self.setup.mu())[0];
            self.renew_whole();
        }
    }

    /// A new sample for the settings, played from the start.
    fn renew(&mut self) {
        self.setup = self.setup.kept();
        self.sample = Sample::new(&self.setup);
        self.laws = Laws::of(&self.setup);
        self.film = Film::log(WINDOWS as f64, FILM_SECONDS);
        self.film.play();
    }

    /// A new sample, made whole at once and shown whole (the ladder's rungs).
    fn renew_whole(&mut self) {
        self.setup = self.setup.kept();
        self.sample = Sample::new(&self.setup);
        self.sample.make(WINDOWS);
        self.laws = Laws::of(&self.setup);
        self.film = Film::log(WINDOWS as f64, FILM_SECONDS);
        self.film.seek(WINDOWS as f64);
        self.film.pause();
    }

    /// Bring what depends on the settings up to date with them.
    fn refresh(&mut self) {
        self.setup = self.setup.kept();
        if self.sample.setup != self.setup.key() {
            self.sweep = None;
            self.renew();
        } else if self.laws.setup != self.setup {
            self.laws = Laws::of(&self.setup);
        }
    }

    /// How many windows have landed (the one landing counted in part).
    fn landing(&self) -> f64 {
        self.film.at().max(0.0).min(self.sample.made as f64)
    }

    /// The film and the ladder `dt` seconds on, and the windows they show made.
    fn advance(&mut self, dt: f32) {
        if let Some(clock) = self.sweep {
            let clock = clock + dt.max(0.0) as f64;
            let steps = ladder(self.setup.mu());
            let rung = (clock / RUNG).floor() as usize;
            if rung >= steps.len() {
                self.sweep = None;
            } else {
                self.sweep = Some(clock);
                if self.setup.slices != steps[rung] {
                    self.setup.slices = steps[rung];
                    self.renew_whole();
                }
            }
        }
        self.film.advance(dt);
        let want = (self.film.at().ceil() as usize + 1).min(WINDOWS);
        self.sample.make(want);
    }

    /// Whether anything is on its way.
    fn busy(&self) -> bool {
        self.film.playing || self.sweep.is_some()
    }

    /// The counts the cyan histogram is of: the stream, the totals of two, the kept
    /// events, or the true stream beside a broken one.
    fn cyan(&self) -> Vec<u32> {
        let s = &self.sample;
        match self.setup.story {
            Story::Merged => s.a.iter().zip(&s.b).map(|(x, y)| x + y).collect(),
            st if st.broken() => s.b.clone(),
            _ => s.a.clone(),
        }
    }

    /// The broken stream's counts (none in the other stories).
    fn orange(&self) -> Option<&[u32]> {
        self.setup.story.broken().then_some(&self.sample.a[..])
    }

    /// The windows that have landed whole.
    fn landed(&self) -> usize {
        (self.landing().floor() as usize).min(self.sample.made)
    }

    /// Set the bars' mean by hand (the handle on the chart), through the first rate.
    fn set_mean(&mut self, mu: f64) {
        let s = &mut self.setup;
        let mu = mu.max(0.0);
        let rate = match s.story {
            Story::Merged => mu / s.length - s.rate2,
            Story::Thinned if s.keep > 0.0 => mu / (s.keep * s.length),
            Story::Thinned => s.rate,
            _ => mu / s.length,
        };
        s.rate = rate.max(RATE[0]).min(RATE[1]);
    }
}

// ----- the layout ------------------------------------------------------------------------------

/// Where everything goes in a window (logical pixels from its top-left corner).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Titles, and small print.
    text: f32,
    small: f32,
    stories: [Rect; 7],
    play: Rect,
    renew: Rect,
    /// The timeline: its title (bottom-left), its rows' rectangle, and how many windows.
    strip_head: Vec2,
    strip: Rect,
    shown: usize,
    /// The chart of counts: its title and its plot's rectangle.
    chart_head: Vec2,
    chart: Rect,
    /// The second chart (none in some stories) and the table.
    side_head: Vec2,
    side: Rect,
    table: Rect,
    /// Where the key goes (none where there is no room).
    key: Option<Vec2>,
    /// Only the chart: the window is too small for the rest.
    compact: bool,
}

/// The height of one row of the timeline.
fn row_height(narrow: bool) -> f32 {
    if narrow {
        40.0
    } else {
        46.0
    }
}

impl Layout {
    /// For a timeline of `rows` rows and a second chart's share `side` (both may be
    /// between two values while the picture glides from one story to another).
    fn of(view: Vec2, inset: f32, rows: f32, side: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 700.0;
        let (text, small) = if narrow { (12.0, 10.5) } else { (13.5, 11.5) };
        let margin = if narrow { 10.0 } else { 22.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 12.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let (rows, side) = (rows.max(1.0).min(2.0), side.max(0.0).min(1.0));
        let mut lay = Layout {
            view,
            narrow,
            text,
            small,
            stories: [none; 7],
            play: none,
            renew: none,
            strip_head: Vec2::ZERO,
            strip: none,
            shown: 0,
            chart_head: Vec2::ZERO,
            chart: none,
            side_head: Vec2::ZERO,
            side: none,
            table: none,
            key: None,
            compact: false,
        };
        if view.y - top < 430.0 || view.x < 280.0 {
            // the chart alone
            lay.compact = true;
            lay.narrow = true;
            lay.chart_head = Vec2::new(margin, top + 18.0);
            lay.chart = r(margin + 40.0, top + 50.0, view.x - margin - 8.0, view.y - 34.0);
            return lay;
        }
        let button_h = if narrow { 24.0 } else { 26.0 };
        let mut y;
        if narrow {
            let one = plot::even_row(4, margin, view.x - margin, top, button_h, 5.0);
            let two = plot::even_row(5, margin, view.x - margin, top + button_h + 5.0, button_h, 5.0);
            for (k, b) in one.iter().chain(two.iter()).take(7).enumerate() {
                lay.stories[k] = *b;
            }
            lay.play = two.get(3).copied().unwrap_or(none);
            lay.renew = two.get(4).copied().unwrap_or(none);
            y = top + 2.0 * button_h + 5.0;
        } else {
            let split = margin + (view.x - 2.0 * margin) * 0.74;
            let row = plot::even_row(7, margin, split, top, button_h, 6.0);
            let two = plot::even_row(2, split + 18.0, view.x - margin, top, button_h, 6.0);
            for (k, b) in row.iter().take(7).enumerate() {
                lay.stories[k] = *b;
            }
            lay.play = two.first().copied().unwrap_or(none);
            lay.renew = two.get(1).copied().unwrap_or(none);
            y = top + button_h;
        }
        // the timeline: its title, its rows, the time along it and a line under it
        let row_h = row_height(narrow);
        lay.strip_head = Vec2::new(margin, y + if narrow { 22.0 } else { 26.0 });
        let strip_top = lay.strip_head.y + 8.0;
        lay.strip = r(margin + 6.0, strip_top, view.x - margin - 6.0, strip_top + rows * row_h);
        lay.shown = (((lay.strip.1.x - lay.strip.0.x) / if narrow { 58.0 } else { 88.0 }).floor() as usize).clamp(4, MOST_SHOWN);
        y = lay.strip.1.y + 36.0;
        if narrow {
            // the chart, the second chart under it, and the table at the foot
            let head = text + 12.0;
            let room = view.y - 8.0 - y;
            let side_h = side * (room * 0.36).min(196.0);
            let table_h = 84.0;
            let with_table = room - side_h - table_h > 230.0;
            lay.chart_head = Vec2::new(margin, y + head);
            let chart_bottom = view.y - 8.0 - side_h - if with_table { table_h } else { 0.0 } - 34.0;
            lay.chart = r(margin + 40.0, y + head + 30.0, view.x - margin - 8.0, chart_bottom);
            if side > 0.0 {
                let y0 = chart_bottom + 34.0;
                lay.side_head = Vec2::new(margin, y0 + head);
                lay.side = r(margin + 40.0, y0 + head + 26.0 * side, view.x - margin - 8.0, (y0 + side_h - 30.0).max(y0 + head + 26.0 * side + 1.0));
            }
            if with_table {
                lay.table = r(margin, view.y - 8.0 - table_h + 6.0, view.x - margin, view.y - 8.0);
            }
        } else {
            let column = (view.x - 2.0 * margin) * 0.36;
            let (c0, c1) = (view.x - margin - column, view.x - margin);
            let head = text + 14.0;
            lay.chart_head = Vec2::new(margin, y + head);
            lay.chart = r(margin + 46.0, y + head + 34.0, c0 - 36.0, view.y - 44.0);
            let mut cy = y;
            if side > 0.0 {
                let h = ((view.y - y) * 0.46).min(column * 0.95) * side;
                lay.side_head = Vec2::new(c0, cy + head);
                lay.side = r(c0 + 40.0, cy + head + 30.0 * side, c1 - 8.0, cy + h);
                cy += h + 36.0 * side;
            }
            // (the table where there is room for its rows and its line under them)
            if view.y - 8.0 - (cy + 10.0) >= 130.0 {
                lay.table = r(c0, cy + 10.0, c1, (cy + 160.0).min(view.y - 8.0));
                let key_top = lay.table.1.y + 18.0;
                if view.y - key_top > 120.0 {
                    lay.key = Some(Vec2::new(c0, key_top));
                }
            }
        }
        lay
    }
}

// ----- what is drawn, gliding -------------------------------------------------------------------

impl Counting {
    /// Bring the picture `dt` seconds nearer to what it shows (`snap`: there at once).
    fn follow(&mut self, dt: f32, snap: bool) {
        let s = self.setup;
        let laws = &self.laws;
        let landing = self.landing();
        let cyan = shares(&self.cyan(), landing, laws.lo, laws.hi);
        let orange = self.orange().map(|o| shares(o, landing, laws.lo, laws.hi)).unwrap_or_default();
        // the top: over the tallest bar of the laws; once the run is over, over the
        // sample's too where that is taller, in steps of a tenth of the laws' (while the
        // sample grows, its bars may stand a little over the top, cut there, rather than
        // have the axis move about with them)
        let law_top = laws.poisson.iter().chain(laws.other_pmf.iter()).copied().filter(|v| v.is_finite()).fold(0.0, f64::max).max(1e-3);
        let sample_top = if self.busy() { 0.0 } else { cyan.iter().chain(orange.iter()).copied().filter(|v| v.is_finite()).fold(0.0, f64::max) };
        let step = 0.1 * law_top;
        let tallest = law_top.max((sample_top / step).ceil() * step);
        let mean = s.mean();
        let mut frame = [laws.lo as f32 - 0.6, laws.hi as f32 + 0.6, (tallest * 1.22).max(0.02) as f32, mean as f32, mean.sqrt() as f32];
        // (while the mean is dragged the chart holds its ranges: were they to follow it,
        // the pointer standing still would stand for an ever larger mean)
        if self.dragging && self.look.frame.shown.len() == frame.len() {
            for i in [X_LO, X_HI, Y_TOP] {
                frame[i] = self.look.frame.get(i);
            }
        }
        self.top_goal = frame[Y_TOP] as f64;
        // what is worked out from the sample: its mean, and the pair chart's means of the
        // second count (where there are too few windows yet, what they should be)
        let mut estimates = vec![running_mean(&self.cyan(), landing).unwrap_or(mean) as f32];
        if s.story.paired() {
            let expected = s.pair_means()[1];
            estimates.extend(self.sample_pair_means(landing).iter().map(|m| m.unwrap_or(expected) as f32));
        }
        let pm = laws.pair;
        let side = [pm[0] as f32, pm[1] as f32, (s.slices_used() as f32).log10()];
        let shape = [s.story.rows() as f32, s.story.side() as u8 as f32];
        let mut moving = false;
        if snap {
            self.look.frame.snap(&frame);
            self.look.side.snap(&side);
            self.look.shape.snap(&shape);
            self.look.estimates.snap(&estimates);
        } else {
            moving |= self.look.frame.follow(&frame, dt, false);
            moving |= self.look.side.follow(&side, dt, false);
            moving |= self.look.shape.follow(&shape, dt, false);
            // (more slowly: they change with each window that lands, and the eases
            // make of that a steady drift)
            moving |= self.look.estimates.follow(&estimates, dt * ESTIMATE_PACE, false);
        }
        moving |= self.look.law.follow(laws.lo, &laws.poisson, dt);
        moving |= self.look.other.follow(laws.lo, &laws.other_pmf, dt);
        moving |= self.look.cyan.follow(laws.lo, &cyan, dt);
        moving |= self.look.orange.follow(laws.lo, &orange, dt);
        self.look.moving = moving;
    }
}

// ----- the colours and the kinds of line ---------------------------------------------------------

/// Window borders, and the rows' lines.
const BORDERS: u8 = OWN;
/// Ticks whose number changes with the settings: units of time, slices.
const TICKS: u8 = OWN + 1;
/// Now, as the stream runs.
const CURSOR: u8 = OWN + 2;
/// The drifting rate.
const RATE_CURVE: u8 = OWN + 3;
/// The orange law's marks.
const OTHER_MARKS: u8 = OWN + 4;
/// The bell.
const BELL: u8 = OWN + 5;
/// The leaders of the chart's labels.
const LEADERS: u8 = OWN + 6;
/// The pair chart's means.
const PAIR_MEANS: u8 = OWN + 7;
/// The gap against n.
const GAP_CURVE: u8 = OWN + 8;
const SIDE_LEADERS: u8 = OWN + 9;
/// The pair chart's line of the second count's mean (dashed).
const PAIR_FLAT: u8 = OWN + 10;
/// The axes of counts: three kinds each (see `CountAxis`): the chart's, and the pair
/// chart's two.
const COUNT_AXIS: u8 = OWN + 11;
const PAIR_X: u8 = OWN + 14;
const PAIR_Y: u8 = OWN + 17;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[
            AXES,
            CURVES,
            MARKS,
            plot::BUTTONS,
            BORDERS,
            TICKS,
            CURSOR,
            RATE_CURVE,
            OTHER_MARKS,
            BELL,
            LEADERS,
            PAIR_MEANS,
            GAP_CURVE,
            SIDE_LEADERS,
            COUNT_AXIS,
            COUNT_AXIS + 1,
            COUNT_AXIS + 2,
            PAIR_X,
            PAIR_X + 1,
            PAIR_X + 2,
            PAIR_Y,
            PAIR_Y + 1,
            PAIR_Y + 2,
        ],
        &[MARKS, PAIR_FLAT],
        &[1, 2],
    );
}

/// A small filled disc on the screen (triangles, which `eidos motion` does not follow:
/// for what comes and goes many at a time). (`plot`'s own is private: this is a copy.)
fn blob(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = f.hud_at(2, at);
    let rim: [Vec3; 10] = std::array::from_fn(|k| f.hud_at(2, at + Vec2::from_angle(k as f32 * TAU / 10.0) * radius));
    for k in 0..10 {
        f.dl.tris_alpha.tri(c, rim[k], rim[(k + 1) % 10], color);
    }
}

/// A small filled square on the screen: what a blob is drawn as where there are
/// thousands of them (two triangles instead of ten).
fn speck(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = [Vec2::new(-1.0, -1.0), Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0)].map(|d| f.hud_at(2, at + d * radius * 0.85));
    f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
}

/// The whole-number ticks of an axis of counts, kept from frame to frame (as
/// `plot::Axis` keeps a linear one, which may choose ticks between whole numbers): their
/// spacing (1, 2, 5, 10, ...) held while it stays fit, and the ticks those of the range
/// the chart is gliding to, those beyond the range shown waiting unseen at the axis's
/// end. Their number then does not change in every frame of a glide, and `eidos motion`
/// can follow them. A spacing's place on the ladder 1, 2, 5, 10, ... picks one of three
/// kinds of line from the one given, so that a change of spacing empties one batch and
/// fills another, and the tick that now stands for 5 is not taken for the one that stood
/// for 10. Keep one in the scene for each such axis, and hold all three kinds.
#[derive(Clone, Copy, Debug, Default)]
struct CountAxis {
    step: f64,
}

impl CountAxis {
    /// The axis along the bottom of `p` (`across`) or up its left, in the batch of
    /// `kind`, with the ticks of the range `goal`, and its name under the middle (or
    /// over the top).
    #[allow(clippy::too_many_arguments)]
    fn draw(&mut self, f: &mut Frame, p: &Plot, kind: u8, goal: [f64; 2], name: &str, size: f32, across: bool) {
        if p.tiny() {
            return;
        }
        let (min, max) = p.rect;
        let own = if across { p.x } else { p.y };
        let [lo, hi] = if goal[0].is_finite() && goal[1].is_finite() && goal[1] > goal[0] { goal } else { own };
        let pixels = if across { p.width() } else { p.height() };
        let apart = if across { 46.0 } else { 30.0 };
        let gap = |step: f64| pixels as f64 * step / (hi - lo);
        if !(self.step >= 1.0 && gap(self.step) >= 0.66 * apart && (self.step == 1.0 || gap(self.step) <= 3.0 * apart)) {
            self.step = plot::round_step((hi - lo) / (pixels as f64 / apart).max(1.0)).max(1.0);
        }
        let step = self.step;
        let ticks = Ticks::stepped(lo.max(0.0).ceil(), hi, step);
        let kind = kind + ((step.log10() * 3.0).round() as i64).rem_euclid(3) as u8;
        if across {
            plot::line_of(f, kind, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
        } else {
            plot::line_of(f, kind, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(0.8));
        }
        for v in ticks.values() {
            let (along, a, b) = if across { (p.px_x(v), min.x, max.x) } else { (p.px_y(v), max.y, min.y) };
            let (a, b) = (a.min(b), a.max(b));
            let beyond = (a - along).max(along - b).max(0.0);
            let seen = if along.is_finite() { (1.0 - beyond / 6.0).clamp(0.0, 1.0) } else { 0.0 };
            let at = if along.is_finite() { along.max(a).min(b) } else { a };
            let text = num_count(v.round() as i64);
            if across {
                plot::line_of(f, kind, Vec2::new(at, max.y), Vec2::new(at, max.y + 4.0), 1.0, pal::DIM.a(0.8 * seen));
                f.text_px(Vec2::new(at, max.y + 6.0), text, size, pal::DIM.a(seen), Align2::CENTER_TOP);
            } else {
                plot::line_of(f, kind, Vec2::new(min.x - 4.0, at), Vec2::new(min.x, at), 1.0, pal::DIM.a(0.8 * seen));
                f.text_px(Vec2::new(min.x - 6.0, at), text, size, pal::DIM.a(seen), Align2::RIGHT_CENTER);
            }
        }
        if !name.is_empty() {
            if across {
                f.text_px(Vec2::new((min.x + max.x) * 0.5, max.y + 8.0 + size), name, size, pal::DIM, Align2::CENTER_TOP);
            } else {
                f.text_px(Vec2::new(min.x - 30.0, min.y - 6.0), name, size, pal::DIM, Align2::LEFT_BOTTOM);
            }
        }
    }
}

/// A column of the table: the mean, the variance, their ratio, and the share of
/// windows with none.
type Row = (f64, f64, Option<f64>, f64);

/// A count or a share as the picture writes it: three significant figures.
fn sig(v: f64) -> String {
    num_sig(v, 3)
}

impl Counting {
    /// The buttons over the picture; true if a setting changed.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let size = lay.small;
        let mut changed = false;
        for (k, story) in Story::ALL.into_iter().enumerate() {
            if plot::button(f, lay.stories[k], story.button(), size, self.setup.story == story) && self.setup.story != story {
                self.setup.story = story;
                self.sweep = None;
                changed = true;
            }
        }
        let word = if self.sweep.is_some() { "❚❚ pause" } else { self.film.word() };
        if plot::button(f, lay.play, word, size, false) {
            if self.sweep.is_some() {
                self.sweep = None;
            } else {
                self.film.click();
            }
        }
        if plot::button(f, lay.renew, "new sample", size, false) {
            self.setup.seed = self.setup.seed.wrapping_add(1);
            changed = true;
        }
        changed
    }

    /// The chart's plot, with its ranges as they glide.
    fn chart_plot(&self, lay: &Layout) -> Plot {
        let fr = &self.look.frame;
        Plot::new(lay.chart, [fr.get(X_LO) as f64, fr.get(X_HI) as f64], [0.0, fr.get(Y_TOP) as f64])
    }

    /// The mean dragged along the chart's axis.
    fn drag(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.chart_plot(lay);
        let shown = self.look.frame.get(MEAN) as f64;
        let at = if shown.is_finite() { shown } else { self.setup.mean() };
        if let Some((x, _)) = p.handle(f, 1, at, 0.0, TRUTH) {
            if x.is_finite() {
                self.set_mean(x);
                self.dragging = true;
            }
        }
    }

    /// The timeline: the first windows of the run, their events and their counts.
    fn draw_strip(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let (min, max) = lay.strip;
        let shown = lay.shown.max(1);
        let length = s.length;
        let span = shown as f64 * length;
        let x_of = |time: f64| min.x + (max.x - min.x) * (time / span) as f32;
        let rows = s.story.rows();
        let row_h = (max.y - min.y) / rows as f32;
        hud_panel(f, min - Vec2::new(6.0, 6.0), max + Vec2::new(6.0, 30.0));
        // the title
        let title = match s.story {
            Story::Scattered => format!(r"Events at random, $\lambda = {}$ a unit of time on average, in windows of length $t = {}$", num_short(s.rate, 3), num_short(length, 3)),
            Story::Slices => format!(r"Each window cut into $n = {}$ slices, each with an event with chance $\mu/n = {}$", num_count(s.slices_used()), num_short(s.chance(), 3)),
            Story::Merged => format!(r"Two streams, $\lambda_1 = {}$ and $\lambda_2 = {}$ a unit of time, on one timeline", num_short(s.rate, 3), num_short(s.rate2, 3)),
            Story::Thinned => format!(r"A stream of $\lambda = {}$ a unit of time, each event kept with chance $q = {}$", num_short(s.rate, 3), num_short(s.keep, 3)),
            Story::Clustered => format!(r"Clumps of events at one instant (orange) beside a steady stream (cyan), both $\lambda = {}$ on average", num_short(s.rate, 3)),
            Story::Spaced => format!(r"A dead time of ${}$ after each event (orange) beside a steady stream (cyan), both $\lambda = {}$", num_short(s.dead_time(), 3), num_short(s.rate, 3)),
            Story::Drifting => format!(r"A rate that swings from ${}$ to ${}$ and back (orange) beside a steady $\lambda = {}$ (cyan)", num_short(s.rate * (1.0 - s.swing), 3), num_short(s.rate * (1.0 + s.swing), 3), num_short(s.rate, 3)),
        };
        let title = if lay.narrow { short_title(s) } else { title };
        f.text_px(lay.strip_head, title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        // how far the run has got: now, on the timeline
        let reached = if self.sweep.is_some() { f64::INFINITY } else { self.landing() };
        let now = (reached * length).min(span);
        // the rows' lines, the windows' borders, and the units of time
        for r in 0..rows {
            let y = min.y + (r + 1) as f32 * row_h - 6.0;
            plot::line_of(f, BORDERS, Vec2::new(min.x, y), Vec2::new(max.x, y), 1.0, pal::DIM.a(0.7));
        }
        for w in 0..=shown {
            let x = x_of(w as f64 * length);
            plot::line_of(f, BORDERS, Vec2::new(x, min.y), Vec2::new(x, max.y + 4.0), 1.0, pal::DIM.a(0.55));
        }
        // (a unit of time, and the slices, where they are far enough apart to be seen)
        let per_unit = (max.x - min.x) / span as f32;
        if (length - 1.0).abs() > 1e-9 && per_unit >= 6.0 {
            let mut u = 1.0;
            while u < span - 1e-9 {
                let x = x_of(u);
                plot::line_of(f, TICKS, Vec2::new(x, max.y - 10.0), Vec2::new(x, max.y + 3.0), 1.0, pal::DIM.a(0.5));
                u += 1.0;
            }
        }
        if s.story == Story::Slices {
            let n = s.slices_used();
            let per_slice = (max.x - min.x) / (shown * n) as f32;
            if per_slice >= 4.0 {
                for w in 0..shown {
                    for j in 1..n {
                        let x = x_of((w as f64 + j as f64 / n as f64) * length);
                        let y = max.y - 6.0;
                        plot::line_of(f, TICKS, Vec2::new(x, y - 10.0), Vec2::new(x, y), 1.0, pal::DIM.a(0.45));
                    }
                }
            }
        }
        // the time at the borders
        let every = ((32.0 / ((max.x - min.x) / shown as f32)).ceil() as usize).max(1);
        for w in (0..=shown).step_by(every) {
            f.text_px(Vec2::new(x_of(w as f64 * length), max.y + 6.0), num_short(w as f64 * length, 3), lay.small, pal::DIM, Align2::CENTER_TOP);
        }
        // the drifting rate over its row, from λ(1 − a) at the row's line to λ(1 + a)
        if s.story == Story::Drifting {
            let (a, period) = (s.swing, PERIOD * length);
            // (between the row's line and the counts over it)
            let (low, high) = (min.y + row_h - 8.0, min.y + lay.small + 8.0);
            let y_of = |time: f64| {
                let level = 0.5 * (1.0 + (TAU64 * time / period).sin()) as f32;
                low + (high - low) * level
            };
            let pts: Vec<Vec2> = (0..=120).map(|i| span * i as f64 / 120.0).map(|t| Vec2::new(x_of(t), if a > 0.0 { y_of(t) } else { min.y + row_h * 0.5 })).collect();
            plot::path_of(f, RATE_CURVE, &pts, 1.4, OTHER.a(0.45));
        }
        // the events up to now
        let dead = s.dead_time();
        let radius = if lay.narrow { 3.0 } else { 3.6 };
        let crowded = self.sample.spots.len() > 1500;
        for spot in &self.sample.spots {
            if spot.time > now || spot.time >= span {
                continue;
            }
            // (a clump stands in a column from the line up, pressed closer where it is
            // too tall for the room under the counts)
            let line = min.y + (spot.row as f32 + 1.0) * row_h - 6.0;
            let room = (row_h - 6.0 - (lay.small + 5.0) - 2.0 * radius - 1.0).max(0.0);
            let step = if spot.size > 1 { (2.0 * radius + 1.0).min(room / (spot.size - 1) as f32) } else { 0.0 };
            let y = line - radius - 1.0 - spot.level as f32 * step;
            let color = match (spot.other, s.story) {
                (true, Story::Thinned) => OTHER.a(0.55),
                (true, _) => OTHER,
                _ => DATA,
            };
            let x = x_of(spot.time);
            if crowded {
                speck(f, Vec2::new(x, y), radius, color);
            } else {
                blob(f, Vec2::new(x, y), radius, color);
            }
            if s.story == Story::Spaced && spot.other {
                let line = min.y + row_h - 6.0;
                let end = x_of((spot.time + dead).min(span));
                plot::fill(f, (Vec2::new(x, line - 2.0), Vec2::new(end.max(x + 1.0), line + 2.0)), OTHER.a(0.35));
            }
        }
        // the counts of the windows done
        let done = if self.sweep.is_some() { shown } else { (reached.floor() as usize).min(shown) };
        for w in 0..done.min(self.sample.made) {
            let cx = x_of((w as f64 + 0.5) * length);
            let (a, b) = (self.sample.a[w], self.sample.b[w]);
            let size = lay.small + 1.0;
            match s.story {
                Story::Merged | Story::Thinned => {
                    let text = format!("${} + {}$", tint(DATA, &a.to_string()), tint(OTHER, &b.to_string()));
                    f.text_px(Vec2::new(cx, min.y + 2.0), text, size, pal::TEXT, Align2::CENTER_TOP);
                }
                st if st.broken() => {
                    f.text_px(Vec2::new(cx, min.y + 2.0), a.to_string(), size, OTHER, Align2::CENTER_TOP);
                    f.text_px(Vec2::new(cx, min.y + row_h + 2.0), b.to_string(), size, DATA, Align2::CENTER_TOP);
                }
                _ => f.text_px(Vec2::new(cx, min.y + 2.0), a.to_string(), size, DATA, Align2::CENTER_TOP),
            }
        }
        // now
        let (cx, seen) = if now < span && self.film.playing { (x_of(now), 0.9) } else { (max.x, 0.0) };
        plot::line_of(f, CURSOR, Vec2::new(cx, min.y), Vec2::new(cx, max.y + 4.0), 1.5, pal::WHITE.a(seen));
        // what the strip is of
        let note = format!("the first {} of the {} windows; the chart below counts all of them", shown, num_count(WINDOWS));
        f.text_px(Vec2::new(max.x, max.y + 6.0 + lay.small + 4.0), note, lay.small, pal::DIM.a(0.8), Align2::RIGHT_TOP);
    }

    /// The chart of counts: the Poisson's bars, the histograms, the orange law or the
    /// bell, and the marks of the mean.
    fn draw_chart(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let p = self.chart_plot(lay);
        if p.tiny() {
            return;
        }
        p.backing(f, 46.0, 34.0, 40.0, 12.0);
        let landed = self.landed();
        let title = match s.story {
            Story::Merged => format!("the total in each window, {} windows, against the Poisson", num_count(landed)),
            Story::Thinned => format!("the kept events in each window, {} windows, against the Poisson", num_count(landed)),
            st if st.broken() => format!("the counts of both streams, {} windows each, against the Poisson", num_count(landed)),
            _ => format!("how often each count came in {} windows, against the Poisson", num_count(landed)),
        };
        f.text_px(lay.chart_head, title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        self.y_axis.y(f, &p, [0.0, self.top_goal], "share of windows", lay.small);
        let goal = [self.laws.lo as f64 - 0.6, self.laws.hi as f64 + 0.6];
        self.count_axes[0].draw(f, &p, COUNT_AXIS, goal, r"count in a window, $k$", lay.small, true);
        // the Poisson's bars, the one for none lit
        let zero_lit = TRUTH.mix(pal::WHITE, 0.35).a(0.62);
        p.pmf(f, self.look.law.first(), &self.look.law.heights(), |k| k == 0, TRUTH.a(0.5), zero_lit);
        // the samples, as narrower bars inside the Poisson's (side by side, the steady
        // stream's and the broken one's)
        let broken = s.story.broken();
        let (cyan_at, orange_at) = if broken { ([-0.36, -0.02], [0.02, 0.36]) } else { ([-0.22, 0.22], [0.0, 0.0]) };
        for (i, h) in self.look.cyan.heights().iter().enumerate() {
            let k = (self.look.cyan.first() + i as i64) as f64;
            p.bar(f, k + cyan_at[0], k + cyan_at[1], 0.0, *h, 0.0, DATA.a(0.85));
        }
        if broken {
            for (i, h) in self.look.orange.heights().iter().enumerate() {
                let k = (self.look.orange.first() + i as i64) as f64;
                p.bar(f, k + orange_at[0], k + orange_at[1], 0.0, *h, 0.0, OTHER.a(0.85));
            }
        }
        // the orange law: a mark at each bar's height
        let first = self.look.other.first();
        for (i, h) in self.look.other.heights().iter().enumerate() {
            let k = (first + i as i64) as f64;
            let (from, to) = if broken { (0.0, 0.42) } else { (-0.44, 0.44) };
            if *h > 0.0 && k >= p.x[0] && k <= p.x[1] && *h <= p.y[1] {
                plot::line_of(f, OTHER_MARKS, p.at(k + from, *h), p.at(k + to, *h), 2.4, OTHER.mix(pal::WHITE, 0.25));
            }
        }
        // the bell
        let fr = &self.look.frame;
        let (mean, root, xbar) = (fr.get(MEAN) as f64, fr.get(ROOT) as f64, self.look.estimates.get(0) as f64);
        if s.bell && mean > 0.0 {
            let sd = mean.sqrt();
            let [a, b] = p.x;
            let pts = (0..=300).map(|i| {
                let x = a + (b - a) * i as f64 / 300.0;
                (x, (-0.5 * ((x - mean) / sd).powi(2)).exp() / (sd * TAU64.sqrt()))
            });
            p.path_even(f, BELL, pts, 300, 2.2, OTHER);
        }
        // the mean, and one standard deviation either side of it, over the bars
        let top = self.look.law.heights().iter().copied().fold(0.0, f64::max);
        let level = (top * 1.08).min(p.y[1] * 0.97);
        let foot = p.at(mean, 0.0);
        let head = p.at(mean, level);
        plot::dashed_of(f, MARKS, foot, head, 1.3, TRUTH.a(0.9));
        let (l, r) = (p.at(mean - root, level), p.at(mean + root, level));
        let (l, r) = (l.max(p.rect.0).min(p.rect.1), r.max(p.rect.0).min(p.rect.1));
        plot::line_of(f, MARKS, l, r, 1.4, TRUTH.a(0.9));
        plot::line_of(f, MARKS, l - Vec2::new(0.0, 4.0), l + Vec2::new(0.0, 4.0), 1.4, TRUTH.a(0.9));
        plot::line_of(f, MARKS, r - Vec2::new(0.0, 4.0), r + Vec2::new(0.0, 4.0), 1.4, TRUTH.a(0.9));
        // the sample's mean, under the axis
        let xb = p.at(xbar, 0.0);
        // (drawn in every frame, unseen before the first window or beyond the chart, so
        // that its batch keeps its count)
        let seen = landed > 0 && xb.x >= p.rect.0.x && xb.x <= p.rect.1.x;
        let xb_at = if xb.is_finite() { xb.max(p.rect.0).min(p.rect.1) } else { p.rect.0 };
        plot::line_of(f, MARKS, xb_at + Vec2::new(0.0, -7.0), xb_at, 2.4, if seen { ESTIMATE } else { Color::CLEAR });
        // the labels
        let laws = &self.laws;
        let mu = s.mean();
        let mut labels = Vec::new();
        let mean_text = if lay.narrow {
            format!(r"$\mu = {}$, $\sqrt\mu = {}$", num_short(mu, 3), num_short(mu.sqrt(), 3))
        } else {
            format!(r"mean $\mu = {}$, give or take $\sqrt\mu = {}$", num_short(mu, 3), num_short(mu.sqrt(), 3))
        };
        labels.push(
            Label::new(r + Vec2::new(4.0, -4.0), Align2::LEFT_BOTTOM, mean_text, TRUTH)
                .or(l + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM)
                .key("mean"),
        );
        if landed > 0 {
            let text = if lay.narrow { format!(r"$\bar x = {}$", sig(xbar)) } else { format!(r"the sample's mean, ${}$", sig(xbar)) };
            labels.push(Label::new(xb + Vec2::new(6.0, -10.0), Align2::LEFT_BOTTOM, text, ESTIMATE).leader(xb + Vec2::new(0.0, -7.0)).key("xbar"));
        }
        if laws.lo == 0 && mu < 12.0 {
            let p0 = poisson(mu, 0);
            let at = p.at(0.0, self.look.law.heights().first().copied().unwrap_or(p0));
            let text = if lay.narrow { format!(r"$e^{{-\mu}} = {}$", sig(p0)) } else { format!(r"none: $e^{{-\mu}} = {}$", sig(p0)) };
            labels.push(Label::new(at + Vec2::new(0.0, -6.0), Align2::LEFT_BOTTOM, text, TRUTH.mix(pal::WHITE, 0.35)).leader(at).key("none"));
        }
        // two equal bars where the mean is a whole number
        if mu >= 1.0 && (mu - mu.round()).abs() < 1e-9 && mu <= 40.0 {
            let m = mu.round();
            let at = p.at(m - 0.5, poisson(mu, m as i64));
            labels.push(
                Label::new(at + Vec2::new(0.0, -26.0), Align2::CENTER_BOTTOM, if lay.narrow { format!(r"$P({}) = P({})$", m - 1.0, m) } else { format!(r"two equal bars: $P({}) = P({})$", m - 1.0, m) }, TRUTH)
                    .leader(at + Vec2::new(0.0, -2.0))
                    .key("tie"),
            );
        }
        // the legend, at the top right
        let corner = Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 6.0);
        let narrow = lay.narrow;
        let mut legend: Vec<(String, Color)> = vec![(if narrow { "Poisson".to_string() } else { format!(r"Poisson, mean ${}$", num_short(mu, 3)) }, TRUTH)];
        let sample_name = match s.story {
            Story::Merged => "the totals",
            Story::Thinned => "the kept events",
            st if st.broken() => "the steady stream",
            Story::Slices => "the slices' counts",
            _ => "the windows' counts",
        };
        legend.push((if !narrow { sample_name } else if broken { "steady" } else { "this sample" }.to_string(), DATA));
        if broken {
            legend.push((if narrow { s.story.button().to_string() } else { format!("the stream {}", s.story.name()) }, OTHER));
        }
        match &laws.other {
            Other::Binomial { n, .. } => legend.push((format!(r"binomial, $n = {}$", num_count(*n)), OTHER)),
            Other::NegBin(_) => legend.push(((if narrow { "its law" } else { "negative binomial" }).to_string(), OTHER)),
            Other::Mixture(_) => legend.push(((if narrow { "its law" } else { "Poisson, its mean drifting" }).to_string(), OTHER)),
            Other::Dead { .. } => legend.push(((if narrow { "its law" } else { "the law of its counts" }).to_string(), OTHER)),
            Other::None => {}
        }
        if s.bell {
            legend.push((if narrow { "the bell".to_string() } else { r"the bell, mean and variance $\mu$".to_string() }, OTHER));
        }
        for (i, (text, color)) in legend.into_iter().enumerate() {
            labels.push(Label::new(corner + Vec2::new(0.0, i as f32 * (lay.small + 14.0)), Align2::RIGHT_TOP, text, color).key(("legend", i)));
        }
        self.labels_moving |= self.labels.place(f, p.rect, lay.small, LEADERS, labels);
    }

    /// The second chart: each window's two counts against each other, or the gap against n.
    fn draw_side(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        if !s.story.side() || lay.side.1.x - lay.side.0.x < 40.0 || lay.side.1.y - lay.side.0.y < 40.0 {
            return;
        }
        if s.story == Story::Slices {
            self.draw_gaps(f, lay);
        } else {
            self.draw_pairs(f, lay);
        }
    }

    fn draw_pairs(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let reach = [self.look.side.get(0) as f64, self.look.side.get(1) as f64];
        let p = Plot::new(lay.side, [-0.6, reach[0] + 0.6], [-0.6, reach[1] + 0.6]);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 30.0, 30.0, 10.0);
        let landed = self.landed();
        let (a, b) = (&self.sample.a[..landed], &self.sample.b[..landed]);
        let r = correlation(a, b);
        let (first, second) = if s.story == Story::Merged { ("first stream", "second stream") } else { ("kept", "dropped") };
        let title = match r {
            Some(r) => format!("each window's two counts: correlation ${}$", num(r, 3)),
            None => "each window's two counts".to_string(),
        };
        f.text_px(lay.side_head, title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        let goal = self.laws.pair.map(|r| r as f64 + 0.6);
        self.count_axes[1].draw(f, &p, PAIR_X, [-0.6, goal[0]], first, lay.small, true);
        self.count_axes[2].draw(f, &p, PAIR_Y, [-0.6, goal[1]], second, lay.small, false);
        // a disc at each pair of counts, its area as the windows with that pair
        let (wa, wb) = ((reach[0].max(0.0) as usize) + 1, (reach[1].max(0.0) as usize) + 1);
        let mut cells = vec![0u32; wa * wb];
        for (&x, &y) in a.iter().zip(b) {
            if (x as usize) < wa && (y as usize) < wb {
                cells[y as usize * wa + x as usize] += 1;
            }
        }
        let most = cells.iter().copied().max().unwrap_or(0).max(1) as f32;
        let cell = (p.width() / (p.x[1] - p.x[0]) as f32).min(p.height() / (p.y[1] - p.y[0]) as f32);
        for j in 0..wb {
            for i in 0..wa {
                let n = cells[j * wa + i];
                if n > 0 {
                    blob(f, p.at(i as f64, j as f64), 0.5 * cell * 0.92 * (n as f32 / most).sqrt(), DATA.a(0.8));
                }
            }
        }
        // what the second count is on average, whatever the first: a flat line
        let mean2 = s.pair_means()[1];
        let (l, rr) = (p.at(p.x[0], mean2), p.at(p.x[1], mean2));
        let inside = mean2 >= p.y[0] && mean2 <= p.y[1];
        let (l, rr) = (l.max(p.rect.0).min(p.rect.1), rr.max(p.rect.0).min(p.rect.1));
        plot::dashed_of(f, PAIR_FLAT, l, rr, 1.4, if inside { TRUTH.a(0.9) } else { Color::CLEAR });
        // and what it was in this sample, for each value of the first where there are at
        // least 10 windows with it
        let means = self.sample_pair_means(self.landing());
        let pts: Vec<(f64, f64)> = means.iter().enumerate().filter(|(_, m)| m.is_some()).map(|(i, _)| (i as f64, self.look.estimates.get(1 + i) as f64)).collect();
        let screen: Vec<Vec2> = pts.iter().map(|&(x, y)| p.at(x, y)).collect();
        plot::path_of(f, PAIR_MEANS, &screen, 1.6, ESTIMATE);
        for q in &screen {
            if plot::within(*q, p.rect, 0.5) {
                blob(f, *q, 3.0, ESTIMATE);
            }
        }
        let mut labels = vec![Label::new(rr + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, format!(r"the mean of the {second}, ${}$", num_short(mean2, 3)), TRUTH)
            .or(rr + Vec2::new(-4.0, 4.0), Align2::RIGHT_TOP)
            .key("flat")];
        // (the sample's line named where the first count is commonest, by its mean)
        let at = s.pair_means()[0].round();
        if let Some(&(x, y)) = pts.iter().find(|(x, _)| *x == at) {
            let q = p.at(x, y);
            labels.push(Label::new(q + Vec2::new(0.0, 10.0), Align2::CENTER_TOP, "in this sample", ESTIMATE).leader(q).key("sample"));
        }
        self.labels_moving |= self.side_labels.place(f, p.rect, lay.small, SIDE_LEADERS, labels);
    }

    /// For each value of the first count from 0 to the pair chart's reach, the mean of
    /// the second over the windows with it, where there are at least 10 (the window
    /// landing counted in part).
    fn sample_pair_means(&self, landing: f64) -> Vec<Option<f64>> {
        let reach = self.laws.pair[0].max(0) as usize;
        let landing = landing.max(0.0).min(self.sample.made as f64);
        let whole = landing.floor() as usize;
        let part = landing - whole as f64;
        let (a, b) = (&self.sample.a, &self.sample.b);
        let (mut n, mut sum) = (vec![0.0f64; reach + 1], vec![0.0f64; reach + 1]);
        for i in 0..whole {
            if let (Some(n), Some(sum)) = (n.get_mut(a[i] as usize), sum.get_mut(a[i] as usize)) {
                *n += 1.0;
                *sum += b[i] as f64;
            }
        }
        let enough: Vec<bool> = n.iter().map(|&c| c >= 10.0).collect();
        if whole < self.sample.made && part > 0.0 {
            let x = a[whole] as usize;
            if x <= reach {
                n[x] += part;
                sum[x] += part * b[whole] as f64;
            }
        }
        (0..=reach).map(|i| enough[i].then(|| sum[i] / n[i])).collect()
    }

    fn draw_gaps(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let gaps = &self.laws.gaps;
        if gaps.len() < 2 {
            return;
        }
        let x0 = gaps[0].0;
        let lo = gaps.iter().map(|g| g.1).fold(f64::INFINITY, f64::min).floor().max(-12.0);
        let p = Plot::new(lay.side, [x0, (MOST_SLICES as f64).log10()], [lo, 0.0]);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 30.0, 30.0, 10.0);
        f.text_px(lay.side_head, "binomial against Poisson: the largest gap", lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        self.gap_axes[0].log_x(f, &p, p.x, r"slices in a window, $n$", lay.small);
        self.gap_axes[1].log_y(f, &p, p.y, "gap", lay.small);
        p.path_even(f, GAP_CURVE, gaps.iter().copied(), 200, 2.0, OTHER);
        let n = 10f64.powf(self.look.side.get(2) as f64);
        let at_n = {
            let i = gaps.partition_point(|g| g.0 < n.log10()).clamp(1, gaps.len() - 1);
            let (a, b) = (gaps[i - 1], gaps[i]);
            let t = ((n.log10() - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
            a.1 + (b.1 - a.1) * t
        };
        let mark = p.at(n.log10(), at_n);
        let at = f.hud(mark);
        plot::dot_batch(f, 2).push(at, 9.0, ESTIMATE);
        let n_now = s.slices_used();
        let gap_now = self.laws.gap_now;
        let labels = vec![Label::new(mark + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$n = {}$: ${}$", num_count(n_now), num_sig(gap_now, 2)), ESTIMATE).or(mark + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP).key("n")];
        self.labels_moving |= self.side_labels.place(f, p.rect, lay.small, SIDE_LEADERS, labels);
    }

    /// The table of numbers: the law's against the sample's.
    fn draw_table(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.table;
        if max.x - min.x < 100.0 || max.y - min.y < 40.0 {
            return;
        }
        let s = self.setup;
        let landed = self.landed();
        let cyan = self.cyan();
        let cyan = Summary::of(&cyan[..landed.min(cyan.len())]);
        let mu = s.mean();
        let law = (mu, mu, Some(1.0), poisson(mu, 0));
        // (a sample's numbers: none before its first window, nor a variance before its second)
        let row = |sm: &Summary| if sm.n == 0 { (f64::NAN, f64::NAN, None, f64::NAN) } else { (sm.mean, sm.var, sm.ratio(), sm.none().unwrap_or(f64::NAN)) };
        let mut columns: Vec<(String, Color, Row)> = vec![("Poisson".to_string(), TRUTH, law)];
        if let Other::Binomial { .. } = self.laws.other {
            let (m, v) = self.laws.other.moments().unwrap_or((f64::NAN, f64::NAN));
            columns.push(("binomial".to_string(), OTHER, (m, v, Some(v / m), self.laws.other.pmf(0))));
        }
        let cyan_name = match s.story {
            st if st.broken() => "steady",
            Story::Merged => "totals",
            Story::Thinned => "kept",
            _ => "sample",
        };
        columns.push((cyan_name.to_string(), DATA, row(&cyan)));
        if let Some(o) = self.orange() {
            let o = Summary::of(&o[..landed.min(o.len())]);
            let name = match s.story {
                Story::Clustered => "clusters",
                Story::Spaced => "dead time",
                _ => "drifting",
            };
            columns.push((name.to_string(), OTHER, row(&o)));
        }
        if s.story == Story::Thinned {
            let d = Summary::of(&self.sample.b[..landed.min(self.sample.b.len())]);
            columns.push(("dropped".to_string(), OTHER, row(&d)));
        }
        let size = lay.small;
        let line = size + 6.0;
        let label_w = (max.x - min.x) * if columns.len() > 3 { 0.34 } else { 0.4 };
        let col_w = (max.x - min.x - label_w) / columns.len() as f32;
        hud_panel(f, min - Vec2::new(6.0, 4.0), Vec2::new(max.x + 4.0, min.y + line * 5.6 + 4.0));
        let col_x = |c: usize| min.x + label_w + col_w * (c as f32 + 1.0) - 4.0;
        for (c, (name, color, _)) in columns.iter().enumerate() {
            f.text_px(Vec2::new(col_x(c), min.y), name.as_str(), size, *color, Align2::RIGHT_TOP);
        }
        let names = ["mean", "variance", "variance / mean", "share with none"];
        for (r, name) in names.iter().enumerate() {
            let y = min.y + line * (r as f32 + 1.2);
            f.text_px(Vec2::new(min.x, y), *name, size, pal::DIM, Align2::LEFT_TOP);
            for (c, (_, color, v)) in columns.iter().enumerate() {
                let value = match r {
                    0 => Some(v.0),
                    1 => Some(v.1),
                    2 => v.2,
                    _ => Some(v.3),
                };
                let text = match value.filter(|x| x.is_finite()) {
                    Some(x) if r == 2 => format!("${}$", num(x, 2)),
                    Some(x) => format!("${}$", sig(x)),
                    None => "–".to_string(),
                };
                f.text_px(Vec2::new(col_x(c), y), text, size, *color, Align2::RIGHT_TOP);
            }
        }
        let note_y = min.y + line * 5.3;
        if let Some((lo, hi)) = ratio_band(landed).filter(|_| landed >= 30) {
            let text = format!("In about 95 % of samples of {} windows of a true Poisson stream, variance / mean falls between {} and {}.", num_count(landed), num(lo, 2), num(hi, 2));
            wrapped_px(f, Vec2::new(min.x, note_y), max.x - min.x, &text, size, pal::DIM.a(0.85));
        }
    }
}

impl Counting {
    /// The key and a few lines on what to look at, where there is room for them.
    fn draw_key(&self, f: &mut Frame, lay: &Layout) {
        let Some(at) = lay.key else { return };
        let s = self.setup;
        let width = lay.table.1.x - lay.table.0.x;
        let other = match s.story {
            Story::Slices => "orange: the binomial, exactly what the slices give",
            Story::Merged => "orange: the second stream",
            Story::Thinned => "orange: the dropped events",
            Story::Clustered => "orange: the stream in clusters; its law",
            Story::Spaced => "orange: the stream with a dead time; its law",
            Story::Drifting => "orange: the drifting stream; its law",
            Story::Scattered if s.bell => "orange: the bell",
            Story::Scattered => "",
        };
        let mut entries: Vec<(Color, &str)> = vec![(TRUTH, "green: the Poisson with the stream's mean"), (DATA, "cyan: a stream with all three conditions")];
        if !other.is_empty() {
            entries.push((OTHER, other));
        }
        entries.push((ESTIMATE, "yellow: worked out from the sample"));
        let note = match s.story {
            Story::Scattered => "Each cyan bar is the share of the windows with that count; the green bar behind it, the Poisson's chance of it. The mean and the variance of the counts come out close to one number, the mean: their ratio near 1 is what a Poisson count gives.",
            Story::Slices => r"Each window holds $n$ slices and each slice an event or none, independently: a binomial count, its variance $\mu(1 - \mu/n)$ a little below its mean $\mu$. As $n$ grows the binomial's marks settle on the Poisson's bars.",
            Story::Merged => "The windows' totals (cyan bars) against the Poisson with the two rates added. On the chart above: each window's two counts against each other, and the mean of the second for each value of the first.",
            Story::Thinned => r"The kept events' counts (cyan bars) against the Poisson with mean $q\mu$. On the chart above: kept against dropped, window by window. A flat line of means: knowing one count says nothing of the other.",
            Story::Clustered | Story::Spaced | Story::Drifting => "Side by side in each bar: the steady stream (cyan) and the broken one (orange), with the same mean. The variance over the mean tells them apart: near 1 for the steady stream, far from it for the broken one.",
        };
        let size = lay.small;
        let rows = entries.len() as f32 * (size + 6.0);
        let text_h = wrapped_px_height(f, width, note, size);
        hud_panel(f, at - Vec2::new(6.0, 6.0), at + Vec2::new(width + 4.0, rows + 10.0 + text_h + 4.0));
        let used = hud_key(f, at, &entries, size);
        wrapped_px(f, at + Vec2::new(0.0, used + 10.0), width, note, size, pal::DIM);
    }
}

/// A shorter title for a narrow screen.
fn short_title(s: Setup) -> String {
    match s.story {
        Story::Scattered => format!(r"Events at random, $\lambda = {}$, windows $t = {}$", num_short(s.rate, 3), num_short(s.length, 3)),
        Story::Slices => format!(r"$n = {}$ slices a window, chance ${}$ each", num_count(s.slices_used()), num_short(s.chance(), 3)),
        Story::Merged => format!(r"Two streams, ${}$ and ${}$ a unit of time", num_short(s.rate, 3), num_short(s.rate2, 3)),
        Story::Thinned => format!(r"$\lambda = {}$, each kept with chance ${}$", num_short(s.rate, 3), num_short(s.keep, 3)),
        Story::Clustered => "Clumps (orange) beside a steady stream (cyan)".to_string(),
        Story::Spaced => "A dead time (orange) beside a steady stream (cyan)".to_string(),
        Story::Drifting => "A drifting rate (orange) beside a steady one (cyan)".to_string(),
    }
}

impl Scene for Counting {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.busy() || self.look.moving || self.dragging || self.labels_moving
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("green dot under the bars: drag the mean    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"Events that come one at a time, at random, at a steady average rate, each unaware of the others: the number of them in a window of time is a Poisson count. Here such a stream runs along the timeline at the top, cut into windows, and each window's count drops into the chart below, against the bars of the Poisson distribution:",
        );
        ui::equation(ui, r"P(X = k) = e^{-\mu}\,\frac{\mu^k}{k!}, \quad k = 0, 1, 2, \ldots");
        ui::note(
            ui,
            r"with $\mu = \lambda t$ for a rate of $\lambda$ events a unit of time and windows of length $t$. One number sets it all: the mean count is $\mu$, and so is the variance. Their ratio, 1, is a test of the model: needed, though not enough.",
        );
        ui::note(
            ui,
            r"Why this formula and no other: if the counts in windows that do not overlap are independent, the rate is steady (the chances of a window's count depend on its length alone), two events never come at the same instant, and only finitely many come in any window, then the count must be Poisson. Each of the three broken streams drops one of these conditions.",
        );

        ui::section(ui, "Things to try");
        for (k, t) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, t.button, t.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The stream");
        let mut story = self.setup.story.index();
        let names: Vec<&str> = Story::ALL.iter().map(|s| s.button()).collect();
        if ui::choice(ui, &names, &mut story) {
            self.setup.story = Story::ALL[story.min(6)];
            self.sweep = None;
        }
        let s = &mut self.setup;
        let note = match s.story {
            Story::Scattered => r"Each gap between neighbouring events is an exponential wait with mean $1/\lambda$, independent of the others: the Poisson process.",
            Story::Slices => r"Each window cut into $n$ slices (at least $\mu$, so that the chance stays at most 1), each holding an event with chance $\mu/n$, independently: the count is binomial.",
            Story::Merged => r"Two independent Poisson streams of rates $\lambda_1$ and $\lambda_2$ drawn on one timeline.",
            Story::Thinned => r"One Poisson stream; each event is kept with chance $q$ by a coin of its own, else dropped.",
            Story::Clustered => r"Clumps arrive as a Poisson stream; each holds a random number of events at one instant, drawn from the logarithmic series $P(S = s) \propto \theta^s/s$, which makes the count exactly negative binomial. The clumps come less often than events would, so that the mean stays $\lambda t$.",
            Story::Spaced => r"After each event, a dead time in which none can come; then an exponential wait at the rate $\lambda/(1 - \lambda d)$, so that the mean stays $\lambda$ a unit of time. The stream starts as if it had always been running.",
            Story::Drifting => r"Events at the rate $\lambda(1 + a\sin(2\pi s/(40t)))$ at time $s$: up and down once every 40 windows, $\lambda$ on average over each such period (and over the 1000 windows, 25 periods).",
        };
        ui::note(ui, note);
        let mut rate = s.rate as f32;
        if ui::slider_log(ui, r"rate $\lambda$, events a unit of time", &mut rate, RATE[0] as f32..=RATE[1] as f32) {
            s.rate = rate as f64;
        }
        let mut length = s.length as f32;
        if ui::slider_log(ui, r"window length $t$", &mut length, LENGTH[0] as f32..=LENGTH[1] as f32) {
            s.length = length as f64;
        }
        ui::note(ui, r"The mean count in a window is $\mu = \lambda t$.");
        match s.story {
            Story::Slices => {
                ui::slider_int_log(ui, r"slices in a window $n$", &mut s.slices, 1..=MOST_SLICES);
            }
            Story::Merged => {
                let mut r2 = s.rate2 as f32;
                if ui::slider_log(ui, r"second rate $\lambda_2$", &mut r2, RATE[0] as f32..=RATE[1] as f32) {
                    s.rate2 = r2 as f64;
                }
            }
            Story::Thinned => {
                let mut q = s.keep as f32;
                if ui::slider(ui, r"chance kept $q$", &mut q, 0.0..=1.0) {
                    s.keep = q as f64;
                }
            }
            Story::Clustered => {
                let mut v = s.spread as f32;
                if ui::slider(ui, "variance / mean of the counts", &mut v, SPREAD[0] as f32..=SPREAD[1] as f32) {
                    s.spread = v as f64;
                }
                ui::note(ui, r"Set by the clumps' size: $\theta = 1 - \text{mean}/\text{variance}$. At 1 every clump is one event: the Poisson again.");
            }
            Story::Spaced => {
                let mut d = s.dead as f32;
                if ui::slider(ui, r"dead time $d$, as a share of the mean gap $1/\lambda$", &mut d, DEAD[0] as f32..=DEAD[1] as f32) {
                    s.dead = d as f64;
                }
            }
            Story::Drifting => {
                let mut a = s.swing as f32;
                if ui::slider(ui, r"swing of the rate $a$", &mut a, 0.0..=1.0) {
                    s.swing = a as f64;
                }
            }
            Story::Scattered => {}
        }
        ui::checkbox(ui, &mut s.bell, "the bell with the same mean and variance");
        ui.horizontal_wrapped(|ui| {
            if ui.button(ui::label_text(ui, "play again", 12.5, None, false)).clicked() {
                self.sweep = None;
                self.film.restart();
            }
            if ui.button(ui::label_text(ui, "new sample", 12.5, None, false)).clicked() {
                self.setup.seed = self.setup.seed.wrapping_add(1);
            }
        });
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, r"green: the Poisson distribution with the stream's mean $\mu$: its bars, the bar for none lit; the dashed line is its mean, the bracket one standard deviation $\sqrt\mu$ either side; the dot under the bars can be dragged"),
                (DATA, "cyan: a stream that keeps all three conditions, and the share of its windows with each count (the narrower bars)"),
                (OTHER, "orange: the second stream (merged, dropped, or broken) and its windows' counts; the law the counts really follow, where it is not the Poisson (marks); the bell"),
                (ESTIMATE, "yellow: worked out from the sample: its mean count; on the pair chart, the mean of the second count for each value of the first"),
                (pal::WHITE, "white line: now, as the stream runs"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Poisson distribution:", r"the counts $0, 1, 2, \ldots$ with chances $e^{-\mu}\mu^k/k!$; one number, $\mu$, is its mean and its variance.");
        ui::term(ui, r"Rate $\lambda$:", "how many events come in a unit of time on average.");
        ui::term(ui, "Window:", r"a stretch of time of length $t$ in which the events are counted.");
        ui::term(ui, "Independent:", "what happens in one window says nothing about another that does not overlap it.");
        ui::term(ui, "Variance / mean:", "the index of dispersion: 1 for a Poisson count, above 1 when the counts spread more (over-dispersed), below when they crowd round the mean.");
        ui::term(ui, "Merging:", "putting two streams on one timeline; for independent Poisson streams the rates add.");
        ui::term(ui, "Thinning:", r"keeping each event with chance $q$, independently: what is kept is a Poisson stream of rate $q\lambda$.");
        ui::term(ui, "Binomial:", r"the count of successes in $n$ independent tries, each with the same chance.");
        ui::term(ui, "Negative binomial:", r"the count of failures before the $r$-th success of tries with chance $p$ ($r$ need not be whole); its variance is $1/p$ times its mean. Here, the law of the clustered stream's counts.");
        ui::term(ui, "Dead time:", "a stretch after each event in which no other can come, as in a counter that must recover.");
        ui::term(ui, "Lean:", r"the skewness: for the Poisson $1/\sqrt\mu$, fading as the mean grows.");
        ui::term(ui, "Gamma prior:", r"a belief about $\lambda$ before the counts, from the gamma family (shape and rate); after counts adding up to $S$ in a time $T$ watched, the belief is again a gamma, its shape $S$ more and its rate $T$ more.");
        ui::term(ui, "Exponential wait:", r"a wait with chance $e^{-\lambda s}$ of lasting longer than $s$: each gap between the events of a Poisson stream.");
        ui::term(ui, "Largest gap:", r"over every $k$, the greatest difference between two laws' chances of a count of $k$ or less (their cumulative curves).");

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("bernoulli", "the binomial: a fixed number of tries"),
                ("exponential", "the gaps between the events"),
                ("geometric", "the negative binomial: counts that spread more"),
                ("gamma", r"the wait for the $k$-th event; a belief about a rate"),
                ("chisquare", "counts in a table, tested"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let shape = [self.look.shape.get(0), self.look.shape.get(1)];
        let rows = if shape[0] > 0.0 { shape[0] } else { self.setup.story.rows() as f32 };
        let lay = Layout::of(f.view_size(), f.top_inset, rows, shape[1]);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        self.dragging = false;
        if !tiny {
            if !lay.compact && self.buttons(f, &lay) {
                self.refresh();
            }
            self.drag(f, &lay);
        }
        self.refresh();
        self.advance(f.dt);
        let snap = self.canvas != Some(lay.view) && !tiny;
        if snap {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        self.labels_moving = false;
        if !lay.compact {
            self.draw_strip(f, &lay);
            self.draw_side(f, &lay);
            self.draw_table(f, &lay);
            self.draw_key(f, &lay);
        }
        self.draw_chart(f, &lay);
    }
}

impl Counting {
    /// The read-outs.
    fn numbers(&self, ui: &mut egui::Ui) {
        let s = self.setup;
        let mu = s.mean();
        ui::readout_colored(ui, r"the Poisson's mean and variance $\mu$", sig(mu), TRUTH);
        let mode = if mu >= 1.0 && (mu - mu.round()).abs() < 1e-9 { format!("{} and {}", mu.round() - 1.0, mu.round()) } else { format!("{}", mu.floor()) };
        ui::readout(ui, "  the most likely count", mode);
        ui::readout(ui, r"  lean $1/\sqrt\mu$", if mu > 0.0 { num(1.0 / mu.sqrt(), 3) } else { "none".to_string() });
        ui::readout(ui, r"  chance of none, $e^{-\mu}$", format!("${}$", sig(poisson(mu, 0))));
        let landed = self.landed();
        let cyan = self.cyan();
        let sm = Summary::of(&cyan[..landed.min(cyan.len())]);
        ui::readout(ui, "windows counted", count(landed));
        if landed > 0 {
            ui::readout_colored(ui, "  mean count", sig(sm.mean), ESTIMATE);
            ui::readout(ui, "  variance", sig(sm.var));
            ui::readout(ui, "  variance / mean", sm.ratio().map_or("–".to_string(), |r| num(r, 3)));
            ui::readout(ui, "  windows with none", format!("{} (the law: {})", count(sm.zeros), num(poisson(mu, 0) * landed as f64, 1)));
            if !s.story.paired() && s.length > 0.0 {
                let se = (sm.mean / landed as f64).sqrt() / s.length;
                ui::readout(ui, r"  estimate of $\lambda$: mean count / $t$", format!(r"${} \pm {}$", sig(sm.mean / s.length), sig(2.0 * se)));
            }
        }
        if landed > 0 && !s.story.paired() {
            // a gamma prior of shape 1 and rate 1 on λ; the counts add their total to
            // the shape and the time watched to the rate
            let total: f64 = cyan[..landed].iter().map(|&c| c as f64).sum();
            let post = Dist::Gamma { shape: 1.0 + total, rate: 1.0 + landed as f64 * s.length };
            let (lo, hi) = (Law::quantile(&post, 0.025), Law::quantile(&post, 0.975));
            ui::readout(ui, r"  after a gamma prior on $\lambda$ (shape 1, rate 1)", format!("{} ({} to {})", sig((1.0 + total) / (1.0 + landed as f64 * s.length)), sig(lo), sig(hi)));
        }
        if s.story == Story::Scattered && self.sample.gaps.n > 0 {
            let g = self.sample.gaps;
            ui::readout(ui, r"gaps between events: mean (and $1/\lambda$)", format!("{} ({})", sig(g.sum / g.n as f64), sig(1.0 / s.rate)));
            ui::readout(ui, r"  longer than $1/\lambda$ (and $e^{-1}$)", format!("{} ({})", num(g.long as f64 / g.n as f64, 3), num((-1.0f64).exp(), 3)));
        }
        if s.story == Story::Slices {
            ui::readout(ui, r"largest gap, binomial against Poisson", format!("${}$", num_sig(self.laws.gap_now, 2)));
        }
        if s.bell && mu > 0.0 {
            let (plain, corrected) = self.laws.bell;
            ui::readout(ui, "largest gap, bell against Poisson", sig(plain));
            ui::readout(ui, r"  against the bell's area up to $k + \frac12$", sig(corrected));
        }
        if s.story.paired() && landed > 2 {
            let (a, b) = (&self.sample.a[..landed], &self.sample.b[..landed]);
            if let Some(r) = correlation(a, b) {
                ui::readout_colored(ui, "correlation of the two counts", num(r, 3), ESTIMATE);
            }
            // given the total, the first count is binomial: its mean is the total times
            // the first's share
            let pm = s.pair_means();
            let total = (pm[0] + pm[1]).round().max(1.0) as u32;
            let (n, mean) = given_total(a, b, total);
            if n > 0 && pm[0] + pm[1] > 0.0 {
                let share = pm[0] / (pm[0] + pm[1]);
                ui::readout(ui, &format!("  windows with {total} in all: the first count's mean"), format!("{} (binomial: {}), {} windows", sig(mean), sig(total as f64 * share), count(n)));
            }
        }
        if let Some(o) = self.orange() {
            let so = Summary::of(&o[..landed.min(o.len())]);
            if landed > 1 {
                ui::readout_colored(ui, "broken stream: variance / mean", so.ratio().map_or("–".to_string(), |r| num(r, 3)), OTHER);
                ui::readout_colored(ui, "  windows with none", count(so.zeros), OTHER);
                let next = |c: &[u32]| neighbours(c).map_or("–".to_string(), |r| num(r, 3));
                ui::readout(ui, "neighbouring windows' counts: correlation", format!("{} (steady: {})", next(&o[..landed.min(o.len())]), next(&self.sample.b[..landed.min(self.sample.b.len())])));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The scene as experiment k's button sets it up, with its film (or its ladder) run
    /// to the end at once.
    fn run(k: usize) -> Counting {
        let mut s = Counting::create();
        s.set_up(k);
        let mut steps = 0;
        while s.sweep.is_some() {
            s.advance(0.1);
            steps += 1;
            assert!(steps < 1000, "the ladder never ends");
        }
        s.sample.make(WINDOWS);
        s.film.seek(WINDOWS as f64);
        s.film.pause();
        s
    }

    /// Experiment k's caption says this.
    fn says(k: usize, what: &str) {
        assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
    }

    /// The first counts, the second counts, and the pairs of neighbours (this window's
    /// first count and the next one's).
    type Many = (Vec<u32>, Vec<u32>, (Vec<u32>, Vec<u32>));

    /// The counts of many runs of a setup, one seed after another: the first count of
    /// each window and the second, and each run's pairs of neighbouring windows' first
    /// counts.
    fn many(s: Setup, seeds: u64) -> Many {
        let (mut a, mut b, mut now, mut next) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for seed in 1..=seeds {
            let mut sample = Sample::new(&Setup { seed, ..s });
            sample.make(WINDOWS);
            a.extend(&sample.a);
            b.extend(&sample.b);
            now.extend(&sample.a[..WINDOWS - 1]);
            next.extend(&sample.a[1..]);
        }
        (a, b, (now, next))
    }

    /// One number is the mean and the variance; the lean is 1/√μ, the chance of none
    /// e^(−μ); a whole mean makes two equal tallest bars.
    #[test]
    fn one_number_is_the_mean_and_the_variance() {
        for mu in [0.05, 0.7, 1.0, 4.0, 6.0, 12.5, 50.0, 200.0] {
            let d = Dist::Poisson { mean: mu };
            let total = laws::sum_count(&d, |_| 1.0);
            let mean = laws::sum_count(&d, |k| k);
            let var = laws::sum_count(&d, |k| (k - mu).powi(2));
            let third = laws::sum_count(&d, |k| (k - mu).powi(3));
            assert!(close(total, 1.0, 1e-12) && close(mean, mu, 1e-10 * mu.max(1.0)) && close(var, mu, 1e-10 * mu.max(1.0)), "{mu}: {total} {mean} {var}");
            assert!(close(third / var.powf(1.5), 1.0 / mu.sqrt(), 1e-8), "{mu}");
            assert!(close(poisson(mu, 0), (-mu).exp(), 1e-15 * (-mu).exp().max(1e-300)));
            // the formula itself, term by term
            for k in 0..20i32 {
                let f = (-mu).exp() * mu.powi(k) / (1..=k).map(|j| j as f64).product::<f64>();
                assert!(close(poisson(mu, k as i64), f, 1e-12 * f), "{mu} {k}");
            }
        }
        // a whole mean: two equal bars, at μ − 1 and μ, the tallest
        for mu in [1.0, 3.0, 4.0, 6.0, 40.0] {
            let m = mu as i64;
            assert!(close(poisson(mu, m - 1), poisson(mu, m), 1e-14 * poisson(mu, m)));
            assert!((0..3 * m + 10).all(|k| poisson(mu, k) <= poisson(mu, m) * (1.0 + 1e-12)));
        }
        // otherwise one tallest, the whole number below the mean
        assert!(poisson(4.5, 4) > poisson(4.5, 3) && poisson(4.5, 4) > poisson(4.5, 5));
        // a mean of 0 is no count at all
        assert!(poisson(0.0, 0) == 1.0 && poisson(0.0, 1) == 0.0 && poisson(f64::NAN, 0) == 0.0);
    }

    /// The slices: the binomial's largest gap to the Poisson is the library's, and falls
    /// like 1/n; the ladder starts at the slices that are each certain; the variance is
    /// 4(1 − 4/n); a sample of slices never holds more events than slices.
    #[test]
    fn the_slices_settle_on_the_poisson() {
        for n in [5usize, 10, 20, 100, 1000] {
            let mine = binomial_gap(n, 4.0);
            let lib = laws::largest_cdf_gap(&Dist::Binomial { n: n as u32, p: 4.0 / n as f64 }, &Dist::Poisson { mean: 4.0 }).0;
            assert!(close(mine, lib, 1e-12), "{n}: {mine} {lib}");
        }
        let g = |n: usize| binomial_gap(n, 4.0);
        assert!(g(100) / g(1000) > 9.9 && g(100) / g(1000) < 10.4 && g(10) / g(100) > 10.0 && g(10) / g(100) < 12.5);
        assert_eq!(ladder(4.0), vec![4, 5, 10, 20, 50, 100, 200, 500, 1000]);
        assert_eq!(ladder(0.3), vec![1, 5, 10, 20, 50, 100, 200, 500, 1000]);
        let certain = Other::Binomial { n: 4, p: 1.0 };
        assert!(certain.pmf(4) == 1.0 && certain.pmf(3) == 0.0 && certain.moments() == Some((4.0, 0.0)));
        for n in [5u32, 10, 1000] {
            let (m, v) = Other::Binomial { n, p: 4.0 / n as f64 }.moments().unwrap();
            assert!(close(m, 4.0, 1e-12) && close(v, 4.0 * (1.0 - 4.0 / n as f64), 1e-12));
        }
        for n in [4usize, 5, 7, 1000] {
            let mut sample = Sample::new(&Setup { story: Story::Slices, slices: n, ..Setup::base() });
            sample.make(WINDOWS);
            assert!(sample.a.iter().all(|&c| c as usize <= n));
            if n == 4 {
                assert!(sample.a.iter().all(|&c| c == 4));
            }
        }
        // fewer slices than the mean are not allowed: the chance would pass 1
        let s = Setup { story: Story::Slices, slices: 2, rate: 6.5, ..Setup::base() };
        assert!(s.slices_used() == 7 && s.chance() <= 1.0);
    }

    /// Clumps of logarithmic-series size, arriving as a Poisson stream, make a negative
    /// binomial count: the compound Poisson's chances (Panjer's recursion) are the
    /// library's negative binomial's, and its variance over its mean is the setting.
    #[test]
    fn clumps_make_the_negative_binomial() {
        for (mu, spread) in [(4.0, 2.0), (1.5, 3.0), (10.0, 1.2), (4.0, 5.0)] {
            let s = Setup { story: Story::Clustered, rate: mu, length: 1.0, spread, ..Setup::base() };
            let theta = s.theta();
            let clumps = mu / clump_mean(theta);
            let size = |j: usize| -theta.powi(j as i32) / (j as f64 * (-theta).ln_1p());
            let mut p = vec![(-clumps).exp()];
            for k in 1..60usize {
                let v = clumps / k as f64 * (1..=k).map(|j| j as f64 * size(j) * p[k - j]).sum::<f64>();
                p.push(v);
            }
            let Other::NegBin(nb) = s.other_law() else { panic!("no negative binomial for {spread}") };
            for (k, pk) in p.iter().enumerate() {
                assert!(close(*pk, Law::density(&nb, k as f64), 1e-12), "{mu} {spread} {k}");
            }
            let (m, v) = s.other_law().moments().unwrap();
            assert!(close(m, mu, 1e-9) && close(v / m, spread, 1e-9));
        }
        // the clump sizes drawn have the series' mean (sd 0.90 at θ = 1/2: four errors)
        let mut rng = Rng::new(3);
        let n = 200_000;
        let mean = (0..n).map(|_| log_series(0.5, &mut rng) as f64).sum::<f64>() / n as f64;
        assert!((mean - clump_mean(0.5)).abs() < 4.0 * 0.9 / (n as f64).sqrt(), "{mean}");
        // at a variance equal to the mean every clump is one event: the Poisson again
        assert_eq!(Setup { story: Story::Clustered, spread: 1.0, ..Setup::base() }.other_law(), Other::None);
        assert_eq!(log_series(0.0, &mut rng), 1);
    }

    /// Every stream has the mean it should, and the variance over the mean that its law
    /// says: near 1 for the streams that keep the three conditions, 2 for the clusters,
    /// the mixture's for the drifting rate, far below 1 for the dead time.
    #[test]
    fn every_stream_counts_what_it_should() {
        let base = Setup::base();
        for story in Story::ALL {
            let s = Setup { story, ..base };
            let (a, b, _) = many(s, 8);
            let first = Summary::of(&a);
            let want = if story == Story::Thinned { s.keep * s.mu() } else { s.mu() };
            let se = (first.var / first.n as f64).sqrt();
            assert!((first.mean - want).abs() < 4.0 * se, "{story:?}: mean {} against {want}", first.mean);
            let ratio = first.ratio().unwrap();
            let (lo, hi) = match story {
                Story::Slices => (0.95, 1.04),
                Story::Clustered => (1.85, 2.15),
                Story::Spaced => (0.22, 0.34),
                Story::Drifting => {
                    let (m, v) = s.other_law().moments().unwrap();
                    (v / m - 0.2, v / m + 0.2)
                }
                _ => (0.95, 1.05),
            };
            assert!(ratio > lo && ratio < hi, "{story:?}: ratio {ratio}");
            // the second count: the second stream, the dropped events, or the steady one
            if story != Story::Scattered && story != Story::Slices {
                let second = Summary::of(&b);
                let want = match story {
                    Story::Merged => s.rate2 * s.length,
                    Story::Thinned => (1.0 - s.keep) * s.mu(),
                    _ => s.mu(),
                };
                assert!((second.mean - want).abs() < 4.0 * (second.var / second.n as f64).sqrt(), "{story:?}: second mean {}", second.mean);
                let r = second.ratio().unwrap();
                assert!(r > 0.95 && r < 1.05, "{story:?}: second ratio {r}");
            }
        }
    }

    /// Merged and thinned: the two counts are independent (their correlation within
    /// chance of 0 over many windows), and given the total the first is binomial: its
    /// mean is the total times its share. A fixed total ties them instead.
    #[test]
    fn two_streams_or_two_shares_are_independent() {
        let base = Setup::base();
        for (s, share) in [(Setup { story: Story::Merged, rate: 1.5, rate2: 2.5, ..base }, 1.5 / 4.0), (Setup { story: Story::Thinned, rate: 6.0, keep: 0.3, ..base }, 0.3)] {
            let (a, b, _) = many(s, 10);
            let r = correlation(&a, &b).unwrap();
            assert!(r.abs() < 3.0 / (a.len() as f64).sqrt(), "{:?}: {r}", s.story);
            for total in [2u32, 4, 6] {
                let (n, mean) = given_total(&a, &b, total);
                let se = (total as f64 * share * (1.0 - share) / n as f64).sqrt();
                assert!(n > 200 && (mean - total as f64 * share).abs() < 4.0 * se, "{:?} total {total}: {n} windows, mean {mean}", s.story);
            }
        }
        // the band the thinning's caption gives: chance alone puts the correlation of
        // 1000 windows inside ±1.96/√999 about 95 times in 100
        let chance = 1.96 / ((WINDOWS - 1) as f64).sqrt();
        let reps = 400;
        let inside = (0..reps)
            .filter(|&seed| {
                let mut sample = Sample::new(&Setup { story: Story::Thinned, rate: 6.0, keep: 0.5, seed: 500 + seed as u64, ..base });
                sample.make(WINDOWS);
                correlation(&sample.a, &sample.b).is_some_and(|r| r.abs() < chance)
            })
            .count() as f64
            / reps as f64;
        assert!((inside - 0.95).abs() < 3.0 * (0.95f64 * 0.05 / reps as f64).sqrt(), "{inside}");
        let kept: Vec<u32> = (0..100).map(|i| (i % 7) as u32).collect();
        let dropped: Vec<u32> = kept.iter().map(|k| 6 - k).collect();
        assert!(close(correlation(&kept, &dropped).unwrap(), -1.0, 1e-12));
    }

    /// The dead time holds the next event back: no two events closer than it, counts in
    /// neighbouring windows negatively correlated over many windows (a steady stream's
    /// not), and a stream started as if it had always run has the mean rate from its
    /// first window on.
    #[test]
    fn a_dead_time_holds_the_next_event_back() {
        let s = Setup { story: Story::Spaced, ..Setup::base() };
        let mut stream = Stream::new(Kind::Dead { dead: s.dead_time(), nu: s.rate / (1.0 - s.dead) }, 7);
        let mut events = Vec::new();
        for w in 0..2000 {
            stream.window(w, 1.0, &mut events);
        }
        assert!(events.windows(2).all(|e| e[1].0 - e[0].0 >= s.dead_time() - 1e-12));
        let (_, steady, (now, next)) = many(s, 10);
        let r = correlation(&now, &next).unwrap();
        assert!(r < -0.025, "{r}");
        let steady_now: Vec<u32> = steady.chunks(WINDOWS).flat_map(|c| c[..WINDOWS - 1].to_vec()).collect();
        let steady_next: Vec<u32> = steady.chunks(WINDOWS).flat_map(|c| c[1..].to_vec()).collect();
        assert!(correlation(&steady_now, &steady_next).unwrap().abs() < 0.035);
        // the first window, over many seeds
        let firsts: Vec<u32> = (0..3000u64)
            .map(|seed| {
                let mut sample = Sample::new(&Setup { seed, ..s });
                sample.make(1);
                sample.a[0]
            })
            .collect();
        let f = Summary::of(&firsts);
        assert!((f.mean - 4.0).abs() < 4.0 * (f.var / f.n as f64).sqrt(), "{}", f.mean);
        // and a dead time of 0 is a steady stream
        let poisson_like = Setup { story: Story::Spaced, dead: 0.0, ..Setup::base() };
        let (a, _, _) = many(poisson_like, 4);
        let ratio = Summary::of(&a).ratio().unwrap();
        assert!(ratio > 0.94 && ratio < 1.06, "{ratio}");
    }

    /// The dead time's law: its chances add up to 1, its mean is λt, its variance below
    /// the mean at every window length (at most one event in a window shorter than the
    /// dead time), with no dead time it is the Poisson, and it is what the stream gives:
    /// the share of empty windows and the variance over the mean of many runs.
    #[test]
    fn the_dead_time_law_is_what_the_stream_gives() {
        for (rate, length, share) in [(4.0, 1.0, 0.5), (4.0, 0.01, 0.5), (4.0, 0.25, 0.9), (0.3, 4.0, 0.2), (50.0, 2.0, 0.75), (10.0, 0.5, 1e-3)] {
            let law = Other::Dead { rate, length, share };
            let (lo, hi) = law.range().unwrap();
            let total: f64 = (0..=hi + 60).map(|k| law.pmf(k)).sum();
            let (m, v) = law.moments().unwrap();
            assert!(close(total, 1.0, 1e-9) && close(m, rate * length, 1e-8 * m.max(1.0)) && v < m, "{rate} {length} {share}: {total} {m} {v}");
            // (the range shown holds all but a few in ten thousand)
            assert!(lo <= hi && (lo..=hi).map(|k| law.pmf(k)).sum::<f64>() > 0.9995);
            if length < share / rate {
                assert!(law.pmf(2) == 0.0 && close(v / m, 1.0 - m, 1e-9));
            }
        }
        for k in 0..20 {
            let near = Other::Dead { rate: 4.0, length: 1.0, share: 1e-9 }.pmf(k);
            assert!(close(near, poisson(4.0, k), 1e-7), "{k}");
        }
        let s = Setup { story: Story::Spaced, ..Setup::base() };
        let law = s.other_law();
        let (a, _, _) = many(s, 8);
        let sm = Summary::of(&a);
        let (m, v) = law.moments().unwrap();
        assert!((sm.ratio().unwrap() - v / m).abs() < 0.03, "{:?} {}", sm.ratio(), v / m);
        for k in 2..7 {
            let share = a.iter().filter(|&&c| c as i64 == k).count() as f64 / a.len() as f64;
            let want = law.pmf(k);
            assert!((share - want).abs() < 4.0 * (want * (1.0 - want) / a.len() as f64).sqrt(), "{k}: {share} {want}");
        }
    }

    /// The drifting rate averages to λ: its windows' means over a period add up to
    /// PERIOD λt, the run holds a whole number of periods, and the windows' counts follow
    /// the mixture of Poissons.
    #[test]
    fn a_drifting_rate_averages_to_lambda() {
        for (rate, length, swing) in [(4.0, 1.0, 0.75), (2.0, 0.5, 1.0), (10.0, 2.0, 0.0)] {
            let s = Setup { story: Story::Drifting, rate, length, swing, ..Setup::base() };
            let means = s.drift_means();
            assert!(close(means.iter().sum::<f64>(), PERIOD * rate * length, 1e-9));
            assert!(means.iter().all(|m| *m >= -1e-12));
        }
        assert_eq!(WINDOWS % PERIOD as usize, 0);
        let s = Setup { story: Story::Drifting, ..Setup::base() };
        let (a, _, _) = many(s, 6);
        let other = s.other_law();
        // the share of empty windows is the mixture's, within four errors
        let empty = a.iter().filter(|&&c| c == 0).count() as f64 / a.len() as f64;
        let want = other.pmf(0);
        assert!((empty - want).abs() < 4.0 * (want * (1.0 - want) / a.len() as f64).sqrt(), "{empty} {want}");
    }

    /// A longer window counts the same events: a window of length 4 holds the counts of
    /// four windows of length 1.
    #[test]
    fn a_longer_window_adds_shorter_ones() {
        let one = Setup { rate: 1.5, length: 1.0, ..Setup::base() };
        let mut short = Sample::new(&one);
        short.make(WINDOWS);
        let mut long = Sample::new(&Setup { length: 4.0, ..one });
        long.make(WINDOWS / 4);
        for w in 0..WINDOWS / 4 {
            assert_eq!(long.a[w], short.a[4 * w..4 * w + 4].iter().sum::<u32>(), "window {w}");
        }
    }

    /// The gaps between events of the steady stream: their mean is 1/λ, and the share
    /// longer than that is e^(−1).
    #[test]
    fn the_gaps_are_exponential() {
        let mut sample = Sample::new(&Setup::base());
        sample.make(WINDOWS);
        let g = sample.gaps;
        assert!(g.n > 3500);
        let n = g.n as f64;
        assert!((g.sum / n - 0.25).abs() < 4.0 * 0.25 / n.sqrt(), "{}", g.sum / n);
        let share = g.long as f64 / n;
        let e = (-1.0f64).exp();
        assert!((share - e).abs() < 4.0 * (e * (1.0 - e) / n).sqrt(), "{share}");
    }

    /// The band of the variance over the mean: samples of 1000 windows of a true
    /// Poisson stream fall inside it about 95 times in 100.
    #[test]
    fn the_ratio_band_holds_about_95_in_100() {
        let (lo, hi) = ratio_band(WINDOWS).unwrap();
        assert!(close(lo, 0.914, 0.001) && close(hi, 1.090, 0.001), "{lo} {hi}");
        let reps = 1000;
        let inside = (0..reps)
            .filter(|&seed| {
                let mut sample = Sample::new(&Setup { seed: 100 + seed as u64, ..Setup::base() });
                sample.make(WINDOWS);
                Summary::of(&sample.a).ratio().is_some_and(|r| r >= lo && r <= hi)
            })
            .count() as f64
            / reps as f64;
        assert!((inside - 0.95).abs() < 3.0 * (0.95 * 0.05 / reps as f64).sqrt(), "{inside}");
        assert!(ratio_band(1).is_none());
    }

    /// The numbers each caption says, from the scene as its button sets it up.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        let two = |v: f64| num_sig(v, 2);
        // the slices: the ladder's end, and the gaps at the rungs named
        let s0 = run(0);
        assert_eq!((s0.setup.story, s0.setup.slices_used()), (Story::Slices, 1000));
        let at = |n: usize| two(binomial_gap(n, 4.0));
        says(0, &format!("{} at $n = 5$, {} at 10, {} at 100 and {} at 1000", at(5), at(10), at(100), num(binomial_gap(1000, 4.0), 5)));
        let mut first = Counting::create();
        first.set_up(0);
        assert_eq!(first.setup.slices_used(), 4);
        assert!(first.sample.a.iter().all(|&c| c == 4), "always exactly 4");
        // a longer window: the lean, the empty windows
        let s1 = run(1);
        assert!(close(s1.setup.mean(), 6.0, 1e-12));
        says(1, &format!("from {} to {}", num(1.0 / 1.5f64.sqrt(), 2), num(1.0 / 6f64.sqrt(), 2)));
        says(1, &format!("from {} % of them to {} %", num(100.0 * (-1.5f64).exp(), 0), num(100.0 * (-6.0f64).exp(), 2)));
        let zeros = Summary::of(&s1.cyan()).zeros;
        says(1, &format!("{zeros} of these 1000 windows"));
        // merged: the totals, the correlation, the split given 4 in all
        let s2 = run(2);
        let totals = Summary::of(&s2.cyan());
        says(2, &format!("mean {} and variance {}", sig(totals.mean), sig(totals.var)));
        let r = correlation(&s2.sample.a, &s2.sample.b).unwrap();
        says(2, &format!("correlation {}", num(r, 3)));
        let (n4, mean4) = given_total(&s2.sample.a, &s2.sample.b, 4);
        says(2, &format!("in the {n4} windows with 4 events in all, the cyan stream had {} of them", sig(mean4)));
        // thinned: both counts, the correlation within chance
        let s3 = run(3);
        let (kept, dropped) = (Summary::of(&s3.sample.a), Summary::of(&s3.sample.b));
        says(3, &format!("mean {} and variance {}", sig(kept.mean), sig(kept.var)));
        says(3, &format!("({} and {})", sig(dropped.mean), sig(dropped.var)));
        let r = correlation(&s3.sample.a, &s3.sample.b).unwrap();
        let chance = 1.96 / ((WINDOWS - 1) as f64).sqrt();
        assert!(r.abs() < chance);
        says(3, &format!("correlation here is {}, well inside $\\pm {}$", num(r, 3), num(chance, 2)));
        // clusters: the broken stream's numbers and the steady one's ratio
        let s4 = run(4);
        let broken = Summary::of(s4.orange().unwrap());
        let steady = Summary::of(&s4.cyan());
        says(4, &format!("variance is {}, twice their mean, {}", sig(broken.var), sig(broken.mean)));
        says(4, &format!("the ratio is {}; the steady stream's beside them, {}", num(broken.ratio().unwrap(), 2), num(steady.ratio().unwrap(), 2)));
        says(4, &format!("{} windows are empty where $e^{{-4}}$ predicts {}", broken.zeros, num(1000.0 * (-4.0f64).exp(), 0)));
        says(4, &format!("which predicts {}", num_short(1000.0 * s4.laws.other.pmf(0), 3)));
        // the dead time: half the mean gap, twice the rate after it, the numbers
        let s5 = run(5);
        assert!(close(s5.setup.dead_time(), 0.125, 1e-12) && close(s5.setup.rate / (1.0 - s5.setup.dead), 2.0 * s5.setup.rate, 1e-12));
        let broken = Summary::of(s5.orange().unwrap());
        let steady = Summary::of(&s5.cyan());
        says(5, &format!("variance is {} and the mean {}", sig(broken.var), sig(broken.mean)));
        says(5, &format!("the ratio is {}; the steady stream's, {}", num(broken.ratio().unwrap(), 2), num(steady.ratio().unwrap(), 2)));
        assert_eq!(broken.zeros, 0);
        says(5, &format!("own law (pale orange marks) {}", num(1000.0 * s5.laws.other.pmf(0), 2)));
        // the bell: the lean, the two gaps at 50 and at 4, nearly in proportion to 1/√μ
        let s6 = run(6);
        assert!(s6.setup.bell && close(s6.setup.mean(), 50.0, 1e-12));
        says(6, &format!("$1/\\sqrt{{50}} = {}$", num(1.0 / 50f64.sqrt(), 2)));
        let (plain, corrected) = bell_gaps(50.0);
        let (plain4, corrected4) = bell_gaps(4.0);
        says(6, &format!("cumulative curves is {}", two(plain)));
        says(6, &format!("the gap is {}", two(corrected)));
        says(6, &format!("the two gaps are {} and {}", two(plain4), two(corrected4)));
        for (a, b) in [(plain, plain4), (corrected, corrected4)] {
            let scaled = (a * 50f64.sqrt()) / (b * 4f64.sqrt());
            assert!(scaled > 0.95 && scaled < 1.1, "{scaled}");
        }
        // (most of it the half bar: half the jump at the mean)
        assert!(0.5 * poisson(50.0, 50) > 0.5 * plain);
    }

    /// The scene opens on a steady stream of 4 a unit of time in windows of length 1,
    /// playing.
    #[test]
    fn the_scene_opens_on_a_steady_stream() {
        let s = Counting::create();
        assert_eq!(s.setup, Setup::base());
        assert!(s.film.playing && s.sweep.is_none() && s.sample.made == 0);
        assert_eq!(s.setup.story, Story::Scattered);
    }

    /// Edges: every setting at its ends, at once: the laws, the samples, the glides and
    /// the read-outs stay finite, and every run ends.
    #[test]
    fn degenerate_settings_are_told_honestly() {
        let base = Setup::base();
        let mut cases = Vec::new();
        for story in Story::ALL {
            for (rate, length) in [(RATE[0], LENGTH[0]), (RATE[1], LENGTH[1]), (RATE[0], LENGTH[1]), (RATE[1], LENGTH[0])] {
                for (slices, rate2, keep, spread, dead, swing) in [(1, RATE[0], 0.0, SPREAD[0], DEAD[0], 0.0), (MOST_SLICES, RATE[1], 1.0, SPREAD[1], DEAD[1], 1.0)] {
                    cases.push(Setup { story, rate, length, slices, rate2, keep, spread, dead, swing, bell: true, ..base });
                }
            }
        }
        cases.push(Setup { rate: f64::NAN, length: -1.0, slices: 0, rate2: f64::INFINITY, keep: 2.0, spread: 0.0, dead: 1.0, swing: -3.0, ..base });
        for c in cases {
            let mut scene = Counting::create();
            scene.setup = c;
            scene.refresh();
            let s = scene.setup;
            assert!(s.rate.is_finite() && s.length > 0.0 && s.slices >= 1 && s.keep >= 0.0 && s.keep <= 1.0 && s.dead < 1.0, "{s:?}");
            scene.sample.make(WINDOWS);
            scene.film.seek(WINDOWS as f64);
            scene.follow(0.016, true);
            for g in [&scene.look.frame, &scene.look.side, &scene.look.shape] {
                assert!(g.shown.iter().all(|v| v.is_finite()), "{s:?}: {:?}", g.shown);
            }
            for b in [&scene.look.law, &scene.look.other, &scene.look.cyan, &scene.look.orange] {
                assert!(b.heights().iter().all(|v| v.is_finite()), "{s:?}");
            }
            let fr = &scene.look.frame;
            assert!(fr.get(X_HI) > fr.get(X_LO) && fr.get(Y_TOP) > 0.0, "{s:?}: {:?}", fr.shown);
            assert!(scene.laws.poisson.iter().all(|p| p.is_finite() && *p >= 0.0) && scene.laws.gaps.iter().all(|g| g.0.is_finite() && g.1.is_finite()), "{s:?}");
            let sm = Summary::of(&scene.cyan());
            assert!(sm.mean.is_finite() && sm.var.is_finite(), "{s:?}");
            if s.story.paired() {
                // (a count that never varies has no correlation: none is written)
                let r = correlation(&scene.sample.a, &scene.sample.b);
                assert!(r.is_none_or(|r| r.is_finite()));
            }
        }
    }

    /// The layout keeps everything in the window and apart, from a phone to a desktop,
    /// with one row or two and with a second chart or none.
    #[test]
    fn the_layout_fits_every_window() {
        for (w, h) in [(1075.0, 1000.0), (1600.0, 1000.0), (580.0, 700.0), (390.0, 756.0), (360.0, 600.0), (700.0, 500.0), (300.0, 600.0), (500.0, 400.0), (240.0, 180.0)] {
            for (rows, side) in [(1.0, 0.0), (2.0, 0.0), (1.0, 1.0), (1.5, 0.5)] {
                let lay = Layout::of(Vec2::new(w, h), 44.0, rows, side);
                let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= 0.0 && b.x <= w + 0.5 && b.y <= h + 0.5 && a.is_finite() && b.is_finite();
                let apart = |(a, b): Rect, (c, d): Rect| b.x <= c.x || d.x <= a.x || b.y <= c.y || d.y <= a.y;
                assert!(inside(lay.chart), "{w}x{h}: {:?}", lay.chart);
                if lay.compact {
                    continue;
                }
                let mut boxes: Vec<Rect> = vec![lay.chart, (lay.strip.0, lay.strip.1 + Vec2::new(0.0, 30.0))];
                if side > 0.0 {
                    boxes.push(lay.side);
                }
                if lay.table.1.x - lay.table.0.x > 1.0 {
                    boxes.push(lay.table);
                }
                boxes.extend(lay.stories);
                boxes.push(lay.play);
                boxes.push(lay.renew);
                for (i, a) in boxes.iter().enumerate() {
                    assert!(inside(*a), "{w}x{h} {rows} {side}: box {i} {a:?}");
                    for b in &boxes[i + 1..] {
                        assert!(apart(*a, *b), "{w}x{h} {rows} {side}: {a:?} and {b:?} overlap");
                    }
                }
                assert!(lay.chart.1.y - lay.chart.0.y > 120.0 && lay.chart.1.x - lay.chart.0.x > 200.0, "{w}x{h}: {:?}", lay.chart);
                assert!(lay.shown >= 4 && lay.shown <= MOST_SHOWN);
            }
        }
    }

    /// The film plays to its end and the picture comes to rest; the ladder climbs to a
    /// thousand slices and rests; a new setting glides and stops.
    #[test]
    fn the_film_plays_to_its_end_and_rests() {
        let mut s = Counting::create();
        s.follow(1.0 / 60.0, true);
        let mut frames = 0;
        let mut last = 0.0;
        while s.animated() {
            s.advance(1.0 / 60.0);
            s.follow(1.0 / 60.0, false);
            assert!(s.landing() >= last, "the film went back");
            last = s.landing();
            frames += 1;
            assert!(frames < 60 * 30, "still moving");
        }
        assert_eq!(s.sample.made, WINDOWS);
        // (and the estimates settle a little after the film's end)
        let seconds = frames as f64 / 60.0;
        assert!(seconds > FILM_SECONDS - 0.5 && seconds < FILM_SECONDS + 2.5, "{frames}");
        // the ladder
        s.set_up(0);
        let mut frames = 0;
        while s.animated() {
            s.advance(1.0 / 60.0);
            s.follow(1.0 / 60.0, false);
            frames += 1;
            assert!(frames < 60 * 30, "still moving");
        }
        assert_eq!(s.setup.slices_used(), 1000);
        assert!((frames as f64 / 60.0 - RUNG * ladder(4.0).len() as f64).abs() < 1.0, "{frames}");
        // every experiment's picture glides there and stops
        for k in [6, 4, 2, 3, 5, 1] {
            s.set_up(k);
            let mut frames = 0;
            loop {
                s.advance(1.0 / 60.0);
                s.follow(1.0 / 60.0, false);
                frames += 1;
                if !s.animated() {
                    break;
                }
                assert!(frames < 60 * 30, "experiment {k} still moving");
            }
            assert!(s.sample.made == WINDOWS, "experiment {k}");
        }
    }

    /// The numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for k in 0..TRIALS.len() {
            let s = run(k);
            let landed = s.landed();
            let cyan = Summary::of(&s.cyan()[..landed]);
            println!("{k} {}: mean {} var {} ratio {:?} zeros {} (law {})", TRIALS[k].button, cyan.mean, cyan.var, cyan.ratio(), cyan.zeros, poisson(s.setup.mean(), 0) * WINDOWS as f64);
            if let Some(o) = s.orange() {
                let so = Summary::of(o);
                println!("   orange: mean {} var {} ratio {:?} zeros {} neighbours {:?}", so.mean, so.var, so.ratio(), so.zeros, neighbours(o));
                println!("   steady neighbours {:?}", neighbours(&s.sample.b));
            }
            if s.setup.story.paired() {
                println!("   corr {:?}", correlation(&s.sample.a, &s.sample.b));
                println!("   a: {:?}\n   b: {:?}", Summary::of(&s.sample.a), Summary::of(&s.sample.b));
                for total in 2..8 {
                    println!("   given total {total}: {:?}", given_total(&s.sample.a, &s.sample.b, total));
                }
            }
        }
        for n in [4, 5, 10, 20, 100, 1000] {
            println!("gap n={n}: {}", binomial_gap(n, 4.0));
        }
        for mu in [4.0, 50.0] {
            println!("bell {mu}: {:?}", bell_gaps(mu));
        }
    }
}
