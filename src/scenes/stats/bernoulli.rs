//! Bernoulli and binomial: one try that succeeds with chance p, made n times
//! independently, and the count of successes.
//!
//! Rows of n tries are made from a seed, faster and faster, each row's count falling
//! into a pile under the binomial's bars. A lower chart takes the formula apart into
//! its two factors (the number of orders in which k successes can fall, and the chance
//! of one such order), or shows the cumulative curves of the binomial and of what it is
//! compared with (the bell, the Poisson) with the greatest gap between them. And the
//! binomial's two conditions, tries independent and with the same chance, are broken
//! four ways, each with its exact law and the pile it makes: two chances in a row,
//! draws without putting back (the hypergeometric), a chance drawn afresh for each row
//! (the beta-binomial) and tries that stick to the last outcome (a two-state chain).
//!
//! Every try of every row keeps its own random numbers ("common random numbers"), so a
//! change of p or n counts the same rows again: dragged, the pile moves with the bars.

use super::plot::{self, Axis, Bars, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{AnyLaw, BetaBinomial, Hypergeometric, Law};
use crate::math::stats::{self as st, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "bernoulli",
    title: "Bernoulli and binomial: counting successes",
    group: EACH,
    blurb: "The same try made again and again, each a success with the same chance: how many succeed, why the count spreads as it does, and what breaks when the tries are not independent.",
    make: |_| Box::new(Bernoulli::create()),
};

// ----- the tries ---------------------------------------------------------------------

/// The most tries in a row.
const NMAX: usize = 200;
/// The rows of a story.
const ROWS: usize = 2000;
/// The seed of the rows every experiment shows ("again" takes the next).
const SEED: u64 = 52;

/// How the tries of a row are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// Independent, each with chance p: the binomial.
    Independent,
    /// The first half of the row at p − d, the second at p + d (the middle try of an
    /// odd row at p): two binomial counts with different chances, added.
    Unequal,
    /// n balls drawn from an urn of N, K = round(pN) of them marked, none put back.
    Urn,
    /// Each row draws its own chance from a beta with mean p, then makes its tries at it.
    PerRow,
    /// Each try repeats the one before with chance r, else is a fresh try at p.
    Sticky,
}

impl Way {
    const ALL: [Way; 5] = [Way::Independent, Way::Unequal, Way::Urn, Way::PerRow, Way::Sticky];

    fn button(self) -> &'static str {
        match self {
            Way::Independent => "independent",
            Way::Unequal => "two chances",
            Way::Urn => "no putting back",
            Way::PerRow => "chance per row",
            Way::Sticky => "tries that stick",
        }
    }
}

/// What the binomial is shown beside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compare {
    Nothing,
    /// The normal with the same mean and standard deviation.
    Bell,
    /// The Poisson with the same mean.
    Poisson,
}

/// What the lower chart shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lower {
    /// The two factors of each bar, on a logarithmic scale.
    Factors,
    /// The cumulative curves, and the greatest gap between them.
    Cumulative,
    /// The variance against p, for this n.
    Spread,
}

impl Lower {
    const ALL: [Lower; 3] = [Lower::Factors, Lower::Cumulative, Lower::Spread];
    /// What a link calls it.
    const NAMES: [&'static str; 3] = ["factors", "cumulative", "spread"];
}

/// Everything the counts and their laws depend on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    n: usize,
    p: f64,
    way: Way,
    /// Two chances: half the difference between them, d (in effect at most p and 1 − p).
    d: f64,
    /// No putting back: the share of the urn a row draws, n/N.
    drawn: f64,
    /// A chance per row: ρ, the correlation of two tries in the same row (the beta's
    /// shapes add up to 1/ρ − 1).
    rho: f64,
    /// Tries that stick: r, the chance a try repeats the one before.
    stick: f64,
    compare: Compare,
}

impl Setup {
    /// Kept to the controls' ranges (anything not a number to the opening's value).
    fn kept(self) -> Setup {
        let fix = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        Setup {
            n: self.n.clamp(1, NMAX),
            p: fix(self.p, 0.0, 1.0, 0.5),
            d: fix(self.d, 0.0, 0.5, 0.0),
            drawn: fix(self.drawn, 0.01, 1.0, 0.5),
            rho: fix(self.rho, 0.0, 0.9, 0.0),
            stick: fix(self.stick, 0.0, 0.95, 0.0),
            ..self
        }
    }

    /// The urn: N balls, K of them marked (N at least n).
    fn urn(&self) -> (usize, usize) {
        let big = ((self.n as f64 / self.drawn.max(0.01)).round() as usize).max(self.n).min(100_000);
        let marked = ((self.p * big as f64).round() as usize).min(big);
        (big, marked)
    }

    /// The chance of each try on average: p, but K/N for the urn.
    fn p_eff(&self) -> f64 {
        match self.way {
            Way::Urn => {
                let (big, marked) = self.urn();
                marked as f64 / big.max(1) as f64
            }
            _ => self.p,
        }
    }

    /// Two chances: half their difference as it is in effect.
    fn d_eff(&self) -> f64 {
        self.d.min(self.p).min(1.0 - self.p).max(0.0)
    }

    /// Two chances: how many tries are in each half.
    fn half(&self) -> usize {
        self.n / 2
    }

    /// Two chances: the chance of try j.
    fn chance_of(&self, j: usize) -> f64 {
        let (h, d) = (self.half(), self.d_eff());
        if j < h {
            (self.p - d).max(0.0)
        } else if j >= self.n - h {
            (self.p + d).min(1.0)
        } else {
            self.p
        }
    }

    /// A chance per row: the beta's two shapes, if the chance does vary.
    fn beta(&self) -> Option<(f64, f64)> {
        let (p, rho) = (self.p, self.rho);
        (rho > 0.0 && p > 0.0 && p < 1.0).then(|| {
            let total = 1.0 / rho - 1.0;
            (p * total, (1.0 - p) * total)
        })
    }

    /// The binomial with this n and average chance.
    fn binomial(&self) -> Dist {
        Dist::Binomial { n: self.n as u32, p: self.p_eff() }
    }

    /// The exact law of the count as the tries are made: P(X = k) for k = 0 to n.
    fn law(&self) -> Vec<f64> {
        let n = self.n;
        match self.way {
            Way::Independent => pmf_of(&self.binomial().into(), n),
            Way::Unequal => {
                let (h, d) = (self.half(), self.d_eff());
                let low = binomial_pmf(h, (self.p - d).max(0.0));
                let mid = binomial_pmf(n - 2 * h, self.p);
                let high = binomial_pmf(h, (self.p + d).min(1.0));
                convolve(&convolve(&low, &mid), &high)
            }
            Way::Urn => {
                let (big, marked) = self.urn();
                pmf_of(&Hypergeometric { population: big as u32, successes: marked as u32, draws: n as u32 }.into(), n)
            }
            Way::PerRow => match self.beta() {
                Some((a, b)) => pmf_of(&BetaBinomial { n: n as u32, a, b }.into(), n),
                None => binomial_pmf(n, self.p),
            },
            Way::Sticky => sticky_pmf(n, self.p, self.stick),
        }
    }

    /// The mean and the variance of the count as the tries are made, in closed form.
    fn law_moments(&self) -> (f64, f64) {
        let (n, p) = (self.n as f64, self.p_eff());
        let pq = p * (1.0 - p);
        match self.way {
            Way::Independent => (n * p, n * pq),
            // Σ pᵢ(1 − pᵢ) = n p̄(1 − p̄) − Σ (pᵢ − p̄)²: each half's tries are d from p
            Way::Unequal => (n * p, n * pq - 2.0 * self.half() as f64 * self.d_eff().powi(2)),
            Way::Urn => {
                let big = self.urn().0 as f64;
                (n * p, if big > 1.0 { n * pq * (big - n) / (big - 1.0) } else { 0.0 })
            }
            Way::PerRow => (n * p, if self.beta().is_some() { n * pq * (1.0 + (n - 1.0) * self.rho) } else { n * pq }),
            Way::Sticky => (n * p, n * pq * sticky_factor(self.n, self.stick)),
        }
    }

    /// The variance as a share of the binomial's, np(1 − p) (NaN where that is 0).
    fn ratio(&self) -> f64 {
        let (n, p) = (self.n as f64, self.p_eff());
        let binomial = n * p * (1.0 - p);
        if binomial > 0.0 {
            self.law_moments().1 / binomial
        } else {
            f64::NAN
        }
    }

    /// What the rows' counts depend on (a change of it counts them again).
    fn count_key(&self, seed: u64) -> [u64; 5] {
        let strength = match self.way {
            Way::Independent => 0.0,
            Way::Unequal => self.d_eff(),
            Way::Urn => self.urn().0 as f64,
            Way::PerRow => self.rho,
            Way::Sticky => self.stick,
        };
        [self.n as u64, self.p_eff().to_bits(), self.way as u64, strength.to_bits(), seed]
    }
}

/// P(X = k) for k = 0 to n.
fn pmf_of(law: &AnyLaw, n: usize) -> Vec<f64> {
    (0..=n).map(|k| law.density(k as f64)).map(|v| if v.is_finite() { v } else { 0.0 }).collect()
}

fn binomial_pmf(n: usize, p: f64) -> Vec<f64> {
    pmf_of(&Dist::Binomial { n: n as u32, p: p.max(0.0).min(1.0) }.into(), n)
}

/// The law of the sum of two independent counts.
fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// The count of n tries that stick: the first a fresh try at p, each later one the same
/// as the one before with chance r, else a fresh try at p. Worked out try by try, with
/// the chance of each count kept apart by how the last try came out.
fn sticky_pmf(n: usize, p: f64, r: f64) -> Vec<f64> {
    if n == 0 {
        return vec![1.0];
    }
    let q = 1.0 - p;
    let (mut fail, mut succ) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    fail[0] = q;
    succ[1] = p;
    for _ in 1..n {
        let (mut f2, mut s2) = (vec![0.0; n + 1], vec![0.0; n + 1]);
        for c in 0..=n {
            let (f, s) = (fail[c], succ[c]);
            // after a failure: another (the same, or a fresh one that fails), or a success
            f2[c] += f * (r + (1.0 - r) * q) + s * (1.0 - r) * q;
            if c < n {
                s2[c + 1] += f * (1.0 - r) * p + s * (r + (1.0 - r) * p);
            }
        }
        (fail, succ) = (f2, s2);
    }
    fail.iter().zip(&succ).map(|(a, b)| a + b).collect()
}

/// The variance of the count of n tries that stick over np(1 − p): two tries j apart
/// are correlated by rʲ, so it is 1 + 2 Σⱼ (1 − j/n) rʲ.
fn sticky_factor(n: usize, r: f64) -> f64 {
    let mut sum = 1.0;
    let mut power = 1.0;
    for j in 1..n {
        power *= r;
        sum += 2.0 * (1.0 - j as f64 / n as f64) * power;
    }
    sum
}

/// Running sums, kept to at most 1.
fn cumulative(pmf: &[f64]) -> Vec<f64> {
    let mut sum = 0.0;
    pmf.iter()
        .map(|v| {
            sum += v;
            sum.min(1.0)
        })
        .collect()
}

/// The mean, the variance and the third central moment of a count's law.
#[cfg(test)]
fn moments(pmf: &[f64]) -> (f64, f64, f64) {
    let mean: f64 = pmf.iter().enumerate().map(|(k, v)| k as f64 * v).sum();
    let var: f64 = pmf.iter().enumerate().map(|(k, v)| (k as f64 - mean).powi(2) * v).sum();
    let third: f64 = pmf.iter().enumerate().map(|(k, v)| (k as f64 - mean).powi(3) * v).sum();
    (mean, var, third)
}

// ----- gaps between cumulative curves --------------------------------------------------

/// The greatest gap between two cumulative curves: how large, and where (the count k at
/// which it is, and the two curves' values there).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Gap {
    size: f64,
    at: f64,
    from: f64,
    to: f64,
}

impl Gap {
    const NONE: Gap = Gap { size: f64::NAN, at: f64::NAN, from: f64::NAN, to: f64::NAN };

    fn consider(&mut self, at: f64, from: f64, to: f64) {
        let size = (from - to).abs();
        if size.is_finite() && (self.size.is_nan() || size > self.size) {
            *self = Gap { size, at, from, to };
        }
    }
}

/// The greatest gap between a count's staircase and the bell's smooth curve Φ((x − μ)/σ),
/// over every x. Between two whole numbers the staircase is flat and the bell rises, so
/// the gap is greatest at a whole number, just before the step or at it.
fn bell_gap(cdf: &[f64], mu: f64, sd: f64) -> Gap {
    let mut gap = Gap::NONE;
    if sd.is_nan() || sd <= 0.0 {
        return gap;
    }
    for (k, &after) in cdf.iter().enumerate() {
        let bell = st::normal_cdf((k as f64 - mu) / sd);
        let before = if k == 0 { 0.0 } else { cdf[k - 1] };
        gap.consider(k as f64, before, bell);
        gap.consider(k as f64, after, bell);
    }
    gap
}

/// The greatest gap at the counts between P(X ≤ k) and the bell read half a step on,
/// Φ((k + 1/2 − μ)/σ): the half-step that lets a smooth curve stand for bars a unit wide.
fn half_step_gap(cdf: &[f64], mu: f64, sd: f64) -> Gap {
    let mut gap = Gap::NONE;
    if sd.is_nan() || sd <= 0.0 {
        return gap;
    }
    for (k, &value) in cdf.iter().enumerate() {
        gap.consider(k as f64, value, st::normal_cdf((k as f64 + 0.5 - mu) / sd));
    }
    gap
}

/// The greatest gap between two counts' staircases (each 1 beyond its end).
fn count_gap(a: &[f64], b: &[f64]) -> Gap {
    let mut gap = Gap::NONE;
    for k in 0..a.len().max(b.len()) {
        let at = |c: &[f64]| c.get(k).copied().unwrap_or(1.0);
        gap.consider(k as f64, at(a), at(b));
    }
    gap
}

/// What the scene works out for a setup, again only when it changes.
#[derive(Clone, Debug)]
struct Worked {
    setup: Setup,
    binom: Vec<f64>,
    binom_cdf: Vec<f64>,
    /// The law as the tries are made (the binomial's own when they are independent).
    law: Vec<f64>,
    /// The Poisson with the binomial's mean, from 0 to where its tail is negligible.
    poisson: Vec<f64>,
    mean: f64,
    var: f64,
    skew: Option<f64>,
    mode: f64,
    law_var: f64,
    /// The greatest gaps: the bell as a curve, the bell read half a step on, the
    /// Poisson, the law as the tries are made; and the bell's share below 0.
    bell: Gap,
    half_step: Gap,
    poisson_gap: Gap,
    law_gap: Gap,
    below_zero: f64,
    /// Where the charts are going: the counts shown, the top of the bars' chart, and the
    /// range (log₁₀) of the factors.
    x_range: [f64; 2],
    y_top: f64,
    log_range: [f64; 2],
    /// The variance of the count as the tries are made, at p = 0, 0.01, … 1 (the way's
    /// strength as set), and the top of its chart.
    spread: Vec<f64>,
    v_top: f64,
}

impl Worked {
    fn of(s: &Setup) -> Worked {
        let n = s.n;
        let p = s.p_eff();
        let d = s.binomial();
        let binom = pmf_of(&d.into(), n);
        let binom_cdf = cumulative(&binom);
        let law = s.law();
        let law_cdf = cumulative(&law);
        let mean = n as f64 * p;
        let var = n as f64 * p * (1.0 - p);
        let sd = var.sqrt();
        let law_var = s.law_moments().1;
        // the Poisson of the same mean, as far as its tail matters
        let reach = (n as f64).max(mean + 8.0 * mean.sqrt() + 12.0).ceil() as usize;
        let poisson: Vec<f64> = if mean > 0.0 {
            let law: AnyLaw = Dist::Poisson { mean }.into();
            (0..=reach).map(|k| law.density(k as f64)).collect()
        } else {
            let mut v = vec![0.0; reach + 1];
            v[0] = 1.0;
            v
        };
        let poisson_cdf = cumulative(&poisson);
        let law_ = AnyLaw::from(d);
        let skew = law_.skewness();
        let mode = law_.mode().unwrap_or(mean.round());
        // the counts shown: wide enough for the widest of what is drawn, within the
        // support (and the Poisson's, when it is beside the binomial)
        let widest = sd.max(law_var.max(0.0).sqrt()).max(if s.compare == Compare::Poisson { mean.sqrt() } else { 0.0 });
        let top_end = if s.compare == Compare::Poisson { (mean + 4.5 * mean.sqrt() + 2.0).max(n as f64) } else { n as f64 };
        let (mut lo, mut hi) = (mean - 4.5 * widest - 1.0, mean + 4.5 * widest + 1.0);
        let least = 6.0f64.min(n as f64 + 1.0);
        if hi - lo < least {
            let mid = 0.5 * (lo + hi);
            (lo, hi) = (mid - 0.5 * least, mid + 0.5 * least);
        }
        let (lo, hi) = (lo.max(-0.5), hi.min(top_end + 0.5));
        let (lo, hi) = if hi - lo < least { if lo <= -0.5 { (lo, (lo + least).min(top_end + 0.5)) } else { ((hi - least).max(-0.5), hi) } } else { (lo, hi) };
        // the bars' chart: room above the tallest of what is drawn
        let tallest = binom.iter().chain(law.iter()).fold(0.0f64, |m, v| m.max(*v));
        let tallest = match s.compare {
            Compare::Bell if sd > 0.0 => tallest.max(1.0 / (sd * (2.0 * std::f64::consts::PI).sqrt())),
            Compare::Poisson => tallest.max(poisson.iter().fold(0.0f64, |m, v| m.max(*v))),
            _ => tallest,
        };
        let y_top = (tallest * 1.22).min(1.25).max(0.05);
        // the factors' range, over the whole numbers shown
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        let k0 = lo.max(0.0).ceil() as usize;
        let k1 = (hi.min(n as f64).floor().max(0.0)) as usize;
        for k in k0..=k1.max(k0) {
            for v in factors(n as f64, p, k as f64) {
                if v.is_finite() {
                    low = low.min(v);
                    high = high.max(v);
                }
            }
        }
        if !(low.is_finite() && high.is_finite()) {
            (low, high) = (-1.0, 1.0);
        }
        let span = (high - low).max(2.0);
        let mid = 0.5 * (low + high);
        let (low, high) = (mid - 0.5 * span, mid + 0.5 * span);
        let pad = 0.08 * span + 0.4;
        let spread: Vec<f64> = (0..=100).map(|i| Setup { p: i as f64 / 100.0, ..*s }.law_moments().1.max(0.0)).collect();
        let v_top = (spread.iter().fold(n as f64 * 0.25, |m, v| m.max(*v)) * 1.2).max(0.05);
        Worked {
            spread,
            v_top,
            setup: *s,
            bell: bell_gap(&binom_cdf, mean, sd),
            half_step: half_step_gap(&binom_cdf, mean, sd),
            poisson_gap: count_gap(&binom_cdf, &poisson_cdf),
            law_gap: count_gap(&binom_cdf, &law_cdf),
            below_zero: if sd > 0.0 { st::normal_cdf(-mean / sd) } else { 0.0 },
            binom,
            binom_cdf,
            law,
            poisson,
            mean,
            var,
            skew,
            mode,
            law_var,
            x_range: [lo, hi],
            y_top,
            log_range: [low - 1.6 * pad, high + pad],
        }
    }

    /// Whether the rule of thumb calls the bell good enough: np and n(1 − p) both at
    /// least 5.
    fn rule_passes(&self) -> bool {
        let n = self.setup.n as f64;
        self.mean >= 5.0 && n - self.mean >= 5.0
    }
}

/// The two factors of the binomial's bar at k, and their product, as log₁₀: the number of
/// orders C(n, k), the chance of one order pᵏ(1 − p)ⁿ⁻ᵏ, and P(X = k). For any real k
/// from 0 to n (C(n, k) through the gamma function), so that a curve can join them;
/// −∞ where a chance is 0, NaN outside 0 to n.
fn factors(n: f64, p: f64, k: f64) -> [f64; 3] {
    if !(k >= -1e-9 && k <= n + 1e-9) {
        return [f64::NAN; 3];
    }
    let k = k.max(0.0).min(n);
    let orders = (st::ln_gamma(n + 1.0) - st::ln_gamma(k + 1.0) - st::ln_gamma(n - k + 1.0)) / std::f64::consts::LN_10;
    let ln = |x: f64, power: f64| if power == 0.0 { 0.0 } else { power * x.ln() };
    let one = (ln(p, k) + ln(1.0 - p, n - k)) / std::f64::consts::LN_10;
    [orders, one, orders + one]
}

// ----- the rows ------------------------------------------------------------------------

/// The rows of a story: for each row and each of its tries two random numbers from 0 to
/// 1, made once (u: a fresh try's; v: whether a sticking try repeats the last), and a
/// stream of its own for the row's chance; and each row's count under the setup.
#[derive(Clone, Debug)]
struct Rows {
    seed: u64,
    u: Vec<f32>,
    v: Vec<f32>,
    /// The rows' own chances (a chance per row), and what they were drawn for.
    chance: Vec<f64>,
    chance_key: [u64; 3],
    counts: Vec<u16>,
    count_key: [u64; 5],
}

/// A stream of random numbers of its own for row `i` (and `part`) of a seed.
fn stream(seed: u64, i: usize, part: u64) -> Rng {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ part.wrapping_mul(0x94D0_49BB_1331_11EB);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    Rng::new(x ^ (x >> 31))
}

impl Rows {
    fn new(seed: u64) -> Rows {
        Rows { seed, u: Vec::new(), v: Vec::new(), chance: Vec::new(), chance_key: [u64::MAX; 3], counts: Vec::new(), count_key: [u64::MAX; 5] }
    }

    fn made(&self) -> usize {
        self.u.len() / NMAX
    }

    /// Make sure there are `rows` rows, each counted under `s`.
    fn ensure(&mut self, rows: usize, s: &Setup) {
        let rows = rows.min(ROWS);
        while self.made() < rows {
            let mut rng = stream(self.seed, self.made(), 1);
            for _ in 0..NMAX {
                self.u.push(st::unit(&mut rng) as f32);
                self.v.push(st::unit(&mut rng) as f32);
            }
        }
        // the rows' own chances, again only when what they are drawn from changes
        let chance_key = [s.p.to_bits(), s.rho.to_bits(), self.seed];
        if chance_key != self.chance_key {
            self.chance_key = chance_key;
            self.chance.clear();
        }
        while self.chance.len() < rows {
            let i = self.chance.len();
            let chance = match s.beta() {
                Some((a, b)) => Dist::Beta { a, b }.sample(&mut stream(self.seed, i, 2)),
                None => s.p,
            };
            self.chance.push(if chance.is_finite() { chance.max(0.0).min(1.0) } else { s.p });
        }
        let key = s.count_key(self.seed);
        if key != self.count_key {
            self.count_key = key;
            self.counts.clear();
        }
        while self.counts.len() < rows {
            let i = self.counts.len();
            let count = self.count(i, s);
            self.counts.push(count);
        }
    }

    /// The count of row i under `s` (which it must have been made for).
    fn count(&self, i: usize, s: &Setup) -> u16 {
        let mut count = 0u16;
        self.tries(i, s, |success, _| count += success as u16);
        count
    }

    /// Each try of row i in turn: whether it succeeded, and its chance of success as
    /// it was made (given the tries before it).
    fn tries(&self, i: usize, s: &Setup, mut each: impl FnMut(bool, f64)) {
        if i >= self.made() {
            return;
        }
        let (u, v) = (&self.u[i * NMAX..i * NMAX + s.n], &self.v[i * NMAX..i * NMAX + s.n]);
        let p = s.p;
        match s.way {
            Way::Independent => u.iter().for_each(|&x| each((x as f64) < p, p)),
            Way::Unequal => {
                for (j, &x) in u.iter().enumerate() {
                    let c = s.chance_of(j);
                    each((x as f64) < c, c);
                }
            }
            Way::Urn => {
                let (big, marked) = s.urn();
                let mut got = 0usize;
                for (j, &x) in u.iter().enumerate() {
                    let left = (big - j) as f64;
                    let good = marked.saturating_sub(got) as f64;
                    let c = if left > 0.0 { good / left } else { 0.0 };
                    let success = (x as f64) < c;
                    got += success as usize;
                    each(success, c);
                }
            }
            Way::PerRow => {
                let c = self.chance.get(i).copied().unwrap_or(p);
                u.iter().for_each(|&x| each((x as f64) < c, c));
            }
            Way::Sticky => {
                let r = s.stick;
                let mut last = false;
                for (j, (&x, &y)) in u.iter().zip(v).enumerate() {
                    // (its chance as it is about to be made: r of repeating the last, the
                    // rest a fresh try)
                    let chance = if j == 0 { p } else { r * (last as u8 as f64) + (1.0 - r) * p };
                    let success = if j > 0 && (y as f64) < r { last } else { (x as f64) < p };
                    last = success;
                    each(success, chance);
                }
            }
        }
    }
}

/// What the pile of the first rows says: how many, each count's share, the mean, the
/// variance and the skewness (the variance and the skewness of the rows as they are).
#[derive(Clone, Debug, PartialEq)]
struct Pile {
    rows: usize,
    shares: Vec<f64>,
    mean: f64,
    var: f64,
    skew: f64,
}

impl Pile {
    /// The pile of `whole` rows, and of the next counted in part by `part` (0 to 1).
    fn of(counts: &[u16], n: usize, whole: usize, part: f64) -> Pile {
        let whole = whole.min(counts.len());
        let mut tally = vec![0.0f64; n + 1];
        for &c in &counts[..whole] {
            if let Some(t) = tally.get_mut(c as usize) {
                *t += 1.0;
            }
        }
        let part = if whole < counts.len() { part.clamp(0.0, 1.0) } else { 0.0 };
        if part > 0.0 {
            if let Some(t) = tally.get_mut(counts[whole] as usize) {
                *t += part;
            }
        }
        let total = whole as f64 + part;
        let shares: Vec<f64> = tally.iter().map(|t| if total > 0.0 { t / total } else { 0.0 }).collect();
        // (the row landing counted in part here too, so that the numbers drawn from them
        // change smoothly as it lands, not in a step when it has)
        let (mean, var, skew) = if total >= 2.0 {
            let sum = |g: &dyn Fn(f64) -> f64| tally.iter().enumerate().map(|(k, t)| t * g(k as f64)).sum::<f64>();
            let mean = sum(&|k| k) / total;
            let square = sum(&|k| (k - mean).powi(2));
            let third = sum(&|k| (k - mean).powi(3)) / total;
            let biased = square / total;
            (mean, square / (total - 1.0), if biased > 0.0 { third / biased.powf(1.5) } else { f64::NAN })
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };
        Pile { rows: whole, shares, mean, var, skew }
    }
}

// ----- the story's clock ---------------------------------------------------------------

/// The clock of the story: the rows are made faster and faster, each tenfold more of
/// them in the same time (as `plot::Film::log` plays a run), and each row's count falls
/// into the pile for `FALL` seconds of the scene's time after the row is done, so that
/// at the end the counts of hundreds of rows a second rain down together. (`Film` has no
/// time after its last place for the last counts to land in: hence a clock of its own.)
#[derive(Clone, Copy, Debug)]
struct Story {
    clock: f64,
    playing: bool,
}

impl Story {
    /// Seconds from the first row to the last.
    const SECONDS: f64 = 16.0;
    /// Seconds a count takes to fall.
    const FALL: f64 = 0.45;

    fn new() -> Story {
        Story { clock: 0.0, playing: true }
    }

    /// How many rows are done at time t (fractional: the row being made counted in part).
    fn done_at(t: f64) -> f64 {
        if t.is_nan() || t <= 0.0 {
            return 0.0;
        }
        (((ROWS + 1) as f64).powf((t / Self::SECONDS).min(1.0)) - 1.0).min(ROWS as f64)
    }

    /// When row i is done.
    fn time_of(i: usize) -> f64 {
        Self::SECONDS * ((i + 2) as f64).ln() / ((ROWS + 1) as f64).ln()
    }

    /// Rows done, the one being made counted in part.
    fn place(&self) -> f64 {
        Self::done_at(self.clock)
    }

    /// Rows begun.
    fn begun(&self) -> usize {
        ((self.place().floor() as usize) + 1).min(ROWS)
    }

    /// Rows whose counts have landed, the one landing counted in part.
    fn landing(&self) -> f64 {
        Self::done_at(self.clock - Self::FALL)
    }

    /// How far the count of row i has fallen: 0 as the row is done, 1 once it has landed.
    fn fall(&self, i: usize) -> f64 {
        ((self.clock - Self::time_of(i)) / Self::FALL).clamp(0.0, 1.0)
    }

    fn ended(&self) -> bool {
        self.clock >= Self::SECONDS + Self::FALL
    }

    /// The clock `dt` seconds of the scene's time on while it plays. Says whether it does.
    fn advance(&mut self, dt: f32) -> bool {
        if self.playing && dt.is_finite() {
            self.clock = (self.clock + dt.max(0.0) as f64).min(Self::SECONDS + Self::FALL);
        }
        if self.ended() {
            self.playing = false;
        }
        self.playing
    }

    fn restart(&mut self) {
        self.clock = 0.0;
        self.playing = true;
    }

    /// What its button does: pause while it plays, else play (from the start once ended).
    fn click(&mut self) {
        if self.playing {
            self.playing = false;
        } else if self.ended() {
            self.restart();
        } else {
            self.playing = true;
        }
    }

    fn word(&self) -> &'static str {
        if self.playing {
            "❚❚ pause"
        } else if self.ended() {
            "▶ again"
        } else {
            "▶ play"
        }
    }

    /// At the end at once (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        self.clock = Self::SECONDS + Self::FALL;
        self.playing = false;
    }
}

// ----- the experiments -----------------------------------------------------------------

struct Trial {
    button: &'static str,
    caption: &'static str,
    n: usize,
    p: f64,
    way: Way,
    /// The way's strength: d, n/N, ρ or r.
    strength: f64,
    compare: Compare,
    lower: Lower,
    /// The k chosen (None: the most likely count).
    pick: Option<usize>,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "a fair coin ten times",
        caption: r"Ten tosses of a fair coin, made again and again: each row of the grid is one go, its heads lit, and its count falls into the pile. The pile settles on the green bars. Five heads is the likeliest count, yet only about one go in four gives it (0.246). The chart below says why: each of the $\binom{10}{5} = 252$ orders of five heads and five tails has the same chance, $(1/2)^{10} = 1/1024$, and $252/1024 = 0.246$. In these 2 000 goes, five heads came 503 times.",
        n: 10,
        p: 0.5,
        way: Way::Independent,
        strength: 0.0,
        compare: Compare::Nothing,
        lower: Lower::Factors,
        pick: Some(5),
    },
    Trial {
        button: "the spread is widest at one half",
        caption: r"Twenty tries at chance one half. Each try adds its own variance $p(1-p)$ to the count's, so the variance is $np(1-p) = 5$ and the standard deviation 2.24, the most they can be for 20 independent tries (the chart below: the variance against $p$). Drag the green dot along it, or the one under the bars: at $p = 0.1$ the standard deviation is 1.34, at 0.01 it is 0.445, and at 0 or 1 every row gives the same count.",
        n: 20,
        p: 0.5,
        way: Way::Independent,
        strength: 0.0,
        compare: Compare::Nothing,
        lower: Lower::Spread,
        pick: None,
    },
    Trial {
        button: "a rare success leans",
        caption: r"Twenty tries at chance 0.05: one success expected. The most likely count is 1 (0.377), with 0 close behind (0.358), and the bars lean, with a tail to the right: the skewness $(1-2p)/\sqrt{np(1-p)}$ is 0.92 (in these 2 000 rows, 0.90). Below, the pull: the orders climb steeply, the chance of one order falls by a factor $p/(1-p) = 0.053$ with each success more, and their product peaks at 1. The lean fades as the tries grow: at $n = 200$ it is 0.29. And $k$ successes at chance $p$ are $n - k$ failures at $1 - p$: at $p = 0.95$ these bars come back mirrored.",
        n: 20,
        p: 0.05,
        way: Way::Independent,
        strength: 0.0,
        compare: Compare::Nothing,
        lower: Lower::Factors,
        pick: Some(1),
    },
    Trial {
        button: "a hundred tries against the bell",
        caption: r"100 tries at chance one half beside the bell with the same mean and spread, 50 and 5 (orange). As curves, their cumulative chances are at most 0.040 apart: half the tallest bar, as close as a smooth curve can come to a staircase. Read the bell half a step on, at $k + 1/2$ (the orange dots), and at the counts the gap falls to 0.00027. The usual rule of thumb, $np$ and $n(1-p)$ both at least 5, passes at $n = 10$ already (there the gap with the half-step is 0.0027), and passes just the same at $n = 100$, $p = 0.05$, where it is 0.027, ten times as large: the lean matters, and the rule does not see it.",
        n: 100,
        p: 0.5,
        way: Way::Independent,
        strength: 0.0,
        compare: Compare::Bell,
        lower: Lower::Cumulative,
        pick: None,
    },
    Trial {
        button: "rare tries: the Poisson, not the bell",
        caption: r"100 tries at 0.02: two successes expected, and the rule of thumb fails ($np = 2$). The bell would put 0.077 of its chance below 0, and even read half a step on it misses by 0.043 (click “the bell”). The Poisson with the same mean (orange) is never more than 0.0028 away: many tries, each unlikely. Its variance is its mean, 2; the binomial's is $np(1-p) = 1.96$.",
        n: 100,
        p: 0.02,
        way: Way::Independent,
        strength: 0.0,
        compare: Compare::Poisson,
        lower: Lower::Cumulative,
        pick: None,
    },
    Trial {
        button: "two chances: narrower",
        caption: r"Each row: 10 tries at chance 0.1, then 10 at 0.9 (the two shades in the grid). On average 10 successes, as from 20 tries at one half, but the counts crowd closer: the variance is $\sum p_i(1-p_i) = 1.8$, not $np(1-p) = 5$, a ratio of 0.36 (in these 2 000 rows, 0.35). Independent tries whose chances differ from try to try, the same in every row, always narrow the count: its variance is $np(1-p)$ less $\sum (p_i - p)^2$, $p$ being their average chance. Two binomial counts with the same chance add to a binomial; these two do not.",
        n: 20,
        p: 0.5,
        way: Way::Unequal,
        strength: 0.4,
        compare: Compare::Nothing,
        lower: Lower::Cumulative,
        pick: None,
    },
    Trial {
        button: "tries that stick: wider",
        caption: r"Each try repeats the one before with chance 0.6, else is a fresh try at one half. Every try still succeeds half the time, but the successes come in runs (the long lit stretches) and the counts spread out: the variance is 3.6 times $np(1-p)$ (in these 2 000 rows, 3.7). Two more ways to break the binomial, with the same $n$ and $p$: drawing half the urn without putting back crowds the counts closer (0.51 times), and a chance drawn afresh for each row ($\rho = 0.2$) spreads them wider (4.8 times). Try those buttons, and read the variance ratio.",
        n: 20,
        p: 0.5,
        way: Way::Sticky,
        strength: 0.6,
        compare: Compare::Nothing,
        lower: Lower::Cumulative,
        pick: None,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

/// The settings before an experiment sets its own (the strengths of the ways it leaves).
const DEFAULTS: Setup = Setup { n: 10, p: 0.5, way: Way::Independent, d: 0.4, drawn: 0.5, rho: 0.2, stick: 0.6, compare: Compare::Nothing };

// ----- the scene -----------------------------------------------------------------------

pub struct Bernoulli {
    setup: Setup,
    lower: Lower,
    /// The k chosen by hand (None: the most likely count).
    pick: Option<usize>,
    seed: u64,
    rows: Rows,
    story: Story,
    worked: Worked,
    look: Look,
    labels: [Labels; 2],
    axes: [Axis; 4],
    /// The handle held in the last frame (1: p, 2: k), and the counts shown while p is
    /// dragged (held still, so that the handle stays under the hand).
    held: Option<u32>,
    frozen: Option<[f64; 2]>,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    /// The ranges and the parameters the curves are drawn with (`F_…`).
    frame: Glide,
    binom: Bars,
    law: Bars,
    pile: Bars,
    poisson: Bars,
    /// The newest row of the grid, which the rows scroll by.
    scroll: Glide,
    moving: bool,
}

// The numbers of `Look::frame`.
const F_X_LO: usize = 0;
const F_X_HI: usize = 1;
const F_Y_TOP: usize = 2;
const F_LY_LO: usize = 3;
const F_LY_HI: usize = 4;
const F_N: usize = 5;
const F_P: usize = 6;
const F_K: usize = 7;
const F_LAW_SD: usize = 8;
const F_PILE_MEAN: usize = 9;
const F_PILE_SD: usize = 10;
/// 1 while the pile is large enough for its mean and spread to be drawn, else 0.
const F_PILE_ON: usize = 11;
/// The top of the chart of the variance against p.
const F_V_TOP: usize = 12;
/// The binomial's mean and standard deviation (glided themselves: as the product of a
/// gliding n and a gliding p the mean would swing out and back between two settings).
const F_MU: usize = 13;
const F_SD: usize = 14;
const F_LEN: usize = 15;

/// The pile's mean and spread are drawn from this many rows on.
const PILE_MARKS: usize = 20;

// Kinds of line (see `plot::hold`): each whose number of points may change is alone.
const BRACKETS: u8 = OWN;
const COMB: u8 = OWN + 1;
const BELL: u8 = OWN + 2;
const STAIRS: u8 = OWN + 3;
const PILE_STAIRS: u8 = OWN + 4;
const POISSON_STAIRS: u8 = OWN + 5;
const LAW_STAIRS: u8 = OWN + 6;
const BELL_CDF: u8 = OWN + 7;
const GAP: u8 = OWN + 8;
const FACTORS: u8 = OWN + 9;
const KLINE: u8 = OWN + 10;
const LEADERS: u8 = OWN + 11;
const LEADERS_LOW: u8 = OWN + 12;
const SCALE: u8 = OWN + 13;
const VARP: u8 = OWN + 14;
// Kinds of dot: the chosen k's three; the Poisson's; the half-step's; the variance
// chart's; the factors' at the whole numbers.
const DOT_K: u8 = 0;
const DOT_POISSON: u8 = 1;
const DOT_HALF: u8 = 2;
const DOT_VARP: u8 = 3;
const DOT_FACTORS: u8 = 4;

/// The colours of the two factors.
const ORDERS: Color = pal::BLUE;
const ONE_ORDER: Color = pal::RED;
/// The chosen k.
const CHOSEN: Color = pal::WHITE;

impl Bernoulli {
    /// The settings as the scene opens.
    fn opening() -> (Setup, Lower, Option<usize>) {
        let t = &TRIALS[OPENING];
        (Setup { n: t.n, p: t.p, way: t.way, compare: t.compare, ..DEFAULTS }, t.lower, t.pick)
    }

    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Bernoulli {
        let mut s = Bernoulli::bare();
        s.set_up(OPENING);
        s
    }

    fn bare() -> Bernoulli {
        let setup = DEFAULTS;
        Bernoulli {
            setup,
            lower: Lower::Factors,
            pick: None,
            seed: SEED,
            rows: Rows::new(SEED),
            story: Story::new(),
            worked: Worked::of(&setup),
            look: Look::default(),
            labels: Default::default(),
            axes: [Axis::default(), Axis::with_grid(), Axis::default(), Axis::with_grid()],
            held: None,
            frozen: None,
            canvas: None,
        }
    }

    /// Set up one of the experiments in `TRIALS`, and tell its story from the start.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k];
        // (the strengths of the other ways as they open, so that a button pressed after
        // this shows what the caption says)
        self.setup = Setup { n: t.n, p: t.p, way: t.way, compare: t.compare, ..DEFAULTS };
        let s = &mut self.setup;
        match t.way {
            Way::Independent => {}
            Way::Unequal => s.d = t.strength,
            Way::Urn => s.drawn = t.strength,
            Way::PerRow => s.rho = t.strength,
            Way::Sticky => s.stick = t.strength,
        }
        self.lower = t.lower;
        self.pick = t.pick;
        self.seed = SEED;
        self.rows = Rows::new(SEED);
        self.story.restart();
        self.refresh();
    }

    /// A new story: the next seed, from the first row.
    fn again(&mut self) {
        self.seed = self.seed.wrapping_add(1);
        self.rows = Rows::new(self.seed);
        self.story.restart();
        self.refresh();
    }

    /// Bring what depends on the settings up to date with them.
    fn refresh(&mut self) {
        self.setup = self.setup.kept();
        if self.worked.setup != self.setup {
            self.worked = Worked::of(&self.setup);
        }
        // (a k chosen by hand that the counts shown have left goes back to the likeliest)
        if let Some(k) = self.pick {
            let [lo, hi] = self.worked.x_range;
            if k > self.setup.n || (k as f64) < lo || (k as f64) > hi {
                self.pick = None;
            }
        }
        self.rows.ensure(self.story.begun(), &self.setup);
    }

    /// The k shown in the lower chart.
    fn k(&self) -> usize {
        self.pick.unwrap_or(self.worked.mode.max(0.0) as usize).min(self.setup.n)
    }

    /// The pile as it stands: the rows landed, the one landing in part.
    fn pile(&self) -> Pile {
        let landing = self.story.landing();
        let whole = landing.floor().max(0.0) as usize;
        Pile::of(&self.rows.counts, self.setup.n, whole, landing - whole as f64)
    }

    /// The whole story at once (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        self.story.finish();
        self.refresh();
    }

    /// The goal of each of `Look::frame`'s numbers.
    fn frame_goal(&self, pile: &Pile) -> Vec<f32> {
        let w = &self.worked;
        let [lo, hi] = self.frozen.unwrap_or(w.x_range);
        let mut g = vec![0.0f32; F_LEN];
        g[F_X_LO] = lo as f32;
        g[F_X_HI] = hi as f32;
        g[F_Y_TOP] = w.y_top as f32;
        g[F_LY_LO] = w.log_range[0] as f32;
        g[F_LY_HI] = w.log_range[1] as f32;
        g[F_N] = self.setup.n as f32;
        g[F_P] = self.setup.p_eff() as f32;
        g[F_K] = self.k() as f32;
        g[F_LAW_SD] = w.law_var.max(0.0).sqrt() as f32;
        let on = pile.rows >= PILE_MARKS && pile.mean.is_finite() && pile.var.is_finite();
        g[F_PILE_MEAN] = if on { pile.mean as f32 } else { w.mean as f32 };
        g[F_PILE_SD] = if on { pile.var.sqrt() as f32 } else { w.var.sqrt() as f32 };
        g[F_PILE_ON] = if on { 1.0 } else { 0.0 };
        g[F_V_TOP] = w.v_top as f32;
        g[F_MU] = w.mean as f32;
        g[F_SD] = w.var.max(0.0).sqrt() as f32;
        g
    }

    /// Bring the picture `dt` seconds nearer to what it shows (`snap`: there at once).
    fn follow(&mut self, dt: f32, snap: bool) {
        let pile = self.pile();
        let goal = self.frame_goal(&pile);
        let w = &self.worked;
        let law: &[f64] = if self.setup.way == Way::Independent { &[] } else { &w.law };
        let poisson: &[f64] = if self.setup.compare == Compare::Poisson { &w.poisson } else { &[] };
        let newest = [(self.story.place().floor()).min((ROWS - 1) as f64) as f32];
        let look = &mut self.look;
        if snap {
            look.frame.snap(&goal);
            look.binom.snap(0, &w.binom);
            look.law.snap(0, law);
            look.pile.snap(0, &pile.shares);
            look.poisson.snap(0, poisson);
            look.scroll.snap(&newest);
            look.moving = false;
            return;
        }
        let mut moving = look.frame.follow(&goal, dt, false);
        moving |= look.binom.follow(0, &w.binom, dt);
        moving |= look.law.follow(0, law, dt);
        moving |= look.pile.follow(0, &pile.shares, dt);
        moving |= look.poisson.follow(0, poisson, dt);
        // (a new story starts its grid afresh)
        if newest[0] < look.scroll.get(0) {
            look.scroll.snap(&newest);
        } else {
            moving |= look.scroll.follow(&newest, dt, false);
        }
        look.moving = moving;
    }

    fn g(&self, i: usize) -> f64 {
        self.look.frame.get(i) as f64
    }
}

// ----- the layout ----------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the grid and the bars: the window is too small for the rest.
    compact: bool,
    text: f32,
    small: f32,
    /// The line over the grid saying how the rows are made, and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The grid of tries (its cells: each row's count is written right of it).
    grid: Rect,
    grid_rows: usize,
    bars: Rect,
    lower: Rect,
    ways: [Rect; 5],
    compare: [Rect; 3],
    views: [Rect; 3],
    story: [Rect; 2],
    /// Headings over the groups of buttons (where there is a column for them).
    heads: [Vec2; 3],
    /// The numbers, and a key to the colours (where there is a column for it).
    numbers: Rect,
    key: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 760.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (12.5, 11.5) };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let compact = view.y < if narrow { 620.0 } else { 540.0 } || view.x < 300.0;
        let mut lay = Layout {
            view,
            narrow,
            compact,
            text,
            small,
            head: Vec2::ZERO,
            head_width: 0.0,
            grid: none,
            grid_rows: 0,
            bars: none,
            lower: none,
            ways: [none; 5],
            compare: [none; 3],
            views: [none; 3],
            story: [none; 2],
            heads: [Vec2::ZERO; 3],
            numbers: none,
            key: none,
        };
        if compact {
            let (side, top) = (8.0, inset.max(0.0) + 6.0);
            lay.narrow = true;
            lay.head = Vec2::new(side, top);
            lay.head_width = view.x - 2.0 * side;
            lay.grid_rows = 3;
            lay.grid = r(side + 30.0, top + 18.0, view.x - side - 26.0, top + 18.0 + 3.0 * 8.0);
            lay.bars = r(side + 30.0, lay.grid.1.y + 34.0, view.x - side - 8.0, view.y - 34.0);
            return lay;
        }
        if narrow {
            let (side, top) = (10.0, inset.max(0.0) + 6.0);
            let (x0, x1) = (side + 34.0, view.x - side - 8.0);
            lay.head = Vec2::new(side, top);
            lay.head_width = view.x - 2.0 * side;
            lay.grid_rows = 5;
            let grid_top = top + 30.0;
            lay.grid = r(x0, grid_top, x1 - 22.0, grid_top + 5.0 * 10.0);
            // the buttons along the foot, and a line of numbers over them
            let (h, gap) = (26.0, 5.0);
            let foot = view.y - 8.0;
            let row3 = foot - h;
            let row2 = row3 - gap - h;
            let row1 = row2 - gap - h;
            let one = plot::even_row(3, side, view.x - side, row1, h, gap);
            let two = plot::even_row(2, side, view.x - side, row2, h, gap);
            let three = plot::even_row(5, side, view.x - side, row3, h, gap);
            let at = |v: &Vec<Rect>, i: usize| v.get(i).copied().unwrap_or(none);
            lay.ways = [at(&one, 0), at(&one, 1), at(&one, 2), at(&two, 0), at(&two, 1)];
            lay.compare = [at(&three, 0), at(&three, 1), at(&three, 2)];
            lay.story = [at(&three, 3), at(&three, 4)];
            lay.numbers = r(side, row1 - 22.0, view.x - side, row1 - 4.0);
            // the two charts share what is left, the bars' the larger; the lower chart's
            // three views are tabs over it
            let bars_top = lay.grid.1.y + 14.0 + 28.0;
            let lower_bottom = lay.numbers.0.y - 30.0;
            let avail = (lower_bottom - bars_top - 30.0 - 44.0).max(2.0);
            let bars_h = (avail * 0.56).round();
            lay.bars = r(x0, bars_top, x1, bars_top + bars_h);
            lay.lower = r(x0, lay.bars.1.y + 30.0 + 44.0, x1, lower_bottom);
            let tabs = plot::even_row(3, side, view.x - side, lay.lower.0.y - 34.0, 22.0, gap);
            lay.views = [at(&tabs, 0), at(&tabs, 1), at(&tabs, 2)];
            return lay;
        }
        // a column at the right for the buttons and the numbers
        let (side, top) = (22.0, inset.max(0.0) + 12.0);
        let column = (view.x * 0.27).clamp(220.0, 300.0);
        let (c0, c1) = (view.x - side - column, view.x - side);
        let (x0, x1) = (side + 46.0, c0 - 52.0);
        lay.head = Vec2::new(side, top);
        lay.head_width = x1 - side + 40.0;
        // (fewer rows of tries in a low window, for the charts' sake)
        let (rows, row_h) = if view.y < 760.0 { (5, 11.0) } else { (9, 13.0) };
        lay.grid_rows = rows;
        let grid_top = top + 24.0;
        lay.grid = r(x0, grid_top, x1 - 4.0, grid_top + rows as f32 * row_h);
        let bars_top = lay.grid.1.y + 22.0 + 44.0;
        let bottom = view.y - 40.0;
        let avail = (bottom - bars_top - 44.0 - 50.0).max(2.0);
        let bars_h = (avail * 0.57).round();
        lay.bars = r(x0, bars_top, x1, bars_top + bars_h);
        lay.lower = r(x0, lay.bars.1.y + 44.0 + 50.0, x1, bottom);
        let (h, gap) = (26.0, 7.0);
        lay.heads[0] = Vec2::new(c0, top);
        let y = top + 20.0;
        let pair = |y: f32| plot::even_row(2, c0, c1, y, h, gap);
        let (a, b, c) = (pair(y), pair(y + h + gap), pair(y + 2.0 * (h + gap)));
        let at = |v: &Vec<Rect>, i: usize| v.get(i).copied().unwrap_or(none);
        lay.ways = [at(&a, 0), at(&a, 1), at(&b, 0), at(&b, 1), at(&c, 0)];
        let y = y + 3.0 * (h + gap) + 14.0;
        lay.heads[1] = Vec2::new(c0, y);
        let row = plot::even_row(3, c0, c1, y + 20.0, h, gap);
        lay.compare = [at(&row, 0), at(&row, 1), at(&row, 2)];
        let y = y + 20.0 + h + 14.0;
        lay.heads[2] = Vec2::new(c0, y);
        let row = plot::even_row(3, c0, c1, y + 20.0, h, gap);
        lay.views = [at(&row, 0), at(&row, 1), at(&row, 2)];
        let y = y + 20.0 + h + 16.0;
        let row = plot::even_row(2, c0, c1, y, h, gap);
        lay.story = [at(&row, 0), at(&row, 1)];
        let y = y + h + 16.0;
        let numbers_h = 8.0 * (small + 6.0);
        lay.numbers = r(c0, y, c1, y + numbers_h);
        let y = lay.numbers.1.y + 16.0;
        if view.y - 12.0 - y > 120.0 {
            lay.key = r(c0, y, c1, view.y - 12.0);
        }
        lay
    }
}

// ----- the scene's frame and panel ------------------------------------------------------

impl Scene for Bernoulli {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.story.playing || self.look.moving || self.held.is_some() || self.labels.iter().any(Labels::gliding)
    }

    fn link(&self) -> Option<String> {
        let s = &self.setup;
        if (*s, self.lower, self.pick) == Bernoulli::opening() {
            return None;
        }
        let way = ["independent", "two", "urn", "row", "stick"][Way::ALL.iter().position(|w| *w == s.way).unwrap_or(0)];
        let strength = match s.way {
            Way::Independent => 0.0,
            Way::Unequal => s.d,
            Way::Urn => s.drawn,
            Way::PerRow => s.rho,
            Way::Sticky => s.stick,
        };
        let compare = ["none", "bell", "poisson"][s.compare as usize];
        let lower = Lower::NAMES[Lower::ALL.iter().position(|l| *l == self.lower).unwrap_or(0)];
        let pick = self.pick.map_or(String::new(), |k| format!("&k={k}"));
        Some(format!("n={}&p={}&w={way}&s={}&c={compare}&v={lower}{pick}", s.n, s.p, strength))
    }

    fn open_link(&mut self, state: &str) {
        let mut s = self.setup;
        self.pick = None;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            match key {
                "n" => s.n = number.map_or(s.n, |v| v.max(1.0).min(NMAX as f64) as usize),
                "p" => s.p = number.unwrap_or(s.p),
                "w" => {
                    if let Some(i) = ["independent", "two", "urn", "row", "stick"].iter().position(|w| *w == value) {
                        s.way = Way::ALL[i];
                    }
                }
                "s" => {
                    if let Some(v) = number {
                        match s.way {
                            Way::Independent => {}
                            Way::Unequal => s.d = v,
                            Way::Urn => s.drawn = v,
                            Way::PerRow => s.rho = v,
                            Way::Sticky => s.stick = v,
                        }
                    }
                }
                "c" => {
                    if let Some(i) = ["none", "bell", "poisson"].iter().position(|c| *c == value) {
                        s.compare = [Compare::Nothing, Compare::Bell, Compare::Poisson][i];
                    }
                }
                "v" => {
                    if let Some(i) = Lower::NAMES.iter().position(|l| *l == value) {
                        self.lower = Lower::ALL[i];
                    }
                }
                "k" => self.pick = number.map(|v| v.max(0.0) as usize),
                _ => {}
            }
        }
        // (the way's strength comes after the way in a link, but may come before it in one typed)
        self.setup = s;
        self.rows = Rows::new(self.seed);
        self.story.restart();
        self.refresh();
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("green dot under the bars: drag the chance $p$    white dot under the lower chart: drag $k$ (or click a bar)    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"A Bernoulli try is the smallest random thing there is: a success with chance $p$, else a failure. Make $n$ of them, independently and each with the same chance, and count the successes: the count $X$ is binomial. Each row of the grid is one such go; its count falls into the pile under the bars.",
        );
        ui::equation(ui, r"P(X = k) = \binom{n}{k}\, p^k (1-p)^{n-k}");
        ui::note(
            ui,
            r"$\binom{n}{k}$ is the number of orders in which $k$ successes can fall among $n$ tries, and $p^k (1-p)^{n-k}$ the chance of any one of them, the tries being independent with the same chance. The mean is $np$: each try adds $p$ to the expected count, independent or not. The variance is $np(1-p)$: independent tries add their variances, each $p(1-p)$. With $n = 1$ this is the Bernoulli try itself.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The tries");
        let s = &mut self.setup;
        ui::slider_int_log(ui, "tries in a row $n$", &mut s.n, 1..=NMAX);
        let mut p = s.p as f32;
        if ui::slider(ui, "chance of success $p$", &mut p, 0.0..=1.0) {
            s.p = p as f64;
        }
        let mut way = Way::ALL.iter().position(|w| *w == s.way).unwrap_or(0);
        if ui::choice(ui, &Way::ALL.map(Way::button), &mut way) {
            s.way = Way::ALL[way];
        }
        match s.way {
            Way::Independent => ui::note(ui, "Each try a success with chance $p$, whatever the others did: the binomial."),
            Way::Unequal => {
                let mut d = s.d as f32;
                if ui::slider(ui, "half the difference $d$", &mut d, 0.0..=0.5) {
                    s.d = d as f64;
                }
                ui::note(ui, r"The first half of each row at chance $p - d$, the second at $p + d$ (with $n$ odd, the middle try at $p$); $d$ is at most $p$ and $1 - p$. The same mean as the binomial, a smaller variance.");
            }
            Way::Urn => {
                let mut drawn = s.drawn as f32;
                if ui::slider_log(ui, "share of the urn drawn $n/N$", &mut drawn, 0.01..=1.0) {
                    s.drawn = drawn as f64;
                }
                let (big, marked) = s.urn();
                ui::note(ui, &format!(r"Each row draws its $n$ balls from an urn of $N = {}$, $K = {}$ of them marked, without putting any back: the hypergeometric count, with $p = K/N$.", num_count(big), num_count(marked)));
            }
            Way::PerRow => {
                let mut rho = s.rho as f32;
                if ui::slider(ui, r"$\rho$, how alike the tries of a row are", &mut rho, 0.0..=0.9) {
                    s.rho = rho as f64;
                }
                ui::note(ui, r"Each row first draws its own chance from a beta distribution with mean $p$, then makes its tries at that chance. $\rho$ is the correlation between two tries of the same row: the beta-binomial, with variance $np(1-p)\,(1 + (n-1)\rho)$.");
            }
            Way::Sticky => {
                let mut r = s.stick as f32;
                if ui::slider(ui, "$r$, the chance a try repeats the last", &mut r, 0.0..=0.95) {
                    s.stick = r as f64;
                }
                ui::note(ui, r"The first try of a row is a fresh try at $p$; each later one repeats the one before with chance $r$, else is a fresh try at $p$. Every try still succeeds with chance $p$, but neighbours are alike.");
            }
        }

        ui::section(ui, "Beside the binomial");
        let mut compare = match self.setup.compare {
            Compare::Nothing => 0,
            Compare::Bell => 1,
            Compare::Poisson => 2,
        };
        if ui::choice(ui, &["nothing", "the bell", "the Poisson"], &mut compare) {
            self.setup.compare = [Compare::Nothing, Compare::Bell, Compare::Poisson][compare.min(2)];
        }
        ui::note(ui, r"The bell: the normal with mean $np$ and standard deviation $\sqrt{np(1-p)}$. The Poisson: the count with mean $np$ when there are a great many chances, each tiny.");
        let mut lower = Lower::ALL.iter().position(|l| *l == self.lower).unwrap_or(0);
        if ui::choice(ui, &["lower chart: the two factors", "the cumulative curves", "the spread against $p$"], &mut lower) {
            self.lower = Lower::ALL[lower.min(2)];
        }
        ui.horizontal(|ui| {
            if ui.button(ui::label_text(ui, self.story.word(), 12.5, None, false)).clicked() {
                self.story.click();
            }
            if ui.button(ui::label_text(ui, "new rows", 12.5, None, false)).clicked() {
                self.again();
            }
        });
        ui::note(ui, "The rows come faster and faster, the first ones slowly enough to follow each try, 2 000 in all. New rows: the same tries made again from new random numbers.");
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DATA, "cyan: a success in the grid; the pile of the rows' counts, each count's share of the rows (the narrow bars), and its cumulative curve"),
                (TRUTH, r"green: the binomial, its bars, its mean and one standard deviation either side (the bracket at the top), and the handle that sets $p$; the shade behind each try in the grid is its chance of success"),
                (ESTIMATE, "yellow: the pile's own mean and standard deviation"),
                (OTHER, "orange: what the binomial is set beside: the bell, the Poisson, or the law of the tries as they are made when they break its conditions"),
                (ORDERS, r"blue: the number of orders $\binom{n}{k}$"),
                (ONE_ORDER, r"red: the chance of one order, $p^k (1-p)^{n-k}$"),
                (CHOSEN, r"white: the chosen $k$ (drag its dot under the lower chart, or click a bar)"),
                (ALARM, "pink: the greatest gap between two cumulative curves"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Bernoulli try:", r"one try that succeeds with chance $p$ and fails with chance $1 - p$. Counted as 1 or 0, its mean is $p$ and its variance $p(1-p)$.");
        ui::term(ui, "Binomial:", r"the number of successes in $n$ Bernoulli tries that are independent and have the same chance $p$.");
        ui::term(ui, "Independent:", "what one try does changes nothing about the chances of the others.");
        ui::term(ui, r"Orders, $\binom{n}{k}$:", r"the number of ways to choose which $k$ of the $n$ tries succeed, $n!/(k!\,(n-k)!)$: an entry of row $n$ of Pascal's triangle.");
        ui::term(ui, "Variance, standard deviation:", "the mean squared distance from the mean, and its square root.");
        ui::term(ui, "Skewness:", "the lean: the average of the cubed distances from the mean (those below it counted negative), over the cube of the standard deviation. 0 for a symmetric shape, positive with a long tail to the right.");
        ui::term(ui, "Most likely count:", r"the $k$ with the tallest bar: the whole part of $(n+1)p$, or $n$ if that is more. When $(n+1)p$ is a whole number from 1 to $n$, that count and the one below it tie.");
        ui::term(ui, "Cumulative chance:", r"$P(X \le k)$: the bars up to $k$, added.");
        ui::term(ui, "Greatest gap:", "the largest vertical distance between two cumulative curves.");
        ui::term(ui, "Half-step:", r"reading the bell at $k + 1/2$ for $P(X \le k)$, since the bar of $k$ stands from $k - 1/2$ to $k + 1/2$ (the continuity correction).");
        ui::term(ui, "Rule of thumb:", r"a habit, not a theorem: the bell is called good enough when $np$ and $n(1-p)$ are both at least 5 (some books ask for 10).");
        ui::term(ui, "Poisson:", "the count of events when there are a great many chances, each tiny; its mean is also its variance.");
        ui::term(ui, "Hypergeometric:", "the count of marked balls among those drawn from an urn without putting any back.");
        ui::term(ui, "Beta-binomial:", "the count of tries whose chance is itself drawn, for each row afresh, from a beta distribution.");
        ui::term(ui, "Variance ratio:", r"the variance over $np(1-p)$: 1 for the binomial, below 1 when the counts crowd closer, above when they spread wider. The tell-tale number of a broken binomial.");
        ui::term(ui, "Likelihood:", r"the bar of the $k$ observed, read as a function of $p$: here $\binom{n}{k} p^k (1-p)^{n-k}$, largest at $p = k/n$. With a beta prior for $p$, the posterior is again a beta.");

        ui::section(ui, "Numbers");
        let w = &self.worked;
        let s = &self.setup;
        ui::readout(ui, "binomial", format!("$n = {}$, $p = {}$", s.n, num_short(s.p_eff(), 4)));
        ui::readout(ui, "mean $np$", num_short(w.mean, 4));
        ui::readout(ui, "variance $np(1-p)$", num_short(w.var, 4));
        ui::readout(ui, "standard deviation", num_sig(w.var.sqrt(), 3));
        ui::readout(ui, "skewness", w.skew.map_or("none: no spread".to_string(), |v| num(v, 3)));
        ui::readout(ui, "most likely count", num_count(w.mode as i64));
        ui::readout(ui, r"spread of the share $k/n$", num_sig((w.var.max(0.0)).sqrt() / s.n as f64, 3));
        let k = self.k();
        ui::readout_colored(ui, &format!("$P(X = {k})$"), num_sig(w.binom.get(k).copied().unwrap_or(0.0), 3), CHOSEN);
        if s.way != Way::Independent {
            ui::readout_colored(ui, "these tries: variance", num_sig(w.law_var, 4), OTHER);
            ui::readout_colored(ui, r"variance ratio", num_sig(s.ratio(), 3), OTHER);
        }
        match s.compare {
            Compare::Bell => {
                ui::readout_colored(ui, "greatest gap from the bell", format!("${}$", two_figures(w.bell.size)), ALARM);
                ui::readout_colored(ui, "at the counts, with the half-step", format!("${}$", two_figures(w.half_step.size)), ALARM);
            }
            Compare::Poisson => ui::readout_colored(ui, "greatest gap from the Poisson", format!("${}$", two_figures(w.poisson_gap.size)), ALARM),
            Compare::Nothing => {}
        }
        let pile = self.pile();
        ui::readout_colored(ui, "rows in the pile", num_count(pile.rows), DATA);
        if pile.rows >= 2 {
            ui::readout_colored(ui, "the pile's mean", num_sig(pile.mean, 4), ESTIMATE);
            if w.var > 0.0 {
                ui::readout_colored(ui, "the pile's variance ratio", num_sig(pile.var / w.var, 3), ESTIMATE);
            }
        }
        ui::see_also(
            ui,
            &[
                ("distributions", "the binomial among the other distributions"),
                ("poisson", "many tries, each unlikely"),
                ("hypergeom", "drawing without putting back"),
                ("beta", "a distribution for the chance itself"),
                ("likelihood", "the chance read the other way: what $p$ fits the count"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        if !tiny && !lay.compact && self.buttons(f, &lay) {
            self.refresh();
        }
        self.story.advance(f.dt);
        self.refresh();
        if !tiny {
            self.handles(f, &lay);
        }
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        self.draw_grid(f, &lay);
        let bars = self.bars_plot(&lay);
        self.draw_bars(f, &lay, &bars);
        self.draw_drops(f, &lay, &bars);
        if !lay.compact {
            match self.lower {
                Lower::Factors => self.draw_factors(f, &lay),
                Lower::Cumulative => self.draw_cumulative(f, &lay),
                Lower::Spread => self.draw_spread(f, &lay),
            }
            self.draw_numbers(f, &lay);
            self.draw_key(f, &lay);
        }
    }
}

impl Bernoulli {
    /// The buttons over the picture; true if a setting changed.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let size = lay.small;
        let mut changed = false;
        if !lay.narrow {
            f.text_px(lay.heads[0], "how the tries are made", lay.text, pal::TEXT, Align2::LEFT_TOP);
            f.text_px(lay.heads[1], "beside the binomial", lay.text, pal::TEXT, Align2::LEFT_TOP);
            f.text_px(lay.heads[2], "the chart below", lay.text, pal::TEXT, Align2::LEFT_TOP);
        }
        for (k, way) in Way::ALL.into_iter().enumerate() {
            if plot::button(f, lay.ways[k], way.button(), size, self.setup.way == way) && self.setup.way != way {
                self.setup.way = way;
                changed = true;
            }
        }
        let names = if lay.narrow { ["nothing", "bell", "Poisson"] } else { ["nothing", "the bell", "the Poisson"] };
        for (k, compare) in [Compare::Nothing, Compare::Bell, Compare::Poisson].into_iter().enumerate() {
            if plot::button(f, lay.compare[k], names[k], size, self.setup.compare == compare) && self.setup.compare != compare {
                self.setup.compare = compare;
                changed = true;
            }
        }
        let views = if lay.narrow { ["the two factors", "cumulative", "the spread"] } else { ["two factors", "cumulative", "spread"] };
        for (k, lower) in Lower::ALL.into_iter().enumerate() {
            if plot::button(f, lay.views[k], views[k], size, self.lower == lower) {
                self.lower = lower;
            }
        }
        if plot::button(f, lay.story[0], self.story.word(), size, false) {
            self.story.click();
        }
        if plot::button(f, lay.story[1], "new rows", size, false) {
            self.again();
            changed = true;
        }
        changed
    }

    /// The handles: p along the bars' axis, k along the lower chart's; and a click on a
    /// bar chooses its k.
    fn handles(&mut self, f: &mut Frame, lay: &Layout) {
        let held = f.handles.held();
        let bars = self.bars_plot(lay);
        let n = self.setup.n as f64;
        // the chance p, at the mean np on the axis
        let at = self.g(F_MU);
        if let Some((x, _)) = bars.handle(f, 1, at, 0.0, TRUTH) {
            if x.is_finite() && n > 0.0 {
                // (snapped to a thousandth, so that the numbers written stay short)
                self.setup.p = ((x / n).max(0.0).min(1.0) * 1000.0).round() / 1000.0;
                self.refresh();
            }
        }
        // the counts shown are held still while p is dragged
        if held == Some(1) {
            if self.frozen.is_none() {
                self.frozen = Some([self.g(F_X_LO), self.g(F_X_HI)]);
            }
        } else {
            self.frozen = None;
        }
        if !lay.compact {
            let lower = self.lower_plot(lay);
            if !lower.tiny() && self.lower != Lower::Spread {
                let at = self.g(F_K);
                if let Some((x, _)) = lower.handle(f, 2, at, lower.y[0], CHOSEN) {
                    if x.is_finite() {
                        self.pick = Some((x.round().max(0.0) as usize).min(self.setup.n));
                    }
                }
            } else if !lower.tiny() {
                // p again, along the binomial's variance
                let pf = self.g(F_P);
                if let Some((x, _)) = lower.handle(f, 3, pf, self.g(F_N) * pf * (1.0 - pf), TRUTH) {
                    if x.is_finite() {
                        self.setup.p = (x.max(0.0).min(1.0) * 1000.0).round() / 1000.0;
                        self.refresh();
                    }
                }
            }
        }
        // a click on a bar
        if f.clicked_canvas() {
            if let Some((x, y)) = bars.under_pointer(f) {
                if y >= 0.0 && x.is_finite() {
                    let k = x.round();
                    if k >= 0.0 && k <= n {
                        self.pick = Some(k as usize);
                    }
                }
            }
        }
        self.held = held;
    }

    /// The bars' chart, with the ranges it is drawn with now.
    fn bars_plot(&self, lay: &Layout) -> Plot {
        Plot::new(lay.bars, [self.g(F_X_LO), self.g(F_X_HI)], [0.0, self.g(F_Y_TOP)])
    }

    /// The lower chart: the factors on a logarithmic scale, or the cumulative chances.
    fn lower_plot(&self, lay: &Layout) -> Plot {
        match self.lower {
            Lower::Factors => Plot::new(lay.lower, [self.g(F_X_LO), self.g(F_X_HI)], [self.g(F_LY_LO), self.g(F_LY_HI)]),
            Lower::Cumulative => Plot::new(lay.lower, [self.g(F_X_LO), self.g(F_X_HI)], [0.0, 1.04]),
            Lower::Spread => Plot::new(lay.lower, [-0.01, 1.01], [0.0, self.g(F_V_TOP)]),
        }
    }

    /// The line over the grid: how its rows are made.
    fn head_text(&self, narrow: bool) -> String {
        let s = &self.setup;
        let (n, p) = (s.n, num_short(s.p, 3));
        let tries = if n == 1 { "1 try".to_string() } else { format!("{} tries", num_count(n)) };
        match s.way {
            Way::Independent if narrow => format!("each row: {tries}, each a success with chance ${p}$, independently"),
            Way::Independent => format!("each row: {tries}, each a success (lit) with chance $p = {p}$, independently of the others; its count at its end"),
            Way::Unequal => {
                let (h, d) = (s.half(), s.d_eff());
                let (lo, hi) = (num_short(s.p - d, 3), num_short(s.p + d, 3));
                let middle = if n % 2 == 1 { format!(", the middle one at {p}") } else { String::new() };
                format!("each row: {h} tries at chance {lo}, then {h} at {hi}{middle}")
            }
            Way::Urn => {
                let (big, marked) = s.urn();
                format!("each row: {} balls drawn from an urn of {}, {} marked, none put back", num_count(n), num_count(big), num_count(marked))
            }
            Way::PerRow if narrow => format!(r"each row draws its own chance (mean {p}, $\rho = {}$), then {tries} at it", num_short(s.rho, 2)),
            Way::PerRow => format!(r"each row draws its own chance from a beta with mean {p} ($\rho = {}$: the shade), then makes {tries} at it", num_short(s.rho, 2)),
            Way::Sticky => format!("each row: {tries}; each repeats the one before with chance {}, else is fresh at {p}", num_short(s.stick, 2)),
        }
    }

    /// The grid of tries: the newest rows, each try's chance as a shade behind it and its
    /// success lit, the row's count at its end; and how far the story has got.
    fn draw_grid(&self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.grid;
        let rows = lay.grid_rows.max(1);
        let n = self.setup.n;
        if max.x - min.x < 20.0 {
            return;
        }
        hud_panel(f, min - Vec2::new(8.0, 6.0), max + Vec2::new(32.0, 6.0));
        let head = self.head_text(lay.narrow);
        let size = if lay.narrow { lay.small } else { lay.text };
        if lay.compact {
            f.text_px(lay.head, &head, lay.small, pal::TEXT, Align2::LEFT_TOP);
        } else {
            wrapped_px(f, lay.head, lay.head_width, &head, size, pal::TEXT);
        }
        let place = self.story.place();
        let begun = self.story.begun();
        let current = (place.floor() as usize).min(ROWS);
        let scroll = self.look.scroll.get(0) as f64;
        let row_h = (max.y - min.y) / rows as f32;
        let cell = (max.x - min.x) / n as f32;
        let gap = if cell >= 7.0 { 1.0 } else { 0.0 };
        let shade = |c: f64| TRUTH.a(0.05 + 0.25 * c.clamp(0.0, 1.0) as f32);
        // (the newest row at the foot, the older ones above it, scrolling up smoothly: the
        // rows drawn are those the scroll has reached, which trails the story a little)
        let newest = (scroll.ceil().max(0.0) as usize).min(begun.saturating_sub(1));
        let oldest = newest.saturating_sub(rows + 1);
        let mut tries: Vec<(bool, f64)> = Vec::with_capacity(n);
        for i in oldest..=newest {
            let bottom = max.y - ((scroll - i as f64) as f32) * row_h;
            let top = bottom - row_h;
            if bottom <= min.y + 0.5 || top >= max.y + 0.5 {
                continue;
            }
            let (y0, y1) = (top.max(min.y) + 1.0, bottom.min(max.y) - 1.0);
            if y1 <= y0 {
                continue;
            }
            tries.clear();
            self.rows.tries(i, &self.setup, |s, c| tries.push((s, c)));
            let shown = if i == current && current < ROWS { ((place - i as f64) * n as f64).floor().max(0.0) as usize } else { n };
            // the chances: a run of equal ones in one piece
            let mut j = 0;
            while j < tries.len() {
                let c = tries[j].1;
                let mut e = j + 1;
                while e < tries.len() && (tries[e].1 - c).abs() < 1e-9 {
                    e += 1;
                }
                let (a, b) = (min.x + j as f32 * cell, min.x + e as f32 * cell);
                plot::fill(f, (Vec2::new(a, y0), Vec2::new(b, y1)), shade(c));
                j = e;
            }
            // the successes: a run of them in one piece (a pixel apart where cells are wide)
            let mut j = 0;
            let mut count = 0;
            while j < shown.min(tries.len()) {
                if !tries[j].0 {
                    j += 1;
                    continue;
                }
                let mut e = j + 1;
                while e < shown.min(tries.len()) && tries[e].0 {
                    e += 1;
                }
                count += e - j;
                if gap > 0.0 {
                    for c in j..e {
                        let a = min.x + c as f32 * cell;
                        plot::fill(f, (Vec2::new(a + gap, y0 + 1.0), Vec2::new(a + cell - gap, y1 - 1.0)), DATA.a(0.92));
                    }
                } else {
                    plot::fill(f, (Vec2::new(min.x + j as f32 * cell, y0 + 0.5), Vec2::new(min.x + e as f32 * cell, y1 - 0.5)), DATA.a(0.92));
                }
                j = e;
            }
            // the count at the row's end (still counting in the row being made)
            if row_h >= 7.0 {
                let done = shown >= n;
                let color = if done { pal::TEXT } else { pal::DIM };
                f.text_px(Vec2::new(max.x + 6.0, 0.5 * (y0 + y1)), num_count(count), (row_h - 1.0).min(lay.small), color, Align2::LEFT_CENTER);
            }
        }
        if lay.compact {
            return;
        }
        // how far the story has got, under the grid's right end
        let done = (place.floor() as usize).min(ROWS);
        let state = if self.story.ended() || done >= ROWS {
            format!("{} rows", num_count(ROWS))
        } else {
            format!("row {} of {}", num_count(done + 1), num_count(ROWS))
        };
        f.text_px(Vec2::new(max.x + 30.0, max.y + 8.0), state, lay.small, pal::DIM, Align2::RIGHT_TOP);
    }

    /// The counts on their way from the grid's newest rows down to the pile.
    fn draw_drops(&self, f: &mut Frame, lay: &Layout, bars: &Plot) {
        if bars.tiny() || lay.grid.1.x - lay.grid.0.x < 20.0 {
            return;
        }
        let (min, max) = lay.grid;
        let row_h = (max.y - min.y) / lay.grid_rows.max(1) as f32;
        // (from where a row's count stands as the row is done: one row up from the foot)
        let from = Vec2::new(max.x + 12.0, max.y - 1.5 * row_h);
        let done = (self.story.place().floor() as usize).min(ROWS);
        let landed = (self.story.landing().floor().max(0.0) as usize).min(done);
        let flying = done - landed;
        let stride = flying.div_ceil(40).max(1);
        let pile = &self.look.pile;
        let heights = pile.heights();
        let mut i = done;
        while i > landed {
            i -= 1;
            if !(done - 1 - i).is_multiple_of(stride) {
                continue;
            }
            let Some(&count) = self.rows.counts.get(i) else { continue };
            let t = self.story.fall(i);
            if !(t > 0.0 && t < 1.0) {
                continue;
            }
            let k = count as f64;
            let h = heights.get((k as i64 - pile.first()).max(0) as usize).copied().unwrap_or(0.0).min(bars.y[1]);
            let to = bars.at(k, h);
            if !to.is_finite() {
                continue;
            }
            let x = from.x + (to.x - from.x) * t as f32;
            let y = from.y + (to.y - from.y) * (t * t) as f32;
            blob(f, Vec2::new(x, y), if lay.narrow { 2.5 } else { 3.2 }, DATA);
        }
    }

    /// The bars' chart: the binomial, the pile over it, what it is set beside, the mean
    /// and spread, the handle of p.
    fn draw_bars(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        if p.tiny() {
            return;
        }
        let s = self.setup;
        let w = &self.worked;
        let (min, max) = p.rect;
        p.backing(f, if lay.narrow { 34.0 } else { 46.0 }, if lay.narrow { 30.0 } else { 40.0 }, if lay.narrow { 28.0 } else { 44.0 }, if lay.narrow { 8.0 } else { 44.0 });
        let title = if lay.narrow {
            "how often each count $k$ comes: bars, and the pile (narrow)".to_string()
        } else {
            r"how often each count comes: the binomial's chance $P(X = k)$ (bars), and the pile's share of the rows (narrow)".to_string()
        };
        if lay.narrow {
            f.text_px(Vec2::new(min.x - 30.0, min.y - 8.0), title, lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        } else {
            p.title(f, &title, lay.text);
        }
        let goal_x = self.frozen.unwrap_or(w.x_range);
        self.axes[0].x(f, p, goal_x, if lay.narrow { "" } else { "number of successes $k$" }, lay.small);
        self.axes[1].y(f, p, [0.0, w.y_top], "", lay.small);
        let k_chosen = self.k() as i64;
        let unit = p.width() / (p.x[1] - p.x[0]).max(1e-9) as f32;
        // the binomial
        let bars = &self.look.binom;
        p.pmf(f, bars.first(), &bars.heights(), |k| k == k_chosen, TRUTH.a(0.36), TRUTH.a(0.72));
        // the pile: narrow bars inside
        let pile = &self.look.pile;
        let inner = 0.25;
        for (i, h) in pile.heights().iter().enumerate() {
            let k = (pile.first() + i as i64) as f64;
            if *h > 0.0 {
                p.bar(f, k - inner, k + inner, 0.0, h.min(p.y[1]), 0.0, DATA.a(0.85));
            }
        }
        // the law of the tries as they are made: the outlines of its bars
        let law = &self.look.law;
        let mut comb = Vec::with_capacity(4 * law.heights().len());
        for (i, h) in law.heights().iter().enumerate() {
            let k = (law.first() + i as i64) as f64;
            let h = h.min(p.y[1]);
            comb.extend([(k - 0.4, 0.0), (k - 0.4, h), (k + 0.4, h), (k + 0.4, 0.0)]);
        }
        let clipped: Vec<(f64, f64)> = comb.into_iter().map(|(x, y)| (x.max(p.x[0]).min(p.x[1]), y)).collect();
        p.path(f, COMB, clipped, 1.8, OTHER.a(0.95));
        // the bell, drawn in every frame (unseen when not asked for)
        let (mu, sd) = (self.g(F_MU), self.g(F_SD).max(0.0));
        let bell_on = s.compare == Compare::Bell && sd > 1e-9;
        let [a, b] = p.x;
        let bell = (0..=360).map(|i| {
            let x = a + (b - a) * i as f64 / 360.0;
            (x, if sd > 1e-9 { st::normal_pdf((x - mu) / sd) / sd } else { 0.0 })
        });
        p.path_even(f, BELL, bell, 300, 2.2, OTHER.a(if bell_on { 0.95 } else { 0.0 }));
        // the Poisson's dots
        if s.compare == Compare::Poisson {
            let po = &self.look.poisson;
            let pts: Vec<(f64, f64)> = po.heights().iter().enumerate().map(|(i, h)| ((po.first() + i as i64) as f64, *h)).collect();
            let size = if unit >= 10.0 { 7.0 } else { 4.5 };
            p.dots(f, DOT_POISSON, &pts, size, OTHER);
        }
        // the mean and one standard deviation either side, along the top: the
        // binomial's (green) and the pile's (yellow, once it has some rows)
        let band = min.y + 9.0;
        let bracket = |f: &mut Frame, m: f64, sd: f64, y: f32, color: Color| {
            let (l, r) = (p.px_x(m - sd).max(min.x).min(max.x), p.px_x(m + sd).max(min.x).min(max.x));
            plot::line_of(f, BRACKETS, Vec2::new(l, y), Vec2::new(r, y), 1.4, color);
            for x in [p.px_x(m - sd), p.px_x(m + sd)] {
                let x = x.max(min.x).min(max.x);
                plot::line_of(f, BRACKETS, Vec2::new(x, y - 4.0), Vec2::new(x, y + 4.0), 1.4, color);
            }
        };
        bracket(f, mu, sd, band, TRUTH.a(0.9));
        let on = self.g(F_PILE_ON).clamp(0.0, 1.0) as f32;
        bracket(f, self.g(F_PILE_MEAN), self.g(F_PILE_SD), band + 12.0, ESTIMATE.a(0.9 * on));
        p.vline(f, MARKS, mu.max(p.x[0]).min(p.x[1]), 1.2, TRUTH.a(0.6), true);
        // the chosen k
        let kx = self.g(F_K);
        let (top, foot) = (Vec2::new(p.px_x(kx), min.y), Vec2::new(p.px_x(kx), max.y));
        let seen = if kx >= p.x[0] && kx <= p.x[1] { 0.55 } else { 0.0 };
        plot::line_of(f, KLINE, top.max(min).min(max), foot.max(min).min(max), 1.0, CHOSEN.a(seen));

        // the labels: first those of the two brackets, which stay at the top
        let size = lay.small;
        let mut labels = Vec::new();
        let sd_text = if lay.narrow { r"mean $\pm$ sd".to_string() } else { format!(r"mean $np = {}$, $\pm$ sd ${}$", num_short(w.mean, 3), num_sig(w.var.sqrt(), 3)) };
        let end = Vec2::new(p.px_x(mu + sd).max(min.x).min(max.x), band);
        let start = Vec2::new(p.px_x(mu - sd).max(min.x).min(max.x), band);
        labels.push(Label::new(end + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, sd_text, TRUTH).or(start - Vec2::new(8.0, 0.0), Align2::RIGHT_CENTER).key("bracket"));
        let pile_now = self.pile();
        if on > 0.5 {
            let (m, d) = (self.g(F_PILE_MEAN), self.g(F_PILE_SD));
            let end = Vec2::new(p.px_x(m + d).max(min.x).min(max.x), band + 12.0);
            let start = Vec2::new(p.px_x(m - d).max(min.x).min(max.x), band + 12.0);
            let text = if lay.narrow { "the pile's".to_string() } else { format!(r"the pile's: mean ${}$, $\pm$ sd ${}$", num_sig(pile_now.mean, 3), num_sig(pile_now.var.sqrt(), 3)) };
            labels.push(Label::new(end + Vec2::new(8.0, 2.0), Align2::LEFT_CENTER, text, ESTIMATE).or(start - Vec2::new(8.0, -2.0), Align2::RIGHT_CENTER).key("pile bracket").leader(end));
        }
        // (each label's point moves smoothly with what it names: at the mean, as it
        // glides, and as high as the tallest bar, as the bars glide)
        let tallest = |heights: &[f64]| heights.iter().fold(0.0f64, |m, h| m.max(*h));
        let peak = p.at(mu, tallest(&self.look.binom.heights()).min(p.y[1]));
        let name = if lay.narrow { format!("binomial, $n = {}$", s.n) } else { format!("the binomial: $n = {}$, $p = {}$", s.n, num_short(s.p_eff(), 3)) };
        labels.push(
            Label::new(peak + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, name, TRUTH.mix(pal::WHITE, 0.2))
                .or(peak + Vec2::new(-10.0, -8.0), Align2::RIGHT_BOTTOM)
                .key("binomial")
                .leader(peak),
        );
        if s.way != Way::Independent {
            let at = p.at(mu + 0.4, tallest(&self.look.law.heights()).min(p.y[1]));
            let text = if lay.narrow {
                format!(r"these tries: variance ratio ${}$", num_sig(s.ratio(), 2))
            } else {
                format!(r"these tries: variance ${}$ times $np(1-p)$", num_sig(s.ratio(), 2))
            };
            labels.push(Label::new(at + Vec2::new(10.0, 6.0), Align2::LEFT_TOP, text, OTHER).or(at + Vec2::new(-30.0, 6.0), Align2::RIGHT_TOP).key("law").leader(at));
        }
        match s.compare {
            Compare::Bell if sd > 1e-9 => {
                let x = mu + 1.3 * sd;
                let at = p.at(x, st::normal_pdf(1.3) / sd);
                let text = if lay.narrow { "the bell".to_string() } else { format!("the bell: mean ${}$, sd ${}$", num_short(mu, 3), num_sig(sd, 3)) };
                labels.push(Label::new(at + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, text, OTHER).key("compare").leader(at));
            }
            Compare::Poisson if mu > 0.0 => {
                // (the Poisson's chance at a whole number, read between them as a curve)
                let x = mu + 1.2 * mu.sqrt() + 1.0;
                let at = p.at(x, (x * mu.ln() - mu - st::ln_gamma(x + 1.0)).exp());
                let text = if lay.narrow { "Poisson".to_string() } else { format!("the Poisson: mean ${}$", num_short(w.mean, 3)) };
                labels.push(Label::new(at + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, text, OTHER).key("compare").leader(at));
            }
            _ => {}
        }
        // the handle's own words, beside it on the axis
        let hx = p.px_x(mu).max(min.x).min(max.x);
        let handle_at = Vec2::new(hx, max.y);
        labels.push(
            Label::new(handle_at + Vec2::new(12.0, -10.0), Align2::LEFT_BOTTOM, format!("$p = {}$", num_short(s.p_eff(), 3)), TRUTH)
                .or(handle_at + Vec2::new(-12.0, -10.0), Align2::RIGHT_BOTTOM)
                .key("p"),
        );
        self.labels[0].avoid((handle_at - Vec2::splat(11.0), handle_at + Vec2::splat(11.0)));
        if s.p_eff() <= 0.0 || s.p_eff() >= 1.0 {
            let text = if s.p_eff() <= 0.0 { "every try fails: every row counts 0" } else { "every try succeeds: every row counts $n$" };
            labels.push(Label::new(Vec2::new(0.5 * (min.x + max.x), min.y + 40.0), Align2::CENTER_TOP, text, pal::TEXT).key("certain"));
        }
        if p.height() < 70.0 {
            labels.clear();
        }
        self.labels[0].place(f, p.rect, size, LEADERS, labels);
        // a scale of counts beside the pile's shares (once there are some tens of rows)
        if !lay.narrow && pile_now.rows >= 30 {
            p.count_scale(f, SCALE, 1.0 / self.story.landing().max(1.0), lay.small);
        }
    }

    /// The lower chart as the two factors of each bar: the orders (blue), the chance of
    /// one order (red) and their product, the bar (green), on a logarithmic scale.
    fn draw_factors(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.lower_plot(lay);
        if p.tiny() {
            return;
        }
        let (min, max) = p.rect;
        p.backing(f, if lay.narrow { 34.0 } else { 46.0 }, if lay.narrow { 28.0 } else { 34.0 }, if lay.narrow { 28.0 } else { 50.0 }, 8.0);
        let title = if lay.narrow {
            r"each bar $= \binom{n}{k} \times p^k(1-p)^{n-k}$".to_string()
        } else {
            r"why the bars have their shape: each is $\binom{n}{k}$ orders $\times$ the chance of one order, $p^k (1-p)^{n-k}$ (independent tries; a logarithmic scale)".to_string()
        };
        if !lay.narrow {
            p.title(f, &title, lay.text);
        }
        let goal_x = self.frozen.unwrap_or(self.worked.x_range);
        self.axes[2].x(f, &p, goal_x, if lay.narrow { "" } else { "$k$" }, lay.small);
        self.axes[3].log_y(f, &p, self.worked.log_range, "", lay.small);
        let (nf, pf) = (self.g(F_N), self.g(F_P));
        let [a, b] = p.x;
        let curve = |which: usize| (0..=300).map(move |i| {
            let k = a + (b - a) * i as f64 / 300.0;
            (k, factors(nf, pf, k)[which])
        });
        p.path_even(f, FACTORS, curve(0), 300, 2.0, ORDERS);
        p.path_even(f, FACTORS, curve(1), 300, 2.0, ONE_ORDER);
        p.path_even(f, FACTORS, curve(2), 300, 2.6, TRUTH);
        // the whole numbers, where there is room for a dot at each
        let unit = p.width() / (b - a).max(1e-9) as f32;
        if unit >= 7.0 {
            let n = self.setup.n;
            let mut pts = Vec::new();
            let mut colors = Vec::new();
            for k in (a.max(0.0).ceil() as usize)..=(b.min(n as f64).floor().max(0.0) as usize) {
                let v = factors(nf, pf, k as f64);
                for (which, color) in [(0, ORDERS), (1, ONE_ORDER), (2, TRUTH)] {
                    pts.push((k as f64, v[which]));
                    colors.push(color);
                }
            }
            for (pt, color) in pts.iter().zip(colors) {
                p.dots(f, DOT_FACTORS, &[*pt], 4.5, color);
            }
        }
        // the chosen k: its line, a dot on each curve, and the three numbers
        let k = self.k();
        let kx = self.g(F_K);
        let v = factors(nf, pf, kx);
        let seen = if kx >= a && kx <= b { 0.55 } else { 0.0 };
        plot::line_of(f, KLINE, Vec2::new(p.px_x(kx).max(min.x).min(max.x), min.y), Vec2::new(p.px_x(kx).max(min.x).min(max.x), max.y), 1.0, CHOSEN.a(seen));
        p.dots(f, DOT_K, &[(kx, v[0]), (kx, v[1]), (kx, v[2])], 8.0, CHOSEN);
        let (n, pe) = (self.setup.n, self.setup.p_eff());
        let exact = factors(n as f64, pe, k as f64);
        let orders = 10f64.powf(exact[0]).round();
        let orders_text = if orders < 1e6 { num_count(orders as i64) } else { num_sig(orders, 3) };
        let one = 10f64.powf(exact[1]);
        let bar = self.worked.binom.get(k).copied().unwrap_or(0.0);
        let size = lay.small;
        let mut labels = Vec::new();
        let place = |v: f64| p.at(kx, v);
        labels.push(
            Label::new(place(v[0]) + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$\binom{{{n}}}{{{k}}} = {orders_text}$ orders"), ORDERS.mix(pal::WHITE, 0.25))
                .or(place(v[0]) + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM)
                .key("orders")
                .leader(place(v[0])),
        );
        labels.push(
            Label::new(place(v[1]) + Vec2::new(10.0, 6.0), Align2::LEFT_TOP, format!(r"one order: ${}$", chance_text(one, pe, n)), ONE_ORDER.mix(pal::WHITE, 0.25))
                .or(place(v[1]) + Vec2::new(-10.0, 6.0), Align2::RIGHT_TOP)
                .key("one")
                .leader(place(v[1])),
        );
        labels.push(
            Label::new(place(v[2]) + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$P(X = {k}) = {}$", num_sig(bar, 3)), TRUTH.mix(pal::WHITE, 0.25))
                .or(place(v[2]) + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM)
                .key("product")
                .leader(place(v[2])),
        );
        // where the two pull against each other
        if !lay.narrow && pe > 0.0 && pe < 1.0 {
            let ratio = pe / (1.0 - pe);
            let text = if (ratio - 1.0).abs() < 1e-9 {
                r"at $p = 1/2$ every order has the same chance: the bars are the orders, scaled".to_string()
            } else {
                format!(r"each success more multiplies the chance of one order by $p/(1-p) = {}$", num_sig(ratio, 2))
            };
            labels.push(Label::new(Vec2::new(max.x - 6.0, max.y - 6.0), Align2::RIGHT_BOTTOM, text, ONE_ORDER.mix(pal::WHITE, 0.4)).or(Vec2::new(max.x - 6.0, min.y + 6.0), Align2::RIGHT_TOP).key("pull"));
        }
        let handle = p.at(kx, p.y[0]);
        self.labels[1].avoid((handle - Vec2::splat(11.0), handle + Vec2::splat(11.0)));
        self.labels[1].place(f, p.rect, size, LEADERS_LOW, labels);
    }

    /// The lower chart as cumulative curves: the binomial's staircase, the pile's, and
    /// what the binomial is set beside, with the greatest gap.
    fn draw_cumulative(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.lower_plot(lay);
        if p.tiny() {
            return;
        }
        let s = self.setup;
        let w = &self.worked;
        let (min, max) = p.rect;
        p.backing(f, if lay.narrow { 34.0 } else { 46.0 }, if lay.narrow { 28.0 } else { 34.0 }, if lay.narrow { 28.0 } else { 50.0 }, 8.0);
        let title = if lay.narrow { r"$P(X \le k)$, added up".to_string() } else { r"the chance of at most $k$ successes, $P(X \le k)$: the bars added up from the left".to_string() };
        if !lay.narrow {
            p.title(f, &title, lay.text);
        }
        let goal_x = self.frozen.unwrap_or(w.x_range);
        self.axes[2].x(f, &p, goal_x, if lay.narrow { "" } else { "$k$" }, lay.small);
        self.axes[3].y(f, &p, [0.0, 1.04], "", lay.small);
        let binom = &self.look.binom;
        p.staircase(f, STAIRS, binom.first(), &binom.cumulative(), 2.4, TRUTH);
        let pile = &self.look.pile;
        let landed = self.pile().rows;
        p.staircase(f, PILE_STAIRS, pile.first(), &pile.cumulative(), 1.6, DATA.a(if landed > 0 { 0.9 } else { 0.0 }));
        let po = &self.look.poisson;
        p.staircase(f, POISSON_STAIRS, po.first(), &po.cumulative(), 2.0, OTHER.a(if s.compare == Compare::Poisson { 0.95 } else { 0.0 }));
        let law = &self.look.law;
        p.staircase(f, LAW_STAIRS, law.first(), &law.cumulative(), 2.0, OTHER.a(if s.way != Way::Independent { 0.95 } else { 0.0 }));
        let (nf, mu, sd) = (self.g(F_N), self.g(F_MU), self.g(F_SD).max(0.0));
        let bell_on = s.compare == Compare::Bell && sd > 1e-9;
        let [a, b] = p.x;
        let cdf = (0..=300).map(|i| {
            let x = a + (b - a) * i as f64 / 300.0;
            (x, if sd > 1e-9 { st::normal_cdf((x - mu) / sd) } else if x >= mu { 1.0 } else { 0.0 })
        });
        p.path_even(f, BELL_CDF, cdf, 300, 2.0, OTHER.a(if bell_on { 0.9 } else { 0.0 }));
        if bell_on {
            // the bell read half a step on, at each count
            let pts: Vec<(f64, f64)> = ((a.max(0.0).ceil() as i64)..=(b.min(nf).floor() as i64)).map(|k| (k as f64, st::normal_cdf((k as f64 + 0.5 - mu) / sd))).collect();
            let unit = p.width() / (b - a).max(1e-9) as f32;
            p.dots(f, DOT_HALF, &pts, if unit >= 8.0 { 6.0 } else { 4.0 }, OTHER.mix(pal::WHITE, 0.2));
        }
        // the greatest gap that matters here: the broken law's, else the comparison's
        let (gap, what) = if s.way != Way::Independent {
            (w.law_gap, "from these tries' law")
        } else {
            match s.compare {
                Compare::Bell => (w.bell, "from the bell"),
                Compare::Poisson => (w.poisson_gap, "from the Poisson"),
                Compare::Nothing => (Gap::NONE, ""),
            }
        };
        let shown = gap.size.is_finite() && gap.size > 0.0;
        let (g0, g1) = if shown { (p.at(gap.at, gap.from), p.at(gap.at, gap.to)) } else { (min, min) };
        let keep = |v: Vec2| v.max(min).min(max);
        plot::line_of(f, GAP, keep(g0), keep(g1), 3.0, ALARM.a(if shown && gap.at >= a && gap.at <= b { 0.95 } else { 0.0 }));
        // the chosen k
        let kx = self.g(F_K);
        let seen = if kx >= a && kx <= b { 0.55 } else { 0.0 };
        plot::line_of(f, KLINE, Vec2::new(p.px_x(kx).max(min.x).min(max.x), min.y), Vec2::new(p.px_x(kx).max(min.x).min(max.x), max.y), 1.0, CHOSEN.a(seen));
        let k = self.k();
        let fk = w.binom_cdf.get(k).copied().unwrap_or(1.0);
        // (the dot on the staircase as drawn, between the counts while k glides)
        let stairs = self.look.binom.cumulative();
        let step = |i: f64| stairs.get((i as i64 - self.look.binom.first()).max(0) as usize).copied().unwrap_or(1.0);
        let fy = step(kx.floor()) + (step(kx.ceil()) - step(kx.floor())) * (kx - kx.floor());
        let away = (p.x[0] - 1e6, 0.0);
        p.dots(f, DOT_K, &[(kx, fy), away, away], 8.0, CHOSEN);
        // the words: the gaps, the rule of thumb
        let size = lay.small;
        let mut lines: Vec<(String, Color)> = Vec::new();
        if shown {
            lines.push((format!("greatest gap {what}: ${}$", two_figures(gap.size)), ALARM.mix(pal::WHITE, 0.3)));
        }
        if s.way == Way::Independent && s.compare == Compare::Bell && sd > 1e-9 {
            lines.push((format!(r"read half a step on (the dots), at the counts: ${}$", two_figures(w.half_step.size)), OTHER.mix(pal::WHITE, 0.3)));
            let rule = if w.rule_passes() { "both at least 5: the rule of thumb passes" } else { "not both at least 5: the rule of thumb fails" };
            let n = s.n as f64;
            lines.push((format!(r"$np = {}$, $n(1-p) = {}$: {rule}", num_short(w.mean, 3), num_short(n - w.mean, 3)), pal::DIM.mix(pal::WHITE, 0.3)));
            if w.below_zero >= 0.001 {
                lines.push((format!(r"the bell puts ${}$ of its chance below 0", two_figures(w.below_zero)), OTHER.mix(pal::WHITE, 0.3)));
            }
        }
        if s.way == Way::Independent && s.compare == Compare::Poisson && w.var > 0.0 {
            lines.push((format!(r"variance: the Poisson's ${}$, the binomial's ${}$", num_short(w.mean, 3), num_short(w.var, 3)), OTHER.mix(pal::WHITE, 0.3)));
        }
        // (at the top left, which a rising staircase leaves free; one line on a phone)
        if lay.narrow {
            lines.truncate(1);
        }
        let mut y = min.y + 8.0;
        for (text, color) in lines {
            let w = f.text_size(&text, size);
            f.caption_px(Vec2::new(min.x + 10.0, y), text, size, color, Align2::LEFT_TOP);
            self.labels[1].avoid((Vec2::new(min.x + 2.0, y - 4.0), Vec2::new(min.x + 18.0 + w.x, y + w.y + 4.0)));
            y += size + 7.0;
        }
        let mut labels = Vec::new();
        labels.push(Label::new(p.at(kx, fy) + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM, format!(r"$P(X \le {k}) = {}$", num_sig(fk, 3)), TRUTH.mix(pal::WHITE, 0.25)).or(p.at(kx, fy) + Vec2::new(10.0, 6.0), Align2::LEFT_TOP).key("cdf"));
        let handle = p.at(kx, p.y[0]);
        self.labels[1].avoid((handle - Vec2::splat(11.0), handle + Vec2::splat(11.0)));
        self.labels[1].place(f, p.rect, size, LEADERS_LOW, labels);
    }

    /// The numbers, in the column at the right (or a line over the buttons on a phone).
    fn draw_numbers(&self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.numbers;
        if max.x - min.x < 60.0 {
            return;
        }
        let s = &self.setup;
        let w = &self.worked;
        let pile = self.pile();
        let size = lay.small;
        if lay.narrow {
            let pile_ratio = (pile.rows >= PILE_MARKS && w.var > 0.0).then(|| num_sig(pile.var / w.var, 2));
            let line = match (s.way, pile_ratio) {
                (Way::Independent, Some(r)) => format!(r"mean ${}$, sd ${}$; the pile's variance ratio ${r}$", num_short(w.mean, 3), num_sig(w.var.sqrt(), 3)),
                (Way::Independent, None) => format!(r"mean ${}$, sd ${}$", num_short(w.mean, 3), num_sig(w.var.sqrt(), 3)),
                (_, Some(r)) => format!(r"variance ratio: these tries ${}$, the pile ${r}$", num_sig(s.ratio(), 2)),
                (_, None) => format!(r"variance ratio: these tries ${}$", num_sig(s.ratio(), 2)),
            };
            f.text_px(min, line, size, pal::TEXT, Align2::LEFT_TOP);
            return;
        }
        let mut lines: Vec<(String, Color)> = vec![
            (format!(r"the binomial, $n = {}$, $p = {}$", s.n, num_short(s.p_eff(), 3)), TRUTH.mix(pal::WHITE, 0.2)),
            (format!(r"mean $np = {}$, sd $\sqrt{{np(1-p)}} = {}$", num_short(w.mean, 3), num_sig(w.var.sqrt(), 3)), pal::TEXT),
            (
                format!(
                    "most likely {}; skewness {}",
                    num_count(w.mode as i64),
                    w.skew.map_or("none".to_string(), |v| num(v, 2))
                ),
                pal::TEXT,
            ),
        ];
        if s.way != Way::Independent {
            lines.push((format!(r"these tries: variance ${}$, ratio ${}$", num_sig(w.law_var, 3), num_sig(s.ratio(), 3)), OTHER.mix(pal::WHITE, 0.2)));
        }
        if pile.rows >= 2 {
            lines.push((format!("the pile: {} rows", num_count(pile.rows)), DATA));
            lines.push((format!("mean {}, sd {}", num_sig(pile.mean, 3), num_sig(pile.var.sqrt(), 3)), ESTIMATE));
            if w.var > 0.0 {
                lines.push((format!(r"variance ratio ${}$", num_sig(pile.var / w.var, 3)), ESTIMATE));
            }
        } else {
            lines.push(("the pile: no rows yet".to_string(), DATA));
        }
        let mut y = min.y;
        for (text, color) in lines {
            f.text_px(Vec2::new(min.x, y), text, size, color, Align2::LEFT_TOP);
            y += size + 6.0;
        }
    }

    /// The lower chart as the spread: the variance np(1 − p) against p for this n (green),
    /// the variance of the tries as they are made (orange), the p of now on each, and the
    /// pile's own variance there (yellow).
    fn draw_spread(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.lower_plot(lay);
        if p.tiny() {
            return;
        }
        let s = self.setup;
        let w = &self.worked;
        p.backing(f, if lay.narrow { 34.0 } else { 46.0 }, if lay.narrow { 28.0 } else { 34.0 }, if lay.narrow { 10.0 } else { 50.0 }, 8.0);
        if !lay.narrow {
            p.title(f, &format!(r"the spread: the variance $np(1-p)$ against $p$, for $n = {}$; each try adds its own $p(1-p)$", s.n), lay.text);
        }
        p.x_axis(f, if lay.narrow { "" } else { "chance of success $p$" }, lay.small);
        self.axes[3].y(f, &p, [0.0, w.v_top], "", lay.small);
        let nf = self.g(F_N);
        p.path_even(f, VARP, (0..=200).map(|i| {
            let x = i as f64 / 200.0;
            (x, nf * x * (1.0 - x))
        }), 240, 2.4, TRUTH);
        let broken = s.way != Way::Independent;
        p.path_even(f, FACTORS, w.spread.iter().enumerate().map(|(i, v)| (i as f64 / 100.0, *v)), 240, 2.0, OTHER.a(if broken { 0.95 } else { 0.0 }));
        let pf = self.g(F_P);
        p.vline(f, MARKS, pf, 1.2, TRUTH.a(0.6), true);
        let law_var = self.g(F_LAW_SD).powi(2);
        let binom_var = nf * pf * (1.0 - pf);
        let pile = self.pile();
        let on = self.g(F_PILE_ON).clamp(0.0, 1.0) as f32;
        let pile_var = self.g(F_PILE_SD).powi(2);
        p.dots(f, DOT_VARP, &[(pf, law_var.min(p.y[1]))], 8.0, OTHER.a(if broken { 1.0 } else { 0.0 }));
        p.dots(f, DOT_FACTORS, &[(pf, pile_var.min(p.y[1]))], 7.0, ESTIMATE.a(on));
        let size = lay.small;
        let mut labels = Vec::new();
        let at = p.at(pf, binom_var);
        let text = format!(r"$p = {}$: variance ${}$, sd ${}$", num_short(s.p_eff(), 3), num_sig(w.var, 3), num_sig(w.var.sqrt(), 3));
        labels.push(Label::new(at + Vec2::new(12.0, -10.0), Align2::LEFT_BOTTOM, text, TRUTH.mix(pal::WHITE, 0.25)).or(at + Vec2::new(-12.0, -10.0), Align2::RIGHT_BOTTOM).key("now").leader(at));
        if !lay.narrow || (pf - 0.5).abs() > 0.2 {
            let top = p.at(0.5, nf * 0.25);
            let text = format!(r"largest at $p = 1/2$: $n/4 = {}$", num_short(s.n as f64 / 4.0, 3));
            labels.push(Label::new(top + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, text, TRUTH).key("top"));
        }
        if broken {
            let at = p.at(pf, law_var.min(p.y[1]));
            labels.push(Label::new(at + Vec2::new(12.0, 8.0), Align2::LEFT_TOP, format!(r"these tries: ${}$", num_sig(w.law_var, 3)), OTHER).or(at + Vec2::new(-12.0, 8.0), Align2::RIGHT_TOP).key("law").leader(at));
        }
        if on > 0.5 {
            let at = p.at(pf, pile_var.min(p.y[1]));
            labels.push(Label::new(at + Vec2::new(-12.0, 8.0), Align2::RIGHT_TOP, format!(r"the pile: ${}$", num_sig(pile.var, 3)), ESTIMATE).or(at + Vec2::new(12.0, 8.0), Align2::LEFT_TOP).key("pile").leader(at));
        }
        self.labels[1].avoid((at - Vec2::splat(11.0), at + Vec2::splat(11.0)));
        self.labels[1].place(f, p.rect, size, LEADERS_LOW, labels);
    }

    /// A key to the colours, in the column at the right.
    fn draw_key(&self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.key;
        if max.x - min.x < 80.0 || max.y - min.y < 60.0 {
            return;
        }
        let size = lay.small;
        let mut entries: Vec<(Color, &str)> = vec![
            (DATA, "a success; the rows' counts and their pile"),
            (TRUTH, r"the binomial: bars, mean $\pm$ sd, the handle of $p$; behind each try, its chance"),
            (ESTIMATE, r"the pile's own mean $\pm$ sd"),
            (OTHER, "set beside it: the bell, the Poisson, or the law of these tries"),
        ];
        match self.lower {
            Lower::Factors => {
                entries.push((ORDERS, r"orders $\binom{n}{k}$"));
                entries.push((ONE_ORDER, r"the chance of one order"));
            }
            Lower::Cumulative => entries.push((ALARM, "the greatest gap")),
            Lower::Spread => {}
        }
        entries.push((CHOSEN, r"the chosen $k$: drag its dot, or click a bar"));
        let mut y = min.y;
        for (color, text) in entries {
            let h = wrapped_px_height(f, max.x - min.x - size - 8.0, text, size);
            if y + h > max.y {
                break;
            }
            plot::fill(f, (Vec2::new(min.x, y + 2.0), Vec2::new(min.x + size - 1.0, y + size + 1.0)), color.a(0.9));
            wrapped_px(f, Vec2::new(min.x + size + 7.0, y), max.x - min.x - size - 8.0, text, size, pal::DIM.mix(pal::WHITE, 0.3));
            y += h + 5.0;
        }
    }
}

/// How the chance of one order is written (markup): as the power it is at one half,
/// (1/2)ⁿ = 1/1024.
fn chance_text(v: f64, p: f64, n: usize) -> String {
    if (p - 0.5).abs() < 1e-12 && n <= 20 {
        return format!("(1/2)^{{{n}}} = 1/{}", 1u64 << n);
    }
    if (p - 0.5).abs() < 1e-12 {
        return format!("(1/2)^{{{n}}} = {}", num_sig(v, 3));
    }
    num_sig(v, 3)
}

/// A small number (a gap, a chance) to two significant figures, as decimals where it is
/// a ten-thousandth or more (0.040, 0.00027), as a power of ten below (markup either way).
fn two_figures(v: f64) -> String {
    if v.is_finite() && (1e-4..1.0).contains(&v.abs()) {
        let lead = v.abs().log10().floor();
        num(v, (1.0 - lead).max(0.0) as usize)
    } else {
        num_sig(v, 2)
    }
}

/// A small filled disc on the screen, over the charts: triangles, which `eidos motion`
/// does not follow (for what comes and goes many at a time, as the falling counts do).
/// (A copy of `plot::blob`, which is private there.)
fn blob(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = f.hud_at(2, at);
    let rim: Vec<Vec3> = (0..10).map(|k| f.hud_at(2, at + Vec2::from_angle(k as f32 * TAU / 10.0) * radius)).collect();
    for k in 0..10 {
        f.dl.tris_alpha.tri(c, rim[k], rim[(k + 1) % 10], color);
    }
}

/// Every kind of line and dot this scene draws, asked for in the same order at the
/// start of every frame.
fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, BRACKETS, COMB, BELL, STAIRS, PILE_STAIRS, POISSON_STAIRS, LAW_STAIRS, BELL_CDF, GAP, FACTORS, KLINE, LEADERS, LEADERS_LOW, SCALE, VARP],
        &[MARKS],
        &[DOT_K, DOT_POISSON, DOT_HALF, DOT_VARP, DOT_FACTORS],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// An experiment as its button sets it up, with its story told to the end.
    fn run(k: usize) -> Bernoulli {
        let mut s = Bernoulli::create();
        s.set_up(k);
        s.finish();
        s
    }

    fn says(k: usize, what: &str) {
        assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
    }

    fn setup(n: usize, p: f64, way: Way) -> Setup {
        Setup { n, p, way, ..DEFAULTS }
    }

    /// P(X = k) is the number of orders times the chance of one order, for tries that
    /// are independent with the same chance; the library's bars are those, and the two
    /// factors as the lower chart draws them multiply to the bar.
    #[test]
    fn each_bar_is_the_orders_times_the_chance_of_one_order() {
        for (n, p) in [(10usize, 0.5), (20, 0.05), (100, 0.5), (100, 0.02), (1, 0.3), (37, 0.71), (200, 0.5)] {
            let pmf = binomial_pmf(n, p);
            assert!(close(pmf.iter().sum::<f64>(), 1.0, 1e-12), "{n} {p}");
            for (k, bar) in pmf.iter().enumerate() {
                // C(n, k) built up as a product, and pᵏ(1 − p)ⁿ⁻ᵏ directly
                let orders = (0..k).fold(1.0f64, |c, i| c * (n - i) as f64 / (i + 1) as f64);
                let one = p.powi(k as i32) * (1.0 - p).powi((n - k) as i32);
                assert!(close(*bar, orders * one, 1e-12 * orders * one + 1e-300), "{n} {p} {k}: {bar} against {}", orders * one);
                let [lo, lone, lbar] = factors(n as f64, p, k as f64);
                assert!(close(10f64.powf(lo), orders, 1e-9 * orders), "{n} {k}");
                assert!(close(10f64.powf(lone), one, 1e-9 * one + 1e-300) && close(lbar, lo + lone, 1e-12));
                if *bar > 1e-300 {
                    assert!(close(10f64.powf(lbar), *bar, 1e-8 * bar), "{n} {p} {k}");
                }
            }
        }
        // the fair coin: 252 orders, each 1/1024
        assert_eq!(10f64.powf(factors(10.0, 0.5, 5.0)[0]).round(), 252.0);
        assert!(close(binomial_pmf(10, 0.5)[5], 252.0 / 1024.0, 1e-14));
        // at the ends of p the chance of an order is 0 or 1, and the curve says −∞ or 0
        assert_eq!(factors(10.0, 0.0, 0.0)[1], 0.0);
        assert_eq!(factors(10.0, 0.0, 3.0)[1], f64::NEG_INFINITY);
        assert!(factors(10.0, 0.5, 11.0).iter().all(|v| v.is_nan()));
    }

    /// The mean np, the variance np(1 − p) (n Bernoulli variances added), the skewness
    /// (1 − 2p)/√(np(1 − p)) and the most likely count, against sums over the bars; and
    /// the mirror: k successes at p are n − k at 1 − p.
    #[test]
    fn the_shape_of_the_binomial() {
        for (n, p) in [(10usize, 0.5), (20, 0.05), (200, 0.05), (100, 0.02), (1, 0.3), (37, 0.71), (20, 0.95)] {
            let pmf = binomial_pmf(n, p);
            let (mean, var, third) = moments(&pmf);
            let (nf, q) = (n as f64, 1.0 - p);
            assert!(close(mean, nf * p, 1e-10) && close(var, nf * p * q, 1e-10), "{n} {p}: {mean} {var}");
            let skew = third / var.powf(1.5);
            let w = Worked::of(&setup(n, p, Way::Independent));
            assert!(close(w.skew.unwrap(), skew, 1e-9) && close(skew, (1.0 - 2.0 * p) / (nf * p * q).sqrt(), 1e-9), "{n} {p}");
            // the most likely count: the whole part of (n + 1)p, at most n
            let tallest = (0..=n).fold(0, |m, k| if pmf[k] > pmf[m] { k } else { m });
            let rule = ((nf + 1.0) * p).floor().min(nf) as usize;
            assert!(rule == tallest || close(pmf[rule], pmf[tallest], 1e-12), "{n} {p}: {rule} against {tallest}");
            let mirror = binomial_pmf(n, 1.0 - p);
            assert!((0..=n).all(|k| close(pmf[k], mirror[n - k], 1e-14)), "{n} {p}");
        }
        // where (n + 1)p is whole, it ties with the count below it
        let pmf = binomial_pmf(9, 0.3);
        assert!(close(pmf[3], pmf[2], 1e-14) && pmf[3] > pmf[4] && pmf[2] > pmf[1]);
        // the variance is largest at one half, and 0 at the ends
        let v = |p: f64| Worked::of(&setup(20, p, Way::Independent)).var;
        assert!(v(0.5) > v(0.49) && v(0.5) > v(0.51) && v(0.0) == 0.0 && v(1.0) == 0.0);
        // the share k/n spreads by √(p(1 − p)/n)
        assert!(close(v(0.3).sqrt() / 20.0, (0.3 * 0.7 / 20.0f64).sqrt(), 1e-12));
    }

    /// Two binomial counts with the same chance add to a binomial; with different chances
    /// the sum has the same mean as the binomial of their average chance and a smaller
    /// variance, np(1 − p) − Σ(pᵢ − p)².
    #[test]
    fn sums_of_binomial_counts() {
        let sum = convolve(&binomial_pmf(7, 0.3), &binomial_pmf(12, 0.3));
        let one = binomial_pmf(19, 0.3);
        assert!(sum.len() == one.len() && sum.iter().zip(&one).all(|(a, b)| close(*a, *b, 1e-14)));
        for (n, p, d) in [(20usize, 0.5, 0.4), (21, 0.3, 0.2), (2, 0.5, 0.5), (1, 0.4, 0.3), (200, 0.1, 0.1)] {
            let s = Setup { d, ..setup(n, p, Way::Unequal) };
            let law = s.law();
            let (mean, var, _) = moments(&law);
            let chances: Vec<f64> = (0..n).map(|j| s.chance_of(j)).collect();
            let spread: f64 = chances.iter().map(|c| (c - p).powi(2)).sum();
            assert!(close(chances.iter().sum::<f64>() / n as f64, p, 1e-12), "{n} {p} {d}");
            assert!(close(mean, n as f64 * p, 1e-10) && close(var, n as f64 * p * (1.0 - p) - spread, 1e-10), "{n} {p} {d}: {var}");
            assert!(close(s.law_moments().1, var, 1e-10));
            assert!(spread == 0.0 || var < n as f64 * p * (1.0 - p));
        }
        // 10 at 0.1 and 10 at 0.9 is not a binomial: one of 20 tries with mean 10 has p = 1/2
        // and variance 5, not 1.8
        let s = Setup { d: 0.4, ..setup(20, 0.5, Way::Unequal) };
        assert!(close(s.law_moments().1, 1.8, 1e-12) && close(s.ratio(), 0.36, 1e-12));
    }

    /// The four broken ways' laws: each adds up to 1, its mean is np, and its variance
    /// (summed over its bars) is the closed form the scene writes: (N − n)/(N − 1) times
    /// the binomial's for the urn, 1 + (n − 1)ρ times for a chance per row, and
    /// 1 + 2 Σ (1 − j/n) rʲ times for tries that stick.
    #[test]
    fn the_laws_of_the_broken_ways() {
        for (n, p) in [(20usize, 0.5), (10, 0.3), (1, 0.5), (2, 0.9), (100, 0.02), (200, 0.5)] {
            for way in Way::ALL {
                for strength in [0.0, 0.2, 0.6, 0.9] {
                    let mut s = setup(n, p, way);
                    match way {
                        Way::Independent => {}
                        Way::Unequal => s.d = strength * 0.5,
                        Way::Urn => s.drawn = strength.max(0.01),
                        Way::PerRow => s.rho = strength,
                        Way::Sticky => s.stick = strength,
                    }
                    let law = s.law();
                    let (mean, var, _) = moments(&law);
                    let (m, v) = s.law_moments();
                    let tag = format!("{way:?} n {n} p {p} strength {strength}");
                    assert!(law.len() == n + 1 && close(law.iter().sum::<f64>(), 1.0, 1e-10), "{tag}");
                    assert!(close(mean, m, 1e-8) && close(mean, n as f64 * s.p_eff(), 1e-8), "{tag}: {mean} {m}");
                    assert!(close(var, v, 1e-8 * v.max(1.0)), "{tag}: {var} against {v}");
                }
            }
        }
        let s = setup(20, 0.5, Way::Urn);
        assert_eq!(s.urn(), (40, 20));
        assert!(close(s.ratio(), 20.0 / 39.0, 1e-12));
        assert!(close(setup(20, 0.5, Way::PerRow).ratio(), 1.0 + 19.0 * 0.2, 1e-12));
        let sticky = Setup { stick: 0.6, ..setup(20, 0.5, Way::Sticky) };
        assert!(close(sticky.ratio(), 3.625_013_710_594_15, 1e-12));
        // the sticking tries: each succeeds with chance p, whatever its place
        let (p, r) = (0.3, 0.6);
        let mut chance = p;
        for _ in 0..30 {
            chance = r * chance + (1.0 - r) * p;
            assert!(close(chance, p, 1e-15));
        }
    }

    /// The rows are made as each way says: the pile of 2 000 rows of each way, under the
    /// experiments' settings, has its law's mean and variance within a few standard
    /// errors; the urn never gives more than its marked balls; a change of p counts the
    /// same tries again, so no row's count falls as p grows.
    #[test]
    fn the_rows_are_made_as_the_ways_say() {
        for way in Way::ALL {
            let mut s = Bernoulli::create();
            s.set_up(5);
            s.setup.way = way;
            s.finish();
            let pile = s.pile();
            let (m, v) = s.setup.law_moments();
            let rows = pile.rows as f64;
            assert_eq!(pile.rows, ROWS);
            assert!((pile.mean - m).abs() < 4.0 * (v / rows).sqrt(), "{way:?}: mean {} against {m}", pile.mean);
            // (the variance of a sample variance, from the law's fourth moment)
            let fourth: f64 = s.worked.law.iter().enumerate().map(|(k, q)| (k as f64 - m).powi(4) * q).sum();
            let se = ((fourth - v * v) / rows).sqrt();
            assert!((pile.var - v).abs() < 4.0 * se, "{way:?}: variance {} against {v} (se {se})", pile.var);
            if way == Way::Urn {
                let (_, marked) = s.setup.urn();
                assert!(s.rows.counts.iter().all(|c| (*c as usize) <= marked));
            }
            // the pile's shares come to the law's bars (a chi-square test)
            let mut chi = 0.0;
            let mut cells = 0;
            for (k, q) in s.worked.law.iter().enumerate() {
                let expect = rows * q;
                if expect >= 5.0 {
                    chi += (pile.shares[k] * rows - expect).powi(2) / expect;
                    cells += 1;
                }
            }
            let limit = Dist::ChiSquare { df: (cells - 1) as f64 }.quantile(0.999);
            assert!(chi < limit, "{way:?}: chi-square {chi} over {cells} cells");
        }
        // the same tries counted again at a larger p: no row's count falls
        let mut s = Bernoulli::create();
        s.finish();
        let before = s.rows.counts.clone();
        s.setup.p = 0.6;
        s.refresh();
        assert!(before.iter().zip(&s.rows.counts).all(|(a, b)| b >= a) && before != s.rows.counts);
    }

    /// The greatest gaps between cumulative curves, against SciPy's binomial, normal and
    /// Poisson; and the rule of thumb beside them.
    #[test]
    fn the_gaps_from_the_bell_and_the_poisson() {
        let w = |n: usize, p: f64| Worked::of(&setup(n, p, Way::Independent));
        // (values from scipy.stats: binom.cdf against norm.cdf and poisson.cdf)
        let cases = [
            (10usize, 0.5, 0.123_05, 0.002_69, 0.093_15),
            (100, 0.5, 0.039_79, 0.000_27, 0.085_41),
            (100, 0.02, 0.176_69, 0.042_78, 0.002_73),
            (100, 0.05, 0.116_00, 0.026_71, 0.007_19),
            (200, 0.02, 0.128_84, 0.031_18, 0.002_96),
            (10, 0.4, 0.133_10, 0.008_84, 0.070_81),
        ];
        for (n, p, bell, half, poisson) in cases {
            let w = w(n, p);
            assert!(close(w.bell.size, bell, 1e-5) && close(w.half_step.size, half, 1e-5) && close(w.poisson_gap.size, poisson, 1e-5), "{n} {p}: {:?} {:?} {:?}", w.bell, w.half_step, w.poisson_gap);
        }
        // a smooth curve is at best half the tallest step from a staircase: here exactly
        let at = w(100, 0.5);
        assert!(close(at.bell.size, 0.5 * at.binom[50], 2e-5), "{} {}", at.bell.size, at.binom[50]);
        assert!(close(w(100, 0.02).below_zero, 0.076_56, 1e-5));
        assert!(w(10, 0.5).rule_passes() && w(100, 0.05).rule_passes() && !w(100, 0.02).rule_passes() && !w(10, 0.4).rule_passes());
        // no spread, no bell
        assert!(w(10, 0.0).bell.size.is_nan() && w(10, 1.0).half_step.size.is_nan());
    }

    /// The numbers each experiment's caption says, from the scene as its button sets it
    /// up and its story told to the end.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // a fair coin: 0.246, 252 orders of 1/1024; the pile of 2 000 settles on the bars
        let s = run(0);
        let w = &s.worked;
        assert_eq!((s.setup.n, s.setup.p, s.k()), (10, 0.5, 5));
        says(0, &format!("one go in four gives it ({})", num(w.binom[5], 3)));
        says(0, &format!("$252/1024 = {}$", num(252.0 / 1024.0, 3)));
        let pile = s.pile();
        let fives = s.rows.counts.iter().filter(|c| **c == 5).count();
        assert_eq!(pile.rows, 2000);
        says(0, &format!("five heads came {fives} times"));
        let settled = count_gap(&cumulative(&pile.shares), &w.binom_cdf);
        assert!(settled.size < 0.02, "{settled:?}");

        // the spread at one half: 5 and 2.24; 1.34 at 0.1, 0.445 at 0.01; one count at the ends
        let s = run(1);
        assert_eq!(s.lower, Lower::Spread);
        says(1, &format!("$np(1-p) = {}$ and the standard deviation {}", num_short(s.worked.var, 3), num(s.worked.var.sqrt(), 2)));
        let sd = |p: f64| Worked::of(&Setup { p, ..s.setup }).var.sqrt();
        says(1, &format!("at $p = 0.1$ the standard deviation is {}, at 0.01 it is {}", num(sd(0.1), 2), num(sd(0.01), 3)));
        assert!(s.worked.spread.iter().all(|v| *v <= s.worked.var + 1e-12));
        for p in [0.0, 1.0] {
            let law = Worked::of(&Setup { p, ..s.setup }).binom;
            assert!(law.iter().filter(|v| **v > 0.0).count() == 1);
        }

        // a rare success: 1 (0.377), 0 (0.358), skewness 0.92 (0.90 in the pile), 0.053, 0.29
        let s = run(2);
        let w = &s.worked;
        assert_eq!((w.mode, s.k()), (1.0, 1));
        says(2, &format!("The most likely count is 1 ({}), with 0 close behind ({})", num(w.binom[1], 3), num(w.binom[0], 3)));
        says(2, &format!("is {} (in these 2 000 rows, {})", num(w.skew.unwrap(), 2), num(s.pile().skew, 2)));
        says(2, &format!("$p/(1-p) = {}$", num(0.05 / 0.95, 3)));
        says(2, &format!("at $n = 200$ it is {}", num(Worked::of(&Setup { n: 200, ..s.setup }).skew.unwrap(), 2)));
        let mirror = Worked::of(&Setup { p: 0.95, ..s.setup }).binom;
        assert!((0..=20).all(|k| close(w.binom[k], mirror[20 - k], 1e-14)));

        // the bell: 0.040, half the tallest bar; 0.00027 with the half-step; the rule passes
        // at n = 10 (0.0027) and at n = 100, p = 0.05 (0.027, ten times as large)
        let s = run(3);
        let w = &s.worked;
        assert_eq!(s.setup.compare, Compare::Bell);
        says(3, &format!("at most {} apart", two_figures(w.bell.size)));
        says(3, &format!("the gap falls to {}", two_figures(w.half_step.size)));
        let ten = Worked::of(&Setup { n: 10, ..s.setup });
        let lean = Worked::of(&Setup { p: 0.05, ..s.setup });
        assert!(w.rule_passes() && ten.rule_passes() && lean.rule_passes());
        says(3, &format!("the half-step is {})", two_figures(ten.half_step.size)));
        says(3, &format!("where it is {}, ten times", two_figures(lean.half_step.size)));
        let times = lean.half_step.size / ten.half_step.size;
        assert!((9.0..11.0).contains(&times), "{times}");

        // rare tries: the rule fails; 0.077 below 0; 0.043 with the half-step; the Poisson 0.0027
        let s = run(4);
        let w = &s.worked;
        assert!(!w.rule_passes());
        says(4, &format!("put {} of its chance below 0", num(w.below_zero, 3)));
        says(4, &format!("misses by {}", two_figures(w.half_step.size)));
        // (an upper bound: rounded up, never down)
        assert!(w.poisson_gap.size > 0.0027 && w.poisson_gap.size <= 0.0028, "{}", w.poisson_gap.size);
        says(4, "never more than 0.0028 away");
        says(4, &format!("$np(1-p) = {}$", num_short(w.var, 3)));

        // two chances: 1.8 against 5, a ratio of 0.36 (0.35 in the pile)
        let s = run(5);
        assert_eq!((s.setup.chance_of(0), s.setup.chance_of(19)), (0.5 - 0.4, 0.5 + 0.4));
        says(5, &format!("$\\sum p_i(1-p_i) = {}$, not $np(1-p) = {}$, a ratio of {}", num_short(s.worked.law_var, 3), num_short(s.worked.var, 3), num(s.setup.ratio(), 2)));
        let pile = s.pile();
        says(5, &format!("(in these 2 000 rows, {})", num(pile.var / s.worked.var, 2)));

        // tries that stick: 3.6 (3.7 in the pile); the urn half drawn 0.51, a chance per row 4.8
        let s = run(6);
        let pile = s.pile();
        says(6, &format!("{} times $np(1-p)$ (in these 2 000 rows, {})", num(s.setup.ratio(), 1), num(pile.var / s.worked.var, 1)));
        let urn = Setup { way: Way::Urn, ..s.setup };
        let row = Setup { way: Way::PerRow, ..s.setup };
        assert_eq!((urn.drawn, row.rho), (0.5, 0.2));
        says(6, &format!("closer ({} times)", num(urn.ratio(), 2)));
        says(6, &format!("wider ({} times)", num(row.ratio(), 1)));
    }

    /// The scene opens as the first experiment sets it up, and its link is then empty.
    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let opened = Bernoulli::create();
        let mut pressed = Bernoulli::create();
        pressed.set_up(1);
        pressed.set_up(OPENING);
        assert_eq!((opened.setup, opened.lower, opened.pick, opened.seed), (pressed.setup, pressed.lower, pressed.pick, pressed.seed));
        assert!(opened.link().is_none());
        // a link carries the state and brings it back
        let mut s = Bernoulli::create();
        s.set_up(6);
        let link = s.link().unwrap();
        let mut back = Bernoulli::create();
        back.open_link(&link);
        assert_eq!((back.setup, back.lower), (s.setup, s.lower), "{link}");
        back.open_link("n=nonsense&p=7&w=what&k=-3");
        assert!(back.setup.p <= 1.0 && back.setup.n >= 1);
    }

    /// Edges: p at 0 and 1, one try, the most tries, every way at its strongest and
    /// weakest: the numbers stay finite and nothing panics.
    #[test]
    fn degenerate_settings_stay_finite() {
        for n in [1usize, 2, 3, 199, 200] {
            for p in [0.0, 1e-9, 0.02, 0.5, 0.999, 1.0] {
                for way in Way::ALL {
                    for strength in [0.0, 1.0] {
                        let mut s = Bernoulli::create();
                        s.setup = Setup { n, p, way, d: strength * 0.5, drawn: strength, rho: strength, stick: strength, compare: Compare::Bell };
                        s.refresh();
                        let tag = format!("{n} {p} {way:?} {strength}");
                        let w = &s.worked;
                        assert!(w.binom.iter().chain(&w.law).chain(&w.poisson).chain(&w.spread).all(|v| v.is_finite() && *v >= 0.0), "{tag}");
                        assert!(close(w.law.iter().sum::<f64>(), 1.0, 1e-9), "{tag}");
                        assert!(w.x_range.iter().chain(&w.log_range).all(|v| v.is_finite()) && w.x_range[1] > w.x_range[0] && w.log_range[1] > w.log_range[0], "{tag}");
                        assert!(w.y_top.is_finite() && w.v_top.is_finite() && w.var.is_finite() && w.law_var.is_finite(), "{tag}");
                        let goal = s.frame_goal(&s.pile());
                        assert!(goal.iter().all(|v| v.is_finite()), "{tag}: {goal:?}");
                        s.story.finish();
                        s.refresh();
                        let pile = s.pile();
                        assert!(pile.shares.iter().all(|v| v.is_finite()) && pile.rows == ROWS, "{tag}");
                        let goal = s.frame_goal(&pile);
                        assert!(goal.iter().all(|v| v.is_finite()), "{tag}: {goal:?}");
                        s.follow(0.016, false);
                        assert!(s.look.frame.shown.iter().all(|v| v.is_finite()), "{tag}");
                    }
                }
            }
        }
        // the gaps where there is no spread: none (not a number), drawn as nothing
        let s = Worked::of(&setup(10, 0.0, Way::Independent));
        assert!(s.bell.size.is_nan() && s.poisson_gap.size == 0.0);
        assert_eq!(Pile::of(&[], 10, 0, 0.5).rows, 0);
        assert!(Pile::of(&[3, 3], 10, 2, 0.0).var == 0.0);
    }

    /// The layout keeps everything in the window and apart, from a phone to a desktop.
    #[test]
    fn the_layout_fits_every_window() {
        for (w, h) in [(1075.0, 1000.0), (1100.0, 700.0), (1600.0, 1000.0), (800.0, 600.0), (390.0, 800.0), (360.0, 640.0), (700.0, 520.0), (300.0, 600.0), (500.0, 400.0), (240.0, 180.0)] {
            let lay = Layout::of(Vec2::new(w, h), 40.0);
            let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= 0.0 && b.x <= w + 0.5 && b.y <= h + 0.5 && a.is_finite() && b.is_finite();
            let apart = |(a, b): Rect, (c, d): Rect| b.x <= c.x || d.x <= a.x || b.y <= c.y || d.y <= a.y;
            assert!(inside(lay.bars), "{w}x{h}: {:?}", lay.bars);
            if lay.compact {
                assert!(inside(lay.grid) && apart(lay.grid, lay.bars));
                continue;
            }
            let buttons: Vec<Rect> = [&lay.ways[..], &lay.compare[..], &lay.views[..], &lay.story[..]].concat();
            let mut boxes: Vec<Rect> = vec![lay.grid, lay.bars, lay.lower, lay.numbers];
            if lay.key.1.y > lay.key.0.y + 2.0 {
                boxes.push(lay.key);
            }
            boxes.extend(buttons);
            for (i, a) in boxes.iter().enumerate() {
                assert!(inside(*a), "{w}x{h}: box {i} {a:?}");
                for b in &boxes[i + 1..] {
                    assert!(apart(*a, *b), "{w}x{h}: {a:?} and {b:?} overlap");
                }
            }
            assert!(lay.bars.1.y - lay.bars.0.y > 120.0 && lay.lower.1.y - lay.lower.0.y > 90.0, "{w}x{h}: {:?} {:?}", lay.bars, lay.lower);
        }
    }

    /// The picture's glides come to rest after a change, and the story's clock at its end.
    #[test]
    fn glides_arrive_and_stop() {
        let mut s = Bernoulli::create();
        s.finish();
        s.follow(0.016, true);
        assert!(!s.look.moving);
        for k in [3, 0, 5, 2, 4, 6, 1] {
            s.set_up(k);
            s.finish();
            let mut frames = 0;
            s.follow(1.0 / 60.0, false);
            while s.look.moving {
                s.follow(1.0 / 60.0, false);
                frames += 1;
                assert!(frames < 400, "experiment {k} still moving");
            }
            assert!(frames > 3, "experiment {k}: {frames}");
        }
        // the story: every row begun, done and landed at its end, and then it rests
        let mut story = Story::new();
        let mut frames = 0;
        while story.advance(1.0 / 60.0) {
            frames += 1;
            assert!(frames < 2000);
        }
        assert!(story.ended() && !story.playing && story.begun() == ROWS && story.landing() == ROWS as f64);
        assert!(((Story::SECONDS + Story::FALL) * 60.0 - frames as f64).abs() < 2.0, "{frames}");
        // each row is done when the clock says, and lands FALL seconds later
        for i in [0usize, 9, 99, 1999] {
            let t = Story::time_of(i);
            assert!(close(Story::done_at(t), (i + 1) as f64, 1e-9), "{i}");
            let at = Story { clock: t + Story::FALL, playing: false };
            assert!(close(at.landing(), (i + 1) as f64, 1e-6) && at.fall(i) >= 1.0 - 1e-9);
        }
        story.click();
        assert!(story.playing && story.clock == 0.0);
    }

    /// The seeds whose piles are typical for every experiment: the measured numbers
    /// within about one standard error of the law's (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore_seeds() {
        for seed in 1..=60u64 {
            let mut line = format!("seed {seed:>3}:");
            let mut worst = 0.0f64;
            for k in 0..TRIALS.len() {
                let mut s = Bernoulli::create();
                s.set_up(k);
                s.seed = seed;
                s.rows = Rows::new(seed);
                s.finish();
                let pile = s.pile();
                let (m, v) = s.setup.law_moments();
                let rows = pile.rows as f64;
                // (the mean's standard error, and the variance's for a count near a bell)
                let zm = (pile.mean - m) / (v / rows).sqrt();
                let zv = (pile.var - v) / (v * (2.0 / rows).sqrt());
                worst = worst.max(zm.abs()).max(zv.abs());
                line += &format!("  {k}: m {:+.1} v {:+.1} r {:.3} sk {:.2}", zm, zv, pile.var / s.worked.var, pile.skew);
            }
            println!("{line}  worst {worst:.2}");
        }
    }
}
