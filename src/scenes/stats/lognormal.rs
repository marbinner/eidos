//! Log-normal: when effects multiply.
//!
//! Start at 1 and multiply by many random factors, each a little above or below 1. The
//! logarithm of the product is the sum of the factors' logarithms, so by the central
//! limit theorem it tends to a bell, and the product to a log-normal distribution: a
//! positive number whose logarithm is normal, with mean μ and standard deviation σ. The
//! scene shows it from five sides, a view each: the products growing, and the
//! log-normal they pile up under ("products"); the curve with its three centres, the
//! peak e^(μ−σ²), the median e^μ and the mean e^(μ+σ²/2), and a sample fitted through its
//! logarithms ("shape"); a bet whose mean grows while its median shrinks ("the bet");
//! its tail on logarithmic axes beside a power law ("the tail"); and a gamma with the
//! same mean and variance ("a look-alike").
//!
//! An axis of values can be linear or logarithmic, and turns from one into the other
//! smoothly ([`Scale`]): what is drawn along it is placed by its share of the way
//! across, a blend of the two.
//!
//! Conventions: μ and σ are the mean and standard deviation of ln X (natural
//! logarithms), as in the library's `Dist::LogNormal` and scipy's `lognorm(s = σ,
//! scale = e^μ)`. The gamma is by shape and rate, mean shape/rate (`Dist::Gamma`).

use super::plot::{self, button, even_row, fill, line_of, Axis, Film, Label, Labels, Plot, Rect, Ticks, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, Law};
use crate::math::stats::{self as stats, normal_cdf, normal_quantile, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "lognormal",
    title: "Log-normal: when effects multiply",
    group: EACH,
    blurb: "Multiply many random factors and the logarithm does the adding: a skewed curve whose mean sits far above its typical value, and a bell again on a logarithmic axis.",
    make: |_| Box::new(LogNormal::create()),
};

/// Products made in a run (and players in the bet).
const PRODUCTS: usize = 2000;
/// Of them, the ones drawn as paths.
const SHOWN: usize = 60;
/// The most factors in a product.
const MOST_STEPS: usize = 100;
/// The one large factor (or its reciprocal), when one dominates.
const BIG: f64 = 4.0;
/// The bet: each round multiplies the stake by one of these, with equal chance.
const WIN: f64 = 1.5;
const LOSE: f64 = 0.6;
const ROUNDS: usize = 100;
/// The sample fitted in the shape view, and the one drawn in the tail view.
const FITTED: usize = 200;
const TAIL_DRAWS: usize = 1000;
/// The share of a distribution in its middle range, and the factor the tail view's fit
/// starts and ends at: where a sample of `TAIL_DRAWS` has its top tenth.
const MIDDLE: f64 = 0.95;
const FIT_FROM: f64 = 0.1;
const FIT_TO: f64 = 1e-3;
/// How far out the wide range of the tail view, and the look-alike's far point, go
/// (chances of exceeding).
const FAR_OUT: f64 = 1e-12;
const FAR_POINT: f64 = 1e-4;
/// The settings' ranges.
const MEDIAN: [f64; 2] = [0.1, 10.0];
const SIGMA: [f64; 2] = [0.1, 2.5];
const SPREAD: [f64; 2] = [0.05, 0.9];

// ----- the mathematics -------------------------------------------------------------------

/// The z of the middle 95 %: 1.96.
fn z_middle() -> f64 {
    normal_quantile(0.5 + MIDDLE / 2.0)
}

/// For a factor drawn evenly from 1 − a to 1 + a: the mean and the variance of its
/// natural logarithm (from ∫ ln u du = u ln u − u and ∫ ln²u du = u ln²u − 2u ln u + 2u).
fn log_moments(a: f64) -> (f64, f64) {
    let (lo, hi) = (1.0 - a, 1.0 + a);
    let first = |u: f64| u * u.ln() - u;
    let second = |u: f64| {
        let l = u.ln();
        u * l * l - 2.0 * u * l + 2.0 * u
    };
    let m = (first(hi) - first(lo)) / (2.0 * a);
    let m2 = (second(hi) - second(lo)) / (2.0 * a);
    (m, (m2 - m * m).max(0.0))
}

/// E[Uᵏ] for U drawn evenly from 1 − a to 1 + a.
fn power_mean(a: f64, k: f64) -> f64 {
    ((1.0 + a).powf(k + 1.0) - (1.0 - a).powf(k + 1.0)) / (2.0 * a * (k + 1.0))
}

/// How the factors of each product are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Factors {
    /// Each between 1 − a and 1 + a, every value equally likely, all independent.
    Small,
    /// The first 4 or 1/4 with equal chance, the others as `Small`'s.
    OneLarge,
    /// One factor between 1 − a and 1 + a, drawn once and used at every step.
    Same,
    /// The bet: 1.5 or 0.6 with equal chance, independent.
    Bet,
}

impl Factors {
    /// The mean and variance of the logarithm of one factor of the independent kinds.
    fn per_step(self, a: f64) -> (f64, f64) {
        match self {
            Factors::Bet => {
                let (w, l) = (WIN.ln(), LOSE.ln());
                (0.5 * (w + l), 0.25 * (w - l) * (w - l))
            }
            _ => log_moments(a),
        }
    }

    /// The mean and variance of ln X after `t` factors, `t` fractional between two
    /// steps as the paths are drawn there (the logarithm the same share of the way from
    /// one step to the next): what the log-normal drawn over the products is matched to.
    fn log_law(self, a: f64, t: f64) -> (f64, f64) {
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let (r, phi) = (t.floor(), t - t.floor());
        let (m, v) = self.per_step(a);
        match self {
            Factors::Small | Factors::Bet => (t * m, (r + phi * phi) * v),
            Factors::Same => (t * m, t * t * v),
            Factors::OneLarge => {
                let big = BIG.ln() * BIG.ln();
                if t <= 1.0 {
                    (0.0, t * t * big)
                } else {
                    ((t - 1.0) * m, big + (r - 1.0 + phi * phi) * v)
                }
            }
        }
    }

    /// The exact mean of the product after `t` whole factors.
    fn mean(self, a: f64, t: usize) -> f64 {
        match self {
            Factors::Small => 1.0,
            Factors::OneLarge if t == 0 => 1.0,
            Factors::OneLarge => 0.5 * (BIG + 1.0 / BIG),
            Factors::Same => power_mean(a, t as f64),
            Factors::Bet => (0.5 * (WIN + LOSE)).powi(t as i32),
        }
    }
}

/// The uniform draws behind a run, step by step (`u[t * PRODUCTS + i]` for factor t + 1
/// of product i): so that a product keeps its first factors when more are asked for,
/// and its paths change shape smoothly as the spread of the factors does.
struct Draws {
    seed: u64,
    u: Vec<f64>,
}

impl Draws {
    fn new(seed: u64) -> Draws {
        let mut rng = Rng::new(seed);
        Draws { seed, u: (0..PRODUCTS * MOST_STEPS).map(|_| stats::unit(&mut rng)).collect() }
    }

    fn get(&self, t: usize, i: usize) -> f64 {
        self.u.get(t * PRODUCTS + i).copied().unwrap_or(0.5)
    }
}

/// The products of a run: the logarithm of each after every step, and the sample's
/// mean, median and share ahead of the start after every step.
struct Run {
    factors: Factors,
    spread: f64,
    steps: usize,
    seed: u64,
    /// ln of product i after t factors: `logs[i * (steps + 1) + t]`.
    logs: Vec<f64>,
    mean: Vec<f64>,
    median: Vec<f64>,
    ahead: Vec<f64>,
    largest: Vec<f64>,
    /// The value axis its chart needs (see [`run_ranges`]).
    ranges: [f64; 3],
}

impl Run {
    fn make(draws: &Draws, factors: Factors, spread: f64, steps: usize) -> Run {
        let steps = steps.clamp(1, MOST_STEPS);
        let a = spread.max(SPREAD[0]).min(SPREAD[1]);
        let factor = |u: f64| (1.0 - a + 2.0 * a * u).ln();
        let width = steps + 1;
        let mut logs = vec![0.0; PRODUCTS * width];
        for i in 0..PRODUCTS {
            let row = &mut logs[i * width..(i + 1) * width];
            let mut sum = 0.0;
            for t in 1..=steps {
                let u = draws.get(t - 1, i);
                sum += match factors {
                    Factors::Small => factor(u),
                    Factors::OneLarge if t == 1 => {
                        if u < 0.5 {
                            BIG.ln()
                        } else {
                            -BIG.ln()
                        }
                    }
                    Factors::OneLarge => factor(u),
                    Factors::Same => factor(draws.get(0, i)),
                    Factors::Bet => {
                        if u < 0.5 {
                            WIN.ln()
                        } else {
                            LOSE.ln()
                        }
                    }
                };
                row[t] = sum;
            }
        }
        let mut run = Run { factors, spread: a, steps, seed: draws.seed, logs, mean: Vec::new(), median: Vec::new(), ahead: Vec::new(), largest: Vec::new(), ranges: [0.0; 3] };
        // (the median through the logarithms: with an even number of products it lies
        // between the two middle ones, and there a bet's stakes, a factor apart, make it
        // their geometric mean rather than a value nearer the larger)
        let mut column = vec![0.0; PRODUCTS];
        for t in 0..=steps {
            for (i, c) in column.iter_mut().enumerate() {
                *c = run.logs[i * width + t];
            }
            run.mean.push(column.iter().map(|l| l.exp()).sum::<f64>() / PRODUCTS as f64);
            run.ahead.push(column.iter().filter(|l| **l > 1e-12).count() as f64 / PRODUCTS as f64);
            column.sort_by(f64::total_cmp);
            run.median.push(stats::quantile_sorted(&column, 0.5).exp());
            run.largest.push(column.last().map_or(1.0, |l| l.exp()));
        }
        run.ranges = run_ranges(&run);
        run
    }

    /// ln of product i after `t` factors (between two steps, that share of the way).
    fn log_at(&self, i: usize, t: f64) -> f64 {
        let width = self.steps + 1;
        let t = if t.is_finite() { t.max(0.0).min(self.steps as f64) } else { 0.0 };
        let r = (t.floor() as usize).min(self.steps);
        let next = (r + 1).min(self.steps);
        let (a, b) = (self.logs[i * width + r], self.logs[i * width + next]);
        a + (b - a) * (t - r as f64)
    }

    /// The products after `t` whole factors.
    fn values(&self, t: usize) -> Vec<f64> {
        let width = self.steps + 1;
        let t = t.min(self.steps);
        (0..PRODUCTS).map(|i| self.logs[i * width + t].exp()).collect()
    }

    /// The log-normal matched to the products' logarithms after `t` factors.
    fn matched(&self, t: f64) -> Dist {
        let (m, v) = self.factors.log_law(self.spread, t);
        Dist::LogNormal { mu: m, sigma: v.sqrt() }
    }

    /// The log-normal drawn over the products at step `t` of the film: the matched one at
    /// each whole step, and between two its μ and σ² the same share of the way from the
    /// one to the next (so that the curve moves at an even pace, where the matched law of
    /// the paths drawn between two steps would speed up and slow down at every step);
    /// before the first step the first step's, fading in.
    fn drawn(&self, t: f64) -> Dist {
        let t = if t.is_finite() { t.max(1.0).min(self.steps as f64) } else { 1.0 };
        let r = t.floor();
        let (m0, v0) = self.factors.log_law(self.spread, r);
        let (m1, v1) = self.factors.log_law(self.spread, (r + 1.0).min(self.steps as f64));
        let share = t - r;
        Dist::LogNormal { mu: m0 + (m1 - m0) * share, sigma: (v0 + (v1 - v0) * share).sqrt() }
    }

    #[cfg(test)]
    /// The largest gap between the share of the products at or below a value and the
    /// matched log-normal's chance of that (the Kolmogorov distance), after all the
    /// factors.
    fn gap(&self) -> f64 {
        let law = self.matched(self.steps as f64);
        let mut v = self.values(self.steps);
        v.sort_by(f64::total_cmp);
        let n = v.len() as f64;
        v.iter().enumerate().map(|(i, x)| {
            let c = Law::cdf(&law, *x);
            (c - i as f64 / n).abs().max((c - (i + 1) as f64 / n).abs())
        }).fold(0.0, f64::max)
    }
}

/// The bet, exactly: after `t` rounds the stake is 1.5ᵏ 0.6ᵗ⁻ᵏ for k wins, k binomial.
fn bet_stake(t: usize, k: usize) -> f64 {
    WIN.powi(k as i32) * LOSE.powi(t as i32 - k as i32)
}

/// The median stake after `t` rounds: the stake of the median number of wins (for an
/// even t exactly 0.9^(t/2); for an odd one any stake between the two middle ones is a
/// median, and this is the lower).
fn bet_median(t: usize) -> f64 {
    let k = Law::median(&Dist::Binomial { n: t as u32, p: 0.5 });
    bet_stake(t, k.max(0.0) as usize)
}

/// The least number of wins in `t` rounds that leaves a player ahead of the start.
fn wins_ahead(t: usize) -> usize {
    // 1.5ᵏ 0.6ᵗ⁻ᵏ > 1 when k > t ln(1/0.6) / ln(1.5/0.6)
    let edge = t as f64 * (1.0 / LOSE).ln() / (WIN / LOSE).ln();
    edge.floor() as usize + 1
}

/// The chance of being ahead of the start after `t` rounds.
fn bet_ahead(t: usize) -> f64 {
    let k = wins_ahead(t);
    if k > t {
        return 0.0;
    }
    Law::survival(&Dist::Binomial { n: t as u32, p: 0.5 }, k as f64 - 1.0)
}

/// The share of the mean stake after `t` rounds carried by players with at least `k`
/// wins, and the chance of being such a player.
fn bet_carried(t: usize, k: usize) -> (f64, f64) {
    let law = Dist::Binomial { n: t as u32, p: 0.5 };
    let mean = (0.5 * (WIN + LOSE)).powi(t as i32);
    let mut share = 0.0;
    for j in k..=t {
        share += Law::density(&law, j as f64) * bet_stake(t, j);
    }
    (share / mean, Law::survival(&law, k as f64 - 1.0))
}

/// The log-normal with median e^μ and σ.
fn law_of(mu: f64, sigma: f64) -> Dist {
    Dist::LogNormal { mu, sigma }
}

/// Its peak, median and mean.
fn centres(mu: f64, sigma: f64) -> [f64; 3] {
    [(mu - sigma * sigma).exp(), mu.exp(), (mu + 0.5 * sigma * sigma).exp()]
}

/// A power law fitted to the log-normal's chance of exceeding x on logarithmic axes,
/// by least squares over the x where that chance runs from `FIT_FROM` down to
/// `FIT_TO`: log₁₀ P(X > x) ≈ c − α log₁₀ x. Also the largest distance between the two
/// there, in factors (10 to the largest gap in log₁₀).
#[derive(Clone, Copy, Debug, PartialEq)]
struct PowerFit {
    alpha: f64,
    c: f64,
    from: f64,
    to: f64,
    worst: f64,
}

impl PowerFit {
    fn of(law: &Dist) -> PowerFit {
        let (from, to) = (law.upper_quantile(FIT_FROM), law.upper_quantile(FIT_TO));
        let n = 400;
        let pts: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let lx = from.log10() + (to.log10() - from.log10()) * i as f64 / (n - 1) as f64;
                (lx, Law::survival(law, 10f64.powf(lx)).log10())
            })
            .collect();
        let (mx, my) = (pts.iter().map(|p| p.0).sum::<f64>() / n as f64, pts.iter().map(|p| p.1).sum::<f64>() / n as f64);
        let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let sxx: f64 = pts.iter().map(|p| (p.0 - mx) * (p.0 - mx)).sum();
        let slope = sxy / sxx;
        let c = my - slope * mx;
        let worst = pts.iter().map(|p| (p.1 - (c + slope * p.0)).abs()).fold(0.0, f64::max);
        PowerFit { alpha: -slope, c, from, to, worst: 10f64.powf(worst) }
    }

    /// Its chance of exceeding x.
    fn survival(&self, x: f64) -> f64 {
        10f64.powf(self.c - self.alpha * x.log10())
    }
}

/// The gamma with the log-normal's mean and variance: shape 1/(e^{σ²} − 1), rate the
/// shape over the mean.
fn gamma_twin(mu: f64, sigma: f64) -> Dist {
    let law = law_of(mu, sigma);
    let (m, v) = (Law::mean(&law).unwrap_or(f64::NAN), Law::variance(&law).unwrap_or(f64::NAN));
    Dist::Gamma { shape: m * m / v, rate: m / v }
}

/// How alike the log-normal and its gamma twin are: the largest gap between their
/// densities, the share of area they have in common (1 less the total variation
/// distance), and the point beyond which the log-normal puts `FAR_POINT` with both
/// chances there. Costs a few quadratures: worked out when σ changes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Twins {
    mu: f64,
    sigma: f64,
    gamma: Dist,
    gap: f64,
    shared: f64,
    far: f64,
    chances: [f64; 2],
}

impl Twins {
    fn of(mu: f64, sigma: f64) -> Twins {
        let (ln, gamma) = (law_of(mu, sigma), gamma_twin(mu, sigma));
        let far = ln.upper_quantile(FAR_POINT);
        let top = ln.upper_quantile(1e-14).max(gamma.upper_quantile(1e-14));
        let gap = (0..=4000).map(|i| top * i as f64 / 4000.0).map(|x| (Law::density(&ln, x) - Law::density(&gamma, x)).abs()).filter(|g| g.is_finite()).fold(0.0, f64::max);
        // the shared area, split where the two cross (found on a fine grid)
        let diff = |x: f64| Law::density(&ln, x) - Law::density(&gamma, x);
        let mut cuts = vec![0.0];
        let n = 4000;
        for i in 1..n {
            let (a, b) = (top * (i - 1) as f64 / n as f64, top * i as f64 / n as f64);
            if a > 0.0 && diff(a).signum() != diff(b).signum() {
                if let Some(r) = laws::find_root(diff, a, b) {
                    cuts.push(r);
                }
            }
        }
        cuts.push(f64::INFINITY);
        let shared = laws::integrate_pieces(|x| Law::density(&ln, x).min(Law::density(&gamma, x)), &cuts);
        Twins { mu, sigma, gamma, gap, shared, far, chances: [Law::survival(&ln, far), Law::survival(&gamma, far)] }
    }
}

/// What a sample fitted through its logarithms gives: the mean m and standard deviation
/// s of the logarithms, e^m (an estimate of the median), e^(m + s²/2) (of the mean),
/// and the sample's own average.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    m: f64,
    s: f64,
    median: f64,
    mean: f64,
    average: f64,
}

impl Fit {
    fn of(values: &[f64]) -> Fit {
        let logs: Vec<f64> = values.iter().map(|v| v.ln()).collect();
        let (m, s) = (stats::mean(&logs), stats::sd(&logs));
        Fit { m, s, median: m.exp(), mean: (m + 0.5 * s * s).exp(), average: stats::mean(values) }
    }
}

/// Standard normal draws, from a seed: a sample of any log-normal is e^(μ + σz) for
/// these z, so that it moves with the handles instead of being drawn again.
fn normals(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| stats::normal(&mut rng)).collect()
}

// ----- an axis that turns from linear to logarithmic -------------------------------------

/// Where values go along an axis: the share of the way across (0 at one end, 1 at the
/// other) for a linear range of values, for a logarithmic one (in log₁₀), and on the
/// way from the one to the other, a blend of the two (`s` from 0, linear, to 1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scale {
    lin: [f64; 2],
    log: [f64; 2],
    s: f64,
}

impl Scale {
    fn frac(&self, x: f64) -> f64 {
        let a = (x - self.lin[0]) / (self.lin[1] - self.lin[0]);
        if self.s <= 0.0 {
            return a;
        }
        let b = if x > 0.0 { (x.log10() - self.log[0]) / (self.log[1] - self.log[0]) } else { f64::NEG_INFINITY };
        if self.s >= 1.0 {
            b
        } else {
            (1.0 - self.s) * a + self.s * b
        }
    }

    /// How fast the share grows with the value there: a density per unit of x divided
    /// by this is a density per share of the axis, what a chart along it draws.
    fn slope(&self, x: f64) -> f64 {
        let a = 1.0 / (self.lin[1] - self.lin[0]);
        if self.s <= 0.0 {
            return a;
        }
        let b = if x > 0.0 { 1.0 / (x * std::f64::consts::LN_10 * (self.log[1] - self.log[0])) } else { f64::INFINITY };
        (1.0 - self.s) * a + self.s * b
    }

    /// The value at a share of the way across (what `frac` gives it). Between the two
    /// kinds of axis, by halving (the share grows with the value).
    fn value(&self, frac: f64) -> f64 {
        if !frac.is_finite() {
            return f64::NAN;
        }
        if self.s <= 0.0 {
            return self.lin[0] + frac * (self.lin[1] - self.lin[0]);
        }
        if self.s >= 1.0 {
            return 10f64.powf(self.log[0] + frac * (self.log[1] - self.log[0]));
        }
        let (mut lo, mut hi) = (-300.0f64, 300.0f64);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if self.frac(10f64.powf(mid)) < frac {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        10f64.powf(0.5 * (lo + hi))
    }
}

// ----- the experiments -------------------------------------------------------------------

/// What the picture shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pane {
    Products,
    Shape,
    Bet,
    Tail,
    LookAlike,
}

const PANES: [Pane; 5] = [Pane::Products, Pane::Shape, Pane::Bet, Pane::Tail, Pane::LookAlike];

impl Pane {
    fn word(self) -> &'static str {
        match self {
            Pane::Products => "products",
            Pane::Shape => "shape",
            Pane::Bet => "the bet",
            Pane::Tail => "the tail",
            Pane::LookAlike => "a look-alike",
        }
    }

    /// Whether its values run along an axis that can be linear or logarithmic.
    fn turns(self) -> bool {
        matches!(self, Pane::Products | Pane::Shape | Pane::Bet)
    }
}

/// One of the "things to try": every setting its lesson depends on.
struct Trial {
    button: &'static str,
    caption: &'static str,
    pane: Pane,
    log: bool,
    /// The products: how their factors are drawn, how many, how far from 1.
    factors: Factors,
    steps: usize,
    spread: f64,
    /// The log-normal of the shape, the tail and the look-alike.
    mu: f64,
    sigma: f64,
    /// The shape: a sample fitted. The tail: the wide range.
    fitted: bool,
    far: bool,
}

/// The seed of the products and of the bet's players (and, with these added, of the
/// fitted sample and of the tail's: the tail's is one of thirty tried whose top tenth
/// is as close to the curve as is usual for a thousand draws, not one of the few that
/// stray far, or crowd several draws into one place, and so look like a fault).
const SEED: u64 = 1;
const FIT_SEED: u64 = 500;
const TAIL_SEED: u64 = 2003;

const TRIALS: [Trial; 7] = [
    Trial {
        button: "multiply thirty factors",
        caption: r"2 000 products, each of 30 random factors between 0.7 and 1.3 (any value between them equally likely), multiplied in one at a time. Each factor averages 1, and so does each product: the mean (green) stays at 1, and the average of these 2 000 (yellow) ends near it, at 0.96. But the typical product shrinks: their median ends at 0.61. On this linear axis a few run far ahead (17 end above the chart, the largest at 13.2), and beside the chart the products pile up under a curve with a long tail upwards: the log-normal.",
        pane: Pane::Products,
        log: false,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 1.0,
        fitted: false,
        far: false,
    },
    Trial {
        button: "on a logarithmic axis",
        caption: r"The same products on a logarithmic axis, where equal steps are equal factors. The paths spread as an even fan, and beside them the products pile up in a bell: the logarithm of a product is the sum of 30 logarithms, and sums tend to a bell. A factor averages 1, but its logarithm averages $-0.015$ (a gain of 30 % and a loss of 30 % make $1.3 \times 0.7 = 0.91$), so the bell drifts down: $\mu = -0.46$ after 30 factors, and $\sigma = 0.97$. Worked out exactly, the chance of a product lying below any value is within 0.004 of the log-normal's.",
        pane: Pane::Products,
        log: true,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 1.0,
        fitted: false,
        far: false,
    },
    Trial {
        button: "three centres come apart",
        caption: r"The log-normal with median 1 and $\sigma = 1$. Its three centres come apart: the peak at $e^{\mu - \sigma^2} = 0.37$, the median at $e^\mu = 1$, the mean at $e^{\mu + \sigma^2/2} = 1.65$; 69 % of the values lie below the mean. The mean over the median is $e^{\sigma^2/2}$: 1.13 at $\sigma = 0.5$, 1.65 at 1, 7.39 at 2 (drag the dot at the right end of the shading). The spread goes by factors: the middle 95 % runs from the median divided by $e^{1.96\sigma} = 7.10$ to the median times 7.10.",
        pane: Pane::Shape,
        log: false,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 1.0,
        fitted: false,
        far: false,
    },
    Trial {
        button: "the bet",
        caption: r"Each round multiplies a stake by 1.5 or by 0.6, with equal chance. The average factor is 1.05, so the mean stake (green) grows 5 % a round, to 131.5 after 100 rounds. But the typical factor is $\sqrt{1.5 \times 0.6} = 0.949$, so the median shrinks about 5 % a round, to 0.0052; only 13.6 % of players end ahead of where they started. Two thirds of the mean comes from players with 70 wins or more, about 1 in 25 000. Of these 2 000 none won more than 67 rounds, and their average stake (yellow) ends at 32, a quarter of the mean.",
        pane: Pane::Bet,
        log: true,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 1.0,
        fitted: false,
        far: false,
    },
    Trial {
        button: "the median, mistaken for the mean",
        caption: r"200 draws (cyan) from the log-normal with median 1 and $\sigma = 1$, fitted the usual way: the mean $m$ and the spread $s$ of their logarithms estimate $\mu$ and $\sigma$; here $m = 0.05$ and $s = 1.02$. Then $e^m = 1.05$ lands by the median, 1, not by the mean, 1.65: it estimates the median. The mean needs the factor $e^{s^2/2}$: $e^{m + s^2/2} = 1.76$. The draws' own average is 1.73.",
        pane: Pane::Shape,
        log: false,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 1.0,
        fitted: true,
        far: false,
    },
    Trial {
        button: "a power law, for a while",
        caption: r"The chance of exceeding $x$ when $\sigma = 2$, on logarithmic axes. Where a sample of 1 000 has its top tenth ($x$ from 13 to 483, shaded), the green curve stays within a factor of 1.28 of a straight line, the power law $P(X > x) \propto x^{-1.27}$ (orange). A power law that steep has an infinite variance; the log-normal has every moment. Click “far beyond”: further out the curve bends down and away, and where its chance is $10^{-12}$ the power law's is $5.6 \times 10^{-8}$.",
        pane: Pane::Tail,
        log: true,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 2.0,
        fitted: false,
        far: false,
    },
    Trial {
        button: "the same mean and variance, another tail",
        caption: r"The log-normal with $\sigma = 0.5$ (and median 1) and the gamma with the same mean, 1.13, and variance, 0.365: shape 3.52 and rate 3.11. Their densities are never more than 0.16 apart and have 93 % of their area in common. Their tails are not alike: beyond $x = 6.42$, where the log-normal puts 1 in 10 000, the gamma puts 1.4 in a million, 73 times less.",
        pane: Pane::LookAlike,
        log: false,
        factors: Factors::Small,
        steps: 30,
        spread: 0.3,
        mu: 0.0,
        sigma: 0.5,
        fitted: false,
        far: false,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

// ----- the scene ---------------------------------------------------------------------------

/// Two eases one after the other, `tau` seconds each, coming exactly to rest: as
/// [`plot::Glide`] has them, but slower, for the turn of an axis from linear to
/// logarithmic, which is the lesson and should be seen happening.
#[derive(Clone, Copy, Debug, Default)]
struct Slow {
    between: f64,
    shown: f64,
}

impl Slow {
    fn follow(&mut self, goal: f64, dt: f32, tau: f32) -> bool {
        let k = 1.0 - (-(dt.max(0.0) / tau) as f64).exp();
        self.between += (goal - self.between) * k;
        self.shown += (self.between - self.shown) * k;
        if (goal - self.between).abs() < 1e-3 && (goal - self.shown).abs() < 1e-3 {
            self.snap(goal);
            return false;
        }
        true
    }

    fn snap(&mut self, goal: f64) {
        (self.between, self.shown) = (goal, goal);
    }
}

/// What the side chart counts at a step (the products in each bin, or the bet's stakes
/// and how many players hold each), kept while the step, the axis and the run stay as
/// they are: a picture at rest is not counted again in every frame.
#[derive(Default)]
struct Counted {
    key: Vec<u64>,
    counts: Vec<usize>,
    groups: Vec<(f64, usize)>,
}

/// The picture as drawn, gliding to what the settings say.
#[derive(Default)]
struct Look {
    /// The value axis: 0 linear, 1 logarithmic, between on the way.
    turn: Slow,
    /// The log-normal drawn (μ, σ), and the one the ranges of the charts are set by:
    /// the same but while a handle is held, when the ranges stay put.
    law: plot::Glide,
    anchor: plot::Glide,
    /// The ranges of a run's chart: the linear top, the logarithmic bottom and top.
    run: plot::Glide,
    /// How far the side chart reaches across (the curve's widest point and a quarter, or the
    /// bet's largest share), gliding for the bet.
    side: plot::Glide,
    /// The tail's chart: log₁₀ of its x range, and of its lowest chance.
    tail: plot::Glide,
    moving: bool,
}

pub struct LogNormal {
    pane: Pane,
    /// The value axis logarithmic (as asked for: the picture turns to it).
    log_axis: bool,
    factors: Factors,
    steps: usize,
    spread: f64,
    draws: Draws,
    run: Run,
    bet_draws: Draws,
    bet: Run,
    /// The films of the products and of the bet.
    film: Film,
    bet_film: Film,
    /// The log-normal of the shape, the tail and the look-alike.
    mu: f64,
    sigma: f64,
    fitted: bool,
    far: bool,
    /// Standard normal draws: the fitted sample, and the tail's (sorted).
    fit_z: Vec<f64>,
    tail_z: Vec<f64>,
    fit_seed: u64,
    /// The look-alike's comparison, worked out for (μ, σ) when they change.
    twins: Option<Twins>,
    look: Look,
    /// The labels of the main chart, of the side chart, and of the strip.
    labels: [Labels; 3],
    /// The axes of steps and of the tail's and the look-alike's charts.
    axes: [Axis; 6],
    /// The canvas and view last drawn (a new one is drawn at once, without gliding).
    canvas: Option<(Vec2, Pane)>,
    held: Option<u32>,
    side: Counted,
}

impl LogNormal {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> LogNormal {
        let draws = Draws::new(SEED);
        let bet_draws = Draws::new(SEED);
        let run = Run::make(&draws, Factors::Small, 0.3, 30);
        let bet = Run::make(&bet_draws, Factors::Bet, 0.0, ROUNDS);
        let mut tail_z = normals(SEED.wrapping_add(TAIL_SEED), TAIL_DRAWS);
        tail_z.sort_by(f64::total_cmp);
        let mut s = LogNormal {
            pane: Pane::Products,
            log_axis: false,
            factors: Factors::Small,
            steps: 30,
            spread: 0.3,
            draws,
            run,
            bet_draws,
            bet,
            film: Film::default(),
            bet_film: Film::default(),
            mu: 0.0,
            sigma: 1.0,
            fitted: false,
            far: false,
            fit_z: normals(SEED.wrapping_add(FIT_SEED), FITTED),
            tail_z,
            fit_seed: SEED.wrapping_add(FIT_SEED),
            twins: None,
            look: Look::default(),
            labels: Default::default(),
            axes: Default::default(),
            canvas: None,
            held: None,
            side: Counted::default(),
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k.min(TRIALS.len() - 1)];
        self.pane = t.pane;
        self.log_axis = t.log;
        self.mu = t.mu;
        self.sigma = t.sigma;
        self.fitted = t.fitted;
        self.far = t.far;
        if self.fit_seed != SEED.wrapping_add(FIT_SEED) {
            self.fit_seed = SEED.wrapping_add(FIT_SEED);
            self.fit_z = normals(self.fit_seed, FITTED);
        }
        if self.draws.seed != SEED {
            self.draws = Draws::new(SEED);
        }
        if self.bet_draws.seed != SEED {
            self.bet_draws = Draws::new(SEED);
            self.bet = Run::make(&self.bet_draws, Factors::Bet, 0.0, ROUNDS);
        }
        self.set_products(t.factors, t.spread, t.steps);
        match t.pane {
            Pane::Products => {
                self.film = Film::new(self.steps as f64, film_seconds(self.steps));
                self.film.play();
            }
            Pane::Bet => {
                self.bet_film = Film::new(ROUNDS as f64, film_seconds(ROUNDS));
                self.bet_film.play();
            }
            _ => {}
        }
        self.held = None;
    }

    /// New settings for the products: made again (from the same draws, so that each
    /// product keeps what it can), shown whole unless the film is playing.
    fn set_products(&mut self, factors: Factors, spread: f64, steps: usize) {
        let spread = spread.max(SPREAD[0]).min(SPREAD[1]);
        let steps = steps.clamp(1, MOST_STEPS);
        let same = self.run.factors == factors && self.run.spread == spread && self.run.steps == steps && self.run.seed == self.draws.seed;
        (self.factors, self.spread, self.steps) = (factors, spread, steps);
        if !same {
            self.run = Run::make(&self.draws, factors, spread, steps);
        }
        if self.film.end() != steps as f64 {
            let playing = self.film.playing;
            let ended = self.film.ended();
            self.film = Film::new(steps as f64, film_seconds(steps));
            if playing {
                self.film.play();
            } else if ended || !playing {
                self.film.seek(steps as f64);
            }
        }
    }

    /// Products from new draws.
    fn new_draws(&mut self) {
        self.draws = Draws::new(self.draws.seed.wrapping_add(1));
        self.run = Run::make(&self.draws, self.factors, self.spread, self.steps);
        self.film.restart();
    }

    /// Players from new draws.
    fn new_players(&mut self) {
        self.bet_draws = Draws::new(self.bet_draws.seed.wrapping_add(1));
        self.bet = Run::make(&self.bet_draws, Factors::Bet, 0.0, ROUNDS);
        self.bet_film.restart();
    }

    /// A new fitted sample.
    fn new_sample(&mut self) {
        self.fit_seed = self.fit_seed.wrapping_add(1);
        self.fit_z = normals(self.fit_seed, FITTED);
    }

    /// The fitted sample as it is for the log-normal set.
    fn fitted_sample(&self, mu: f64, sigma: f64) -> Vec<f64> {
        self.fit_z.iter().map(|z| (mu + sigma * z).exp()).collect()
    }

    /// The look-alike's comparison for the log-normal set (worked out once for each).
    fn twins(&mut self) -> Twins {
        match self.twins {
            Some(t) if t.mu == self.mu && t.sigma == self.sigma => t,
            _ => {
                let t = Twins::of(self.mu, self.sigma);
                self.twins = Some(t);
                t
            }
        }
    }

    fn set_law(&mut self, mu: f64, sigma: f64) {
        if mu.is_finite() {
            self.mu = mu.max(MEDIAN[0].ln()).min(MEDIAN[1].ln());
        }
        if sigma.is_finite() {
            self.sigma = sigma.max(SIGMA[0]).min(SIGMA[1]);
        }
    }
}

/// How long a film of so many steps plays: the first ones slowly enough to follow.
fn film_seconds(steps: usize) -> f64 {
    1.5 + (steps as f64).sqrt()
}

// ----- where everything goes ---------------------------------------------------------------

/// The buttons over the picture, in order: the views, then the view's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tool {
    Linear,
    Logarithmic,
    Film,
    NewDraws,
    Fit,
    Near,
    Far,
}

impl Tool {
    /// Its words (the film's button says what it will do; the widest of those is the
    /// one its room is made for).
    fn word(self) -> &'static str {
        match self {
            Tool::Linear => "linear",
            Tool::Logarithmic => "logarithmic",
            Tool::Film => "▶ again",
            Tool::NewDraws => "new draws",
            Tool::Fit => "fit a sample",
            Tool::Near => "the sample's range",
            Tool::Far => "far beyond",
        }
    }
}

fn tools_of(pane: Pane) -> &'static [Tool] {
    match pane {
        Pane::Products | Pane::Bet => &[Tool::Linear, Tool::Logarithmic, Tool::Film, Tool::NewDraws],
        Pane::Shape => &[Tool::Linear, Tool::Logarithmic, Tool::Fit],
        Pane::Tail => &[Tool::Near, Tool::Far],
        Pane::LookAlike => &[],
    }
}

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Text sizes: words, small print.
    text: f32,
    small: f32,
    tabs: Vec<Rect>,
    tools: Vec<(Tool, Rect)>,
    /// The main chart and the second one (each the rectangle its data fills: titles,
    /// axis names and numbers go round it), and the strip of the fitted sample.
    a: Rect,
    b: Rect,
    strip: Rect,
    /// Too small a canvas for the charts.
    compact: bool,
}

const NOWHERE: Rect = (Vec2::ZERO, Vec2::ZERO);

impl Layout {
    fn of(view: Vec2, inset: f32, which: Pane, fitted: bool) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 640.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 12.0) };
        let side = if narrow { 8.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let h = if narrow { 24.0 } else { 26.0 };
        let gap = if narrow { 4.0 } else { 6.0 };
        let tools = tools_of(which);
        // the tabs from the left and the view's buttons from the right, on one row if
        // they fit, else on two
        let width = |w: &str| text_width(w, small) + 18.0;
        let tabs_w: f32 = PANES.iter().map(|v| width(v.word()) + gap).sum::<f32>() - gap;
        let tools_w: f32 = tools.iter().map(|t| width(t.word()) + gap).sum::<f32>() - gap;
        let one_row = !narrow && tabs_w + 24.0 + tools_w <= view.x - 2.0 * side;
        let tabs: Vec<Rect> = if narrow {
            even_row(PANES.len(), side, view.x - side, top, h, gap)
        } else {
            let mut x = side;
            PANES
                .iter()
                .map(|v| {
                    let r = (Vec2::new(x, top), Vec2::new(x + width(v.word()), top + h));
                    x += width(v.word()) + gap;
                    r
                })
                .collect()
        };
        let tools_y = if one_row { top } else { top + h + gap };
        let placed: Vec<(Tool, Rect)> = if tools.is_empty() {
            Vec::new()
        } else if narrow {
            tools.iter().copied().zip(even_row(tools.len(), side, view.x - side, tools_y, h, gap)).collect()
        } else {
            let mut x = view.x - side - tools_w;
            tools
                .iter()
                .map(|t| {
                    let r = (Vec2::new(x, tools_y), Vec2::new(x + width(t.word()), tools_y + h));
                    x += width(t.word()) + gap;
                    (*t, r)
                })
                .collect()
        };
        let head_end = if one_row || tools.is_empty() { top + h } else { tools_y + h };
        // the charts: a title and an axis's name above each, its numbers and name below
        let above = if narrow { 38.0 } else { 46.0 };
        let below = if narrow { 34.0 } else { 40.0 };
        let chart_top = head_end + above;
        let bottom = view.y - below - if narrow { 4.0 } else { 8.0 };
        let left = if narrow { 44.0 } else { 54.0 };
        let (a, b, strip) = match which {
            Pane::Products | Pane::Bet => {
                let bw = ((view.x - 2.0 * side) * 0.27).max(84.0).min(300.0);
                let a = (Vec2::new(side + left, chart_top), Vec2::new(view.x - side - bw - if narrow { 10.0 } else { 18.0 }, bottom));
                let b = (Vec2::new(view.x - side - bw, chart_top), Vec2::new(view.x - side - 4.0, bottom));
                (a, b, NOWHERE)
            }
            Pane::Shape => {
                let strip_h = if fitted { if narrow { 90.0 } else { 100.0 } } else { 0.0 };
                let a_bottom = bottom - if fitted { strip_h + 12.0 } else { 0.0 };
                let a = (Vec2::new(side + 14.0, chart_top), Vec2::new(view.x - side - 6.0, a_bottom));
                let strip = if fitted { (Vec2::new(a.0.x, a_bottom + below + 6.0), Vec2::new(a.1.x, a_bottom + below + 6.0 + strip_h)) } else { NOWHERE };
                (a, NOWHERE, strip)
            }
            Pane::Tail => ((Vec2::new(side + left, chart_top), Vec2::new(view.x - side - 10.0, bottom)), NOWHERE, NOWHERE),
            Pane::LookAlike => {
                let wide = view.x >= 720.0 && view.x > 1.15 * (view.y - chart_top);
                if wide {
                    let mid = 0.5 * (side + view.x - side);
                    let a = (Vec2::new(side + left, chart_top), Vec2::new(mid - 18.0, bottom));
                    let b = (Vec2::new(mid + left, chart_top), Vec2::new(view.x - side - 10.0, bottom));
                    (a, b, NOWHERE)
                } else {
                    let mid = 0.5 * (chart_top + bottom);
                    let a = (Vec2::new(side + left, chart_top), Vec2::new(view.x - side - 10.0, mid - below * 0.5 - 4.0));
                    let b = (Vec2::new(side + left, mid + below * 0.5 + above - 4.0), Vec2::new(view.x - side - 10.0, bottom));
                    (a, b, NOWHERE)
                }
            }
        };
        let small_rect = |r: Rect| r != NOWHERE && (r.1.y - r.0.y < 60.0 || r.1.x - r.0.x < 60.0);
        let compact = small_rect(a) || small_rect(b) || a.1.y - a.0.y < 60.0;
        Layout { view, narrow, text, small, tabs, tools: placed, a, b, strip, compact }
    }
}

// ----- an axis of values, turning ---------------------------------------------------------

/// Kinds of line of this scene's own (see `plot::apart`): the paths of the products, the
/// lines of their mean and median, the curves of the distributions, the ticks of a value
/// axis (their number changes with its range), the leaders of labels, and marks.
const PATHS: u8 = OWN;
const LINES: u8 = OWN + 1;
const CURVE: u8 = OWN + 2;
const TICKS: u8 = OWN + 3;
const LEADERS: u8 = OWN + 4;
const SPOTS: u8 = OWN + 5;

/// Which side of a chart a value axis runs along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Bottom,
    Left,
}

/// The axis of values along one side of `p`, whose range in that direction is the
/// share of the way across (0 to 1) that `scale` puts each value at: the round values
/// of the linear range, seen as much as the axis is still linear, and the powers of ten
/// (with 2 and 5 between where there is room) of the logarithmic one, seen as much as it
/// has become logarithmic; each at its place on the axis as it is now. The ticks are
/// those of `goal`'s ranges (the ones the axis is gliding to), so that they do not change
/// while it glides. Every tick is drawn in every frame (unseen beyond the chart, or
/// where its number would run into the last), so that what `eidos motion` follows keeps
/// its count while the axis turns.
#[allow(clippy::too_many_arguments)]
fn value_axis(f: &mut Frame, p: &Plot, scale: &Scale, goal: &Scale, side: Side, name: &str, size: f32) {
    if p.tiny() {
        return;
    }
    let (min, max) = p.rect;
    let across = side == Side::Bottom;
    if across {
        line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
    } else {
        line_of(f, AXES, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(0.8));
    }
    let pixels = if across { p.width() } else { p.height() };
    let lin_seen = (1.0 - scale.s).clamp(0.0, 1.0) as f32;
    let log_seen = scale.s.clamp(0.0, 1.0) as f32;
    let mut ticks: Vec<(f64, Option<String>, f32)> = Vec::new();
    let lin = Ticks::of(goal.lin[0], goal.lin[1], if across { pixels } else { pixels * 1.6 });
    ticks.extend(lin.values().map(|v| (v, Some(lin.label(v)), lin_seen)));
    let powers = goal.log[0] < -3.05 || goal.log[1] > 4.05;
    let apart = if across { 46.0 } else { size + 9.0 };
    for t in plot::log_ticks(goal.log[0], goal.log[1], pixels, apart) {
        ticks.push((10f64.powf(t.at), t.named.then(|| plot::log_name(t.at, powers)), log_seen));
    }
    // where the last number of each set ends, so that the next does not run into it
    let mut clear = [if across { f32::NEG_INFINITY } else { f32::INFINITY }; 2];
    let lin_count = lin.values().count();
    for (k, (v, text, seen)) in ticks.into_iter().enumerate() {
        let set = (k >= lin_count) as usize;
        let fr = scale.frac(v);
        let along = if across { p.px_x(fr) } else { p.px_y(fr) };
        let (lo, hi) = if across { (min.x, max.x) } else { (min.y, max.y) };
        let inside = along.is_finite() && along >= lo - 0.5 && along <= hi + 0.5;
        let at = if along.is_finite() { along.max(lo).min(hi) } else { lo };
        let seen = if inside { seen } else { 0.0 };
        let long = if text.is_some() { 4.0 } else { 2.0 };
        let (a, b, label) = if across {
            (Vec2::new(at, max.y), Vec2::new(at, max.y + long), Vec2::new(at, max.y + 6.0))
        } else {
            (Vec2::new(min.x - long, at), Vec2::new(min.x, at), Vec2::new(min.x - 6.0, at))
        };
        line_of(f, TICKS, a, b, 1.0, pal::DIM.a(0.8 * seen));
        if let Some(text) = text {
            let fits = if across {
                let half = 0.5 * f.text_size(&text, size).x;
                let fits = at - half >= clear[set] + 4.0;
                if fits && seen > 0.0 {
                    clear[set] = at + half;
                }
                fits
            } else {
                let fits = at <= clear[set] - (size + 2.0);
                if fits && seen > 0.0 {
                    clear[set] = at;
                }
                fits
            };
            let align = if across { Align2::CENTER_TOP } else { Align2::RIGHT_CENTER };
            f.text_px(label, text, size, pal::DIM.a(if fits { seen } else { 0.0 }), align);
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

/// Values to draw a curve through along a value axis: evenly spread on its linear range
/// and on its logarithmic one, so that the curve is fine wherever the axis is between
/// the two. Rising.
fn grid(scale: &Scale, n: usize) -> Vec<f64> {
    let mut xs = Vec::with_capacity(2 * n + 2);
    let [a, b] = scale.lin;
    xs.extend((0..=n).map(|i| a + (b - a) * i as f64 / n as f64).filter(|x| *x >= 0.0));
    let [c, d] = scale.log;
    xs.extend((0..=n).map(|i| 10f64.powf(c + (d - c) * i as f64 / n as f64)));
    xs.retain(|x| x.is_finite() && *x >= 0.0);
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    xs
}

/// The area under a curve given as points (x, y) in a chart's units, rising in x,
/// between x = `from` and `to`, down to 0: shaded in `color`.
fn shade_under(f: &mut Frame, p: &Plot, pts: &[(f64, f64)], from: f64, to: f64, color: Color) {
    if !(from.is_finite() && to.is_finite()) || p.tiny() {
        return;
    }
    let (a, b) = (from.max(p.x[0]), to.min(p.x[1]));
    if b <= a {
        return;
    }
    let (top, bottom) = (p.rect.0.y, p.rect.1.y);
    let floor = p.px_y(0.0).max(top).min(bottom);
    let y_at = |x: f64| -> f64 {
        // (straight between the two points either side)
        let i = pts.partition_point(|q| q.0 < x);
        match (i.checked_sub(1).and_then(|j| pts.get(j)), pts.get(i)) {
            (Some(l), Some(r)) if r.0 > l.0 => l.1 + (r.1 - l.1) * (x - l.0) / (r.0 - l.0),
            (_, Some(r)) => r.1,
            (Some(l), None) => l.1,
            _ => 0.0,
        }
    };
    let mut xs: Vec<f64> = vec![a];
    xs.extend(pts.iter().map(|q| q.0).filter(|x| *x > a && *x < b));
    xs.push(b);
    let column = |x: f64| {
        let y = y_at(x);
        Vec2::new(p.px_x(x), if y.is_finite() { p.px_y(y).max(top).min(bottom) } else { floor })
    };
    let mut last = column(a);
    for &x in &xs[1..] {
        let next = column(x);
        let c = [Vec2::new(last.x, floor), last, next, Vec2::new(next.x, floor)].map(|q| f.hud_at(1, q));
        f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
        last = next;
    }
}

// ----- the ranges of the charts -------------------------------------------------------------

/// The value axis of a run's chart: up to where 99 % of the products end on a linear
/// axis (and at least to the start, 1), and on a logarithmic one from the lowest to the
/// highest product but one in a thousand, the start and the mean taken in. As
/// [linear top, log₁₀ bottom, log₁₀ top].
fn run_ranges(run: &Run) -> [f64; 3] {
    let mut last = run.values(run.steps);
    last.sort_by(f64::total_cmp);
    let q = |p: f64| stats::quantile_sorted(&last, p);
    let mean = run.factors.mean(run.spread, run.steps);
    let top = q(0.99).max(1.0) * 1.08;
    let lo = q(0.001).min(1.0).min(run.median.iter().copied().fold(1.0, f64::min)).log10() - 0.2;
    let hi = q(0.999).max(1.0).max(mean).log10() + 0.2;
    [top, lo, hi.max(lo + 0.5)]
}

/// The value axis of the shape: from 0 to a quarter beyond the top of the middle 95 %
/// on a linear axis, and 3.5 σ either side of μ on a logarithmic one.
fn shape_scale(mu: f64, sigma: f64, s: f64) -> Scale {
    let hi = (mu + z_middle() * sigma).exp() * 1.25;
    let reach = 3.5 * sigma / std::f64::consts::LN_10;
    let centre = mu / std::f64::consts::LN_10;
    Scale { lin: [0.0, hi], log: [centre - reach, centre + reach], s }
}

/// The tail's chart, in log₁₀ of x and of the chance of exceeding it: x from a little
/// below the median to where the chance is a third of the fit's end (or, far out, of
/// `FAR_OUT`), and the chance down to the same.
fn tail_ranges(mu: f64, sigma: f64, far: bool) -> [f64; 3] {
    let law = law_of(mu, sigma);
    let end = if far { FAR_OUT } else { FIT_TO } / 3.0;
    let x0 = (mu - 0.3 * sigma).exp().log10();
    let x1 = Law::upper_quantile(&law, end).log10();
    [x0, x1.max(x0 + 0.3), end.log10()]
}

impl Scene for LogNormal {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        let film = match self.pane {
            Pane::Products => self.film.playing,
            Pane::Bet => self.bet_film.playing,
            _ => false,
        };
        film || self.look.moving || self.held.is_some()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("buttons over the picture: click    in \"shape\", the green dots on the axis: drag the median and the spread")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn frame(&mut self, f: &mut Frame) {
        let lay = Layout::of(f.view_size(), f.top_inset, self.pane, self.fitted);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, PATHS, LINES, CURVE, TICKS, LEADERS, SPOTS], &[MARKS], &[0, 1, 2]);
        if !tiny && !lay.compact {
            self.head(f, &lay);
        }
        // (a film plays only while it is shown)
        match self.pane {
            Pane::Products => {
                self.film.advance(f.dt);
            }
            Pane::Bet => {
                self.bet_film.advance(f.dt);
            }
            _ => {}
        }
        let snap = self.canvas != Some((lay.view, self.pane)) || self.look.law.shown.is_empty();
        if snap && !tiny {
            self.canvas = Some((lay.view, self.pane));
        }
        self.follow(f.real_dt, snap);
        // (after the glides, so that a handle is drawn where the chart drawn in this frame
        // puts it; what it is dragged to is drawn at once)
        if !tiny && !lay.compact && self.pane == Pane::Shape {
            self.handles(f, &lay);
            if self.held.is_some() {
                self.look.law.snap(&[self.mu as f32, self.sigma as f32]);
            }
        } else {
            self.held = None;
        }
        if tiny {
            return;
        }
        if lay.compact {
            self.draw_compact(f, &lay);
            return;
        }
        let gliding = match self.pane {
            Pane::Products | Pane::Bet => self.draw_paths(f, &lay, snap),
            Pane::Shape => self.draw_shape(f, &lay),
            Pane::Tail => self.draw_tail(f, &lay),
            Pane::LookAlike => self.draw_twins(f, &lay),
        };
        self.look.moving |= gliding;
    }
}

impl LogNormal {
    /// Show another view (its film as it was; one that has not been played is shown
    /// whole).
    fn show(&mut self, pane: Pane) {
        if pane == self.pane {
            return;
        }
        self.pane = pane;
        self.held = None;
        if pane == Pane::Bet && self.bet_film.share() == 0.0 && !self.bet_film.playing {
            self.bet_film = Film::new(ROUNDS as f64, film_seconds(ROUNDS));
            self.bet_film.seek(ROUNDS as f64);
        }
    }

    /// The buttons over the picture: the views, and the view's own.
    fn head(&mut self, f: &mut Frame, lay: &Layout) {
        for (k, r) in lay.tabs.iter().enumerate() {
            if button(f, *r, PANES[k].word(), lay.small, self.pane == PANES[k]) {
                self.show(PANES[k]);
            }
        }
        let bet = self.pane == Pane::Bet;
        for (tool, r) in lay.tools.clone() {
            let film = if bet { &self.bet_film } else { &self.film };
            let (word, on) = match tool {
                Tool::Linear => ("linear", !self.log_axis),
                Tool::Logarithmic => ("logarithmic", self.log_axis),
                Tool::Film => (film.word(), film.playing),
                Tool::NewDraws => (if bet { "new players" } else { "new draws" }, false),
                Tool::Fit => ("fit a sample", self.fitted),
                Tool::Near => ("the sample's range", !self.far),
                Tool::Far => ("far beyond", self.far),
            };
            if button(f, r, word, lay.small, on) {
                match tool {
                    Tool::Linear => self.log_axis = false,
                    Tool::Logarithmic => self.log_axis = true,
                    Tool::Film if bet => self.bet_film.click(),
                    Tool::Film => self.film.click(),
                    Tool::NewDraws if bet => self.new_players(),
                    Tool::NewDraws => self.new_draws(),
                    Tool::Fit => self.fitted = !self.fitted,
                    Tool::Near => self.far = false,
                    Tool::Far => self.far = true,
                }
            }
        }
    }

    /// Bring the picture `dt` seconds nearer to the settings (at once with `snap`).
    fn follow(&mut self, dt: f32, snap: bool) {
        let dt = if snap { 1e6 } else { dt };
        let goal = if self.log_axis { 1.0 } else { 0.0 };
        let mut moving = if snap {
            self.look.turn.snap(goal);
            false
        } else {
            self.look.turn.follow(goal, dt, 0.16)
        };
        let law = [self.mu as f32, self.sigma as f32];
        if self.held.is_some() {
            // (the law drawn where the hand puts it, the charts' ranges where they were)
            self.look.law.snap(&law);
            if self.look.anchor.shown.is_empty() {
                self.look.anchor.snap(&law);
            }
        } else {
            moving |= self.look.law.follow(&law, dt, false);
            moving |= self.look.anchor.follow(&law, dt, false);
        }
        let run = if self.pane == Pane::Bet { &self.bet } else { &self.run };
        let ranges = run.ranges.map(|v| v as f32);
        moving |= self.look.run.follow(&ranges, dt, false);
        let tail = tail_ranges(self.mu, self.sigma, self.far).map(|v| v as f32);
        moving |= self.look.tail.follow(&tail, dt, false);
        if snap {
            for glide in [&mut self.look.law, &mut self.look.anchor, &mut self.look.run, &mut self.look.tail] {
                let to = glide.shown.clone();
                glide.snap(&to);
            }
            moving = false;
        }
        self.look.moving = moving;
    }

    /// The log-normal as drawn (μ, σ), and as the charts' ranges are set by it.
    fn law_shown(&self) -> (f64, f64) {
        (self.look.law.get(0) as f64, self.look.law.get(1).max(SIGMA[0] as f32 * 0.5) as f64)
    }

    fn anchor(&self) -> (f64, f64) {
        (self.look.anchor.get(0) as f64, self.look.anchor.get(1).max(SIGMA[0] as f32 * 0.5) as f64)
    }

    /// The value axis of a run's chart, as drawn and as it is going to be.
    fn run_scales(&self) -> (Scale, Scale) {
        let r = &self.look.run;
        let shown = Scale { lin: [0.0, r.get(0) as f64], log: [r.get(1) as f64, r.get(2) as f64], s: self.look.turn.shown };
        let run = if self.pane == Pane::Bet { &self.bet } else { &self.run };
        let [top, lo, hi] = run.ranges;
        (shown, Scale { lin: [0.0, top], log: [lo, hi], s: shown.s })
    }

    /// The shape's chart: its value axis as drawn (and as it is going to be), and the
    /// curve's points in the chart's units (the share across, the density per share).
    fn shape_plot(&self, lay: &Layout) -> (Plot, Scale, Scale, Vec<(f64, f64)>) {
        let (mu, sigma) = self.law_shown();
        let (amu, asigma) = self.anchor();
        let s = self.look.turn.shown;
        let scale = shape_scale(amu, asigma, s);
        let goal = if self.held.is_some() { scale } else { shape_scale(self.mu, self.sigma, s) };
        let law = law_of(mu, sigma);
        let pts: Vec<(f64, f64)> = grid(&scale, 300).into_iter().map(|x| (scale.frac(x), Law::density(&law, x) / scale.slope(x))).collect();
        let top = pts.iter().filter(|p| p.0 >= 0.0 && p.0 <= 1.0 && p.1.is_finite()).map(|p| p.1).fold(0.0, f64::max);
        let top = if top > 0.0 { top * 1.22 } else { 1.0 };
        (Plot::new(lay.a, [0.0, 1.0], [0.0, top]), scale, goal, pts)
    }

    /// The shape's handles: the median and the top of the middle 95 %, on the axis.
    fn handles(&mut self, f: &mut Frame, lay: &Layout) {
        let (p, scale, _, _) = self.shape_plot(lay);
        let z = z_middle();
        let (median, hi) = (self.mu.exp(), (self.mu + z * self.sigma).exp());
        let mut held = None;
        if let Some((to, _)) = p.handle(f, 1, scale.frac(median), 0.0, TRUTH) {
            held = Some(1);
            let m = scale.value(to);
            if m.is_finite() && m > 0.0 {
                self.set_law(m.ln(), self.sigma);
            }
        }
        if let Some((to, _)) = p.handle(f, 2, scale.frac(hi), 0.0, TRUTH) {
            held = Some(2);
            let x = scale.value(to);
            let sigma = if x.is_finite() && x > median { (x / median).ln() / z } else { SIGMA[0] };
            self.set_law(self.mu, sigma);
        }
        if f.handles.dragging() && held.is_none() && self.held.is_some() {
            held = self.held;
        }
        if !f.handles.dragging() {
            held = None;
        }
        self.held = held;
    }
}

// ----- the pictures -------------------------------------------------------------------------

/// A number for a label: three figures, four from 100 to 10 000 (131.5, not 132).
fn sig(v: f64) -> String {
    num_sig(v, if (100.0..10_000.0).contains(&v.abs()) { 4 } else { 3 })
}

/// The point a line through `pts` (one a step) has reached at step `t`.
fn tip(pts: &[(f64, f64)], t: f64) -> (f64, f64) {
    let Some(last) = pts.len().checked_sub(1) else { return (0.0, 0.0) };
    let t = if t.is_finite() { t.max(0.0).min(last as f64) } else { 0.0 };
    let r = (t.floor() as usize).min(last);
    let (a, b) = (pts[r], pts[(r + 1).min(last)]);
    (t, a.1 + (b.1 - a.1) * (t - r as f64))
}

impl LogNormal {
    /// The products (or the bet's players): their paths, the mean, their average and
    /// their median over the steps, and beside them where they are at the step shown.
    /// Returns whether a label or the side chart is still gliding.
    fn draw_paths(&mut self, f: &mut Frame, lay: &Layout, snap: bool) -> bool {
        let bet = self.pane == Pane::Bet;
        let (scale, goal) = self.run_scales();
        let (run, film) = if bet { (&self.bet, &self.bet_film) } else { (&self.run, &self.film) };
        let t = film.at();
        let steps = run.steps;
        let width = steps + 1;
        let whole = (t + 1e-9).floor().max(0.0).min(steps as f64) as usize;
        let size = lay.small - 1.0;
        let pa = Plot::new(lay.a, [0.0, steps as f64], [0.0, 1.0]);
        let (a, b) = (lay.a, lay.b);
        hud_panel(f, Vec2::new(a.0.x - if lay.narrow { 42.0 } else { 52.0 }, a.0.y - if lay.narrow { 36.0 } else { 44.0 }), Vec2::new(b.1.x + 4.0, a.1.y + if lay.narrow { 32.0 } else { 38.0 }));
        // what the chart is
        let n = num_count(PRODUCTS);
        let title = match (bet, lay.narrow) {
            (true, false) => format!(r"{n} players: each round multiplies a stake by $1.5$ or by $0.6$, with equal chance ({SHOWN} drawn)"),
            (true, true) => format!(r"{n} players, $\times 1.5$ or $\times 0.6$ a round"),
            (false, false) => format!(
                r"{n} products of {} factors, {}, multiplied in one at a time ({SHOWN} drawn)",
                steps,
                factors_words(self.factors, self.spread)
            ),
            (false, true) => format!("{n} products of {steps} factors"),
        };
        f.text_px(Vec2::new(a.0.x - if lay.narrow { 40.0 } else { 50.0 }, a.0.y - if lay.narrow { 20.0 } else { 26.0 }), title, lay.text - 1.0, pal::TEXT, Align2::LEFT_BOTTOM);
        self.axes[0].x(f, &pa, [0.0, steps as f64], if bet { "rounds played" } else { "factors multiplied in" }, size);
        value_axis(f, &pa, &scale, &goal, Side::Left, if bet { "stake" } else { "product" }, size);
        // the start, 1
        let one = scale.frac(1.0);
        let start = |f: &mut Frame, p: &Plot| {
            let y = p.px_y(one).max(p.rect.0.y).min(p.rect.1.y);
            plot::dashed_of(f, MARKS, Vec2::new(p.rect.0.x, y), Vec2::new(p.rect.1.x, y), 1.0, pal::DIM.a(0.55));
        };
        start(f, &pa);
        // the paths, as far as the film has come
        for i in 0..SHOWN {
            let pts: Vec<(f64, f64)> = (0..width).map(|k| (k as f64, scale.frac(run.logs[i * width + k].exp()))).collect();
            pa.reveal(f, PATHS, &pts, t, false, (2 * width).clamp(48, 200), 1.0, DATA.a(0.3));
        }
        let mean: Vec<(f64, f64)> = (0..width).map(|k| (k as f64, scale.frac(run.factors.mean(run.spread, k)))).collect();
        let average: Vec<(f64, f64)> = (0..width).map(|k| (k as f64, scale.frac(run.mean[k]))).collect();
        let median: Vec<(f64, f64)> = (0..width).map(|k| (k as f64, scale.frac(run.median[k]))).collect();
        pa.reveal(f, LINES, &mean, t, false, 200, 2.4, TRUTH);
        pa.reveal(f, LINES, &average, t, false, 200, 2.0, ESTIMATE);
        pa.reveal(f, LINES, &median, t, false, 200, 1.6, ESTIMATE.a(0.65));
        // how many are above the chart, on a linear axis
        let above = if bet || scale.s >= 1.0 {
            0
        } else {
            let edge = scale.value(1.0).ln();
            (0..PRODUCTS).filter(|i| run.logs[i * width + whole] > edge).count()
        };
        let note = if bet {
            format!(
                "after {whole} rounds: {} % of these players are ahead of the start (exactly, {} %)",
                num(100.0 * run.ahead[whole.min(steps)], 1),
                num(100.0 * bet_ahead(whole), 1)
            )
        } else if above > 0 {
            let largest = run.largest[whole];
            format!("{} above the top of the chart (the largest is ${}$)", num_count(above), num_sig(largest, 3))
        } else {
            String::new()
        };
        if !note.is_empty() && !lay.narrow {
            f.text_px(Vec2::new(a.1.x, a.0.y - 6.0), note, size, pal::DIM, Align2::RIGHT_BOTTOM);
        }
        // the labels at the tips
        let tips = [tip(&mean, t), tip(&average, t), tip(&median, t)].map(|(x, y)| pa.at(x, y.max(-0.02).min(1.02)));
        let k = whole.min(steps);
        let (m, av, me) = (run.factors.mean(run.spread, k), run.mean[k], run.median[k]);
        let words = if lay.narrow {
            [format!("mean ${}$", sig(m)), format!("their average ${}$", sig(av)), format!("their median ${}$", sig(me))]
        } else {
            [format!("mean ${}$", sig(m)), format!("average of these {n}: ${}$", sig(av)), format!("median of these {n}: ${}$", sig(me))]
        };
        let colors = [TRUTH, ESTIMATE, ESTIMATE];
        let keys = ["mean", "average", "median"];
        let labels: Vec<Label> = (0..3)
            .map(|i| {
                Label::new(tips[i] + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, words[i].clone(), colors[i]).or(tips[i] + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).key(keys[i])
            })
            .collect();
        let mut gliding = self.labels[0].place(f, pa.rect, size, LEADERS, labels);
        // beside the chart: where they are at the step shown. Its reach across: for the
        // products the log-normal's widest point and a quarter (it moves as evenly as the
        // curve does; a bar of a few products that stands out beyond it is cut), for the
        // bet the binomial's largest share at the last whole round, gliding
        let curve: Vec<(f64, f64)> = if bet {
            Vec::new()
        } else {
            let law = self.run.drawn(t);
            grid(&scale, 240).into_iter().map(|x| (Law::density(&law, x) / scale.slope(x), scale.frac(x))).collect()
        };
        let reach = if bet {
            let law = Dist::Binomial { n: whole.max(1) as u32, p: 0.5 };
            Law::density(&law, (whole.max(1) / 2) as f64) * 1.15
        } else {
            curve.iter().filter(|q| q.1 >= 0.0 && q.1 <= 1.0 && q.0.is_finite()).map(|q| q.0).fold(0.0, f64::max) * 1.25
        };
        let reach = if reach > 0.0 && reach.is_finite() { reach } else { 1.0 };
        let moving = if snap || !bet {
            self.look.side.snap(&[reach as f32]);
            false
        } else {
            self.look.side.follow(&[reach as f32], f.real_dt, false)
        };
        let pb_top = self.look.side.get(0).max(1e-6) as f64;
        let pb = Plot::new(lay.b, [0.0, pb_top], [0.0, 1.0]);
        let step_words = if bet { format!("after {whole} rounds") } else { format!("after {whole} factors") };
        f.text_px(Vec2::new(b.0.x, b.0.y - 6.0), step_words, size, pal::DIM, Align2::LEFT_BOTTOM);
        line_of(f, AXES, Vec2::new(b.0.x, b.1.y), b.1, 1.0, pal::DIM.a(0.8));
        line_of(f, AXES, b.0, Vec2::new(b.0.x, b.1.y), 1.0, pal::DIM.a(0.8));
        f.text_px(Vec2::new((b.0.x + b.1.x) * 0.5, b.1.y + 6.0), if bet { "how many" } else { "how many there" }, size, pal::DIM, Align2::CENTER_TOP);
        start(f, &pb);
        let bins = if lay.narrow { 30 } else { 44 };
        let key = vec![
            bet as u64,
            t.to_bits(),
            scale.lin[1].to_bits(),
            scale.log[0].to_bits(),
            scale.log[1].to_bits(),
            scale.s.to_bits(),
            run.seed,
            run.steps as u64,
            run.spread.to_bits(),
            run.factors as u64,
            bins as u64,
        ];
        if self.side.key != key {
            let side = &mut self.side;
            side.key = key;
            let mut now: Vec<f64> = (0..PRODUCTS).map(|i| run.log_at(i, t)).collect();
            side.counts = vec![0; bins];
            side.groups.clear();
            if bet {
                now.sort_by(f64::total_cmp);
                for l in now {
                    match side.groups.last_mut() {
                        Some(g) if (l - g.0).abs() < 1e-9 => g.1 += 1,
                        _ => side.groups.push((l, 1)),
                    }
                }
            } else {
                for l in now {
                    let fr = scale.frac(l.exp());
                    if (0.0..1.0).contains(&fr) {
                        side.counts[((fr * bins as f64) as usize).min(bins - 1)] += 1;
                    }
                }
            }
        }
        if bet {
            self.draw_levels(f, &pb, &scale);
        } else {
            if let Some(at) = self.draw_histogram(f, &pb, &scale, &curve, t) {
                let words = if lay.narrow {
                    "log-normal".to_string()
                } else {
                    let law = self.run.matched(t.floor().max(1.0));
                    let (mu, sigma) = match law {
                        Dist::LogNormal { mu, sigma } => (mu, sigma),
                        _ => (0.0, 0.0),
                    };
                    format!(r"log-normal, $\mu = {}$, $\sigma = {}$", num(mu, 2), num(sigma, 2))
                };
                let label = Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, words, TRUTH).or(at + Vec2::new(6.0, 4.0), Align2::LEFT_TOP).leader(at).key("curve");
                gliding |= self.labels[1].place(f, pb.rect, size, LEADERS, vec![label]);
            } else {
                // (none until the curve is in: a label kept unseen in a corner meanwhile
                // would glide from there across the chart when it came in)
                gliding |= self.labels[1].place(f, pb.rect, size, LEADERS, Vec::new());
            }
        }
        gliding || moving
    }

    /// The products at step `t` as a histogram on its side (the bins equally tall on the
    /// screen, the bars a density per share of the axis), and over it the log-normal
    /// drawn for them, given as points (density per share, share). Returns where the
    /// curve's label goes.
    fn draw_histogram(&self, f: &mut Frame, p: &Plot, scale: &Scale, pts: &[(f64, f64)], t: f64) -> Option<Vec2> {
        let counts = &self.side.counts;
        let bins = counts.len().max(1);
        let per = bins as f64 / PRODUCTS as f64;
        let x0 = p.px_x(0.0);
        for (k, c) in counts.iter().enumerate() {
            let h = *c as f64 * per;
            if *c > 0 {
                let (y0, y1) = (p.px_y((k + 1) as f64 / bins as f64), p.px_y(k as f64 / bins as f64));
                let x1 = p.px_x(h).min(p.rect.1.x);
                let gap = if y1 - y0 > 4.0 { 0.5 } else { 0.0 };
                fill(f, (Vec2::new(x0, y0 + gap), Vec2::new(x1.max(x0 + 0.5), y1 - gap)), DATA.a(0.45));
            }
        }
        // the log-normal drawn for them, fading in over the first step
        let seen = t.min(1.0) as f32;
        p.path_even(f, CURVE, pts.iter().copied(), 240, 2.0, TRUTH.a(seen));
        // its label on it at its median (which moves as smoothly as the curve does)
        let law = self.run.drawn(t);
        let median = Law::median(&law);
        let (x, y) = (Law::density(&law, median) / scale.slope(median), scale.frac(median));
        (seen > 0.5 && x.is_finite() && y.is_finite()).then(|| p.at(x.min(p.x[1]), y.max(0.0).min(1.0)))
    }

    /// The bet's players at step `t` as bars on their side, one at each stake held (each
    /// share of players with the same wins so far), those ahead of the start brighter.
    fn draw_levels(&self, f: &mut Frame, p: &Plot, scale: &Scale) {
        let groups = &self.side.groups;
        let ys: Vec<f32> = groups.iter().map(|g| p.px_y(scale.frac(g.0.exp()))).collect();
        let closest = ys.windows(2).map(|w| (w[0] - w[1]).abs()).filter(|d| *d > 0.0).fold(f32::INFINITY, f32::min);
        let thick = (closest * 0.75).max(1.5).min(9.0);
        let x0 = p.px_x(0.0);
        for (g, y) in groups.iter().zip(&ys) {
            let share = g.1 as f64 / PRODUCTS as f64;
            if !(y.is_finite() && *y >= p.rect.0.y - thick && *y <= p.rect.1.y + thick) {
                continue;
            }
            let x1 = p.px_x(share).min(p.rect.1.x).max(x0 + 1.0);
            let color = if g.0 > 1e-9 { DATA.a(0.85) } else { DATA.a(0.4) };
            let (top, bottom) = ((y - 0.5 * thick).max(p.rect.0.y), (y + 0.5 * thick).min(p.rect.1.y));
            if bottom > top {
                fill(f, (Vec2::new(x0, top), Vec2::new(x1, bottom)), color);
            }
        }
    }
}

/// The factors in words, for a title.
fn factors_words(factors: Factors, a: f64) -> String {
    let range = format!("between ${}$ and ${}$", num_short(1.0 - a, 3), num_short(1.0 + a, 3));
    match factors {
        Factors::Small => range,
        Factors::OneLarge => format!("the first $4$ or $1/4$, the others {range}"),
        Factors::Same => format!("one factor {range} used every time"),
        Factors::Bet => r"$1.5$ or $0.6$".to_string(),
    }
}

impl LogNormal {
    /// The log-normal's density with its peak, median and mean, its middle 95 % and
    /// the handles; under it, the fitted sample.
    fn draw_shape(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let (mu, sigma) = self.law_shown();
        let law = law_of(mu, sigma);
        let (p, scale, goal, pts) = self.shape_plot(lay);
        let size = lay.small - 1.0;
        let (min, max) = lay.a;
        let bottom = if self.fitted { lay.strip.1.y + 4.0 } else { max.y + if lay.narrow { 32.0 } else { 38.0 } };
        hud_panel(f, min - Vec2::new(10.0, if lay.narrow { 36.0 } else { 44.0 }), Vec2::new(max.x + 6.0, bottom));
        let title = if lay.narrow {
            format!(r"median $e^\mu = {}$, $\sigma = {}$", num_short(mu.exp(), 3), num_short(sigma, 2))
        } else {
            format!(r"the log-normal with median $e^\mu = {}$ and $\sigma = {}$ (drag the green dots)", num_short(mu.exp(), 3), num_short(sigma, 2))
        };
        f.text_px(Vec2::new(min.x - 6.0, min.y - if lay.narrow { 20.0 } else { 26.0 }), title, lay.text - 1.0, pal::TEXT, Align2::LEFT_BOTTOM);
        f.text_px(Vec2::new(min.x - 6.0, min.y - 6.0), "density (the area under it is 1)", size, pal::DIM, Align2::LEFT_BOTTOM);
        value_axis(f, &p, &scale, &goal, Side::Bottom, "$x$", size);
        let z = z_middle();
        let (lo, hi) = ((mu - z * sigma).exp(), (mu + z * sigma).exp());
        shade_under(f, &p, &pts, scale.frac(lo), scale.frac(hi), TRUTH.a(0.035));
        p.path_even(f, CURVE, pts.iter().copied(), 400, 2.4, TRUTH);
        // the three centres: the peak a dot on the curve, the median dashed, the mean solid
        let d = |x: f64| Law::density(&law, x) / scale.slope(x);
        let [peak, median, mean] = centres(mu, sigma);
        let at = |x: f64, y: f64| {
            let q = p.at(scale.frac(x), y);
            if q.is_finite() {
                q.max(p.rect.0).min(p.rect.1)
            } else {
                p.rect.0
            }
        };
        let (foot_m, head_m) = (at(median, 0.0), at(median, d(median)));
        let (foot_a, head_a) = (at(mean, 0.0), at(mean, d(mean)));
        plot::dashed_of(f, MARKS, foot_m, head_m, 1.6, TRUTH);
        line_of(f, SPOTS, foot_a, head_a, 1.8, TRUTH);
        let top_peak = at(peak, d(peak));
        let peak_dot = f.hud(top_peak);
        plot::dot_batch(f, 2).push(peak_dot, 7.0, TRUTH);
        // the ends of the middle 95 %
        let (end_lo, end_hi) = (at(lo, d(lo)), at(hi, d(hi)));
        line_of(f, SPOTS, at(lo, 0.0), end_lo, 1.0, TRUTH.a(0.6));
        line_of(f, SPOTS, at(hi, 0.0), end_hi, 1.0, TRUTH.a(0.6));
        let times = (z * sigma).exp();
        let names = if lay.narrow {
            [
                format!("peak ${}$", num_sig(peak, 3)),
                format!("median ${}$", num_sig(median, 3)),
                format!("mean ${}$", num_sig(mean, 3)),
                format!(r"$\div {}$", num_sig(times, 3)),
                format!(r"$\times {}$", num_sig(times, 3)),
            ]
        } else {
            [
                format!(r"peak $e^{{\mu - \sigma^2}} = {}$", num_sig(peak, 3)),
                format!(r"median $e^{{\mu}} = {}$", num_sig(median, 3)),
                format!(r"mean $e^{{\mu + \sigma^2/2}} = {}$", num_sig(mean, 3)),
                format!(r"$2.5\,\%$ below: median $\div {}$", num_sig(times, 3)),
                format!(r"$2.5\,\%$ above: median $\times {}$", num_sig(times, 3)),
            ]
        };
        let [n_peak, n_median, n_mean, n_lo, n_hi] = names;
        let labels = vec![
            Label::new(head_a + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, n_mean, TRUTH).or(head_a + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM).leader(head_a).key("mean"),
            Label::new(head_m + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, n_median, TRUTH).or(head_m + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM).leader(head_m).key("median"),
            Label::new(top_peak + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, n_peak, TRUTH).or(top_peak + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).leader(top_peak).key("peak"),
            Label::new(end_hi + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, n_hi, TRUTH.a(0.85)).or(end_hi + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM).leader(end_hi).key("above"),
            Label::new(end_lo + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, n_lo, TRUTH.a(0.85)).or(end_lo + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).leader(end_lo).key("below"),
        ];
        // the lesson, in the corner: the mean over the median
        let ratio = (0.5 * sigma * sigma).exp();
        let below = normal_cdf(0.5 * sigma);
        let plate = [
            format!(r"mean $\div$ median $= e^{{\sigma^2/2}} = {}$", num_sig(ratio, 3)),
            format!("below the mean: ${}\\,\\%$ of the values", num(100.0 * below, 1)),
        ];
        let corner = Vec2::new(p.rect.1.x - 8.0, p.rect.0.y + 6.0);
        let mut y = corner.y;
        for line in &plate {
            let w = f.text_size(line, lay.text - 1.0);
            self.labels[0].avoid((Vec2::new(corner.x - w.x - 10.0, y - 3.0), Vec2::new(corner.x + 6.0, y + w.y + 3.0)));
            f.caption_px(Vec2::new(corner.x, y), line.as_str(), lay.text - 1.0, pal::TEXT, Align2::RIGHT_TOP);
            y += w.y + 6.0;
        }
        let mut gliding = self.labels[0].place(f, p.rect, size, LEADERS, labels);
        if self.fitted {
            gliding |= self.draw_fitted(f, lay, &scale, mu, sigma);
        } else {
            // (the strip's labels and dots kept in their batches, unseen)
            self.labels[2].place(f, p.rect, size, LEADERS, Vec::new());
        }
        gliding
    }

    /// The fitted sample: its draws as dots under the chart, and what is worked out from
    /// them: their average, e^m and e^(m + s²/2).
    fn draw_fitted(&mut self, f: &mut Frame, lay: &Layout, scale: &Scale, mu: f64, sigma: f64) -> bool {
        let sample = self.fitted_sample(mu, sigma);
        let fit = Fit::of(&sample);
        let size = lay.small - 1.0;
        let (min, max) = lay.strip;
        let dots_h = if lay.narrow { 34.0 } else { 40.0 };
        let ps = Plot::new((min, Vec2::new(max.x, min.y + dots_h)), [0.0, 1.0], [0.0, 1.0]);
        let title = if lay.narrow {
            format!(r"{FITTED} draws: $m = {}$, $s = {}$", num(fit.m, 2), num(fit.s, 2))
        } else {
            format!(r"{FITTED} draws, fitted through their logarithms: their mean $m = {}$ and spread $s = {}$", num(fit.m, 2), num(fit.s, 2))
        };
        f.text_px(Vec2::new(min.x - 6.0, min.y - 4.0), title, size, pal::TEXT, Align2::LEFT_BOTTOM);
        line_of(f, AXES, Vec2::new(min.x, min.y + dots_h), Vec2::new(max.x, min.y + dots_h), 1.0, pal::DIM.a(0.5));
        let fr: Vec<f64> = sample.iter().map(|x| scale.frac(*x)).collect();
        let dot = if lay.narrow { 3.5 } else { 4.5 };
        ps.strip(f, 1, &fr, 0.0, dot, DATA.a(0.8));
        let marks = [fit.average, fit.median, fit.mean];
        let words = if lay.narrow {
            [format!("average ${}$", num_sig(fit.average, 3)), format!("$e^m = {}$", num_sig(fit.median, 3)), format!("$e^{{m+s^2/2}} = {}$", num_sig(fit.mean, 3))]
        } else {
            [
                format!("their average ${}$", num_sig(fit.average, 3)),
                format!("$e^m = {}$: estimates the median", num_sig(fit.median, 3)),
                format!("$e^{{m + s^2/2}} = {}$: estimates the mean", num_sig(fit.mean, 3)),
            ]
        };
        let base = min.y + dots_h;
        let mut labels = Vec::new();
        for (i, (x, w)) in marks.iter().zip(words).enumerate() {
            let px = ps.px_x(scale.frac(*x));
            let seen = px.is_finite() && px >= min.x - 0.5 && px <= max.x + 0.5;
            let px = if px.is_finite() { px.max(min.x).min(max.x) } else { min.x };
            let color = if i == 0 { ESTIMATE } else { ESTIMATE.a(0.85) };
            line_of(f, SPOTS, Vec2::new(px, min.y), Vec2::new(px, base + 4.0), if i == 0 { 2.0 } else { 1.4 }, color.a(if seen { 1.0 } else { 0.0 }));
            let foot = Vec2::new(px, base + 4.0);
            labels.push(Label::new(foot + Vec2::new(4.0, 3.0), Align2::LEFT_TOP, w, color).or(foot + Vec2::new(-4.0, 3.0), Align2::RIGHT_TOP).leader(foot).key(("fit", i)));
        }
        self.labels[2].place(f, (Vec2::new(min.x, base + 2.0), max), size, LEADERS, labels)
    }
}

impl LogNormal {
    /// The chance of exceeding x on logarithmic axes: the log-normal's, a power law fitted
    /// to it where a sample of a thousand has its top tenth, an exponential with the
    /// same mean, and such a sample's own share above each of its values.
    fn draw_tail(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let (mu, sigma) = self.law_shown();
        let law = law_of(mu, sigma);
        let fit = PowerFit::of(&law);
        let goal = tail_ranges(self.mu, self.sigma, self.far);
        let [x0, x1, y0] = [0, 1, 2].map(|i| self.look.tail.get(i) as f64);
        let p = Plot::new(lay.a, [x0, x1], [y0, 0.08]);
        let size = lay.small - 1.0;
        let (min, max) = lay.a;
        hud_panel(f, min - Vec2::new(if lay.narrow { 42.0 } else { 52.0 }, if lay.narrow { 36.0 } else { 44.0 }), max + Vec2::new(8.0, if lay.narrow { 32.0 } else { 38.0 }));
        let title = if lay.narrow {
            format!(r"$P(X > x)$, $\sigma = {}$, logarithmic axes", num_short(sigma, 2))
        } else {
            format!(r"the chance of exceeding $x$, on logarithmic axes: the log-normal with median $e^\mu = {}$, $\sigma = {}$", num_short(mu.exp(), 3), num_short(sigma, 2))
        };
        f.text_px(Vec2::new(min.x - if lay.narrow { 40.0 } else { 50.0 }, min.y - if lay.narrow { 20.0 } else { 26.0 }), title, lay.text - 1.0, pal::TEXT, Align2::LEFT_BOTTOM);
        self.axes[1].log_x(f, &p, [goal[0], goal[1]], "$x$", size);
        self.axes[2].log_y(f, &p, [goal[2], 0.08], r"$P(X > x)$", size);
        // where the power law is fitted
        let (fa, fb) = (p.px_x(fit.from.log10()).max(min.x).min(max.x), p.px_x(fit.to.log10()).max(min.x).min(max.x));
        if fb > fa {
            fill(f, (Vec2::new(fa, min.y), Vec2::new(fb, max.y)), OTHER.a(0.012));
        }
        let n = 400;
        let xs: Vec<f64> = (0..=n).map(|i| x0 + (x1 - x0) * i as f64 / n as f64).collect();
        let curve = |g: &dyn Fn(f64) -> f64| xs.iter().map(|lx| (*lx, g(10f64.powf(*lx)).log10())).collect::<Vec<_>>();
        let mean = Law::mean(&law).unwrap_or(1.0);
        let exponential = curve(&|x| (-x / mean).exp());
        let power = curve(&|x| fit.survival(x));
        let ln = curve(&|x| Law::survival(&law, x));
        p.path_even(f, CURVE, exponential.iter().copied(), 300, 1.4, pal::BLUE.a(0.85));
        p.path_even(f, CURVE, power.iter().copied(), 300, 2.0, OTHER);
        p.path_even(f, CURVE, ln.iter().copied(), 400, 2.6, TRUTH);
        // a sample of a thousand: the share of it above each of its values
        let count = self.tail_z.len() as f64;
        let dots: Vec<(f64, f64)> = self.tail_z.iter().enumerate().map(|(i, z)| ((mu + sigma * z) / std::f64::consts::LN_10, ((count - i as f64 - 0.5) / count).log10())).collect();
        p.dots(f, 0, &dots, if lay.narrow { 3.0 } else { 3.6 }, DATA.a(0.75));
        // far out: the two chances at the point the log-normal gives `FAR_OUT`
        let far_x = Law::upper_quantile(&law, FAR_OUT);
        let far_in = self.far && far_x.log10() <= x1;
        let spot_ln = p.at(far_x.log10(), FAR_OUT.log10());
        let spot_pw = p.at(far_x.log10(), fit.survival(far_x).log10().min(0.0));
        line_of(f, SPOTS, spot_ln, spot_pw, 1.2, ALARM.a(if far_in { 0.8 } else { 0.0 }));
        let size_l = size;
        let mid_x = 0.5 * (x0 + x1);
        let at_mid = |pts: &[(f64, f64)]| {
            let i = pts.partition_point(|q| q.0 < mid_x).min(pts.len().saturating_sub(1));
            pts.get(i).map_or(p.rect.0, |q| p.at(q.0, q.1.max(y0)))
        };
        let words = if lay.narrow {
            [format!(r"power law, slope $-{}$", num(fit.alpha, 2)), "log-normal".to_string(), "exponential, same mean".to_string(), format!("{} draws", num_count(TAIL_DRAWS))]
        } else {
            [
                format!(r"a power law, $P(X > x) \propto x^{{-{}}}$", num(fit.alpha, 2)),
                "the log-normal: every moment finite".to_string(),
                "an exponential with the same mean".to_string(),
                format!("{} draws: the share above each", num_count(TAIL_DRAWS)),
            ]
        };
        let [w_power, w_ln, w_exp, w_dots] = words;
        let at_power = at_mid(&power);
        let at_ln = at_mid(&ln);
        // (the exponential's label where it leaves the top tenth, the dots' by the fit's start)
        let e_at = exponential.iter().find(|q| q.1 < -1.0).map_or(p.rect.0, |q| p.at(q.0, q.1.max(y0)));
        let d_at = dots.iter().find(|q| q.1 <= -1.0).map_or(p.rect.0, |q| p.at(q.0, q.1));
        let mut labels = vec![
            Label::new(at_power + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, w_power, OTHER).or(at_power + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).leader(at_power).key("power"),
            Label::new(at_ln + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, w_ln, TRUTH).or(at_ln + Vec2::new(6.0, 6.0), Align2::LEFT_TOP).leader(at_ln).key("ln"),
            Label::new(e_at + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, w_exp, pal::BLUE).or(e_at + Vec2::new(-6.0, 0.0), Align2::RIGHT_CENTER).leader(e_at).key("exp"),
            Label::new(d_at + Vec2::new(-8.0, 4.0), Align2::RIGHT_TOP, w_dots, DATA).or(d_at + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM).leader(d_at).key("dots"),
        ];
        let far_words = format!(
            r"at $x = {}$: the log-normal ${}$, the power law ${}$",
            num_sig(far_x, 2),
            num_sig(FAR_OUT, 1),
            num_sig(fit.survival(far_x), 2)
        );
        let far_at = if far_in { spot_pw } else { Vec2::NAN };
        labels.push(Label::new(far_at + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, far_words, ALARM).or(far_at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).key("far"));
        self.labels[0].place(f, p.rect, size_l, LEADERS, labels)
    }

    /// The log-normal and the gamma with its mean and variance: their densities, and
    /// their chances of exceeding x on a logarithmic axis, far out.
    fn draw_twins(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let (mu, sigma) = self.law_shown();
        let ln = law_of(mu, sigma);
        let gamma = gamma_twin(mu, sigma);
        let far = Law::upper_quantile(&ln, FAR_POINT);
        let goal_far = Law::upper_quantile(&law_of(self.mu, self.sigma), FAR_POINT);
        let xr = far * 1.25;
        let size = lay.small - 1.0;
        let (a, b) = (lay.a, lay.b);
        let n = 500;
        let xs: Vec<f64> = (0..=n).map(|i| xr * i as f64 / n as f64).collect();
        let top = xs.iter().map(|x| Law::density(&ln, *x).max(Law::density(&gamma, *x))).filter(|v| v.is_finite()).fold(0.0, f64::max) * 1.15;
        let pa = Plot::new(a, [0.0, xr], [0.0, top.max(1e-9)]);
        let pad = if lay.narrow { (42.0, 36.0, 32.0) } else { (52.0, 44.0, 38.0) };
        hud_panel(f, a.0 - Vec2::new(pad.0, pad.1), a.1 + Vec2::new(8.0, pad.2));
        hud_panel(f, b.0 - Vec2::new(pad.0, pad.1), b.1 + Vec2::new(8.0, pad.2));
        let (shape, rate) = match gamma {
            Dist::Gamma { shape, rate } => (shape, rate),
            _ => (f64::NAN, f64::NAN),
        };
        let title = if lay.narrow {
            "same mean, same variance".to_string()
        } else {
            format!(r"the log-normal ($\sigma = {}$) and the gamma (shape ${}$, rate ${}$): same mean, same variance", num_short(sigma, 2), num(shape, 2), num(rate, 2))
        };
        f.text_px(Vec2::new(a.0.x - pad.0 + 2.0, a.0.y - if lay.narrow { 20.0 } else { 26.0 }), title, lay.text - 1.0, pal::TEXT, Align2::LEFT_BOTTOM);
        self.axes[3].x(f, &pa, [0.0, goal_far * 1.25], "$x$", size);
        self.axes[5].y(f, &pa, pa.y, "density", size);
        let dens = |law: &Dist| xs.iter().map(|x| (*x, Law::density(law, *x))).collect::<Vec<_>>();
        let (d_ln, d_g) = (dens(&ln), dens(&gamma));
        pa.path_even(f, CURVE, d_g.iter().copied(), 400, 2.0, OTHER);
        pa.path_even(f, CURVE, d_ln.iter().copied(), 400, 2.4, TRUTH);
        pa.vline(f, SPOTS, far, 1.2, ALARM.a(0.8), false);
        // the second chart: the chances of exceeding x, logarithmic
        let (s_ln, s_g) = (Law::survival(&ln, far), Law::survival(&gamma, far));
        let lowest = s_g.min(s_ln).max(1e-300).log10() - 1.0;
        let pb = Plot::new(b, [0.0, xr], [lowest.min(-1.0), 0.05]);
        let goal_low = {
            let twins = self.twins();
            twins.chances[1].min(twins.chances[0]).max(1e-300).log10() - 1.0
        };
        f.text_px(Vec2::new(b.0.x - pad.0 + 2.0, b.0.y - if lay.narrow { 20.0 } else { 26.0 }), "the chance of exceeding $x$, on a logarithmic axis", lay.text - 1.0, pal::TEXT, Align2::LEFT_BOTTOM);
        self.axes[4].x(f, &pb, [0.0, goal_far * 1.25], "$x$", size);
        let mut ylog = Axis::default();
        ylog.log_y(f, &pb, [goal_low.min(-1.0), 0.05], r"$P(X > x)$", size);
        let surv = |law: &Dist| xs.iter().map(|x| (*x, Law::survival(law, *x).max(1e-300).log10())).collect::<Vec<_>>();
        pb.path_even(f, CURVE, surv(&gamma), 400, 2.0, OTHER);
        pb.path_even(f, CURVE, surv(&ln), 400, 2.4, TRUTH);
        pb.vline(f, SPOTS, far, 1.2, ALARM.a(0.8), false);
        let (spot_ln, spot_g) = (pb.at(far, s_ln.log10()), pb.at(far, s_g.max(1e-300).log10()));
        pb.dot(f, far, s_ln.log10(), 7.0, TRUTH);
        pb.dot(f, far, s_g.max(1e-300).log10(), 7.0, OTHER);
        // the labels
        let peak_at = |d: &[(f64, f64)]| d.iter().filter(|q| q.1.is_finite()).fold(None::<(f64, f64)>, |best, q| if best.is_none_or(|b| q.1 > b.1) { Some(*q) } else { best });
        let (pl, pg) = (peak_at(&d_ln).map_or(a.0, |q| pa.at(q.0, q.1)), peak_at(&d_g).map_or(a.0, |q| pa.at(q.0, q.1)));
        let far_foot = pa.at(far, top * 0.5);
        let labels_a = vec![
            Label::new(pl + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, "log-normal", TRUTH).or(pl + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM).leader(pl).key("ln"),
            Label::new(pg + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, "gamma", OTHER).or(pg + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP).leader(pg).key("gamma"),
            Label::new(far_foot + Vec2::new(-6.0, 0.0), Align2::RIGHT_CENTER, format!("$x = {}$", num_sig(far, 3)), ALARM).key("far"),
        ];
        let mut gliding = self.labels[0].place(f, pa.rect, size, LEADERS, labels_a);
        let chance = |v: f64| {
            if v > 0.0 {
                format!("${}$", num_sig(v, 2))
            } else {
                "0".to_string()
            }
        };
        let labels_b = vec![
            Label::new(spot_ln + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, format!("log-normal {}", chance(s_ln)), TRUTH).or(spot_ln + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM).leader(spot_ln).key("ln"),
            Label::new(spot_g + Vec2::new(-8.0, 4.0), Align2::RIGHT_TOP, format!("gamma {}", chance(s_g)), OTHER).or(spot_g + Vec2::new(8.0, 4.0), Align2::LEFT_TOP).leader(spot_g).key("gamma"),
        ];
        gliding |= self.labels[1].place(f, pb.rect, size, LEADERS, labels_b);
        gliding
    }

    /// Too small a canvas for the charts: a few words and the main numbers.
    fn draw_compact(&mut self, f: &mut Frame, lay: &Layout) {
        let (mu, sigma) = (self.mu, self.sigma);
        let [peak, median, mean] = centres(mu, sigma);
        let text = format!(
            r"Too small a window for the charts. The log-normal with $\mu = {}$, $\sigma = {}$: peak ${}$, median ${}$, mean ${}$.",
            num(mu, 2),
            num(sigma, 2),
            num_sig(peak, 3),
            num_sig(median, 3),
            num_sig(mean, 3)
        );
        let side = 8.0;
        wrapped_px(f, Vec2::new(side, f.top_inset.max(0.0) + 8.0), (lay.view.x - 2.0 * side).max(40.0), &text, lay.small, pal::TEXT);
    }
}

impl LogNormal {
    fn panel(&mut self, ui: &mut egui::Ui) {
        ui::note(
            ui,
            r"Start at 1 and multiply by many random factors, each a little above or below 1, none of them large, all independent. The logarithm of a product is the sum of the factors' logarithms, so it tends to a bell curve, as sums do (the central limit theorem), and the product to a log-normal distribution: a positive number whose logarithm is normal.",
        );
        ui::equation(ui, r"X = e^{\mu + \sigma Z}, \quad Z \text{ standard normal}");
        ui::note(ui, r"Its two numbers, $\mu$ and $\sigma$, are the mean and the standard deviation of $\ln X$, not of $X$.");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The picture");
        let mut which = PANES.iter().position(|v| *v == self.pane).unwrap_or(0);
        let words: Vec<&str> = PANES.iter().map(|v| v.word()).collect();
        if ui::choice(ui, &words, &mut which) {
            self.show(PANES[which]);
        }
        if self.pane.turns() {
            let mut log = self.log_axis as usize;
            if ui::choice(ui, &["a linear axis", "a logarithmic axis"], &mut log) {
                self.log_axis = log == 1;
            }
            ui::note(ui, "On a logarithmic axis equal steps are equal factors: 0.1, 1, 10 and 100 are evenly spaced.");
        }
        match self.pane {
            Pane::Products => {
                let (mut steps, mut spread, mut factors) = (self.steps, self.spread as f32, self.factors);
                let mut changed = ui::slider_int(ui, "factors in each product, $n$", &mut steps, 1..=MOST_STEPS);
                changed |= ui::slider(ui, "each between $1 - a$ and $1 + a$: $a$", &mut spread, SPREAD[0] as f32..=SPREAD[1] as f32);
                let kinds = [Factors::Small, Factors::OneLarge, Factors::Same];
                let mut k = kinds.iter().position(|x| *x == factors).unwrap_or(0);
                if ui::choice(ui, &["all small, independent", "one of them large", "one, used every time"], &mut k) {
                    factors = kinds[k];
                    changed = true;
                }
                ui::note(ui, match factors {
                    Factors::OneLarge => r"The first factor is 4 or $1/4$, with equal chance; the others are small. One term dominates the sum of logarithms: on the logarithmic axis the products make two humps, not the bell.",
                    Factors::Same => r"Each product draws one factor and multiplies by it $n$ times: its logarithm is $n$ times one number, not a sum of independent ones. On the logarithmic axis the products are spread as one factor's logarithm is, not as a bell.",
                    _ => "Each factor between the two ends, every value equally likely, drawn independently of the others.",
                });
                ui::note(ui, "And whatever the factors, an amount that can be 0 or less is not log-normal: a log-normal number is never 0, and 0 and the numbers below it have no logarithm.");
                if changed {
                    self.set_products(factors, spread as f64, steps);
                }
                if let Some(k) = ui::buttons(ui, &["play again", "new draws"]) {
                    if k == 0 {
                        self.film.restart();
                    } else {
                        self.new_draws();
                    }
                }
            }
            Pane::Bet => {
                ui::note(ui, r"2 000 players start with a stake of 1. Each round multiplies each stake by $1.5$ or by $0.6$, with equal chance, for 100 rounds.");
                if let Some(k) = ui::buttons(ui, &["play again", "new players"]) {
                    if k == 0 {
                        self.bet_film.restart();
                    } else {
                        self.new_players();
                    }
                }
            }
            Pane::Shape | Pane::Tail | Pane::LookAlike => {
                let (mut median, mut sigma) = (self.mu.exp() as f32, self.sigma as f32);
                if self.pane != Pane::LookAlike && ui::slider_log(ui, r"median $e^\mu$", &mut median, MEDIAN[0] as f32..=MEDIAN[1] as f32) {
                    self.set_law((median as f64).ln(), self.sigma);
                }
                if ui::slider(ui, r"$\sigma$, the spread of $\ln X$", &mut sigma, SIGMA[0] as f32..=SIGMA[1] as f32) {
                    self.set_law(self.mu, sigma as f64);
                }
                match self.pane {
                    Pane::Shape => {
                        ui::note(ui, r"The median only sets the scale: the curve's shape, and every ratio of its centres, is set by $\sigma$ alone.");
                        if self.log_axis {
                            ui::note(ui, r"On the logarithmic axis the curve is the density of $\ln X$, a bell highest at the median; the peak marked, $e^{\mu - \sigma^2}$, is where the density of $X$ itself is highest.");
                        }
                        ui::checkbox(ui, &mut self.fitted, "a sample of 200, fitted through its logarithms");
                        if self.fitted && ui::buttons(ui, &["new sample"]).is_some() {
                            self.new_sample();
                        }
                        ui::note(ui, r"Products of independent log-normal numbers, and powers and reciprocals of one, are log-normal: their logarithms add, or are multiplied by a number. Sums of independent ones are not, though the sum of two can come close.");
                    }
                    Pane::Tail => {
                        let mut k = self.far as usize;
                        if ui::choice(ui, &["the range a sample reaches", "far beyond it"], &mut k) {
                            self.far = k == 1;
                        }
                        ui::note(ui, r"Every moment is finite, $E[X^k] = e^{k\mu + k^2\sigma^2/2}$, yet $E[e^{tX}]$ is infinite for every $t > 0$: the log-normal has no moment generating function. Far out, its tail falls faster than any power's and slower than any exponential's.");
                    }
                    _ => {
                        ui::note(ui, r"The gamma here is written by its shape $k$ and rate $\lambda$: mean $k/\lambda$, variance $k/\lambda^2$. (Many books use the scale $1/\lambda$ instead of the rate.)");
                    }
                }
            }
        }

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, "green: the distribution itself: its curve, its mean, its peak (dot), median (dashed) and middle 95 % (shaded)"),
                (DATA, "cyan: simulated values: products, players, samples"),
                (ESTIMATE, "yellow: worked out from the simulated values: their average and median, the fitted estimates"),
                (OTHER, "orange: a distribution to compare it with: a power law, a gamma"),
                (pal::BLUE, "blue: an exponential with the same mean"),
                (ALARM, "pink: a point far out in the tail"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Log-normal:", r"$X$ is log-normal when $\ln X$ is normal; then $X = e^{\mu + \sigma Z}$ with $Z$ standard normal.");
        ui::term(ui, "Median:", r"the value with half the distribution on each side; for the log-normal $e^\mu$.");
        ui::term(ui, "Mean:", r"the average, the balance point; for the log-normal $e^{\mu + \sigma^2/2}$.");
        ui::term(ui, "Peak (mode):", r"where the density is highest; for the log-normal $e^{\mu - \sigma^2}$.");
        ui::term(ui, "Times or divided by:", r"the log-normal's natural spread: its middle 95 % runs from the median divided by $e^{1.96\sigma}$ to the median times it.");
        ui::term(ui, "Logarithmic axis:", "one on which equal distances are equal factors.");
        ui::term(ui, "Central limit theorem:", "a sum of many independent pieces, none of them dominating, is close to a normal distribution.");
        ui::term(ui, "Power law:", r"a tail with $P(X > x)$ in proportion to $x^{-\alpha}$: a straight line of slope $-\alpha$ on logarithmic axes.");
        ui::term(ui, "Moment generating function:", r"$E[e^{tX}]$ as a function of $t$; a distribution has one when it is finite for every $t$ in some interval around 0 (for a positive number like this, when it is finite for some $t > 0$).");

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("clt", "sums tend to a bell: the central limit theorem"),
                ("normal", "the normal distribution, whose exponential this is"),
                ("heavytails", "power laws: tails heavier still"),
                ("gamma", "the gamma distribution"),
                ("mgf", "moment generating functions"),
            ],
        );
    }

    fn numbers(&mut self, ui: &mut egui::Ui) {
        match self.pane {
            Pane::Products | Pane::Bet => {
                let bet = self.pane == Pane::Bet;
                let (run, film) = if bet { (&self.bet, &self.bet_film) } else { (&self.run, &self.film) };
                let k = ((film.at() + 1e-9).floor().max(0.0) as usize).min(run.steps);
                ui::readout(ui, if bet { "rounds played" } else { "factors so far" }, format!("{k} of {}", run.steps));
                ui::readout(ui, "mean", format!("${}$", num_sig(run.factors.mean(run.spread, k), 3)));
                if bet {
                    ui::readout(ui, "median", format!("${}$", num_sig(bet_median(k), 3)));
                    ui::readout(ui, "chance of being ahead", format!("${}\\,\\%$", num(100.0 * bet_ahead(k), 1)));
                    let (share, chance) = bet_carried(ROUNDS, 70);
                    ui::readout(ui, "the mean carried by 70 wins or more", format!("${}\\,\\%$ (1 player in ${}$)", num(100.0 * share, 0), num_count((1.0 / chance).round() as i64)));
                }
                ui::readout(ui, &format!("average of these {}", num_count(PRODUCTS)), format!("${}$", num_sig(run.mean[k], 3)));
                ui::readout(ui, "their median", format!("${}$", num_sig(run.median[k], 3)));
                ui::readout(ui, "their share ahead of 1", format!("${}\\,\\%$", num(100.0 * run.ahead[k], 1)));
                if !bet {
                    let (m, v) = run.factors.log_law(run.spread, k as f64);
                    ui::readout(ui, r"$\mu$, $\sigma$ of $\ln X$", format!("${}$, ${}$", num(m, 3), num(v.sqrt(), 3)));
                }
            }
            Pane::Shape => {
                let (mu, sigma) = (self.mu, self.sigma);
                let [peak, median, mean] = centres(mu, sigma);
                let z = z_middle();
                ui::readout(ui, r"$\mu$, $\sigma$", format!("${}$, ${}$", num(mu, 3), num(sigma, 3)));
                ui::readout(ui, "peak", format!("${}$", num_sig(peak, 3)));
                ui::readout(ui, "median", format!("${}$", num_sig(median, 3)));
                ui::readout(ui, "mean", format!("${}$", num_sig(mean, 3)));
                ui::readout(ui, r"mean $\div$ median", format!("${}$", num_sig(mean / median, 3)));
                ui::readout(ui, "middle 95 %", format!("${}$ to ${}$", num_sig((mu - z * sigma).exp(), 3), num_sig((mu + z * sigma).exp(), 3)));
                ui::readout(ui, "below the mean", format!("${}\\,\\%$", num(100.0 * normal_cdf(0.5 * sigma), 1)));
                ui::readout(ui, "skewness", format!("${}$", num_sig(Law::skewness(&law_of(mu, sigma)).unwrap_or(f64::NAN), 3)));
                if self.fitted {
                    let fit = Fit::of(&self.fitted_sample(mu, sigma));
                    ui::readout(ui, r"fitted $m$, $s$", format!("${}$, ${}$", num(fit.m, 3), num(fit.s, 3)));
                    ui::readout(ui, "their average", format!("${}$", num_sig(fit.average, 3)));
                    ui::readout(ui, r"$e^m$", format!("${}$", num_sig(fit.median, 3)));
                    ui::readout(ui, r"$e^{m + s^2/2}$", format!("${}$", num_sig(fit.mean, 3)));
                }
            }
            Pane::Tail => {
                let law = law_of(self.mu, self.sigma);
                let fit = PowerFit::of(&law);
                let far = Law::upper_quantile(&law, FAR_OUT);
                ui::readout(ui, "power law's slope", format!("$-{}$", num(fit.alpha, 3)));
                ui::readout(ui, "fitted from, to", format!("${}$, ${}$", num_sig(fit.from, 3), num_sig(fit.to, 3)));
                ui::readout(ui, "furthest apart there", format!(r"$\times {}$", num_sig(fit.worst, 3)));
                ui::readout(ui, &format!("at $x = {}$", num_sig(far, 2)), format!("${}$ and ${}$", num_sig(FAR_OUT, 1), num_sig(fit.survival(far), 2)));
            }
            Pane::LookAlike => {
                let t = self.twins();
                let (shape, rate) = match t.gamma {
                    Dist::Gamma { shape, rate } => (shape, rate),
                    _ => (f64::NAN, f64::NAN),
                };
                let law = law_of(t.mu, t.sigma);
                ui::readout(ui, "mean, variance", format!("${}$, ${}$", num_sig(Law::mean(&law).unwrap_or(f64::NAN), 3), num_sig(Law::variance(&law).unwrap_or(f64::NAN), 3)));
                ui::readout(ui, "gamma's shape, rate", format!("${}$, ${}$", num_sig(shape, 3), num_sig(rate, 3)));
                ui::readout(ui, "densities apart by at most", format!("${}$", num_sig(t.gap, 2)));
                ui::readout(ui, "area in common", format!("${}\\,\\%$", num(100.0 * t.shared, 1)));
                ui::readout(ui, &format!("beyond $x = {}$", num_sig(t.far, 3)), format!("${}$ and ${}$", num_sig(t.chances[0], 2), num_sig(t.chances[1], 2)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene as an experiment's button sets it up, its films played to the end.
    fn run(k: usize) -> LogNormal {
        let mut s = LogNormal::create();
        s.set_up(k);
        s.film.seek(s.film.end());
        s.bet_film.seek(s.bet_film.end());
        s
    }

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-300)
    }

    /// The exact distribution of ln X after `n` factors drawn evenly from 1 − a to 1 + a:
    /// one logarithm's density (eʸ / 2a on ln(1 − a) to ln(1 + a)) convolved with itself
    /// on a grid of step `h`. Returns the largest gap between its cumulative chance and
    /// the normal's with the same mean and variance, at the grid's points.
    fn exact_gap(a: f64, n: usize, h: f64) -> f64 {
        let (lo, hi) = ((1.0 - a).ln(), (1.0 + a).ln());
        let cells = ((hi - lo) / h).ceil() as usize;
        let h = (hi - lo) / cells as f64;
        // each cell's probability, exactly
        let one: Vec<f64> = (0..cells).map(|i| ((lo + (i + 1) as f64 * h).exp() - (lo + i as f64 * h).exp()) / (2.0 * a)).collect();
        let mut dens = one.clone();
        for _ in 1..n {
            let mut next = vec![0.0; dens.len() + cells - 1];
            for (i, p) in dens.iter().enumerate() {
                for (j, q) in one.iter().enumerate() {
                    next[i + j] += p * q;
                }
            }
            dens = next;
        }
        // (a sum of n cells' worth starts at n × lo; each point of mass sits at a cell's
        // middle, n halves from the start)
        let (m, v) = log_moments(a);
        let start = n as f64 * lo;
        let mut cum = 0.0;
        let mut worst = 0.0f64;
        for (k, p) in dens.iter().enumerate() {
            let x = start + (k as f64 + n as f64 * 0.5) * h;
            let before = normal_cdf((x - n as f64 * m) / (n as f64 * v).sqrt());
            worst = worst.max((cum - before).abs());
            cum += p;
            worst = worst.max((cum - before).abs());
        }
        worst
    }

    /// The captions of the "things to try", held to account.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // multiply thirty factors: the mean 1, their average 0.96, their median 0.61; 17
        // above the chart, the largest 13.2; the linear axis
        let s = run(0);
        let r = &s.run;
        assert!(s.pane == Pane::Products && !s.log_axis && r.factors == Factors::Small && r.steps == 30 && r.spread == 0.3);
        assert!((0..=30).all(|t| near(Factors::Small.mean(0.3, t), 1.0, 1e-12)));
        assert_eq!((num(r.mean[30], 2), num(r.median[30], 2)), ("0.96".to_string(), "0.61".to_string()));
        let last = r.values(30);
        let top = run_ranges(r)[0];
        assert_eq!(last.iter().filter(|v| **v > top).count(), 17);
        assert_eq!(num_sig(last.iter().copied().fold(0.0, f64::max), 3), "13.2");
        assert!(s.film.ended());

        // on a logarithmic axis: the logarithm of a factor averages −0.015 (1.3 × 0.7 =
        // 0.91); μ = −0.46 and σ = 0.97 after 30; the exact chance within 0.004
        let s = run(1);
        assert!(s.pane == Pane::Products && s.log_axis && s.run.steps == 30);
        let (m, _) = log_moments(0.3);
        assert_eq!((num(m, 3), num(1.3 * 0.7, 2)), ("−0.015".to_string(), "0.91".to_string()));
        let Dist::LogNormal { mu, sigma } = s.run.matched(30.0) else { panic!("a log-normal") };
        assert_eq!((num(mu, 2), num(sigma, 2)), ("−0.46".to_string(), "0.97".to_string()));
        let gap = exact_gap(0.3, 30, 1e-3);
        assert!(gap < 0.004 && gap > 0.002, "{gap}");

        // three centres come apart: 0.37, 1, 1.65; 69 % below the mean; e^(σ²/2) at 0.5,
        // 1, 2: 1.13, 1.65, 7.39; the middle 95 % ÷ or × 7.10
        let s = run(2);
        assert!(s.pane == Pane::Shape && !s.log_axis && !s.fitted && s.mu == 0.0 && s.sigma == 1.0);
        let [peak, median, mean] = centres(0.0, 1.0);
        assert_eq!([peak, median, mean].map(|v| num(v, 2)), ["0.37", "1.00", "1.65"]);
        assert_eq!(num(100.0 * normal_cdf(0.5), 0), "69");
        assert_eq!([0.5f64, 1.0, 2.0].map(|sg| num((0.5 * sg * sg).exp(), 2)), ["1.13", "1.65", "7.39"]);
        let z = z_middle();
        assert_eq!((num(z, 2), num(z.exp(), 2)), ("1.96".to_string(), "7.10".to_string()));

        // the bet: 1.05, 131.5; 0.949, 0.0052; 13.6 %; two thirds from 70+ wins, about 1
        // in 25 000; of these 2 000 none above 67 wins, their average 32, a quarter
        let s = run(3);
        assert!(s.pane == Pane::Bet && s.log_axis && s.bet_film.ended());
        assert_eq!(num(0.5 * (WIN + LOSE), 2), "1.05");
        assert_eq!(num(Factors::Bet.mean(0.0, 100), 1), "131.5");
        assert_eq!((num((WIN * LOSE).sqrt(), 3), num_sig(bet_median(100), 2)), ("0.949".to_string(), "0.0052".to_string()));
        assert!(near(bet_median(100), 0.9f64.powi(50), 1e-12));
        assert_eq!(num(100.0 * bet_ahead(100), 1), "13.6");
        let (share, chance) = bet_carried(100, 70);
        assert!((share - 2.0 / 3.0).abs() < 0.01 && (24_000.0..26_000.0).contains(&(1.0 / chance)), "{share} {chance}");
        let wins: Vec<usize> = (0..PRODUCTS).map(|i| (0..ROUNDS).filter(|t| s.bet_draws.get(*t, i) < 0.5).count()).collect();
        assert_eq!(wins.iter().max(), Some(&67));
        let average = s.bet.mean[100];
        assert_eq!(num(average, 0), "32");
        assert!((average / 131.5 - 0.25).abs() < 0.02);
        // (each stake is what its wins say)
        for (i, w) in wins.iter().enumerate().take(50) {
            assert!(near(s.bet.logs[i * 101 + 100].exp(), bet_stake(100, *w), 1e-9));
        }

        // the median, mistaken for the mean: m 0.05, s 1.02, e^m 1.05, e^(m+s²/2) 1.76,
        // the average 1.73
        let s = run(4);
        assert!(s.pane == Pane::Shape && s.fitted && s.mu == 0.0 && s.sigma == 1.0);
        let fit = Fit::of(&s.fitted_sample(0.0, 1.0));
        assert_eq!([fit.m, fit.s, fit.median, fit.mean, fit.average].map(|v| num(v, 2)), ["0.05", "1.02", "1.05", "1.76", "1.73"]);
        assert!((fit.median - 1.0).abs() < 0.1 && (fit.median - 1.65).abs() > 0.5);

        // a power law, for a while: σ = 2; 13 to 483, within 1.28; slope −1.27; far out
        // 10^-12 against 5.6 × 10^-8
        let s = run(5);
        assert!(s.pane == Pane::Tail && !s.far && s.sigma == 2.0 && s.mu == 0.0);
        let law = law_of(0.0, 2.0);
        let fit = PowerFit::of(&law);
        assert_eq!([fit.from, fit.to].map(|v| num(v, 0)), ["13", "483"]);
        assert_eq!((num(fit.worst, 2), num(fit.alpha, 2)), ("1.28".to_string(), "1.27".to_string()));
        assert!(fit.alpha < 2.0, "a Pareto with this tail has no variance");
        let far = Law::upper_quantile(&law, FAR_OUT);
        assert!(near(Law::survival(&law, far), FAR_OUT, 1e-9));
        assert_eq!(num_sig(fit.survival(far), 2), r"5.6 \times 10^{-8}");

        // the same mean and variance, another tail: 1.13, 0.365; 3.52, 3.11; 0.16; 93 %;
        // 6.42; 1 in 10 000 against 1.4 in a million, 73 times less
        let s = run(6);
        assert!(s.pane == Pane::LookAlike && s.sigma == 0.5 && s.mu == 0.0);
        let t = Twins::of(0.0, 0.5);
        let ln = law_of(0.0, 0.5);
        let Dist::Gamma { shape, rate } = t.gamma else { panic!("a gamma") };
        assert!(near(Law::mean(&t.gamma).unwrap(), Law::mean(&ln).unwrap(), 1e-12) && near(Law::variance(&t.gamma).unwrap(), Law::variance(&ln).unwrap(), 1e-12));
        assert_eq!((num(Law::mean(&ln).unwrap(), 2), num(Law::variance(&ln).unwrap(), 3)), ("1.13".to_string(), "0.365".to_string()));
        assert_eq!((num(shape, 2), num(rate, 2)), ("3.52".to_string(), "3.11".to_string()));
        assert_eq!((num(t.gap, 2), num(100.0 * t.shared, 0), num(t.far, 2)), ("0.16".to_string(), "93".to_string(), "6.42".to_string()));
        assert!(near(t.chances[0], 1e-4, 1e-9));
        assert_eq!((num(t.chances[1] * 1e6, 1), num(t.chances[0] / t.chances[1], 0)), ("1.4".to_string(), "73".to_string()));
    }

    /// The moments of a factor's logarithm, by formula and by quadrature; E[Uᵏ] likewise;
    /// and the matched law against the products made.
    #[test]
    fn the_factors_have_the_moments_said() {
        for a in [SPREAD[0], 0.1, 0.3, 0.6, SPREAD[1]] {
            let (m, v) = log_moments(a);
            let qm = laws::integrate(|u| u.ln() / (2.0 * a), 1.0 - a, 1.0 + a);
            let qv = laws::integrate(|u| (u.ln() - qm).powi(2) / (2.0 * a), 1.0 - a, 1.0 + a);
            assert!(near(m, qm, 1e-9) && near(v, qv, 1e-9), "{a}: {m} {qm} {v} {qv}");
            for k in [1.0, 2.0, 30.0] {
                let q = laws::integrate(|u| u.powf(k) / (2.0 * a), 1.0 - a, 1.0 + a);
                assert!(near(power_mean(a, k), q, 1e-10), "{a} {k}");
            }
        }
        // the mean and the logarithm's mean and variance of the products made, against
        // the formulas (2 000 products: within a few standard errors)
        let draws = Draws::new(SEED);
        for factors in [Factors::Small, Factors::OneLarge, Factors::Same, Factors::Bet] {
            for steps in [1usize, 7, 30] {
                let r = Run::make(&draws, factors, 0.3, steps);
                let logs: Vec<f64> = (0..PRODUCTS).map(|i| r.log_at(i, steps as f64)).collect();
                let (m, v) = factors.log_law(0.3, steps as f64);
                let se = (v / PRODUCTS as f64).sqrt();
                assert!((stats::mean(&logs) - m).abs() < 4.0 * se + 1e-12, "{factors:?} {steps}: {} {m}", stats::mean(&logs));
                assert!(near(stats::variance(&logs), v, 0.12), "{factors:?} {steps}: {} {v}", stats::variance(&logs));
            }
        }
        // fractional steps: the logarithm's variance as the paths are drawn there
        let r = Run::make(&draws, Factors::Small, 0.3, 30);
        let logs: Vec<f64> = (0..PRODUCTS).map(|i| r.log_at(i, 10.5)).collect();
        let (m, v) = Factors::Small.log_law(0.3, 10.5);
        assert!((stats::mean(&logs) - m).abs() < 4.0 * (v / 2000.0).sqrt() && near(stats::variance(&logs), v, 0.1));
        // the exact means
        assert!(near(Factors::Same.mean(0.3, 30), power_mean(0.3, 30.0), 1e-15) && near(Factors::OneLarge.mean(0.3, 5), 2.125, 1e-15));
    }

    /// The bet's exact numbers, by the binomial law, against a sum over the wins.
    #[test]
    fn the_bet_is_binomial() {
        for t in [1usize, 2, 9, 10, 51, 100] {
            let law = Dist::Binomial { n: t as u32, p: 0.5 };
            let mean: f64 = (0..=t).map(|k| Law::density(&law, k as f64) * bet_stake(t, k)).sum();
            assert!(near(mean, Factors::Bet.mean(0.0, t), 1e-12), "{t}");
            let ahead: f64 = (0..=t).filter(|k| bet_stake(t, *k) > 1.0).map(|k| Law::density(&law, k as f64)).sum();
            assert!(near(bet_ahead(t), ahead, 1e-10), "{t}: {} {ahead}", bet_ahead(t));
            // the median: half the players at or below it, half at or above
            let below: f64 = (0..=t).filter(|k| bet_stake(t, *k) <= bet_median(t) * (1.0 + 1e-12)).map(|k| Law::density(&law, k as f64)).sum();
            let above: f64 = (0..=t).filter(|k| bet_stake(t, *k) >= bet_median(t) * (1.0 - 1e-12)).map(|k| Law::density(&law, k as f64)).sum();
            assert!(below >= 0.5 && above >= 0.5, "{t}");
        }
        // (scipy: binom.sf(55, 100, 0.5) = 0.135627)
        assert!(near(bet_ahead(100), 0.135_626_512_036_917, 1e-9));
        assert_eq!(wins_ahead(100), 56);
    }

    /// The log-normal's own numbers: its centres, its middle 95 %, its moments, no moment
    /// generating function, and what products, powers, reciprocals and sums do.
    #[test]
    fn the_log_normal_is_what_the_panel_says() {
        for (mu, sigma) in [(0.0, 0.1), (0.0, 1.0), (-0.7, 0.5), (1.3, 2.0), (0.0, SIGMA[1])] {
            let law = law_of(mu, sigma);
            let [peak, median, mean] = centres(mu, sigma);
            assert!(near(peak, Law::mode(&law).unwrap(), 1e-12) && near(median, Law::median(&law), 1e-9) && near(mean, Law::mean(&law).unwrap(), 1e-12));
            assert!(peak < median && median < mean);
            let z = z_middle();
            let (lo, hi) = ((mu - z * sigma).exp(), (mu + z * sigma).exp());
            assert!(near(Law::cdf(&law, hi) - Law::cdf(&law, lo), 0.95, 1e-9) && near(hi / median, median / lo, 1e-12));
            assert!(near(Law::cdf(&law, mean), normal_cdf(0.5 * sigma), 1e-9));
            for k in 1..=4u32 {
                let kf = k as f64;
                let q = laws::moment_by_quadrature(&law, k, 0.0);
                assert!(near(q, (kf * mu + 0.5 * kf * kf * sigma * sigma).exp(), 1e-7), "{mu} {sigma} {k}: {q}");
            }
            assert!(Law::mgf(&law, 1e-3).is_none() && Law::mgf(&law, -1.0).is_some());
        }
        // E[e^{tX}] diverges for t > 0: the integrand e^{tx} f(x) grows without end (in
        // logarithms: tx + ln f(x), for t = 0.01)
        let law = law_of(0.0, 1.0);
        let ln_integrand: Vec<f64> = [1e4, 1e5, 1e6, 1e7].iter().map(|x| 0.01 * x + Law::ln_density(&law, *x)).collect();
        assert!(ln_integrand.windows(2).all(|w| w[1] > w[0]) && ln_integrand[0] > 40.0, "{ln_integrand:?}");
        // products, powers and reciprocals: the density of XY (by Mellin convolution), of
        // X^c and of 1/X (by a change of variable) are those of log-normals
        let (x, y) = (law_of(0.2, 0.6), law_of(-0.5, 0.8));
        let xy = law_of(-0.3, (0.6f64 * 0.6 + 0.8 * 0.8).sqrt());
        for z in [0.2, 0.7, 1.0, 2.5, 6.0] {
            let conv = laws::integrate(|u| if u > 0.0 { Law::density(&x, u) * Law::density(&y, z / u) / u } else { 0.0 }, 0.0, f64::INFINITY);
            assert!(near(conv, Law::density(&xy, z), 1e-8), "{z}: {conv}");
            for c in [-1.0, 0.5, 3.0] {
                let w: f64 = z;
                let by_change = Law::density(&x, w.powf(1.0 / c)) * (w.powf(1.0 / c - 1.0) / c).abs();
                assert!(near(by_change, Law::density(&law_of(0.2 * c, 0.6 * c.abs()), w), 1e-10), "{z} {c}");
            }
        }
        // a sum of two is not log-normal: ln(X + Y) for two with μ = 0, σ = 1 has skewness
        // 0.082, where a normal number's is 0
        let phi = |z: f64| (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let expect2 = |g: &dyn Fn(f64, f64) -> f64| laws::integrate(|a| phi(a) * laws::integrate(|b| phi(b) * g(a, b), -12.0, 12.0), -12.0, 12.0);
        let l = |a: f64, b: f64| (a.exp() + b.exp()).ln();
        let m = expect2(&|a, b| l(a, b));
        let v = expect2(&|a, b| (l(a, b) - m).powi(2));
        let skew = expect2(&|a, b| (l(a, b) - m).powi(3)) / v.powf(1.5);
        assert!((skew - 0.082).abs() < 0.001, "{skew}");
    }

    /// The tail: heavier than an exponential's, lighter than any power's, and the power
    /// law fitted to it as close as said over its range.
    #[test]
    fn the_tail_lies_between() {
        let law = law_of(0.0, 2.0);
        let mean = Law::mean(&law).unwrap();
        let fit = PowerFit::of(&law);
        // over the fit's range the two are within its worst factor, which is reached
        let mut worst = 1.0f64;
        for i in 0..=1000 {
            let x = fit.from * (fit.to / fit.from).powf(i as f64 / 1000.0);
            let r = Law::survival(&law, x) / fit.survival(x);
            worst = worst.max(r.max(1.0 / r));
        }
        assert!(worst <= fit.worst * (1.0 + 1e-9) && worst > fit.worst * 0.999, "{worst} {}", fit.worst);
        // far out: over the exponential with the same mean by more and more, under any
        // power x^-α by more and more
        let xs: Vec<f64> = (1..=6).map(|k| 10f64.powi(k)).collect();
        let over: Vec<f64> = xs.iter().map(|x| Law::survival(&law, *x).ln() + x / mean).collect();
        assert!(over.windows(2).all(|w| w[1] > w[0]) && over[5] > 1e5, "{over:?}");
        // (for a power as steep as x^-3 only from about e^(3σ²) = 1.6 × 10^5 on: further
        // out than the fit's range by far)
        for alpha in [0.5, 1.0, 3.0] {
            let under: Vec<f64> = [1e6, 1e8, 1e10, 1e12].iter().map(|x| Law::survival(&law, *x).ln() + alpha * x.ln()).collect();
            assert!(under.windows(2).all(|w| w[1] < w[0]), "{alpha}: {under:?}");
        }
        // the fit's slope is the same for every median (a change of scale only moves it)
        let other = PowerFit::of(&law_of(1.5, 2.0));
        assert!(near(other.alpha, fit.alpha, 1e-9) && near(other.worst, fit.worst, 1e-9));
    }

    /// The fitted sample's way: over many samples e^m lands by the median, and
    /// e^(m + s²/2) by the mean.
    #[test]
    fn the_exponential_of_the_mean_log_estimates_the_median() {
        let (mut by_m, mut by_ms) = (0.0, 0.0);
        let n = 400;
        for seed in 0..n {
            let z = normals(9000 + seed, FITTED);
            let fit = Fit::of(&z.iter().map(|z| z.exp()).collect::<Vec<_>>());
            by_m += fit.median / n as f64;
            by_ms += fit.mean / n as f64;
        }
        assert!((by_m - 1.0).abs() < 0.02 && (by_ms - 1.0f64.exp().sqrt()).abs() < 0.03, "{by_m} {by_ms}");
    }

    /// The axis that turns: the share across and the value are each other's inverse, and
    /// the slope is the share's rate of change.
    #[test]
    fn the_turning_axis_is_consistent() {
        for s in [0.0, 0.3, 0.75, 1.0] {
            let sc = Scale { lin: [0.0, 6.0], log: [-1.6, 1.2], s };
            for x in [0.05, 0.3, 1.0, 2.7, 6.0, 14.0] {
                let f = sc.frac(x);
                assert!(near(sc.value(f), x, 1e-9), "{s} {x}");
                let h = 1e-6 * x;
                assert!(near((sc.frac(x + h) - sc.frac(x - h)) / (2.0 * h), sc.slope(x), 1e-5), "{s} {x}");
            }
            assert!(sc.value(f64::NAN).is_nan());
        }
        // the density per share has area 1 on any of them
        let law = law_of(0.0, 0.7);
        for s in [0.0, 0.5, 1.0] {
            let sc = shape_scale(0.0, 0.7, s);
            let area = laws::integrate(|f| {
                let x = sc.value(f);
                if x > 0.0 { Law::density(&law, x) / sc.slope(x) } else { 0.0 }
            }, sc.frac(1e-9).max(-50.0), sc.frac(Law::upper_quantile(&law, 1e-15)));
            assert!(near(area, 1.0, 1e-6), "{s}: {area}");
        }
    }

    /// The layout of every window: inside it, the head above the charts, room for each.
    #[test]
    fn the_layout_fits_every_window() {
        for pane in PANES {
            for fitted in [false, true] {
                for (w, h, inset) in [(1075.0, 1000.0, 0.0), (1400.0, 760.0, 0.0), (390.0, 756.0, 44.0), (578.0, 700.0, 0.0), (700.0, 500.0, 0.0), (3000.0, 2000.0, 0.0), (1100.0, 700.0, 0.0)] {
                    let lay = Layout::of(Vec2::new(w, h), inset, pane, fitted);
                    let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= inset && b.x <= w + 0.5 && b.y <= h + 0.5 && b.x >= a.x && b.y >= a.y;
                    assert!(!lay.compact, "{pane:?} {w}x{h}");
                    for r in [lay.a, lay.b, lay.strip].into_iter().filter(|r| *r != NOWHERE) {
                        assert!(inside(r), "{pane:?} {w}x{h}: {r:?}");
                    }
                    let head = lay.tabs.iter().chain(lay.tools.iter().map(|t| &t.1)).fold(0.0f32, |m, r| m.max(r.1.y));
                    assert!(lay.tabs.iter().chain(lay.tools.iter().map(|t| &t.1)).all(|r| inside(*r)), "{pane:?} {w}x{h}");
                    assert!(head < lay.a.0.y - 30.0, "{pane:?} {w}x{h}");
                    // the buttons do not overlap
                    let all: Vec<Rect> = lay.tabs.iter().copied().chain(lay.tools.iter().map(|t| t.1)).collect();
                    for (i, a) in all.iter().enumerate() {
                        for b in &all[..i] {
                            assert!(a.0.x >= b.1.x || b.0.x >= a.1.x || a.0.y >= b.1.y || b.0.y >= a.1.y, "{pane:?} {w}x{h}: {a:?} {b:?}");
                        }
                    }
                    let tall = if h >= 640.0 { 160.0 } else { 90.0 };
                    assert!(lay.a.1.y - lay.a.0.y > tall && lay.a.1.x - lay.a.0.x > 180.0, "{pane:?} {w}x{h}: {:?}", lay.a);
                }
            }
            let lay = Layout::of(Vec2::new(240.0, 180.0), 44.0, pane, true);
            assert!(lay.compact);
        }
    }

    /// After a change the picture glides to the new one and comes to rest exactly there,
    /// at any frame rate; the axis turns over a visible time.
    #[test]
    fn glides_arrive_and_stop() {
        for hz in [30.0f32, 60.0, 144.0] {
            let mut s = run(2);
            s.follow(1.0 / hz, true);
            assert!(!s.look.moving);
            s.log_axis = true;
            s.sigma = 2.0;
            let mut frames = 0;
            loop {
                s.follow(1.0 / hz, false);
                frames += 1;
                if !s.look.moving {
                    break;
                }
                assert!((frames as f32) < 3.0 * hz, "still gliding after three seconds at {hz} Hz");
            }
            assert!(frames as f32 > 0.4 * hz, "arrived in {frames} frames at {hz} Hz");
            assert_eq!((s.look.turn.shown, s.look.law.get(1)), (1.0, 2.0));
        }
    }

    /// The films play in their time, by the scene's clock, and come to rest.
    #[test]
    fn the_films_play_and_rest() {
        let mut s = LogNormal::create();
        s.set_up(3);
        assert!(s.bet_film.playing && s.bet_film.at() == 0.0);
        let dt = 1.0 / 60.0;
        let mut frames = 0;
        while s.bet_film.advance(dt) {
            frames += 1;
            assert!(frames < 2000);
        }
        let want = film_seconds(ROUNDS) * 60.0;
        assert!((frames as f64 - want).abs() < 2.0, "{frames} frames");
        assert_eq!(s.bet_film.at(), ROUNDS as f64);
        // nothing moves while the scene's time stands still
        s.set_up(0);
        let at = s.film.at();
        s.film.advance(0.0);
        assert_eq!(s.film.at(), at);
    }

    /// The handles' arithmetic: a median put where it is dragged, σ set by the top of the
    /// middle 95 %, both kept in their ranges, whatever comes.
    #[test]
    fn the_settings_stay_in_their_ranges() {
        let mut s = run(2);
        s.set_law(2.0f64.ln(), 0.5);
        assert!(near(s.mu.exp(), 2.0, 1e-12) && s.sigma == 0.5);
        for (mu, sigma) in [(f64::NAN, f64::NAN), (-50.0, 0.0), (50.0, 1e9), (f64::INFINITY, -1.0)] {
            s.set_law(mu, sigma);
            assert!(s.mu.is_finite() && s.mu.exp() >= MEDIAN[0] * 0.999 && s.mu.exp() <= MEDIAN[1] * 1.001 && s.sigma >= SIGMA[0] && s.sigma <= SIGMA[1]);
        }
        // products at the ends of their settings: every number finite
        for (factors, spread, steps) in [(Factors::Small, 0.0, 0), (Factors::Small, 5.0, 1000), (Factors::OneLarge, SPREAD[1], 1), (Factors::Same, SPREAD[0], MOST_STEPS)] {
            s.set_products(factors, spread, steps);
            let r = &s.run;
            assert!(r.logs.iter().all(|v| v.is_finite()) && r.mean.iter().chain(&r.median).all(|v| v.is_finite() && *v > 0.0));
            assert!(run_ranges(r).iter().all(|v| v.is_finite()));
            for t in [0.0, 0.5, r.steps as f64, 1e9, f64::NAN] {
                let (m, v) = r.factors.log_law(r.spread, t);
                assert!(m.is_finite() && v.is_finite() && v >= 0.0);
            }
        }
        // the shape's and the tail's ranges at the ends of σ and the median
        for (mu, sigma) in [(MEDIAN[0].ln(), SIGMA[0]), (MEDIAN[1].ln(), SIGMA[1]), (0.0, SIGMA[1])] {
            let sc = shape_scale(mu, sigma, 0.5);
            assert!(sc.lin[1] > 0.0 && sc.log[1] > sc.log[0] && sc.lin.iter().chain(&sc.log).all(|v| v.is_finite()));
            assert!(tail_ranges(mu, sigma, true).iter().all(|v| v.is_finite()));
            let t = Twins::of(mu, sigma);
            assert!(t.far.is_finite() && t.chances.iter().all(|c| c.is_finite() && *c >= 0.0), "{t:?}");
        }
    }

    /// Print the numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        let s = LogNormal::create();
        let run = Run::make(&s.draws, Factors::Small, 0.3, 30);
        let v = run.values(30);
        println!("products: mean {} median {} ahead {} largest {} gap {} exact gap {}", run.mean[30], run.median[30], run.ahead[30], v.iter().copied().fold(0.0, f64::max), run.gap(), exact_gap(0.3, 30, 1e-3));
        // the tail's draws against both curves over the fit's range
        let law = law_of(0.0, 2.0);
        let fit = PowerFit::of(&law);
        let n = s.tail_z.len() as f64;
        let (mut to_ln, mut to_pw) = (0.0f64, 0.0f64);
        for (i, z) in s.tail_z.iter().enumerate() {
            let x = (2.0 * z).exp();
            let emp = (n - i as f64 - 0.5) / n;
            if (0.01..=0.1).contains(&emp) {
                to_ln = to_ln.max((emp / Law::survival(&law, x)).ln().abs());
                to_pw = to_pw.max((emp / fit.survival(x)).ln().abs());
            }
        }
        // the samples tried for the tail (`TAIL_SEED` is one): how far their top tenth
        // strays from the curve, their largest gap to it, and how tightly any five of
        // their top tenth crowd together
        for seed in 2000..2030u64 {
            let mut z = normals(SEED.wrapping_add(seed), TAIL_DRAWS);
            z.sort_by(f64::total_cmp);
            let n = z.len() as f64;
            let (mut worst, mut ks) = (0.0f64, 0.0f64);
            for (i, v) in z.iter().enumerate() {
                let emp = (n - i as f64 - 0.5) / n;
                ks = ks.max((1.0 - emp - normal_cdf(*v)).abs());
                if (0.001..=0.1).contains(&emp) {
                    worst = worst.max((emp / (1.0 - normal_cdf(*v))).ln().abs());
                }
            }
            let crowd = z[900..].windows(5).map(|w| w[4] - w[0]).fold(f64::INFINITY, f64::min);
            println!("seed {seed}: tail within x{:.3}, ks {:.4}, tightest five in the top tenth {:.4}", worst.exp(), ks, crowd);
        }
        println!("tail draws within ×{} of the log-normal, ×{} of the power law", to_ln.exp(), to_pw.exp());
    }
}
