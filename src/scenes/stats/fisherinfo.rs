//! Fisher information: how much one observation says about a parameter.
//!
//! A model at its true parameter θ₀ (a coin, counts, a bell's centre, a Cauchy's centre,
//! or the top of a uniform's range) gives observations one by one; each is drawn with
//! its score, the slope of ln f(x | θ) in θ at θ₀, as an arrow, and the scores pile up
//! sideways: their mean comes to 0 and their variance to the Fisher information I(θ₀).
//! Beside the story, one of five lenses: the log-likelihood of the first n observations
//! sharpening, with the two averages that both come to I (the squared score and the
//! curvature); the piles of competing estimates from many samples of 10, 100 and 1 000
//! against the limit 1/(nI); the same family of coins on three rulers (p, the log-odds
//! and arcsin √p); the Kullback–Leibler divergence between neighbouring models against
//! ½ I δ²; and a bell with both its centre and its spread unknown, the cloud of
//! estimates in the ellipse of the inverse information matrix.
//!
//! Conventions: the bell's spread σ is known where only its centre is estimated; the
//! Cauchy has width (scale) 1; the uniform runs from 0 to θ. Counts are Poisson, of mean
//! λ. The sample variance divides by n − 1; the bell's σ̂ in the two-unknowns lens is the
//! maximum-likelihood one, dividing by n. "Variance ÷ the limit" is n Var(θ̂) I(θ₀),
//! the variance of an estimate in units of 1/(nI); for the uniform, whose support moves
//! with θ, "I" is E[s²] = 1/θ², which the formula would use.

use super::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, AnyLaw, Family, Law};
use crate::math::stats::Dist;

pub const DEF: SceneDef = SceneDef {
    id: "fisherinfo",
    title: "Fisher information",
    group: TOGETHER,
    blurb: "How much one observation says about a parameter: the spread of the score, the curvature of the log-likelihood, and the limit it puts, in a smooth model, on any unbiased estimate.",
    make: |_| Box::new(FisherScene::create()),
};

// ----- the sizes of things -------------------------------------------------------------------

/// Observations in the story's run.
const STORY_N: usize = 1000;
/// Seconds of the scene's time the run takes (on a logarithmic clock: 10 observations
/// by a third of it, 100 by two thirds).
const STORY_SECONDS: f64 = 14.0;
/// The first so many observations keep their score's arrow on the picture.
const ARROWS: usize = 16;
/// The share of an observation's time on the story's clock spent falling into place;
/// in the rest it is counted in, in part.
const FALL: f64 = 0.55;
/// The sample sizes of the limit and of the two unknowns.
const SIZES: [usize; 3] = [10, 100, 1000];
/// Samples of each size for the limit, and how many are made a second.
const REPS: usize = 4000;
const LIMIT_RATE: f32 = 1000.0;
/// Samples of each size for the cloud of two unknowns, and how many a second.
const CLOUD_REPS: usize = 2000;
const CLOUD_RATE: f32 = 800.0;
/// Bins of the pile of scores, and of each pile of estimates.
const PILE_BINS: usize = 36;
const LIMIT_BINS: usize = 48;
/// How far the piles of estimates reach either side of 0, in units of the limit's
/// spread 1/√I.
const LIMIT_REACH: f64 = 4.0;
/// The coins on the rulers.
const COINS: usize = 13;
/// The sample size whose standard error the rulers show.
const RULER_N: f64 = 100.0;
/// Where something not drawn this frame waits: off the picture, where `eidos motion`
/// does not follow it.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);
/// The seed of the story's first sample, of the limit's samples and of the cloud's.
const SEED: u64 = 7;
/// The χ² quantile with two degrees of freedom that bounds 95 %: −2 ln 0.05.
fn chi2_95() -> f64 {
    -2.0 * 0.05f64.ln()
}

// ----- the models ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A coin: 1 (heads) with chance p, else 0.
    Coin,
    /// A count, Poisson of mean λ.
    Counts,
    /// A bell of known spread σ, its centre μ the parameter.
    Bell,
    /// A Cauchy of width 1, its centre θ the parameter.
    Cauchy,
    /// Uniform from 0 to θ.
    Top,
}

impl Kind {
    const ALL: [Kind; 5] = [Kind::Coin, Kind::Counts, Kind::Bell, Kind::Cauchy, Kind::Top];

    fn index(self) -> usize {
        self as usize
    }

    /// Its name on a button.
    fn word(self) -> &'static str {
        match self {
            Kind::Coin => "a coin",
            Kind::Counts => "counts",
            Kind::Bell => "a bell",
            Kind::Cauchy => "a Cauchy",
            Kind::Top => "a uniform",
        }
    }

    /// The parameter's symbol.
    fn symbol(self) -> &'static str {
        match self {
            Kind::Coin => "p",
            Kind::Counts => r"\lambda",
            Kind::Bell => r"\mu",
            Kind::Cauchy | Kind::Top => r"\theta",
        }
    }

    /// The setting each model opens with: p, λ, σ, (none), θ.
    fn opening(self) -> f64 {
        match self {
            Kind::Coin => 0.2,
            Kind::Counts => 4.0,
            Kind::Bell => 1.0,
            Kind::Cauchy => 0.0,
            Kind::Top => 1.0,
        }
    }

    /// The range of its setting's slider.
    fn setting_range(self) -> [f64; 2] {
        match self {
            Kind::Coin => [0.02, 0.98],
            Kind::Counts => [0.2, 30.0],
            Kind::Bell => [0.25, 4.0],
            Kind::Cauchy => [0.0, 0.0],
            Kind::Top => [0.25, 10.0],
        }
    }
}

/// A model at its truth: the kind, the true value θ₀ of its parameter, and the bell's
/// known spread.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Model {
    kind: Kind,
    theta: f64,
    sigma: f64,
}

impl Model {
    /// The model of a kind at its setting (p, λ, σ for the bell, nothing for the Cauchy,
    /// θ for the uniform), the setting kept to its slider's range.
    fn new(kind: Kind, setting: f64) -> Model {
        let [lo, hi] = kind.setting_range();
        let s = if setting.is_finite() { setting.max(lo).min(hi) } else { kind.opening() };
        match kind {
            Kind::Coin | Kind::Counts | Kind::Top => Model { kind, theta: s, sigma: 1.0 },
            Kind::Bell => Model { kind, theta: 0.0, sigma: s },
            Kind::Cauchy => Model { kind, theta: 0.0, sigma: 1.0 },
        }
    }

    /// The law of one observation when the parameter is `theta` (the rest as it is).
    fn law(&self, theta: f64) -> AnyLaw {
        match self.kind {
            Kind::Coin => Dist::Bernoulli { p: theta }.into(),
            Kind::Counts => Dist::Poisson { mean: theta }.into(),
            Kind::Bell => Dist::Normal { mean: theta, sd: self.sigma }.into(),
            Kind::Cauchy => Dist::Cauchy { centre: theta, scale: 1.0 }.into(),
            Kind::Top => Dist::Uniform { lo: 0.0, hi: theta }.into(),
        }
    }

    /// The law at the truth.
    fn truth(&self) -> AnyLaw {
        self.law(self.theta)
    }

    fn discrete(&self) -> bool {
        matches!(self.kind, Kind::Coin | Kind::Counts)
    }

    /// A value the parameter can take.
    fn possible(&self, theta: f64) -> bool {
        match self.kind {
            Kind::Coin => theta > 0.0 && theta < 1.0,
            Kind::Counts | Kind::Top => theta > 0.0 && theta.is_finite(),
            Kind::Bell | Kind::Cauchy => theta.is_finite(),
        }
    }

    /// The score of an observation x: ∂/∂θ ln f(x | θ) at the truth (not a number where
    /// x cannot come from the model).
    fn score(&self, x: f64) -> f64 {
        let t = self.theta;
        match self.kind {
            Kind::Coin => x / t - (1.0 - x) / (1.0 - t),
            Kind::Counts => x / t - 1.0,
            Kind::Bell => (x - t) / (self.sigma * self.sigma),
            Kind::Cauchy => {
                let u = x - t;
                2.0 * u / (1.0 + u * u)
            }
            Kind::Top => {
                if (0.0..=t).contains(&x) {
                    -1.0 / t
                } else {
                    f64::NAN
                }
            }
        }
    }

    /// The curvature (downward) of ln f(x | θ) at the truth: −∂²/∂θ² ln f(x | θ).
    fn curvature(&self, x: f64) -> f64 {
        let t = self.theta;
        match self.kind {
            Kind::Coin => x / (t * t) + (1.0 - x) / ((1.0 - t) * (1.0 - t)),
            Kind::Counts => x / (t * t),
            Kind::Bell => 1.0 / (self.sigma * self.sigma),
            Kind::Cauchy => {
                let u = x - t;
                let d = 1.0 + u * u;
                2.0 * (1.0 - u * u) / (d * d)
            }
            Kind::Top => {
                if (0.0..=t).contains(&x) {
                    -1.0 / (t * t)
                } else {
                    f64::NAN
                }
            }
        }
    }

    /// The Fisher information of one observation at the truth (the library's, where it
    /// has the model). For the uniform, E[s²] = 1/θ²: what the formula would take, though
    /// its conditions fail.
    fn info(&self) -> f64 {
        let t = self.theta;
        match self.kind {
            Kind::Coin => laws::Model::Bernoulli.fisher(t),
            Kind::Counts => laws::Model::Poisson.fisher(t),
            Kind::Bell => laws::Model::NormalMean { sd: self.sigma }.fisher(t),
            // 1/(2γ²) for a Cauchy of width γ (a test holds it to the quadrature)
            Kind::Cauchy => 0.5,
            Kind::Top => 1.0 / (t * t),
        }
    }

    /// The Kullback–Leibler divergence KL(f(· | θ₀) ‖ f(· | θ₀ + δ)): exact, from the
    /// exponential family's A where the model is in it; infinite where θ₀ + δ cannot be,
    /// or (the uniform) where it would put no chance where θ₀ puts some.
    fn kl(&self, delta: f64) -> f64 {
        let (t, u) = (self.theta, self.theta + delta);
        if !self.possible(u) {
            return f64::INFINITY;
        }
        let family = |fam: Family| fam.kl_divergence(&fam.natural(&[t]), &fam.natural(&[u]));
        match self.kind {
            Kind::Coin => family(Family::Bernoulli),
            Kind::Counts => family(Family::Poisson),
            Kind::Bell => family(Family::NormalKnownVariance { variance: self.sigma * self.sigma }),
            // between two Cauchys of width 1: ln((4 + δ²)/4)
            Kind::Cauchy => (0.25 * delta * delta).ln_1p(),
            Kind::Top => {
                if delta < 0.0 {
                    f64::INFINITY
                } else {
                    (u / t).ln()
                }
            }
        }
    }

    /// The story's charts across: where the observations fall.
    fn x_range(&self) -> [f64; 2] {
        let t = self.theta;
        match self.kind {
            Kind::Coin => [-0.7, 1.7],
            Kind::Counts => [-0.6, (t + 4.2 * t.sqrt() + 2.0).ceil() + 0.6],
            Kind::Bell => [t - 4.0 * self.sigma, t + 4.0 * self.sigma],
            Kind::Cauchy => [t - 8.0, t + 8.0],
            Kind::Top => [-0.25 * t, 1.25 * t],
        }
    }

    /// The score chart's range up: the scores of the values across (with a little room).
    fn score_range(&self) -> [f64; 2] {
        let t = self.theta;
        let (lo, hi) = match self.kind {
            Kind::Coin => (-1.0 / (1.0 - t), 1.0 / t),
            Kind::Counts => (-1.0, self.x_range()[1] / t - 1.0),
            Kind::Bell => (-4.0 / self.sigma, 4.0 / self.sigma),
            Kind::Cauchy => (-1.0, 1.0),
            Kind::Top => (-1.6 / t, 1.6 / t),
        };
        let pad = 0.08 * (hi - lo);
        [lo - pad, hi + pad]
    }

    /// The range of θ the log-likelihood is drawn over.
    fn window(&self) -> [f64; 2] {
        let t = self.theta;
        let w = 4.0 / self.info().sqrt();
        match self.kind {
            Kind::Coin => [0.0, 1.0],
            Kind::Counts => [(t - w).max(0.0), t + w],
            Kind::Bell | Kind::Cauchy => [t - w, t + w],
            Kind::Top => [0.6 * t, 1.6 * t],
        }
    }

    /// The values of θ the log-likelihood is worked out at: evenly across the window, and
    /// closer together near the truth, where the peaks of large samples are.
    fn grid(&self) -> Vec<f64> {
        let [a, b] = self.window();
        let t = self.theta;
        let near = match self.kind {
            Kind::Top => [t * 0.96, t * 1.04],
            _ => {
                let w = 0.5 / self.info().sqrt();
                [t - w, t + w]
            }
        };
        let mut g: Vec<f64> = (0..=400).map(|i| a + (b - a) * i as f64 / 400.0).collect();
        g.extend((0..=200).map(|i| near[0] + (near[1] - near[0]) * i as f64 / 200.0));
        g.retain(|v| *v >= a && *v <= b && self.possible(*v));
        g.sort_by(f64::total_cmp);
        g.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
        g
    }

    /// The estimators the limit lens compares, the first of them the maximum-likelihood
    /// estimate (but for the uniform, whose m.l.e., the largest value, is biased).
    fn estimators(&self) -> &'static [Est] {
        match self.kind {
            Kind::Coin => &[Est::Mean, Est::Laplace],
            Kind::Counts => &[Est::Mean, Est::Variance],
            Kind::Bell => &[Est::Mean, Est::Median],
            Kind::Cauchy => &[Est::CauchyMle, Est::Median, Est::Mean],
            Kind::Top => &[Est::Top, Est::TwiceMean],
        }
    }

    /// The parameter's value written for a caption: `p = 0.2`.
    fn truth_text(&self) -> String {
        format!("{} = {}", self.kind.symbol(), num_short(self.theta, 3))
    }
}

// ----- estimators --------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Est {
    /// The sample's mean (for a coin, the share of heads).
    Mean,
    /// (heads + 1)/(n + 2): pulled towards ½, biased.
    Laplace,
    /// The sample's variance, dividing by n − 1 (unbiased for a Poisson's λ).
    Variance,
    /// The middle value (for an even count, halfway between the two middle ones).
    Median,
    /// The maximum-likelihood estimate of a Cauchy's centre.
    CauchyMle,
    /// (n + 1)/n times the largest value: unbiased for the top of a uniform.
    Top,
    /// Twice the mean: unbiased for the top of a uniform.
    TwiceMean,
}

impl Est {
    /// Its name on the picture.
    fn name(self, kind: Kind) -> &'static str {
        match (self, kind) {
            (Est::Mean, Kind::Coin) => r"the share of heads, $h/n$",
            (Est::Mean, _) => "the mean",
            (Est::Laplace, _) => r"$(h + 1)/(n + 2)$",
            (Est::Variance, _) => r"the sample's variance $s^2$",
            (Est::Median, _) => "the median",
            (Est::CauchyMle, _) => "the maximum-likelihood estimate",
            (Est::Top, _) => r"$(n + 1)/n$ times the largest",
            (Est::TwiceMean, _) => "twice the mean",
        }
    }

    /// Whether its estimates are unbiased (where they have a mean).
    fn unbiased(self) -> bool {
        self != Est::Laplace
    }

    /// The estimate from a sample (whose order it may change).
    fn of(self, xs: &mut [f64]) -> f64 {
        let n = xs.len();
        if n == 0 {
            return f64::NAN;
        }
        let nf = n as f64;
        let sum: f64 = xs.iter().sum();
        match self {
            Est::Mean => sum / nf,
            Est::Laplace => (sum + 1.0) / (nf + 2.0),
            Est::Variance => {
                let m = sum / nf;
                if n < 2 {
                    0.0
                } else {
                    xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (nf - 1.0)
                }
            }
            Est::Median => median_of(xs),
            Est::CauchyMle => {
                let start = median_of(xs);
                cauchy_mle(xs, start)
            }
            Est::Top => xs.iter().copied().fold(f64::NEG_INFINITY, f64::max) * (nf + 1.0) / nf,
            Est::TwiceMean => 2.0 * sum / nf,
        }
    }
}

/// The middle value of a sample (halfway between the two middle ones of an even count),
/// found by selection: the sample's order changes.
fn median_of(xs: &mut [f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return f64::NAN;
    }
    let (_, mid, _) = xs.select_nth_unstable_by(n / 2, f64::total_cmp);
    let upper = *mid;
    if n % 2 == 1 {
        return upper;
    }
    let lower = xs[..n / 2].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    0.5 * (lower + upper)
}

/// The log-likelihood of a Cauchy's centre t, for width 1, but for its constant:
/// −Σ ln(1 + (x − t)²).
fn cauchy_loglik(xs: &[f64], t: f64) -> f64 {
    -xs.iter().map(|x| ((x - t) * (x - t)).ln_1p()).sum::<f64>()
}

/// The highest point of a Cauchy centre's log-likelihood that climbing from `start`
/// reaches: Newton's steps, each halved until the log-likelihood rises.
fn cauchy_climb(xs: &[f64], start: f64) -> f64 {
    let mut t = start;
    let mut l = cauchy_loglik(xs, t);
    for _ in 0..80 {
        let (mut g, mut h) = (0.0, 0.0);
        for x in xs {
            let u = x - t;
            let d = 1.0 + u * u;
            g += 2.0 * u / d;
            h += 2.0 * (1.0 - u * u) / (d * d);
        }
        // where the curve is not bending down, a modest step uphill instead
        let mut step = if h > 0.0 { g / h } else { g.signum() * 0.5 };
        if !step.is_finite() || step == 0.0 {
            break;
        }
        let mut moved = false;
        for _ in 0..50 {
            let next = t + step;
            let ln = cauchy_loglik(xs, next);
            if ln >= l {
                (t, l, moved) = (next, ln, true);
                break;
            }
            step *= 0.5;
        }
        if !moved || step.abs() <= 1e-12 * (1.0 + t.abs()) {
            break;
        }
    }
    t
}

/// The maximum-likelihood estimate of a Cauchy's centre (width 1): the climb from the
/// median; for a small sample, whose log-likelihood may have several peaks, the highest
/// of the climbs from the median and from every value.
fn cauchy_mle(xs: &[f64], median: f64) -> f64 {
    let mut best = cauchy_climb(xs, median);
    if xs.len() <= 30 {
        let mut top = cauchy_loglik(xs, best);
        for &x in xs {
            let t = cauchy_climb(xs, x);
            let l = cauchy_loglik(xs, t);
            if l > top {
                (best, top) = (t, l);
            }
        }
    }
    best
}

/// The generator of draw set `i` of a stream: each has its own, so that a run is the
/// same however its frames fall.
fn stream_rng(seed: u64, stream: u64, i: usize) -> Rng {
    Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

// ----- the story: observations one by one, their scores piling up -----------------------------

/// A run of observations from the model at its truth, made at once and shown on a
/// logarithmic clock; as each lands, its share of the log-likelihood is added at every
/// value of the grid, and its score to the pile.
#[derive(Clone, Debug)]
struct Story {
    model: Model,
    seed: u64,
    xs: Vec<f64>,
    scores: Vec<f64>,
    /// The averages of s² and of the curvature over the first k + 1 observations.
    avg_sq: Vec<f64>,
    avg_curv: Vec<f64>,
    film: Film,
    /// Observations landed whole (added to the sums and the pile).
    counted: usize,
    /// The values of θ the log-likelihood is worked out at, the laws there, and the
    /// log-likelihood of the observations counted at each.
    grid: Vec<f64>,
    laws: Vec<AnyLaw>,
    sums: Vec<f64>,
    /// The sums as they were at 10 and at 100 observations (empty before).
    ghosts: [Vec<f64>; 2],
    /// The pile of scores: counts in bins over the score chart's range.
    pile: Vec<u32>,
    range: [f64; 2],
    /// Σ s and Σ s² of the scores counted.
    sum_s: f64,
    sum_s2: f64,
}

impl Story {
    fn new(model: Model, seed: u64) -> Story {
        let law = model.truth();
        let mut rng = stream_rng(seed, 1 + model.kind.index() as u64, 0);
        let xs: Vec<f64> = (0..STORY_N).map(|_| law.sample(&mut rng)).collect();
        let scores: Vec<f64> = xs.iter().map(|&x| model.score(x)).collect();
        let curvs: Vec<f64> = xs.iter().map(|&x| model.curvature(x)).collect();
        let running = |v: &[f64], sq: bool| -> Vec<f64> {
            let mut sum = 0.0;
            v.iter()
                .enumerate()
                .map(|(i, &s)| {
                    sum += if sq { s * s } else { s };
                    sum / (i + 1) as f64
                })
                .collect()
        };
        let (avg_sq, avg_curv) = (running(&scores, true), running(&curvs, false));
        let grid = model.grid();
        let laws: Vec<AnyLaw> = grid.iter().map(|&t| model.law(t)).collect();
        let sums = vec![0.0; grid.len()];
        let mut film = Film::log(STORY_N as f64, STORY_SECONDS);
        film.play();
        Story {
            model,
            seed,
            xs,
            scores,
            avg_sq,
            avg_curv,
            film,
            counted: 0,
            grid,
            laws,
            sums,
            ghosts: [Vec::new(), Vec::new()],
            pile: vec![0; PILE_BINS],
            range: model.score_range(),
            sum_s: 0.0,
            sum_s2: 0.0,
        }
    }

    /// The bin of the pile a score falls in.
    fn bin(&self, s: f64) -> Option<usize> {
        let [lo, hi] = self.range;
        let k = ((s - lo) / (hi - lo) * PILE_BINS as f64).floor();
        (k >= 0.0 && k < PILE_BINS as f64).then_some(k as usize)
    }

    /// Count observation `counted` in.
    fn add_next(&mut self) {
        let i = self.counted;
        let Some(&x) = self.xs.get(i) else { return };
        for (s, law) in self.sums.iter_mut().zip(&self.laws) {
            *s += law.ln_density(x);
        }
        let s = self.scores[i];
        if let Some(b) = self.bin(s) {
            self.pile[b] += 1;
        }
        self.sum_s += s;
        self.sum_s2 += s * s;
        self.counted += 1;
        if self.counted == 10 {
            self.ghosts[0] = self.sums.clone();
        } else if self.counted == 100 {
            self.ghosts[1] = self.sums.clone();
        }
    }

    /// The clock `dt` seconds on, and every observation it has reached counted in.
    fn advance(&mut self, dt: f32) {
        self.film.advance(dt);
        let reached = (self.film.at() + 1e-9).floor().max(0.0) as usize;
        while self.counted < reached.min(STORY_N) {
            self.add_next();
        }
    }

    /// The whole run at once.
    #[cfg(test)]
    fn finish(&mut self) {
        self.film.seek(self.film.end());
        self.film.pause();
        while self.counted < STORY_N {
            self.add_next();
        }
    }

    /// The share of the next observation landed so far (0 to 1; 0 once all are in).
    fn landing(&self) -> f64 {
        if self.counted >= STORY_N {
            return 0.0;
        }
        (self.film.at() - self.counted as f64).clamp(0.0, 1.0)
    }

    /// How much of the landing observation counts so far: nothing while it falls (the
    /// first `FALL` of its time), then more and more until it is counted whole.
    fn settled(&self) -> f64 {
        ((self.landing() - FALL) / (1.0 - FALL)).clamp(0.0, 1.0)
    }

    /// The mean and the variance (dividing by n) of the scores counted.
    fn score_moments(&self) -> Option<(f64, f64)> {
        (self.counted > 0).then(|| {
            let n = self.counted as f64;
            let m = self.sum_s / n;
            (m, (self.sum_s2 / n - m * m).max(0.0))
        })
    }

    /// The mean and the variance of the scores as drawn: the landing observation counted
    /// in part, so that they move smoothly as it lands (None before the first).
    fn drawn_moments(&self) -> Option<(f64, f64)> {
        let w = self.settled();
        let next = self.scores.get(self.counted).copied().filter(|_| w > 0.0).unwrap_or(0.0);
        let n = self.counted as f64 + w;
        (n > 0.0).then(|| {
            let m = (self.sum_s + w * next) / n;
            (m, ((self.sum_s2 + w * next * next) / n - m * m).max(0.0))
        })
    }

    /// The log-likelihood at every point of the grid, with the landing observation
    /// counted in part (so that the curve changes smoothly), less its highest value.
    fn drawn_loglik(&self) -> Vec<f64> {
        let part = self.settled();
        let next = self.xs.get(self.counted).copied();
        let mut v: Vec<f64> = self
            .sums
            .iter()
            .zip(&self.laws)
            .map(|(s, law)| match next {
                Some(x) if part > 0.0 => s + part * law.ln_density(x),
                _ => *s,
            })
            .collect();
        from_peak(&mut v);
        v
    }

    /// The peak of the log-likelihood as drawn (`drawn_loglik`, the landing observation
    /// in part), and its curvature there, from the parabola through the three points of
    /// the grid round its highest: what the picture marks, moving smoothly as the
    /// observations land (None before the first). No curvature where the highest point
    /// is an end of the grid, or for the uniform, whose peak is a cliff.
    fn drawn_peak(&self, v: &[f64]) -> Option<(f64, Option<f64>)> {
        if self.counted == 0 && self.settled() <= 0.0 {
            return None;
        }
        let i = v.iter().enumerate().fold(0, |b, (i, y)| if *y > v[b] { i } else { b });
        let g = &self.grid;
        if i == 0 || i + 1 >= v.len() || self.model.kind == Kind::Top {
            return g.get(i).map(|t| (*t, None));
        }
        let ((x0, y0), (x1, y1), (x2, y2)) = ((g[i - 1], v[i - 1]), (g[i], v[i]), (g[i + 1], v[i + 1]));
        let a = ((y2 - y1) / (x2 - x1) - (y1 - y0) / (x1 - x0)) / (x2 - x0);
        let b = (y1 - y0) / (x1 - x0) - a * (x0 + x1);
        if !(a < 0.0 && a.is_finite() && b.is_finite()) {
            return Some((x1, None));
        }
        Some(((-b / (2.0 * a)).max(x0).min(x2), Some(-2.0 * a)))
    }

    /// The peak of the log-likelihood of the observations counted: the m.l.e. θ̂, and
    /// the curvature there, J (the observed information; None where the peak is not a
    /// smooth top: on an end of the range of θ, or on the uniform's cliff).
    fn peak(&self) -> Option<(f64, Option<f64>)> {
        let n = self.counted;
        if n == 0 {
            return None;
        }
        let xs = &self.xs[..n];
        let nf = n as f64;
        let sum: f64 = xs.iter().sum();
        let m = self.model;
        Some(match m.kind {
            Kind::Coin => {
                let p = sum / nf;
                (p, (p > 0.0 && p < 1.0).then(|| nf / (p * (1.0 - p))))
            }
            Kind::Counts => {
                let l = sum / nf;
                (l, (l > 0.0).then(|| nf / l))
            }
            Kind::Bell => (sum / nf, Some(nf / (m.sigma * m.sigma))),
            Kind::Cauchy => {
                // the highest point of the grid, then a climb from there
                let i = self.sums.iter().enumerate().fold(0, |b, (i, s)| if *s > self.sums[b] { i } else { b });
                let t = cauchy_climb(xs, self.grid.get(i).copied().unwrap_or(m.theta));
                let j: f64 = xs
                    .iter()
                    .map(|x| {
                        let u = x - t;
                        let d = 1.0 + u * u;
                        2.0 * (1.0 - u * u) / (d * d)
                    })
                    .sum();
                (t, (j > 0.0).then_some(j))
            }
            Kind::Top => (xs.iter().copied().fold(0.0, f64::max), None),
        })
    }

    /// The pile's bars: the share of the scores in each bin, the landing one counted in
    /// part (and the first growing from nothing as it lands).
    fn pile_shares(&self) -> Vec<f64> {
        let part = self.settled();
        let total = (self.counted as f64 + part).max(1.0);
        let next = self.scores.get(self.counted).and_then(|s| self.bin(*s));
        self.pile.iter().enumerate().map(|(b, &c)| (c as f64 + if next == Some(b) { part } else { 0.0 }) / total).collect()
    }
}

/// Values less their largest (those that are numbers), so that the peak is at 0.
fn from_peak(v: &mut [f64]) {
    let top = v.iter().copied().filter(|x| x.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    if top.is_finite() {
        for x in v.iter_mut() {
            *x -= top;
        }
    }
}

// ----- the limit: estimates from many samples ------------------------------------------------

/// Samples of 10, 100 and 1 000 from the model at its truth, and every estimator's
/// error from each, √n (θ̂ − θ₀), made a sample of each size at a time.
#[derive(Clone, Debug)]
struct Limit {
    model: Model,
    seed: u64,
    done: usize,
    /// [size][estimator]: the scaled errors so far.
    errs: Vec<Vec<Vec<f64>>>,
}

impl Limit {
    fn new(model: Model, seed: u64) -> Limit {
        let k = model.estimators().len();
        Limit { model, seed, done: 0, errs: vec![vec![Vec::with_capacity(REPS); k]; SIZES.len()] }
    }

    fn finished(&self) -> bool {
        self.done >= REPS
    }

    /// One more sample of each size.
    fn step(&mut self) {
        if self.finished() {
            return;
        }
        let m = self.model;
        let law = m.truth();
        let mut xs = Vec::with_capacity(SIZES[SIZES.len() - 1]);
        for (k, &n) in SIZES.iter().enumerate() {
            let mut rng = stream_rng(self.seed, 100 + 10 * m.kind.index() as u64 + k as u64, self.done);
            xs.clear();
            xs.extend((0..n).map(|_| law.sample(&mut rng)));
            let root = (n as f64).sqrt();
            for (e, est) in m.estimators().iter().enumerate() {
                let v = est.of(&mut xs);
                self.errs[k][e].push(root * (v - m.theta));
            }
        }
        self.done += 1;
    }

    #[cfg(test)]
    fn finish(&mut self) {
        while !self.finished() {
            self.step();
        }
    }

    /// For size k and estimator e: the mean of the scaled errors and their variance
    /// (dividing by the count less one) times I, which is n Var(θ̂) over the limit 1/I.
    fn measured(&self, k: usize, e: usize) -> Option<(f64, f64)> {
        let v = self.errs.get(k)?.get(e)?;
        if v.len() < 2 {
            return None;
        }
        let n = v.len() as f64;
        let m = v.iter().sum::<f64>() / n;
        let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
        Some((m, var * self.model.info()))
    }
}

// ----- two unknowns: a bell's centre and spread ------------------------------------------------

/// Samples of 10, 100 and 1 000 from the standard bell, and from each the
/// maximum-likelihood estimates of its centre and spread, as √n (μ̂ − 0, σ̂ − 1).
#[derive(Clone, Debug)]
struct Cloud {
    seed: u64,
    done: usize,
    pts: Vec<Vec<(f64, f64)>>,
}

impl Cloud {
    fn new(seed: u64) -> Cloud {
        Cloud { seed, done: 0, pts: vec![Vec::with_capacity(CLOUD_REPS); SIZES.len()] }
    }

    fn finished(&self) -> bool {
        self.done >= CLOUD_REPS
    }

    fn step(&mut self) {
        if self.finished() {
            return;
        }
        let bell = Dist::STANDARD_NORMAL;
        for (k, &n) in SIZES.iter().enumerate() {
            let mut rng = stream_rng(self.seed, 200 + k as u64, self.done);
            let xs: Vec<f64> = (0..n).map(|_| Law::sample(&bell, &mut rng)).collect();
            let nf = n as f64;
            let m = xs.iter().sum::<f64>() / nf;
            let s = (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / nf).sqrt();
            let root = nf.sqrt();
            self.pts[k].push((root * m, root * (s - 1.0)));
        }
        self.done += 1;
    }

    #[cfg(test)]
    fn finish(&mut self) {
        while !self.finished() {
            self.step();
        }
    }

    /// For size k: the share of the points inside the ellipse that holds 95 % of the
    /// limit N(0, I⁻¹), I⁻¹ = diag(1, ½) for the standard bell, and the correlation of
    /// the two coordinates.
    fn measured(&self, k: usize) -> Option<(f64, f64)> {
        let v = self.pts.get(k)?;
        if v.len() < 2 {
            return None;
        }
        let n = v.len() as f64;
        let inside = v.iter().filter(|(a, b)| a * a + 2.0 * b * b <= chi2_95()).count() as f64 / n;
        let (ma, mb) = (v.iter().map(|p| p.0).sum::<f64>() / n, v.iter().map(|p| p.1).sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (a, b) in v {
            sab += (a - ma) * (b - mb);
            saa += (a - ma) * (a - ma);
            sbb += (b - mb) * (b - mb);
        }
        let r = if saa > 0.0 && sbb > 0.0 { sab / (saa * sbb).sqrt() } else { 0.0 };
        Some((inside, r))
    }
}

// ----- the lenses and the experiments ------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The log-likelihood sharpening, and the two averages that come to I.
    Curvature,
    /// Piles of estimates against the limit 1/(nI).
    Limit,
    /// A family of coins (or of counts) on three rulers.
    Rulers,
    /// The divergence between neighbouring models against ½ I δ².
    Distance,
    /// A bell's centre and spread, both unknown.
    Two,
}

impl Lens {
    const ALL: [Lens; 5] = [Lens::Curvature, Lens::Limit, Lens::Rulers, Lens::Distance, Lens::Two];

    fn index(self) -> usize {
        self as usize
    }

    fn word(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Curvature, false) => "curvature",
            (Lens::Curvature, true) => "curve",
            (Lens::Limit, false) => "the limit",
            (Lens::Limit, true) => "limit",
            (Lens::Rulers, _) => "rulers",
            (Lens::Distance, _) => "distance",
            (Lens::Two, false) => "two unknowns",
            (Lens::Two, true) => "two",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    kind: Kind,
    /// The model's setting: p, λ, σ, (none), θ.
    setting: f64,
    lens: Lens,
    /// Which of `SIZES` the limit and the two unknowns show.
    size: usize,
    /// The distance lens's step.
    delta: f64,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "the score balances at the truth",
        caption: r"A coin with $p = 0.2$. A head's score is $1/p = 5$: it pulls $p$ up hard. A tail's is $-1/(1 - p) = -1.25$: it pulls down gently. Heads come a quarter as often as tails, so the pulls balance: $0.2 \times 5 = 0.8 \times 1.25$. In these 1 000 simulated tosses (195 heads) the scores average $-0.031$ (0 in the long run) and their variance is 6.13, against $I(p) = 1/(p(1 - p)) = 6.25$. For a coin a toss's squared score and its curvature are the same number, so in the lens the two averages below lie on top of each other.",
        kind: Kind::Coin,
        setting: 0.2,
        lens: Lens::Curvature,
        size: 1,
        delta: 0.1,
    },
    Trial {
        button: "sharper with more data",
        caption: r"A Cauchy's centre, its values coming one by one. In the first seconds, with three values, the log-likelihood has two peaks; at 10 (faint) one, broad; at 100 (faint) a narrower one; at 1 000 it is close to the parabola with its curvature at the peak, $J = 466$ against $nI = 500$ (the standard error $1/\sqrt J$ is 0.046). Below: a value more than 1 from the true centre bends its log-likelihood the other way (522 of these 1 000 do), yet the curvatures average 0.467 and the squared scores 0.501, both heading for $I = 1/2$.",
        kind: Kind::Cauchy,
        setting: 0.0,
        lens: Lens::Curvature,
        size: 1,
        delta: 0.7,
    },
    Trial {
        button: "mean against median",
        caption: r"A bell of known spread 1: $I(\mu) = 1$, and the limit is $1/n$. The mean is unbiased and reaches it exactly: measured at 0.98, 1.02 and 1.01 times the limit at $n = 10$, 100 and 1 000 (4 000 simulated samples of each; such a measure wobbles by about 2 %). The median is unbiased too, but its variance tends to $\pi/2 = 1.57$ times the limit (64 % efficient): measured 1.36, 1.61 and 1.59. The median ignores how far the other values lie from the middle one, only which side they fall on; for a bell those distances carry information.",
        kind: Kind::Bell,
        setting: 1.0,
        lens: Lens::Limit,
        size: 1,
        delta: 0.5,
    },
    Trial {
        button: "a Cauchy's centre",
        caption: r"A Cauchy has $I = 1/2$, so the limit is $2/n$. Its maximum-likelihood estimate comes to it as $n$ grows: 1.46, 1.02 and 0.99 times the limit at $n = 10$, 100 and 1 000 (4 000 samples each). $n$ times the median's variance tends to $\pi^2/4$, which is $\pi^2/8 = 1.23$ times the limit (81 % efficient): measured 1.63, 1.27 and 1.23. The mean has no variance at all: the mean of $n$ Cauchy values is as spread as one value, and at $n = 1\,000$, 88 % of its $\sqrt n$-scaled errors lie off the chart.",
        kind: Kind::Cauchy,
        setting: 0.0,
        lens: Lens::Limit,
        size: 2,
        delta: 0.7,
    },
    Trial {
        button: "a model the limit does not cover",
        caption: r"Uniform from 0 to $\theta = 1$: the values it can give depend on $\theta$, and the limit's conditions fail. Every score is $-1/\theta$: they do not balance. Put $\operatorname{E}[s^2] = 1/\theta^2$ into the formula all the same and it says $\theta^2/n$. Yet $(n + 1)/n$ times the largest value is unbiased with variance $\theta^2/(n(n + 2))$: measured at 0.087, 0.0097 and 0.0010 times that would-be limit at $n = 10$, 100 and 1 000. Its error shrinks like $1/n$, not $1/\sqrt n$, so its $\sqrt n$-scaled pile collapses to a spike. Even twice the mean, of variance $\theta^2/(3n)$, comes in at about a third: 0.34, 0.33 and 0.33.",
        kind: Kind::Top,
        setting: 1.0,
        lens: Lens::Limit,
        size: 2,
        delta: 0.1,
    },
    Trial {
        button: "another ruler for a coin",
        caption: r"Thirteen coins of one family on three rulers. In $p$, $I = 1/(p(1 - p))$ is largest near 0 and 1: a small step in $p$ is easiest to detect there, and the coins, spaced evenly by information, crowd there. In the log-odds $\eta$, $I$ is multiplied by $(dp/d\eta)^2$ and becomes $p(1 - p)$: largest where in $p$ it was least, and the coins crowd in the middle. In $\arcsin\sqrt p$, $I = 4$ everywhere: equal steps are equally easy to detect, and the coins are evenly spaced. The green bar reaches one standard error for 100 tosses either side: at $p = 0.2$, $\pm 0.040$ in $p$ and $\pm 0.25$ in $\eta$; in $\arcsin\sqrt p$, $\pm 0.050$ wherever the coin is (drag it).",
        kind: Kind::Coin,
        setting: 0.2,
        lens: Lens::Rulers,
        size: 1,
        delta: 0.1,
    },
    Trial {
        button: "how far apart are neighbours?",
        caption: r"A coin with $p = 0.3$ against one with $p = 0.2$: the Kullback–Leibler divergence is 0.0257, and $\tfrac12 I\delta^2 = 0.0312$. At $\delta = 0$ the two curves meet with the same curvature, $I$; $\tfrac12 I\delta^2$ stays within 10 % of the divergence for $-0.037 < \delta < 0.042$. Further out the divergence leans: a step of 0.1 towards 0 costs 0.044, one away 0.026, as coins near 0 are easier to tell apart. In the log-odds, the coin's natural parameter, $I = A''(\eta) = p(1 - p) = 0.16$: the variance of a toss, and the curvature of the exponential family's $A$.",
        kind: Kind::Coin,
        setting: 0.2,
        lens: Lens::Distance,
        size: 1,
        delta: 0.1,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

/// The distance lens's step when a model is chosen: half the limit's spread for one
/// observation, rounded.
fn default_delta(m: Model) -> f64 {
    let d = 0.5 / m.info().sqrt();
    let d = if m.kind == Kind::Top { 0.1 * m.theta } else { d };
    let r = plot::round_step(d * 0.999);
    if r.is_finite() && r > 0.0 {
        r
    } else {
        0.1
    }
}

/// How far either side of the truth the distance lens reaches, as (below, above): 1.2
/// times the limit's spread for one observation, kept to the values the
/// parameter can take.
fn delta_reach(m: Model) -> [f64; 2] {
    let w = 1.2 / m.info().sqrt();
    match m.kind {
        Kind::Coin => [m.theta.min(w), (1.0 - m.theta).min(w)],
        Kind::Counts => [m.theta.min(w), w],
        Kind::Top => [0.6 * m.theta, 0.6 * m.theta],
        _ => [w, w],
    }
}

// ----- the scene ---------------------------------------------------------------------------

pub struct FisherScene {
    kind: Kind,
    /// Each kind's setting (p, λ, σ, none, θ), kept while another is shown.
    settings: [f64; 5],
    story: Story,
    lens: Lens,
    size: usize,
    limit: Limit,
    cloud: Cloud,
    delta: f64,
    pace: crate::clock::Pace,
    cloud_pace: crate::clock::Pace,
    look: Look,
    canvas: Option<Vec2>,
    dragging: bool,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    /// The story's ranges: across, the model chart's top, the score chart's bottom and
    /// top, and the pile's longest bar.
    story: Glide,
    /// The log-likelihood's window, and the peak drawn (θ̂ and ln J).
    window: Glide,
    peak: Glide,
    /// The curvature at the peak as drawn (ln J), and whether there was one last frame.
    curvature: Glide,
    had_curvature: bool,
    /// The two faces' range up.
    faces: Glide,
    /// The limit lens: the piles' reach and top; the ratio chart's range (log₁₀).
    limit: Glide,
    /// The distance lens: its reach either side, its top, and δ as drawn.
    distance: Glide,
    /// The rulers: the true value as drawn.
    rulers: Glide,
    /// The ratio chart's points as drawn (log₁₀ of n Var(θ̂) I, estimator by estimator,
    /// size by size; 0 until enough samples are in).
    ratios: Glide,
    labels: [Labels; 6],
    axes: [Axis; 11],
    moving: bool,
}

// (which chart each `Labels` is for)
const L_LOGLIK: usize = 0;
const L_FACES: usize = 1;
const L_RATIO: usize = 2;
const L_RULERS: usize = 3;
const L_DISTANCE: usize = 4;
const L_TWO: usize = 5;

// (which axis each `Axis` is)
const A_MODEL: usize = 0;
const A_SCORE: usize = 1;
const A_LOGLIK: usize = 2;
const A_FACES: usize = 3;
const A_FACES_Y: usize = 4;
const A_RATIO: usize = 5;
const A_DISTANCE: usize = 6;
const A_DISTANCE_Y: usize = 7;
const A_PILES: usize = 8;
const A_RATIO_Y: usize = 9;
const A_RATIO_D: usize = 10;

impl FisherScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> FisherScene {
        let settings = Kind::ALL.map(Kind::opening);
        let model = Model::new(Kind::Coin, settings[0]);
        let mut s = FisherScene {
            kind: Kind::Coin,
            settings,
            story: Story::new(model, SEED),
            lens: Lens::Curvature,
            size: 1,
            limit: Limit::new(model, SEED),
            cloud: Cloud::new(SEED),
            delta: default_delta(model),
            pace: crate::clock::Pace::default(),
            cloud_pace: crate::clock::Pace::default(),
            look: Look::default(),
            canvas: None,
            dragging: false,
        };
        s.set_up(OPENING);
        s
    }

    /// The model chosen, at its setting.
    fn model(&self) -> Model {
        Model::new(self.kind, self.settings[self.kind.index()])
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.kind = t.kind;
        self.settings[t.kind.index()] = t.setting;
        let m = self.model();
        self.story = Story::new(m, SEED);
        self.limit = Limit::new(m, SEED);
        self.pace.reset();
        self.lens = t.lens;
        self.size = t.size.min(SIZES.len() - 1);
        self.delta = t.delta;
    }

    /// A model or setting chosen: a new run for it (and for the limit), the step of the
    /// distance lens set for it.
    fn choose(&mut self, kind: Kind, setting: f64) {
        self.kind = kind;
        self.settings[kind.index()] = setting;
        let m = self.model();
        if m != self.story.model {
            self.story = Story::new(m, self.story.seed);
            self.limit = Limit::new(m, SEED);
            self.pace.reset();
            self.delta = default_delta(m);
        }
    }

    /// The step of the distance lens, kept to its reach.
    fn set_delta(&mut self, d: f64) {
        let [below, above] = delta_reach(self.model());
        if d.is_finite() {
            self.delta = d.max(-below).min(above);
        }
    }

    /// The coin (or counts) the rulers show: the model if it is one of those two, else
    /// the coin at its setting.
    fn ruler_model(&self) -> Model {
        match self.kind {
            Kind::Counts => self.model(),
            _ => Model::new(Kind::Coin, self.settings[Kind::Coin.index()]),
        }
    }

    /// The work of this frame: the story's clock, and the samples of the limit or of the
    /// two unknowns while their lens is shown.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        self.story.advance(dt);
        if self.lens == Lens::Limit && !self.limit.finished() && dt > 0.0 {
            let mut turn = scene_turn(&mut self.pace, LIMIT_RATE, dt, real_dt);
            while !self.limit.finished() && turn.next() {
                self.limit.step();
            }
            self.pace.end(turn);
        }
        if self.lens == Lens::Two && !self.cloud.finished() && dt > 0.0 {
            let mut turn = scene_turn(&mut self.cloud_pace, CLOUD_RATE, dt, real_dt);
            while !self.cloud.finished() && turn.next() {
                self.cloud.step();
            }
            self.cloud_pace.end(turn);
        }
    }

    /// Is anything coming in?
    fn working(&self) -> bool {
        self.story.film.playing || (self.lens == Lens::Limit && !self.limit.finished()) || (self.lens == Lens::Two && !self.cloud.finished())
    }

    /// Pause the run, go on with it, or (once it has ended) start it again.
    fn toggle_run(&mut self) {
        self.story.film.click();
    }

    /// A new sample for the story.
    fn new_sample(&mut self) {
        self.story = Story::new(self.story.model, self.story.seed.wrapping_add(1));
    }
}

// ----- the layout ----------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the lens: the window is too small for the rest.
    compact: bool,
    /// Text sizes: headings, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// The story's heading (its top-left corner) and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The story's buttons: pause or go on; a new sample.
    run: [Rect; 2],
    /// The charts of the model with its observations, of the scores, and the pile
    /// (their plots' rectangles), and where the scores' numbers are written.
    model_chart: Rect,
    score_chart: Rect,
    pile: Rect,
    numbers: Vec2,
    numbers_width: f32,
    /// The lens's buttons, and the room it is drawn in.
    tabs: [Rect; 5],
    lens: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        // two columns (the story beside the lens) from 700 pixels across; below 1000, in
        // the smaller sizes and shorter words of a phone
        let two = view.x >= 700.0;
        let narrow = view.x < 1000.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 22.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 14.0 };
        let compact = view.y - top < if two { 460.0 } else { 600.0 } || view.x < 300.0;
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            head: Vec2::new(side, top),
            head_width: 0.0,
            run: [none; 2],
            model_chart: none,
            score_chart: none,
            pile: none,
            numbers: Vec2::ZERO,
            numbers_width: 0.0,
            tabs: [none; 5],
            lens: none,
        };
        if compact {
            lay.narrow = true;
            (lay.big, lay.text, lay.small) = (13.0, 11.5, 10.5);
            lay.lens = r(side, top, view.x - side, view.y - 6.0);
            return lay;
        }
        let tab_row = |x0: f32, x1: f32, y: f32, h: f32, gap: f32| -> [Rect; 5] {
            let row = plot::even_row(5, x0, x1, y, h, gap);
            std::array::from_fn(|i| row.get(i).copied().unwrap_or(none))
        };
        let pair = |row: Vec<Rect>| [row.first().copied().unwrap_or(none), row.get(1).copied().unwrap_or(none)];
        let button_h = if narrow { 22.0 } else { 26.0 };
        // the heading, and the run's buttons beside it where there is room (else under it)
        let heading = |lay: &mut Layout, x1: f32| -> f32 {
            let buttons_w = if narrow { 150.0 } else { 196.0 };
            let below = if narrow { 40.0 } else { 52.0 };
            if x1 - side >= 300.0 + buttons_w {
                lay.run = pair(plot::even_row(2, x1 - buttons_w, x1, top, button_h, 6.0));
                lay.head_width = (x1 - buttons_w - 12.0 - side).max(60.0);
                top + below
            } else {
                lay.head_width = (x1 - side).max(60.0);
                let y = top + below;
                lay.run = pair(plot::even_row(2, side, side + buttons_w, y, button_h, 6.0));
                y + button_h + 6.0
            }
        };
        // the story's charts from y0 to y1 between x0 and x1: the model's, then the
        // scores' with the pile beside it, then the scores' numbers
        let charts = |lay: &mut Layout, x0: f32, x1: f32, y0: f32, y1: f32| {
            let titles = 26.0;
            let axis = if narrow { 24.0 } else { 28.0 };
            let numbers = if narrow { 30.0 } else { 36.0 };
            let room = (y1 - y0 - 2.0 * (titles + axis) - numbers).max(40.0);
            let a_h = room * 0.4;
            let ay0 = y0 + titles;
            lay.model_chart = r(x0 + 32.0, ay0, x1 - 6.0, ay0 + a_h);
            let by0 = ay0 + a_h + axis + titles;
            let by1 = by0 + room - a_h;
            let split = x0 + 32.0 + (x1 - x0 - 32.0) * 0.66;
            lay.score_chart = r(x0 + 32.0, by0, split, by1);
            lay.pile = r(split + 14.0, by0, x1 - 6.0, by1);
            lay.numbers = Vec2::new(x0 + 2.0, by1 + axis);
            lay.numbers_width = x1 - x0 - 4.0;
        };
        if !two {
            let x1 = view.x - side;
            let y = heading(&mut lay, x1);
            let story_h = (view.y * 0.41).clamp(280.0, 400.0);
            charts(&mut lay, side, x1, y, y + story_h - (y - top));
            let tabs_y = lay.numbers.y + 34.0;
            lay.tabs = tab_row(side, x1, tabs_y, 26.0, 4.0);
            lay.lens = r(side, tabs_y + 36.0, x1, view.y - 6.0);
        } else {
            let split = side + (view.x - 2.0 * side) * 0.46;
            let (lx1, rx0, rx1) = (split - 16.0, split + 24.0, view.x - side);
            let y = heading(&mut lay, lx1);
            charts(&mut lay, side, lx1, y, view.y - 10.0);
            lay.tabs = tab_row(rx0, rx1, top, if narrow { 26.0 } else { 28.0 }, if narrow { 4.0 } else { 6.0 });
            lay.lens = r(rx0, top + 28.0 + 14.0, rx1, view.y - 10.0);
        }
        lay
    }
}

// ----- colours and kinds of line -----------------------------------------------------------

/// The log-likelihood, as the course draws it.
const LOGLIK: Color = pal::WHITE;
/// The kinds of line whose number of points changes, each on its own: the scores'
/// arrows, guides that cross a chart's edge, the labels' leaders, the score curve, the
/// log-likelihood and its two ghosts, the parabola at its peak, the two faces, the ratio
/// chart, the rulers, the divergence, the ellipse, and the model's stems.
const ARROWS_K: u8 = OWN;
const GUIDES: u8 = OWN + 1;
const LEADERS: u8 = OWN + 2;
const SCORE_K: u8 = OWN + 3;
const LOGLIK_K: u8 = OWN + 7;
const GHOST_K: u8 = OWN + 5;
const PARABOLA_K: u8 = OWN + 4;
const FACES_K: u8 = OWN + 8;
const RATIO_K: u8 = OWN + 9;
const RULER_K: u8 = OWN + 10;
const KL_K: u8 = OWN + 11;
const ELLIPSE_K: u8 = OWN + 12;
const STEMS_K: u8 = OWN + 13;
const PILE_K: u8 = OWN + 14;
/// The kinds of dot: single marks, the model's probabilities, the scores of the values
/// a count can take, the coins on the rulers, the ratio chart's points, the cloud.
const D_MARK: u8 = 0;
const D_PMF: u8 = 1;
const D_SCORES: u8 = 2;
const D_COINS: u8 = 3;
const D_RATIO: u8 = 4;
const D_CLOUD: u8 = 5;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[
            AXES,
            CURVES,
            MARKS,
            plot::BUTTONS,
            ARROWS_K,
            GUIDES,
            LEADERS,
            SCORE_K,
            PARABOLA_K,
            GHOST_K,
            GHOST_K + 1,
            LOGLIK_K,
            FACES_K,
            RATIO_K,
            RULER_K,
            KL_K,
            ELLIPSE_K,
            STEMS_K,
            PILE_K,
        ],
        &[MARKS, GUIDES],
        &[D_MARK, D_PMF, D_SCORES, D_COINS, D_RATIO, D_CLOUD],
    );
}

/// A share as a percentage to `decimals` places, for a sentence: "94.8 %".
fn pct(share: f64, decimals: usize) -> String {
    format!("{} %", num(100.0 * share, decimals))
}

/// An arrow from a to b (screen pixels) in the batch of `kind`: always three segments,
/// off the picture when there is nothing to draw, so that the batch keeps its count.
fn arrow_of(f: &mut Frame, kind: u8, a: Vec2, b: Vec2, width: f32, color: Color) {
    let d = b - a;
    let len = d.length();
    if !(a.is_finite() && b.is_finite()) || len < 0.5 {
        for _ in 0..3 {
            plot::line_of(f, kind, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        return;
    }
    let d = d / len;
    let n = Vec2::new(-d.y, d.x);
    let head = (3.5 + 2.0 * width).min(0.45 * len);
    plot::line_of(f, kind, a, b, width, color);
    plot::line_of(f, kind, b, b - d * head + n * head * 0.55, width, color);
    plot::line_of(f, kind, b, b - d * head - n * head * 0.55, width, color);
}

/// A line of `n` points off the picture, in the batch of `kind`: one that is not
/// drawn this frame, keeping its place in the batch (a line `Plot::path_even` would
/// draw with `n` points) without seeming to jump in from a corner when it appears.
fn away_path(f: &mut Frame, kind: u8, n: usize) {
    let at = f.hud(AWAY);
    let batch = plot::apart(f, kind, false);
    batch.brk();
    for _ in 0..n.max(2) {
        batch.push(at, 1.0, Color::CLEAR);
    }
    batch.brk();
}

/// A small filled disc (triangles, which `eidos motion` does not follow: for a point
/// that comes and goes).
fn blob(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = f.hud_at(2, at);
    let rim: Vec<Vec3> = (0..12).map(|k| f.hud_at(2, at + Vec2::from_angle(k as f32 * TAU / 12.0) * radius)).collect();
    for k in 0..12 {
        f.dl.tris_alpha.tri(c, rim[k], rim[(k + 1) % 12], color);
    }
}

/// One dot in dot batch `k` at (x, y) in a chart's units, off the picture (where `eidos
/// motion` does not follow it) when it is not a number or lies beyond the chart, so that
/// the batch keeps its count and the dot does not seem to jump in from a corner.
#[allow(clippy::too_many_arguments)]
fn dot_or_away(f: &mut Frame, p: &Plot, k: u8, x: f64, y: f64, size: f32, color: Color) {
    let at = p.at(x, y);
    let (at, color) = if at.is_finite() && plot::within(at, p.rect, 0.5) { (at, color) } else { (AWAY, Color::CLEAR) };
    let at = f.hud(at);
    plot::dot_batch(f, k).push(at, size, color);
}

/// A horizontal bar in a chart whose x is a length and y a value: from x = 0 to
/// `length`, between y0 and y1 (the chart's units), kept inside it.
fn side_bar(f: &mut Frame, p: &Plot, y0: f64, y1: f64, length: f64, gap: f32, color: Color) {
    if !(length > 0.0 && length.is_finite() && y0.is_finite() && y1.is_finite()) {
        return;
    }
    let (min, max) = p.rect;
    let (top, bottom) = (p.px_y(y0.max(y1)).max(min.y), p.px_y(y0.min(y1)).min(max.y));
    let (top, bottom) = if bottom - top > 2.0 * gap + 1.0 { (top + gap, bottom - gap) } else { (top, bottom) };
    let right = p.px_x(length).min(max.x);
    if bottom > top && right > min.x {
        plot::fill(f, (Vec2::new(min.x, top), Vec2::new(right, bottom)), color);
    }
}

/// The ticks along the bottom of a chart of observations: whole numbers only for a
/// count, "tails" and "heads" for a coin; the ticks of the range `goal` (the one the
/// chart is gliding to), those beyond the range shown unseen.
fn x_ticks(f: &mut Frame, p: &Plot, goal: [f64; 2], kind: Kind, size: f32) {
    if p.tiny() {
        return;
    }
    let (min, max) = p.rect;
    plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
    let ticks = plot::Ticks::of(goal[0], goal[1], p.width());
    let step = match kind {
        Kind::Coin => 1.0,
        Kind::Counts => ticks.step.max(1.0).round(),
        _ => ticks.step,
    };
    let list = plot::Ticks::stepped(goal[0], goal[1], step);
    for v in list.values() {
        let x = p.px_x(v);
        let seen = if x >= min.x - 0.5 && x <= max.x + 0.5 { 1.0 } else { 0.0 };
        let x = x.max(min.x).min(max.x);
        plot::line_of(f, AXES, Vec2::new(x, max.y), Vec2::new(x, max.y + 4.0), 1.0, pal::DIM.a(0.8 * seen));
        let name = match kind {
            Kind::Coin if v.abs() < 0.5 => "0, tails".to_string(),
            Kind::Coin => "1, heads".to_string(),
            _ => list.label(v),
        };
        f.text_px(Vec2::new(x, max.y + 6.0), name, size, pal::DIM.a(seen), Align2::CENTER_TOP);
    }
}

/// The density of the bell of variance `var` about 0.
fn bell(var: f64, x: f64) -> f64 {
    let sd = var.sqrt();
    crate::math::stats::normal_pdf(x / sd) / sd
}

impl Scene for FisherScene {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.look.moving || self.working() || self.dragging
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("buttons over the picture: click    the rulers' true coin and the distance's step: drag")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"How much does one observation say about a parameter $\theta$? Take the logarithm of the model's density at the observation, $\ln f(x \mid \theta)$, and its slope in $\theta$ at the true value: the score $s$. It says which way, and how hard, that one observation pulls an estimate of $\theta$. Over many observations the pulls balance (their average is 0, when the model is smooth in $\theta$ and the values it can give do not depend on $\theta$), and their variance is the Fisher information:",
        );
        ui::equation(ui, r"I(\theta) = \operatorname{E}\big[s(X)^2\big] = -\operatorname{E}\Big[\frac{\partial^2}{\partial\theta^2} \ln f(X \mid \theta)\Big]");
        ui::note(
            ui,
            r"The second form says that the same number is the average downward curvature of the log-likelihood: a sharp peak, much information. $n$ independent observations carry $nI$. And it sets a limit: no unbiased estimate of $\theta$ from $n$ observations has a variance below $1/(nI)$, if the model is smooth in $\theta$ and the values it can give do not depend on $\theta$. Every sample here is simulated.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The model");
        let mut kind = self.kind.index();
        let names: Vec<&str> = Kind::ALL.iter().map(|k| k.word()).collect();
        if ui::choice(ui, &names, &mut kind) {
            let k = Kind::ALL[kind];
            self.choose(k, self.settings[k.index()]);
        }
        let [lo, hi] = self.kind.setting_range();
        let mut v = self.settings[self.kind.index()] as f32;
        let changed = match self.kind {
            Kind::Coin => ui::slider(ui, "the true $p$", &mut v, lo as f32..=hi as f32),
            Kind::Counts => ui::slider_log(ui, r"the true $\lambda$", &mut v, lo as f32..=hi as f32),
            Kind::Bell => ui::slider_log(ui, r"the known spread $\sigma$", &mut v, lo as f32..=hi as f32),
            Kind::Cauchy => false,
            Kind::Top => ui::slider_log(ui, r"the true $\theta$", &mut v, lo as f32..=hi as f32),
        };
        if changed {
            self.choose(self.kind, v as f64);
        }
        let about = match self.kind {
            Kind::Coin => r"A toss is 1 (heads) with chance $p$, else 0: its score is $x/p - (1 - x)/(1 - p)$, and $I(p) = 1/(p(1 - p))$.",
            Kind::Counts => r"Counts from a Poisson of mean $\lambda$: the score is $x/\lambda - 1$, and $I(\lambda) = 1/\lambda$.",
            Kind::Bell => r"A bell of known spread $\sigma$, its centre $\mu$ the unknown: the score is $(x - \mu)/\sigma^2$, and $I(\mu) = 1/\sigma^2$.",
            Kind::Cauchy => r"A Cauchy of width 1, its centre $\theta$ the unknown: the score is $2u/(1 + u^2)$ with $u = x - \theta$, never more than 1 in size, and $I(\theta) = 1/2$.",
            Kind::Top => r"Uniform from 0 to $\theta$: every value has the score $-1/\theta$. The values it can give depend on $\theta$, and the identities above fail: the scores do not average 0.",
        };
        ui::note(ui, about);
        ui.horizontal(|ui| {
            if ui.button(self.story.film.word()).clicked() {
                self.toggle_run();
            }
            if ui.button("new sample").clicked() {
                self.new_sample();
            }
        });

        ui::section(ui, "The lens");
        let mut lens = self.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word(false)).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.lens = Lens::ALL[lens];
        }
        match self.lens {
            Lens::Curvature => ui::note(ui, "Above: the log-likelihood of the observations so far, from its peak (faint: as it was at 10 and at 100). Below: the two averages that both come to $I$."),
            Lens::Limit | Lens::Two => {
                let mut size = self.size;
                if ui::choice(ui, &[r"$n = 10$", r"$n = 100$", r"$n = 1\,000$"], &mut size) {
                    self.size = size;
                }
                if self.lens == Lens::Limit {
                    ui::note(ui, r"Each pile is $\sqrt n$ times the errors of one estimate over 4 000 simulated samples of $n$; the green bell has the variance $1/I$, below which no unbiased estimate's variance can go, at any $n$, when the limit's conditions hold (for the uniform they do not, and the bell is only what the formula would give); a sample of 4 000 can fall a little below by chance.");
                } else {
                    ui::note(ui, r"2 000 simulated samples of $n$ from the standard bell; for each, the maximum-likelihood $\hat\mu$ and $\hat\sigma$ (dividing by $n$).");
                }
            }
            Lens::Rulers => ui::note(ui, r"The same coins on three scales; the true one (green, drag it) with one standard error for 100 tosses either side. For counts, $\lambda$, $\ln\lambda$ and $\sqrt\lambda$."),
            Lens::Distance => {
                let [below, above] = delta_reach(self.model());
                let mut d = self.delta as f32;
                if ui::slider(ui, r"the step $\delta$", &mut d, -below as f32..=above as f32) {
                    self.set_delta(d as f64);
                }
                ui::note(ui, r"How far the neighbour $\theta_0 + \delta$ is from the truth $\theta_0$, by the Kullback–Leibler divergence; drag the purple dot.");
            }
        }

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, r"green: the model at the truth $\theta_0$; the score at each value; $I$ and $\pm\sqrt I$; the limit's bell and ellipse; the information along each ruler, and the true coin; the exact divergence"),
                (DATA, "cyan: the observations, their scores (arrows) and the pile of scores; the average of the squared scores"),
                (ESTIMATE, r"yellow: worked out from the observations: the peak $\hat\theta$; the scores' mean and spread; the first estimate's pile; the cloud of a bell's $(\hat\mu, \hat\sigma)$"),
                (OTHER, r"orange: curvature: the parabola at the peak, the average curvature, $\tfrac12 I \delta^2$ (and within 10 % of it); a second estimate"),
                (LOGLIK, "white: the log-likelihood; the coins on the rulers"),
                (ALARM, "pink: the Cauchy's mean, which has no variance"),
                (ASSUMED, r"purple: the neighbouring model, $\theta_0 + \delta$"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Score:", r"$s(x) = \partial \ln f(x \mid \theta)/\partial\theta$ at the true $\theta$: which way, and how hard, one observation pulls.");
        ui::term(ui, "Fisher information:", r"$I(\theta)$, the variance of the score and the average curvature of $\ln f$; $n$ independent observations carry $nI$.");
        ui::term(ui, "Log-likelihood:", r"$\ell(\theta) = \sum_i \ln f(x_i \mid \theta)$, how well each $\theta$ explains the observations.");
        ui::term(ui, "Maximum-likelihood estimate:", r"$\hat\theta$, the value at the log-likelihood's peak.");
        ui::term(ui, "Unbiased:", r"an estimate whose average over all samples is the true $\theta$, whatever $\theta$ is.");
        ui::term(
            ui,
            "The limit (Cramér–Rao):",
            r"an unbiased estimate from $n$ independent observations has a variance of at least $1/(nI)$, if $\ln f$ is smooth in $\theta$ and the values $f$ can give do not depend on $\theta$.",
        );
        ui::term(ui, "Efficiency:", r"the limit divided by an estimate's variance: 1 at the limit.");
        ui::term(ui, "Observed information:", r"$J = -\ell''(\hat\theta)$, the curvature of the sample's own log-likelihood at its peak: it estimates $nI$, and $1/\sqrt J$ is the standard error made from it.");
        ui::term(ui, "Kullback–Leibler divergence:", r"how far one model is from another, $\operatorname{E}[\ln f_{\theta_0}(X) - \ln f_{\theta_0 + \delta}(X)]$ for $X$ from the first.");
        ui::term(ui, "Log-odds:", r"$\eta = \ln(p/(1 - p))$, the coin's natural parameter.");
        ui::term(
            ui,
            "Natural gradient:",
            r"a step measured with this ruler: the gradient divided by $I$ (by the matrix $I$, for several parameters), so that, for a small step, where it leads does not depend on how the parameter is written (to first order in its length).",
        );

        ui::section(ui, "Numbers");
        let m = self.model();
        let sym = m.kind.symbol();
        ui::readout(ui, &format!(r"$I({sym})$ at the truth"), num_sig(m.info(), 4));
        ui::readout(ui, "observations so far", num_count(self.story.counted));
        if let Some((mean, var)) = self.story.score_moments() {
            ui::readout(ui, "mean of their scores", num_sig(mean, 3));
            ui::readout(ui, "variance of their scores", num_sig(var, 3));
            let c = self.story.avg_curv[self.story.counted - 1];
            ui::readout(ui, "average curvature", num_sig(c, 3));
        }
        if let Some((th, j)) = self.story.peak() {
            ui::readout(ui, &format!(r"the peak $\hat{{{sym}}}$"), num_sig(th, 4));
            if let Some(j) = j {
                ui::readout(ui, r"observed information $J$", num_sig(j, 4));
                ui::readout(ui, r"$nI$", num_sig(self.story.counted as f64 * m.info(), 4));
                ui::readout(ui, r"standard error $1/\sqrt J$", num_sig(1.0 / j.sqrt(), 3));
            }
        }
        if self.lens == Lens::Limit {
            ui::readout(ui, "samples of each size so far", num_count(self.limit.done));
            for (e, est) in m.estimators().iter().enumerate() {
                if let Some((_, ratio)) = self.limit.measured(self.size, e) {
                    let wild = m.kind == Kind::Cauchy && *est == Est::Mean;
                    let value = if wild { "none: no variance".to_string() } else { format!("${}$", num_sig(ratio, 3)) };
                    ui::readout(ui, &format!("variance ÷ limit: {}", est.name(m.kind)), value);
                }
            }
        }
        ui::see_also(
            ui,
            &[
                ("likelihood", "the log-likelihood, its peak and its curvature"),
                ("estimators", "bias, variance and the mean against the median"),
                ("expfamily", r"where $I$ is the curvature of $A$"),
                ("sufficient", "what of a sample carries the information"),
                ("entropy", "the Kullback–Leibler divergence"),
                ("steepest", "steps under other rulers"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        self.dragging = false;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        self.advance(f.dt, f.real_dt);
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        if !lay.compact {
            self.draw_story(f, &lay);
        }
        match self.lens {
            Lens::Curvature => self.draw_curvature(f, &lay),
            Lens::Limit => self.draw_limit(f, &lay),
            Lens::Rulers => self.draw_rulers(f, &lay),
            Lens::Distance => self.draw_distance(f, &lay),
            Lens::Two => self.draw_two(f, &lay),
        }
    }
}

impl FisherScene {
    /// The buttons over the picture: the run's, and the lenses'.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        if plot::button(f, lay.run[0], self.story.film.word(), size, false) {
            self.toggle_run();
        }
        if plot::button(f, lay.run[1], "new sample", size, false) {
            self.new_sample();
        }
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], lens.word(lay.narrow), size, self.lens == lens) {
                self.lens = lens;
            }
        }
    }

    /// The story's ranges as they should be: across, the model chart's top, the score
    /// chart's range, the pile's longest bar.
    fn story_goal(&self) -> [f32; 6] {
        let st = &self.story;
        let m = st.model;
        let [x0, x1] = m.x_range();
        let law = m.truth();
        let top = if m.discrete() {
            let (a, b) = (x0.ceil() as i64, x1.floor() as i64);
            (a..=b).map(|k| law.density(k as f64)).fold(0.0, f64::max) * 1.25
        } else {
            match m.kind {
                Kind::Top => 1.35 / m.theta,
                _ => law.density(law.mode().unwrap_or(m.theta)) * 1.3,
            }
        };
        let [s0, s1] = st.range;
        // the longest bar of the whole run's pile, with room to spare
        let longest = st.scores.iter().fold(vec![0u32; PILE_BINS], |mut c, s| {
            if let Some(b) = st.bin(*s) {
                c[b] += 1;
            }
            c
        });
        let most = longest.iter().copied().max().unwrap_or(1) as f64 / STORY_N as f64;
        [x0 as f32, x1 as f32, top as f32, s0 as f32, s1 as f32, (most * 1.15).max(0.05) as f32]
    }

    /// The piles' reach and top, and the ratio chart's range (log₁₀), as they should be.
    fn limit_goal(&self) -> [f32; 4] {
        let m = self.model();
        let info = m.info();
        let reach = LIMIT_REACH / info.sqrt();
        let top = 1.3 * bell(1.0 / info, 0.0);
        // the ratio chart: 1 and every ratio measured (but the Cauchy's mean's), with room
        let (mut lo, mut hi) = (1.0f64, 1.0f64);
        for (e, est) in m.estimators().iter().enumerate() {
            if *est == Est::Mean && m.kind == Kind::Cauchy {
                continue;
            }
            for k in 0..SIZES.len() {
                if let Some((_, r)) = self.limit.measured(k, e).filter(|_| self.ratios_shown()) {
                    if r.is_finite() && r > 0.0 {
                        lo = lo.min(r);
                        hi = hi.max(r);
                    }
                }
            }
        }
        // (before the run has counted enough, the ratios the estimators are known to have)
        if !self.ratios_shown() {
            (lo, hi) = match m.kind {
                Kind::Coin => (0.6, 1.0),
                Kind::Counts => (1.0, 1.0 + 2.0 * m.theta * 1.1),
                Kind::Bell => (1.0, 1.6),
                Kind::Cauchy => (1.0, 1.7),
                Kind::Top => (0.0009, 1.0),
            };
        }
        let (a, b) = (lo.log10() - 0.12, hi.log10() + 0.12);
        let (a, b) = if b - a < 0.4 { (0.5 * (a + b) - 0.2, 0.5 * (a + b) + 0.2) } else { (a, b) };
        [reach as f32, top as f32, a as f32, b as f32]
    }

    /// Whether the ratio chart shows its points: once enough samples are in for their
    /// variances to mean something.
    fn ratios_shown(&self) -> bool {
        self.limit.done >= 200
    }

    /// The ratio chart's points as they should be: log₁₀ of each measured ratio (0, the
    /// limit itself, until they are shown, or where there is none).
    fn ratios_goal(&self) -> Vec<f32> {
        let m = self.model();
        let mut out = Vec::with_capacity(3 * SIZES.len());
        for (e, est) in m.estimators().iter().enumerate() {
            let wild = m.kind == Kind::Cauchy && *est == Est::Mean;
            for k in 0..SIZES.len() {
                let r = self.limit.measured(k, e).map_or(1.0, |(_, r)| r);
                let shown = self.ratios_shown() && !wild && r > 0.0 && r.is_finite();
                out.push(if shown { r.log10() as f32 } else { 0.0 });
            }
        }
        out
    }

    /// The two faces' range up: both averages over the whole run, and I, with room.
    fn faces_goal(&self) -> [f32; 2] {
        let st = &self.story;
        let info = st.model.info();
        let (mut lo, mut hi) = (0.0f64.min(info), info.max(0.0));
        for v in st.avg_sq.iter().chain(&st.avg_curv).skip(2) {
            if v.is_finite() {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        let (lo, hi) = (lo.max(-2.0 * info.abs()), hi.min(4.0 * info.abs()));
        let pad = 0.1 * (hi - lo).max(1e-9);
        [(lo - pad) as f32, (hi + pad) as f32]
    }

    /// Bring what is drawn towards what it shows (at once in a new window).
    fn follow(&mut self, dt: f32, snap: bool) {
        let story = self.story_goal();
        let window = self.story.model.window().map(|v| v as f32);
        // (the peak of the curve as drawn, which moves as the observations land)
        let drawn = if self.lens == Lens::Curvature { self.story.drawn_peak(&self.story.drawn_loglik()) } else { self.story.peak() };
        let (peak, curvature) = match drawn {
            Some((th, j)) => ([th as f32], j.filter(|j| *j > 0.0 && j.is_finite()).map(|j| j.ln() as f32)),
            None => ([self.story.model.theta as f32], None),
        };
        let faces = self.faces_goal();
        let limit = self.limit_goal();
        let m = self.model();
        let [below, above] = delta_reach(m);
        let dist_top = 0.5 * m.info() * below.max(above).powi(2) * 1.12;
        let distance = [below as f32, above as f32, dist_top as f32, self.delta as f32];
        let rulers = [self.ruler_model().theta as f32];
        let ratios = self.ratios_goal();
        let look = &mut self.look;
        if snap {
            look.story.snap(&story);
            look.window.snap(&window);
            look.peak.snap(&peak);
            if let Some(c) = curvature {
                look.curvature.snap(&[c]);
            }
            look.had_curvature = curvature.is_some();
            look.faces.snap(&faces);
            look.limit.snap(&limit);
            look.distance.snap(&distance);
            look.rulers.snap(&rulers);
            look.ratios.snap(&ratios);
            look.moving = false;
            return;
        }
        let mut moving = look.story.follow(&story, dt, false);
        moving |= look.window.follow(&window, dt, false);
        moving |= look.peak.follow(&peak, dt, false);
        // (a curvature that has just come is drawn as it is at once, not from an old
        // one; while there is none, the last waits)
        match curvature {
            Some(c) if !look.had_curvature => look.curvature.snap(&[c]),
            Some(c) => moving |= look.curvature.follow(&[c], dt, false),
            None => {}
        }
        look.had_curvature = curvature.is_some();
        moving |= look.faces.follow(&faces, dt, false);
        moving |= look.limit.follow(&limit, dt, false);
        moving |= look.distance.follow(&distance, dt, false);
        moving |= look.rulers.follow(&rulers, dt, false);
        moving |= look.ratios.follow(&ratios, dt, false);
        look.moving = moving;
    }

    /// Labels placed in a chart, keeping clear of each other; true while one glides.
    fn place(&mut self, f: &mut Frame, which: usize, within: Rect, size: f32, labels: Vec<Label>) {
        let moving = self.look.labels[which].place(f, within, size, LEADERS, labels);
        self.look.moving |= moving;
    }

    /// A lens's heading and the line under it; returns where the lens's charts may start.
    fn lens_heading(&self, f: &mut Frame, lay: &Layout, title: &str, sub: &str) -> f32 {
        let r = lay.lens;
        f.text_px(r.0, title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let at = r.0 + Vec2::new(0.0, lay.big + 6.0);
        let used = wrapped_px(f, at, r.1.x - r.0.x, sub, lay.small, pal::DIM);
        at.y + used + 6.0
    }
}

// ----- the story: the model with its observations, their scores, and the pile -------------------

/// The colour of the estimators' piles, in their order.
fn est_color(e: usize) -> Color {
    match e {
        0 => ESTIMATE,
        1 => OTHER,
        _ => ALARM,
    }
}

impl FisherScene {
    fn draw_story(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.story.model;
        let sym = m.kind.symbol();
        let law = m.truth();
        let g = &self.look.story;
        let (x0, x1, top, s0, s1, longest) = (g.get(0) as f64, g.get(1) as f64, g.get(2) as f64, g.get(3) as f64, g.get(4) as f64, g.get(5) as f64);
        let goal = m.x_range();
        let counted = self.story.counted;
        let (part, settled) = (self.story.landing(), self.story.settled());

        // the heading
        let head = match m.kind {
            Kind::Coin => format!(r"Tosses of a coin with $p = {}$", num_short(m.theta, 3)),
            Kind::Counts => format!(r"Counts from a Poisson with $\lambda = {}$", num_short(m.theta, 3)),
            Kind::Bell => format!(r"A bell's centre $\mu = 0$, its spread $\sigma = {}$ known", num_short(m.sigma, 3)),
            Kind::Cauchy => r"A Cauchy's centre $\theta = 0$ (width 1)".to_string(),
            Kind::Top => format!(r"Uniform from 0 to $\theta = {}$", num_short(m.theta, 3)),
        };
        f.text_px(lay.head, head, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let sub = if lay.narrow {
            format!(r"each observation pulls ${sym}$ by its score, the slope of $\ln f$ at the truth")
        } else {
            format!(r"Each observation pulls the estimate of ${sym}$ by its score: the slope of $\ln f(x \mid {sym})$ in ${sym}$, at the truth. The pulls pile up on the right.")
        };
        wrapped_px(f, lay.head + Vec2::new(0.0, lay.big + 6.0), lay.head_width, &sub, lay.small, pal::DIM);

        // the model at the truth, and the observations so far
        let pa = Plot::new(lay.model_chart, [x0, x1], [0.0, top]);
        if !pa.tiny() {
            pa.backing(f, 32.0, 26.0, 26.0, 8.0);
            let title = if lay.narrow { "the model at the truth, and the observations".to_string() } else { format!(r"the model at the truth, $f(x \mid {})$, and the observations so far", m.truth_text()) };
            f.text_px(Vec2::new(pa.rect.0.x - 30.0, pa.rect.0.y - 8.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            let xs = &self.story.xs;
            // (the first observation's bar grows from nothing as it lands)
            let total = (counted as f64 + settled).max(1.0);
            let next = xs.get(counted).copied().filter(|_| part > 0.0);
            if m.discrete() {
                let (a, b) = (goal[0].ceil() as i64, goal[1].floor() as i64);
                let mut shares = vec![0.0f64; (b - a + 1).max(0) as usize];
                for &x in &xs[..counted] {
                    if let Some(c) = shares.get_mut((x as i64 - a) as usize) {
                        *c += 1.0;
                    }
                }
                if let Some(x) = next {
                    if let Some(c) = shares.get_mut((x as i64 - a) as usize) {
                        *c += settled;
                    }
                }
                for (i, c) in shares.iter().enumerate() {
                    let k = (a + i as i64) as f64;
                    pa.bar(f, k - 0.32, k + 0.32, 0.0, c / total, 0.0, DATA.a(0.5));
                }
                // the model's probabilities, as stems with a dot
                let mut dots = Vec::with_capacity(shares.len());
                for i in 0..shares.len() {
                    let k = (a + i as i64) as f64;
                    let h = law.density(k);
                    let (foot, head) = (pa.at(k, 0.0), pa.at(k, h.min(top)));
                    let seen = k >= x0 && k <= x1;
                    if seen {
                        plot::line_of(f, STEMS_K, foot, head, 2.0, TRUTH.a(0.9));
                    } else {
                        plot::line_of(f, STEMS_K, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
                    }
                    dots.push((k, h));
                }
                pa.dots(f, D_PMF, &dots, 7.0, TRUTH);
            } else {
                let bins = 40usize;
                let w = (goal[1] - goal[0]) / bins as f64;
                let mut counts = vec![0.0f64; bins];
                let bin = |x: f64| {
                    let k = ((x - goal[0]) / w).floor();
                    (k >= 0.0 && k < bins as f64).then_some(k as usize)
                };
                for &x in &xs[..counted] {
                    if let Some(k) = bin(x) {
                        counts[k] += 1.0;
                    }
                }
                if let Some(k) = next.and_then(bin) {
                    counts[k] += settled;
                }
                let heights: Vec<f64> = counts.iter().map(|c| c / (total * w)).collect();
                pa.bars(f, goal[0], w, &heights, 0.5, DATA.a(0.45));
                pa.density(f, CURVES, |x| law.density(x), None, 2.0, TRUTH, TRUTH);
            }
            // the observation landing, while they come slowly enough to be followed
            if let (Some(x), true) = (next, counted < 60) {
                let fall = (part / FALL).min(1.0);
                if fall < 1.0 && x >= x0 && x <= x1 {
                    let y = top * 0.95 * (1.0 - fall * fall);
                    blob(f, pa.at(x, y), 4.5, DATA);
                }
            }
            x_ticks(f, &pa, goal, m.kind, lay.small);
            let goal_top = self.story_goal()[2] as f64;
            self.look.axes[A_MODEL].y(f, &pa, [0.0, goal_top], "", lay.small);
            f.text_px(Vec2::new(pa.rect.1.x - 6.0, pa.rect.0.y + 4.0), format!(r"$n = {}$", num_count(counted)), lay.text, DATA, Align2::RIGHT_TOP);
        }

        // the scores, as arrows up or down from each observation
        let pb = Plot::new(lay.score_chart, [x0, x1], [s0, s1]);
        if pb.tiny() {
            return;
        }
        pb.backing(f, 32.0, 26.0, 26.0, 8.0);
        let title = if lay.narrow { format!(r"their scores $s$, at ${}$", m.truth_text()) } else { format!(r"each one's score, $s = \partial \ln f(x \mid {sym}) / \partial {sym}$ at ${}$", m.truth_text()) };
        f.text_px(Vec2::new(pb.rect.0.x - 30.0, pb.rect.0.y - 8.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        pb.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.7), false);
        if m.discrete() {
            let (a, b) = (goal[0].ceil() as i64, goal[1].floor() as i64);
            let pts: Vec<(f64, f64)> = (a..=b).map(|k| (k as f64, m.score(k as f64))).collect();
            pb.dots(f, D_SCORES, &pts, 6.0, TRUTH);
            away_path(f, SCORE_K, 300);
        } else {
            let pts = (0..=480).map(|i| {
                let x = x0 + (x1 - x0) * i as f64 / 480.0;
                (x, m.score(x))
            });
            pb.path_even(f, SCORE_K, pts, 300, 1.8, TRUTH.a(0.85));
            pb.dots(f, D_SCORES, &[], 6.0, TRUTH);
        }
        let xs = &self.story.xs;
        let scores = &self.story.scores;
        for i in 0..ARROWS {
            let grow = if i < counted {
                1.0
            } else if i == counted {
                settled
            } else {
                0.0
            };
            let jitter = if m.discrete() { (i as f64 / (ARROWS - 1) as f64 - 0.5) * 0.5 } else { 0.0 };
            let (x, s) = (xs.get(i).copied().unwrap_or(f64::NAN) + jitter, scores.get(i).copied().unwrap_or(f64::NAN));
            if grow <= 0.0 || !(x >= x0 && x <= x1 && s.is_finite()) {
                arrow_of(f, ARROWS_K, AWAY, AWAY, 1.0, Color::CLEAR);
                continue;
            }
            let (a, b) = (pb.at(x, 0.0), pb.at(x, (s * grow).max(s0).min(s1)));
            arrow_of(f, ARROWS_K, a, b, 1.5, DATA.a(if i == counted { 1.0 } else { 0.85 }));
        }
        x_ticks(f, &pb, goal, m.kind, lay.small);
        let [g0, g1] = self.story.range;
        self.look.axes[A_SCORE].y(f, &pb, [g0, g1], "", lay.small);

        // the pile of scores, sideways on the same scale
        let q = Plot::new(lay.pile, [0.0, longest.max(1e-3)], [s0, s1]);
        if !q.tiny() {
            q.backing(f, 6.0, 26.0, 26.0, 8.0);
            f.text_px(Vec2::new(q.rect.0.x, q.rect.0.y - 8.0), if lay.narrow { "piled" } else { "the scores, piled" }, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            let shares = self.story.pile_shares();
            let w = (g1 - g0) / PILE_BINS as f64;
            for (b, sh) in shares.iter().enumerate() {
                side_bar(f, &q, g0 + b as f64 * w, g0 + (b + 1) as f64 * w, *sh, 0.5, DATA.a(0.55));
            }
            let (min, max) = q.rect;
            let y_of = |v: f64| q.px_y(v).max(min.y).min(max.y);
            // the truth: the mean 0 and the spread √I either side (for the uniform, the
            // mean −1/θ and no spread at all, and √E[s²] as the formula takes it)
            let info = m.info();
            let (true_mean, true_sd) = if m.kind == Kind::Top { (-1.0 / m.theta, 0.0) } else { (0.0, info.sqrt()) };
            plot::dashed_of(f, MARKS, Vec2::new(min.x, y_of(true_mean)), Vec2::new(max.x, y_of(true_mean)), 1.3, TRUTH.a(0.85));
            let gx = max.x - 5.0;
            let (ga, gb) = (y_of(true_mean - true_sd), y_of(true_mean + true_sd));
            plot::line_of(f, MARKS, Vec2::new(gx, ga), Vec2::new(gx, gb), 2.0, TRUTH.a(0.9));
            plot::line_of(f, MARKS, Vec2::new(gx - 4.0, ga), Vec2::new(gx + 3.0, ga), 2.0, TRUTH.a(0.9));
            plot::line_of(f, MARKS, Vec2::new(gx - 4.0, gb), Vec2::new(gx + 3.0, gb), 2.0, TRUTH.a(0.9));
            // what the scores so far give (off the picture before the first lands)
            let yx = max.x - 14.0;
            let lines: [(Vec2, Vec2); 4] = match self.story.drawn_moments() {
                Some((mean, var)) => {
                    let sd = var.sqrt();
                    let (ya, yb, ym) = (y_of(mean - sd), y_of(mean + sd), y_of(mean));
                    [
                        (Vec2::new(min.x, ym), Vec2::new(max.x - 10.0, ym)),
                        (Vec2::new(yx, ya), Vec2::new(yx, yb)),
                        (Vec2::new(yx - 3.0, ya), Vec2::new(yx + 3.0, ya)),
                        (Vec2::new(yx - 3.0, yb), Vec2::new(yx + 3.0, yb)),
                    ]
                }
                None => [(AWAY, AWAY + Vec2::X); 4],
            };
            for (i, (a, b)) in lines.into_iter().enumerate() {
                plot::line_of(f, PILE_K, a, b, if i == 0 { 1.6 } else { 2.0 }, ESTIMATE.a(0.92));
            }
            f.text_px(Vec2::new((min.x + max.x) * 0.5, max.y + 6.0), "share", lay.small, pal::DIM, Align2::CENTER_TOP);
        }

        // the scores' numbers
        let at = lay.numbers;
        let so_far = match self.story.score_moments() {
            Some((mean, var)) => {
                if lay.narrow {
                    format!(r"so far: mean ${}$, variance ${}$", num_sig(mean, 2), num_sig(var, 3))
                } else {
                    format!(r"the scores so far: mean ${}$ (yellow line), variance ${}$ (yellow bar: $\pm$ its root)", num_sig(mean, 2), num_sig(var, 3))
                }
            }
            None => "no observations yet".to_string(),
        };
        f.text_px(at, so_far, lay.small, ESTIMATE, Align2::LEFT_TOP);
        let info = m.info();
        let long = match (m.kind, lay.narrow) {
            (Kind::Top, false) => format!(r"in the long run: mean $-1/\theta = {}$, variance 0; $\operatorname{{E}}[s^2] = 1/\theta^2 = {}$", num_sig(-1.0 / m.theta, 3), num_sig(info, 3)),
            (Kind::Top, true) => format!(r"long run: mean ${}$, variance 0", num_sig(-1.0 / m.theta, 3)),
            (_, false) => format!(r"in the long run: mean 0, variance $I({sym}) = {}$ (green bar: $\pm\sqrt I$)", num_sig(info, 3)),
            (_, true) => format!(r"long run: mean 0, variance $I = {}$", num_sig(info, 3)),
        };
        f.text_px(at + Vec2::new(0.0, lay.small + 5.0), long, lay.small, TRUTH, Align2::LEFT_TOP);
    }
}

// ----- the lenses ------------------------------------------------------------------------------

impl FisherScene {
    /// The log-likelihood of the first n observations sharpening, and the two averages
    /// that both come to I.
    fn draw_curvature(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.story.model;
        let sym = m.kind.symbol();
        let info = m.info();
        let sub = if lay.narrow {
            r"The log-likelihood of the first $n$, from its peak; below, the averages that come to $I$.".to_string()
        } else {
            format!(r"The log-likelihood $\ell({sym})$ of the first $n$ observations, drawn from its peak: it narrows as $n$ grows, its curvature growing like $nI$. Below: the two averages whose limit is $I$.")
        };
        let y = self.lens_heading(f, lay, "Two faces of one number", &sub);
        let r = lay.lens;
        let (x0, x1) = (r.0.x + 32.0, r.1.x - 8.0);
        let rest = (r.1.y - y - 2.0 * (24.0 + 28.0)).max(40.0);
        let h1 = rest * 0.6;
        let c1 = (Vec2::new(x0, y + 24.0), Vec2::new(x1, y + 24.0 + h1));
        let c2 = (Vec2::new(x0, c1.1.y + 28.0 + 24.0), Vec2::new(x1, r.1.y - 28.0));
        let window = [self.look.window.get(0) as f64, self.look.window.get(1) as f64];
        let p = Plot::new(c1, window, [-5.0, 0.6]);
        if !p.tiny() {
            p.backing(f, 32.0, 28.0, 22.0, 8.0);
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), format!(r"$\ell({sym}) - \ell(\hat{{{sym}}})$"), lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            p.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.5), false);
            let grid = &self.story.grid;
            let mut labels = Vec::new();
            for (k, n) in [10usize, 100].into_iter().enumerate() {
                let ghost = &self.story.ghosts[k];
                if ghost.is_empty() {
                    away_path(f, GHOST_K + k as u8, 400);
                    continue;
                }
                let mut v = ghost.clone();
                from_peak(&mut v);
                // its name where it crosses −3, on the left
                let cross = grid.iter().zip(&v).position(|(_, y)| *y >= -3.0);
                p.path_even(f, GHOST_K + k as u8, grid.iter().copied().zip(v.iter().copied()), 400, 1.2, LOGLIK.a(0.35));
                if let Some(i) = cross {
                    let at = p.at(grid[i], -3.0);
                    labels.push(Label::new(at + Vec2::new(-6.0, 0.0), Align2::RIGHT_CENTER, format!("$n = {n}$"), LOGLIK.a(0.6)).key(("ghost", k as u32)).or(at + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER));
                }
            }
            let v = self.story.drawn_loglik();
            p.path_even(f, LOGLIK_K, grid.iter().copied().zip(v.iter().copied()), 500, 2.0, LOGLIK);
            p.vline(f, MARKS, m.theta, 1.3, TRUTH.a(0.8), false);
            let truth_at = p.at(m.theta, 0.6);
            labels.insert(0, Label::new(truth_at + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, format!("the truth, ${}$", m.truth_text()), TRUTH).or(truth_at + Vec2::new(-4.0, 2.0), Align2::RIGHT_TOP));
            // the peak, and the parabola with its curvature J (the observed information)
            let peak = self.story.peak();
            let (th, lnj) = (self.look.peak.get(0) as f64, self.look.curvature.get(0) as f64);
            // (the mark and the parabola follow the curve as drawn: see `follow`)
            let has_j = self.look.had_curvature && lnj.is_finite();
            let any = self.story.counted > 0 || self.story.settled() > 0.0;
            dot_or_away(f, &p, D_MARK, th, if any { 0.0 } else { f64::NAN }, 8.0, ESTIMATE);
            if has_j {
                let j = lnj.exp();
                let pts = (0..=240).map(|i| {
                    let t = window[0] + (window[1] - window[0]) * i as f64 / 240.0;
                    (t, -0.5 * j * (t - th) * (t - th))
                });
                p.path_even(f, PARABOLA_K, pts, 300, 1.5, OTHER.a(0.9));
            } else {
                away_path(f, PARABOLA_K, 300);
            }
            let n = self.story.counted;
            if let Some((t, j)) = peak {
                let at = p.at(th, 0.0);
                labels.push(Label::new(at + Vec2::new(8.0, 8.0), Align2::LEFT_TOP, format!(r"$\hat{{{sym}}} = {}$", num_sig(t, 3)), ESTIMATE).key("peak").or(at + Vec2::new(-8.0, 8.0), Align2::RIGHT_TOP));
                let said = match (j, m.kind) {
                    (Some(j), _) => format!(r"curvature at the peak $J = {}$; $nI = {}$", num_sig(j, 3), num_sig(n as f64 * info, 3)),
                    (None, Kind::Top) => "the peak is a cliff: no curvature there".to_string(),
                    (None, _) => "the peak is at an end: no curvature there".to_string(),
                };
                let corner = Vec2::new(p.rect.1.x - 6.0, p.rect.1.y - 6.0);
                labels.push(Label::new(corner, Align2::RIGHT_BOTTOM, said, OTHER).key("curvature"));
            }
            let count = Vec2::new(p.rect.0.x + 6.0, p.rect.1.y - 6.0);
            labels.push(Label::new(count, Align2::LEFT_BOTTOM, format!(r"$n = {}$", num_count(n)), LOGLIK).key("n"));
            let goal = m.window();
            self.look.axes[A_LOGLIK].x(f, &p, goal, &format!("${sym}$"), lay.small);
            p.y_axis(f, "", lay.small);
            self.place(f, L_LOGLIK, p.rect, lay.small, labels);
        }

        // the two faces of I: the average squared score and the average curvature
        let fy = [self.look.faces.get(0) as f64, self.look.faces.get(1) as f64];
        let q = Plot::new(c2, [0.0, 3.0], fy);
        if q.tiny() {
            return;
        }
        q.backing(f, 32.0, 28.0, 22.0, 8.0);
        let title = if lay.narrow { "averages over the first $n$".to_string() } else { format!(r"averages over the first $n$: of $s^2$, and of the curvature $-\partial^2 \ln f / \partial {sym}^2$") };
        f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 6.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        q.hline(f, MARKS, info, 1.4, TRUTH.a(0.9), true);
        q.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), false);
        let upto = self.story.film.at() - 1.0;
        let st = &self.story;
        let sq: Vec<(f64, f64)> = st.avg_sq.iter().enumerate().map(|(k, v)| (((k + 1) as f64).log10(), *v)).collect();
        let cu: Vec<(f64, f64)> = st.avg_curv.iter().enumerate().map(|(k, v)| (((k + 1) as f64).log10(), *v)).collect();
        q.reveal(f, FACES_K, &cu, upto, false, 400, 1.8, OTHER);
        q.reveal(f, FACES_K, &sq, upto, false, 400, 1.8, DATA);
        let last = (upto.floor().max(0.0) as usize).min(STORY_N - 1);
        let mut labels = Vec::new();
        let i_at = q.at(3.0, info);
        let i_said = if m.kind == Kind::Top { format!(r"$\operatorname{{E}}[s^2] = {}$", num_sig(info, 3)) } else { format!(r"$I = {}$", num_sig(info, 3)) };
        labels.push(Label::new(i_at + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, i_said, TRUTH).key("I").or(i_at + Vec2::new(-4.0, 4.0), Align2::RIGHT_TOP));
        if upto >= 0.0 {
            // each line's tip, where the reveal has got to (the labels move with it); the
            // numbers are those of the observations counted whole
            let share = (upto - last as f64).clamp(0.0, 1.0);
            let tip = |line: &[(f64, f64)]| {
                let (a, b) = (line[last], line[(last + 1).min(STORY_N - 1)]);
                q.at(a.0 + (b.0 - a.0) * share, a.1 + (b.1 - a.1) * share)
            };
            let (pa, pb) = (tip(&sq), tip(&cu));
            labels.push(Label::new(pa + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, format!(r"$s^2$: ${}$", num_sig(sq[last].1, 3)), DATA).key("sq").or(pa + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM).leader(pa));
            labels.push(Label::new(pb + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, format!(r"curvature: ${}$", num_sig(cu[last].1, 3)), OTHER).key("cu").or(pb + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).leader(pb));
        }
        self.look.axes[A_FACES].log_x(f, &q, [0.0, 3.0], "$n$", lay.small);
        let goal = self.faces_goal();
        self.look.axes[A_FACES_Y].y(f, &q, [goal[0] as f64, goal[1] as f64], "", lay.small);
        self.place(f, L_FACES, q.rect, lay.small, labels);
    }

    /// Rectangles for three buttons choosing the sample size, from (x, y).
    fn size_buttons(&mut self, f: &mut Frame, lay: &Layout, x: f32, y: f32, width: f32) -> f32 {
        let h = if lay.narrow { 22.0 } else { 24.0 };
        let row = plot::even_row(3, x, x + width.min(330.0), y, h, 6.0);
        for (k, rect) in row.into_iter().enumerate() {
            let said = match k {
                0 => r"$n = 10$",
                1 => r"$n = 100$",
                _ => r"$n = 1\,000$",
            };
            if plot::button(f, rect, said, lay.small, self.size == k) {
                self.size = k;
            }
        }
        y + h + 8.0
    }

    /// The piles of competing estimates against the limit's bell, and how their
    /// variances compare with the limit at each size.
    fn draw_limit(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.model();
        let sym = m.kind.symbol();
        let info = m.info();
        let ests = m.estimators();
        let top_model = m.kind == Kind::Top;
        let sub = match (lay.narrow, top_model) {
            (true, false) => format!(r"$\sqrt n\,(\hat{{{sym}}} - {sym})$ in simulated samples; green: the limit's bell, variance $1/I$"),
            (true, true) => r"$\sqrt n\,(\hat\theta - \theta)$ in simulated samples; green: the bell the formula would give".to_string(),
            (false, false) => format!(
                r"Each pile: $\sqrt n$ times the errors $\hat{{{sym}}} - {sym}$ of one estimate, over {} simulated samples of $n$. Green: the limit's bell, of variance $1/I = {}$: the pile of an unbiased estimate cannot have a smaller variance, at any $n$.",
                num_count(REPS),
                num_sig(1.0 / info, 3)
            ),
            (false, true) => format!(
                r"Each pile: $\sqrt n$ times the errors $\hat\theta - \theta$ of one unbiased estimate, over {} simulated samples of $n$. Green: the bell the formula would give, of variance $1/\operatorname{{E}}[s^2] = \theta^2$; its conditions fail here.",
                num_count(REPS)
            ),
        };
        let y = self.lens_heading(f, lay, &format!("Estimates of ${sym}$ against the limit"), &sub);
        let r = lay.lens;
        let y = self.size_buttons(f, lay, r.0.x, y, r.1.x - r.0.x);
        let k = self.size.min(SIZES.len() - 1);
        let n = SIZES[k];
        let (x0, x1) = (r.0.x + 32.0, r.1.x - 8.0);
        // (where the lens is short, as on a phone, the piles take all of it: each says its
        // own ratio, and the buttons change n)
        let ratios = r.1.y - y >= 420.0;
        let ratio_h = ((r.1.y - y) * 0.26).clamp(70.0, 190.0);
        let piles_bottom = if ratios { r.1.y - ratio_h - 28.0 - 24.0 - 4.0 } else { r.1.y - 4.0 };
        let each = ((piles_bottom - y) / ests.len() as f32).max(30.0);
        let (reach, top) = (self.look.limit.get(0) as f64, self.look.limit.get(1) as f64);
        let goal_reach = LIMIT_REACH / info.sqrt();
        let w = 2.0 * goal_reach / LIMIT_BINS as f64;
        for (e, est) in ests.iter().enumerate() {
            let y0 = y + e as f32 * each;
            let last = e + 1 == ests.len();
            let rect = (Vec2::new(x0, y0 + 18.0), Vec2::new(x1, y0 + each - if last { 24.0 } else { 6.0 }));
            let p = Plot::new(rect, [-reach, reach], [0.0, top]);
            if p.tiny() {
                continue;
            }
            p.backing(f, 32.0, if last { 24.0 } else { 4.0 }, 18.0, 8.0);
            let errs = &self.limit.errs[k][e];
            let mut counts = [0u32; LIMIT_BINS];
            let mut off = 0usize;
            for v in errs {
                let b = ((v + goal_reach) / w).floor();
                if b >= 0.0 && b < LIMIT_BINS as f64 {
                    counts[b as usize] += 1;
                } else {
                    off += 1;
                }
            }
            let total = errs.len().max(1) as f64;
            let heights: Vec<f64> = counts.iter().map(|c| *c as f64 / (total * w)).collect();
            p.bars(f, -goal_reach, w, &heights, 0.0, est_color(e).a(0.5));
            p.density(f, CURVES, |x| bell(1.0 / info, x), None, 1.8, TRUTH, TRUTH);
            p.vline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.6), false);
            // its name, and its variance in units of the limit
            let measured = self.limit.measured(k, e);
            let wild = m.kind == Kind::Cauchy && *est == Est::Mean;
            let said = match measured {
                _ if errs.is_empty() => String::new(),
                Some(_) if wild => format!(r"no variance: {} off the chart", pct(off as f64 / total, 0)),
                Some((_, ratio)) if lay.narrow => format!(r"variance ${} \times$ limit", num_sig(ratio, 3)),
                Some((_, ratio)) => format!(r"variance ${} \times$ the {}limit", num_sig(ratio, 3), if top_model { "would-be " } else { "" }),
                None => String::new(),
            };
            // (on plates: a pile may stand taller than the chart, under them)
            f.caption_px(Vec2::new(p.rect.0.x + 4.0, p.rect.0.y + 2.0), est.name(m.kind), lay.small, est_color(e), Align2::LEFT_TOP);
            if !said.is_empty() {
                f.caption_px(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 2.0), said, lay.small, est_color(e), Align2::RIGHT_TOP);
            }
            if !est.unbiased() {
                f.caption_px(Vec2::new(p.rect.0.x + 4.0, p.rect.0.y + 6.0 + lay.small + 4.0), "biased: the limit does not bind it", lay.small, pal::DIM, Align2::LEFT_TOP);
            }
            if last {
                self.look.axes[A_PILES].x(f, &p, [-goal_reach, goal_reach], &format!(r"$\sqrt n\,(\hat{{{sym}}} - {sym})$"), lay.small);
            }
        }
        // under them: n Var(θ̂) I at each size
        let rect = (Vec2::new(x0, r.1.y - ratio_h - 28.0), Vec2::new(x1, r.1.y - 28.0));
        let [lo, hi] = [self.look.limit.get(2) as f64, self.look.limit.get(3) as f64];
        let q = Plot::new(rect, [0.75, 3.25], [lo, hi]);
        if q.tiny() || !ratios {
            return;
        }
        q.backing(f, 32.0, 28.0, 22.0, 8.0);
        let title = if top_model { r"variance ÷ the would-be limit $\theta^2/n$" } else { r"variance ÷ the limit $1/(nI)$" };
        f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 6.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        q.hline(f, MARKS, 0.0, 1.6, TRUTH.a(0.9), true);
        let mut labels = vec![Label::new(q.at(0.8, 0.0) + Vec2::new(2.0, -4.0), Align2::LEFT_BOTTOM, if top_model { "would-be limit" } else { "the limit" }, TRUTH).key("limit")];
        let mut dots = Vec::new();
        for (e, est) in ests.iter().enumerate() {
            let wild = m.kind == Kind::Cauchy && *est == Est::Mean;
            let pts: Vec<(f64, f64)> = (0..SIZES.len())
                .map(|kk| {
                    let x = (SIZES[kk] as f64).log10();
                    let y = self.look.ratios.get(e * SIZES.len() + kk) as f64;
                    (x, if self.ratios_shown() && !wild { y } else { f64::NAN })
                })
                .collect();
            if wild {
                // no variance: a mark at the top for each size measured
                for (kk, &sz) in SIZES.iter().enumerate() {
                    let at = q.at((sz as f64).log10(), hi);
                    let seen = self.limit.measured(kk, e).is_some();
                    arrow_of(f, RATIO_K, at + Vec2::new(0.0, 14.0), at + Vec2::new(0.0, 2.0), 1.4, ALARM.a(if seen { 0.9 } else { 0.0 }));
                }
                away_path(f, RATIO_K, 60);
                if self.limit.done >= 2 {
                    labels.push(Label::new(q.at(2.0, hi) + Vec2::new(8.0, 4.0), Align2::LEFT_TOP, "the mean: no variance", ALARM).key(("est", e as u32)));
                }
            } else {
                if pts.iter().any(|p| p.1.is_finite()) {
                    q.path_even(f, RATIO_K, pts.iter().copied().filter(|p| p.1.is_finite()), 60, 1.4, est_color(e).a(0.8));
                } else {
                    away_path(f, RATIO_K, 60);
                }
                if let Some(&(lx, ly)) = pts.iter().rev().find(|p| p.1.is_finite()) {
                    let at = q.at(lx, ly);
                    let value = 10f64.powf(ly);
                    labels.push(Label::new(at + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, format!("${}$", num_sig(value, 3)), est_color(e)).key(("est", e as u32)).or(at + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP));
                }
            }
            for (x, y) in pts {
                dots.push((x, if wild { f64::NAN } else { y }));
            }
        }
        // (dots off the picture until measured: none jumps in)
        let placed: Vec<(Vec3, Color)> = dots
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                let e = i / SIZES.len();
                let at = q.at(x, y);
                if at.is_finite() && plot::within(at, q.rect, 0.5) {
                    (f.hud(at), est_color(e))
                } else {
                    (f.hud(AWAY), Color::CLEAR)
                }
            })
            .collect();
        let batch = plot::dot_batch(f, D_RATIO);
        for (p, c) in placed {
            batch.push(p, 7.0, c);
        }
        // the size shown
        q.vline(f, GUIDES, (n as f64).log10(), 1.0, pal::DIM.a(0.6), true);
        let lens_axis_x = [0.75, 3.25];
        self.look.axes[A_RATIO].log_x(f, &q, lens_axis_x, "$n$", lay.small);
        self.look.axes[A_RATIO_Y].log_y(f, &q, [self.limit_goal()[2] as f64, self.limit_goal()[3] as f64], "", lay.small);
        let done = Vec2::new(q.rect.1.x - 4.0, q.rect.0.y - 6.0);
        f.text_px(done, format!("{} samples of each size", num_count(self.limit.done)), lay.small, pal::DIM, Align2::RIGHT_BOTTOM);
        self.place(f, L_RATIO, q.rect, lay.small, labels);
    }

    /// The same family of coins (or counts) on three rulers, with the information each
    /// ruler gives.
    fn draw_rulers(&mut self, f: &mut Frame, lay: &Layout) {
        let rm = self.ruler_model();
        let counts = rm.kind == Kind::Counts;
        let truth = self.look.rulers.get(0) as f64;
        let sub = match (lay.narrow, counts) {
            (true, false) => r"13 coins spaced evenly by information; green: the true coin, $\pm 1/\sqrt{nI}$ for $n = 100$".to_string(),
            (true, true) => r"13 Poisson laws spaced evenly by information; green: the true $\lambda$, $\pm 1/\sqrt{nI}$ for $n = 100$".to_string(),
            (false, false) => format!(
                r"Thirteen coins spaced evenly by information: by the length $\int \sqrt I \, dp$, each is as far from the next as any other pair. Green: the true coin and one standard error either side for 100 tosses, $1/\sqrt{{nI}}$ in each ruler's own units.{}",
                if matches!(self.kind, Kind::Bell | Kind::Cauchy | Kind::Top) { " (For a bell's centre and a Cauchy's, the information is the same at every centre: the parameter is already such a ruler.)" } else { "" }
            ),
            (false, true) => r"Thirteen Poisson laws spaced evenly by information: by the length $\int \sqrt I \, d\lambda$, each is as far from the next as any other pair. Green: the true $\lambda$ and one standard error either side for 100 counts, $1/\sqrt{nI}$ in each ruler's own units.".to_string(),
        };
        let title = if counts { "One family of counts on three rulers" } else { "One family of coins on three rulers" };
        let y = self.lens_heading(f, lay, title, &sub);
        let r = lay.lens;
        let (x0, x1) = (r.0.x + 32.0, r.1.x - 16.0);
        let band = ((r.1.y - y - 10.0) / 3.0).max(40.0);
        // each ruler: what it measures, its range, the map from the parameter to it, and
        // the information in its units at a value of the parameter
        let lmax = 30.0;
        type Map = fn(f64) -> f64;
        let rulers: [(&str, [f64; 2], Map, Map); 3] = if counts {
            [
                (r"$\lambda$, the mean: $I(\lambda) = 1/\lambda$", [0.0, lmax], |l| l, |l| 1.0 / l),
                (r"$\ln\lambda$, the natural parameter: $I = \lambda$", [-2.5, lmax.ln() + 0.1], f64::ln, |l| l),
                (r"$\sqrt\lambda$: $I = 4$ everywhere", [0.0, lmax.sqrt() + 0.1], f64::sqrt, |_| 4.0),
            ]
        } else {
            [
                (r"$p$: $I(p) = 1/(p(1 - p))$", [0.0, 1.0], |p| p, |p| 1.0 / (p * (1.0 - p))),
                (r"the log-odds $\eta = \ln(p/(1 - p))$: $I(\eta) = p(1 - p)$", [-6.0, 6.0], |p| (p / (1.0 - p)).ln(), |p| p * (1.0 - p)),
                (r"$\varphi = \arcsin\sqrt p$: $I(\varphi) = 4$ everywhere", [0.0, std::f64::consts::FRAC_PI_2], |p| p.sqrt().asin(), |_| 4.0),
            ]
        };
        // the family: evenly spaced on the third ruler
        let members: Vec<f64> = (0..COINS)
            .map(|k| {
                let u = (k as f64 + 0.5) / COINS as f64;
                if counts {
                    let s = u * lmax.sqrt();
                    s * s
                } else {
                    let phi = u * std::f64::consts::FRAC_PI_2;
                    phi.sin().powi(2)
                }
            })
            .collect();
        let mut ruler_y = [0.0f32; 3];
        let mut plots = Vec::with_capacity(3);
        let mut labels = Vec::new();
        for (j, (name, range, map, inf)) in rulers.iter().enumerate() {
            let b0 = y + j as f32 * band;
            let line_y = b0 + band - 30.0;
            ruler_y[j] = line_y;
            // the information along this ruler, as a filled curve over it
            let area = (Vec2::new(x0, b0 + 22.0), Vec2::new(x1, line_y - 10.0));
            // (the information at the parameter whose ruler value is u)
            let back: Map = match (counts, j) {
                (false, 0) => |u| u,
                (false, 1) => |u| 1.0 / (1.0 + (-u).exp()),
                (false, _) => |u| u.sin().powi(2),
                (true, 0) => |u| u,
                (true, 1) => f64::exp,
                (true, _) => |u| u * u,
            };
            let cap = match j {
                0 => {
                    if counts {
                        6.0
                    } else {
                        16.0
                    }
                }
                1 => {
                    if counts {
                        1.4 * lmax
                    } else {
                        0.42
                    }
                }
                _ => 7.0,
            };
            let p = Plot::new(area, *range, [0.0, cap]);
            f.text_px(Vec2::new(x0 - 30.0, b0 + 4.0), *name, lay.text, pal::TEXT, Align2::LEFT_TOP);
            if !p.tiny() {
                let info_at = |u: f64| inf(back(u));
                p.area(f, range[0], range[1], 0.0, 160, TRUTH.a(0.035), info_at);
                p.curve(f, CURVES, 200, 1.4, TRUTH.a(0.6), |u| info_at(u).min(cap * 1.5));
                let at = p.at(range[0], cap);
                f.text_px(at + Vec2::new(-4.0, 0.0), if j == 0 && !counts { r"$I$ (to 16)" } else { "$I$" }, lay.small, TRUTH.a(0.8), Align2::RIGHT_TOP);
            }
            let ruler = Plot::new((Vec2::new(x0, line_y - 1.0), Vec2::new(x1, line_y)), *range, [0.0, 1.0]);
            plots.push((ruler, *map));
            // the ruler itself, with round values along it
            plot::line_of(f, AXES, Vec2::new(x0, line_y), Vec2::new(x1, line_y), 1.2, pal::DIM.a(0.9));
            let ticks = plot::Ticks::of(range[0], range[1], x1 - x0);
            for v in ticks.values() {
                let x = ruler.px_x(v);
                plot::line_of(f, AXES, Vec2::new(x, line_y), Vec2::new(x, line_y + 4.0), 1.0, pal::DIM.a(0.8));
                f.text_px(Vec2::new(x, line_y + 6.0), ticks.label(v), lay.small, pal::DIM, Align2::CENTER_TOP);
            }
            // the true value and one standard error either side, in this ruler's units
            let u = map(truth);
            let se = 1.0 / (RULER_N * inf(truth)).sqrt();
            let (a, b) = (ruler.px_x((u - se).max(range[0])).max(x0), ruler.px_x((u + se).min(range[1])).min(x1));
            let yb = line_y - 7.0;
            plot::line_of(f, MARKS, Vec2::new(a, yb), Vec2::new(b, yb), 2.4, TRUTH.a(0.9));
            plot::line_of(f, MARKS, Vec2::new(a, yb - 4.0), Vec2::new(a, yb + 4.0), 2.0, TRUTH.a(0.9));
            plot::line_of(f, MARKS, Vec2::new(b, yb - 4.0), Vec2::new(b, yb + 4.0), 2.0, TRUTH.a(0.9));
            let at = Vec2::new(ruler.px_x(u), yb - 6.0);
            labels.push(Label::new(at + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, format!(r"$\pm {}$", num_sig(se, 2)), TRUTH).key(("se", j as u32)).or(at + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM));
        }
        // the members on each ruler, and a line through each member from ruler to ruler
        let mut dots: Vec<(Vec3, Color)> = Vec::with_capacity(3 * COINS + 3);
        for &member in &members {
            let pts: Vec<Vec2> = plots.iter().zip(ruler_y).map(|((ruler, map), ly)| Vec2::new(ruler.px_x(map(member)), ly)).collect();
            for w in pts.windows(2) {
                let seen = w[0].x >= x0 - 0.5 && w[0].x <= x1 + 0.5 && w[1].x >= x0 - 0.5 && w[1].x <= x1 + 0.5;
                if seen {
                    plot::line_of(f, RULER_K, w[0], w[1], 1.0, pal::DIM.a(0.35));
                } else {
                    plot::line_of(f, RULER_K, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
                }
            }
            for p in pts {
                let seen = p.x >= x0 - 0.5 && p.x <= x1 + 0.5;
                dots.push(if seen { (f.hud(p), pal::WHITE.a(0.85)) } else { (f.hud(AWAY), Color::CLEAR) });
            }
        }
        for ((ruler, map), ly) in plots.iter().zip(ruler_y) {
            dots.push((f.hud(Vec2::new(ruler.px_x(map(truth)), ly)), TRUTH));
        }
        let batch = plot::dot_batch(f, D_COINS);
        for (p, c) in dots {
            batch.push(p, 7.0, c);
        }
        // the true value can be dragged along the first ruler
        if let Some((ruler, _)) = plots.first() {
            let at = Vec2::new(ruler.px_x(truth), ruler_y[0]);
            if let Some(to) = plot::screen_handle(f, 1, at, TRUTH) {
                let v = ruler.x_at(to.x);
                let kind = if counts { Kind::Counts } else { Kind::Coin };
                let [lo, hi] = kind.setting_range();
                let v = v.max(lo).min(hi);
                self.dragging = true;
                if self.kind == kind {
                    self.choose(kind, v);
                } else {
                    self.settings[kind.index()] = v;
                }
                self.look.rulers.snap(&[v as f32]);
            }
        }
        self.place(f, L_RULERS, (Vec2::new(r.0.x, y), r.1), lay.small, labels);
    }

    /// The divergence between the model at the truth and a neighbour, against ½ I δ²,
    /// and the two models side by side.
    fn draw_distance(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.model();
        let sym = m.kind.symbol();
        let info = m.info();
        let sub = if lay.narrow {
            format!(r"$\operatorname{{KL}}$ from ${}$ to ${sym} + \delta$ (green) and $\tfrac12 I\delta^2$ (orange)", m.truth_text())
        } else {
            format!(r"The Kullback–Leibler divergence from the model at ${}$ to the one at ${sym} + \delta$ (green), and $\tfrac12 I \delta^2$ (orange): for a small step, $I$ says how fast neighbours grow apart.", m.truth_text())
        };
        let y = self.lens_heading(f, lay, "How far apart are neighbours?", &sub);
        let r = lay.lens;
        let (x0, x1) = (r.0.x + 32.0, r.1.x - 8.0);
        let note_h = 2.0 * lay.small + 14.0;
        // the divergence and its parabola; their ratio; and, where there is room, the two
        // models themselves
        let room = r.1.y - y - note_h;
        let models = room >= 520.0;
        let charts = if models { 3.0 } else { 2.0 };
        let rest = (room - charts * (22.0 + 28.0)).max(40.0);
        let (h1, h2) = if models { (rest * 0.42, rest * 0.24) } else { (rest * 0.6, rest * 0.4) };
        let c1 = (Vec2::new(x0, y + 22.0), Vec2::new(x1, y + 22.0 + h1));
        let c_ratio = (Vec2::new(x0, c1.1.y + 28.0 + 22.0), Vec2::new(x1, c1.1.y + 28.0 + 22.0 + h2));
        let c2 = (Vec2::new(x0, c_ratio.1.y + 28.0 + 22.0), Vec2::new(x1, r.1.y - 28.0 - note_h));
        let (below, above, top) = (self.look.distance.get(0) as f64, self.look.distance.get(1) as f64, self.look.distance.get(2) as f64);
        let delta = self.delta;
        let p = Plot::new(c1, [-below, above], [0.0, top]);
        if !p.tiny() {
            p.backing(f, 32.0, 28.0, 22.0, 8.0);
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), format!(r"divergence from ${}$ to ${sym} + \delta$", m.truth_text()), lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            let xs = |i: usize| -below + (above + below) * i as f64 / 480.0;
            p.path_even(f, KL_K, (0..=480).map(|i| (xs(i), 0.5 * info * xs(i) * xs(i))), 300, 1.6, OTHER.a(0.9));
            p.path_even(f, KL_K, (0..=480).map(|i| (xs(i), m.kl(xs(i)))), 300, 2.2, TRUTH);
            p.vline(f, GUIDES, delta, 1.0, ASSUMED.a(0.7), true);
            let kl = m.kl(delta);
            let par = 0.5 * info * delta * delta;
            let mut labels = Vec::new();
            if let Some((dx, _)) = p.handle(f, 2, delta, kl.min(top), ASSUMED) {
                self.set_delta(dx);
                self.dragging = true;
            }
            let at = p.at(delta, kl.min(top));
            let kl_said = if kl.is_finite() { format!(r"$\operatorname{{KL}} = {}$", num_sig(kl, 3)) } else { r"$\operatorname{KL} = \infty$".to_string() };
            labels.push(Label::new(at + Vec2::new(10.0, -2.0), Align2::LEFT_BOTTOM, kl_said, TRUTH).key("kl").or(at + Vec2::new(-10.0, -2.0), Align2::RIGHT_BOTTOM));
            let at2 = p.at(delta, par.min(top));
            labels.push(Label::new(at2 + Vec2::new(10.0, 2.0), Align2::LEFT_TOP, format!(r"$\tfrac12 I\delta^2 = {}$", num_sig(par, 3)), OTHER).key("par").or(at2 + Vec2::new(-10.0, 2.0), Align2::RIGHT_TOP));
            let d_said = format!(r"$\delta = {}$", num_sig(delta, 2));
            labels.push(Label::new(p.at(delta, top) + Vec2::new(4.0, 3.0), Align2::LEFT_TOP, d_said, ASSUMED).key("delta").or(p.at(delta, top) + Vec2::new(-4.0, 3.0), Align2::RIGHT_TOP));
            self.look.axes[A_DISTANCE].x(f, &p, { let [b, a] = delta_reach(m); [-b, a] }, r"$\delta$", lay.small);
            let goal_top = 0.5 * info * { let [b, a] = delta_reach(m); b.max(a) }.powi(2) * 1.12;
            self.look.axes[A_DISTANCE_Y].y(f, &p, [0.0, goal_top], "", lay.small);
            self.place(f, L_DISTANCE, p.rect, lay.small, labels);
        }
        // their ratio: 1 at δ = 0, where the parabola has the divergence's own curvature
        let pr = Plot::new(c_ratio, [-below, above], [0.0, 2.0]);
        if !pr.tiny() {
            pr.backing(f, 32.0, 28.0, 22.0, 8.0);
            let title = if lay.narrow { r"divergence ÷ $\tfrac12 I\delta^2$".to_string() } else { r"divergence ÷ $\tfrac12 I\delta^2$: 1 at $\delta = 0$ (shaded: within 10 %)".to_string() };
            f.text_px(Vec2::new(pr.rect.0.x - 30.0, pr.rect.0.y - 6.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            pr.band(f, -below, above, 2, OTHER.a(0.05), |_| 0.9, |_| 1.1);
            pr.hline(f, MARKS, 1.0, 1.4, OTHER.a(0.9), false);
            let ratio = |d: f64| {
                let par = 0.5 * info * d * d;
                if d.abs() < 1e-9 * (above + below) {
                    // (the limit at 0: 1 for a smooth model, without end for the uniform)
                    if m.kind == Kind::Top {
                        f64::INFINITY
                    } else {
                        1.0
                    }
                } else {
                    m.kl(d) / par
                }
            };
            let xs = |i: usize| -below + (above + below) * i as f64 / 480.0;
            pr.path_even(f, KL_K, (0..=480).map(|i| (xs(i), ratio(xs(i)))), 300, 2.0, TRUTH);
            pr.vline(f, GUIDES, delta, 1.0, ASSUMED.a(0.7), true);
            self.look.axes[A_RATIO_D].x(f, &pr, { let [b, a] = delta_reach(m); [-b, a] }, r"$\delta$", lay.small);
            pr.y_axis(f, "", lay.small);
        }
        // the two models
        let goal = m.x_range();
        let (law, near) = (m.truth(), m.law(m.theta + delta));
        let ok = m.possible(m.theta + delta);
        let q = Plot::new(c2, goal, [0.0, self.story_goal()[2] as f64 * if m.kind == Kind::Top { 1.0 } else { 1.15 }]);
        if !models {
            away_path(f, CURVES, 300);
            away_path(f, CURVES, 300);
        } else if !q.tiny() {
            q.backing(f, 32.0, 26.0, 22.0, 8.0);
            let title = format!(r"the two models: ${}$ (green) and ${sym} = {}$ (purple)", m.truth_text(), num_sig(m.theta + delta, 3));
            f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 6.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            if m.discrete() {
                let (a, b) = (goal[0].ceil() as i64, goal[1].floor() as i64);
                for kk in a..=b {
                    let x = kk as f64;
                    q.bar(f, x - 0.36, x - 0.02, 0.0, law.density(x), 0.0, TRUTH.a(0.6));
                    if ok {
                        q.bar(f, x + 0.02, x + 0.36, 0.0, near.density(x), 0.0, ASSUMED.a(0.6));
                    }
                }
                away_path(f, CURVES, 300);
                away_path(f, CURVES, 300);
            } else {
                let xs = |i: usize| goal[0] + (goal[1] - goal[0]) * i as f64 / 480.0;
                q.path_even(f, CURVES, (0..=480).map(|i| (xs(i), law.density(xs(i)))), 300, 2.0, TRUTH);
                if ok {
                    q.path_even(f, CURVES, (0..=480).map(|i| (xs(i), near.density(xs(i)))), 300, 1.8, ASSUMED);
                } else {
                    away_path(f, CURVES, 300);
                }
            }
            x_ticks(f, &q, goal, m.kind, lay.small);
        }
        // how far the parabola holds, and the exponential family's view
        let [a, b] = self.agreement();
        let at = Vec2::new(r.0.x, r.1.y - note_h + 4.0);
        let agree = match m.kind {
            Kind::Bell => r"For a bell's centre they are equal at every $\delta$: the divergence is exactly $\delta^2/(2\sigma^2)$.".to_string(),
            Kind::Top => r"Not even close: the divergence grows like $\delta$, not $\delta^2$, and is infinite below 0.".to_string(),
            _ => {
                let (a, b) = band_inside(a, b);
                format!(r"$\tfrac12 I\delta^2$ within 10 % of the divergence for ${} < \delta < {}$.", num(a, 3), num(b, 3))
            }
        };
        f.text_px(at, agree, lay.small, pal::DIM, Align2::LEFT_TOP);
        let family = match m.kind {
            Kind::Coin => format!(r"In the log-odds $\eta$: $I(\eta) = A''(\eta) = p(1 - p) = {}$, the variance of a toss.", num_sig(m.theta * (1.0 - m.theta), 3)),
            Kind::Counts => format!(r"In $\eta = \ln\lambda$: $I(\eta) = A''(\eta) = \lambda = {}$, the variance of a count.", num_sig(m.theta, 3)),
            Kind::Bell => format!(r"In $\eta = \mu/\sigma^2$: $I(\eta) = A''(\eta) = \sigma^2 = {}$, the variance of a value.", num_sig(m.sigma * m.sigma, 3)),
            Kind::Cauchy => "The Cauchy is not in the exponential family.".to_string(),
            Kind::Top => "The uniform on 0 to θ is not in the exponential family.".to_string(),
        };
        f.text_px(at + Vec2::new(0.0, lay.small + 5.0), family, lay.small, pal::DIM, Align2::LEFT_TOP);
    }

    /// The range of δ about 0 over which the divergence and ½ I δ² are within 10 % of
    /// each other (as a share of the divergence), for the model chosen.
    fn agreement(&self) -> [f64; 2] {
        agreement_of(self.model(), 0.1)
    }

    /// The cloud of estimates of a bell's centre and spread, in the ellipse of the
    /// inverse information.
    fn draw_two(&mut self, f: &mut Frame, lay: &Layout) {
        let sub = if lay.narrow {
            format!(r"$I(\mu, \sigma) = \operatorname{{diag}}(1/\sigma^2,\ 2/\sigma^2)$; each dot one of {} samples; green: 95 % of the limit", num_count(CLOUD_REPS))
        } else {
            format!(
                r"For a bell, $I(\mu, \sigma) = \operatorname{{diag}}(1/\sigma^2,\ 2/\sigma^2)$: no term between the two, so in large samples each is learned as if the other were known. Each dot is one of {} simulated samples of $n$ from the standard bell: $\sqrt n$ times the errors of $\hat\mu$ and $\hat\sigma$. Green: the ellipse that holds 95 % of the limit, the bell with covariance $I^{{-1}}$.",
                num_count(CLOUD_REPS)
            )
        };
        let y = self.lens_heading(f, lay, "Two unknowns: a bell's centre and spread", &sub);
        let r = lay.lens;
        let y = self.size_buttons(f, lay, r.0.x, y, r.1.x - r.0.x);
        let k = self.size.min(SIZES.len() - 1);
        // a chart with the same scale both ways, so that the ellipse has its true shape
        let (u_reach, v_reach) = (3.5f64, 3.0f64);
        let room = Vec2::new(r.1.x - r.0.x - 40.0, r.1.y - y - 22.0 - 30.0 - 4.0 * (lay.small + 5.0) - 8.0);
        let scale = (room.x / (2.0 * u_reach as f32)).min(room.y / (2.0 * v_reach as f32)).max(1.0);
        let size = Vec2::new(2.0 * u_reach as f32 * scale, 2.0 * v_reach as f32 * scale);
        let left = r.0.x + 34.0 + ((room.x - size.x) * 0.5).max(0.0);
        let rect = (Vec2::new(left, y + 22.0), Vec2::new(left, y + 22.0) + size);
        let p = Plot::new(rect, [-u_reach, u_reach], [-v_reach, v_reach]);
        if p.tiny() {
            return;
        }
        p.backing(f, 32.0, 28.0, 22.0, 8.0);
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), format!(r"$n = {}$: $\sqrt n\,(\hat\mu - \mu)$ across, $\sqrt n\,(\hat\sigma - \sigma)$ up", num_count(SIZES[k])), lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        p.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.5), false);
        p.vline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.5), false);
        // every sample's dot, those not yet made off the picture
        let pts = &self.cloud.pts[k];
        let placed: Vec<(Vec3, Color)> = (0..CLOUD_REPS)
            .map(|i| match pts.get(i) {
                Some(&(a, b)) => {
                    let at = p.at(a, b);
                    if at.is_finite() && plot::within(at, p.rect, 0.5) {
                        (f.hud(at), ESTIMATE.a(0.55))
                    } else {
                        (f.hud(AWAY), Color::CLEAR)
                    }
                }
                None => (f.hud(AWAY), Color::CLEAR),
            })
            .collect();
        let batch = plot::dot_batch(f, D_CLOUD);
        for (q, c) in placed {
            batch.push(q, 3.5, c);
        }
        // the limit's ellipse: a² + 2b² = χ²₂(0.95)
        let c = chi2_95().sqrt();
        let ring = (0..=240).map(|i| {
            let t = i as f64 / 240.0 * std::f64::consts::TAU;
            (c * t.cos(), c / 2f64.sqrt() * t.sin())
        });
        p.path_even(f, ELLIPSE_K, ring, 300, 2.0, TRUTH);
        let mut labels = Vec::new();
        let rim = p.at(c * std::f64::consts::FRAC_1_SQRT_2, 0.5 * c);
        labels.push(Label::new(rim + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, "95 % of the limit", TRUTH).key("ellipse").leader(rim));
        p.x_axis(f, r"$\sqrt n\,(\hat\mu - \mu)$", lay.small);
        p.y_axis(f, "", lay.small);
        self.place(f, L_TWO, p.rect, lay.small, labels);
        let at = Vec2::new(r.0.x, p.rect.1.y + 34.0);
        let mut lines: Vec<(String, Color)> = Vec::with_capacity(4);
        match self.cloud.measured(k) {
            Some((inside, corr)) => {
                let inside = format!(r"inside the ellipse: {} of {} samples (95 % in the long run)", pct(inside, 1), num_count(self.cloud.pts[k].len()));
                let corr = format!(r"correlation of the two: ${}$", num(corr, 2));
                if lay.narrow {
                    lines.push((inside, ESTIMATE));
                    lines.push((corr, ESTIMATE));
                } else {
                    lines.push((format!("{inside}; {corr}"), ESTIMATE));
                }
                let len = self.cloud.pts[k].len();
                let mb = self.cloud.pts[k].iter().map(|p| p.1).sum::<f64>() / len.max(1) as f64;
                let low = if lay.narrow { "" } else { r" ($\hat\sigma$ divides by $n$: a little low)" };
                lines.push((format!(r"average of $\sqrt n\,(\hat\sigma - \sigma)$: ${}${low}", num_sig(mb, 2)), pal::DIM));
            }
            None => lines.push(("no samples yet".to_string(), ESTIMATE)),
        }
        let inverse = if lay.narrow { r"the limit's covariance $I^{-1} = \operatorname{diag}(\sigma^2,\ \sigma^2/2)$" } else { r"the limit's covariance $I^{-1} = \operatorname{diag}(\sigma^2,\ \sigma^2/2)$: $\sigma^2/n$ for $\hat\mu$, $\sigma^2/(2n)$ for $\hat\sigma$" };
        lines.push((inverse.to_string(), TRUTH));
        for (i, (text, color)) in lines.into_iter().enumerate() {
            f.text_px(at + Vec2::new(0.0, i as f32 * (lay.small + 5.0)), text, lay.small, color, Align2::LEFT_TOP);
        }
    }
}

/// The range of δ about 0 over which KL(θ₀ ‖ θ₀ + δ) and ½ I δ² differ by no more than
/// `tol` of the divergence: found by stepping out from 0 on each side (2 000 steps over
/// the distance lens's reach).
fn agreement_of(m: Model, tol: f64) -> [f64; 2] {
    let info = m.info();
    let [below, above] = delta_reach(m);
    let fits = |d: f64| {
        let kl = m.kl(d);
        kl.is_finite() && kl > 0.0 && ((0.5 * info * d * d - kl) / kl).abs() <= tol
    };
    let out = |reach: f64, sign: f64| {
        let steps = 2000;
        let mut last = 0.0;
        for i in 1..=steps {
            let d = sign * reach * i as f64 / steps as f64;
            if !fits(d) {
                return last;
            }
            last = d;
        }
        last
    };
    [out(below, -1.0), out(above, 1.0)]
}

/// The two ends of a band of δ, each rounded to the inside at three decimals: the band
/// written is then never wider than the one measured.
fn band_inside(a: f64, b: f64) -> (f64, f64) {
    ((a * 1000.0).ceil() / 1000.0, (b * 1000.0).floor() / 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The scene as an experiment sets it up, its runs finished.
    fn run(k: usize) -> FisherScene {
        let mut s = FisherScene::create();
        s.set_up(k);
        s.story.finish();
        s.limit.finish();
        s.cloud.finish();
        s
    }

    /// The models at a few settings each.
    fn models() -> Vec<Model> {
        let mut out = Vec::new();
        for kind in Kind::ALL {
            let [lo, hi] = kind.setting_range();
            for s in [lo, kind.opening(), hi] {
                out.push(Model::new(kind, s));
            }
        }
        out
    }

    /// Values a model gives, for checking its score and curvature against the library.
    fn some_values(m: Model) -> Vec<f64> {
        match m.kind {
            Kind::Coin => vec![0.0, 1.0],
            Kind::Counts => vec![0.0, 1.0, 3.0, 7.0],
            Kind::Bell | Kind::Cauchy => vec![-3.0, -0.4, 0.0, 0.9, 5.0],
            Kind::Top => vec![0.1 * m.theta, 0.5 * m.theta, 0.9 * m.theta],
        }
    }

    #[test]
    fn the_score_and_the_curvature_are_the_librarys_slopes() {
        // against central differences of the library's ln f in θ
        for m in models() {
            let h = 1e-5 * m.theta.abs().max(1.0);
            for x in some_values(m) {
                let lf = |t: f64| m.law(t).ln_density(x);
                let d1 = (lf(m.theta + h) - lf(m.theta - h)) / (2.0 * h);
                let d2 = (lf(m.theta + h) - 2.0 * lf(m.theta) + lf(m.theta - h)) / (h * h);
                let s = m.score(x);
                let c = m.curvature(x);
                assert!(close(s, d1, 1e-5 * (1.0 + s.abs())), "{m:?} at {x}: score {s} against {d1}");
                assert!(close(c, -d2, 2e-3 * (1.0 + c.abs())), "{m:?} at {x}: curvature {c} against {}", -d2);
            }
        }
    }

    #[test]
    fn the_two_faces_of_i_are_the_librarys() {
        // I as the mean square of the score and as the mean curvature, each an expectation
        // under the model, against the library's closed form and its two quadratures
        for m in models().into_iter().filter(|m| m.kind != Kind::Top) {
            let law = m.truth();
            let mean_score = laws::expect(&law, |x| m.score(x));
            let squared = laws::expect(&law, |x| m.score(x).powi(2));
            let curved = laws::expect(&law, |x| m.curvature(x));
            let i = m.info();
            assert!(close(mean_score, 0.0, 1e-9 * (1.0 + i.sqrt())), "{m:?}: E[s] = {mean_score}");
            assert!(close(squared, i, 1e-6 * i) && close(curved, i, 1e-6 * i), "{m:?}: {squared}, {curved} for {i}");
            // (the library's steps in θ are a thousandth of θ: a centre at 0 is written as 1
            // less a shift of 1, the same model)
            let shift = if matches!(m.kind, Kind::Bell | Kind::Cauchy) { 1.0 } else { 0.0 };
            let by_squares = laws::fisher_by_quadrature(|t| m.law(t - shift), m.theta + shift);
            let by_curvature = laws::fisher_by_curvature(|t| m.law(t - shift), m.theta + shift);
            assert!(close(by_squares, i, 1e-5 * i) && close(by_curvature, i, 1e-5 * i), "{m:?}: {by_squares}, {by_curvature} for {i}");
        }
        // the closed forms the panel states
        assert!(close(Model::new(Kind::Coin, 0.2).info(), 6.25, 1e-12));
        assert!(close(Model::new(Kind::Counts, 4.0).info(), 0.25, 1e-15));
        assert!(close(Model::new(Kind::Bell, 2.0).info(), 0.25, 1e-15));
        assert_eq!(Model::new(Kind::Cauchy, 0.0).info(), 0.5);
        // the uniform: every score is −1/θ, so E[s] = −1/θ, not 0, E[s²] = 1/θ², and the
        // mean curvature is −1/θ²: the identities do not hold
        let m = Model::new(Kind::Top, 2.0);
        let law = m.truth();
        assert!(close(laws::expect(&law, |x| m.score(x)), -0.5, 1e-12));
        assert!(close(laws::expect(&law, |x| m.score(x).powi(2)), 0.25, 1e-12) && close(m.info(), 0.25, 1e-15));
        assert!(close(laws::expect(&law, |x| m.curvature(x)), -0.25, 1e-12));
        // a Cauchy value bends its log-likelihood upwards (negative curvature) exactly when
        // it is more than 1 from the centre: half the time
        let c = Model::new(Kind::Cauchy, 0.0);
        assert!(c.curvature(0.99) > 0.0 && c.curvature(1.01) < 0.0 && c.curvature(-1.01) < 0.0);
        assert!(close(Law::cdf(&Dist::Cauchy { centre: 0.0, scale: 1.0 }, -1.0) * 2.0, 0.5, 1e-15));
    }

    #[test]
    fn the_divergence_is_the_quadratures_and_half_i_delta_squared_near_zero() {
        for m in models() {
            let [below, above] = delta_reach(m);
            for share in [-0.9, -0.3, 0.2, 0.8] {
                let d = if share < 0.0 { share * below } else { share * above };
                let exact = m.kl(d);
                let q = laws::kl_by_quadrature(&m.truth(), &m.law(m.theta + d));
                if m.kind == Kind::Top && d < 0.0 {
                    assert!(exact.is_infinite() && q.is_infinite(), "{m:?} {d}");
                    continue;
                }
                assert!(close(exact, q, 1e-9 * (1.0 + q)), "{m:?} at {d}: {exact} against {q}");
            }
            // for a small step, ½ I δ²: but for the uniform, whose divergence is first order
            let d = 1e-4 / m.info().sqrt();
            let ratio = m.kl(d) / (0.5 * m.info() * d * d);
            if m.kind == Kind::Top {
                assert!(ratio > 100.0, "{m:?}: {ratio}");
            } else {
                assert!(close(ratio, 1.0, 3e-3), "{m:?}: {ratio}");
            }
        }
        // the bell's is the parabola exactly; the uniform's ln(1 + δ/θ)
        let b = Model::new(Kind::Bell, 1.5);
        assert!(close(b.kl(0.8), 0.5 * 0.64 / 2.25, 1e-12));
        let [below, above] = delta_reach(b);
        assert_eq!(agreement_of(b, 0.1), [-below, above]);
        let t = Model::new(Kind::Top, 2.0);
        assert!(close(t.kl(0.5), (2.5f64 / 2.0).ln(), 1e-15));
        assert_eq!(agreement_of(t, 0.1), [0.0, 0.0]);
    }

    #[test]
    fn the_story_counts_what_it_draws() {
        let mut s = FisherScene::create();
        s.choose(Kind::Counts, 4.0);
        let st = &mut s.story;
        for _ in 0..800 {
            st.advance(1.0 / 60.0);
        }
        let n = st.counted;
        assert!(n > 100 && n < STORY_N, "{n}");
        // the log-likelihood on the grid is the sum of the library's ln f
        for j in [0, st.grid.len() / 3, st.grid.len() - 1] {
            let direct: f64 = st.xs[..n].iter().map(|x| st.model.law(st.grid[j]).ln_density(*x)).sum();
            assert!(close(st.sums[j], direct, 1e-9 * direct.abs()), "{j}");
        }
        // the ghosts are the sums at 10 and 100
        let at = |k: usize, j: usize| st.xs[..k].iter().map(|x| st.model.law(st.grid[j]).ln_density(*x)).sum::<f64>();
        assert!(close(st.ghosts[0][5], at(10, 5), 1e-9) && close(st.ghosts[1][7], at(100, 7), 1e-9));
        // the pile's shares add up to 1, and its moments are the scores'
        assert!(close(st.pile_shares().iter().sum::<f64>(), 1.0, 1e-12));
        let (mean, var) = st.score_moments().unwrap();
        let sc = &st.scores[..n];
        let m = sc.iter().sum::<f64>() / n as f64;
        assert!(close(mean, m, 1e-12) && close(var, sc.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n as f64, 1e-9));
        // the peak is the log-likelihood's highest point, and J its curvature there
        let (th, j) = st.peak().unwrap();
        let j = j.unwrap();
        let ll = |t: f64| st.xs[..n].iter().map(|x| st.model.law(t).ln_density(*x)).sum::<f64>();
        let h = 1e-3;
        assert!(ll(th) >= ll(th - h) && ll(th) >= ll(th + h));
        let d2 = (ll(th + h) - 2.0 * ll(th) + ll(th - h)) / (h * h);
        assert!(close(j, -d2, 1e-5 * j), "{j} against {}", -d2);
        // the averages of the two faces
        let k = 37;
        let avg = st.xs[..k].iter().map(|x| st.model.curvature(*x)).sum::<f64>() / k as f64;
        assert!(close(st.avg_curv[k - 1], avg, 1e-12));
        // the drawn curve has its top at 0
        let drawn = st.drawn_loglik();
        assert!(close(drawn.iter().copied().fold(f64::NEG_INFINITY, f64::max), 0.0, 1e-12));
        // and, with every observation counted whole, the peak marked on it is the m.l.e.
        // and its curvature J, to within the grid's spacing
        for kind in [Kind::Coin, Kind::Counts, Kind::Bell, Kind::Cauchy] {
            let mut st = Story::new(Model::new(kind, kind.opening()), SEED);
            st.finish();
            let (t, j) = st.peak().unwrap();
            let (dt, dj) = st.drawn_peak(&st.drawn_loglik()).unwrap();
            let (t, j, dj) = (t, j.unwrap(), dj.unwrap());
            assert!(close(dt, t, 0.02 / j.sqrt()) && close(dj, j, 0.02 * j), "{kind:?}: ({dt}, {dj}) against ({t}, {j})");
        }
    }

    #[test]
    fn the_score_balances_at_the_truth() {
        let s = run(0);
        let st = &s.story;
        assert_eq!((s.kind, s.lens, st.model.theta), (Kind::Coin, Lens::Curvature, 0.2));
        assert!(close(st.model.score(1.0), 5.0, 1e-12) && close(st.model.score(0.0), -1.25, 1e-12));
        assert!(close(0.2 * 5.0, 0.8 * 1.25, 1e-15));
        assert_eq!(st.xs.iter().sum::<f64>(), 195.0);
        let (mean, var) = st.score_moments().unwrap();
        assert_eq!((num_sig(mean, 2), num_sig(var, 3)), ("−0.031".to_string(), "6.13".to_string()));
        assert_eq!(num_sig(st.model.info(), 3), "6.25");
        // for a coin, a toss's squared score is its curvature
        for i in 0..STORY_N {
            assert!(close(st.scores[i].powi(2), st.model.curvature(st.xs[i]), 1e-12));
        }
        assert!(close(st.avg_sq[STORY_N - 1], st.avg_curv[STORY_N - 1], 1e-9));
    }

    #[test]
    fn sharper_with_more_data() {
        let s = run(1);
        let st = &s.story;
        assert_eq!((s.kind, s.lens), (Kind::Cauchy, Lens::Curvature));
        // the number of peaks of the log-likelihood of the first n values, on a fine grid
        let peaks = |n: usize| {
            let l: Vec<f64> = (0..=8000).map(|i| cauchy_loglik(&st.xs[..n], -10.0 + 20.0 * i as f64 / 8000.0)).collect();
            l.windows(3).filter(|w| w[1] > w[0] && w[1] > w[2]).count()
        };
        assert_eq!((peaks(3), peaks(10)), (2, 1));
        // at 1 000: J at the peak, against nI = 500, and the standard error it gives
        let (th, j) = st.peak().unwrap();
        let j = j.unwrap();
        assert_eq!((num_sig(j, 3), num_sig(1.0 / j.sqrt(), 2)), ("466".to_string(), "0.046".to_string()));
        assert_eq!(STORY_N as f64 * st.model.info(), 500.0);
        // close to the parabola: within 0.1 wherever the curve is less than 2 below its peak
        let top = cauchy_loglik(&st.xs, th);
        for i in 0..=400 {
            let t = th - 0.2 + 0.4 * i as f64 / 400.0;
            let drop = cauchy_loglik(&st.xs, t) - top;
            if drop > -2.0 {
                assert!(close(drop, -0.5 * j * (t - th).powi(2), 0.1), "{t}: {drop}");
            }
        }
        // the values that bend their log-likelihood the other way, and the two averages
        assert_eq!(st.xs.iter().filter(|x| st.model.curvature(**x) < 0.0).count(), 522);
        assert_eq!((num_sig(st.avg_curv[STORY_N - 1], 3), num_sig(st.avg_sq[STORY_N - 1], 3)), ("0.467".to_string(), "0.501".to_string()));
    }

    /// The measured n Var(θ̂) I of estimator e at the three sizes, to `figures`.
    fn ratios(s: &FisherScene, e: usize, figures: usize) -> Vec<String> {
        (0..SIZES.len()).map(|k| num_sig(s.limit.measured(k, e).unwrap().1, figures)).collect()
    }

    #[test]
    fn mean_against_median() {
        let s = run(2);
        assert_eq!((s.kind, s.lens, s.model().sigma), (Kind::Bell, Lens::Limit, 1.0));
        assert_eq!(s.limit.done, REPS);
        assert_eq!(ratios(&s, 0, 2), ["0.98", "1.0", "1.0"]);
        assert_eq!(ratios(&s, 0, 3), ["0.980", "1.02", "1.01"]);
        assert_eq!(ratios(&s, 1, 3), ["1.36", "1.61", "1.59"]);
        assert_eq!((num_sig(std::f64::consts::FRAC_PI_2, 3), pct(2.0 / std::f64::consts::PI, 0)), ("1.57".to_string(), "64 %".to_string()));
        // a measured variance wobbles by about √(2/(R − 1)) of itself
        assert_eq!(pct((2.0 / (REPS as f64 - 1.0)).sqrt(), 0), "2 %");
        // the mean's variance is the limit: n Var(x̄) = σ² = 1/I exactly; and the run's
        // measures lie within 3.5 of their wobbles of 1 and of π/2 at n = 1 000
        let wobble = (2.0 / (REPS as f64 - 1.0)).sqrt();
        for k in 0..SIZES.len() {
            assert!(close(s.limit.measured(k, 0).unwrap().1, 1.0, 3.5 * wobble), "{k}");
        }
        assert!(close(s.limit.measured(2, 1).unwrap().1, std::f64::consts::FRAC_PI_2, 3.5 * wobble * 1.6));
    }

    #[test]
    fn a_cauchys_centre() {
        let s = run(3);
        assert_eq!((s.kind, s.lens, s.size), (Kind::Cauchy, Lens::Limit, 2));
        assert_eq!(ratios(&s, 0, 3), ["1.46", "1.02", "0.991"]);
        assert_eq!(ratios(&s, 0, 2)[2], "0.99");
        assert_eq!(ratios(&s, 1, 3), ["1.63", "1.27", "1.23"]);
        let pi = std::f64::consts::PI;
        assert_eq!((num_sig(pi * pi / 8.0, 3), pct(8.0 / (pi * pi), 0)), ("1.23".to_string(), "81 %".to_string()));
        // the mean: its √n-scaled errors at n = 1 000, off the chart
        let reach = LIMIT_REACH / s.model().info().sqrt();
        let off = s.limit.errs[2][2].iter().filter(|v| v.abs() > reach).count() as f64 / REPS as f64;
        assert_eq!(pct(off, 0), "88 %");
        // as a Cauchy of width √n says: P(|C| > reach/√n) for the standard Cauchy
        let p = 2.0 * Law::survival(&Dist::Cauchy { centre: 0.0, scale: 1.0 }, reach / 1000f64.sqrt());
        assert!(close(off, p, 0.02), "{off} against {p}");
        // and its measured variance is no number to speak of: far beyond the chart's top
        assert!(s.limit.measured(2, 2).unwrap().1 > 1e4);
        // the m.l.e. is the highest point of the log-likelihood: on a fine grid about
        // it, for some of the samples of 10
        let m = s.model();
        for r in 0..20 {
            let mut rng = stream_rng(SEED, 100 + 10 * m.kind.index() as u64, r);
            let xs: Vec<f64> = (0..10).map(|_| m.truth().sample(&mut rng)).collect();
            let t = Est::CauchyMle.of(&mut xs.clone());
            assert!(close(t * 10f64.sqrt(), s.limit.errs[0][0][r], 1e-9));
            let best = cauchy_loglik(&xs, t);
            for i in 0..=4000 {
                let u = -20.0 + 40.0 * i as f64 / 4000.0;
                assert!(cauchy_loglik(&xs, u) <= best + 1e-9, "sample {r}: {u} beats {t}");
            }
        }
    }

    #[test]
    fn a_model_that_beats_the_limit() {
        let s = run(4);
        assert_eq!((s.kind, s.lens, s.size, s.model().theta), (Kind::Top, Lens::Limit, 2, 1.0));
        assert_eq!(ratios(&s, 0, 2), ["0.087", "0.0097", "0.0010"]);
        assert_eq!(ratios(&s, 1, 2), ["0.34", "0.33", "0.33"]);
        // in the long run 1/(n + 2) and 1/3, within what 4 000 samples can tell
        let wobble = (2.0 / (REPS as f64 - 1.0)).sqrt();
        for (k, &n) in SIZES.iter().enumerate() {
            let (_, r) = s.limit.measured(k, 0).unwrap();
            assert!(close(r * (n as f64 + 2.0), 1.0, 3.5 * wobble), "{n}: {r}");
            let (_, r) = s.limit.measured(k, 1).unwrap();
            assert!(close(r * 3.0, 1.0, 3.5 * wobble), "{n}: {r}");
        }
        // both unbiased: their errors average 0, within what the samples can tell
        for e in 0..2 {
            for k in 0..SIZES.len() {
                let (mean, r) = s.limit.measured(k, e).unwrap();
                assert!(mean.abs() < 4.0 * (r / s.model().info() / REPS as f64).sqrt(), "{e} {k}: {mean}");
            }
        }
        // every score is −1/θ: no balance
        let st = &s.story;
        assert!(st.scores.iter().all(|v| *v == -1.0));
    }

    #[test]
    fn another_ruler_for_a_coin() {
        let s = run(5);
        assert_eq!((s.kind, s.lens, s.ruler_model().theta), (Kind::Coin, Lens::Rulers, 0.2));
        // the information in the log-odds and in arcsin √p, from the library's I(p) and
        // the square of dp/dη, dp/dφ
        let p = 0.2;
        let ip = laws::Model::Bernoulli.fisher(p);
        let in_eta = laws::reparametrise(ip, p * (1.0 - p));
        let phi = p.sqrt().asin();
        let in_phi = laws::reparametrise(ip, 2.0 * phi.sin() * phi.cos());
        assert!(close(in_eta, p * (1.0 - p), 1e-15) && close(in_phi, 4.0, 1e-12));
        // the log-odds is the natural parameter: I there is A'', the variance of a toss
        let eta = Family::Bernoulli.natural(&[p]);
        assert!(close(Family::Bernoulli.covariance_statistic(&eta)[0], in_eta, 1e-15));
        // one standard error for 100 tosses, in each ruler's units
        let se = |i: f64| num_sig(1.0 / (RULER_N * i).sqrt(), 2);
        assert_eq!((se(ip), se(in_eta), se(in_phi)), ("0.040".to_string(), "0.25".to_string(), "0.050".to_string()));
        // in φ it is 0.050 whatever the coin
        for q in [0.03f64, 0.5, 0.9] {
            let f = q.sqrt().asin();
            assert!(close(laws::reparametrise(laws::Model::Bernoulli.fisher(q), 2.0 * f.sin() * f.cos()), 4.0, 1e-10));
        }
        // the coins are evenly spaced in φ, so by information each is as far from the
        // next as any other pair: √I_φ Δφ the same for every pair
        let phis: Vec<f64> = (0..COINS).map(|k| ((k as f64 + 0.5) / COINS as f64 * std::f64::consts::FRAC_PI_2).sin().powi(2).sqrt().asin()).collect();
        let steps: Vec<f64> = phis.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.iter().all(|d| close(*d, steps[0], 1e-12)));
        // and the length ∫ √I(p) dp between neighbouring coins, by quadrature, is 2Δφ
        // for every pair (their divergences are not equal: 0.021 to 0.043)
        let ps: Vec<f64> = phis.iter().map(|f| f.sin().powi(2)).collect();
        for w in ps.windows(2) {
            let length = laws::integrate(|q| laws::Model::Bernoulli.fisher(q).sqrt(), w[0], w[1]);
            assert!(close(length, 2.0 * steps[0], 1e-9), "{length}");
        }
        let fam = Family::Bernoulli;
        let kls: Vec<f64> = ps.windows(2).map(|w| fam.kl_divergence(&fam.natural(&[w[0]]), &fam.natural(&[w[1]]))).collect();
        assert!(kls.iter().all(|k| *k > 0.021 && *k < 0.043), "{kls:?}");
    }

    #[test]
    fn how_far_apart_are_neighbours() {
        let s = run(6);
        assert_eq!((s.kind, s.lens, s.delta), (Kind::Coin, Lens::Distance, 0.1));
        let m = s.model();
        assert_eq!(num_sig(m.kl(0.1), 3), "0.0257");
        assert_eq!(num_sig(0.5 * m.info() * 0.01, 3), "0.0312");
        let [a, b] = s.agreement();
        // (the band as the caption and the label write it: each end rounded to the inside)
        let (ia, ib) = band_inside(a, b);
        assert!(ia >= a && ib <= b && ia - a < 1e-3 && b - ib < 1e-3);
        assert_eq!((num(ia, 3), num(ib, 3)), ("−0.037".to_string(), "0.042".to_string()));
        assert!(TRIALS[6].caption.contains(&format!(r"for $-{} < \delta < {}$", num(-ia, 3), num(ib, 3))), "{}", TRIALS[6].caption);
        assert_eq!((num_sig(m.kl(-0.1), 2), num_sig(m.kl(0.1), 2)), ("0.044".to_string(), "0.026".to_string()));
        // just beyond the range they differ by more than 10 %
        for d in [a * 1.02, b * 1.02] {
            assert!(((0.5 * m.info() * d * d - m.kl(d)) / m.kl(d)).abs() > 0.1);
        }
        // the coin's information is larger at 0.1 than at 0.3
        assert!(Model::new(Kind::Coin, 0.1).info() > Model::new(Kind::Coin, 0.3).info());
        assert_eq!(num_sig(0.2 * 0.8, 2), "0.16");
    }

    #[test]
    fn two_unknowns() {
        // the bell's information in (μ, σ), from the library's in (μ, σ²) with
        // dσ²/dσ = 2σ: diag(1/σ², 2/σ²), and its inverse diag(σ², σ²/2)
        let sigma: f64 = 1.3;
        let i = laws::reparametrise_matrix(&laws::fisher_normal(0.0, sigma * sigma), &[1.0, 0.0, 0.0, 2.0 * sigma], 2);
        assert!(close(i[0], 1.0 / (sigma * sigma), 1e-12) && close(i[3], 2.0 / (sigma * sigma), 1e-12) && i[1] == 0.0 && i[2] == 0.0);
        // the cloud: the share within the 95 % ellipse, and the correlation, at each size
        let mut c = Cloud::new(SEED);
        c.finish();
        let said: Vec<String> = (0..3).map(|k| pct(c.measured(k).unwrap().0, 1)).collect();
        assert_eq!(said, ["94.4 %", "95.4 %", "94.4 %"]);
        for k in 0..3 {
            let (inside, r) = c.measured(k).unwrap();
            // within what 2 000 samples can tell of 95 %, and of no correlation
            assert!(close(inside, 0.95, 3.5 * (0.95f64 * 0.05 / CLOUD_REPS as f64).sqrt()), "{k}: {inside}");
            assert!(r.abs() < 3.5 / (CLOUD_REPS as f64).sqrt(), "{k}: {r}");
        }
        // σ̂ divides by n: a little low on average, most at n = 10
        let low = |k: usize| c.pts[k].iter().map(|p| p.1).sum::<f64>() / CLOUD_REPS as f64;
        assert!(low(0) < -0.15 && low(0) < low(1) && low(1) < 0.0);
        assert!(close(chi2_95(), 5.991464547107979, 1e-12));
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let s = FisherScene::create();
        let t = &TRIALS[OPENING];
        assert_eq!((s.kind, s.lens, s.model().theta), (t.kind, t.lens, t.setting));
        assert!(s.story.film.playing);
    }

    #[test]
    fn estimators_and_medians() {
        assert_eq!(median_of(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median_of(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        assert!(median_of(&mut []).is_nan());
        let xs = [0.2, 0.9, 0.4, 0.6];
        assert!(close(Est::Top.of(&mut xs.clone()), 0.9 * 5.0 / 4.0, 1e-15));
        assert!(close(Est::TwiceMean.of(&mut xs.clone()), 1.05, 1e-15));
        assert!(close(Est::Laplace.of(&mut [1.0, 0.0, 1.0]), 0.6, 1e-15));
        assert!(close(Est::Variance.of(&mut [1.0, 3.0]), 2.0, 1e-15));
        // a sample all alike: its Cauchy m.l.e. is that value
        assert!(close(cauchy_mle(&[2.0; 5], 2.0), 2.0, 1e-12));
    }

    #[test]
    fn degenerate_settings_are_finite() {
        // the ends of every slider: the story, its peak, the drawn curves and the
        // limit's first samples stay finite
        for m in models() {
            let mut s = FisherScene::create();
            s.choose(m.kind, if m.kind == Kind::Bell { m.sigma } else { m.theta });
            for _ in 0..40 {
                s.advance(0.1, 0.1);
            }
            s.follow(0.1, false);
            assert!(s.look.story.shown.iter().all(|v| v.is_finite()), "{m:?}: {:?}", s.look.story.shown);
            assert!(s.look.window.shown.iter().all(|v| v.is_finite()) && s.look.faces.shown.iter().all(|v| v.is_finite()));
            assert!(s.look.limit.shown.iter().all(|v| v.is_finite()) && s.look.distance.shown.iter().all(|v| v.is_finite()));
            let st = &s.story;
            assert!(st.drawn_loglik().iter().all(|v| !v.is_nan()), "{m:?}");
            assert!(st.avg_sq.iter().chain(&st.avg_curv).all(|v| v.is_finite()), "{m:?}");
            if let Some((t, j)) = st.peak() {
                assert!(t.is_finite() && j.is_none_or(|j| j.is_finite() && j > 0.0), "{m:?}");
            }
            let mut l = Limit::new(s.model(), SEED);
            for _ in 0..5 {
                l.step();
            }
            for k in 0..SIZES.len() {
                for e in 0..s.model().estimators().len() {
                    assert!(l.errs[k][e].iter().all(|v| v.is_finite()), "{m:?} {k} {e}");
                }
            }
            let [a, b] = agreement_of(s.model(), 0.1);
            assert!(a.is_finite() && b.is_finite() && a <= 0.0 && b >= 0.0);
            assert!(default_delta(s.model()).is_finite() && default_delta(s.model()) > 0.0);
            s.set_delta(f64::NAN);
            s.set_delta(1e9);
            assert!(s.delta.is_finite());
        }
        // a coin whose tosses are all tails so far: the peak is at 0, an end, with no
        // curvature
        let mut st = Story::new(Model::new(Kind::Coin, 0.02), SEED);
        while st.counted < 3 && st.xs[st.counted] == 0.0 {
            st.add_next();
        }
        if st.counted > 0 && st.xs[..st.counted].iter().all(|x| *x == 0.0) {
            assert_eq!(st.peak(), Some((0.0, None)));
        }
        // a setting that is not a number is the kind's opening one
        assert_eq!(Model::new(Kind::Coin, f64::NAN).theta, 0.2);
    }

    #[test]
    fn a_run_is_the_same_however_its_frames_fall() {
        let model = Model::new(Kind::Counts, 4.0);
        let (mut a, mut b) = (Story::new(model, 3), Story::new(model, 3));
        for _ in 0..600 {
            a.advance(1.0 / 60.0);
        }
        for _ in 0..1200 {
            b.advance(1.0 / 120.0);
        }
        assert_eq!((a.counted, &a.sums, &a.pile), (b.counted, &b.sums, &b.pile));
        // and the limit's samples do not depend on how many are taken in a frame
        let mut l = Limit::new(model, SEED);
        for _ in 0..7 {
            l.step();
        }
        let mut m = Limit::new(model, SEED);
        for _ in 0..3 {
            m.step();
        }
        for _ in 0..4 {
            m.step();
        }
        assert_eq!(l.errs, m.errs);
    }
}
