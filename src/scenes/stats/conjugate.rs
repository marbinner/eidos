//! Conjugate priors: five pairs of a likelihood and a prior for which updating a belief
//! is adding numbers.
//!
//! On the left, one pair at a time: the prior (purple), the likelihood rescaled to area 1
//! (cyan) and the posterior (yellow) over the parameter θ, the data beneath as a strip,
//! and the update written out as arithmetic. Under the chart, a beam in the data's own
//! units: the prior's imagined observations (purple) and the real ones (cyan) as two
//! weights, the posterior's mean (yellow) the point where they balance. Beside the
//! chart, the prior's worth in observations against the data's number (drag it). On the
//! right, one of four lenses: the five pairs as one line of the exponential family; the
//! prediction for the next value against "plug in the estimate"; a prior with two humps
//! (a mixture of two conjugate priors, whose weights move); and, with much data, the
//! posterior against the bell of the large-sample theory, the gap measured.
//!
//! Conventions, as the library has them (and the panel says): the coin's chance p has a
//! Beta(a, b) prior; a Poisson count's mean λ and an exponential wait's RATE λ have a
//! Gamma(α, β) prior of shape α and RATE β; a bell's mean μ (its spread σ = 1 known) has
//! a normal prior N(m, v) given by its mean and VARIANCE; the die's three chances a
//! Dirichlet(α₁, α₂, α₃). The prior's worth ν and imagined average m (of T(x) = x, or of
//! which face for the die) are those of the exponential family's conjugate form, a
//! density in the natural parameter η proportional to exp(ηχ − νA(η)) with χ = νm: so
//! Beta(νm, ν(1 − m)), Gamma(νm, ν) for counts, Gamma(ν + 1, νm) for waits (m the mean
//! wait), N(m, σ²/ν), Dirichlet(νm₁, νm₂, νm₃).

use super::plot::{self, Axis, Bars, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, AnyLaw, BetaBinomial, BetaPrior, Dirichlet, GammaPrior, Law, Model, NormalInverseGamma, NormalPrior};
use crate::math::stats::{self as st, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "conjugate",
    title: "Conjugate priors",
    group: TOGETHER,
    blurb: "Pairs of prior and likelihood for which updating a belief is adding numbers: imagined earlier observations, the predictions that follow, and what such a prior cannot say.",
    make: |_| Box::new(ConjugateScene::create()),
};

// ----- the sizes of things -----------------------------------------------------------------

/// The known spread of the bell's values.
const SIGMA: f64 = 1.0;
/// How many further tosses (or rolls) the prediction for the coin (or the die) is of: for
/// one alone the prediction is the plug-in, exactly.
const NEXT: u32 = 10;
/// The most observations a run may hold.
const MOST: usize = 2000;
/// The least and greatest worth of a prior, in observations.
const WORTH: [f64; 2] = [0.5, 1000.0];
/// Values arrive at `ARRIVE` a second, and from there faster in proportion to how many
/// have come (`GROWTH` times the count a second), up to `ARRIVE_MOST`: 10 to 100 then take
/// as long as 100 to 1000.
const ARRIVE: f64 = 6.0;
const GROWTH: f64 = 1.2;
const ARRIVE_MOST: f64 = 1500.0;
/// The counts at which the gap between the posterior and the bell is measured.
const CHECKS: [usize; 20] = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000];
/// The posteriors on the way kept for the fan of a replay.
const FAN: usize = 60;
/// Points across the triangle's side for its shading and level lines.
const GRID: usize = 44;

// ----- the five pairs ------------------------------------------------------------------------

/// A likelihood and its conjugate prior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    /// Coin tosses (1 heads, 0 tails), chance p, a beta prior.
    Coin,
    /// Poisson counts of mean λ, a gamma prior.
    Counts,
    /// Exponential waits of rate λ, a gamma prior.
    Waits,
    /// Values from a bell of mean μ and known spread σ, a normal prior.
    Bell,
    /// Rolls of a three-way die (faces 0, 1, 2 inside, 1, 2, 3 on the screen), a
    /// Dirichlet prior.
    Die,
}

impl Pair {
    const ALL: [Pair; 5] = [Pair::Coin, Pair::Counts, Pair::Waits, Pair::Bell, Pair::Die];

    fn index(self) -> usize {
        Pair::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }

    fn word(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Pair::Coin, false) => "coin tosses",
            (Pair::Coin, true) => "coin",
            (Pair::Counts, false) => "Poisson counts",
            (Pair::Counts, true) => "counts",
            (Pair::Waits, false) => "waiting times",
            (Pair::Waits, true) => "waits",
            (Pair::Bell, false) => "a bell's mean",
            (Pair::Bell, true) => "bell",
            (Pair::Die, false) => "a three-way die",
            (Pair::Die, true) => "die",
        }
    }

    /// The range of θ on the main chart (the die's is its triangle).
    fn theta_range(self) -> [f64; 2] {
        match self {
            Pair::Coin | Pair::Die => [0.0, 1.0],
            Pair::Counts => [-0.5, 8.5],
            Pair::Waits => [0.0, 2.0],
            Pair::Bell => [-3.0, 4.0],
        }
    }

    /// The range of the data on the strip under the chart, which is also the beam's: the
    /// same as θ's where θ is the data's mean (all but the waits, whose θ is a rate).
    fn data_range(self) -> [f64; 2] {
        match self {
            Pair::Waits => [0.0, 10.0],
            Pair::Die => [-0.5, 2.5],
            _ => self.theta_range(),
        }
    }

    /// Where the prior's imagined average may be put.
    fn mean_range(self) -> [f64; 2] {
        match self {
            Pair::Coin => [0.01, 0.99],
            Pair::Counts => [0.05, 8.0],
            Pair::Waits => [0.2, 9.8],
            Pair::Bell => [-2.9, 3.9],
            Pair::Die => [0.02, 0.96],
        }
    }

    /// The truth as the scene opens.
    fn truth0(self) -> [f64; 3] {
        match self {
            Pair::Coin => [0.7, 0.0, 0.0],
            Pair::Counts => [3.0, 0.0, 0.0],
            Pair::Waits => [0.5, 0.0, 0.0],
            Pair::Bell => [1.0, 0.0, 0.0],
            Pair::Die => [0.5, 0.3, 0.2],
        }
    }

    /// The prior as the scene opens.
    fn prior0(self) -> Belief {
        match self {
            Pair::Coin => Belief::one(4.0, 0.5),
            Pair::Counts => Belief::one(2.0, 2.0),
            Pair::Waits => Belief::one(3.0, 3.0),
            Pair::Bell => Belief::one(1.0, 0.0),
            Pair::Die => Belief { worth: 6.0, mean: [1.0 / 3.0; 3] },
        }
    }

    /// The two humps of a mixture prior as the scene opens: a part low and a part high.
    fn humps0(self) -> [Belief; 2] {
        match self {
            Pair::Coin => [Belief::one(20.0, 0.2), Belief::one(20.0, 0.8)],
            Pair::Counts => [Belief::one(10.0, 1.0), Belief::one(10.0, 5.0)],
            Pair::Waits => [Belief::one(10.0, 1.0), Belief::one(10.0, 5.0)],
            Pair::Bell => [Belief::one(4.0, -1.5), Belief::one(4.0, 2.5)],
            Pair::Die => [Belief { worth: 20.0, mean: [0.7, 0.15, 0.15] }, Belief { worth: 20.0, mean: [0.15, 0.15, 0.7] }],
        }
    }

    /// One observation from the truth.
    fn draw(self, truth: &[f64; 3], rng: &mut Rng) -> f64 {
        match self {
            Pair::Coin => Dist::Bernoulli { p: truth[0] }.sample(rng),
            Pair::Counts => Dist::Poisson { mean: truth[0] }.sample(rng),
            Pair::Waits => Dist::Exponential { rate: truth[0] }.sample(rng),
            Pair::Bell => Dist::Normal { mean: truth[0], sd: SIGMA }.sample(rng),
            Pair::Die => {
                let u = st::unit(rng);
                if u < truth[0] {
                    0.0
                } else if u < truth[0] + truth[1] {
                    1.0
                } else {
                    2.0
                }
            }
        }
    }

    /// The statistic T(x) of one observation: x itself, or for the die which face (all
    /// three, though the third follows from the other two).
    fn stat(self, x: f64) -> [f64; 3] {
        match self {
            Pair::Die => {
                let mut t = [0.0; 3];
                if let Some(v) = t.get_mut(x.round().clamp(0.0, 2.0) as usize) {
                    *v = 1.0;
                }
                t
            }
            _ => [x, 0.0, 0.0],
        }
    }

    /// The model of one observation in θ, for its Fisher information (the die's for the
    /// chance of face 1 alone: a Bernoulli).
    fn model(self) -> Model {
        match self {
            Pair::Coin | Pair::Die => Model::Bernoulli,
            Pair::Counts => Model::Poisson,
            Pair::Waits => Model::Exponential,
            Pair::Bell => Model::NormalMean { sd: SIGMA },
        }
    }

    /// The truth's mean of T, where the beam puts it (the waits': the mean wait 1/λ).
    fn truth_average(self, truth: &[f64; 3]) -> [f64; 3] {
        match self {
            Pair::Waits => [1.0 / truth[0], 0.0, 0.0],
            Pair::Die => *truth,
            _ => [truth[0], 0.0, 0.0],
        }
    }
}

// ----- beliefs as imagined data ------------------------------------------------------------------

/// A conjugate prior or posterior as imagined data: worth `worth` observations whose
/// average of T is `mean` (for one number, only `mean[0]` counts). In the exponential
/// family's form this is ν = worth and χ = worth × mean.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Belief {
    worth: f64,
    mean: [f64; 3],
}

impl Belief {
    fn one(worth: f64, mean: f64) -> Belief {
        Belief { worth, mean: [mean, 0.0, 0.0] }
    }

    /// After data: the imagined and the real observations pooled, ν + n of them, their
    /// average the weighted average of the two averages.
    fn after(&self, s: &Summary) -> Belief {
        if s.n <= 0.0 {
            return *self;
        }
        let worth = self.worth + s.n;
        let mut mean = [0.0; 3];
        for (k, m) in mean.iter_mut().enumerate() {
            *m = (self.worth * self.mean[k] + s.total[k]) / worth;
        }
        Belief { worth, mean }
    }

    /// χ, the prior's first number: worth times average.
    fn chi(&self, k: usize) -> f64 {
        self.worth * self.mean[k]
    }
}

/// What the data say through the statistic: how many, and the total of T.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Summary {
    n: f64,
    total: [f64; 3],
}

impl Summary {
    fn of(pair: Pair, values: &[f64]) -> Summary {
        let mut s = Summary::default();
        for &x in values {
            let t = pair.stat(x);
            s.n += 1.0;
            for k in 0..3 {
                s.total[k] += t[k];
            }
        }
        s
    }

    /// Two batches of data together.
    #[cfg(test)]
    fn join(&self, other: &Summary) -> Summary {
        Summary { n: self.n + other.n, total: [self.total[0] + other.total[0], self.total[1] + other.total[1], self.total[2] + other.total[2]] }
    }

    /// The data's average of T (not a number without data).
    fn mean(&self, k: usize) -> f64 {
        if self.n > 0.0 {
            self.total[k] / self.n
        } else {
            f64::NAN
        }
    }
}

/// A conjugate prior or posterior as the library has it.
#[derive(Clone, Debug, PartialEq)]
enum Conj {
    Beta(BetaPrior),
    Gamma(GammaPrior),
    Normal(NormalPrior),
    Dir(Dirichlet),
}

/// The library's prior (or posterior) for a belief: see the module's comment for the
/// conventions.
fn conj(pair: Pair, b: &Belief) -> Conj {
    let (nu, m) = (b.worth, b.mean);
    match pair {
        Pair::Coin => Conj::Beta(BetaPrior { a: nu * m[0], b: nu * (1.0 - m[0]) }),
        Pair::Counts => Conj::Gamma(GammaPrior { shape: nu * m[0], rate: nu }),
        Pair::Waits => Conj::Gamma(GammaPrior { shape: nu + 1.0, rate: nu * m[0] }),
        Pair::Bell => Conj::Normal(NormalPrior { mean: m[0], variance: SIGMA * SIGMA / nu }),
        Pair::Die => Conj::Dir(Dirichlet::new(&[nu * m[0], nu * m[1], nu * m[2]])),
    }
}

/// The belief a library prior stands for (the inverse of [`conj`]).
#[cfg(test)]
fn belief_of(pair: Pair, c: &Conj) -> Belief {
    match (pair, c) {
        (Pair::Coin, Conj::Beta(p)) => Belief::one(p.a + p.b, p.a / (p.a + p.b)),
        (Pair::Counts, Conj::Gamma(g)) => Belief::one(g.rate, g.shape / g.rate),
        (Pair::Waits, Conj::Gamma(g)) => Belief::one(g.shape - 1.0, g.rate / (g.shape - 1.0)),
        (Pair::Bell, Conj::Normal(n)) => Belief::one(SIGMA * SIGMA / n.variance, n.mean),
        (Pair::Die, Conj::Dir(d)) => {
            let t: f64 = d.alpha.iter().sum();
            Belief { worth: t, mean: [d.alpha[0] / t, d.alpha[1] / t, d.alpha[2] / t] }
        }
        _ => Belief::one(f64::NAN, f64::NAN),
    }
}

/// The library's own update: the posterior after the data, by each pair's `posterior`.
fn update(pair: Pair, c: &Conj, s: &Summary) -> Conj {
    match (pair, c) {
        (Pair::Coin, Conj::Beta(p)) => Conj::Beta(p.posterior(s.total[0], s.n - s.total[0])),
        (Pair::Counts, Conj::Gamma(g)) => Conj::Gamma(g.posterior_poisson(s.total[0], s.n)),
        (Pair::Waits, Conj::Gamma(g)) => Conj::Gamma(g.posterior_exponential(s.total[0], s.n)),
        (Pair::Bell, Conj::Normal(p)) => Conj::Normal(p.posterior(s.n, if s.n > 0.0 { s.mean(0) } else { 0.0 }, SIGMA * SIGMA)),
        (Pair::Die, Conj::Dir(d)) => Conj::Dir(d.posterior(&s.total)),
        _ => c.clone(),
    }
}

/// The law of θ (for the die, of the chance of face 1 alone: its marginal beta).
fn law(c: &Conj) -> AnyLaw {
    match c {
        Conj::Beta(p) => p.law().into(),
        Conj::Gamma(g) => g.law().into(),
        Conj::Normal(n) => n.law().into(),
        Conj::Dir(d) => d.marginal(0).into(),
    }
}

/// The likelihood of θ rescaled to have area 1 over θ: the posterior a prior flat in θ
/// would give. None where it has no finite area (no data, for a θ without bounds; waits
/// that add up to nothing).
fn likelihood(pair: Pair, s: &Summary) -> Option<Conj> {
    let (n, t) = (s.n, s.total[0]);
    match pair {
        Pair::Coin => Some(Conj::Beta(BetaPrior { a: t + 1.0, b: n - t + 1.0 })),
        Pair::Counts => (n > 0.0).then_some(Conj::Gamma(GammaPrior { shape: t + 1.0, rate: n })),
        Pair::Waits => (n > 0.0 && t > 0.0).then_some(Conj::Gamma(GammaPrior { shape: n + 1.0, rate: t })),
        Pair::Bell => (n > 0.0).then(|| Conj::Normal(NormalPrior { mean: t / n, variance: SIGMA * SIGMA / n })),
        Pair::Die => Some(Conj::Dir(Dirichlet::new(&[s.total[0] + 1.0, s.total[1] + 1.0, s.total[2] + 1.0]))),
    }
}

/// The posterior predictive of the next value: the likelihood averaged over the belief,
/// as the library has it. For the coin and the die, of the heads (the 1s) in the next
/// `NEXT` tosses (rolls): a beta-binomial; for a count, a negative binomial; for a wait,
/// a Lomax; for a bell's value, a bell.
fn predict(pair: Pair, c: &Conj) -> AnyLaw {
    match (pair, c) {
        (Pair::Waits, Conj::Gamma(g)) => g.predictive_exponential().into(),
        (_, Conj::Gamma(g)) => g.predictive_poisson().into(),
        (_, Conj::Beta(p)) => p.predictive(NEXT).into(),
        (_, Conj::Normal(n)) => n.predictive(SIGMA * SIGMA).into(),
        (_, Conj::Dir(d)) => {
            let t: f64 = d.alpha.iter().sum();
            BetaBinomial { n: NEXT, a: d.alpha[0], b: t - d.alpha[0] }.into()
        }
    }
}

/// "Plug in the estimate": the likelihood at the belief's pooled average, the posterior
/// mean of the mean of T (the beam's balance point). For the waits that is the mean
/// wait β/(α − 1), so the rate (α − 1)/β.
fn plug_in(pair: Pair, b: &Belief) -> AnyLaw {
    let m = b.mean;
    match pair {
        Pair::Coin => Dist::Binomial { n: NEXT, p: m[0] }.into(),
        Pair::Counts => Dist::Poisson { mean: m[0] }.into(),
        Pair::Waits => Dist::Exponential { rate: 1.0 / m[0] }.into(),
        Pair::Bell => Dist::Normal { mean: m[0], sd: SIGMA }.into(),
        Pair::Die => Dist::Binomial { n: NEXT, p: m[0] }.into(),
    }
}

/// How many times the plug-in's variance the prediction's is, from the worth ν′ = ν + n
/// of the belief alone (whatever the data): (ν′ + m)/(ν′ + 1) for m further tosses or
/// rolls, 1 + 1/ν′ for a count or a bell's value, (ν′ + 1)/(ν′ − 1) for a wait (infinite
/// for ν′ ≤ 1, where the prediction has no variance).
fn variance_ratio(pair: Pair, worth: f64) -> f64 {
    match pair {
        Pair::Coin | Pair::Die => (worth + NEXT as f64) / (worth + 1.0),
        Pair::Counts | Pair::Bell => 1.0 + 1.0 / worth,
        Pair::Waits => {
            if worth > 1.0 {
                (worth + 1.0) / (worth - 1.0)
            } else {
                f64::INFINITY
            }
        }
    }
}

/// The bell's prediction when its spread is not known either: a normal–inverse-gamma
/// prior worth the same ν (κ = ν for the mean; 2α = ν imagined degrees of freedom for
/// the variance, with an imagined sum of squares 2β = νσ², as if the ν imagined values
/// had spread σ), updated by the values; its prediction is Student's t with 2α′ degrees
/// of freedom.
fn bell_unknown_spread(prior: &Belief, values: &[f64]) -> laws::StudentT {
    let n = values.len() as f64;
    let mean = if n > 0.0 { values.iter().sum::<f64>() / n } else { 0.0 };
    let ss: f64 = values.iter().map(|x| (x - mean) * (x - mean)).sum();
    let nu = prior.worth;
    let nig = NormalInverseGamma { mean: prior.mean[0], kappa: nu, shape: 0.5 * nu, scale: 0.5 * nu * SIGMA * SIGMA };
    nig.posterior(n, mean, ss).predictive()
}

/// ln of how probable a part of a mixture made the data, up to a term that is the same
/// for every prior of the pair (it cancels in the weights): the ratio of the
/// posterior's normalising constant to the prior's.
fn ln_evidence(pair: Pair, c: &Conj, s: &Summary) -> f64 {
    let (n, t) = (s.n, s.total[0]);
    if n <= 0.0 {
        return 0.0;
    }
    let lg = st::ln_gamma;
    match (pair, c) {
        (Pair::Coin, Conj::Beta(p)) => st::ln_beta(p.a + t, p.b + n - t) - st::ln_beta(p.a, p.b),
        (Pair::Counts, Conj::Gamma(g)) => g.shape * g.rate.ln() - lg(g.shape) + lg(g.shape + t) - (g.shape + t) * (g.rate + n).ln(),
        (Pair::Waits, Conj::Gamma(g)) => g.shape * g.rate.ln() - lg(g.shape) + lg(g.shape + n) - (g.shape + n) * (g.rate + t).ln(),
        (Pair::Bell, Conj::Normal(p)) => {
            // the data's mean is a bell about m of variance v + σ²/n
            let v = p.variance + SIGMA * SIGMA / n;
            -0.5 * (t / n - p.mean).powi(2) / v - 0.5 * (std::f64::consts::TAU * v).ln()
        }
        (Pair::Die, Conj::Dir(d)) => {
            let a0: f64 = d.alpha.iter().sum();
            let mut l = lg(a0) - lg(a0 + n);
            for (a, c) in d.alpha.iter().zip(&s.total) {
                l += lg(a + c) - lg(*a);
            }
            l
        }
        _ => f64::NAN,
    }
}

/// The weights of a mixture's two parts after the data: each prior weight times how
/// probable that part made the data, rescaled to add up to 1.
fn mixture_weights(pair: Pair, weights: [f64; 2], parts: &[Belief; 2], s: &Summary) -> [f64; 2] {
    let l = [0, 1].map(|i| ln_evidence(pair, &conj(pair, &parts[i]), s) + weights[i].ln());
    let top = l[0].max(l[1]);
    if !top.is_finite() {
        return weights;
    }
    let e = l.map(|v| (v - top).exp());
    let sum = e[0] + e[1];
    [e[0] / sum, e[1] / sum]
}

/// The bell the posterior tends to with much data: centred at the maximum-likelihood
/// estimate θ̂, with variance 1/(n I(θ̂)) (for the die, of the chance of face 1). None
/// where θ̂ sits at an end of what θ can be (every toss alike, no events), where the
/// information is infinite.
fn large_sample_bell(pair: Pair, s: &Summary) -> Option<(f64, f64)> {
    let (n, t) = (s.n, s.total[0]);
    if n < 1.0 {
        return None;
    }
    let mle = match pair {
        Pair::Coin | Pair::Die | Pair::Counts | Pair::Bell => t / n,
        Pair::Waits => n / t,
    };
    let info = pair.model().fisher(mle);
    (mle.is_finite() && info.is_finite() && info > 0.0).then(|| (mle, 1.0 / (n * info).sqrt()))
}

/// The largest gap between the cumulative curves of a law and of the bell (mean, sd):
/// on 241 points over the bell's ±6 sd and the law's middle 99.98 %, refined at the
/// largest by golden sections. About 400 evaluations of the law's cumulative curve.
fn cdf_gap(law: &AnyLaw, mean: f64, sd: f64) -> f64 {
    let gap = |x: f64| (Law::cdf(law, x) - st::normal_cdf((x - mean) / sd)).abs();
    let (lo, hi) = (Law::quantile(law, 1e-4).min(mean - 6.0 * sd), Law::quantile(law, 1.0 - 1e-4).max(mean + 6.0 * sd));
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return f64::NAN;
    }
    let m = 240;
    let step = (hi - lo) / m as f64;
    let (mut best, mut at) = (0.0, lo);
    for i in 0..=m {
        let x = lo + step * i as f64;
        let g = gap(x);
        if g > best {
            (best, at) = (g, x);
        }
    }
    // golden sections between the neighbours of the best point
    let r = 0.5 * (5f64.sqrt() - 1.0);
    let (mut a, mut b) = (at - step, at + step);
    let (mut c, mut d) = (b - r * (b - a), a + r * (b - a));
    let (mut gc, mut gd) = (gap(c), gap(d));
    for _ in 0..60 {
        if gc > gd {
            b = d;
            (d, gd) = (c, gc);
            c = b - r * (b - a);
            gc = gap(c);
        } else {
            a = c;
            (c, gc) = (d, gd);
            d = a + r * (b - a);
            gd = gap(d);
        }
    }
    best.max(gc).max(gd)
}

/// The posterior of a prior flat in θ (Beta(1, 1); for counts and waits, flat in λ; flat
/// in μ; Dirichlet(1, 1, 1)): the comparison for the large-sample bell. It is the
/// likelihood rescaled.
fn flat_posterior(pair: Pair, s: &Summary) -> Option<AnyLaw> {
    likelihood(pair, s).map(|c| law(&c))
}

// ----- the runs of data -----------------------------------------------------------------------

/// The generator of value `i` of a run: each value has its own, so that a run is the same
/// however its frames fall and whatever was asked for in between.
fn value_rng(seed: u64, i: usize) -> Rng {
    Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5EED)
}

/// The data of one pair: values made from the truth (all made at once when asked for),
/// arriving one at a time.
#[derive(Clone, Debug)]
struct Run {
    seed: u64,
    truth: [f64; 3],
    values: Vec<f64>,
    /// How many have arrived, the next counted in part (it grows at a rate).
    arrived: f64,
}

impl Run {
    fn new(seed: u64, truth: [f64; 3]) -> Run {
        Run { seed, truth, values: Vec::new(), arrived: 0.0 }
    }

    /// `more` values more (up to `MOST`), to arrive after those asked for already.
    fn ask(&mut self, pair: Pair, more: usize) {
        let to = (self.values.len() + more).min(MOST);
        while self.values.len() < to {
            let i = self.values.len();
            self.values.push(pair.draw(&self.truth, &mut value_rng(self.seed, i)));
        }
    }

    /// How many have arrived whole.
    fn seen(&self) -> usize {
        (self.arrived.floor().max(0.0) as usize).min(self.values.len())
    }

    /// Still arriving.
    fn busy(&self) -> bool {
        self.arrived < self.values.len() as f64
    }

    /// `dt` seconds of the scene's time on. Says whether a value arrived.
    fn advance(&mut self, dt: f32) -> bool {
        if !self.busy() || dt.is_nan() || dt <= 0.0 {
            return false;
        }
        let was = self.seen();
        let rate = (GROWTH * self.arrived).clamp(ARRIVE, ARRIVE_MOST);
        self.arrived = (self.arrived + rate * dt as f64).min(self.values.len() as f64);
        self.seen() != was
    }

    /// What the values arrived so far say.
    fn summary(&self, pair: Pair) -> Summary {
        Summary::of(pair, &self.values[..self.seen()])
    }

    /// The same with the value arriving now counted in part (by how far it has come),
    /// so that what is drawn from it moves in every frame rather than in steps as whole
    /// values happen to fall into frames.
    fn summary_in_part(&self, pair: Pair) -> Summary {
        let mut s = self.summary(pair);
        let k = self.seen();
        let part = (self.arrived - k as f64).clamp(0.0, 1.0);
        if let (Some(&x), true) = (self.values.get(k), part > 0.0) {
            let t = pair.stat(x);
            s.n += part;
            for j in 0..3 {
                s.total[j] += part * t[j];
            }
        }
        s
    }

    /// Everything at once (the tests).
    #[cfg(test)]
    fn finish(&mut self) {
        self.arrived = self.values.len() as f64;
    }
}

// ----- the lenses and the experiments -----------------------------------------------------------

/// What the picture's right-hand side shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The five pairs as one line of the exponential family.
    Rule,
    /// The prediction for the next value, against the plug-in.
    Next,
    /// A prior with two humps, its weights moving.
    Humps,
    /// The posterior against the large-sample bell, the gap measured.
    Much,
}

impl Lens {
    const ALL: [Lens; 4] = [Lens::Rule, Lens::Next, Lens::Humps, Lens::Much];

    fn index(self) -> usize {
        Lens::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn word(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Rule, false) => "one rule",
            (Lens::Rule, true) => "rule",
            (Lens::Next, false) => "the next value",
            (Lens::Next, true) => "next",
            (Lens::Humps, false) => "two humps",
            (Lens::Humps, true) => "humps",
            (Lens::Much, false) => "much data",
            (Lens::Much, true) => "much",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    pair: Pair,
    lens: Lens,
    /// The prior: its worth and imagined average (or the two humps' worth and averages).
    worth: f64,
    mean: [f64; 3],
    humps: [f64; 2],
    truth: [f64; 3],
    seed: u64,
    count: usize,
    /// Replay the values one at a time, with the posterior of all of them in white.
    replay: bool,
}

const TRIALS: [Trial; 6] = [
    Trial {
        button: "one rule, five pairs",
        caption: r"Ten counts from a Poisson whose mean is 3 (green), and a gamma prior for the mean $\lambda$ worth 2 counts averaging 2: $\mathrm{Gamma}(4, 2)$. The ten counts total 25, so the posterior is $\mathrm{Gamma}(4 + 25, 2 + 10) = \mathrm{Gamma}(29, 12)$: the shape gains the events, the rate the number of counts, and no integral is needed. On the right, the same step for all five pairs: each prior, as a density over the likelihood's own parameter $\eta$, is in proportion to $e^{\eta\chi - \nu A(\eta)}$, and the data add their total of $T$ to $\chi$ and their number to $\nu$. Click another pair at the top: the arithmetic changes, the rule does not.",
        pair: Pair::Counts,
        lens: Lens::Rule,
        worth: 2.0,
        mean: [2.0, 0.0, 0.0],
        humps: [1.0, 5.0],
        truth: [3.0, 0.0, 0.0],
        seed: 11,
        count: 10,
        replay: false,
    },
    Trial {
        button: "how much is the prior worth?",
        caption: r"A beta prior worth 10 tosses with a share of 0.30 heads, $\mathrm{Beta}(3, 7)$, and 10 real tosses with 7 heads. On the beam under the chart the two are weights: 10 imagined tosses at 0.30 and 10 real ones at 0.70, and the posterior's mean is where they balance, $(10 \times 0.30 + 10 \times 0.70)/20 = 0.50$, half way. Drag the purple bar on the right of the chart (the prior's worth) down to 1 and the balance moves to 0.66; up to 100, to 0.34. The posterior is $\mathrm{Beta}(3 + 7, 7 + 3) = \mathrm{Beta}(10, 10)$.",
        pair: Pair::Coin,
        lens: Lens::Rule,
        worth: 10.0,
        mean: [0.3, 0.0, 0.0],
        humps: [0.2, 0.8],
        truth: [0.7, 0.0, 0.0],
        seed: 5,
        count: 10,
        replay: false,
    },
    Trial {
        button: "predicting the next value",
        caption: r"Five counts and a gamma prior worth 1 count at 3: what will the next count be? Plugging in the estimate, 3.33, gives a Poisson (orange dots). But $\lambda$ is still unsure, and averaging the Poisson over the posterior gives a negative binomial (yellow bars): the same mean, 3.33, but a variance $1 + 1/(\nu + n) = 1 + 1/6$ times as large, 3.89 against 3.33, with more probability at 0 and 1 and at every count from 6 up, less from 2 to 5. The factor depends on nothing but $\nu + n$, and the dot on the lower chart follows it down as counts come: click +100 and it is 1.01. For coin tosses the prediction is the beta-binomial, and for a bell whose spread is unknown too, Student's $t$.",
        pair: Pair::Counts,
        lens: Lens::Next,
        worth: 1.0,
        mean: [3.0, 0.0, 0.0],
        humps: [1.0, 5.0],
        truth: [3.0, 0.0, 0.0],
        seed: 23,
        count: 5,
        replay: false,
    },
    Trial {
        button: "a belief with two humps",
        caption: r"A beta prior has at most one hump: it cannot say “near 0.2 or near 0.8”. Half of $\mathrm{Beta}(4, 16)$ and half of $\mathrm{Beta}(16, 4)$ can, and it stays a mixture: each part updates as before, and each part's weight is multiplied by how probable that part made the tosses, then rescaled. The true chance is 0.7. After 10 tosses (6 heads) the part near 0.8 has 0.85 of the weight, having made them 5.8 times as probable as the other; after 40 (28 heads), 0.999.",
        pair: Pair::Coin,
        lens: Lens::Humps,
        worth: 20.0,
        mean: [0.5, 0.0, 0.0],
        humps: [0.2, 0.8],
        truth: [0.7, 0.0, 0.0],
        seed: 7,
        count: 40,
        replay: false,
    },
    Trial {
        button: "a thousand observations",
        caption: r"A strong prior in the wrong place, worth 20 tosses at 0.30, while the coin's chance is 0.7; then 1000 tosses. With much data the posterior comes close to a bell centred at the share of heads $\hat p$, with variance $1/(n I(\hat p))$, where $I(p) = 1/(p(1-p))$ is the Fisher information of one toss. The largest gap between their cumulative curves, measured on these tosses: with this prior 0.75 after 10, 0.63 after 100 and 0.22 after 1000; with a flat prior 0.084, 0.033 and 0.0079. The prior does stop mattering, but one worth 20 tosses in the wrong place still matters after 1000.",
        pair: Pair::Coin,
        lens: Lens::Much,
        worth: 20.0,
        mean: [0.3, 0.0, 0.0],
        humps: [0.2, 0.8],
        truth: [0.7, 0.0, 0.0],
        seed: 3,
        count: 1000,
        replay: false,
    },
    Trial {
        button: "one at a time, or all at once",
        caption: r"Twenty values from a bell, taken one at a time: each posterior (thin lines) is the prior for the next value. The last one lands on the white curve, which is all twenty taken at once: $N(1.004, 0.048)$. In four batches of five, or in the opposite order, it is the same again. Each step only adds to $\chi$ (the values' total) and to $\nu$ (their number), and a sum does not depend on how it is grouped or ordered.",
        pair: Pair::Bell,
        lens: Lens::Rule,
        worth: 1.0,
        mean: [0.0, 0.0, 0.0],
        humps: [-1.5, 2.5],
        truth: [1.0, 0.0, 0.0],
        seed: 9,
        count: 20,
        replay: true,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

// ----- the scene ---------------------------------------------------------------------------------

pub struct ConjugateScene {
    pair: Pair,
    lens: Lens,
    /// Each pair's prior (one hump), its two humps, and its data.
    priors: [Belief; 5],
    humps: [[Belief; 2]; 5],
    runs: [Run; 5],
    /// Replaying the values one at a time: the posterior of all of them is drawn in white,
    /// and the posteriors on the way (the fan) faintly.
    ghost: bool,
    fan: Vec<Belief>,
    gaps: Gaps,
    /// Kept while nothing they depend on changes (the key): the two humps' weights along
    /// the data, and the gap between the posterior and the bell now.
    paths: (Vec<u64>, Vec<(f64, [f64; 2])>),
    gap_cache: (Vec<u64>, Option<(f64, f64)>),
    /// The charts' tops for where the run's values lead (see `tops_goal`).
    tops_cache: (Vec<u64>, [f32; 3]),
    look: Look,
    canvas: Option<Vec2>,
    dragging: bool,
}

/// The gaps between the posterior and the large-sample bell at the counts in `CHECKS`
/// the run's values will reach, with the prior chosen and with a flat one: measured as
/// the run is made, and shown as the values arriving reach each.
#[derive(Clone, Debug, Default)]
struct Gaps {
    /// What they were measured for: the pair, the prior, the run's seed and truth.
    key: Option<(usize, [u64; 4], u64, [u64; 3])>,
    mine: Vec<Option<f64>>,
    flat: Vec<Option<f64>>,
}

impl Gaps {
    fn key_of(pair: Pair, prior: &Belief, run: &Run) -> (usize, [u64; 4], u64, [u64; 3]) {
        (pair.index(), [prior.worth.to_bits(), prior.mean[0].to_bits(), prior.mean[1].to_bits(), prior.mean[2].to_bits()], run.seed, run.truth.map(f64::to_bits))
    }

    /// Measure those due (every check the run's values will reach, not yet measured),
    /// within `budget` seconds (all of them with none). Says whether any is left to
    /// measure. (The chart shows each once the values arriving have reached it.)
    fn measure(&mut self, pair: Pair, prior: &Belief, run: &Run, budget: Option<f64>) -> bool {
        let key = Gaps::key_of(pair, prior, run);
        if self.key != Some(key) || self.mine.len() != CHECKS.len() {
            self.key = Some(key);
            self.mine = vec![None; CHECKS.len()];
            self.flat = vec![None; CHECKS.len()];
        }
        let clock = budget.map(crate::clock::Budget::new);
        let made = run.values.len();
        for (i, &n) in CHECKS.iter().enumerate() {
            if n > made || self.mine[i].is_some() {
                continue;
            }
            if clock.as_ref().is_some_and(|c| c.spent()) {
                return true;
            }
            let s = Summary::of(pair, &run.values[..n]);
            let bell = large_sample_bell(pair, &s);
            let gap = |l: Option<AnyLaw>| match (l, bell) {
                (Some(l), Some((m, sd))) => cdf_gap(&l, m, sd),
                _ => f64::NAN,
            };
            self.mine[i] = Some(gap(Some(law(&update(pair, &conj(pair, prior), &s)))));
            self.flat[i] = Some(gap(flat_posterior(pair, &s)));
        }
        false
    }

    /// The gap measured at the check for `n` data (with the prior chosen, or flat).
    fn at(&self, n: usize, flat: bool) -> Option<f64> {
        let i = CHECKS.iter().position(|&c| c == n)?;
        let v = if flat { self.flat.get(i) } else { self.mine.get(i) };
        v.copied().flatten().filter(|g| g.is_finite())
    }
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    /// The beliefs as drawn (see `Shown`), and the tops of the charts.
    view: Glide,
    tops: Glide,
    /// The tops the charts are gliding to (what their axes' ticks are chosen for).
    goal_tops: [f32; 3],
    /// The pair the view was last made for (another one is put in place at once).
    pair: Option<Pair>,
    /// The strip's histogram, and the lens's bars of the prediction and the plug-in.
    strip: Bars,
    next: [Bars; 2],
    labels: [Labels; 8],
    axes: [Axis; 8],
    moving: bool,
}

// (which chart each `Labels` and `Axis` is for)
const L_MAIN: usize = 0;
const L_BEAM: usize = 1;
const L_LENS: usize = 2;
const L_LENS2: usize = 3;
const L_TRI: usize = 5;
const A_MAIN_X: usize = 0;
const A_MAIN_Y: usize = 1;
const A_STRIP: usize = 2;
const A_LENS_X: usize = 3;
const A_LENS_Y: usize = 4;
const A_LOW_X: usize = 5;
const A_LOW_Y: usize = 6;
const A_GAUGE: usize = 7;

/// The beliefs as drawn, from the gliding view: the prior and the posterior of each of
/// the two parts (one part with weight 0 when there is one hump), the likelihood as
/// (n, the data's averages), and the parts' weights after the data.
#[derive(Clone, Copy, Debug)]
struct Shown {
    prior: [Belief; 2],
    post: [Belief; 2],
    lik: Summary,
    /// The data's average as drawn (the prior's while there are none).
    avg: [f64; 3],
    weights: [f64; 2],
    /// The large-sample bell (centre, standard deviation) and how much of it is seen:
    /// where there is none, it waits unseen on the posterior, to glide out of it.
    bell: (f64, f64),
    bell_seen: f64,
}

/// The view as numbers to glide: each belief as (ln worth, three averages), then the
/// likelihood's (n, three averages), then the weights.
fn shown_numbers(v: &Shown) -> Vec<f32> {
    let mut out = Vec::with_capacity(22);
    for b in [v.prior[0], v.post[0], v.prior[1], v.post[1]] {
        out.push(b.worth.ln() as f32);
        out.extend(b.mean.map(|m| m as f32));
    }
    // (with no data, their average is put at the prior's, where it is to glide from)
    out.push(v.lik.n as f32);
    out.extend(v.avg.map(|m| m as f32));
    out.extend(v.weights.map(|w| w as f32));
    out.extend([v.bell.0 as f32, v.bell.1.ln() as f32, v.bell_seen as f32]);
    out
}

fn shown_from(g: &Glide) -> Shown {
    let belief = |at: usize| Belief { worth: (g.get(at) as f64).exp(), mean: [g.get(at + 1) as f64, g.get(at + 2) as f64, g.get(at + 3) as f64] };
    let n = (g.get(16) as f64).max(0.0);
    let avg = [g.get(17) as f64, g.get(18) as f64, g.get(19) as f64];
    let lik = Summary { n, total: avg.map(|m| n * m) };
    let bell = (g.get(22) as f64, (g.get(23) as f64).exp());
    Shown { prior: [belief(0), belief(8)], post: [belief(4), belief(12)], lik, avg, weights: [g.get(20) as f64, g.get(21) as f64], bell, bell_seen: (g.get(24) as f64).clamp(0.0, 1.0) }
}

impl ConjugateScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> ConjugateScene {
        let mut s = ConjugateScene {
            pair: Pair::Counts,
            lens: Lens::Rule,
            priors: Pair::ALL.map(Pair::prior0),
            humps: Pair::ALL.map(Pair::humps0),
            runs: Pair::ALL.map(|p| Run::new(1 + p.index() as u64, p.truth0())),
            ghost: false,
            fan: Vec::new(),
            gaps: Gaps::default(),
            paths: (Vec::new(), Vec::new()),
            gap_cache: (Vec::new(), None),
            tops_cache: (Vec::new(), [1.0; 3]),
            look: Look::default(),
            canvas: None,
            dragging: false,
        };
        for p in Pair::ALL {
            s.runs[p.index()].ask(p, 10);
        }
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        let i = t.pair.index();
        self.pair = t.pair;
        self.lens = t.lens;
        self.priors[i] = Belief { worth: t.worth, mean: t.mean };
        let h0 = t.pair.humps0();
        self.humps[i] = [Belief::one(h0[0].worth, t.humps[0]), Belief::one(h0[1].worth, t.humps[1])];
        if t.pair == Pair::Die {
            self.humps[i] = h0;
        }
        self.runs[i] = Run::new(t.seed, t.truth);
        self.runs[i].ask(t.pair, t.count);
        self.ghost = t.replay;
        self.fan.clear();
    }

    fn run(&self) -> &Run {
        &self.runs[self.pair.index()]
    }

    fn prior(&self) -> Belief {
        self.priors[self.pair.index()]
    }

    /// Two humps on: the prior is a mixture of the two parts, half and half.
    fn two(&self) -> bool {
        self.lens == Lens::Humps
    }

    /// The prior's parts and weights as they are now (one part of weight 1, or two of
    /// half each).
    fn parts(&self) -> ([Belief; 2], [f64; 2]) {
        let i = self.pair.index();
        if self.two() {
            (self.humps[i], [0.5, 0.5])
        } else {
            ([self.priors[i], self.priors[i]], [1.0, 0.0])
        }
    }

    /// The view the picture is gliding to.
    fn shown_goal(&self) -> Shown {
        self.shown_after(&self.run().summary_in_part(self.pair))
    }

    /// The view after the run's values have all arrived: what the charts' tops are made
    /// for, so that they stay still while the values come.
    fn shown_end(&self) -> Shown {
        self.shown_after(&Summary::of(self.pair, &self.run().values))
    }

    /// The view after these data.
    fn shown_after(&self, s: &Summary) -> Shown {
        let pair = self.pair;
        let s = *s;
        let (parts, w) = self.parts();
        let weights = if self.two() { mixture_weights(pair, w, &parts, &s) } else { w };
        let avg = std::array::from_fn(|k| if s.n > 0.0 { s.total[k] / s.n } else { parts[0].mean[k] });
        let post = [parts[0].after(&s), parts[1].after(&s)];
        let (bell, bell_seen) = match large_sample_bell(pair, &s) {
            Some(b) => (b, 1.0),
            None => {
                let l = law(&conj(pair, &post[0]));
                ((Law::mean(&l).unwrap_or(0.5), Law::sd(&l).filter(|v| *v > 0.0).unwrap_or(1.0)), 0.0)
            }
        };
        Shown { prior: parts, post, lik: s, avg, weights, bell, bell_seen }
    }

    /// More data: `more` values.
    fn add(&mut self, more: usize) {
        let pair = self.pair;
        self.runs[pair.index()].ask(pair, more);
        self.ghost = false;
    }

    /// New data: another seed, as many values as before, arriving from the first.
    fn new_data(&mut self) {
        let pair = self.pair;
        let run = &mut self.runs[pair.index()];
        let count = run.values.len().max(10);
        *run = Run::new(run.seed.wrapping_add(101), run.truth);
        run.ask(pair, count);
        self.ghost = false;
        self.fan.clear();
    }

    /// Replay the data so far one at a time, the posterior of them all in white.
    fn replay(&mut self) {
        let run = &mut self.runs[self.pair.index()];
        run.arrived = 0.0;
        self.ghost = true;
        self.fan.clear();
    }

    /// A new pair: its own prior and data, as they were.
    fn choose_pair(&mut self, pair: Pair) {
        if pair != self.pair {
            self.pair = pair;
            self.ghost = false;
            self.fan.clear();
        }
    }

    /// The work of this frame: values arriving, the fan of a replay, the gaps.
    fn advance(&mut self, dt: f32) {
        let pair = self.pair;
        let arrived = self.runs[pair.index()].advance(dt);
        if self.ghost && arrived {
            let run = &self.runs[pair.index()];
            let prior = self.priors[pair.index()];
            // every posterior on the way after the last one kept (the k-th is after k values)
            for k in self.fan.len() + 1..=run.seen().min(FAN) {
                self.fan.push(prior.after(&Summary::of(pair, &run.values[..k])));
            }
        }
        if self.lens == Lens::Much {
            let prior = self.prior();
            let run = &self.runs[pair.index()];
            self.gaps.measure(pair, &prior, run, Some(0.003));
        }
    }

    /// Is anything arriving or being measured?
    fn working(&self) -> bool {
        self.run().busy() || (self.lens == Lens::Much && self.gaps_due())
    }

    fn gaps_due(&self) -> bool {
        let made = self.run().values.len();
        let fresh = self.gaps.key == Some(Gaps::key_of(self.pair, &self.prior(), self.run()));
        !fresh || CHECKS.iter().enumerate().any(|(i, &n)| n <= made && self.gaps.mine.get(i).is_some_and(|g| g.is_none()))
    }
}

// ----- the layout ----------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the main chart: the window is too small for the rest.
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    /// The buttons: the pairs, the data, the lenses.
    pairs: [Rect; 5],
    data: [Rect; 4],
    tabs: [Rect; 4],
    /// The arithmetic over the chart: its top-left corner and width.
    head: Vec2,
    head_width: f32,
    /// The main chart, the gauge of worth beside it, the strip under it (with the beam
    /// above the strip's histogram), and the lens.
    chart: Rect,
    gauge: Rect,
    strip: Rect,
    beam_y: f32,
    /// How far above the beam its words may go.
    beam_above: f32,
    lens: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let two = view.x >= 760.0;
        let narrow = view.x < 1000.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 22.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 14.0 };
        let compact = view.y - top < if two { 520.0 } else { 600.0 } || view.x < 300.0;
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(-10.0, -10.0, -9.0, -9.0);
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            pairs: [none; 5],
            data: [none; 4],
            tabs: [none; 4],
            head: Vec2::new(side, top),
            head_width: (view.x - 2.0 * side).max(40.0),
            chart: none,
            gauge: none,
            strip: none,
            beam_y: 0.0,
            beam_above: 42.0,
            lens: none,
        };
        if compact {
            lay.narrow = true;
            (lay.big, lay.text, lay.small) = (13.0, 11.5, 10.5);
            lay.chart = r(side + 34.0, top + 52.0, view.x - side - 8.0, view.y - 34.0);
            return lay;
        }
        let row = |k: usize, x0: f32, x1: f32, y: f32, h: f32, gap: f32| plot::even_row(k, x0, x1, y, h, gap);
        let five = |v: Vec<Rect>| -> [Rect; 5] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        let four = |v: Vec<Rect>| -> [Rect; 4] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        if two {
            let split = side + (view.x - 2.0 * side) * 0.6;
            let (lx0, lx1, rx0, rx1) = (side, split - 12.0, split + 26.0, view.x - side);
            let h = if narrow { 24.0 } else { 26.0 };
            lay.pairs = five(row(5, lx0, lx1, top, h, 6.0));
            lay.tabs = four(row(4, rx0, rx1, top, h, 6.0));
            lay.head = Vec2::new(lx0, top + h + 14.0);
            lay.head_width = lx1 - lx0;
            let chart_top = lay.head.y + big + small + 26.0 + 44.0;
            // the strip's block at the foot: the beam's band (its words above and below
            // it), the histogram, its axis
            let strip_bottom = view.y - 38.0;
            let strip_top = strip_bottom - (view.y * 0.1).clamp(60.0, 110.0);
            lay.beam_y = strip_top - 44.0;
            lay.beam_above = 64.0;
            let chart_bottom = lay.beam_y - lay.beam_above - 36.0;
            lay.chart = r(lx0 + 40.0, chart_top, lx1 - 76.0, chart_bottom);
            lay.gauge = r(lx1 - 40.0, chart_top, lx1 - 14.0, chart_bottom);
            let buttons_w = if narrow { 64.0 } else { 80.0 };
            lay.strip = r(lx0 + 40.0, strip_top, lx1 - buttons_w - 24.0, strip_bottom);
            // the data's buttons beside the strip, one above another
            let bx0 = lx1 - buttons_w;
            let y0 = lay.beam_y - 20.0;
            let bh = ((strip_bottom + 20.0 - y0) / 4.0 - 6.0).clamp(20.0, 28.0);
            lay.data = std::array::from_fn(|i| r(bx0, y0 + i as f32 * (bh + 6.0), lx1, y0 + i as f32 * (bh + 6.0) + bh));
            lay.lens = r(rx0, top + h + 14.0, rx1, view.y - 10.0);
        } else {
            let (x0, x1) = (side, view.x - side);
            let h = 22.0;
            lay.pairs = five(row(5, x0, x1, top, h, 4.0));
            lay.data = four(row(4, x0, x1, top + h + 5.0, h, 4.0));
            lay.tabs = four(row(4, x0, x1, top + 2.0 * (h + 5.0), h, 4.0));
            lay.head = Vec2::new(x0, top + 3.0 * (h + 5.0) + 6.0);
            lay.head_width = x1 - x0;
            let chart_top = lay.head.y + text + 12.0 + 40.0;
            let chart_h = (view.y * 0.2).clamp(110.0, 240.0);
            lay.chart = r(x0 + 34.0, chart_top, x1 - 60.0, chart_top + chart_h);
            lay.gauge = r(x1 - 32.0, chart_top, x1 - 4.0, chart_top + chart_h);
            lay.beam_y = lay.chart.1.y + 72.0;
            lay.strip = r(x0 + 34.0, lay.beam_y + 36.0, x1 - 60.0, lay.beam_y + 36.0 + 40.0);
            lay.lens = r(x0, lay.strip.1.y + 32.0, x1, view.y - 6.0);
        }
        lay
    }
}

// ----- colours and kinds of line -------------------------------------------------------------

/// The parts of a mixture: the first, and the second (the course's "other").
const PART: [Color; 2] = [pal::BLUE, OTHER];
/// The posterior of all the data while they are replayed.
const ALL_AT_ONCE: Color = pal::WHITE;

/// The lines whose number changes or which come and go, each kind on its own: the
/// main chart's curves, its extra curves, the replay's fan, the labels' leaders, the
/// beam, the gauge, the lens's curves, its second chart's, and the triangle's level
/// lines (prior, likelihood, posterior).
const MAIN: u8 = OWN;
const EXTRA: u8 = OWN + 1;
const FANS: u8 = OWN + 2;
const LEADERS: u8 = OWN + 3;
const BEAM: u8 = OWN + 4;
const GAUGE: u8 = OWN + 5;
const LENS: u8 = OWN + 6;
const LOW: u8 = OWN + 7;
const LEVELS: u8 = OWN + 9;
/// The kinds of dot: the beam's weights, the triangle's marks (their dark rings, and
/// themselves on top), the lens's dots, the gaps measured (with the prior chosen, and
/// flat; the plug-in's probabilities).
const D_BEAM: u8 = 0;
const D_TRI: u8 = 1;
const D_TRI_TOP: u8 = 5;
const D_LENS: u8 = 2;
const D_GAPS: u8 = 3;
const D_FLAT: u8 = 4;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, MAIN, EXTRA, FANS, LEADERS, BEAM, GAUGE, LENS, LOW, LOW + 1, LEVELS, LEVELS + 1, LEVELS + 2],
        &[MARKS, LENS],
        &[D_BEAM, D_TRI, D_TRI_TOP, D_LENS, D_GAPS, D_FLAT],
    );
}

/// A share as a percentage, for a sentence.
fn num_p(v: f64) -> String {
    num_short(v, 3)
}

impl Scene for ConjugateScene {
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
        Some("buttons over the picture: click    the prior: drag its purple dot along the beam, and its bar of worth up or down")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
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
        self.advance(f.dt);
        let snap = self.canvas != Some(lay.view) || self.look.pair != Some(self.pair);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        self.draw_head(f, &lay);
        if self.pair == Pair::Die {
            self.draw_triangle(f, &lay);
        } else {
            self.draw_main(f, &lay);
        }
        if !lay.compact {
            self.draw_gauge(f, &lay);
            self.draw_strip(f, &lay);
            match self.lens {
                Lens::Rule => self.draw_rule(f, &lay),
                Lens::Next => self.draw_next(f, &lay),
                Lens::Humps => self.draw_humps(f, &lay),
                Lens::Much => self.draw_much(f, &lay),
            }
        }
    }
}

// ----- words for the numbers ----------------------------------------------------------------------

/// A parameter written short: up to four figures, no trailing zeros.
fn par(v: f64) -> String {
    num_short(v, 4)
}

/// A conjugate law as it is written, its parameters the library's: `Beta(a, b)`,
/// `Gamma(α, β)` (shape, rate), `N(m, v)` (mean, variance), `Dir(α₁, α₂, α₃)`.
fn law_name(c: &Conj) -> String {
    match c {
        Conj::Beta(p) => format!(r"\mathrm{{Beta}}({}, {})", par(p.a), par(p.b)),
        Conj::Gamma(g) => format!(r"\mathrm{{Gamma}}({}, {})", par(g.shape), par(g.rate)),
        Conj::Normal(n) => format!(r"N({}, {})", par(n.mean), num_short(n.variance, 2)),
        Conj::Dir(d) => format!(r"\mathrm{{Dir}}({}, {}, {})", par(d.alpha[0]), par(d.alpha[1]), par(d.alpha[2])),
    }
}

/// The data in words: "7 heads, 3 tails", "10 counts totalling 33", ...
fn data_words(pair: Pair, s: &Summary) -> String {
    let n = s.n.round() as u64;
    if n == 0 {
        return "no data yet".to_string();
    }
    let t = s.total[0];
    match pair {
        Pair::Coin => format!("{} heads, {} tails", num_count(t.round() as u64), num_count(n - (t.round() as u64).min(n))),
        Pair::Counts => format!("{} {} totalling {}", num_count(n), if n == 1 { "count" } else { "counts" }, num_count(t.round() as u64)),
        Pair::Waits => format!("{} {} totalling {}", num_count(n), if n == 1 { "wait" } else { "waits" }, num_sig(t, 3)),
        Pair::Bell => format!("{} {} averaging {}", num_count(n), if n == 1 { "value" } else { "values" }, num(t / n as f64, 2)),
        Pair::Die => format!("rolls of 1, 2, 3: {}, {}, {}", num_count(s.total[0].round() as u64), num_count(s.total[1].round() as u64), num_count(s.total[2].round() as u64)),
    }
}

/// What the parameter θ is called on the main chart's axis.
fn theta_name(pair: Pair) -> &'static str {
    match pair {
        Pair::Coin => r"$p$, the chance of heads",
        Pair::Counts => r"$\lambda$, the mean count",
        Pair::Waits => r"$\lambda$, the rate (one over the mean wait)",
        Pair::Bell => r"$\mu$, the bell's mean",
        Pair::Die => "",
    }
}

/// What the data are called on the strip's axis.
fn data_name(pair: Pair) -> &'static str {
    match pair {
        Pair::Coin => "each toss: 0 tails, 1 heads; on the beam, shares of heads",
        Pair::Counts => "the counts, and on the beam their mean",
        Pair::Waits => "the waits, and on the beam their mean",
        Pair::Bell => "the values, and on the beam their mean",
        Pair::Die => "face",
    }
}

// ----- the panel -------------------------------------------------------------------------------------

impl ConjugateScene {
    fn panel(&mut self, ui: &mut egui::Ui) {
        ui::note(
            ui,
            r"Bayes' rule turns a prior belief about a parameter $\theta$ into a posterior one: multiply by the likelihood of the data and rescale to area 1, which in general takes an integral.",
        );
        ui::equation(ui, r"\text{posterior}(\theta) \propto \text{prior}(\theta) \times \text{likelihood}(\theta)");
        ui::note(
            ui,
            r"For the five pairs here the product has the same form as the prior, and updating is adding a few numbers. The prior then acts as earlier observations, so many with such an average, and the data are pooled with them.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The pair");
        let mut pair = self.pair.index();
        let names: Vec<&str> = Pair::ALL.iter().map(|p| p.word(false)).collect();
        if ui::choice(ui, &names, &mut pair) {
            self.choose_pair(Pair::ALL[pair]);
        }
        ui::note(ui, self.pair_note());

        ui::section(ui, "The data");
        let i = self.pair.index();
        match self.pair {
            Pair::Die => {
                let dice = [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [0.5, 0.3, 0.2], [0.7, 0.2, 0.1]];
                let mut which = dice.iter().position(|d| d.iter().zip(&self.runs[i].truth).all(|(a, b)| (a - b).abs() < 1e-9)).unwrap_or(usize::MAX);
                if ui::choice(ui, &["fair", r"$0.5, 0.3, 0.2$", r"$0.7, 0.2, 0.1$"], &mut which) {
                    if let Some(d) = dice.get(which) {
                        self.runs[i].truth = *d;
                    }
                }
                ui::note(ui, "The die's true chances (green), which decide what comes next; the observer never sees them.");
            }
            pair => {
                let (label, range) = match pair {
                    Pair::Coin => (r"true chance $p$", 0.02..=0.98),
                    Pair::Counts => (r"true mean $\lambda$", 0.2..=7.0),
                    Pair::Waits => (r"true rate $\lambda$", 0.15..=1.8),
                    _ => (r"true mean $\mu$", -2.5..=3.5),
                };
                let mut t = self.runs[i].truth[0] as f32;
                if ui::slider(ui, label, &mut t, range) {
                    self.runs[i].truth[0] = t as f64;
                }
                ui::note(ui, "The truth (green) decides what comes next; the observer never sees it.");
            }
        }
        if let Some(k) = ui::buttons(ui, &["+1", "+10", "+100", "new data", "one at a time again"]) {
            match k {
                0 => self.add(1),
                1 => self.add(10),
                2 => self.add(100),
                3 => self.new_data(),
                _ => self.replay(),
            }
        }
        ui::note(ui, "Values arrive one at a time, faster as they come (10 to 100 take as long as 100 to 1000). “One at a time again” replays them, with the posterior of them all in white.");

        ui::section(ui, "The prior");
        if self.two() {
            ui::note(ui, "Two humps: half of each part. Drag their purple dots on the beam, or:");
            let range = self.pair.mean_range();
            if self.pair != Pair::Die {
                for (k, name) in ["first part's average", "second part's average"].iter().enumerate() {
                    let mut m = self.humps[i][k].mean[0] as f32;
                    if ui::slider(ui, name, &mut m, range[0] as f32..=range[1] as f32) {
                        self.humps[i][k].mean[0] = m as f64;
                    }
                }
            }
            let mut w = self.humps[i][0].worth as f32;
            if ui::slider_log(ui, r"each part's worth $\nu$", &mut w, WORTH[0] as f32..=WORTH[1] as f32) {
                for k in 0..2 {
                    self.humps[i][k].worth = w as f64;
                }
            }
        } else {
            let mut w = self.priors[i].worth as f32;
            if ui::slider_log(ui, r"worth in observations $\nu$", &mut w, WORTH[0] as f32..=WORTH[1] as f32) {
                self.priors[i].worth = w as f64;
            }
            if self.pair == Pair::Die {
                ui::note(ui, "Its imagined shares: drag the purple dot in the triangle.");
            } else {
                let range = self.pair.mean_range();
                let mut m = self.priors[i].mean[0] as f32;
                if ui::slider(ui, r"imagined average $m$", &mut m, range[0] as f32..=range[1] as f32) {
                    self.priors[i].mean[0] = m as f64;
                }
            }
            ui::note(ui, r"As if $\nu$ observations averaging $m$ had been seen; on the picture, the purple bar beside the chart and the purple dot on the beam.");
        }
        ui::note(
            ui,
            "A conjugate prior is chosen because its arithmetic is easy. Whether it says what is believed is another question: a prior of any other form can be used, at the price of the integral, done numerically (by MCMC, for instance).",
        );

        ui::section(ui, "The lens");
        let mut lens = self.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word(false)).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.lens = Lens::ALL[lens];
        }
        ui::note(
            ui,
            match self.lens {
                Lens::Rule => "The five pairs as one line of the exponential family, and the step the data make here.",
                Lens::Next => r"The prediction for the next value against plugging in the estimate, and how much wider it is. For a bell's mean the fainter yellow curve is the prediction if $\sigma$ were unknown too, under a normal–inverse-gamma prior worth the same $\nu$, as if its $\nu$ imagined values had spread 1: Student's $t$ with $\nu + n$ degrees of freedom.",
                Lens::Humps => "The prior becomes a mixture of two humps (set under “The prior”), and the chart shows their weights as the data come.",
                Lens::Much => "The posterior beside the bell it tends to with much data, and the gap between them as the data grow.",
            },
        );

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (ASSUMED, "purple: the prior, the belief before the data; on the beam, its imagined observations; beside the chart, its worth"),
                (DATA, "cyan: the data, and the likelihood of them rescaled to area 1 (only its shape matters); on the beam, their average and number"),
                (ESTIMATE, "yellow: the posterior, the belief after; on the beam, the balance point; in the lens, the prediction"),
                (TRUTH, "green: the true value, which decides what the data will be"),
                (OTHER, "orange: the prediction with the estimate plugged in; the large-sample bell; the second of two humps"),
                (PART[0], "blue: the first of two humps"),
                (ALL_AT_ONCE, "white: while values are replayed, the posterior of them all; in the gaps' chart, a flat prior"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Conjugate prior:", "a family of priors that the data of a given likelihood keep within it: prior and posterior have the same form, with different numbers.");
        ui::term(ui, "Likelihood:", r"for each value of $\theta$, how probable the data are if it were the true one. Not a distribution over $\theta$.");
        ui::term(ui, r"Statistic $T(x)$:", r"what of an observation the likelihood depends on: the value itself here, or for the die which face came up.");
        ui::term(ui, r"Natural parameter $\eta$:", r"the parameter in which the likelihood of one observation is $h(x)\,e^{\eta T(x) - A(\eta)}$: the log-odds for a coin, $\ln\lambda$ for counts.");
        ui::term(ui, r"$A(\eta)$:", r"the logarithm of what makes the likelihood add up to 1 over $x$.");
        ui::term(ui, r"Worth $\nu$:", r"how many observations the prior counts as. Its other number, $\chi$, is their total of $T$.");
        ui::term(ui, "Pooled average:", r"the average of the imagined and the real observations together, $(\nu m + \sum T)/(\nu + n)$: the mean of $T$ that the posterior expects.");
        ui::term(ui, "Posterior predictive:", "the probability of the next value, averaged over everything the posterior still allows.");
        ui::term(ui, "Plug-in:", "the probability of the next value at one estimate of the parameter, as if it were known.");
        ui::term(ui, "Mixture:", "a draw in two steps: first which part, by the weights, then a draw from that part. Its density is the weighted sum of theirs.");
        ui::term(ui, "Fisher information:", r"$I(\theta)$, how much one observation says about $\theta$ on average; $n$ of them say $n$ times as much.");
        ui::term(ui, "Largest gap:", "the largest difference between two cumulative curves: the most two laws disagree on the probability below any point.");

        ui::section(ui, "Numbers");
        self.readouts(ui);
        ui::see_also(
            ui,
            &[
                ("bayes", "Bayes' rule on a coin and a bell, step by step"),
                ("expfamily", r"the exponential family: $\eta$, $T$ and $A$"),
                ("sufficient", r"why the data enter only through their total of $T$"),
                ("mcmc", "sampling a density known only up to a constant, such as the posterior of a prior that is not conjugate"),
                ("beta", "the beta, the coin's prior"),
                ("gamma", "the gamma, the prior of a rate"),
            ],
        );
    }

    /// What the pair is, in the library's parametrisation.
    fn pair_note(&self) -> &'static str {
        match self.pair {
            Pair::Coin => r"Tosses $x = 1$ (heads) or 0, each heads with chance $p$. The prior $\mathrm{Beta}(a, b)$ has density in proportion to $p^{a-1}(1-p)^{b-1}$ and mean $a/(a+b)$: worth $\nu = a + b$ tosses, $a$ of them heads.",
            Pair::Counts => r"Counts from a Poisson of mean $\lambda$. The prior $\mathrm{Gamma}(\alpha, \beta)$, shape $\alpha$ and rate $\beta$, has density in proportion to $\lambda^{\alpha-1}e^{-\beta\lambda}$ and mean $\alpha/\beta$: worth $\nu = \beta$ counts totalling $\alpha$.",
            Pair::Waits => r"Waits from an exponential of rate $\lambda$, mean wait $1/\lambda$. The prior $\mathrm{Gamma}(\alpha, \beta)$ on the rate, shape $\alpha$ and rate $\beta$, gives the mean wait the mean $\beta/(\alpha - 1)$: worth $\nu = \alpha - 1$ waits totalling $\beta$. (Read as $\alpha$ waits, as some books do, the pooled mean wait is one over the posterior's mean rate instead.)",
            Pair::Bell => r"Values from a bell of mean $\mu$ and known spread $\sigma = 1$. The prior $N(m, v)$ has mean $m$ and variance $v$: worth $\nu = \sigma^2/v$ values averaging $m$ (its precision $1/v$ over one value's, $1/\sigma^2$).",
            Pair::Die => r"Rolls of a die with three faces, chances $p_1, p_2, p_3$: a point of the triangle. The prior $\mathrm{Dir}(\alpha_1, \alpha_2, \alpha_3)$ has density in proportion to $p_1^{\alpha_1-1}p_2^{\alpha_2-1}p_3^{\alpha_3-1}$: worth $\nu = \alpha_1 + \alpha_2 + \alpha_3$ rolls, $\alpha_i$ of them face $i$.",
        }
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let pair = self.pair;
        let s = self.run().summary(pair);
        ui::readout(ui, "observations so far", num_count(s.n as u64));
        let (parts, w) = self.parts();
        if self.two() {
            let after = mixture_weights(pair, w, &parts, &s);
            for k in 0..2 {
                let c = conj(pair, &parts[k]);
                ui::readout_colored(ui, &format!("part {}: prior", k + 1), format!("${}$", law_name(&c)), PART[k]);
                ui::readout_colored(ui, &format!("part {}: weight now", k + 1), num_sig(after[k], 3), PART[k]);
            }
        } else {
            let prior = conj(pair, &parts[0]);
            let post = update(pair, &prior, &s);
            ui::readout_colored(ui, "prior", format!("${}$", law_name(&prior)), ASSUMED);
            ui::readout_colored(ui, "posterior", format!("${}$", law_name(&post)), ESTIMATE);
            let b = parts[0].after(&s);
            let k = if pair == Pair::Die { 3 } else { 1 };
            let pooled: Vec<String> = (0..k).map(|j| num(b.mean[j], 3)).collect();
            ui::readout_colored(ui, "pooled average", pooled.join(", "), ESTIMATE);
            ui::readout(ui, r"worth $\nu + n$", num_short(b.worth, 4));
            let ratio = variance_ratio(pair, b.worth);
            ui::readout(ui, "prediction's variance over the plug-in's", if ratio.is_finite() { num(ratio, 3) } else { r"infinite ($\nu + n \le 1$)".to_string() });
        }
    }
}

// ----- the buttons, and what is drawn following what it shows ---------------------------------------

impl ConjugateScene {
    /// The buttons over the picture: the pairs, the data's, the lenses.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        for (k, pair) in Pair::ALL.into_iter().enumerate() {
            if plot::button(f, lay.pairs[k], pair.word(lay.narrow), size, self.pair == pair) {
                self.choose_pair(pair);
            }
        }
        let words = if lay.narrow { ["+1", "+10", "+100", "new"] } else { ["+1", "+10", "+100", "new data"] };
        for (k, word) in words.into_iter().enumerate() {
            if plot::button(f, lay.data[k], word, size, false) {
                match k {
                    0 => self.add(1),
                    1 => self.add(10),
                    2 => self.add(100),
                    _ => self.new_data(),
                }
            }
        }
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], lens.word(lay.narrow), size, self.lens == lens) {
                self.lens = lens;
            }
        }
    }

    /// The tops of the charts for a view: the main chart's (the tallest of its three
    /// curves), the prediction's, and the strip's tallest bar (in counts).
    fn tops_goal(&self, v: &Shown) -> [f32; 3] {
        let pair = self.pair;
        let main = if pair == Pair::Die {
            1.0
        } else {
            let [a, b] = pair.theta_range();
            let laws_prior = v.prior.map(|p| law(&conj(pair, &p)));
            let laws_post = v.post.map(|p| law(&conj(pair, &p)));
            let lik = likelihood(pair, &v.lik).map(|c| law(&c));
            let prior_w = if self.two() { [0.5, 0.5] } else { [1.0, 0.0] };
            let mut top: f64 = 0.0;
            for i in 1..200 {
                let x = a + (b - a) * i as f64 / 200.0;
                let prior = prior_w[0] * laws_prior[0].density(x) + prior_w[1] * laws_prior[1].density(x);
                let post = v.weights[0] * laws_post[0].density(x) + v.weights[1] * laws_post[1].density(x);
                let l = lik.map_or(0.0, |l| l.density(x));
                for d in [prior, post, l] {
                    if d.is_finite() {
                        top = top.max(d);
                    }
                }
            }
            (1.15 * top).max(0.05)
        };
        let next = {
            let post = conj(pair, &v.post[0]);
            let pred = predict(pair, &post);
            let plug = plug_in(pair, &v.post[0]);
            let [a, b] = self.next_range();
            let mut top: f64 = 0.0;
            for i in 0..=160 {
                let x = if pair.discrete_next() { (a + 0.5 + i as f64).min(b) } else { a + (b - a) * i as f64 / 160.0 };
                for d in [pred.density(x), plug.density(x)] {
                    if d.is_finite() {
                        top = top.max(d);
                    }
                }
            }
            (1.15 * top).max(0.02)
        };
        let strip = self.strip_counts().iter().copied().max().unwrap_or(0).max(1);
        [main as f32, next as f32, strip as f32]
    }

    /// The charts' tops for where the run's values lead, kept while nothing they depend
    /// on changes (they are a thousand densities' work).
    fn tops_at_end(&mut self) -> [f32; 3] {
        let i = self.pair.index();
        let run = &self.runs[i];
        let mut key: Vec<u64> = vec![i as u64, self.lens.index() as u64, run.seed, run.values.len() as u64];
        key.extend(run.truth.map(f64::to_bits));
        for b in [self.priors[i], self.humps[i][0], self.humps[i][1]] {
            key.push(b.worth.to_bits());
            key.extend(b.mean.map(f64::to_bits));
        }
        if self.tops_cache.0 != key {
            let tops = self.tops_goal(&self.shown_end());
            self.tops_cache = (key, tops);
        }
        self.tops_cache.1
    }

    /// Bring what is drawn towards what it shows (at once for a new window or pair).
    fn follow(&mut self, dt: f32, snap: bool) {
        let goal = self.shown_goal();
        let numbers = shown_numbers(&goal);
        let tops = self.tops_at_end();
        let counts = self.strip_counts();
        let most = counts.iter().copied().max().unwrap_or(0).max(1) as f64;
        let heights: Vec<f64> = counts.iter().map(|&c| c as f64 / most).collect();
        let (pred, plug) = self.next_bars(&goal);
        let look = &mut self.look;
        look.goal_tops = tops;
        if snap {
            look.view.snap(&numbers);
            look.tops.snap(&tops);
            look.strip.snap(0, &heights);
            look.next[0].snap(0, &pred);
            look.next[1].snap(0, &plug);
            look.pair = Some(self.pair);
            look.moving = false;
            return;
        }
        let mut moving = look.view.follow(&numbers, dt, false);
        moving |= look.tops.follow(&tops, dt, false);
        moving |= look.strip.follow(0, &heights, dt);
        moving |= look.next[0].follow(0, &pred, dt);
        moving |= look.next[1].follow(0, &plug, dt);
        look.moving = moving;
    }

    /// The counts in the strip's bins (see `strip_bins`).
    fn strip_counts(&self) -> Vec<u64> {
        let pair = self.pair;
        let (lo, width, k) = strip_bins(pair);
        let mut counts = vec![0u64; k];
        let run = self.run();
        for &x in &run.values[..run.seen()] {
            let b = ((x - lo) / width).floor();
            if b >= 0.0 && (b as usize) < k {
                counts[b as usize] += 1;
            }
        }
        counts
    }

    /// The range of the next value on the lens's chart.
    fn next_range(&self) -> [f64; 2] {
        match self.pair {
            Pair::Coin | Pair::Die => [-0.5, NEXT as f64 + 0.5],
            Pair::Counts => [-0.5, 15.5],
            Pair::Waits => [0.0, 20.0],
            Pair::Bell => [-3.0, 5.0],
        }
    }

    /// The bars of the prediction and of the plug-in, for a count (none for a value that
    /// is measured).
    fn next_bars(&self, v: &Shown) -> (Vec<f64>, Vec<f64>) {
        let pair = self.pair;
        if !pair.discrete_next() {
            return (Vec::new(), Vec::new());
        }
        let post = conj(pair, &v.post[0]);
        let pred = predict(pair, &post);
        let plug = plug_in(pair, &v.post[0]);
        let [_, b] = self.next_range();
        let k = (b - 0.5).round() as usize + 1;
        ((0..k).map(|i| pred.density(i as f64)).collect(), (0..k).map(|i| plug.density(i as f64)).collect())
    }
}

impl Pair {
    /// θ kept a hair inside the ends of what it can be (where a density may jump as a
    /// shape crosses 1).
    fn inside(self, x: f64) -> f64 {
        match self {
            Pair::Coin | Pair::Die => x.clamp(1e-4, 1.0 - 1e-4),
            Pair::Counts | Pair::Waits => {
                if x < 0.0 {
                    x
                } else {
                    x.max(1e-4)
                }
            }
            Pair::Bell => x,
        }
    }

    /// What one observation is called, more than one of them.
    fn noun(self) -> &'static str {
        match self {
            Pair::Coin => "tosses",
            Pair::Counts => "counts",
            Pair::Waits => "waits",
            Pair::Bell => "values",
            Pair::Die => "rolls",
        }
    }

    /// Whether the next value is a count (bars) rather than measured (a curve).
    fn discrete_next(self) -> bool {
        matches!(self, Pair::Coin | Pair::Counts | Pair::Die)
    }
}

/// The strip's bins: from `lo`, each `width` wide, so many. The coin's two are its tails
/// and its heads, the die's its three faces, the counts' each whole number.
fn strip_bins(pair: Pair) -> (f64, f64, usize) {
    match pair {
        Pair::Coin => (-0.5, 1.0, 2),
        Pair::Counts => (-0.5, 1.0, 9),
        Pair::Waits => (0.0, 0.5, 20),
        Pair::Bell => (-3.0, 0.25, 28),
        Pair::Die => (-0.5, 1.0, 3),
    }
}

// ----- the arithmetic over the chart -----------------------------------------------------------------

/// A weight for a formula: three figures, a power of ten when tiny.
fn wn(w: f64) -> String {
    if w > 0.0 && w < 1e-3 {
        num_sig(w, 1)
    } else {
        num(w, 3)
    }
}

impl ConjugateScene {
    /// The update written out: the first line the arithmetic, the second what it means.
    fn head_lines(&self) -> (String, String) {
        let pair = self.pair;
        let run = self.run();
        let s = run.summary(pair);
        let data = data_words(pair, &s);
        if self.two() {
            let (parts, w) = self.parts();
            let after = mixture_weights(pair, w, &parts, &s);
            let c = parts.map(|p| conj(pair, &p));
            let post = [update(pair, &c[0], &s), update(pair, &c[1], &s)];
            let line1 = format!(r"prior $\tfrac12 {} + \tfrac12 {}$; {}", law_name(&c[0]), law_name(&c[1]), data);
            let line2 = format!(r"posterior ${}\,{} + {}\,{}$: each part updated, its weight by how probable it made the data", wn(after[0]), law_name(&post[0]), wn(after[1]), law_name(&post[1]));
            return (line1, line2);
        }
        let prior = conj(pair, &self.prior());
        let post = update(pair, &prior, &s);
        let b = self.prior().after(&s);
        let line1 = if s.n > 0.0 { format!(r"${}$ + {} $= {}$", law_name(&prior), data, law_name(&post)) } else { format!(r"prior ${}$; no data yet", law_name(&prior)) };
        let t = s.total[0];
        let mut line2 = match (pair, &prior, &post) {
            (Pair::Coin, _, Conj::Beta(q)) => format!(r"the heads join $a$, the tails join $b$; the posterior's mean $a/(a + b) = {}$", num(q.a / (q.a + q.b), 3)),
            (Pair::Counts, _, Conj::Gamma(q)) => format!(r"the shape gains the events ({}), the rate the number of counts ({}); the mean $\alpha/\beta = {}$", num_count(t.round() as u64), num_count(s.n as u64), num(q.shape / q.rate, 3)),
            (Pair::Waits, _, Conj::Gamma(q)) => format!(r"the shape gains the number of waits ({}), the rate the total time ({}); the mean wait $\beta/(\alpha - 1) = {}$", num_count(s.n as u64), num_sig(t, 3), num(q.rate / (q.shape - 1.0), 3)),
            (Pair::Bell, Conj::Normal(p0), Conj::Normal(q)) => format!(
                r"precisions add, $1/v = {} + {} = {}$, and the mean is the precision-weighted average {}",
                num_short(1.0 / p0.variance, 3),
                num_short(s.n / (SIGMA * SIGMA), 4),
                num_short(1.0 / q.variance, 4),
                num(q.mean, 3)
            ),
            (Pair::Die, _, Conj::Dir(_)) => format!(r"each face's count joins its $\alpha$; the means $\alpha_i/\sum\alpha$: {}, {}, {}", num(b.mean[0], 3), num(b.mean[1], 3), num(b.mean[2], 3)),
            _ => String::new(),
        };
        if self.ghost {
            let all = run.values.len();
            line2 = format!("one at a time: {} of {} so far; the white curve is all {} at once", num_count(run.seen()), num_count(all), num_count(all));
        }
        (line1, line2)
    }

    fn draw_head(&mut self, f: &mut Frame, lay: &Layout) {
        let (l1, l2) = self.head_lines();
        let size = if lay.compact { lay.small } else { lay.big };
        let h = wrapped_px(f, lay.head, lay.head_width, &l1, size, pal::TEXT);
        if lay.compact {
            return;
        }
        // the second line where there is room for it above the chart's title
        let room = lay.chart.0.y - 44.0 - lay.head.y - h - 4.0;
        if wrapped_px_height(f, lay.head_width, &l2, lay.small) <= room {
            wrapped_px(f, lay.head + Vec2::new(0.0, h + 4.0), lay.head_width, &l2, lay.small, pal::DIM);
        }
    }
}

// ----- the main chart: prior, likelihood and posterior ------------------------------------------------

impl ConjugateScene {
    fn draw_main(&mut self, f: &mut Frame, lay: &Layout) {
        let pair = self.pair;
        let v = shown_from(&self.look.view);
        let top = (self.look.tops.get(0) as f64).max(1e-6);
        let p = Plot::new(lay.chart, pair.theta_range(), [0.0, top]);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 34.0, 46.0, 10.0);
        // (in a window too small for more, the arithmetic over the chart says what it is)
        if !lay.compact {
            let title = if lay.narrow { "belief before (purple) and after (yellow) the data" } else { r"what is believed about the parameter: before the data (purple), and after (yellow)" };
            p.title(f, title, lay.text);
        }
        let two = self.two();
        let prior_w = if two { [0.5, 0.5] } else { [1.0, 0.0] };
        let prior = v.prior.map(|b| law(&conj(pair, &b)));
        let post = v.post.map(|b| law(&conj(pair, &b)));
        let lik = likelihood(pair, &v.lik).map(|c| law(&c));
        // (each density is taken a hair inside the ends of what θ can be: exactly at an
        // end it jumps as a shape crosses 1, from finite to 0)
        let inner = |x: f64| pair.inside(x);
        // (a part of weight 0, the second while there is one hump, is not evaluated)
        let mix = |w: [f64; 2], laws: &[AnyLaw; 2], x: f64| (0..2).filter(|&k| w[k] > 0.0).map(|k| w[k] * laws[k].density(inner(x))).sum::<f64>();
        let prior_pdf = |x: f64| mix(prior_w, &prior, x);
        let post_pdf = |x: f64| mix(v.weights, &post, x);
        let [a, b] = p.x;
        // (the curves are sampled at the same places across the chart in every frame, so
        // that as its scale changes each point only rises or falls)
        let samples = (p.width() as usize).clamp(120, 700);
        p.area(f, a, b, 0.0, 240, ESTIMATE.a(0.14), post_pdf);
        // the three curves, always all drawn (unseen where there is none)
        p.curve(f, MAIN, samples, 2.0, ASSUMED, prior_pdf);
        let lik_seen = lik.is_some();
        p.curve(f, MAIN, samples, 1.4, DATA.a(if lik_seen { 0.9 } else { 0.0 }), |x| lik.map_or(0.0, |l| l.density(inner(x))));
        p.curve(f, MAIN, samples, 2.4, ESTIMATE, post_pdf);
        // the extras: the two parts' posteriors, the large-sample bell, all at once (each
        // drawn in every frame, and flat along the axis, unseen, where it is not shown)
        for k in 0..2 {
            let c = PART[k].a(if two { 0.85 } else { 0.0 });
            p.curve(f, EXTRA, samples, 1.2, c, |x| if two { v.weights[k] * post[k].density(inner(x)) } else { 0.0 });
        }
        let much = self.lens == Lens::Much;
        let bell_seen = if much { v.bell_seen as f32 } else { 0.0 };
        let (bm, bs) = v.bell;
        p.curve(f, EXTRA, samples, 1.4, OTHER.a(0.9 * bell_seen), |x| if much { st::normal_pdf((x - bm) / bs) / bs } else { 0.0 });
        let all = self.ghost.then(|| {
            let run = self.run();
            law(&conj(pair, &self.prior().after(&Summary::of(pair, &run.values))))
        });
        p.curve(f, EXTRA, samples, 1.6, ALL_AT_ONCE.a(if all.is_some() { 0.85 } else { 0.0 }), |x| all.map_or(0.0, |l| l.density(inner(x))));
        // the replay's fan: the posteriors on the way
        if self.ghost {
            let n = self.run().seen().min(self.fan.len());
            for b in &self.fan[..n] {
                let l = law(&conj(pair, b));
                p.curve(f, FANS, samples, 1.0, ESTIMATE.a(0.22), |x| l.density(inner(x)));
            }
        }
        // the truth
        let truth = self.run().truth[0];
        p.vline(f, MARKS, truth, 1.4, TRUTH.a(0.9), true);
        // the axes
        let goal_top = self.look_goal_top();
        self.look.axes[A_MAIN_X].x(f, &p, p.x, theta_name(pair), lay.small);
        self.look.axes[A_MAIN_Y].y(f, &p, [0.0, goal_top], "density", lay.small);
        // the names of the curves
        let size = lay.small;
        let mut labels = Vec::new();
        let t_at = p.at(truth, top);
        let truth_text = match pair {
            Pair::Coin => format!("true $p = {}$", num_p(truth)),
            Pair::Bell => format!(r"true $\mu = {}$", num_p(truth)),
            _ => format!(r"true $\lambda = {}$", num_p(truth)),
        };
        labels.push(Label::new(t_at + Vec2::new(4.0, 4.0), Align2::LEFT_TOP, truth_text, TRUTH).or(t_at + Vec2::new(-4.0, 4.0), Align2::RIGHT_TOP).key("truth"));
        // (each name points at its curve over the curve's mean, or the first hump's,
        // which move smoothly as the curves do: a highest point can leap from one hump
        // to the other)
        let mean_of = |l: &AnyLaw| Law::mean(l).unwrap_or(0.5 * (a + b)).max(a).min(b);
        let px = v.weights[0] * mean_of(&post[0]) + v.weights[1] * mean_of(&post[1]);
        let at = p.at(px, post_pdf(px).min(top));
        labels.push(Label::new(at + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, "posterior", ESTIMATE).or(at + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM).leader(at).key("post"));
        let qx = mean_of(&prior[0]);
        let at = p.at(qx, prior_pdf(qx).min(top));
        let prior_text = if two { "prior: two humps" } else { "prior" };
        labels.push(Label::new(at + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, prior_text, ASSUMED).or(at + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM).leader(at).key("prior"));
        if let Some(l) = lik {
            let lx = mean_of(&l);
            let at = p.at(lx, l.density(inner(lx)).min(top));
            labels.push(Label::new(at + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, "likelihood, rescaled", DATA).or(at + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP).leader(at).key("lik"));
        }
        if bell_seen > 0.5 {
            let (m, sd) = v.bell;
            let at = p.at(m + 1.2 * sd, st::normal_pdf(1.2) / sd);
            labels.push(Label::new(at + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, r"bell: $N(\hat\theta, 1/(nI))$", OTHER).leader(at).key("bell"));
        }
        if let Some(l) = all {
            let gx = mean_of(&l);
            let at = p.at(gx, l.density(inner(gx)).min(top));
            labels.push(Label::new(at + Vec2::new(-8.0, -14.0), Align2::RIGHT_BOTTOM, "all at once", ALL_AT_ONCE).or(at + Vec2::new(8.0, -14.0), Align2::LEFT_BOTTOM).leader(at).key("all"));
        }
        if lik.is_none() {
            labels.push(Label::new(p.at(0.5 * (a + b), 0.0) + Vec2::new(0.0, -6.0), Align2::CENTER_BOTTOM, "no data yet: the likelihood is flat", DATA).key("flat"));
        }
        let moving = self.look.labels[L_MAIN].place(f, p.rect, size, LEADERS, labels);
        self.look.moving |= moving;
    }

    /// The top the main chart's y axis is gliding to.
    fn look_goal_top(&self) -> f64 {
        self.look.goal_tops[0] as f64
    }
}

// ----- the die's triangle ----------------------------------------------------------------------------

/// The triangle's corners on the screen: face 1 bottom left, face 2 bottom right, face 3
/// at the top, fitted into a rectangle.
fn corners((min, max): Rect) -> [Vec2; 3] {
    let (w, h) = (max.x - min.x, max.y - min.y);
    let side = (w.min(h * 2.0 / 3f32.sqrt()) * 0.86).max(1.0);
    let height = side * 3f32.sqrt() / 2.0;
    let c = Vec2::new(0.5 * (min.x + max.x), 0.5 * (min.y + max.y) + 0.06 * height);
    [c + Vec2::new(-0.5 * side, height / 2.0), c + Vec2::new(0.5 * side, height / 2.0), c + Vec2::new(0.0, -height / 2.0)]
}

/// The screen point of three chances.
fn on_triangle(v: &[Vec2; 3], p: [f64; 3]) -> Vec2 {
    v[0] * p[0] as f32 + v[1] * p[1] as f32 + v[2] * p[2] as f32
}

/// The three chances of a screen point (its barycentric coordinates), kept at least
/// `edge` inside the triangle.
fn off_triangle(v: &[Vec2; 3], at: Vec2, edge: f64) -> [f64; 3] {
    let (a, b, c) = (v[0], v[1], v[2]);
    let det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
    if det.abs() < 1e-6 {
        return [1.0 / 3.0; 3];
    }
    let l1 = ((b.y - c.y) * (at.x - c.x) + (c.x - b.x) * (at.y - c.y)) / det;
    let l2 = ((c.y - a.y) * (at.x - c.x) + (a.x - c.x) * (at.y - c.y)) / det;
    // (outside, the nearest point of the edge, roughly: the negative parts let go; then
    // drawn in towards the middle so that each is at least `edge`)
    let mut p = [l1 as f64, l2 as f64, 1.0 - l1 as f64 - l2 as f64].map(|x| if x.is_finite() { x.max(0.0) } else { 1.0 / 3.0 });
    let sum: f64 = p.iter().sum();
    let edge = edge.clamp(0.0, 1.0 / 3.0);
    for x in p.iter_mut() {
        *x = edge + (1.0 - 3.0 * edge) * if sum > 0.0 { *x / sum } else { 1.0 / 3.0 };
    }
    p
}

/// The density of a mixture of Dirichlets (weights, concentrations) at a point.
fn dir_density(parts: &[(f64, Dirichlet)], p: [f64; 3]) -> f64 {
    parts.iter().map(|(w, d)| if *w > 0.0 { w * d.ln_density(&p).exp() } else { 0.0 }).sum()
}

/// The level at which a density on the grid's points (equal shares of the triangle)
/// holds half its mass above: the line round its middle half. None for a density flat
/// to a few per cent, which has no middle.
fn half_level(values: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite() && *x >= 0.0).collect();
    v.sort_by(|a, b| b.total_cmp(a));
    let total: f64 = v.iter().sum();
    let (hi, lo) = (*v.first()?, *v.last()?);
    if total.is_nan() || total <= 0.0 || hi <= 1.03 * lo {
        return None;
    }
    let mut sum = 0.0;
    for x in &v {
        sum += x;
        if sum >= 0.5 * total {
            return Some(*x);
        }
    }
    None
}

impl ConjugateScene {
    fn draw_triangle(&mut self, f: &mut Frame, lay: &Layout) {
        let v = shown_from(&self.look.view);
        let rect = lay.chart;
        let (min, max) = rect;
        if max.x - min.x < 40.0 || max.y - min.y < 40.0 {
            return;
        }
        hud_panel(f, min - Vec2::new(40.0, 46.0), max + Vec2::new(10.0, 34.0));
        if !lay.compact {
            f.text_px(Vec2::new(min.x - 30.0, min.y - 24.0), "belief about the three chances: each point of the triangle is a die", lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        }
        let corner = corners(rect);
        let two = self.two();
        let prior_w = if two { [0.5, 0.5] } else { [1.0, 0.0] };
        let dir = |b: &Belief| match conj(Pair::Die, b) {
            Conj::Dir(d) => d,
            _ => Dirichlet::new(&[1.0, 1.0, 1.0]),
        };
        let prior: Vec<(f64, Dirichlet)> = (0..2).map(|k| (prior_w[k], dir(&v.prior[k]))).collect();
        let post: Vec<(f64, Dirichlet)> = (0..2).map(|k| (v.weights[k], dir(&v.post[k]))).collect();
        let lik = match likelihood(Pair::Die, &v.lik) {
            Some(Conj::Dir(d)) => vec![(1.0, d)],
            _ => Vec::new(),
        };
        // the grid: GRID steps along each side, its points pulled in from the edges a
        // little (where a density may be infinite)
        let g = GRID;
        let mut pts: Vec<[f64; 3]> = Vec::with_capacity((g + 1) * (g + 2) / 2);
        let mut ids = vec![vec![0usize; g + 1]; g + 1];
        for i in 0..=g {
            for j in 0..=g - i {
                let k = g - i - j;
                let pull = |x: usize| (x as f64 + 0.15) / (g as f64 + 0.45);
                ids[i][j] = pts.len();
                pts.push([pull(i), pull(j), pull(k)]);
            }
        }
        let dens = |parts: &[(f64, Dirichlet)]| -> Vec<f64> { pts.iter().map(|p| dir_density(parts, *p)).collect() };
        let d_post = dens(&post);
        let d_prior = dens(&prior);
        let d_lik = if lik.is_empty() { Vec::new() } else { dens(&lik) };
        // the posterior as shading: brighter where it is denser
        let most = d_post.iter().copied().filter(|x| x.is_finite()).fold(0.0, f64::max).max(1e-300);
        let screen: Vec<Vec2> = pts.iter().map(|p| on_triangle(&corner, *p)).collect();
        let shade = |d: f64| ESTIMATE.a((0.75 * (d / most).clamp(0.0, 1.0).sqrt()) as f32);
        let mut tris: Vec<[usize; 3]> = Vec::with_capacity(g * g);
        for i in 0..g {
            for j in 0..g - i {
                tris.push([ids[i][j], ids[i + 1][j], ids[i][j + 1]]);
                if j + 1 < g - i {
                    tris.push([ids[i + 1][j], ids[i + 1][j + 1], ids[i][j + 1]]);
                }
            }
        }
        for t in &tris {
            for &q in t {
                let at = f.hud_at(1, screen[q]);
                f.dl.tris_alpha.vert(at, shade(d_post[q]), [0; 4]);
            }
        }
        // the edges, and the faces' names at the corners
        let truth = self.run().truth;
        for k in 0..3 {
            plot::line_of(f, AXES, corner[k], corner[(k + 1) % 3], 1.2, pal::DIM.a(0.8));
        }
        let names = ["face 1", "face 2", "face 3"];
        let offsets = [(Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP), (Vec2::new(6.0, 6.0), Align2::LEFT_TOP), (Vec2::new(0.0, -8.0), Align2::CENTER_BOTTOM)];
        let mut walls: Vec<Rect> = Vec::with_capacity(3);
        for k in 0..3 {
            let at = corner[k] + offsets[k].0;
            f.text_px(at, names[k], lay.small, pal::DIM, offsets[k].1);
            // (the corners' names are kept clear of the marks' labels)
            let size = f.text_size(names[k], lay.small);
            let share = |a: egui::Align| match a {
                egui::Align::Min => 0.0,
                egui::Align::Center => 0.5,
                egui::Align::Max => 1.0,
            };
            let top_left = at - Vec2::new(share(offsets[k].1.x()) * size.x, share(offsets[k].1.y()) * size.y);
            walls.push((top_left - Vec2::splat(2.0), top_left + size + Vec2::splat(2.0)));
        }
        // the middle half of each: level lines
        for (kind, values, color) in [(LEVELS, &d_prior, ASSUMED), (LEVELS + 1, &d_lik, DATA), (LEVELS + 2, &d_post, ESTIMATE)] {
            if values.is_empty() {
                continue;
            }
            let Some(level) = half_level(values) else { continue };
            for t in &tris {
                let vals = t.map(|q| values[q] - level);
                let mut cut: Vec<Vec2> = Vec::with_capacity(2);
                for e in 0..3 {
                    let (a, b) = (t[e], t[(e + 1) % 3]);
                    let (va, vb) = (vals[e], vals[(e + 1) % 3]);
                    if (va >= 0.0) != (vb >= 0.0) && va.is_finite() && vb.is_finite() {
                        let s = (va / (va - vb)) as f32;
                        cut.push(screen[a].lerp(screen[b], s));
                    }
                }
                if cut.len() == 2 {
                    plot::line_of(f, kind, cut[0], cut[1], 1.6, color.a(0.95));
                }
            }
        }
        // the marks: the truth, the data's shares, the pooled shares, the prior's (handles)
        let s = v.lik;
        let data_seen = (s.n / 0.5).clamp(0.0, 1.0) as f32;
        let data = if s.n >= 0.5 { Some(v.avg) } else { None };
        let parts = if two { 2 } else { 1 };
        let mut marks: Vec<(Vec2, f32, Color)> = Vec::new();
        marks.push((on_triangle(&corner, truth), 9.0, TRUTH));
        let data_at = data.map(|d| on_triangle(&corner, d));
        marks.push((on_triangle(&corner, v.avg), 9.0, DATA.a(data_seen)));
        for k in 0..2 {
            let seen = if k < parts { 1.0 } else { 0.0 };
            let pa = on_triangle(&corner, v.prior[k].mean);
            let po = on_triangle(&corner, v.post[k].mean);
            if let Some(d) = data_at {
                if k < parts {
                    plot::line_of(f, BEAM, pa, d, 1.2, pal::DIM.a(0.8));
                }
            }
            marks.push((po, 8.0, ESTIMATE.a(seen * if two { (0.35 + 0.65 * v.weights[k]) as f32 } else { 1.0 })));
            marks.push((pa, 10.0, ASSUMED.a(seen)));
        }
        // (each on a dark ring, to stand out on the shading)
        for &(at, size, c) in &marks {
            let p = f.hud(at);
            let ring = Color::hex(0x05070C).a(c.0[3] as f32 / 255.0 * 0.9);
            plot::dot_batch(f, D_TRI).push(p, size + 4.0, ring);
            plot::dot_batch(f, D_TRI_TOP).push(p, size, c);
        }
        // the handles: the prior's shares (each part's)
        let i = Pair::Die.index();
        for k in 0..parts {
            let at = on_triangle(&corner, v.prior[k].mean);
            if let Some(to) = plot::screen_handle(f, 4 + k as u32, at, ASSUMED) {
                self.dragging = true;
                let m = off_triangle(&corner, to, 0.02);
                if two {
                    self.humps[i][k].mean = m;
                } else {
                    self.priors[i].mean = m;
                }
            }
        }
        // the names of the marks
        let t_at = on_triangle(&corner, truth);
        let mut labels = vec![Label::new(t_at + Vec2::new(9.0, 0.0), Align2::LEFT_CENTER, "the true die", TRUTH).or(t_at + Vec2::new(-9.0, 0.0), Align2::RIGHT_CENTER).leader(t_at).key("truth")];
        if let Some(d) = data_at {
            labels.push(Label::new(d + Vec2::new(9.0, 0.0), Align2::LEFT_CENTER, format!("the rolls' shares ($n = {}$)", num_count(s.n.round() as u64)), DATA).or(d + Vec2::new(-9.0, 0.0), Align2::RIGHT_CENTER).leader(d).key("data"));
        }
        for k in 0..parts {
            let pa = on_triangle(&corner, v.prior[k].mean);
            let po = on_triangle(&corner, v.post[k].mean);
            let name = if two { format!("part {}", k + 1) } else { format!(r"prior, worth $\nu = {}$", num_short(v.prior[k].worth, 3)) };
            labels.push(Label::new(pa + Vec2::new(0.0, 10.0), Align2::CENTER_TOP, name, ASSUMED).or(pa + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM).leader(pa).key(("prior", k as u32)));
            if !two || v.weights[k] > 0.05 {
                labels.push(Label::new(po + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, "pooled", ESTIMATE).or(po + Vec2::new(0.0, 10.0), Align2::CENTER_TOP).leader(po).key(("post", k as u32)));
            }
        }
        let within = (min - Vec2::new(36.0, 0.0), max + Vec2::new(6.0, 0.0));
        let tri = &mut self.look.labels[L_TRI];
        for w in walls {
            tri.avoid(w);
        }
        for (at, size, c) in &marks {
            if c.0[3] > 0 {
                tri.avoid((*at - Vec2::splat(0.5 * size + 1.0), *at + Vec2::splat(0.5 * size + 1.0)));
            }
        }
        let moving = tri.place(f, within, lay.small, LEADERS, labels);
        self.look.moving |= moving;
    }
}

// ----- the worth: the prior's imagined observations against the data's number -----------------------

/// The range of log₁₀ of the next wait's density on the lens's chart.
const NEXT_LOG: [f64; 2] = [-4.0, 0.0];

/// The gauge's range, in log₁₀ of observations.
const GAUGE_RANGE: [f64; 2] = [-0.523, 3.48];

impl ConjugateScene {
    fn draw_gauge(&mut self, f: &mut Frame, lay: &Layout) {
        let v = shown_from(&self.look.view);
        let p = Plot::new(lay.gauge, [0.0, 1.0], GAUGE_RANGE);
        if p.tiny() {
            return;
        }
        p.backing(f, 34.0, 22.0, 40.0, 6.0);
        self.look.axes[A_GAUGE].log_y(f, &p, GAUGE_RANGE, "worth", lay.small);
        let lo = GAUGE_RANGE[0];
        let two = self.two();
        let nu = v.prior[0].worth;
        let n = v.lik.n;
        p.bar(f, 0.05, 0.47, lo, nu.max(1e-9).log10(), 0.0, ASSUMED.a(0.8));
        if n >= 1.0 {
            p.bar(f, 0.53, 0.95, lo, n.log10(), 0.0, DATA.a(0.65));
        }
        let (min, max) = p.rect;
        f.text_px(Vec2::new(p.px_x(0.26), max.y + 4.0), r"$\nu$", lay.small, ASSUMED, Align2::CENTER_TOP);
        f.text_px(Vec2::new(p.px_x(0.74), max.y + 4.0), "$n$", lay.small, DATA, Align2::CENTER_TOP);
        // the handle, at the top of the prior's bar as it is drawn
        let i = self.pair.index();
        let at = Vec2::new(p.px_x(0.26), p.px_y(nu.max(1e-9).log10()).max(min.y).min(max.y));
        if let Some(to) = plot::screen_handle(f, 3, at, ASSUMED) {
            self.dragging = true;
            let w = 10f64.powf(p.y_at(to.y)).clamp(WORTH[0], WORTH[1]);
            if !w.is_finite() {
                return;
            }
            if two {
                for k in 0..2 {
                    self.humps[i][k].worth = w;
                }
            } else {
                self.priors[i].worth = w;
            }
        }
    }
}

// ----- the data, and the beam on which the two averages balance --------------------------------------

/// How far above or below the beam its words start (clear of the band the weights
/// take, `BEAM_BAND` either side of it).
const BEAM_ROOM: f32 = 16.0;
const BEAM_BAND: f32 = 7.0;

/// A label above a weight on the beam at `at`, reaching left from it (or right), and
/// else below it.
fn side_label(at: Vec2, left: bool, text: String, color: Color) -> Label {
    let (dx, up, down) = if left { (8.0, Align2::RIGHT_BOTTOM, Align2::RIGHT_TOP) } else { (-8.0, Align2::LEFT_BOTTOM, Align2::LEFT_TOP) };
    Label::new(at + Vec2::new(dx, -BEAM_ROOM), up, text, color).or(at + Vec2::new(dx, BEAM_ROOM), down)
}

/// A filled triangle pointing up with its tip at `tip`: the beam's fulcrum.
fn fulcrum(f: &mut Frame, tip: Vec2, size: f32, color: Color) {
    if !tip.is_finite() {
        return;
    }
    let [a, b, c] = [tip, tip + Vec2::new(-0.6 * size, size), tip + Vec2::new(0.6 * size, size)].map(|p| f.hud_at(1, p));
    f.dl.tris_alpha.tri(a, b, c, color);
}

impl ConjugateScene {
    fn draw_strip(&mut self, f: &mut Frame, lay: &Layout) {
        let pair = self.pair;
        let v = shown_from(&self.look.view);
        let room = lay.strip.1.y - lay.strip.0.y;
        let p = Plot::new(lay.strip, pair.data_range(), [0.0, 1.0 / (1.0 - ((lay.small + 6.0) / room.max(1.0)).min(0.5)) as f64]);
        if p.tiny() {
            return;
        }
        let (min, max) = p.rect;
        let above = min.y - lay.beam_y + lay.beam_above + 4.0;
        p.backing(f, 40.0, 32.0, above, 8.0);
        // the histogram, its bars scaled to the tallest
        let counts = self.strip_counts();
        let heights = self.look.strip.heights();
        let (lo, width, k) = strip_bins(pair);
        let mut h: Vec<f64> = (0..k).map(|i| heights.get(i).copied().unwrap_or(0.0)).collect();
        if pair == Pair::Coin {
            // the tails at 0 and the heads at 1, as two narrow bars against the ends
            for (i, (x0, x1)) in [(0.0, 0.07), (0.93, 1.0)].into_iter().enumerate() {
                p.bar(f, x0, x1, 0.0, h[i], 0.0, DATA.a(0.5));
                let c = counts.get(i).copied().unwrap_or(0);
                let y = p.px_y(0.5 * h[i]).min(max.y - 0.5 * lay.small - 2.0);
                let (word, at, align) = if i == 0 { ("tails", p.px_x(x1) + 6.0, Align2::LEFT_CENTER) } else { ("heads", p.px_x(x0) - 6.0, Align2::RIGHT_CENTER) };
                f.text_px(Vec2::new(at, y), format!("{} {word}", num_count(c)), lay.small, pal::DIM.mix(pal::TEXT, 0.35), align);
            }
        } else {
            if pair == Pair::Die {
                for x in h.iter_mut() {
                    *x *= 0.9;
                }
            }
            if !p.histogram(f, lo, width, &h, &counts, DATA.a(0.5), lay.small) {
                let n: u64 = counts.iter().sum();
                f.text_px(max + Vec2::new(-4.0, -(max.y - min.y) + 2.0), format!("tallest bar: {}", num_count(counts.iter().copied().max().unwrap_or(0))), lay.small, pal::DIM, Align2::RIGHT_TOP);
                let _ = n;
            }
        }
        // the axis
        if pair == Pair::Die {
            plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
            for face in 0..3 {
                f.text_px(Vec2::new(p.px_x(face as f64), max.y + 6.0), format!("face {}", face + 1), lay.small, pal::DIM, Align2::CENTER_TOP);
            }
            // (the band the beam takes for the other pairs: the die's is in its triangle)
            let note = if lay.narrow {
                "Lines: round the middle half of the prior (purple), likelihood (cyan) and posterior (yellow). Drag the prior's dot."
            } else {
                "In the triangle: the lines go round the middle half of the prior (purple), the likelihood (cyan) and the posterior (yellow, shaded where it is denser). The prior's dot can be dragged."
            };
            let x0 = min.x - 30.0;
            wrapped_px(f, Vec2::new(x0, lay.beam_y - lay.beam_above + 6.0), max.x - x0, note, lay.small, pal::DIM);
            f.text_px(Vec2::new(x0, min.y - 8.0), "the rolls so far", lay.small, pal::DIM, Align2::LEFT_BOTTOM);
        } else {
            self.look.axes[A_STRIP].x(f, &p, p.x, data_name(pair), lay.small);
            self.draw_beam(f, lay, &p, &v);
        }
    }

    /// The beam: the prior's imagined observations and the real ones as two weights at
    /// their averages, the posterior's pooled average where they balance.
    fn draw_beam(&mut self, f: &mut Frame, lay: &Layout, p: &Plot, v: &Shown) {
        let pair = self.pair;
        let y = lay.beam_y;
        let (min, max) = p.rect;
        let keep = |x: f64| p.px_x(x).max(min.x).min(max.x);
        let two = self.two();
        let parts = if two { 2 } else { 1 };
        let n = v.lik.n;
        let xbar = v.avg[0];
        let has_data = n >= 0.5 && xbar.is_finite();
        let data_seen = (n / 0.5).clamp(0.0, 1.0) as f32;
        // the truth's average, a green tick across the beam
        let truth = pair.truth_average(&self.run().truth)[0];
        let tx = keep(truth);
        plot::line_of(f, MARKS, Vec2::new(tx, y - 9.0), Vec2::new(tx, y + 9.0), 2.0, TRUTH.a(0.8));
        let data_x = if xbar.is_finite() { keep(xbar) } else { keep(v.prior[0].mean[0]) };
        let mut dots: Vec<(Vec2, f32, Color)> = Vec::new();
        let mut labels: Vec<Label> = Vec::new();
        if !two {
            // (the balance first: it has the first choice of place, under the beam)
            let pooled = v.post[0].mean[0];
            let at = Vec2::new(keep(pooled), y + BEAM_ROOM);
            let text = if has_data && !lay.narrow {
                format!(r"balance: $({} \times {} + {} \times {})/{} = {}$", num_short(v.prior[0].worth, 3), num_short(v.prior[0].mean[0], 3), num_count(n.round() as u64), num_short(xbar, 3), num_short(v.prior[0].worth + n, 4), num(pooled, 3))
            } else {
                format!("balance {}", num(pooled, 3))
            };
            labels.push(Label::new(at, Align2::CENTER_TOP, text, ESTIMATE).or(Vec2::new(keep(pooled), y - BEAM_ROOM), Align2::CENTER_BOTTOM).key("pooled"));
        }
        for k in 0..2 {
            let seen = k < parts;
            let b = v.prior[k];
            let px = keep(b.mean[0]);
            let share = (b.worth / (b.worth + n)).clamp(0.0, 1.0) as f32;
            let w = if two { v.weights[k] as f32 } else { 1.0 };
            // the beam from the prior's average to the data's
            let (a, c) = (Vec2::new(px, y), Vec2::new(data_x, y));
            plot::line_of(f, BEAM, a, c, 2.0, pal::DIM.a(if seen { (0.55 + 0.45 * w) * data_seen } else { 0.0 }));
            dots.push((Vec2::new(px, y), 6.0 + 8.0 * share.sqrt(), ASSUMED.a(if seen { 1.0 } else { 0.0 })));
            let pooled = keep(v.post[k].mean[0]);
            let fade = if two { 0.25 + 0.75 * w } else { 1.0 };
            if seen {
                fulcrum(f, Vec2::new(pooled, y + 2.0), 6.0, ESTIMATE.a(fade));
            }
            dots.push((Vec2::new(pooled, y), 6.0, ESTIMATE.a(if seen { fade } else { 0.0 })));
            if seen {
                let name = if two {
                    format!("part {}: worth {} at {}", k + 1, num_short(b.worth, 3), num_short(b.mean[0], 3))
                } else if lay.narrow {
                    format!(r"prior: $\nu = {}$ at {}", num_short(b.worth, 3), num_short(b.mean[0], 3))
                } else {
                    let worth = num_short(b.worth, 3);
                    let noun = if worth == "1" { "observation" } else { "observations" };
                    format!(r"prior: as if $\nu = {worth}$ {noun} at {}", num_short(b.mean[0], 3))
                };
                // (the label of the left of two weights reaches left, of the right one right)
                let left = if two { k == 0 } else { !has_data || px <= data_x };
                labels.push(side_label(Vec2::new(px, y), left, name, ASSUMED).key(("prior", k as u32)));
            }
        }
        let data_share = (n / (n + v.prior[0].worth)).clamp(0.0, 1.0) as f32;
        dots.push((Vec2::new(data_x, y), 6.0 + 8.0 * data_share.sqrt(), DATA.a(data_seen)));
        for (at, size, c) in dots {
            let q = f.hud(at);
            plot::dot_batch(f, D_BEAM).push(q, size, c);
        }
        if has_data {
            let name = format!("data: $n = {}$ at {}", num_count(n.round() as u64), num_short(xbar, 3));
            let label = if two {
                Label::new(Vec2::new(data_x, y + BEAM_ROOM), Align2::CENTER_TOP, name, DATA).or(Vec2::new(data_x, y - BEAM_ROOM), Align2::CENTER_BOTTOM)
            } else {
                side_label(Vec2::new(data_x, y), keep(v.prior[0].mean[0]) > data_x, name, DATA)
            };
            labels.push(label.key("data"));
        }
        // the handles: the prior's averages (where they are drawn: a handle follows the
        // pointer while it is held)
        let i = pair.index();
        let range = pair.mean_range();
        for k in 0..parts {
            let m = v.prior[k].mean[0];
            if let Some(to) = plot::screen_handle(f, 1 + k as u32, Vec2::new(keep(m), y), ASSUMED) {
                self.dragging = true;
                let m = p.x_at(to.x).clamp(range[0], range[1]);
                if !m.is_finite() {
                    continue;
                }
                if two {
                    self.humps[i][k].mean[0] = m;
                } else {
                    self.priors[i].mean[0] = m;
                }
            }
        }
        let within = (Vec2::new(min.x - 36.0, y - lay.beam_above), Vec2::new(max.x + 4.0, min.y - 2.0));
        let beam = &mut self.look.labels[L_BEAM];
        beam.avoid((Vec2::new(min.x - 36.0, y - BEAM_BAND), Vec2::new(max.x + 4.0, y + BEAM_BAND)));
        let moving = beam.place(f, within, lay.small, LEADERS, labels);
        self.look.moving |= moving;
    }
}

// ----- the lens: one rule ---------------------------------------------------------------------------

/// Each pair as a line of the exponential family: its η, T and A, then its prior's χ and
/// ν in the library's parameters.
const RULE_ROWS: [(&str, &str, &str); 5] = [
    ("coin tosses", r"$\eta = \ln\frac{p}{1-p}$, $T(x) = x$, $A(\eta) = \ln(1 + e^{\eta})$", r"$\mathrm{Beta}(a, b)$: $\chi = a$, $\nu = a + b$"),
    ("Poisson counts", r"$\eta = \ln\lambda$, $T(x) = x$, $A(\eta) = e^{\eta}$", r"$\mathrm{Gamma}(\alpha, \beta)$: $\chi = \alpha$, $\nu = \beta$"),
    ("waiting times", r"$\eta = -\lambda$, $T(x) = x$, $A(\eta) = -\ln(-\eta)$", r"$\mathrm{Gamma}(\alpha, \beta)$: $\chi = \beta$, $\nu = \alpha - 1$"),
    ("a bell's mean", r"$\eta = \mu/\sigma^2$, $T(x) = x$, $A(\eta) = \sigma^2\eta^2/2$", r"$N(m, v)$: $\chi = m\sigma^2/v$, $\nu = \sigma^2/v$"),
    ("a three-way die", r"$\eta_i = \ln(p_i/p_3)$, $T(x)$: is it face 1, is it face 2 (1 or 0), $A(\eta) = \ln(1 + e^{\eta_1} + e^{\eta_2})$", r"$\mathrm{Dir}(\alpha_1, \alpha_2, \alpha_3)$: $\chi_i = \alpha_i$, $\nu = \alpha_1 + \alpha_2 + \alpha_3$"),
];

impl ConjugateScene {
    /// This pair's step in χ and ν, in words with the numbers.
    fn rule_here(&self) -> String {
        let pair = self.pair;
        let s = self.run().summary(pair);
        let b = self.prior();
        let a = b.after(&s);
        let n = num_count(s.n.round() as u64);
        if pair == Pair::Die {
            let c = |k: usize| num_short(s.total[k], 4);
            format!(
                r"Here: $(\chi_1, \chi_2) = ({}, {})$ becomes $({} + {}, {} + {})$, and $\nu = {}$ becomes ${} + {} = {}$.",
                par(b.chi(0)),
                par(b.chi(1)),
                par(b.chi(0)),
                c(0),
                par(b.chi(1)),
                c(1),
                par(b.worth),
                par(b.worth),
                n,
                par(a.worth)
            )
        } else {
            format!(
                r"Here: $\chi = {}$ becomes ${} + {} = {}$, and $\nu = {}$ becomes ${} + {} = {}$; their ratio, the pooled average, is {}.",
                par(b.chi(0)),
                par(b.chi(0)),
                num_short(s.total[0], 4),
                par(a.chi(0)),
                par(b.worth),
                par(b.worth),
                n,
                par(a.worth),
                num(a.mean[0], 3)
            )
        }
    }

    fn draw_rule(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        if max.x - min.x < 80.0 || max.y - min.y < 80.0 {
            return;
        }
        hud_panel(f, min, max);
        let pad = if lay.narrow { 8.0 } else { 14.0 };
        let (x, w) = (min.x + pad, max.x - min.x - 2.0 * pad);
        let (text, small) = (lay.text, lay.small);
        let mut y = min.y + pad;
        f.text_px(Vec2::new(x, y), "One rule for all five pairs", lay.big, pal::TEXT, Align2::LEFT_TOP);
        y += lay.big + 10.0;
        let intro = r"In each pair the likelihood of one value $x$ is $h(x)\,e^{\eta T(x) - A(\eta)}$, and the prior, as a density over $\eta$, is";
        y += wrapped_px(f, Vec2::new(x, y), w, intro, text, pal::TEXT) + 8.0;
        f.text_px(Vec2::new(x + 0.5 * w, y), r"$\pi(\eta) \propto e^{\eta\chi - \nu A(\eta)}$", lay.big + 2.0, pal::TEXT, Align2::CENTER_TOP);
        y += lay.big + 18.0;
        let after = r"Times the likelihood of $n$ values, it keeps that form: their total of $T$ joins $\chi$, their number joins $\nu$. Under this prior the mean of $T$ is expected to be $\chi/\nu$, so it counts as $\nu$ observations averaging $\chi/\nu$.";
        y += wrapped_px(f, Vec2::new(x, y), w, after, text, pal::TEXT) + 10.0;
        let here = self.rule_here();
        let note = r"(Over the chart's own parameter the density gains the factor $|d\eta/d\theta|$, which turns it into the familiar forms.)";
        let row_h = |f: &Frame, k: usize| -> f32 { small + 4.0 + wrapped_px_height(f, w - 10.0, RULE_ROWS[k].1, small) + wrapped_px_height(f, w - 10.0, RULE_ROWS[k].2, small) + 10.0 };
        let rows_h: f32 = (0..5).map(|k| row_h(f, k)).sum();
        let tail_h = wrapped_px_height(f, w, &here, text) + 8.0 + wrapped_px_height(f, w, note, small);
        let all = y + rows_h + tail_h + pad <= max.y;
        let shown: Vec<usize> = if all { (0..5).collect() } else { vec![self.pair.index()] };
        for k in shown {
            let current = k == self.pair.index();
            let h = row_h(f, k);
            if current {
                plot::fill(f, (Vec2::new(x - 6.0, y - 4.0), Vec2::new(x + w + 4.0, y + h - 6.0)), ESTIMATE.a(0.07));
            }
            let color = if current { pal::TEXT } else { pal::DIM };
            f.text_px(Vec2::new(x, y), RULE_ROWS[k].0, small, if current { ESTIMATE } else { pal::DIM }, Align2::LEFT_TOP);
            let mut yy = y + small + 4.0;
            yy += wrapped_px(f, Vec2::new(x + 10.0, yy), w - 10.0, RULE_ROWS[k].1, small, color);
            wrapped_px(f, Vec2::new(x + 10.0, yy), w - 10.0, RULE_ROWS[k].2, small, color);
            y += h;
        }
        if !all {
            y += wrapped_px(f, Vec2::new(x, y), w, r"The other four pairs: the same line, with their own $\eta$, $T$ and $A$.", small, pal::DIM) + 6.0;
        }
        y += 4.0;
        if y + wrapped_px_height(f, w, &here, text) <= max.y {
            y += wrapped_px(f, Vec2::new(x, y), w, &here, text, ESTIMATE) + 8.0;
        }
        if y + wrapped_px_height(f, w, note, small) <= max.y - 4.0 {
            wrapped_px(f, Vec2::new(x, y), w, note, small, pal::DIM);
        }
    }
}

// ----- the lens: the next value -------------------------------------------------------------------------

impl ConjugateScene {
    /// The lens split in two: the upper chart's rectangle and the lower one's (leaving
    /// room round each for titles and axes), and the y where the words between start.
    /// The lens split in two: the upper chart's rectangle, the y where the words between
    /// the charts start, and the lower chart's rectangle (leaving room round each for
    /// titles and axes, and `words` pixels for the words). A lens too short for both has
    /// no lower chart (its rectangle empty, off the picture).
    fn lens_charts(lay: &Layout, share: f32, words: f32) -> (Rect, f32, Rect) {
        let (min, max) = lay.lens;
        let h = max.y - min.y;
        let (left, right) = (min.x + 40.0, max.x - 12.0);
        let top0 = min.y + 50.0;
        let none = (Vec2::new(-20.0, -20.0), Vec2::new(-19.0, -19.0));
        if h < 330.0 {
            let bottom0 = (max.y - 42.0 - words).max(top0 + 20.0);
            return ((Vec2::new(left, top0), Vec2::new(right, bottom0)), bottom0 + 40.0, none);
        }
        let bottom0 = (min.y + (h - words) * share - 42.0).max(top0 + 20.0);
        let words_y = bottom0 + 40.0;
        let top1 = words_y + words + 46.0;
        let bottom1 = (max.y - 34.0).max(top1 + 20.0);
        ((Vec2::new(left, top0), Vec2::new(right, bottom0)), words_y, (Vec2::new(left, top1), Vec2::new(right, bottom1)))
    }

    fn draw_next(&mut self, f: &mut Frame, lay: &Layout) {
        let pair = self.pair;
        let v = shown_from(&self.look.view);
        let (upper, words_y, lower) = Self::lens_charts(lay, 0.58, 3.0 * lay.small + 14.0);
        // (a wait's prediction differs from the plug-in in its tail, which a logarithmic
        // axis shows: there the exponential is a straight line)
        let log = pair == Pair::Waits;
        let y = if log { NEXT_LOG } else { [0.0, (self.look.tops.get(1) as f64).max(1e-6)] };
        let p = Plot::new(upper, self.next_range(), y);
        if p.tiny() {
            return;
        }
        let (min, max) = p.rect;
        hud_panel(f, lay.lens.0, lay.lens.1);
        let title = match (pair, lay.narrow) {
            (Pair::Coin, _) => "the heads in the next 10 tosses",
            (Pair::Die, _) => "the 1s in the next 10 rolls",
            (Pair::Counts, _) => "the next count",
            (Pair::Waits, _) => "the next wait",
            (Pair::Bell, _) => "the next value",
        };
        p.title(f, &format!("{title}: predicted (yellow) and plugged in (orange)"), lay.text);
        let post = conj(pair, &v.post[0]);
        let pred = predict(pair, &post);
        let plug = plug_in(pair, &v.post[0]);
        let t_law = (pair == Pair::Bell).then(|| {
            let run = self.run();
            bell_unknown_spread(&self.prior(), &run.values[..run.seen()])
        });
        if pair.discrete_next() {
            let (a, b) = (self.look.next[0].heights(), self.look.next[1].heights());
            for (k, h) in a.iter().enumerate() {
                p.bar(f, k as f64 - 0.4, k as f64 + 0.4, 0.0, *h, 0.0, ESTIMATE.a(0.6));
            }
            // the plug-in's as stems with a dot on each, over the bars
            let tops: Vec<(f64, f64)> = b.iter().enumerate().map(|(k, h)| (k as f64, *h)).collect();
            for &(k, h) in &tops {
                plot::line_of(f, LOW + 1, p.at(k, 0.0), p.at(k, h.min(p.y[1])), 2.0, OTHER.a(0.9));
            }
            p.dots(f, D_FLAT, &tops, 7.0, OTHER);
            // (the curves' batch keeps its count: three lines, unseen)
            for _ in 0..3 {
                p.density(f, LENS, |_| 0.0, None, 1.0, Color::CLEAR, Color::CLEAR);
            }
        } else {
            let g = |l: &AnyLaw, x: f64| if log { l.density(x).max(1e-300).log10() } else { l.density(x) };
            p.density(f, LENS, |x| g(&pred, x), None, 2.4, ESTIMATE, ESTIMATE);
            p.density(f, LENS, |x| g(&plug, x), None, 1.8, OTHER, OTHER);
            let t = t_law.unwrap_or(laws::StudentT { df: 1.0, location: 0.0, scale: 1.0 });
            p.density(f, LENS, |x| t.density(x), None, 1.3, ESTIMATE.a(if t_law.is_some() { 0.55 } else { 0.0 }), ESTIMATE);
        }
        let goal = self.look.goal_tops[1] as f64;
        self.look.axes[A_LENS_X].x(f, &p, p.x, "", lay.small);
        if log {
            self.look.axes[A_LENS_Y].log_y(f, &p, p.y, "density", lay.small);
        } else {
            self.look.axes[A_LENS_Y].y(f, &p, [0.0, goal], if pair.discrete_next() { "probability" } else { "density" }, lay.small);
        }
        // the names
        let name_pred = match pair {
            Pair::Coin | Pair::Die => "prediction: beta-binomial".to_string(),
            Pair::Counts => "prediction: negative binomial".to_string(),
            Pair::Waits => "prediction: Lomax".to_string(),
            Pair::Bell => r"prediction: a bell, variance $\sigma^2 + v'$".to_string(),
        };
        let m = v.post[0].mean;
        let name_plug = match pair {
            Pair::Coin => format!(r"plug-in: binomial, $\hat p = {}$", num(m[0], 3)),
            Pair::Die => format!(r"plug-in: binomial, $\hat p_1 = {}$", num(m[0], 3)),
            Pair::Counts => format!(r"plug-in: Poisson, $\hat\lambda = {}$", num(m[0], 3)),
            Pair::Waits => format!("plug-in: exponential, mean wait {}", num(m[0], 3)),
            Pair::Bell => format!(r"plug-in: $N({}, \sigma^2)$", num(m[0], 3)),
        };
        let mut labels = Vec::new();
        labels.push(Label::new(Vec2::new(max.x - 6.0, min.y + 4.0), Align2::RIGHT_TOP, name_pred, ESTIMATE).key("pred"));
        labels.push(Label::new(Vec2::new(max.x - 6.0, min.y + 24.0), Align2::RIGHT_TOP, name_plug, OTHER).key("plug"));
        if let Some(t) = t_law {
            let x = t.location + 2.2 * t.scale;
            let tat = p.at(x, t.density(x));
            labels.push(Label::new(tat + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, format!(r"if $\sigma$ were unknown too: Student's $t$, {} degrees of freedom", num_short(t.df, 4)), ESTIMATE.a(0.8)).leader(tat).key("t"));
        }
        let moving = self.look.labels[L_LENS].place(f, (min, max), lay.small, LEADERS, labels);
        self.look.moving |= moving;
        // the words between the charts: the two means and variances
        let (mp, vp, vq) = (Law::mean(&pred), Law::variance(&pred), Law::variance(&plug));
        let x = lay.lens.0.x + 12.0;
        let w = lay.lens.1.x - lay.lens.0.x - 24.0;
        let line = match (mp, vp, vq) {
            (Some(mp), Some(vp), Some(vq)) => format!(
                r"The same mean, {}, for both; variances {} and {}. The prediction's is {} times the plug-in's, a factor that depends only on $\nu + n = {}$.",
                num_sig(mp, 3),
                num_sig(vp, 3),
                num_sig(vq, 3),
                num(vp / vq, 3),
                num_short(v.post[0].worth, 4)
            ),
            (Some(mp), None, Some(vq)) => format!(r"The same mean, {}, for both. The plug-in's variance is {}; the prediction's is infinite while $\nu + n \le 1$.", num_sig(mp, 3), num_sig(vq, 3)),
            _ => String::new(),
        };
        if words_y + wrapped_px_height(f, w, &line, lay.small) < lay.lens.1.y - 2.0 {
            wrapped_px(f, Vec2::new(x, words_y), w, &line, lay.small, pal::TEXT);
        }
        // the lower chart: the ratio of the variances against ν + n
        let q = Plot::new(lower, [WORTH[0].log10(), 3.5], [1.0, 3.0]);
        if q.tiny() {
            return;
        }
        q.title(f, "how much wider the prediction is: variance over the plug-in's", lay.small);
        q.path_even(f, LOW, (0..=300).map(|i| {
            let lx = q.x[0] + (q.x[1] - q.x[0]) * i as f64 / 300.0;
            (lx, variance_ratio(pair, 10f64.powf(lx)).min(1e3))
        }), 300, 1.8, ESTIMATE.a(0.8));
        let worth = v.post[0].worth;
        let r = variance_ratio(pair, worth);
        let dot = (worth.log10(), r.min(3.0));
        let seen = r.is_finite() && worth.log10() >= q.x[0];
        q.dots(f, D_LENS, &[dot], 9.0, if seen { ESTIMATE } else { Color::CLEAR });
        self.look.axes[A_LOW_X].log_x(f, &q, q.x, r"worth of the belief $\nu + n$", lay.small);
        self.look.axes[A_LOW_Y].y(f, &q, q.y, "", lay.small);
        let rule = match pair {
            Pair::Coin | Pair::Die => r"$(\nu + n + 10)/(\nu + n + 1)$",
            Pair::Counts | Pair::Bell => r"$1 + 1/(\nu + n)$",
            Pair::Waits => r"$(\nu + n + 1)/(\nu + n - 1)$",
        };
        let text = if r.is_finite() { format!(r"now {}: {}", num(r, 3), rule) } else { format!("now infinite: {rule}") };
        let at = q.at(dot.0, dot.1);
        let labels = vec![Label::new(at + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, text, ESTIMATE).or(at + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM).leader(at).key("now")];
        let moving = self.look.labels[L_LENS2].place(f, q.rect, lay.small, LEADERS, labels);
        self.look.moving |= moving;
    }
}

// ----- the lens: two humps ------------------------------------------------------------------------------

/// What a part of two humps is called: by its average (the die's: by its likeliest face).
fn part_name(pair: Pair, b: &Belief) -> String {
    if pair == Pair::Die {
        let k = (0..3).fold(0, |best, k| if b.mean[k] > b.mean[best] { k } else { best });
        format!("near face {}", k + 1)
    } else {
        format!("near {}", num_short(b.mean[0], 3))
    }
}

impl ConjugateScene {
    /// The two parts' weights after each count of the run's values, all of them (those
    /// still to arrive too: the chart reveals them as they come): (n, weights), from n = 0.
    /// Kept while nothing changes.
    fn weight_path(&mut self) -> Vec<(f64, [f64; 2])> {
        let pair = self.pair;
        let i = pair.index();
        let run = &self.runs[i];
        let parts = self.humps[i];
        let mut key: Vec<u64> = vec![i as u64, run.seed, run.values.len() as u64];
        key.extend(run.truth.map(f64::to_bits));
        for b in parts {
            key.push(b.worth.to_bits());
            key.extend(b.mean.map(f64::to_bits));
        }
        if self.paths.0 == key {
            return self.paths.1.clone();
        }
        let mut out = Vec::with_capacity(run.values.len() + 1);
        let mut s = Summary::default();
        for k in 0..=run.values.len() {
            if k > 0 {
                let t = pair.stat(run.values[k - 1]);
                s.n += 1.0;
                for j in 0..3 {
                    s.total[j] += t[j];
                }
            }
            out.push((k as f64, mixture_weights(pair, [0.5, 0.5], &parts, &s)));
        }
        self.paths = (key, out.clone());
        out
    }

    fn draw_humps(&mut self, f: &mut Frame, lay: &Layout) {
        let pair = self.pair;
        let path = self.weight_path();
        let (upper, words_y, _) = Self::lens_charts(lay, 1.0, 5.0 * lay.small + 24.0);
        let total = self.run().values.len().max(10) as f64;
        let p = Plot::new(upper, [0.0, total], [0.0, 1.0]);
        if p.tiny() {
            return;
        }
        hud_panel(f, lay.lens.0, lay.lens.1);
        p.title(f, "the weights of the two humps as the data come", lay.text);
        p.hline(f, MARKS, 0.5, 1.0, pal::DIM.a(0.5), true);
        let parts = self.humps[pair.index()];
        // revealed as far as the values have come (the next counted in part)
        let upto = self.run().arrived;
        for k in 0..2 {
            let line: Vec<(f64, f64)> = path.iter().map(|(n, w)| (*n, w[k])).collect();
            p.reveal(f, if k == 0 { LENS } else { LOW }, &line, upto, false, 400, 2.2, PART[k]);
        }
        let at_upto = |k: usize| -> f64 {
            let i = (upto.floor().max(0.0) as usize).min(path.len().saturating_sub(1));
            let j = (i + 1).min(path.len().saturating_sub(1));
            let t = (upto - i as f64).clamp(0.0, 1.0);
            path.get(i).map_or(0.5, |a| a.1[k] + (path[j].1[k] - a.1[k]) * t)
        };
        let last = (upto, [at_upto(0), at_upto(1)]);
        q_dots(f, &p, &[(last.0, last.1[0]), (last.0, last.1[1])], PART);
        self.look.axes[A_LENS_X].x(f, &p, p.x, "observations so far", lay.small);
        self.look.axes[A_LENS_Y].y(f, &p, p.y, "weight", lay.small);
        let mut labels = Vec::new();
        let now = path.get(self.run().seen()).map_or([0.5, 0.5], |w| w.1);
        for k in 0..2 {
            let at = p.at(last.0, last.1[k]);
            let text = format!("{}: {}", part_name(pair, &parts[k]), wn(now[k]));
            labels.push(Label::new(at + Vec2::new(-8.0, if last.1[k] >= 0.5 { 8.0 } else { -8.0 }), if last.1[k] >= 0.5 { Align2::RIGHT_TOP } else { Align2::RIGHT_BOTTOM }, text, PART[k]).leader(at).key(("part", k as u32)));
        }
        let moving = self.look.labels[L_LENS].place(f, p.rect, lay.small, LEADERS, labels);
        self.look.moving |= moving;
        // the words: the rule, and the ratio of how probable the two made the data
        let s = self.run().summary(pair);
        let l = [0, 1].map(|k| ln_evidence(pair, &conj(pair, &parts[k]), &s));
        let ratio = (l[1] - l[0]).exp();
        let x = lay.lens.0.x + 12.0;
        let w = lay.lens.1.x - lay.lens.0.x - 24.0;
        let mut y = words_y;
        let rule = r"Each part's new weight is its old weight times how probable that part made the data, rescaled so that the two add up to 1. Each part itself updates as a single prior would.";
        y += wrapped_px(f, Vec2::new(x, y), w, rule, lay.small, pal::TEXT) + 8.0;
        if s.n > 0.0 {
            let (more, less, r) = if ratio >= 1.0 { (2, 1, ratio) } else { (1, 2, 1.0 / ratio) };
            let times = if r < 1e4 { num_sig(r, 3) } else { format!("${}$", num_sig(r, 2)) };
            let said = format!("Part {more} made these {} {} {times} times as probable as part {less}.", num_count(s.n.round() as u64), pair.noun());
            if y + wrapped_px_height(f, w, &said, lay.small) < lay.lens.1.y - 4.0 {
                wrapped_px(f, Vec2::new(x, y), w, &said, lay.small, pal::TEXT);
            }
        }
    }
}

/// Dots at (x, y) in a chart's units, each seen as much as its third number says (0 to
/// 1), in dot batch `k`: one for each place in every frame (None, and anything beyond
/// the chart, unseen at its corner), so that the batch keeps its count while dots fade
/// in where they are.
fn faded_dots(f: &mut Frame, p: &Plot, k: u8, pts: &[Option<(f64, f64, f32)>], size: f32, color: Color) {
    let (lo, hi) = p.rect;
    let placed: Vec<(Vec3, Color)> = pts
        .iter()
        .map(|pt| {
            let (at, seen) = pt.map_or((Vec2::NAN, 0.0), |(x, y, s)| (p.at(x, y), s));
            let inside = at.is_finite() && plot::within(at, p.rect, 0.5);
            let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
            (f.hud(at), color.a(color.0[3] as f32 / 255.0 * if inside { seen.clamp(0.0, 1.0) } else { 0.0 }))
        })
        .collect();
    let batch = plot::dot_batch(f, k);
    for (at, c) in placed {
        batch.push(at, size, c);
    }
}

/// Two dots in their own colours on a chart, in the lens's dot batch.
fn q_dots(f: &mut Frame, p: &Plot, pts: &[(f64, f64)], colors: [Color; 2]) {
    for (k, pt) in pts.iter().enumerate() {
        let at = p.at(pt.0, pt.1);
        let seen = at.is_finite() && plot::within(at, p.rect, 0.5);
        let q = f.hud(if at.is_finite() { at.max(p.rect.0).min(p.rect.1) } else { p.rect.0 });
        plot::dot_batch(f, D_LENS).push(q, 9.0, if seen { colors[k % 2] } else { Color::CLEAR });
    }
}

// ----- the lens: much data --------------------------------------------------------------------------------

impl ConjugateScene {
    /// The gap now, with the prior chosen and with a flat one (kept while nothing
    /// changes).
    fn gap_now(&mut self) -> (Option<f64>, Option<f64>) {
        let pair = self.pair;
        let i = pair.index();
        let run = &self.runs[i];
        let prior = self.priors[i];
        let mut key: Vec<u64> = vec![i as u64, run.seed, run.seen() as u64, prior.worth.to_bits()];
        key.extend(prior.mean.map(f64::to_bits));
        key.extend(run.truth.map(f64::to_bits));
        if self.gap_cache.0 != key {
            let s = run.summary(pair);
            let value = large_sample_bell(pair, &s).map(|(m, sd)| {
                let mine = cdf_gap(&law(&update(pair, &conj(pair, &prior), &s)), m, sd);
                let flat = flat_posterior(pair, &s).map_or(f64::NAN, |l| cdf_gap(&l, m, sd));
                (mine, flat)
            });
            self.gap_cache = (key, value);
        }
        match self.gap_cache.1 {
            Some((a, b)) => (a.is_finite().then_some(a), b.is_finite().then_some(b)),
            None => (None, None),
        }
    }

    /// The close-up of the posterior and the large-sample bell, in the bell's own units:
    /// across, the distance from its centre θ̂ in its standard deviations s, so that the
    /// bell is the standard one and stays put while the data narrow both.
    fn close_up(&mut self, f: &mut Frame, lay: &Layout, rect: Rect, v: &Shown, bell: Option<(f64, f64)>) {
        let pair = self.pair;
        let post = law(&conj(pair, &v.post[0]));
        let (m, sd) = bell.unwrap_or((0.0, 1.0));
        let p = Plot::new(rect, [-5.0, 5.0], [0.0, 0.9]);
        if p.tiny() {
            return;
        }
        let title = if lay.narrow { "close up: posterior and bell" } else { "close up: the posterior (yellow) and the bell (orange)" };
        p.title(f, title, lay.text);
        let seen = v.bell_seen as f32;
        let z = |x: f64| post.density(m + x * sd) * sd;
        p.area(f, -5.0, 5.0, 0.0, 200, ESTIMATE.a(0.14 * seen), z);
        let bell = (seen > 0.5).then_some(());
        p.density(f, LENS, z, None, 2.4, ESTIMATE.a(seen), ESTIMATE);
        p.density(f, LENS, st::normal_pdf, None, 1.6, OTHER.a(seen), OTHER);
        p.density(f, LENS, |_| 0.0, None, 1.0, Color::CLEAR, Color::CLEAR);
        if bell.is_some() {
            let labels = vec![
                Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, "posterior", ESTIMATE).key("post"),
                Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 24.0), Align2::RIGHT_TOP, r"bell $N(\hat\theta, s^2)$, $s^2 = 1/(nI)$", OTHER).key("bell"),
            ];
            let moving = self.look.labels[L_LENS].place(f, p.rect, lay.small, LEADERS, labels);
            self.look.moving |= moving;
        }
        let name = if lay.narrow { r"$(\theta - \hat\theta)/s$" } else { r"$(\theta - \hat\theta)/s$: from the estimate, in the bell's standard deviations" };
        self.look.axes[A_LENS_X].x(f, &p, p.x, name, lay.small);
        self.look.axes[A_LENS_Y].y(f, &p, p.y, "", lay.small);
    }

    fn draw_much(&mut self, f: &mut Frame, lay: &Layout) {
        let pair = self.pair;
        let v = shown_from(&self.look.view);
        let (upper, words_y, lower) = Self::lens_charts(lay, 0.5, 4.0 * lay.small + 18.0);
        hud_panel(f, lay.lens.0, lay.lens.1);
        let bell = (v.bell_seen > 0.0).then_some(v.bell);
        // (a lens too short for two charts keeps the gaps' chart, the close-up being the
        // main chart's bell seen nearer)
        let short = lower.0.x < 0.0;
        let gaps_rect = if short { upper } else { lower };
        if !short {
            self.close_up(f, lay, upper, &v, bell);
        }
        let (mine, flat) = self.gap_now();
        let x = lay.lens.0.x + 12.0;
        let w = lay.lens.1.x - lay.lens.0.x - 24.0;
        let n = self.run().seen();
        let words = match (bell, mine) {
            (Some(_), Some(g)) => {
                let flat = match (pair, flat) {
                    (Pair::Bell, _) => " With a flat prior the posterior is this bell exactly.".to_string(),
                    (_, Some(fg)) => format!(" With a flat prior: {}.", num_sig(fg, 2)),
                    _ => String::new(),
                };
                let what = if pair == Pair::Die { r" (for $p_1$)" } else { "" };
                format!(r"After {} observations the largest gap between their cumulative curves{what} is {}.{flat} The bell: centred at the estimate $\hat\theta$ that makes the data most probable, variance $1/(n I(\hat\theta))$.", num_count(n), num_sig(g, 2))
            }
            _ => "No bell yet: with no data, or with the estimate at an end of its range (every toss alike, no events at all, a face never or always seen), the bell has no width.".to_string(),
        };
        if words_y + wrapped_px_height(f, w, &words, lay.small) < lay.lens.1.y - 2.0 {
            wrapped_px(f, Vec2::new(x, words_y), w, &words, lay.small, pal::TEXT);
        }
        // the gaps against n, as measured on this run's data
        let q = Plot::new(gaps_rect, [0.0, 3.35], [-4.0, 0.0]);
        if q.tiny() {
            return;
        }
        q.title(f, "the largest gap against the number of observations", if short { lay.text } else { lay.small });
        // (every check the run will reach is measured as it starts; each is shown, where
        // it is, once the values arriving reach it, and the lines grow to it)
        let arrived = self.run().arrived;
        let mut mine_pts = Vec::with_capacity(CHECKS.len());
        let mut flat_pts = Vec::with_capacity(CHECKS.len());
        for &c in &CHECKS {
            let lx = (c as f64).log10();
            let seen = ((arrived - c as f64 + 1.0).clamp(0.0, 1.0)) as f32;
            let g = |flat: bool| self.gaps.at(c, flat).map(|g| (lx, g.max(1e-9).log10(), seen));
            mine_pts.push(g(false));
            flat_pts.push(if pair == Pair::Bell { None } else { g(true) });
        }
        let reach = |pts: &[Option<(f64, f64, f32)>]| -> (Vec<(f64, f64)>, f64) {
            let line: Vec<(f64, f64)> = pts.iter().flatten().map(|p| (p.0, p.1)).collect();
            // how far along the line the values have come: whole points, and the way to
            // the next in log n
            let whole = line.iter().filter(|p| 10f64.powf(p.0) <= arrived + 1e-9).count();
            let part = match (whole.checked_sub(1).and_then(|i| line.get(i)), line.get(whole)) {
                (Some(a), Some(b)) => ((arrived.max(1.0).log10() - a.0) / (b.0 - a.0)).clamp(0.0, 1.0),
                _ => 0.0,
            };
            (line, whole as f64 - 1.0 + part)
        };
        let ((lm, um), (lf, uf)) = (reach(&mine_pts), reach(&flat_pts));
        q.reveal(f, LOW, &lm, um, false, 200, 1.6, ESTIMATE.a(0.8));
        q.reveal(f, LOW + 1, &lf, uf, false, 200, 1.6, ALL_AT_ONCE.a(0.7));
        faded_dots(f, &q, D_GAPS, &mine_pts, 7.0, ESTIMATE);
        faded_dots(f, &q, D_FLAT, &flat_pts, 7.0, ALL_AT_ONCE);
        // (the lines' tips, where the labels go: they move along the lines as they grow)
        let tip = |line: &[(f64, f64)], upto: f64| -> Option<(f64, f64)> {
            if line.is_empty() || upto < 0.0 {
                return None;
            }
            let i = (upto.floor() as usize).min(line.len() - 1);
            let j = (i + 1).min(line.len() - 1);
            let t = (upto - i as f64).clamp(0.0, 1.0);
            Some((line[i].0 + (line[j].0 - line[i].0) * t, line[i].1 + (line[j].1 - line[i].1) * t))
        };
        let (lm, lf) = (tip(&lm, um).into_iter().collect::<Vec<_>>(), tip(&lf, uf).into_iter().collect::<Vec<_>>());
        self.look.axes[A_LOW_X].log_x(f, &q, q.x, r"observations $n$", lay.small);
        self.look.axes[A_LOW_Y].log_y(f, &q, q.y, "gap", lay.small);
        let mut labels = Vec::new();
        if let Some(&(lx, ly)) = lm.last() {
            let at = q.at(lx, ly);
            labels.push(Label::new(at + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, "with this prior", ESTIMATE).or(at + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM).leader(at).key("mine"));
        }
        if let Some(&(lx, ly)) = lf.last() {
            let at = q.at(lx, ly);
            labels.push(Label::new(at + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP, "with a flat prior", ALL_AT_ONCE).or(at + Vec2::new(8.0, 6.0), Align2::LEFT_TOP).leader(at).key("flat"));
        }
        let moving = self.look.labels[L_LENS2].place(f, q.rect, lay.small, LEADERS, labels);
        self.look.moving |= moving;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene as an experiment sets it up, its values all arrived.
    fn run(k: usize) -> ConjugateScene {
        let mut s = ConjugateScene::create();
        s.set_up(k);
        let i = s.pair.index();
        s.runs[i].finish();
        s
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn rel(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-300)
    }

    /// Beliefs and data of a pair for the tests of the arithmetic: a weak, a middling and
    /// a strong prior, with no data, a few and many.
    fn cases(pair: Pair) -> Vec<(Belief, Vec<f64>)> {
        let mean = match pair {
            Pair::Coin => [0.3, 0.0, 0.0],
            Pair::Counts => [2.5, 0.0, 0.0],
            Pair::Waits => [1.7, 0.0, 0.0],
            Pair::Bell => [-0.4, 0.0, 0.0],
            Pair::Die => [0.2, 0.5, 0.3],
        };
        [(0.5, 0), (3.0, 7), (40.0, 60)]
            .into_iter()
            .enumerate()
            .map(|(k, (worth, n))| {
                let mut run = Run::new(70 + k as u64, pair.truth0());
                run.ask(pair, n);
                (Belief { worth, mean }, run.values)
            })
            .collect()
    }

    /// The parameters of a conjugate law, as numbers.
    fn numbers(c: &Conj) -> Vec<f64> {
        match c {
            Conj::Beta(p) => vec![p.a, p.b],
            Conj::Gamma(g) => vec![g.shape, g.rate],
            Conj::Normal(n) => vec![n.mean, n.variance],
            Conj::Dir(d) => d.alpha.clone(),
        }
    }

    /// The likelihood of the data at θ, as the pair's model has it (in logarithms).
    fn ln_likelihood(pair: Pair, values: &[f64], theta: f64) -> f64 {
        values
            .iter()
            .map(|&x| match pair {
                Pair::Coin => Law::ln_density(&Dist::Bernoulli { p: theta }, x),
                Pair::Counts => Law::ln_density(&Dist::Poisson { mean: theta }, x),
                Pair::Waits => Law::ln_density(&Dist::Exponential { rate: theta }, x),
                Pair::Bell => Law::ln_density(&Dist::Normal { mean: theta, sd: SIGMA }, x),
                Pair::Die => f64::NAN,
            })
            .sum()
    }

    /// Where θ lives, for an integral over it.
    fn theta_support(pair: Pair) -> (f64, f64) {
        match pair {
            Pair::Coin => (0.0, 1.0),
            Pair::Bell => (f64::NEG_INFINITY, f64::INFINITY),
            _ => (0.0, f64::INFINITY),
        }
    }

    const ONE: [Pair; 4] = [Pair::Coin, Pair::Counts, Pair::Waits, Pair::Bell];

    #[test]
    fn the_librarys_update_is_pooling_imagined_and_real_observations() {
        for pair in Pair::ALL {
            for (b, values) in cases(pair) {
                let s = Summary::of(pair, &values);
                let c = conj(pair, &b);
                let back = belief_of(pair, &c);
                assert!(rel(back.worth, b.worth, 1e-12) && (0..3).all(|k| close(back.mean[k], b.mean[k], 1e-12)), "{pair:?}: {back:?}");
                // the library's posterior is the pooled belief, ν + n observations averaging
                // (νm + total)/(ν + n)
                let post = belief_of(pair, &update(pair, &c, &s));
                let pooled = b.after(&s);
                assert!(rel(post.worth, pooled.worth, 1e-12), "{pair:?}");
                for k in 0..if pair == Pair::Die { 3 } else { 1 } {
                    assert!(close(post.mean[k], pooled.mean[k], 1e-12), "{pair:?} {k}: {} {}", post.mean[k], pooled.mean[k]);
                }
                // and in χ and ν: χ gains the total of T, ν the number
                assert!(close(pooled.chi(0), b.chi(0) + s.total[0], 1e-9) && close(pooled.worth, b.worth + s.n, 1e-12));
            }
        }
        // what the panel says of each pair's update, in its own parameters
        let s = Summary { n: 10.0, total: [7.0, 0.0, 0.0] };
        assert_eq!(numbers(&update(Pair::Coin, &Conj::Beta(BetaPrior { a: 2.0, b: 3.0 }), &s)), [9.0, 6.0]);
        assert_eq!(numbers(&update(Pair::Counts, &Conj::Gamma(GammaPrior { shape: 2.0, rate: 3.0 }), &s)), [9.0, 13.0]);
        assert_eq!(numbers(&update(Pair::Waits, &Conj::Gamma(GammaPrior { shape: 2.0, rate: 3.0 }), &s)), [12.0, 10.0]);
        let bell = numbers(&update(Pair::Bell, &Conj::Normal(NormalPrior { mean: 0.0, variance: 0.25 }), &s));
        assert!(close(bell[1], 1.0 / (4.0 + 10.0), 1e-15) && close(bell[0], 7.0 / 14.0, 1e-15));
    }

    #[test]
    fn each_prior_is_the_conjugate_form_in_the_natural_parameter() {
        // ln prior(θ) + ln |dθ/dη| − (ηχ − νA(η)) is the same at every θ: the prior is
        // proportional to e^{ηχ − νA(η)} as a density over η, with the library's η and A
        let family = |pair: Pair| match pair {
            Pair::Coin => laws::Family::Bernoulli,
            Pair::Counts => laws::Family::Poisson,
            Pair::Waits => laws::Family::Exponential,
            Pair::Bell => laws::Family::NormalKnownVariance { variance: SIGMA * SIGMA },
            Pair::Die => laws::Family::Categorical { k: 3 },
        };
        for pair in ONE {
            let fam = family(pair);
            for (b, _) in cases(pair) {
                let prior = law(&conj(pair, &b));
                let gap = |theta: f64| {
                    let eta = fam.natural(&[theta])[0];
                    let jacobian = match pair {
                        Pair::Coin => theta * (1.0 - theta),
                        Pair::Counts => theta,
                        Pair::Waits => 1.0,
                        _ => SIGMA * SIGMA,
                    };
                    prior.ln_density(theta) + jacobian.ln() - (eta * b.chi(0) - b.worth * fam.log_normaliser(&[eta]))
                };
                let thetas: &[f64] = match pair {
                    Pair::Coin => &[0.05, 0.3, 0.5, 0.9],
                    Pair::Bell => &[-2.0, 0.0, 0.7, 3.0],
                    _ => &[0.2, 1.0, 2.5, 6.0],
                };
                let first = gap(thetas[0]);
                for &t in thetas {
                    assert!(close(gap(t), first, 1e-9 * first.abs().max(1.0)), "{pair:?} {b:?} at {t}: {} against {first}", gap(t));
                }
            }
        }
        // the die: the Dirichlet over (p₁, p₂), whose Jacobian from (η₁, η₂) is p₁p₂p₃
        let fam = family(Pair::Die);
        for (b, _) in cases(Pair::Die) {
            let Conj::Dir(d) = conj(Pair::Die, &b) else { panic!() };
            let gap = |p: [f64; 3]| {
                let eta = fam.natural(&p);
                d.ln_density(&p) + (p[0] * p[1] * p[2]).ln() - (eta[0] * b.chi(0) + eta[1] * b.chi(1) - b.worth * fam.log_normaliser(&eta))
            };
            let first = gap([0.2, 0.3, 0.5]);
            for p in [[0.6, 0.3, 0.1], [0.1, 0.1, 0.8], [1.0 / 3.0; 3]] {
                assert!(close(gap(p), first, 1e-9 * first.abs().max(1.0)), "{b:?} at {p:?}");
            }
        }
    }

    #[test]
    fn under_each_prior_the_mean_of_t_is_expected_to_be_its_average() {
        // E[mean of T] = χ/ν: the coin's p, the counts' λ, the waits' 1/λ (the mean wait),
        // the bell's μ, the die's chances
        for pair in ONE {
            for (b, _) in cases(pair) {
                let prior = law(&conj(pair, &b));
                let m = laws::expect(&prior, |t| if pair == Pair::Waits { 1.0 / t } else { t });
                assert!(close(m, b.mean[0], 1e-9 * b.mean[0].abs().max(1.0)), "{pair:?} {b:?}: {m}");
            }
        }
        for (b, _) in cases(Pair::Die) {
            let Conj::Dir(d) = conj(Pair::Die, &b) else { panic!() };
            for k in 0..3 {
                let m = laws::expect(&d.marginal(k), |p| p);
                assert!(close(m, b.mean[k], 1e-7), "{b:?} {k}: {m}");
            }
        }
    }

    #[test]
    fn bayes_rule_by_quadrature_gives_each_posterior() {
        // prior × likelihood, its integral found numerically, divided out: the library's
        // posterior at every θ
        for pair in ONE {
            for (b, values) in cases(pair).into_iter().skip(1) {
                let s = Summary::of(pair, &values);
                let prior = law(&conj(pair, &b));
                let post = law(&update(pair, &conj(pair, &b), &s));
                // (scaled by the likelihood at the posterior's mean, so nothing underflows)
                let centre = ln_likelihood(pair, &values, Law::mean(&post).unwrap());
                let product = |t: f64| prior.density(t) * (ln_likelihood(pair, &values, t) - centre).exp();
                let (lo, hi) = theta_support(pair);
                let mut cuts = vec![lo];
                for q in [1e-6, 0.25, 0.5, 0.75, 1.0 - 1e-6] {
                    cuts.push(Law::quantile(&post, q));
                }
                cuts.push(hi);
                let total = laws::integrate_pieces(product, &cuts);
                for q in [0.1, 0.4, 0.6, 0.95] {
                    let t = Law::quantile(&post, q);
                    assert!(rel(product(t) / total, post.density(t), 1e-7), "{pair:?} {b:?} at {t}: {} {}", product(t) / total, post.density(t));
                }
            }
        }
        // the die: prior × likelihood over the posterior is the same at every point
        for (b, values) in cases(Pair::Die).into_iter().skip(1) {
            let s = Summary::of(Pair::Die, &values);
            let (Conj::Dir(prior), Conj::Dir(post)) = (conj(Pair::Die, &b), update(Pair::Die, &conj(Pair::Die, &b), &s)) else { panic!() };
            let ratio = |p: [f64; 3]| prior.ln_density(&p) + (0..3).map(|k| s.total[k] * p[k].ln()).sum::<f64>() - post.ln_density(&p);
            let first = ratio([0.3, 0.3, 0.4]);
            for p in [[0.5, 0.2, 0.3], [0.1, 0.8, 0.1]] {
                assert!(close(ratio(p), first, 1e-9 * first.abs().max(1.0)));
            }
        }
    }

    #[test]
    fn the_prediction_is_the_likelihood_averaged_over_the_posterior_and_wider() {
        for pair in Pair::ALL {
            for (b, values) in cases(pair) {
                let s = Summary::of(pair, &values);
                let after = b.after(&s);
                let c = update(pair, &conj(pair, &b), &s);
                let pred = predict(pair, &c);
                let theta = law(&c);
                let one = |t: f64, x: f64| match pair {
                    Pair::Coin | Pair::Die => Law::density(&Dist::Binomial { n: NEXT, p: t }, x),
                    Pair::Counts => Law::density(&Dist::Poisson { mean: t }, x),
                    Pair::Waits => Law::density(&Dist::Exponential { rate: t }, x),
                    Pair::Bell => Law::density(&Dist::Normal { mean: t, sd: SIGMA }, x),
                };
                let xs: &[f64] = match pair {
                    Pair::Coin | Pair::Die => &[0.0, 3.0, 7.0, 10.0],
                    Pair::Counts => &[0.0, 2.0, 5.0, 11.0],
                    Pair::Waits => &[0.1, 1.0, 4.0, 15.0],
                    Pair::Bell => &[-2.0, 0.0, 1.0, 3.5],
                };
                for &x in xs {
                    let by_parts = laws::expect(&theta, |t| one(t, x));
                    assert!(rel(by_parts, pred.density(x), 1e-8), "{pair:?} {b:?} at {x}: {by_parts} {}", pred.density(x));
                }
                // the same mean as the plug-in at the pooled average, and wider by a factor
                // that depends only on ν + n
                let plug = plug_in(pair, &after);
                let (mp, mq) = (Law::mean(&pred).unwrap(), Law::mean(&plug).unwrap());
                assert!(rel(mp, mq, 1e-10), "{pair:?}: means {mp} {mq}");
                let r = variance_ratio(pair, after.worth);
                match (Law::variance(&pred), Law::variance(&plug)) {
                    (Some(vp), Some(vq)) => assert!(rel(vp / vq, r, 1e-10) && r > 1.0, "{pair:?}: {} {r}", vp / vq),
                    (None, _) => assert!(pair == Pair::Waits && after.worth <= 1.0 && r.is_infinite()),
                    _ => panic!("{pair:?}"),
                }
            }
        }
        // for a single toss the prediction is the plug-in at the posterior's mean, exactly
        let c = BetaPrior { a: 3.5, b: 1.25 };
        assert!(close(c.predictive(1).density(1.0), c.a / (c.a + c.b), 1e-14));
    }

    #[test]
    fn a_bell_whose_spread_is_unknown_too_predicts_students_t() {
        // the prior worth ν and the values: Student's t with ν + n degrees of freedom, the
        // average of bells whose variance the normal–inverse-gamma's posterior spreads out
        let prior = Belief::one(3.0, 0.5);
        let mut run = Run::new(4, [1.0, 0.0, 0.0]);
        run.ask(Pair::Bell, 6);
        let t = bell_unknown_spread(&prior, &run.values);
        assert!(close(t.df, 9.0, 1e-12));
        let n = 6.0;
        let mean = run.values.iter().sum::<f64>() / n;
        let ss: f64 = run.values.iter().map(|x| (x - mean).powi(2)).sum();
        let nig = NormalInverseGamma { mean: 0.5, kappa: 3.0, shape: 1.5, scale: 1.5 }.posterior(n, mean, ss);
        let ig = nig.variance_marginal();
        for x in [-1.0, 0.8, 3.0] {
            let v = |s2: f64| s2 * (1.0 + 1.0 / nig.kappa);
            let by_parts = laws::expect(&ig, |s2| st::normal_pdf((x - nig.mean) / v(s2).sqrt()) / v(s2).sqrt());
            assert!(rel(by_parts, t.density(x), 1e-8), "{x}");
        }
        // with no values: as many degrees of freedom as the prior's worth
        assert!(close(bell_unknown_spread(&prior, &[]).df, 3.0, 1e-12));
    }

    #[test]
    fn the_weights_of_two_humps_are_how_probable_each_made_the_data() {
        for pair in ONE {
            let parts = pair.humps0();
            for (_, values) in cases(pair).into_iter().skip(1) {
                let s = Summary::of(pair, &values);
                let w = mixture_weights(pair, [0.5, 0.5], &parts, &s);
                assert!(close(w[0] + w[1], 1.0, 1e-12));
                // by quadrature: each part's prior times the likelihood, integrated
                let centre = ln_likelihood(pair, &values, law(&conj(pair, &parts[0].after(&s))).mean().unwrap());
                let (lo, hi) = theta_support(pair);
                let evidence: Vec<f64> = parts
                    .iter()
                    .map(|b| {
                        let prior = law(&conj(pair, b));
                        let post = law(&conj(pair, &b.after(&s)));
                        let mut cuts = vec![lo];
                        for q in [1e-7, 0.5, 1.0 - 1e-7] {
                            cuts.push(Law::quantile(&post, q));
                        }
                        cuts.push(hi);
                        laws::integrate_pieces(|t| prior.density(t) * (ln_likelihood(pair, &values, t) - centre).exp(), &cuts)
                    })
                    .collect();
                let by_parts = evidence[1] / (evidence[0] + evidence[1]);
                assert!(close(w[1], by_parts, 1e-7), "{pair:?}: {} {by_parts}", w[1]);
                // the posterior of the mixture is the mixture of the posteriors, so weighted
                let post: Vec<AnyLaw> = parts.iter().map(|b| law(&conj(pair, &b.after(&s)))).collect();
                let priors: Vec<AnyLaw> = parts.iter().map(|b| law(&conj(pair, b))).collect();
                let t = post[1].mean().unwrap();
                let mixed = w[0] * post[0].density(t) + w[1] * post[1].density(t);
                let direct = 0.5 * (priors[0].density(t) + priors[1].density(t)) * (ln_likelihood(pair, &values, t) - centre).exp() / (0.5 * (evidence[0] + evidence[1]));
                assert!(rel(mixed, direct, 1e-6), "{pair:?}: {mixed} {direct}");
            }
        }
        // the die's, against the Dirichlet-multinomial probability of the counts, directly
        let parts = Pair::Die.humps0();
        let counts = [3.0, 1.0, 6.0];
        let s = Summary { n: 10.0, total: counts };
        let ln_dm = |b: &Belief| {
            let a: Vec<f64> = (0..3).map(|k| b.worth * b.mean[k]).collect();
            let a0: f64 = a.iter().sum();
            st::ln_gamma(a0) - st::ln_gamma(a0 + 10.0) + (0..3).map(|k| st::ln_gamma(a[k] + counts[k]) - st::ln_gamma(a[k])).sum::<f64>()
        };
        let w = mixture_weights(Pair::Die, [0.5, 0.5], &parts, &s);
        let direct = 1.0 / (1.0 + (ln_dm(&parts[0]) - ln_dm(&parts[1])).exp());
        assert!(close(w[1], direct, 1e-12));
    }

    #[test]
    fn order_and_batching_do_not_matter() {
        for pair in Pair::ALL {
            for (b, values) in cases(pair).into_iter().skip(1) {
                let c = conj(pair, &b);
                let all = numbers(&update(pair, &c, &Summary::of(pair, &values)));
                // one at a time, each posterior the next one's prior
                let mut one = c.clone();
                for x in &values {
                    one = update(pair, &one, &Summary::of(pair, &[*x]));
                }
                // the other way round
                let mut back = c.clone();
                for x in values.iter().rev() {
                    back = update(pair, &back, &Summary::of(pair, &[*x]));
                }
                // in batches of five, and two summaries joined
                let mut batches = c.clone();
                for chunk in values.chunks(5) {
                    batches = update(pair, &batches, &Summary::of(pair, chunk));
                }
                let half = values.len() / 2;
                let joined = numbers(&update(pair, &c, &Summary::of(pair, &values[..half]).join(&Summary::of(pair, &values[half..]))));
                for other in [numbers(&one), numbers(&back), numbers(&batches), joined] {
                    for (a, o) in all.iter().zip(&other) {
                        assert!(rel(*a, *o, 1e-12), "{pair:?}: {all:?} {other:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_large_sample_bell_and_the_gap() {
        // centred at the estimate that makes the data most probable, variance 1/(n I)
        let s = |n: f64, t: f64| Summary { n, total: [t, 0.0, 0.0] };
        let (m, sd) = large_sample_bell(Pair::Coin, &s(50.0, 20.0)).unwrap();
        assert!(close(m, 0.4, 1e-15) && close(sd, (0.4 * 0.6 / 50.0f64).sqrt(), 1e-14));
        let (m, sd) = large_sample_bell(Pair::Counts, &s(20.0, 50.0)).unwrap();
        assert!(close(m, 2.5, 1e-15) && close(sd, (2.5 / 20.0f64).sqrt(), 1e-14));
        let (m, sd) = large_sample_bell(Pair::Waits, &s(20.0, 50.0)).unwrap();
        assert!(close(m, 0.4, 1e-15) && close(sd, 0.4 / 20.0f64.sqrt(), 1e-14));
        let (m, sd) = large_sample_bell(Pair::Bell, &s(25.0, 10.0)).unwrap();
        assert!(close(m, 0.4, 1e-15) && close(sd, 0.2, 1e-14));
        // none where every value is alike and the estimate is at an end
        assert!(large_sample_bell(Pair::Coin, &s(5.0, 5.0)).is_none() && large_sample_bell(Pair::Coin, &s(5.0, 0.0)).is_none());
        assert!(large_sample_bell(Pair::Counts, &s(5.0, 0.0)).is_none() && large_sample_bell(Pair::Bell, &s(0.0, 0.0)).is_none());
        // the gap is the library's largest gap between the cumulative curves
        for (l, m, sd) in [
            (AnyLaw::from(Dist::Beta { a: 9.0, b: 5.0 }), 0.7, 0.14),
            (Dist::Gamma { shape: 29.0, rate: 12.0 }.into(), 2.5, 0.5),
            (Dist::Beta { a: 716.0, b: 304.0 }.into(), 0.71, 0.0143),
        ] {
            let (lib, _) = laws::largest_cdf_gap(&l, &Dist::Normal { mean: m, sd });
            assert!(close(cdf_gap(&l, m, sd), lib, 1e-7), "{} {lib}", cdf_gap(&l, m, sd));
        }
        // the bell's own pair with a flat prior: the posterior is that bell exactly
        let s = s(16.0, 12.0);
        let (m, sd) = large_sample_bell(Pair::Bell, &s).unwrap();
        let flat = flat_posterior(Pair::Bell, &s).unwrap();
        assert!(cdf_gap(&flat, m, sd) < 1e-12);
    }

    // ----- the experiments --------------------------------------------------------------

    #[test]
    fn one_rule_five_pairs() {
        let s = run(0);
        assert_eq!((s.pair, s.lens, s.ghost), (Pair::Counts, Lens::Rule, false));
        let sm = s.run().summary(s.pair);
        assert_eq!((sm.n, sm.total[0]), (10.0, 25.0));
        let prior = conj(s.pair, &s.prior());
        assert_eq!(law_name(&prior), r"\mathrm{Gamma}(4, 2)");
        assert_eq!(law_name(&update(s.pair, &prior, &sm)), r"\mathrm{Gamma}(29, 12)");
        assert_eq!(s.run().truth[0], 3.0);
        // the head says the same
        let (l1, _) = s.head_lines();
        assert!(l1.contains(r"\mathrm{Gamma}(29, 12)") && l1.contains("10 counts totalling 25"), "{l1}");
    }

    #[test]
    fn how_much_is_the_prior_worth() {
        let s = run(1);
        assert_eq!((s.pair, s.lens), (Pair::Coin, Lens::Rule));
        let sm = s.run().summary(s.pair);
        assert_eq!((sm.n, sm.total[0]), (10.0, 7.0));
        let prior = conj(s.pair, &s.prior());
        assert_eq!(law_name(&prior), r"\mathrm{Beta}(3, 7)");
        assert_eq!(law_name(&update(s.pair, &prior, &sm)), r"\mathrm{Beta}(10, 10)");
        assert_eq!(num(s.prior().after(&sm).mean[0], 2), "0.50");
        for (worth, said) in [(1.0, "0.66"), (100.0, "0.34")] {
            let b = Belief { worth, ..s.prior() };
            assert_eq!(num(b.after(&sm).mean[0], 2), said);
            // the balance point is the posterior's mean, as the library has it
            let Conj::Beta(q) = update(s.pair, &conj(s.pair, &b), &sm) else { panic!() };
            assert!(close(q.a / (q.a + q.b), b.after(&sm).mean[0], 1e-14));
        }
    }

    #[test]
    fn predicting_the_next_value() {
        let s = run(2);
        assert_eq!((s.pair, s.lens), (Pair::Counts, Lens::Next));
        let sm = s.run().summary(s.pair);
        assert_eq!((sm.n, sm.total[0]), (5.0, 17.0));
        let prior = conj(s.pair, &s.prior());
        assert_eq!(law_name(&prior), r"\mathrm{Gamma}(3, 1)");
        let after = s.prior().after(&sm);
        let pred = predict(s.pair, &update(s.pair, &prior, &sm));
        let plug = plug_in(s.pair, &after);
        assert_eq!(num(Law::mean(&plug).unwrap(), 2), "3.33");
        assert_eq!(num(Law::mean(&pred).unwrap(), 2), "3.33");
        let (vp, vq) = (Law::variance(&pred).unwrap(), Law::variance(&plug).unwrap());
        assert_eq!((num(vp, 2), num(vq, 2)), ("3.89".to_string(), "3.33".to_string()));
        assert!(close(vp / vq, 1.0 + 1.0 / 6.0, 1e-12) && after.worth == 6.0);
        // more probability at 0 and 1 and at every count from 6 on, less from 2 to 5
        for k in 0..=40 {
            let (p, q) = (pred.density(k as f64), plug.density(k as f64));
            assert_eq!(p > q, !(2..=5).contains(&k), "{k}: {p} against {q}");
        }
        assert!(Law::survival(&pred, 7.0) > Law::survival(&plug, 7.0));
        // a hundred more counts: the factor is 1.01
        let mut more = s.runs[s.pair.index()].clone();
        more.ask(s.pair, 100);
        more.finish();
        let worth = s.prior().after(&more.summary(s.pair)).worth;
        assert_eq!(worth, 106.0);
        assert_eq!(num(variance_ratio(s.pair, worth), 2), "1.01");
    }

    #[test]
    fn a_belief_with_two_humps() {
        let s = run(3);
        assert_eq!((s.pair, s.lens), (Pair::Coin, Lens::Humps));
        assert!(s.two());
        let (parts, w) = s.parts();
        assert_eq!(w, [0.5, 0.5]);
        assert_eq!((law_name(&conj(s.pair, &parts[0])), law_name(&conj(s.pair, &parts[1]))), (r"\mathrm{Beta}(4, 16)".to_string(), r"\mathrm{Beta}(16, 4)".to_string()));
        let at = |n: usize| {
            let sm = Summary::of(s.pair, &s.run().values[..n]);
            let l = [0, 1].map(|k| ln_evidence(s.pair, &conj(s.pair, &parts[k]), &sm));
            (sm.total[0], mixture_weights(s.pair, w, &parts, &sm), (l[1] - l[0]).exp())
        };
        let (heads, w10, ratio) = at(10);
        assert_eq!((heads, num(w10[1], 2), num_sig(ratio, 2)), (6.0, "0.85".to_string(), "5.8".to_string()));
        let (heads, w40, _) = at(40);
        assert_eq!((heads, num(w40[1], 3)), (28.0, "0.999".to_string()));
        assert_eq!(s.run().values.len(), 40);
        // a beta has at most one hump: on a fine grid, at most one point higher than both
        // its neighbours, for shapes below, at and above 1
        for a in [0.5, 1.0, 2.0, 7.0] {
            for b in [0.5, 1.0, 3.0, 20.0] {
                let d: Vec<f64> = (1..2000).map(|i| Law::density(&Dist::Beta { a, b }, i as f64 / 2000.0)).collect();
                let humps = d.windows(3).filter(|w| w[1] > w[0] && w[1] > w[2]).count();
                assert!(humps <= 1, "{a} {b}: {humps}");
            }
        }
        // and the mixture of the two has two
        let mix = |p: f64| 0.5 * Law::density(&Dist::Beta { a: 4.0, b: 16.0 }, p) + 0.5 * Law::density(&Dist::Beta { a: 16.0, b: 4.0 }, p);
        let d: Vec<f64> = (1..2000).map(|i| mix(i as f64 / 2000.0)).collect();
        assert_eq!(d.windows(3).filter(|w| w[1] > w[0] && w[1] > w[2]).count(), 2);
    }

    #[test]
    fn a_thousand_observations() {
        let s = run(4);
        assert_eq!((s.pair, s.lens), (Pair::Coin, Lens::Much));
        assert_eq!(law_name(&conj(s.pair, &s.prior())), r"\mathrm{Beta}(6, 14)");
        assert_eq!(s.run().values.len(), 1000);
        let mut g = Gaps::default();
        assert!(!g.measure(s.pair, &s.prior(), s.run(), None));
        let said = |n: usize, flat: bool| num_sig(g.at(n, flat).unwrap(), 2);
        assert_eq!([said(10, false), said(100, false), said(1000, false)], ["0.75", "0.63", "0.22"]);
        assert_eq!([said(10, true), said(100, true), said(1000, true)], ["0.084", "0.033", "0.0079"]);
        // the information of one toss is the library's 1/(p(1 − p))
        assert!(close(Model::Bernoulli.fisher(0.7), 1.0 / 0.21, 1e-12));
    }

    #[test]
    fn one_at_a_time_or_all_at_once() {
        let mut s = ConjugateScene::create();
        s.set_up(5);
        assert_eq!((s.pair, s.lens, s.ghost), (Pair::Bell, Lens::Rule, true));
        // the replay: the values arrive one at a time, each posterior kept for the fan
        let i = s.pair.index();
        for _ in 0..2000 {
            s.advance(1.0 / 60.0);
        }
        assert!(!s.run().busy() && s.run().seen() == 20);
        assert_eq!(s.fan.len(), 20);
        let all = s.prior().after(&s.run().summary(s.pair));
        let last = s.fan[19];
        assert!(close(last.worth, all.worth, 1e-12) && close(last.mean[0], all.mean[0], 1e-12));
        assert_eq!(law_name(&conj(s.pair, &all)), "N(1.004, 0.048)");
        // each posterior on the way is the last one updated by one value
        for k in 1..20 {
            let next = s.fan[k - 1].after(&Summary::of(s.pair, &s.runs[i].values[k..k + 1]));
            assert!(close(next.mean[0], s.fan[k].mean[0], 1e-12));
        }
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let s = ConjugateScene::create();
        let t = &TRIALS[OPENING];
        assert_eq!((s.pair, s.lens, s.run().values.len()), (t.pair, t.lens, t.count));
        // every caption's numbers come from these settings: the prior as its experiment set it
        for (k, t) in TRIALS.iter().enumerate() {
            let s = run(k);
            assert_eq!(s.prior(), Belief { worth: t.worth, mean: t.mean });
            assert_eq!(s.run().truth, t.truth);
        }
    }

    // ----- what must not break ----------------------------------------------------------------

    #[test]
    fn degenerate_settings_are_finite() {
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        for pair in Pair::ALL {
            let range = pair.mean_range();
            let means: Vec<[f64; 3]> = if pair == Pair::Die {
                vec![[0.96, 0.02, 0.02], [0.02, 0.02, 0.96], [1.0 / 3.0; 3]]
            } else {
                vec![[range[0], 0.0, 0.0], [range[1], 0.0, 0.0]]
            };
            // data: none; all alike (every toss heads, every count 0, ...); many
            let alike = match pair {
                Pair::Coin => vec![1.0; 30],
                Pair::Counts => vec![0.0; 30],
                Pair::Waits => vec![1e-9; 30],
                Pair::Bell => vec![50.0; 30],
                Pair::Die => vec![2.0; 30],
            };
            for mean in &means {
                for worth in WORTH {
                    for values in [Vec::new(), vec![alike[0]], alike.clone()] {
                        for lens in Lens::ALL {
                            let mut s = ConjugateScene::create();
                            s.pair = pair;
                            s.lens = lens;
                            let i = pair.index();
                            s.priors[i] = Belief { worth, mean: *mean };
                            s.humps[i] = [Belief { worth, mean: *mean }, Belief { worth, mean: pair.humps0()[1].mean }];
                            s.runs[i].values = values.clone();
                            s.runs[i].finish();
                            let goal = s.shown_goal();
                            let numbers = shown_numbers(&goal);
                            assert!(finite(&numbers), "{pair:?} {worth} {mean:?} {}: {numbers:?}", values.len());
                            let tops = s.tops_goal(&goal);
                            assert!(finite(&tops) && tops.iter().all(|t| *t > 0.0), "{pair:?}: {tops:?}");
                            let (l1, l2) = s.head_lines();
                            assert!(!l1.contains("NaN") && !l2.contains("NaN") && !l1.contains("inf"), "{l1} / {l2}");
                            let (a, b) = s.next_bars(&goal);
                            assert!(a.iter().chain(&b).all(|x| x.is_finite()));
                            let sm = s.run().summary(pair);
                            if let Some((m, sd)) = large_sample_bell(pair, &sm) {
                                assert!(m.is_finite() && sd > 0.0 && sd.is_finite());
                            }
                            let w = s.weight_path();
                            assert!(w.iter().all(|(_, w)| w[0].is_finite() && close(w[0] + w[1], 1.0, 1e-9)), "{pair:?}");
                            let (g, f) = s.gap_now();
                            assert!(g.is_none_or(f64::is_finite) && f.is_none_or(f64::is_finite));
                        }
                    }
                }
            }
        }
        // the gaps' measuring of a run whose values are all alike: none to measure, no panic
        let mut run = Run::new(1, [1.0, 0.0, 0.0]);
        run.ask(Pair::Coin, 30);
        run.finish();
        let mut g = Gaps::default();
        g.measure(Pair::Coin, &Belief::one(2.0, 0.5), &run, None);
        assert!(g.at(10, false).is_none() && g.at(10, true).is_none());
        // the triangle: a point's chances found again from where it is drawn, and kept
        // inside when dragged out of it
        let v = corners((Vec2::new(0.0, 0.0), Vec2::new(300.0, 260.0)));
        let p = [0.2, 0.5, 0.3];
        let back = off_triangle(&v, on_triangle(&v, p), 0.0);
        assert!((0..3).all(|k| close(back[k], p[k], 1e-5)), "{back:?}");
        let out = off_triangle(&v, Vec2::new(-500.0, 900.0), 0.02);
        assert!(out.iter().all(|x| *x >= 0.019) && close(out.iter().sum(), 1.0, 1e-12));
        assert!(half_level(&[1.0; 10]).is_none() && half_level(&[]).is_none());
        // every window, from a sliver to a wide one
        for size in [Vec2::new(240.0, 180.0), Vec2::new(390.0, 800.0), Vec2::new(1600.0, 1000.0), Vec2::new(3000.0, 300.0), Vec2::new(1.0, 1.0)] {
            let lay = Layout::of(size, 0.0);
            let rects = [lay.chart, lay.gauge, lay.strip, lay.lens];
            assert!(rects.iter().all(|r| r.0.is_finite() && r.1.is_finite() && r.1.x >= r.0.x && r.1.y >= r.0.y), "{size}");
        }
    }

    #[test]
    fn a_run_is_the_same_however_its_frames_fall() {
        let mut a = Run::new(9, [3.0, 0.0, 0.0]);
        a.ask(Pair::Counts, 500);
        let mut b = a.clone();
        let mut steps = 0;
        while a.busy() {
            a.advance(1.0 / 60.0);
            steps += 1;
        }
        while b.busy() {
            b.advance(1.0 / 144.0);
        }
        assert_eq!(a.values, b.values);
        assert_eq!(a.summary(Pair::Counts), b.summary(Pair::Counts));
        // 10 to 100 take about as long as 100 to 1000: a few seconds for 500
        assert!(steps > 60 && steps < 400, "{steps}");
        // and a value is the same whatever was asked for before it
        let mut c = Run::new(9, [3.0, 0.0, 0.0]);
        c.ask(Pair::Counts, 3);
        c.ask(Pair::Counts, 497);
        assert_eq!(a.values, c.values);
    }
}
