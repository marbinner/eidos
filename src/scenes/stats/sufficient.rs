//! Sufficient statistics: what a sample can forget about a parameter.
//!
//! Two samples, A and B, as strips of dots, each with its statistic written beside it;
//! their two likelihood curves, each divided by its own peak, on one chart, which are
//! one curve when the two statistics agree; and a third chart chosen by the lesson: the
//! orders of seven heads in ten tosses under two different coins, an estimate improved
//! by averaging it over all the samples that share the statistic, and a check of the
//! model made from what the statistic throws away. Seven models: tosses of a coin,
//! Poisson counts, exponential waits, a bell with its spread known, a bell with both
//! unknown, the uniform on 0 to θ (whose largest value alone is sufficient), and the
//! centre of a Cauchy curve, which has no summary short of the whole sorted sample.

use super::plot::{self, Axis, Bars, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, Law, NegativeBinomial};
use crate::math::stats::{ln_gamma, normal, unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "sufficient",
    title: "Sufficient statistics",
    group: TOGETHER,
    blurb: "What a sample can forget without losing anything about a parameter: one or two numbers that carry the whole likelihood, and the models for which no such numbers exist.",
    make: |_| Box::new(Sufficient::create()),
};

// ----- the models ------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Model {
    /// Tosses of a coin, heads (1) with chance p.
    Coin,
    /// Poisson counts of mean λ.
    Counts,
    /// Exponential waits of rate λ.
    Waits,
    /// A bell of spread 1, known; its centre μ the parameter.
    BellMean,
    /// A bell with its centre μ and its spread σ both parameters (drawn with σ = 1).
    Bell,
    /// Uniform from 0 to θ.
    Uniform,
    /// A Cauchy curve of width 1, its centre θ the parameter.
    Cauchy,
}

const MODELS: [Model; 7] = [Model::Coin, Model::Counts, Model::Waits, Model::BellMean, Model::Bell, Model::Uniform, Model::Cauchy];

/// The second coin of the lesson on orders (the first is the coin's own p, 0.3 as the
/// scene opens).
const ORDER_P: [f64; 2] = [0.3, 0.8];

impl Model {
    fn index(self) -> usize {
        MODELS.iter().position(|m| *m == self).unwrap_or(0)
    }

    /// Its button over the picture.
    fn tab(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Model::Coin, _) => "coin",
            (Model::Counts, _) => "counts",
            (Model::Waits, _) => "waits",
            (Model::BellMean, false) => r"bell, $\sigma$ known",
            (Model::BellMean, true) => r"bell $\mu$",
            (Model::Bell, false) => r"bell, $\mu$ and $\sigma$",
            (Model::Bell, true) => r"bell $\mu, \sigma$",
            (Model::Uniform, false) => r"uniform, 0 to $\theta$",
            (Model::Uniform, true) => "uniform",
            (Model::Cauchy, _) => "Cauchy",
        }
    }

    /// The model in a sentence, with its statistic.
    fn about(self) -> &'static str {
        match self {
            Model::Coin => r"Tosses of a coin that comes up heads with chance $p$. The likelihood is $p^k (1 - p)^{n - k}$: it depends on the tosses only through the number of heads $k$, so $k$ is sufficient for $p$.",
            Model::Counts => r"Counts from a Poisson distribution of mean $\lambda$. The likelihood is $\lambda^{\sum x} e^{-n\lambda}$ times $1/\prod x_i!$, a factor free of $\lambda$: the total $\sum x$ is sufficient.",
            Model::Waits => r"Waits from an exponential distribution of rate $\lambda$ (mean wait $1/\lambda$). The likelihood is $\lambda^n e^{-\lambda \sum x}$: the sum of the waits is sufficient.",
            Model::BellMean => r"Values from a bell (a normal distribution) of spread $\sigma = 1$, known, its centre $\mu$ unknown. Since $\sum (x_i - \mu)^2 = \sum (x_i - \bar x)^2 + n(\bar x - \mu)^2$, the likelihood is $e^{-n(\bar x - \mu)^2/2}$ times a factor free of $\mu$: the mean $\bar x$ is sufficient.",
            Model::Bell => r"Values from a bell with its centre $\mu$ and its spread $\sigma$ both unknown ($A$ is drawn with $\sigma = 1$). The same identity leaves the likelihood depending on the values through two numbers, the mean $\bar x$ and $\sum (x_i - \bar x)^2$, or equally $\bar x$ and the spread $s$: the pair is sufficient for the pair $(\mu, \sigma)$. The likelihood is a surface over the two, drawn as three of its contours; its peak is at $\bar x$ and $\hat\sigma = s\sqrt{(n - 1)/n}$, the spread that divides by $n$.",
            Model::Uniform => r"Values spread evenly from 0 to $\theta$. The likelihood is $\theta^{-n}$ if $\theta$ is at least the largest value, and 0 if not: only the largest value matters, and everything below it is noise.",
            Model::Cauchy => r"Values from a Cauchy curve of width 1, its centre $\theta$ unknown. The likelihood is $\prod 1/(\pi(1 + (x_i - \theta)^2))$, which no handful of numbers determines: nothing less than all the values, sorted, is sufficient (the order in which they came is all that can be forgotten).",
        }
    }

    /// The parameter, as markup.
    fn param(self) -> &'static str {
        match self {
            Model::Coin => "p",
            Model::Counts | Model::Waits => r"\lambda",
            Model::BellMean | Model::Bell => r"\mu",
            Model::Uniform | Model::Cauchy => r"\theta",
        }
    }

    /// The parameter in words, for the likelihood chart's axis.
    fn param_words(self) -> &'static str {
        match self {
            Model::Coin => "$p$, the chance of heads",
            Model::Counts => r"$\lambda$, the mean count",
            Model::Waits => r"$\lambda$, the rate (mean wait $1/\lambda$)",
            Model::BellMean => r"$\mu$, the centre",
            Model::Bell => r"$\mu$, the centre",
            Model::Uniform => r"$\theta$, the top of the range",
            Model::Cauchy => r"$\theta$, the centre",
        }
    }

    /// What the statistic is called in a sentence ("A's sum").
    fn stat_word(self) -> &'static str {
        match self {
            Model::Coin => "count",
            Model::Counts => "total",
            Model::Waits => "sum",
            Model::BellMean => "mean",
            Model::Bell => "mean and spread",
            Model::Uniform => "largest value",
            Model::Cauchy => "values",
        }
    }

    /// The sample sizes the slider allows.
    fn sizes(self) -> (usize, usize) {
        match self {
            Model::Coin => (2, 10),
            Model::Cauchy => (5, 25),
            _ => (2, 30),
        }
    }

    /// The parameter values the slider allows.
    fn truths(self) -> (f64, f64) {
        match self {
            Model::Coin => (0.05, 0.95),
            Model::Counts => (0.2, 8.0),
            Model::Waits => (0.2, 5.0),
            Model::BellMean | Model::Bell | Model::Cauchy => (-3.0, 3.0),
            Model::Uniform => (0.5, 10.0),
        }
    }

    fn opening(self) -> (usize, f64) {
        match self {
            Model::Coin => (10, 0.3),
            Model::Counts => (10, 2.0),
            Model::Waits => (8, 1.0),
            Model::BellMean | Model::Bell => (8, 1.0),
            Model::Uniform => (8, 4.0),
            Model::Cauchy => (9, 0.0),
        }
    }

    /// Values are whole numbers.
    fn whole(self) -> bool {
        matches!(self, Model::Coin | Model::Counts)
    }

    /// The parameter is a place on the line the values lie on (drawn on the strips).
    fn on_the_line(self) -> bool {
        matches!(self, Model::BellMean | Model::Bell | Model::Uniform | Model::Cauchy)
    }
}

// ----- samples, statistics, and samples made up from a statistic ------------------------

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// The sum of squared distances from the mean.
fn sum_squares(xs: &[f64]) -> f64 {
    let m = mean(xs);
    xs.iter().map(|x| (x - m) * (x - m)).sum()
}

/// The spread s, dividing by n − 1 (0 for fewer than two values).
fn spread(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    (sum_squares(xs) / (xs.len() - 1) as f64).sqrt()
}

fn largest(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn sorted(xs: &[f64]) -> Vec<f64> {
    let mut s = xs.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

/// The value a share q of the way along the sorted values, (n − 1)q + 1-th in order,
/// between two where that falls between (the quartiles of the panel's words).
fn quantile_of(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let h = (sorted.len() - 1) as f64 * q;
    let i = (h.floor() as usize).min(sorted.len() - 1);
    let j = (i + 1).min(sorted.len() - 1);
    sorted[i] + (sorted[j] - sorted[i]) * (h - i as f64)
}

/// A sample of n from the model with parameter `truth`.
fn draw(model: Model, truth: f64, n: usize, rng: &mut Rng) -> Vec<f64> {
    (0..n)
        .map(|_| match model {
            Model::Coin => {
                if unit(rng) < truth {
                    1.0
                } else {
                    0.0
                }
            }
            Model::Counts => Law::sample(&Dist::Poisson { mean: truth }, rng),
            Model::Waits => -unit(rng).ln() / truth,
            Model::BellMean | Model::Bell => truth + normal(rng),
            Model::Uniform => truth * unit(rng),
            Model::Cauchy => truth + (std::f64::consts::PI * (unit(rng) - 0.5)).tan(),
        })
        .collect()
}

/// The sufficient statistic of a sample as numbers: one for most models, the mean and
/// the spread for the bell with both unknown, all the values in order for the Cauchy.
fn statistic(model: Model, xs: &[f64]) -> Vec<f64> {
    match model {
        Model::Coin | Model::Counts | Model::Waits => vec![xs.iter().sum()],
        Model::BellMean => vec![mean(xs)],
        Model::Bell => vec![mean(xs), spread(xs)],
        Model::Uniform => vec![largest(xs)],
        Model::Cauchy => sorted(xs),
    }
}

/// Whether two samples have the same statistic (to rounding: a sample made up from a
/// statistic has it to the last digit or two).
fn same_statistic(model: Model, a: &[f64], b: &[f64]) -> bool {
    let (ta, tb) = (statistic(model, a), statistic(model, b));
    ta.len() == tb.len() && ta.iter().zip(&tb).all(|(x, y)| (x - y).abs() <= 1e-9 * (1.0 + x.abs().max(y.abs())))
}

/// The statistic as the strips write it (`short`: for a narrow window).
fn statistic_text(model: Model, xs: &[f64], short: bool) -> String {
    match model {
        Model::Coin => format!("$k = {}$ heads", xs.iter().sum::<f64>().round()),
        Model::Counts => format!(r"$\sum x = {}$", xs.iter().sum::<f64>().round()),
        Model::Waits => format!(r"$\sum x = {}$", num_sig(xs.iter().sum::<f64>(), 3)),
        Model::BellMean => format!(r"$\bar x = {}$", num_sig(mean(xs), 3)),
        Model::Bell => format!(r"$\bar x = {}$, $s = {}$", num_sig(mean(xs), 3), num_sig(spread(xs), 3)),
        Model::Uniform => format!("largest ${}$", num_sig(largest(xs), 3)),
        Model::Cauchy => {
            let s = sorted(xs);
            if short {
                format!("median ${}$", num_sig(quantile_of(&s, 0.5), 3))
            } else {
                format!(
                    "mean ${}$, median ${}$, quartiles ${}$ and ${}$",
                    num_sig(mean(xs), 3),
                    num_sig(quantile_of(&s, 0.5), 3),
                    num_sig(quantile_of(&s, 0.25), 3),
                    num_sig(quantile_of(&s, 0.75), 3)
                )
            }
        }
    }
}

/// A sample made up from A's statistic alone, with no parameter: drawn from the
/// distribution of a sample given its statistic, which is the same whatever the
/// parameter is (that is what sufficient means).
fn made_up(model: Model, a: &[f64], rng: &mut Rng) -> Vec<f64> {
    let n = a.len();
    match model {
        // the same number of heads, in an order chosen at random
        Model::Coin => {
            let k = a.iter().sum::<f64>().round() as usize;
            let mut v: Vec<f64> = (0..n).map(|i| if i < k { 1.0 } else { 0.0 }).collect();
            rng.shuffle(&mut v);
            v
        }
        // the total shared out: each event into one of the n counts at random
        Model::Counts => {
            let total = a.iter().sum::<f64>().round().max(0.0) as usize;
            let mut v = vec![0.0; n.max(1)];
            for _ in 0..total {
                v[rng.below(n.max(1))] += 1.0;
            }
            v.truncate(n);
            v
        }
        // the sum cut at n − 1 points chosen evenly at random: exponentials over their sum
        Model::Waits => {
            let total: f64 = a.iter().sum();
            let e: Vec<f64> = (0..n).map(|_| -unit(rng).ln()).collect();
            let s: f64 = e.iter().sum();
            e.iter().map(|x| total * x / s).collect()
        }
        // the mean kept: normal numbers less their own mean, put round it
        Model::BellMean => {
            let m = mean(a);
            let z: Vec<f64> = (0..n).map(|_| normal(rng)).collect();
            let zm = mean(&z);
            z.iter().map(|x| m + x - zm).collect()
        }
        // the mean and the spread kept: normal numbers standardised, then scaled
        Model::Bell => {
            let (m, s) = (mean(a), spread(a));
            let z: Vec<f64> = (0..n).map(|_| normal(rng)).collect();
            let (zm, zs) = (mean(&z), spread(&z));
            if zs > 0.0 {
                z.iter().map(|x| m + s * (x - zm) / zs).collect()
            } else {
                vec![m; n]
            }
        }
        // the largest kept, at a place chosen at random; the rest evenly below it
        Model::Uniform => {
            let top = largest(a).max(0.0);
            let at = rng.below(n.max(1));
            (0..n).map(|i| if i == at { top } else { top * unit(rng) }).collect()
        }
        // nothing to forget but the order: the same values shuffled
        Model::Cauchy => {
            let mut v = a.to_vec();
            rng.shuffle(&mut v);
            v
        }
    }
}

/// Runs of n tosses of a coin with chance `p`, until one has exactly `k` heads: the
/// first such (None if none came in `most` runs).
fn run_with_count(n: usize, k: usize, p: f64, rng: &mut Rng, most: u64) -> Option<Vec<f64>> {
    let cut = threshold(p);
    for _ in 0..most {
        let mask = toss_run(n, cut, rng);
        if mask.count_ones() as usize == k {
            return Some((0..n).map(|i| if mask >> i & 1 == 1 { 1.0 } else { 0.0 }).collect());
        }
    }
    None
}

/// The chance p as a cut on 64-bit draws: a toss is heads when its draw is below it.
fn threshold(p: f64) -> u64 {
    if p.is_nan() || p <= 0.0 {
        0
    } else if p >= 1.0 {
        u64::MAX
    } else {
        (p * 18_446_744_073_709_551_616.0) as u64
    }
}

/// A run of n tosses as bits, toss i heads when bit i is set.
fn toss_run(n: usize, cut: u64, rng: &mut Rng) -> u32 {
    let mut mask = 0u32;
    for i in 0..n.min(30) {
        if rng.next_u64() < cut {
            mask |= 1 << i;
        }
    }
    mask
}

/// The spread of clustered counts: a negative binomial of shape 1 with the same mean
/// (its variance λ + λ², against the Poisson's λ).
const CLUSTER_SHAPE: f64 = 1.0;

/// Counts with extra spread (a negative binomial with mean `mean`), drawn until their
/// total is `total`: the first such sample (None if none came in `most` tries).
fn clustered(n: usize, mean: f64, total: f64, rng: &mut Rng, most: usize) -> Option<Vec<f64>> {
    let law = NegativeBinomial { r: CLUSTER_SHAPE, p: CLUSTER_SHAPE / (CLUSTER_SHAPE + mean) };
    for _ in 0..most {
        let v: Vec<f64> = (0..n).map(|_| law.sample(rng)).collect();
        if (v.iter().sum::<f64>() - total).abs() < 0.5 {
            return Some(v);
        }
    }
    None
}

/// B made from A by moving the value between the lower quartile and the median down
/// towards the quartile, the one between the median and the upper quartile up towards
/// its quartile, and the furthest value out by whatever keeps the sum: the mean, the
/// median and the quartiles stay as they were, every value keeps its place in the
/// order. None when there is no value free to move (too few values).
fn matched(a: &[f64]) -> Option<Vec<f64>> {
    let n = a.len();
    if n < 5 {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i].total_cmp(&a[j]));
    let s: Vec<f64> = order.iter().map(|&i| a[i]).collect();
    // the places in order that the quartiles and the median are read from
    let used = |q: f64| {
        let h = (n - 1) as f64 * q;
        (h.floor() as usize, h.ceil() as usize)
    };
    let (q1, md, q3) = (used(0.25), used(0.5), used(0.75));
    // a place strictly between the lower quartile's and the median's, and one between
    // the median's and the upper quartile's
    let low = q1.1 + 1;
    let high = q3.0.checked_sub(1)?;
    if !(low < md.0 && high > md.1 && low < high) {
        return None;
    }
    let mut b = s.clone();
    let near = 0.04;
    b[low] = s[q1.1] + near * (s[low] - s[q1.1]);
    b[high] = s[q3.0] - near * (s[q3.0] - s[high]);
    let change: f64 = (b[low] - s[low]) + (b[high] - s[high]);
    // the furthest out takes up the change: the largest if it must grow, the least if
    // it must shrink, so that neither passes its neighbour
    if change < 0.0 {
        b[n - 1] -= change;
    } else {
        b[0] -= change;
    }
    // back in the order A came in
    let mut out = vec![0.0; n];
    for (rank, &i) in order.iter().enumerate() {
        out[i] = b[rank];
    }
    Some(out)
}

// ----- the likelihood -------------------------------------------------------------------

/// The log-likelihood of a one-parameter model at θ, without the factor free of θ
/// (which does not change the curve's shape): the part g(T, θ) of the factorisation.
fn ln_kernel(model: Model, xs: &[f64], theta: f64) -> f64 {
    let n = xs.len() as f64;
    let s: f64 = xs.iter().sum();
    // a·ln(b), taken as 0 where a is 0 (a chance of 0 raised to the power 0)
    let times_ln = |a: f64, b: f64| if a == 0.0 { 0.0 } else { a * b.ln() };
    match model {
        Model::Coin => {
            if !(0.0..=1.0).contains(&theta) {
                return f64::NEG_INFINITY;
            }
            times_ln(s, theta) + times_ln(n - s, 1.0 - theta)
        }
        Model::Counts => {
            if theta < 0.0 {
                return f64::NEG_INFINITY;
            }
            times_ln(s, theta) - n * theta
        }
        Model::Waits => {
            if theta.is_nan() || theta <= 0.0 {
                return f64::NEG_INFINITY;
            }
            n * theta.ln() - theta * s
        }
        Model::BellMean => {
            let d = mean(xs) - theta;
            -0.5 * n * d * d
        }
        Model::Uniform => {
            if theta >= largest(xs) && theta > 0.0 {
                -n * theta.ln()
            } else {
                f64::NEG_INFINITY
            }
        }
        Model::Cauchy => -xs.iter().map(|x| (x - theta).powi(2).ln_1p()).sum::<f64>(),
        // (two parameters: see `bell_ll`)
        Model::Bell => f64::NAN,
    }
}

/// ln h(x), the factor of the likelihood free of the parameter (with its constants), so
/// that the whole log-likelihood is `ln_kernel + ln_free`.
fn ln_free(model: Model, xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    match model {
        Model::Coin | Model::Waits | Model::Uniform => 0.0,
        Model::Counts => -xs.iter().map(|x| ln_gamma(x + 1.0)).sum::<f64>(),
        Model::BellMean => -0.5 * n * (2.0 * std::f64::consts::PI).ln() - 0.5 * sum_squares(xs),
        Model::Bell => -0.5 * n * (2.0 * std::f64::consts::PI).ln(),
        Model::Cauchy => -n * std::f64::consts::PI.ln(),
    }
}

/// The bell's log-likelihood at (μ, σ), without its constant.
fn bell_ll(xs: &[f64], mu: f64, sigma: f64) -> f64 {
    if sigma.is_nan() || sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let n = xs.len() as f64;
    let d = mean(xs) - mu;
    -n * sigma.ln() - (sum_squares(xs) + n * d * d) / (2.0 * sigma * sigma)
}

/// The bell's peak (x̄, σ̂ with σ̂² = Σ(x − x̄)²/n); None where every value is the same,
/// when the likelihood grows without end as σ goes to 0.
fn bell_peak(xs: &[f64]) -> Option<(f64, f64)> {
    let ss = sum_squares(xs);
    (ss > 1e-300 && xs.len() >= 2).then(|| (mean(xs), (ss / xs.len() as f64).sqrt()))
}

/// The centre of a Cauchy sample with the highest likelihood: a search over a fine grid
/// across the values (each value tried too), the best refined by golden sections.
fn cauchy_peak(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let s = sorted(xs);
    let med = quantile_of(&s, 0.5);
    let lo = s[0].max(med - 60.0);
    let hi = s[s.len() - 1].min(med + 60.0);
    let ll = |t: f64| ln_kernel(Model::Cauchy, xs, t);
    let steps = 1200;
    let step = ((hi - lo) / steps as f64).max(1e-9);
    let mut best = (med, ll(med));
    for i in 0..=steps {
        let t = lo + step * i as f64;
        let v = ll(t);
        if v > best.1 {
            best = (t, v);
        }
    }
    for &t in &s {
        let v = ll(t);
        if t >= lo && t <= hi && v > best.1 {
            best = (t, v);
        }
    }
    // golden sections on the cell either side of the best
    let (mut a, mut b) = (best.0 - step, best.0 + step);
    let g = 0.618_033_988_749_894_9;
    for _ in 0..80 {
        let (c, d) = (b - g * (b - a), a + g * (b - a));
        if ll(c) > ll(d) {
            b = d;
        } else {
            a = c;
        }
    }
    let t = 0.5 * (a + b);
    if ll(t) >= best.1 {
        t
    } else {
        best.0
    }
}

/// The peak of a one-parameter model's likelihood: the maximum likelihood estimate.
fn peak(model: Model, xs: &[f64]) -> f64 {
    let n = xs.len().max(1) as f64;
    let s: f64 = xs.iter().sum();
    match model {
        Model::Coin | Model::Counts => s / n,
        Model::Waits => n / s.max(1e-300),
        Model::BellMean | Model::Bell => mean(xs),
        Model::Uniform => largest(xs),
        Model::Cauchy => cauchy_peak(xs),
    }
}

/// How far either side of the peak the log-likelihood falls by `drop`: the ends of the
/// chart (kept inside the parameter's range).
fn reach(model: Model, xs: &[f64], drop: f64) -> (f64, f64) {
    let top = peak(model, xs);
    let ll = |t: f64| ln_kernel(model, xs, t);
    let at_top = ll(top);
    let (floor, ceiling) = match model {
        Model::Coin => (0.0, 1.0),
        Model::Counts | Model::Waits => (0.0, f64::INFINITY),
        Model::Uniform => (top, f64::INFINITY),
        _ => (f64::NEG_INFINITY, f64::INFINITY),
    };
    let side = |dir: f64| -> f64 {
        let edge = if dir < 0.0 { floor } else { ceiling };
        if (edge - top).abs() < 1e-12 {
            return top;
        }
        // step outwards until the fall is passed, then find the crossing
        let scale = match model {
            Model::Coin => 0.05,
            Model::Counts | Model::Waits => 0.25 * top.max(0.05),
            Model::Uniform => 0.1 * top.max(0.01),
            _ => 0.5,
        };
        let mut d = scale;
        let mut inside = top;
        for _ in 0..60 {
            let t = top + dir * d;
            let t = if dir < 0.0 { t.max(floor) } else { t.min(ceiling) };
            let fall = at_top - ll(t);
            if fall.is_nan() || fall >= drop {
                return laws::find_root(|u| at_top - ll(u) - drop, inside, t).unwrap_or(t);
            }
            if t == floor || t == ceiling {
                return t;
            }
            inside = t;
            d *= 1.6;
        }
        inside
    };
    (side(-1.0), side(1.0))
}

/// The relative likelihood (the likelihood over its own peak) at `count` points across
/// [lo, hi], with the uniform's jump put in exactly.
fn relative_curve(model: Model, xs: &[f64], lo: f64, hi: f64, count: usize) -> Vec<(f64, f64)> {
    let top = peak(model, xs);
    let at_top = ln_kernel(model, xs, top);
    let count = count.max(2);
    let mut pts: Vec<(f64, f64)> = (0..count)
        .map(|i| {
            let t = lo + (hi - lo) * i as f64 / (count - 1) as f64;
            (t, (ln_kernel(model, xs, t) - at_top).exp())
        })
        .collect();
    if model == Model::Uniform && top > lo && top < hi {
        let at = pts.partition_point(|p| p.0 < top);
        pts.insert(at, (top, 1.0));
        pts.insert(at, (top, 0.0));
    }
    pts
}

/// The largest difference between two samples' relative likelihoods across [lo, hi]
/// (for the bell with both unknown, across the box of μ and σ given).
fn curve_gap(model: Model, a: &[f64], b: &[f64], range: [f64; 4]) -> f64 {
    if model == Model::Bell {
        let (Some(pa), Some(pb)) = (bell_peak(a), bell_peak(b)) else { return if bell_peak(a).is_none() && bell_peak(b).is_none() { 0.0 } else { 1.0 } };
        let (ta, tb) = (bell_ll(a, pa.0, pa.1), bell_ll(b, pb.0, pb.1));
        let mut gap = 0.0f64;
        for i in 0..=80 {
            for j in 0..=80 {
                let mu = range[0] + (range[1] - range[0]) * i as f64 / 80.0;
                let sigma = range[2] + (range[3] - range[2]) * j as f64 / 80.0;
                let d = ((bell_ll(a, mu, sigma) - ta).exp() - (bell_ll(b, mu, sigma) - tb).exp()).abs();
                if d.is_finite() {
                    gap = gap.max(d);
                }
            }
        }
        return gap;
    }
    // each over its own peak, on a fine grid (and, for the uniform, either side of each
    // largest value, where one curve jumps and the other may not)
    let (ta, tb) = (ln_kernel(model, a, peak(model, a)), ln_kernel(model, b, peak(model, b)));
    let at = |t: f64| ((ln_kernel(model, a, t) - ta).exp() - (ln_kernel(model, b, t) - tb).exp()).abs();
    let mut gap = 0.0f64;
    let count = 1201;
    let mut grid: Vec<f64> = (0..count).map(|i| range[0] + (range[1] - range[0]) * i as f64 / (count - 1) as f64).collect();
    if model == Model::Uniform {
        let (ma, mb) = (largest(a), largest(b));
        grid.extend([ma, mb, 0.5 * (ma + mb)]);
    }
    for t in grid {
        let d = at(t);
        if d.is_finite() {
            gap = gap.max(d);
        }
    }
    gap
}

/// The likelihood of B over A's at θ: the ratio of their parts free of θ when they have
/// the same statistic, the same at every θ.
fn ln_ratio(model: Model, a: &[f64], b: &[f64], theta: [f64; 2]) -> f64 {
    if model == Model::Bell {
        return (bell_ll(b, theta[0], theta[1]) + ln_free(model, b)) - (bell_ll(a, theta[0], theta[1]) + ln_free(model, a));
    }
    (ln_kernel(model, b, theta[0]) + ln_free(model, b)) - (ln_kernel(model, a, theta[0]) + ln_free(model, a))
}

/// The contour of the bell's log-likelihood `drop` below its peak, as a closed loop of
/// about `count` points (μ, σ): for each σ between the two where the profile falls by
/// `drop`, the two μ either side of x̄ where the surface does. Empty with no peak.
fn bell_contour(xs: &[f64], drop: f64, count: usize) -> Vec<(f64, f64)> {
    let Some((m, s_hat)) = bell_peak(xs) else { return Vec::new() };
    let n = xs.len() as f64;
    let ss = sum_squares(xs);
    let profile = |s: f64| -n * s.ln() - ss / (2.0 * s * s);
    let top = profile(s_hat);
    let inside = |s: f64| profile(s) - top + drop;
    let Some(lo) = laws::find_root(inside, s_hat * 1e-3, s_hat) else { return Vec::new() };
    let mut far = s_hat * 2.0;
    for _ in 0..60 {
        if inside(far) < 0.0 {
            break;
        }
        far *= 2.0;
    }
    let Some(hi) = laws::find_root(inside, s_hat, far) else { return Vec::new() };
    let half = (count / 2).max(4);
    let at = |t: f64| {
        let s = lo + (hi - lo) * 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
        (s, s * (2.0 * inside(s).max(0.0) / n).sqrt())
    };
    let mut loop_: Vec<(f64, f64)> = (0..=half).map(|i| at(i as f64 / half as f64)).map(|(s, w)| (m + w, s)).collect();
    loop_.extend((0..=half).rev().map(|i| at(i as f64 / half as f64)).map(|(s, w)| (m - w, s)));
    loop_
}

/// The three contours drawn: so far below the peak in logarithms (relative
/// likelihoods 0.61, 0.15 and 0.011).
const CONTOURS: [f64; 3] = [0.5, 1.92, 4.5];

/// 1.92 below the peak in logarithms: the likelihood interval's level (about 95 % in
/// large samples).
const INTERVAL_DROP: f64 = 1.92;

// ----- improving an estimate ------------------------------------------------------------

/// An estimate in the lens "a better estimate".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Est {
    /// Unbiased, from part of the sample.
    Crude,
    /// Another, for comparison (not always there).
    Third,
    /// The crude one averaged over all the samples with the same statistic.
    Better,
}

/// The rows of the lens, top to bottom.
fn contest(model: Model) -> &'static [Est] {
    match model {
        Model::Counts | Model::Waits | Model::Uniform => &[Est::Crude, Est::Third, Est::Better],
        _ => &[Est::Crude, Est::Better],
    }
}

/// What is estimated, as the lens's axis names it.
fn target_words(model: Model) -> &'static str {
    match model {
        Model::Coin => "estimates of $p$",
        Model::Counts => r"estimates of $e^{-\lambda}$, the chance of a zero count",
        Model::Waits => r"estimates of $e^{-\lambda}$, the chance a wait is over 1",
        Model::BellMean => r"estimates of $\mu$",
        Model::Bell => r"estimates of $\sigma^2$",
        Model::Uniform => r"estimates of $\theta$",
        Model::Cauchy => r"estimates of the chance of a value below 1",
    }
}

/// Its true value.
fn target(model: Model, truth: f64) -> f64 {
    match model {
        Model::Coin | Model::BellMean | Model::Uniform => truth,
        Model::Counts | Model::Waits => (-truth).exp(),
        Model::Bell => 1.0,
        Model::Cauchy => 0.5 + (1.0 - truth).atan() / std::f64::consts::PI,
    }
}

fn est_name(model: Model, e: Est) -> &'static str {
    match (model, e) {
        (Model::Coin, Est::Crude) => "the first toss, 1 for heads",
        (Model::Coin, _) => "the share of heads $k/n$",
        (Model::Counts, Est::Crude) => "1 if the first count is 0, else 0",
        (Model::Counts, Est::Third) => "the share of counts that are 0",
        (Model::Counts, Est::Better) => r"$(1 - 1/n)^{\sum x}$",
        (Model::Waits, Est::Crude) => "1 if the first wait is over 1, else 0",
        (Model::Waits, Est::Third) => "the share of waits over 1",
        (Model::Waits, Est::Better) => r"$(1 - 1/\sum x)^{n - 1}$, 0 if $\sum x \le 1$",
        (Model::BellMean, Est::Crude) => "the first value",
        (Model::BellMean, _) => r"the mean $\bar x$",
        (Model::Bell, Est::Crude) => r"$(x_1 - x_2)^2/2$",
        (Model::Bell, _) => r"$s^2$, dividing by $n - 1$",
        (Model::Uniform, Est::Crude) => "twice the first value",
        (Model::Uniform, Est::Third) => "twice the mean",
        (Model::Uniform, Est::Better) => r"$(n + 1)/n$ times the largest",
        (Model::Cauchy, Est::Crude) => "1 if the first value is below 1, else 0",
        (Model::Cauchy, _) => "the share of values below 1",
    }
}

fn est_color(e: Est) -> Color {
    match e {
        Est::Crude => PLAIN,
        Est::Third => pal::BLUE,
        Est::Better => ESTIMATE,
    }
}

/// The estimate from a sample (None where it needs more values than there are).
fn estimate(model: Model, e: Est, xs: &[f64]) -> Option<f64> {
    let n = xs.len();
    let first = *xs.first()?;
    let s: f64 = xs.iter().sum();
    let share = |keep: &dyn Fn(f64) -> bool| xs.iter().filter(|x| keep(**x)).count() as f64 / n as f64;
    let indicator = |b: bool| if b { 1.0 } else { 0.0 };
    Some(match (model, e) {
        (Model::Coin, Est::Crude) => first,
        (Model::Coin, _) => s / n as f64,
        (Model::Counts, Est::Crude) => indicator(first == 0.0),
        (Model::Counts, Est::Third) => share(&|x| x == 0.0),
        (Model::Counts, Est::Better) => (1.0 - 1.0 / n as f64).powf(s),
        (Model::Waits, Est::Crude) => indicator(first > 1.0),
        (Model::Waits, Est::Third) => share(&|x| x > 1.0),
        (Model::Waits, Est::Better) => {
            if n < 2 || s <= 1.0 {
                0.0
            } else {
                (1.0 - 1.0 / s).powi(n as i32 - 1)
            }
        }
        (Model::BellMean, Est::Crude) => first,
        (Model::BellMean, _) => s / n as f64,
        (Model::Bell, Est::Crude) => {
            let second = *xs.get(1)?;
            0.5 * (first - second).powi(2)
        }
        (Model::Bell, _) => {
            if n < 2 {
                return None;
            }
            spread(xs).powi(2)
        }
        (Model::Uniform, Est::Crude) => 2.0 * first,
        (Model::Uniform, Est::Third) => 2.0 * s / n as f64,
        (Model::Uniform, Est::Better) => (n as f64 + 1.0) / n as f64 * largest(xs),
        (Model::Cauchy, Est::Crude) => indicator(first < 1.0),
        (Model::Cauchy, _) => share(&|x| x < 1.0),
    })
}

/// The estimate's variance over all samples of n from the model, exactly (by a
/// formula, or for the waits' improved estimate by quadrature).
fn exact_variance(model: Model, e: Est, truth: f64, n: usize) -> f64 {
    let nf = n as f64;
    let q = target(model, truth);
    match (model, e) {
        (Model::Coin, Est::Crude) => truth * (1.0 - truth),
        (Model::Coin, _) => truth * (1.0 - truth) / nf,
        (Model::Counts | Model::Waits | Model::Cauchy, Est::Crude) => q * (1.0 - q),
        (Model::Counts | Model::Waits, Est::Third) | (Model::Cauchy, _) => q * (1.0 - q) / nf,
        // E[a^S] = exp(nλ(a − 1)) for S Poisson of mean nλ
        (Model::Counts, Est::Better) => (-2.0 * truth).exp() * (truth / nf).exp_m1(),
        // over S, gamma of shape n and rate λ
        (Model::Waits, Est::Better) => {
            if n < 2 {
                return 0.0;
            }
            let law = Dist::Gamma { shape: nf, rate: truth };
            let second = laws::integrate(|s| if s > 1.0 { (1.0 - 1.0 / s).powi(2 * (n as i32 - 1)) * Law::density(&law, s) } else { 0.0 }, 1.0, f64::INFINITY);
            second - q * q
        }
        (Model::BellMean, Est::Crude) => 1.0,
        (Model::BellMean, _) => 1.0 / nf,
        // (x₁ − x₂)²/2 is σ² times a chi-square on 1; s² on n − 1, over n − 1
        (Model::Bell, Est::Crude) => 2.0,
        (Model::Bell, _) => 2.0 / (nf - 1.0).max(1.0),
        (Model::Uniform, Est::Crude) => truth * truth / 3.0,
        (Model::Uniform, Est::Third) => truth * truth / (3.0 * nf),
        (Model::Uniform, Est::Better) => truth * truth / (nf * (nf + 2.0)),
    }
}

/// The estimates' axis: its range and its bins' width.
fn est_range(model: Model, truth: f64) -> ([f64; 2], f64) {
    match model {
        Model::Coin | Model::Counts | Model::Waits | Model::Cauchy => ([-0.03, 1.03], 0.02),
        Model::BellMean => ([truth - 3.4, truth + 3.4], 0.1),
        Model::Bell => ([0.0, 5.0], 0.1),
        Model::Uniform => ([0.0, 2.0 * truth], truth / 40.0),
    }
}

// ----- a check of the model from what the statistic throws away ------------------------

/// What the check looks at: something of the sample that the statistic leaves out,
/// whose distribution given the statistic the model fixes without its parameter.
fn check_value(model: Model, xs: &[f64]) -> Option<f64> {
    let n = xs.len();
    match model {
        Model::Coin => {
            if n == 0 {
                return None;
            }
            Some(1.0 + xs.windows(2).filter(|w| w[0] != w[1]).count() as f64)
        }
        Model::Counts => {
            let m = mean(xs);
            (m > 0.0 && n >= 2).then(|| spread(xs).powi(2) / m)
        }
        Model::Waits => {
            let m = mean(xs);
            (m > 0.0 && n >= 2).then(|| spread(xs) / m)
        }
        Model::BellMean => (n >= 2).then(|| spread(xs)),
        Model::Bell => {
            let m = mean(xs);
            let m2 = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64;
            let m3 = xs.iter().map(|x| (x - m).powi(3)).sum::<f64>() / n as f64;
            (m2 > 1e-300 && n >= 3).then(|| m3 / m2.powf(1.5))
        }
        Model::Uniform => {
            let top = largest(xs);
            (top > 0.0 && n >= 2).then(|| (xs.iter().sum::<f64>() - top) / ((n - 1) as f64 * top))
        }
        Model::Cauchy => {
            let med = quantile_of(&sorted(xs), 0.5);
            let signs: Vec<bool> = xs.iter().filter(|x| **x != med).map(|x| *x > med).collect();
            (!signs.is_empty()).then(|| 1.0 + signs.windows(2).filter(|w| w[0] != w[1]).count() as f64)
        }
    }
}

fn check_words(model: Model) -> &'static str {
    match model {
        Model::Coin => "runs: stretches of the same face, in order",
        Model::Counts => "the counts' variance over their mean",
        Model::Waits => r"the waits' spread over their mean, $s/\bar x$",
        Model::BellMean => "the values' spread $s$",
        Model::Bell => "the values' skewness",
        Model::Uniform => "the mean of the others over the largest",
        Model::Cauchy => "runs above and below the median, in order",
    }
}

/// What the model says the check should show, for the panel.
fn check_about(model: Model) -> &'static str {
    match model {
        Model::Coin => "Independent tosses with one chance put every order of the $k$ heads alike; tosses that stick to the face before them make fewer runs, tosses that alternate more.",
        Model::Counts => "Poisson counts have a variance equal to their mean, a ratio near 1; counts that come in clusters spread more.",
        Model::Waits => r"Exponential waits have a spread equal to their mean, $s/\bar x$ near 1.",
        Model::BellMean => r"The model says the spread is $\sigma = 1$.",
        Model::Bell => "A bell is symmetric: skewness near 0.",
        Model::Uniform => "Below the largest, the values should be spread evenly: their mean half the largest.",
        Model::Cauchy => "Only the order is left: values that come independently put every order alike.",
    }
}

/// The check's axis: its range (wide enough for A's and B's values) and its bins.
fn check_range(model: Model, n: usize, seen: &[f64]) -> ([f64; 2], f64) {
    let reach = |base: f64| seen.iter().copied().filter(|v| v.is_finite()).fold(base, f64::max);
    match model {
        Model::Coin | Model::Cauchy => ([0.5, n as f64 + 0.5], 1.0),
        Model::Counts => ([0.0, (reach(3.0) * 1.1).ceil()], 0.1),
        Model::Waits => ([0.0, (reach(2.0) * 1.1).max(2.0)], 0.05),
        Model::BellMean => ([0.0, (reach(2.4) * 1.1).max(2.4)], 0.05),
        Model::Bell => {
            let far = seen.iter().copied().filter(|v| v.is_finite()).fold(2.5f64, |m, v| m.max(v.abs() * 1.1));
            ([-far, far], 0.1)
        }
        Model::Uniform => ([0.0, 1.0], 0.025),
    }
}

// ----- the third chart ------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The coin's orders given its count, under two coins.
    Orders,
    /// An estimate, and its average over the samples that share the statistic.
    Better,
    /// A check of the model from samples made up from the statistic.
    Check,
}

impl Lens {
    fn tab(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Orders, false) => "orders given the count",
            (Lens::Orders, true) => "orders",
            (Lens::Better, false) => "a better estimate",
            (Lens::Better, true) => "estimate",
            (Lens::Check, false) => r"what $T$ throws away",
            (Lens::Check, true) => "the rest",
        }
    }
}

/// The third charts a model has.
fn lenses(model: Model) -> &'static [Lens] {
    match model {
        Model::Coin => &[Lens::Orders, Lens::Better, Lens::Check],
        _ => &[Lens::Better, Lens::Check],
    }
}

/// How many samples the piles are made of.
const PILE: usize = 2000;
/// How many kept runs of each coin the orders are counted over, and the most runs tried.
const KEEP: usize = 3000;
const MOST_RUNS: u64 = 3_000_000;

/// The number of ways to choose k of n (small n).
fn choose(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let mut c = 1u64;
    for i in 0..k.min(n - k) {
        c = c * (n - i) as u64 / (i + 1) as u64;
    }
    c as usize
}

/// The place of an order of k heads in n tosses (bits) among all of them, heads before
/// tails: 0 for HH…HT…T, C(n, k) − 1 for T…TH…H.
fn order_rank(mask: u32, n: usize, k: usize) -> usize {
    let (mut left, mut rank) = (k, 0);
    for i in 0..n {
        if left == 0 {
            break;
        }
        if mask >> i & 1 == 1 {
            left -= 1;
        } else {
            rank += choose(n - i - 1, left - 1);
        }
    }
    rank
}

/// Runs of tosses of two coins, those with exactly k heads kept with the order they came
/// in: made in slices, a frame's share at a time.
#[derive(Clone, Debug)]
struct Orders {
    n: usize,
    k: usize,
    rng: [Rng; 2],
    /// How many runs each coin has made, and its kept runs: (the order's place, the run
    /// it came in).
    runs: [u64; 2],
    kept: [Vec<(u16, u64)>; 2],
    film: Film,
}

impl Orders {
    fn new(n: usize, k: usize, seed: u64) -> Orders {
        let mut film = Film::log(KEEP as f64, 9.0);
        film.play();
        Orders {
            n,
            k,
            rng: [Rng::new(seed ^ 0x0D0E), Rng::new(seed ^ 0x0D1E)],
            runs: [0; 2],
            kept: [Vec::new(), Vec::new()],
            film,
        }
    }

    fn done(&self, c: usize) -> bool {
        self.kept[c].len() >= KEEP || self.runs[c] >= MOST_RUNS
    }

    /// Up to `most` more runs in all, those still needed first.
    fn work(&mut self, most: u64) {
        let orders = choose(self.n, self.k);
        for c in 0..2 {
            let cut = threshold(ORDER_P[c]);
            let mut made = 0;
            while !self.done(c) && made < most / 2 {
                let mask = toss_run(self.n, cut, &mut self.rng[c]);
                self.runs[c] += 1;
                if mask.count_ones() as usize == self.k {
                    let rank = order_rank(mask, self.n, self.k).min(orders.saturating_sub(1));
                    self.kept[c].push((rank as u16, self.runs[c]));
                }
                made += 1;
            }
        }
    }

    /// The kept runs shown so far, for each coin: as the film has reached, and no more
    /// than have been made.
    fn shown(&self, c: usize) -> usize {
        let at = self.film.at().floor() as usize;
        let all = if self.done(c) { KEEP } else { usize::MAX };
        at.min(self.kept[c].len()).min(all)
    }

    /// The runs it took to keep the first `count` (all made, when it has kept fewer).
    fn runs_for(&self, c: usize, count: usize) -> u64 {
        if count == 0 {
            return 0;
        }
        if count >= self.kept[c].len() && self.done(c) {
            return self.runs[c];
        }
        self.kept[c].get(count - 1).map_or(self.runs[c], |k| k.1)
    }

    /// How many of the first `count` kept came in each order.
    fn tally(&self, c: usize, count: usize) -> Vec<u32> {
        let mut t = vec![0u32; choose(self.n, self.k).max(1)];
        for (rank, _) in self.kept[c].iter().take(count) {
            if let Some(slot) = t.get_mut(*rank as usize) {
                *slot += 1;
            }
        }
        t
    }

    /// A chi-square test of the two coins' tallies against each other (are the orders
    /// spread alike?): the statistic, its degrees of freedom and its p-value. None with
    /// one order only, or nothing kept by one coin.
    fn alike(&self, counts: [usize; 2]) -> Option<(f64, usize, f64)> {
        let (a, b) = (self.tally(0, counts[0]), self.tally(1, counts[1]));
        let (na, nb) = (counts[0] as f64, counts[1] as f64);
        if a.len() < 2 || na == 0.0 || nb == 0.0 {
            return None;
        }
        let mut stat = 0.0;
        for (x, y) in a.iter().zip(&b) {
            let pooled = (*x + *y) as f64 / (na + nb);
            if pooled > 0.0 {
                let (ea, eb) = (pooled * na, pooled * nb);
                stat += (*x as f64 - ea).powi(2) / ea + (*y as f64 - eb).powi(2) / eb;
            }
        }
        let df = a.len() - 1;
        Some((stat, df, Law::survival(&Dist::ChiSquare { df: df as f64 }, stat)))
    }
}

/// Many samples' values of something, made all at once for a setting, shown as a pile
/// that a film builds up.
#[derive(Clone, Debug, Default)]
struct Piles {
    /// What they were made for.
    key: Option<(Model, usize, u64, u64, u64)>,
    /// Each row's values, one for each sample (NaN where there is none).
    rows: Vec<Vec<f64>>,
    film: Film,
}

impl Piles {
    fn fresh(&mut self, key: (Model, usize, u64, u64, u64), rows: Vec<Vec<f64>>) {
        self.key = Some(key);
        self.rows = rows;
        self.film = Film::log(PILE as f64, 5.0);
        self.film.play();
    }

    fn shown(&self) -> usize {
        (self.film.at().floor() as usize).min(self.rows.first().map_or(0, Vec::len))
    }

    /// The measured mean and variance of a row's first `count` values (dividing by the
    /// count less one).
    fn moments(&self, row: usize, count: usize) -> Option<(f64, f64)> {
        let v: Vec<f64> = self.rows.get(row)?.iter().take(count).copied().filter(|x| x.is_finite()).collect();
        if v.len() < 2 {
            return None;
        }
        let m = mean(&v);
        Some((m, sum_squares(&v) / (v.len() - 1) as f64))
    }
}

/// The share of a row's values at least as far from the row's median as `v` is.
fn as_far(values: &[f64], v: f64) -> Option<f64> {
    let s: Vec<f64> = sorted(&values.iter().copied().filter(|x| x.is_finite()).collect::<Vec<f64>>());
    if s.is_empty() || !v.is_finite() {
        return None;
    }
    let med = quantile_of(&s, 0.5);
    let d = (v - med).abs();
    Some(s.iter().filter(|x| (*x - med).abs() >= d - 1e-12).count() as f64 / s.len() as f64)
}

/// Bins of `width` from `lo` (the first centred on lo + width/2), the share of
/// `values[..count]` in each over `count.max(least)`, and how many fell outside.
fn binned(values: &[f64], count: usize, lo: f64, hi: f64, width: f64, least: usize) -> (Vec<f64>, usize) {
    let bins = (((hi - lo) / width).ceil().max(1.0) as usize).min(2000);
    let mut out = vec![0.0; bins];
    let mut outside = 0;
    let per = 1.0 / count.max(least).max(1) as f64;
    for v in values.iter().take(count) {
        if !v.is_finite() {
            continue;
        }
        let i = ((v - lo) / width).floor();
        if i >= 0.0 && (i as usize) < bins {
            out[i as usize] += per;
        } else {
            outside += 1;
        }
    }
    (out, outside)
}

// ----- the settings and the experiments ------------------------------------------------------

/// Where B came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// Its own sample from the model.
    Own,
    /// Made up from A's statistic alone.
    MadeUp,
    /// Tosses of a second coin (p = 0.8) with A's count of heads.
    Second,
    /// Counts with extra spread and A's total.
    Clustered,
    /// A with three values moved, keeping the mean, the median and the quartiles.
    Matched,
}

/// Everything a lesson sets.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    model: Model,
    n: usize,
    /// The parameter A is drawn with.
    truth: f64,
    source: Source,
    lens: Lens,
    /// A's seed, and the seed of B's making.
    seed: u64,
    b_seed: u64,
}

impl Setup {
    /// Inside the sliders' ranges, whatever was asked.
    fn kept(mut self) -> Setup {
        let (lo, hi) = self.model.sizes();
        self.n = self.n.max(lo).min(hi);
        let (a, b) = self.model.truths();
        self.truth = if self.truth.is_finite() { self.truth.max(a).min(b) } else { a };
        if !lenses(self.model).contains(&self.lens) {
            self.lens = Lens::Better;
        }
        let fits = match self.source {
            Source::Second => self.model == Model::Coin,
            Source::Clustered => self.model == Model::Counts,
            Source::Matched => self.model == Model::Cauchy,
            _ => true,
        };
        if !fits {
            self.source = Source::MadeUp;
        }
        self
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    setup: Setup,
}

#[allow(clippy::too_many_arguments)]
const fn setup(model: Model, n: usize, truth: f64, source: Source, lens: Lens, seed: u64, b_seed: u64) -> Setup {
    Setup { model, n, truth, source, lens, seed, b_seed }
}

/// Seven heads in ten: A from the coin of p = 0.3, B from the coin of p = 0.8 (both the
/// first run of that coin with seven heads), the orders under both below. (The seed of
/// A is that of the orders' runs: see `apply`.)
const SEVEN: Setup = setup(Model::Coin, 10, 0.3, Source::Second, Lens::Orders, 7, 7);

const TRIALS: [Trial; 6] = [
    Trial {
        button: "seven heads, any order",
        caption: r"$A$ came from a coin with $p = 0.3$, $B$ from one with $p = 0.8$: each is that coin's first run of ten tosses with 7 heads, in a different order. Their likelihood curves are one curve, peaking at $\hat p = 0.7$: the order adds nothing about $p$. Below, runs from each coin with exactly 7 heads kept: each of the 120 orders comes up about as often as every other, under either coin. In these 3 000 kept runs of each (out of 340 084 runs of the first coin and 14 944 of the second), a chi-square test of the two piles against each other gives $p = 0.31$: no sign that they differ. Given the count, the order is noise whose distribution does not involve $p$.",
        setup: SEVEN,
    },
    Trial {
        button: "two samples, one curve",
        caption: r"Eight waits from an exponential of rate $\lambda = 1$ ($A$), and eight made up from $A$'s sum alone ($B$): no two values alike, the same sum, 6.16, and one likelihood curve for $\lambda$, peaking at $8/6.16 = 1.30$. Drag any value of $B$: its sum changes and the curves come apart. Click the button for $B$ made up from $A$'s statistic again: another sample, the same curve. The pile below is of the spread over the mean in 2 000 samples made up from $A$'s sum: $A$'s value, 0.78, and $B$'s, 0.57, are both ordinary (66 % and 20 % of the pile lie at least as far from its middle).",
        setup: setup(Model::Waits, 8, 1.0, Source::MadeUp, Lens::Check, 3, 5),
    },
    Trial {
        button: "only the largest matters",
        caption: r"Eight values from 0 to $\theta = 4$ ($A$), and $B$, made up from $A$'s largest value, 3.79: it keeps that value and draws the rest anew below it. One curve: 0 below 3.79 (no $\theta$ under the largest value could have made it) and falling as $(3.79/\theta)^8$ above. Drag any other value of $B$, keeping it below the largest: the curve does not move. Below, twice the first value, an unbiased estimate of $\theta$, averaged over all the samples with the same largest value becomes $9/8$ times the largest: in these 2 000 samples its variance is 0.200, against 5.24 for twice the first value and 0.686 for twice the mean (exactly 0.2, 5.33 and 0.667).",
        setup: setup(Model::Uniform, 8, 4.0, Source::MadeUp, Lens::Better, 7, 2),
    },
    Trial {
        button: "a model with no summary",
        caption: r"Nine values from a Cauchy curve of width 1 and centre 0 ($A$), and $B$, made from $A$ by moving the value between the lower quartile and the median down, the one between the median and the upper quartile up, and the largest by what keeps the sum: the mean, the median and the quartiles (the 3rd and 7th of the nine in order) are all as they were. The curves are not: the largest gap between them is 0.76. For a Cauchy's centre no handful of numbers carries the likelihood; only all nine values, sorted, do, and a sample made up from them can only shuffle them.",
        setup: setup(Model::Cauchy, 9, 0.0, Source::Matched, Lens::Better, 13, 1),
    },
    Trial {
        button: "a better estimate from the same data",
        caption: r"Ten Poisson counts of mean $\lambda = 1$; the aim is the chance of a zero count, $e^{-1} = 0.368$. The crude estimate, 1 if the first count is 0 and else 0, is unbiased but has variance 0.233. Averaged over all the samples with the same total $\sum x$, it becomes $(1 - 1/10)^{\sum x}$: still unbiased (its average in these 2 000 samples is 0.367), with variance 0.0132 here (exactly 0.0142). The share of zero counts, also unbiased, lies between: 0.0222 here (exactly 0.0233). Averaging over what the statistic does not know can only take noise away.",
        setup: setup(Model::Counts, 10, 1.0, Source::MadeUp, Lens::Better, 1, 1),
    },
    Trial {
        button: "what the summary cannot see",
        caption: r"Twenty Poisson counts of mean 3 ($A$), and twenty counts with extra spread, a negative binomial of the same mean, one common model for events that come in clusters, picked to have the same total, 60 ($B$). The likelihood of $\lambda$ cannot tell them apart: one curve. The part the total throws away can: $B$'s variance is 3.8 times its mean, larger than in any of the 2 000 samples made up from the total (the largest there is 2.6), while $A$'s, 0.84, is ordinary (78 % of them are at least as far from the middle). The made-up samples need only the total, not $\lambda$: they show what Poisson counts with this total look like, whatever $\lambda$ is.",
        setup: setup(Model::Counts, 20, 3.0, Source::Clustered, Lens::Check, 0, 0),
    },
];

/// The scene as it opens: the first lesson.
const OPENING: Setup = SEVEN;

// ----- the scene ---------------------------------------------------------------------------

pub struct Sufficient {
    setup: Setup,
    /// The samples A and B.
    samples: [Vec<f64>; 2],
    /// Whether each has been moved by hand since it was made.
    by_hand: [bool; 2],
    /// Why B could not be made as asked, if it could not.
    failed: Option<&'static str>,
    orders: Orders,
    better: Piles,
    check: Piles,
    look: Look,
    canvas: Option<Vec2>,
    /// The sample and value being dragged, and the charts' goals held while it is.
    held: Option<(usize, usize)>,
    held_goals: Option<(Vec<f32>, Vec<f32>)>,
    /// What is worked out from the samples, kept until they change.
    measured: Measured,
    /// The likelihood's curves (or contours) and peaks as drawn from the gliding values,
    /// kept while those and the chart's range stay put.
    drawn: Option<(u64, Drawn)>,
}

/// The likelihood's lines as drawn (two curves, or six contours) and the two peaks.
type Drawn = (Vec<Vec<(f64, f64)>>, [(f64, f64); 2]);

/// What is read off the samples (the true values, not those drawn on their way).
#[derive(Clone, Debug, Default)]
struct Measured {
    key: Option<u64>,
    /// Each sample's peak (for the bell, (μ̂, σ̂); for the rest, (θ̂, 0)), where it has one.
    peaks: [Option<(f64, f64)>; 2],
    lik_goal: Vec<f32>,
    gap: f64,
    ratio: Option<String>,
}

/// A key for numbers: changes when any of them does.
fn key_of(parts: &[&[f64]], extra: &[u64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for part in parts {
        part.len().hash(&mut h);
        for v in *part {
            v.to_bits().hash(&mut h);
        }
    }
    extra.hash(&mut h);
    h.finish()
}

/// What is drawn, gliding to what the numbers say.
#[derive(Default)]
struct Look {
    /// Each sample's values and the levels their dots stand on.
    dots: [Glide; 2],
    /// The strips' x range; the likelihood chart's x and y ranges; the third chart's x
    /// range.
    strip: Glide,
    lik: Glide,
    lens: Glide,
    rows: [Bars; 3],
    strip_x: Axis,
    lik_x: Axis,
    lik_y: Axis,
    lens_x: Axis,
    strip_labels: Labels,
    lik_labels: Labels,
    lens_labels: Labels,
    /// The strips' pixels to one unit of the values (at their goal range), and the size
    /// of a dot: what the counts' dots are set side by side by.
    per_unit: f32,
    dot: f32,
    /// The model drawn, and whether the likelihood chart is still on its way from
    /// another model's ranges (its labels wait until it is there: a point that races in
    /// from far beyond the chart would drag its label with it).
    model: Option<Model>,
    settling: bool,
    moving: bool,
}

impl Sufficient {
    fn create() -> Sufficient {
        let mut s = Sufficient {
            setup: OPENING,
            samples: [Vec::new(), Vec::new()],
            by_hand: [false; 2],
            failed: None,
            orders: Orders::new(1, 0, 0),
            better: Piles::default(),
            check: Piles::default(),
            look: Look::default(),
            canvas: None,
            held: None,
            held_goals: None,
            measured: Measured::default(),
            drawn: None,
        };
        s.apply(OPENING);
        s
    }

    fn set_up(&mut self, k: usize) {
        if let Some(t) = TRIALS.get(k) {
            self.apply(t.setup);
        }
    }

    /// Take these settings: A drawn afresh, B made as its source says.
    fn apply(&mut self, s: Setup) {
        let s = s.kept();
        self.setup = s;
        self.by_hand = [false; 2];
        self.failed = None;
        if s.model == Model::Coin && s.source == Source::Second && s == SEVEN {
            // the lesson's A and B are the first kept runs of the orders' two coins
            let mut o = Orders::new(s.n, 7, s.seed);
            let mut a = None;
            let mut b = None;
            for (c, out) in [(0usize, &mut a), (1, &mut b)] {
                let cut = threshold(ORDER_P[c]);
                for _ in 0..1_000_000 {
                    let mask = toss_run(s.n, cut, &mut o.rng[c]);
                    if mask.count_ones() == 7 {
                        *out = Some((0..s.n).map(|i| if mask >> i & 1 == 1 { 1.0 } else { 0.0 }).collect::<Vec<f64>>());
                        break;
                    }
                }
            }
            if let (Some(a), Some(b)) = (a, b) {
                self.samples = [a, b];
                self.refresh();
                return;
            }
        }
        self.new_a(false);
    }

    /// A drawn afresh from the model (with `next`, from the next seed), and B made again
    /// as its source says.
    fn new_a(&mut self, next: bool) {
        if next {
            self.setup.seed = self.setup.seed.wrapping_add(1);
        }
        let s = self.setup;
        let mut rng = Rng::new(s.seed.wrapping_mul(0x9E37_79B9) ^ ((s.model.index() as u64 + 1) * 0x5EED));
        self.samples[0] = draw(s.model, s.truth, s.n, &mut rng);
        self.by_hand[0] = false;
        self.make_b(false);
    }

    /// B made from its source (with `next`, from the next seed of B's making).
    fn make_b(&mut self, next: bool) {
        if next {
            self.setup.b_seed = self.setup.b_seed.wrapping_add(1);
        }
        let s = self.setup;
        let a = self.samples[0].clone();
        let mut rng = Rng::new(s.b_seed.wrapping_mul(0x2545_F491) ^ ((s.model.index() as u64 + 11) * 0xB5EED));
        self.failed = None;
        let b = match s.source {
            Source::Own => Some(draw(s.model, s.truth, s.n, &mut rng)),
            Source::MadeUp => Some(made_up(s.model, &a, &mut rng)),
            Source::Second => {
                let k = a.iter().sum::<f64>().round() as usize;
                let b = run_with_count(s.n, k, ORDER_P[1], &mut rng, 200_000);
                if b.is_none() {
                    self.failed = Some("No run of the second coin had $A$'s count of heads in 200 000 tries: $B$ is as it was.");
                }
                b
            }
            Source::Clustered => {
                let b = clustered(s.n, s.truth, a.iter().sum(), &mut rng, 50_000);
                if b.is_none() {
                    self.failed = Some("No sample of clustered counts had $A$'s total in 50 000 tries: $B$ is as it was.");
                }
                b
            }
            Source::Matched => {
                let b = matched(&a);
                if b.is_none() {
                    self.failed = Some("Too few values to move any and keep the quartiles: $B$ is as it was.");
                }
                b
            }
        };
        if let Some(b) = b {
            self.samples[1] = b;
            self.by_hand[1] = false;
        } else if self.samples[1].len() != s.n {
            self.samples[1] = made_up(s.model, &a, &mut rng);
        }
        self.refresh();
    }

    /// B from another source.
    fn take_source(&mut self, source: Source) {
        self.setup.source = source;
        self.setup = self.setup.kept();
        self.make_b(true);
    }

    /// The model changed: its own size and truth as it opens, the lens kept if it has one.
    fn take_model(&mut self, model: Model) {
        if model == self.setup.model {
            return;
        }
        let (n, truth) = model.opening();
        let lens = if lenses(model).contains(&self.setup.lens) { self.setup.lens } else { Lens::Better };
        let source = if model == Model::Cauchy { Source::Matched } else { Source::MadeUp };
        self.apply(Setup { model, n, truth, source, lens, ..self.setup });
    }

    /// The third charts' simulations brought up to date with the settings and samples
    /// (each made again only when what it depends on has changed).
    fn refresh(&mut self) {
        let s = self.setup;
        let a = &self.samples[0];
        // the orders: n and A's count
        if s.model == Model::Coin {
            let k = (a.iter().sum::<f64>().round() as usize).min(s.n);
            if self.orders.n != s.n || self.orders.k != k {
                self.orders = Orders::new(s.n, k, s.seed);
            }
        }
        // the better estimate: the model, n and the truth
        let key = (s.model, s.n, s.truth.to_bits(), s.seed, 0);
        if self.better.key != Some(key) {
            let mut rng = Rng::new(0xBE77E5 ^ s.seed.wrapping_mul(31) ^ s.model.index() as u64);
            let rows = contest(s.model);
            let mut values = vec![Vec::with_capacity(PILE); rows.len()];
            for _ in 0..PILE {
                let xs = draw(s.model, s.truth, s.n, &mut rng);
                for (r, e) in rows.iter().enumerate() {
                    values[r].push(estimate(s.model, *e, &xs).unwrap_or(f64::NAN));
                }
            }
            self.better.fresh(key, values);
        }
        // the check: made up from A's statistic (the part it depends on)
        let part = match s.model {
            Model::Coin | Model::Counts => a.iter().sum::<f64>().round() as u64,
            _ => 0,
        };
        let key = (s.model, s.n, part, s.seed, 1);
        if self.check.key != Some(key) {
            let mut rng = Rng::new(0xC4EC ^ s.seed.wrapping_mul(17) ^ s.model.index() as u64);
            let values: Vec<f64> = (0..PILE).map(|_| check_value(s.model, &made_up(s.model, a, &mut rng)).unwrap_or(f64::NAN)).collect();
            self.check.fresh(key, vec![values]);
        }
    }

    /// The films and the orders' runs, `dt` seconds of the scene's time on; the runs
    /// within the frame's allowance of real time.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        if self.setup.model == Model::Coin && self.setup.lens == Lens::Orders {
            let budget = crate::clock::frame_budget(real_dt, 0.004);
            // (slices of runs while there is time, at most so many in a frame)
            let mut done = 0;
            while !(self.orders.done(0) && self.orders.done(1)) && done < 400_000 && !budget.spent() {
                self.orders.work(20_000);
                done += 20_000;
            }
            // the film does not run ahead of the runs made
            let made = self.orders.kept[0].len().min(self.orders.kept[1].len());
            let behind = !(self.orders.done(0) && self.orders.done(1)) && (self.orders.film.at() + 1.0) as usize > made;
            if !behind {
                self.orders.film.advance(dt);
            }
        }
        match self.setup.lens {
            Lens::Better => {
                self.better.film.advance(dt);
            }
            Lens::Check => {
                self.check.film.advance(dt);
            }
            Lens::Orders => {}
        }
    }

    /// Everything at once (the tests).
    #[cfg(test)]
    fn finish(&mut self) {
        while !(self.orders.done(0) && self.orders.done(1)) {
            self.orders.work(1_000_000);
        }
        for film in [&mut self.orders.film, &mut self.better.film, &mut self.check.film] {
            film.seek(film.end());
            film.pause();
        }
    }

    fn lens_running(&self) -> bool {
        match self.setup.lens {
            Lens::Orders => self.setup.model == Model::Coin && (self.orders.film.playing || !(self.orders.done(0) && self.orders.done(1))),
            Lens::Better => self.better.film.playing,
            Lens::Check => self.check.film.playing,
        }
    }

    fn lens_film(&mut self) -> &mut Film {
        match self.setup.lens {
            Lens::Orders => &mut self.orders.film,
            Lens::Better => &mut self.better.film,
            Lens::Check => &mut self.check.film,
        }
    }

    // ----- what is read off -------------------------------------------------------------------

    /// Do A and B have the same statistic?
    fn same(&self) -> bool {
        same_statistic(self.setup.model, &self.samples[0], &self.samples[1])
    }

    /// What is read off the samples, brought up to date (worked out again only when the
    /// samples or the settings have changed: a Cauchy's peak is a search).
    fn measure(&mut self) {
        let s = self.setup;
        let key = key_of(&[&self.samples[0], &self.samples[1]], &[s.model.index() as u64, s.n as u64, s.truth.to_bits()]);
        if self.measured.key == Some(key) {
            return;
        }
        let m = s.model;
        let peaks = [0, 1].map(|k| if m == Model::Bell { bell_peak(&self.samples[k]) } else { Some((peak(m, &self.samples[k]), 0.0)) });
        let goal = self.lik_goal();
        let range = [goal[0] as f64, goal[1] as f64, (goal[2] as f64).max(0.02), goal[3] as f64];
        let gap = curve_gap(m, &self.samples[0], &self.samples[1], range);
        let ratio = self.ratio_text();
        self.measured = Measured { key: Some(key), peaks, lik_goal: goal, gap, ratio };
    }

    /// The likelihood chart's goal, as last measured.
    fn lik_goal_kept(&self) -> Vec<f32> {
        if self.measured.lik_goal.len() == 4 {
            self.measured.lik_goal.clone()
        } else {
            self.lik_goal()
        }
    }

    /// The likelihood chart's goal: x from, x to (and for the bell, σ from and to).
    fn lik_goal(&self) -> Vec<f32> {
        let s = &self.setup;
        let pad = |lo: f64, hi: f64, share: f64| {
            let w = (hi - lo).max(1e-6);
            (lo - share * w, hi + share * w)
        };
        if s.model == Model::Bell {
            let (mut mu0, mut mu1, mut s0, mut s1) = (s.truth, s.truth, 1.0f64, 1.0f64);
            for xs in &self.samples {
                for (mu, sigma) in bell_contour(xs, CONTOURS[2], 64) {
                    mu0 = mu0.min(mu);
                    mu1 = mu1.max(mu);
                    s0 = s0.min(sigma);
                    s1 = s1.max(sigma);
                }
            }
            let (mu0, mu1) = pad(mu0, mu1, 0.1);
            let (_, s1) = pad(s0, s1, 0.1);
            return vec![mu0 as f32, mu1 as f32, 0.0, s1.max(0.2) as f32];
        }
        if s.model == Model::Coin {
            return vec![0.0, 1.0, 0.0, 1.12];
        }
        let (mut lo, mut hi) = (s.truth, s.truth);
        for xs in &self.samples {
            let (a, b) = reach(s.model, xs, 7.0);
            lo = lo.min(a);
            hi = hi.max(b);
        }
        let (mut lo, hi) = pad(lo, hi, 0.08);
        if matches!(s.model, Model::Counts | Model::Waits | Model::Uniform) {
            lo = lo.max(0.0);
        }
        vec![lo as f32, hi as f32, 0.0, 1.12]
    }

    /// The strips' goal: the values' range, with the truth's bulk.
    fn strip_goal(&self) -> Vec<f32> {
        let s = &self.setup;
        let all: Vec<f64> = self.samples.iter().flatten().copied().filter(|v| v.is_finite()).collect();
        let (mut lo, mut hi) = (all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        if !(lo.is_finite() && hi.is_finite()) {
            (lo, hi) = (0.0, 1.0);
        }
        let (lo, hi) = match s.model {
            Model::Coin => (0.0, 1.0),
            Model::Counts => (-0.6, hi.max(Law::quantile(&Dist::Poisson { mean: s.truth }, 0.99)) + 0.6),
            Model::Waits => (0.0, hi.max(-(0.1f64).ln() / s.truth) * 1.06),
            Model::BellMean | Model::Bell => {
                let (a, b) = (lo.min(s.truth - 2.5), hi.max(s.truth + 2.5));
                (a - 0.05 * (b - a), b + 0.05 * (b - a))
            }
            Model::Uniform => (0.0, hi.max(s.truth) * 1.06),
            // (a Cauchy sample reaches far: the strip shows the middle, and says how
            // many lie beyond)
            Model::Cauchy => {
                let m = quantile_of(&sorted(&self.samples[0]), 0.5);
                let c = if m.is_finite() { 0.5 * (m + s.truth) } else { s.truth };
                (c - 5.0, c + 5.0)
            }
        };
        vec![lo as f32, hi as f32]
    }

    /// The third chart's goal x range.
    fn lens_goal(&self) -> Vec<f32> {
        let s = &self.setup;
        match s.lens {
            Lens::Orders => {
                let c = choose(s.n, self.orders.k).max(1) as f32;
                vec![-0.5, c - 0.5]
            }
            Lens::Better => {
                let (r, _) = est_range(s.model, s.truth);
                vec![r[0] as f32, r[1] as f32]
            }
            Lens::Check => {
                let seen = self.check_marks();
                let (r, _) = check_range(s.model, s.n, &[seen[0].unwrap_or(f64::NAN), seen[1].unwrap_or(f64::NAN)]);
                vec![r[0] as f32, r[1] as f32]
            }
        }
    }

    /// A's and B's values of the check (B's only where the pile made from A's statistic
    /// is B's too: the statistic is the same, or the check does not depend on it).
    fn check_marks(&self) -> [Option<f64>; 2] {
        let m = self.setup.model;
        let a = check_value(m, &self.samples[0]);
        let b = if m.whole() && !self.same() { None } else { check_value(m, &self.samples[1]) };
        [a, b]
    }

    /// Each sample's dots: their values, then the levels they stand on (counts that
    /// coincide stand in a column).
    ///
    /// Counts that coincide are set side by side across their whole number's slot, as
    /// many as fit, and the rest in rows above: the offsets of a row add up to nothing,
    /// so the sum of the values as drawn is the sum of the counts.
    fn dots_goal(&self, which: usize) -> Vec<f32> {
        let xs = &self.samples[which];
        let counts = self.setup.model == Model::Counts;
        let (per, dot) = (self.look.per_unit, self.look.dot);
        let room = if per > 0.0 && dot > 0.0 { (0.9 * per / (dot + 1.0)).floor().max(1.0) as usize } else { 1 };
        let mut out: Vec<f32> = Vec::with_capacity(2 * xs.len());
        let mut levels = Vec::with_capacity(xs.len());
        for (i, v) in xs.iter().enumerate() {
            if !counts {
                out.push(*v as f32);
                levels.push(0.0);
                continue;
            }
            let j = xs[..i].iter().filter(|w| *w == v).count();
            let all = xs.iter().filter(|w| *w == v).count();
            let (row, col) = (j / room, j % room);
            let in_row = room.min(all - row * room);
            let dx = if per > 0.0 { (col as f32 - 0.5 * (in_row as f32 - 1.0)) * (dot + 1.0) / per } else { 0.0 };
            out.push(*v as f32 + dx);
            levels.push(row as f32);
        }
        out.extend(levels);
        out
    }
}

// ----- the layout ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the strips and the likelihood: the window is too small for the rest.
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    models: Vec<Rect>,
    /// The strips: each the rectangle its dots stand in, on its bottom edge.
    strips: [Rect; 2],
    /// Where B's buttons start (top-left), and their height.
    actions: Vec2,
    button_h: f32,
    lik: Rect,
    /// The third chart's tabs' row (from, to, top), and its rectangle.
    tabs: (f32, f32, f32),
    lens: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 760.0;
        let compact = view.y < if narrow { 600.0 } else { 520.0 } || view.x < 300.0;
        let (big, text, small) = if narrow { (12.0, 11.5, 10.5) } else { (13.5, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 22.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let button_h = if narrow { 24.0 } else { 26.0 };
        let mut top = inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let mut models = Vec::new();
        if !compact {
            if narrow {
                models.extend(plot::even_row(4, side, view.x - side, top, button_h, 4.0));
                models.extend(plot::even_row(3, side, view.x - side, top + button_h + 4.0, button_h, 4.0));
                top += 2.0 * button_h + 4.0;
            } else {
                models.extend(plot::even_row(7, side, view.x - side, top, button_h, 6.0));
                top += button_h;
            }
            top += if narrow { 8.0 } else { 12.0 };
        }
        let (head, tall, gap) = if narrow { (17.0, 28.0, 21.0) } else { (19.0, 34.0, 24.0) };
        let (x0, x1) = (side + 8.0, view.x - side - 8.0);
        let a = r(x0, top + head, x1, top + head + tall);
        let b = r(x0, a.1.y + gap + head, x1, a.1.y + gap + head + tall);
        // (under B: its axis's numbers)
        let below = b.1.y + if narrow { 20.0 } else { 24.0 };
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            models,
            strips: [a, b],
            actions: Vec2::new(side, below),
            button_h,
            lik: none,
            tabs: (0.0, 0.0, 0.0),
            lens: none,
        };
        if compact {
            lay.lik = r(side + 36.0, below + 46.0, view.x - side - 6.0, view.y - 34.0);
            return lay;
        }
        let charts = below + button_h + if narrow { 10.0 } else { 16.0 };
        if narrow {
            let rest = view.y - 34.0 - (charts + 40.0) - 30.0 - 6.0 - button_h - 8.0 - 40.0;
            let h = (rest * 0.5).max(30.0);
            lay.lik = r(side + 34.0, charts + 40.0, view.x - side - 6.0, charts + 40.0 + h);
            let tabs_y = lay.lik.1.y + 30.0 + 6.0;
            lay.tabs = (side, view.x - side, tabs_y);
            lay.lens = r(side + 34.0, tabs_y + button_h + 8.0 + 40.0, view.x - side - 6.0, view.y - 34.0);
        } else {
            let mid = view.x * 0.5;
            let chart_top = charts + button_h + 10.0 + 44.0;
            lay.lik = r(side + 42.0, chart_top, mid - 26.0, view.y - 40.0);
            lay.tabs = (mid + 10.0, view.x - side, charts);
            lay.lens = r(mid + 50.0, chart_top, view.x - side - 10.0, view.y - 40.0);
        }
        lay
    }
}

// ----- the frame ---------------------------------------------------------------------------

// The kinds of lines drawn, each its own batch (see `plot::apart`).
const K_CURVE_A: u8 = OWN;
const K_CURVE_B: u8 = OWN + 1;
const K_LEADERS: u8 = OWN + 2;
const K_LENS: u8 = OWN + 3;
const K_LENS_DASH: u8 = OWN + 4;
const K_STRIP_MARKS: u8 = OWN + 5;
const K_BOXES: u8 = OWN + 6;
const K_LIK_LEADERS: u8 = OWN + 7;
const K_LENS_LEADERS: u8 = OWN + 8;
// and of dots
const D_PEAKS: u8 = 0;

/// An estimate that only uses part of the sample.
const PLAIN: Color = Color::hex(0xAEB6C6);

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, K_CURVE_A, K_CURVE_B, K_LEADERS, K_LENS, K_STRIP_MARKS, K_BOXES, K_LIK_LEADERS, K_LENS_LEADERS],
        &[MARKS, K_LENS_DASH, K_STRIP_MARKS],
        &[D_PEAKS],
    );
}

/// A draggable dot at a point of the screen (`size` pixels across): where the pointer
/// has taken it, while it is being dragged.
fn grip(f: &mut Frame, id: u32, at: Vec2, size: f32, color: Color) -> Option<Vec2> {
    let mut p = f.cam.pick_ground(at * f.px)?;
    if f.drag3_sized(id, &mut p, Some(Vec3::Z), color, size) {
        on_screen(f, p)
    } else {
        None
    }
}

/// The rectangles of a coin's tosses on a strip, in a row at its middle.
fn toss_cells(rect: Rect, n: usize) -> Vec<Rect> {
    let (w, h) = (rect.1.x - rect.0.x, rect.1.y - rect.0.y);
    let size = (h - 2.0).min(w / n.max(1) as f32 - 4.0).clamp(4.0, 32.0);
    let step = size + (w / n.max(1) as f32 - size).clamp(2.0, 10.0);
    let row = n as f32 * step - (step - size);
    let x0 = rect.0.x + (0.5 * (w - row)).max(0.0);
    (0..n)
        .map(|i| {
            let x = x0 + i as f32 * step;
            (Vec2::new(x, rect.1.y - size), Vec2::new(x + size, rect.1.y))
        })
        .collect()
}

impl Scene for Sufficient {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.look.moving || self.lens_running()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some(if self.setup.model == Model::Coin {
            "a toss: click to turn it over    buttons over the picture: click"
        } else {
            "a dot on a strip: drag it    buttons over the picture: click"
        })
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"A statistic is a number worked out from a sample: its sum, its mean, its largest value. It is sufficient for the parameter of a model when, once it is known, the rest of the sample says nothing more about that parameter: given the statistic, what is left over is noise whose distribution is the same whatever the parameter is. So anyone told only the statistic can make up a sample that is, in distribution, as good as the real one. In the likelihood it shows as a factorisation: $T$ is sufficient for $\theta$ exactly when the density of the data splits as",
        );
        ui::equation(ui, r"f(x_1, \ldots, x_n \mid \theta) = g\big(T(x), \theta\big)\, h(x)");
        ui::note(
            ui,
            r"with $g$ depending on the data only through $T$ and $h$ free of $\theta$. Two samples with the same $T$ then have likelihood curves that differ only by a constant factor: the same peak, the same shape, the same likelihood interval, and with the same prior the same posterior. Sufficient is always for the parameter of this model: the part of the data the statistic throws away is where a wrong model can show itself, and this model's likelihood never looks at it.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The model");
        let names: Vec<&str> = MODELS.iter().map(|m| m.tab(false)).collect();
        let mut which = self.setup.model.index();
        if ui::choice(ui, &names, &mut which) {
            if let Some(m) = MODELS.get(which) {
                self.take_model(*m);
            }
        }
        ui::note(ui, self.setup.model.about());
        ui::note(
            ui,
            r"Which models have a summary? The first five are exponential families: their likelihood depends on the values only through the sum over the sample of a statistic $T(x)$, one or two numbers however large the sample. Among models with smooth densities whose possible values do not depend on the parameter, only exponential families have, for independent values, a sufficient statistic that is a smooth function of them with a fixed number of components whatever the size of the sample (the Pitman–Koopman–Darmois theorem). The uniform on 0 to $\theta$ escapes the condition: its possible values depend on $\theta$, and its largest value alone is sufficient. The Cauchy meets it and is not an exponential family: nothing less than the whole sorted sample will do.",
        );

        ui::section(ui, "The samples");
        let mut s = self.setup;
        let (lo, hi) = s.model.sizes();
        let mut n = s.n;
        let mut changed = ui::slider_int(ui, "values in each sample $n$", &mut n, lo..=hi);
        let (a, b) = s.model.truths();
        let mut truth = s.truth as f32;
        changed |= ui::slider(ui, &format!("$A$ is drawn with ${}$", s.model.param()), &mut truth, a as f32..=b as f32);
        if changed {
            s.n = n;
            s.truth = truth as f64;
            self.apply(s);
        }
        ui::note(ui, "$A$ is drawn from the model with this value of the parameter (the green mark); every sample on the picture is simulated.");
        let mut options: Vec<(&str, Source)> = vec![("$B$: made up from $A$'s statistic", Source::MadeUp), ("$B$: a sample of its own", Source::Own)];
        match self.setup.model {
            Model::Coin => options.push((r"$B$: a coin with $p = 0.8$, $A$'s count", Source::Second)),
            Model::Counts => options.push(("$B$: clustered counts, $A$'s total", Source::Clustered)),
            Model::Cauchy => options.push(("$B$: same mean, median, quartiles", Source::Matched)),
            _ => {}
        }
        let words: Vec<&str> = options.iter().map(|o| o.0).collect();
        let mut picked = options.iter().position(|o| o.1 == self.setup.source).unwrap_or(0);
        if ui::choice(ui, &words, &mut picked) {
            if let Some(o) = options.get(picked) {
                self.take_source(o.1);
            }
        }
        match ui::buttons(ui, &["new $A$", "make $B$ again"]) {
            Some(0) => self.new_a(true),
            Some(1) => self.make_b(true),
            _ => {}
        }
        ui::note(ui, made_up_note(self.setup.model));
        if let Some(why) = self.failed {
            ui::note(ui, why);
        }

        ui::section(ui, "The third chart");
        let available = lenses(self.setup.model);
        let names: Vec<&str> = available.iter().map(|l| l.tab(false)).collect();
        let mut lens = available.iter().position(|l| *l == self.setup.lens).unwrap_or(0);
        if ui::choice(ui, &names, &mut lens) {
            if let Some(l) = available.get(lens) {
                self.setup.lens = *l;
                self.refresh();
            }
        }
        ui::note(ui, match self.setup.lens {
            Lens::Orders => r"Runs of the same number of tosses from a coin with $p = 0.3$ and from one with $p = 0.8$, only those with $A$'s count of heads kept, and how often each order of the heads came.",
            Lens::Better => r"An unbiased estimate made from part of the sample (grey), and the same averaged over all the samples that share the statistic (yellow): still unbiased, and never more variable (the Rao–Blackwell theorem, for squared error). 2 000 samples drawn from the model as $A$ is.",
            Lens::Check => "2 000 samples made up from $A$'s statistic, which need no value of the parameter: what the model says the part the statistic throws away should look like. Where $A$ or $B$ falls far out in the pile, the model, not the parameter, is in doubt.",
        });
        if self.setup.lens == Lens::Check {
            ui::note(ui, check_about(self.setup.model));
        }

        ui::section(ui, "Reading the picture");
        let mut key: Vec<(Color, &str)> = vec![
            (DATA, "cyan: sample $A$, its statistic, and its likelihood curve (the wide line)"),
            (OTHER, "orange: sample $B$ and its likelihood curve (the thin line, drawn over $A$'s: where the two are one curve, the orange runs inside the cyan)"),
            (TRUTH, "green: the value of the parameter $A$ was drawn from"),
            (ESTIMATE, r"yellow: each curve's peak, the maximum likelihood estimate $\hat\theta$"),
            (pal::DIM, "dashed across the likelihood: 1.92 below the peak in logarithms, where the likelihood interval ends"),
        ];
        if self.setup.model == Model::Bell {
            key.push((pal::DIM, r"for the bell with both unknown, each sample's likelihood is a surface over $\mu$ and $\sigma$: its contours 0.5, 1.92 and 4.5 below the peak in logarithms (0.61, 0.15 and 0.011 of it)"));
        }
        match self.setup.lens {
            Lens::Orders => {
                key.push((DATA, r"cyan bars: how often each order came among the kept runs of the coin with $p = 0.3$"));
                key.push((OTHER, r"orange bars: the same for the coin with $p = 0.8$"));
                key.push((ASSUMED, "purple dashed: every order equally likely"));
            }
            Lens::Better => {
                key.push((PLAIN, "grey: a crude unbiased estimate, from part of the sample"));
                key.push((pal::BLUE, "blue, where there is one: another unbiased estimate, to compare"));
                key.push((ESTIMATE, "yellow: the crude one averaged over the samples that share the statistic"));
                key.push((TRUTH, "green: the true value they estimate; the bar under each pile, one standard deviation either side of its mean"));
            }
            Lens::Check => {
                key.push((ASSUMED, "purple: the check in 2 000 samples made up from $A$'s statistic"));
                key.push((DATA, "cyan line: $A$'s value; orange line: $B$'s"));
            }
        }
        ui::key(ui, &key);

        ui::section(ui, "Words");
        ui::term(ui, "Statistic:", r"a number (or a few) worked out from a sample, $T(x)$: a sum, a mean, the largest value.");
        ui::term(ui, "Sufficient:", r"for the parameter of a model: given $T$, the distribution of the sample does not involve the parameter. The whole sample is always sufficient; the question is how much less will do.");
        ui::term(ui, "Factorisation:", r"$f(x \mid \theta) = g(T(x), \theta)\, h(x)$, the test for sufficiency.");
        ui::term(ui, "Likelihood:", r"the chance (or density) of the sample seen, as a function of the parameter. Drawn here divided by its own peak, which keeps its shape and puts its top at 1.");
        ui::term(ui, "Likelihood interval:", "the values within 1.92 of the peak in logarithms (at least 0.1466 of it).");
        ui::term(ui, "Made up from the statistic:", "a sample drawn from the distribution of samples given the statistic, which needs no value of the parameter.");
        ui::term(ui, "Unbiased:", "right on average over all the samples the model can give.");
        ui::term(ui, "Rao–Blackwell theorem:", "averaging an unbiased estimate (with a finite variance) over the samples with the same sufficient statistic gives an estimate that is still unbiased and whose variance, its mean squared error, is never larger, and smaller unless the estimate already depended on the statistic alone.");
        ui::term(ui, "Exponential family:", r"a model whose density is $h(x)\exp(\eta \cdot T(x) - A(\eta))$; its samples have the sufficient statistic $\sum T(x_i)$.");
        ui::term(ui, "Quartiles:", r"the values a quarter and three quarters of the way along the sorted sample: the $((n - 1)/4 + 1)$-th and the $(3(n - 1)/4 + 1)$-th, between two where that falls between.");

        ui::section(ui, "Numbers");
        self.measure();
        let m = self.setup.model;
        let [a, b] = &self.samples;
        ui::readout_colored(ui, "$A$'s statistic", strip_value(&statistic_text(m, a, false)), DATA);
        ui::readout_colored(ui, "$B$'s statistic", strip_value(&statistic_text(m, b, false)), OTHER);
        ui::readout(ui, "the same?", if self.same() { "yes" } else { "no" });
        if m == Model::Bell {
            if let (Some(pa), Some(pb)) = (bell_peak(a), bell_peak(b)) {
                ui::readout(ui, r"peaks $(\hat\mu, \hat\sigma)$, $A$ and $B$", format!("$({}, {})$, $({}, {})$", num_sig(pa.0, 3), num_sig(pa.1, 3), num_sig(pb.0, 3), num_sig(pb.1, 3)));
            }
        } else {
            let [pa, pb] = self.measured.peaks.map(|p| p.map_or(f64::NAN, |p| p.0));
            ui::readout(ui, &format!(r"peaks $\hat{{{}}}$, $A$ and $B$", m.param()), format!("${}$, ${}$", num_sig(pa, 4), num_sig(pb, 4)));
        }
        ui::readout(ui, "largest gap between the curves", format!("${}$", num_sig(self.measured.gap, 2)));
        if let Some(text) = &self.measured.ratio {
            ui::readout(ui, "$B$'s likelihood over $A$'s", text.as_str());
        }
        self.lens_numbers(ui);
        ui::see_also(
            ui,
            &[
                ("likelihood", "the likelihood and its peak"),
                ("expfamily", "the exponential family, whose members all have a summary"),
                ("estimators", "bias, variance and mean squared error"),
                ("fisherinfo", "how much a sample says about a parameter"),
                (own_scene(m).0, own_scene(m).1),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        self.advance(f.dt, f.real_dt);
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        if !tiny {
            self.hand(f, &lay);
        }
        self.measure();
        let goal = self.strip_goal();
        let width = lay.strips[0].1.x - lay.strips[0].0.x;
        self.look.per_unit = width / (goal[1] - goal[0]).max(1e-6);
        self.look.dot = if lay.narrow { 10.0 } else { 12.0 };
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        self.draw_strips(f, &lay);
        self.draw_likelihood(f, &lay);
        if !lay.compact {
            self.draw_lens(f, &lay);
        }
    }
}

/// The scene of the model's own distribution, for the links.
fn own_scene(m: Model) -> (&'static str, &'static str) {
    match m {
        Model::Coin => ("bernoulli", "the coin's count: the binomial"),
        Model::Counts => ("poisson", "the Poisson distribution"),
        Model::Waits => ("exponential", "the exponential distribution"),
        Model::BellMean | Model::Bell => ("normal", "the normal distribution"),
        Model::Uniform => ("uniform", "the uniform distribution and its largest value"),
        Model::Cauchy => ("heavytails", "heavy tails and the Cauchy curve"),
    }
}

/// How B is made up from A's statistic, model by model.
fn made_up_note(m: Model) -> &'static str {
    match m {
        Model::Coin => "Made up from $A$'s count: the same number of heads in an order chosen at random, every order equally likely. No $p$ is needed.",
        Model::Counts => "Made up from $A$'s total: each of the total's events put into one of the $n$ counts at random. No $\\lambda$ is needed.",
        Model::Waits => "Made up from $A$'s sum: the sum cut into $n$ pieces at $n - 1$ points chosen evenly at random. No $\\lambda$ is needed.",
        Model::BellMean => r"Made up from $A$'s mean: $n$ standard normal numbers less their own mean, added to $A$'s mean. No $\mu$ is needed ($\sigma$ is known).",
        Model::Bell => r"Made up from $A$'s mean and spread: $n$ standard normal numbers made to have mean 0 and spread 1, then scaled to $A$'s. No $\mu$ or $\sigma$ is needed.",
        Model::Uniform => r"Made up from $A$'s largest value: that value at a place chosen at random, the rest spread evenly below it. No $\theta$ is needed.",
        Model::Cauchy => "Made up from $A$'s values, sorted: the same values, shuffled. The order they came in is all that can be forgotten.",
    }
}

/// A statistic's text without the words a strip puts round it (for a read-out).
fn strip_value(text: &str) -> String {
    text.to_string()
}

impl Sufficient {
    /// B's likelihood over A's, as a read-out: the same at every value of the parameter
    /// when the statistics agree (the ratio of the factors free of it).
    fn ratio_text(&self) -> Option<String> {
        let m = self.setup.model;
        let [a, b] = &self.samples;
        let (t1, t2) = if m == Model::Bell {
            ([self.setup.truth, 1.0], bell_peak(a).map(|p| [p.0, p.1])?)
        } else {
            ([self.setup.truth, 0.0], [peak(m, a), 0.0])
        };
        let (r1, r2) = (ln_ratio(m, a, b, t1), ln_ratio(m, a, b, t2));
        if !(r1.is_finite() && r2.is_finite()) {
            return None;
        }
        Some(if (r1 - r2).abs() <= 1e-9 * (1.0 + r1.abs()) {
            format!("${}$ at every ${}$", num_sig(r1.exp(), 3), m.param())
        } else {
            format!(r"${}$ at the truth, ${}$ at $A$'s peak", num_sig(r1.exp(), 3), num_sig(r2.exp(), 3))
        })
    }

    fn lens_numbers(&self, ui: &mut egui::Ui) {
        let s = &self.setup;
        match s.lens {
            Lens::Orders => {
                if s.model != Model::Coin {
                    return;
                }
                for (c, color) in [(0usize, DATA), (1, OTHER)] {
                    let shown = self.orders.shown(c);
                    ui::readout_colored(
                        ui,
                        &format!(r"$p = {}$: runs kept", num_short(ORDER_P[c], 2)),
                        format!("{} of {}", num_count(shown), num_count(self.orders.runs_for(c, shown))),
                        color,
                    );
                }
                // (a test of two piles of a handful of runs each says nothing)
                let counts = [self.orders.shown(0), self.orders.shown(1)];
                if let Some((stat, df, p)) = self.orders.alike(counts).filter(|_| counts[0] >= 50 && counts[1] >= 50) {
                    ui::readout(ui, &format!(r"chi-square of the two piles ({df} df)"), format!("${}$, $p = {}$", num_sig(stat, 3), num_sig(p, 2)));
                }
            }
            Lens::Better => {
                let shown = self.better.shown();
                ui::readout(ui, "samples drawn", num_count(shown));
                ui::readout(ui, "true value", format!("${}$", num_sig(target(s.model, s.truth), 3)));
                for (r, e) in contest(s.model).iter().enumerate() {
                    if let Some((m, v)) = self.better.moments(r, shown) {
                        ui::readout_colored(ui, est_name(s.model, *e), format!("mean ${}$, var ${}$", num_sig(m, 3), num_sig(v, 3)), est_color(*e));
                    }
                    ui::readout(ui, "  variance, exactly", format!("${}$", num_sig(exact_variance(s.model, *e, s.truth, s.n), 3)));
                }
            }
            Lens::Check => {
                let shown = self.check.shown();
                let values: Vec<f64> = self.check.rows.first().map(|r| r[..shown.min(r.len())].to_vec()).unwrap_or_default();
                ui::readout(ui, "samples made up", num_count(shown));
                let marks = self.check_marks();
                for (k, (who, color)) in [("$A$", DATA), ("$B$", OTHER)].into_iter().enumerate() {
                    if let Some(v) = marks[k] {
                        let far = as_far(&values, v).map_or("".to_string(), |share| format!(", {} % of the pile as far out", num(100.0 * share, 0)));
                        ui::readout_colored(ui, &format!("{who}'s value"), format!("${}${far}", num_sig(v, 3)), color);
                    }
                }
            }
        }
    }

    // ----- the hand ----------------------------------------------------------------------------

    /// The buttons over the picture.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        for (i, m) in MODELS.iter().enumerate() {
            if let Some(r) = lay.models.get(i) {
                let on = self.setup.model == *m;
                if plot::button(f, *r, m.tab(lay.narrow), lay.small, on) && !on {
                    self.take_model(*m);
                }
            }
        }
        // B's buttons
        let words = self.action_words(lay.narrow);
        let texts: Vec<&str> = words.iter().map(|w| w.0).collect();
        let rects = plot::button_row(f, &texts, lay.actions.x, lay.actions.y, lay.button_h, lay.small, 6.0);
        for (r, (_, what)) in rects.iter().zip(&words) {
            let on = matches!(what, Action::Source(src) if *src == self.setup.source && !self.by_hand[1]);
            if plot::button(f, *r, words.iter().find(|w| w.1 == *what).map_or("", |w| w.0), lay.small, on) {
                match what {
                    Action::NewA => self.new_a(true),
                    Action::Source(src) => self.take_source(*src),
                }
            }
        }
        // the third chart's tabs, and its film's button
        let available = lenses(self.setup.model);
        let (x0, x1, y) = lay.tabs;
        let film_w = if lay.narrow { 70.0 } else { 86.0 };
        let row = plot::even_row(available.len(), x0, x1 - film_w - 8.0, y, lay.button_h, 6.0);
        for (r, l) in row.iter().zip(available) {
            let on = self.setup.lens == *l;
            if plot::button(f, *r, l.tab(lay.narrow), lay.small, on) && !on {
                self.setup.lens = *l;
                self.refresh();
            }
        }
        let film_rect = (Vec2::new(x1 - film_w, y), Vec2::new(x1, y + lay.button_h));
        let word = self.lens_film().word();
        if plot::button(f, film_rect, word, lay.small, false) {
            self.lens_film().click();
        }
    }

    /// What B's buttons say and do.
    fn action_words(&self, narrow: bool) -> Vec<(&'static str, Action)> {
        let m = self.setup.model;
        let mut out = vec![
            (if narrow { "new $A$" } else { "new sample $A$" }, Action::NewA),
            (if narrow { "$B$ made up" } else { "$B$: made up from $A$'s statistic" }, Action::Source(Source::MadeUp)),
            (if narrow { "$B$ own" } else { "$B$: a sample of its own" }, Action::Source(Source::Own)),
        ];
        match m {
            Model::Coin => out.push((if narrow { r"$B$: $p = 0.8$" } else { r"$B$: coin $p = 0.8$, $A$'s count" }, Action::Source(Source::Second))),
            Model::Counts => out.push((if narrow { "$B$ clustered" } else { "$B$: clustered, $A$'s total" }, Action::Source(Source::Clustered))),
            Model::Cauchy => out.push((if narrow { "$B$ quartiles" } else { "$B$: $A$'s mean, median, quartiles" }, Action::Source(Source::Matched))),
            _ => {}
        }
        out
    }

    /// The visitor's hand on the strips: a dot dragged, a toss clicked.
    fn hand(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.setup.model;
        let pointer = plot::pointer(f);
        if m == Model::Coin {
            for (which, rect) in lay.strips.iter().enumerate() {
                let cells = toss_cells(*rect, self.samples[which].len());
                if pointer.is_some_and(|p| plot::within(p, (rect.0 - Vec2::splat(4.0), rect.1 + Vec2::splat(4.0)), 0.0)) {
                    f.handles.claim_clicks();
                }
                if !f.clicked_canvas() {
                    continue;
                }
                if let Some(p) = pointer {
                    if let Some(i) = cells.iter().position(|c| plot::within(p, *c, 2.0)) {
                        if let Some(v) = self.samples[which].get_mut(i) {
                            *v = 1.0 - *v;
                            self.by_hand[which] = true;
                            self.refresh();
                        }
                    }
                }
            }
            return;
        }
        let range = self.strip_range();
        let mut moved: Option<(usize, usize, f64)> = None;
        let size = self.look.dot.max(4.0);
        for which in 0..2 {
            let p = Plot::new(lay.strips[which], range, [0.0, 1.0]);
            let n = self.samples[which].len();
            let shown = &self.look.dots[which].shown;
            // (rows of coinciding counts closer together where they would not fit)
            let tallest = shown.get(n..).map_or(0.0, |l| l.iter().copied().fold(0.0f32, f32::max));
            let room = p.height() + 6.0 - size;
            let step = if tallest > 0.0 { (room / tallest).min(size + 1.0).max(2.0) } else { size + 1.0 };
            for i in 0..n {
                let (x, level) = (shown.get(i).copied().unwrap_or(0.0), shown.get(n + i).copied().unwrap_or(0.0));
                let at = Vec2::new(p.px_x(x as f64), p.rect.1.y - 0.5 * size - 1.0 - level * step);
                // (one beyond the strip is not offered: it is written as beyond)
                if !(at.x >= p.rect.0.x - 1.0 && at.x <= p.rect.1.x + 1.0) {
                    continue;
                }
                let color = if which == 0 { DATA } else { OTHER };
                if let Some(to) = grip(f, 100 + (which * 100 + i) as u32, at, size, color) {
                    let x = p.x_at(to.x.max(p.rect.0.x).min(p.rect.1.x));
                    moved = Some((which, i, x));
                }
            }
        }
        if let Some((which, i, x)) = moved {
            if self.held.is_none() {
                self.held_goals = Some((self.look.strip.shown.clone(), self.look.lik.shown.clone()));
            }
            self.held = Some((which, i));
            let x = match m {
                Model::Counts => x.round().max(0.0).min(60.0),
                Model::Waits => x.max(0.01),
                Model::Uniform => x.max(0.001),
                _ => x,
            };
            if let Some(v) = self.samples[which].get_mut(i) {
                if *v != x {
                    *v = x;
                    self.by_hand[which] = true;
                    self.refresh();
                }
            }
        } else if !f.handles.dragging() {
            self.held = None;
            self.held_goals = None;
        }
    }

    /// The strips' x range as drawn.
    fn strip_range(&self) -> [f64; 2] {
        let g = &self.look.strip.shown;
        if g.len() == 2 {
            [g[0] as f64, g[1] as f64]
        } else {
            let goal = self.strip_goal();
            [goal[0] as f64, goal[1] as f64]
        }
    }

    /// Bring the picture `dt` seconds nearer to what the numbers say (`snap`: there at once).
    fn follow(&mut self, dt: f32, snap: bool) {
        let (strip_goal, lik_goal) = match &self.held_goals {
            Some((s, l)) if !s.is_empty() && !l.is_empty() => (s.clone(), l.clone()),
            _ => (self.strip_goal(), self.lik_goal_kept()),
        };
        let lens_goal = self.lens_goal();
        let dots = [self.dots_goal(0), self.dots_goal(1)];
        let rows = self.row_goals();
        let look = &mut self.look;
        if snap {
            look.model = Some(self.setup.model);
            look.settling = false;
            look.strip.snap(&strip_goal);
            look.lik.snap(&lik_goal);
            look.lens.snap(&lens_goal);
            for k in 0..2 {
                look.dots[k].snap(&dots[k]);
            }
            for (bars, (first, heights)) in look.rows.iter_mut().zip(&rows) {
                bars.snap(*first, heights);
            }
            look.moving = false;
            return;
        }
        if look.model != Some(self.setup.model) {
            look.model = Some(self.setup.model);
            look.settling = true;
        }
        let mut moving = look.strip.follow(&strip_goal, dt, false);
        let lik_moving = look.lik.follow(&lik_goal, dt, false);
        look.settling &= lik_moving;
        moving |= lik_moving;
        moving |= look.lens.follow(&lens_goal, dt, false);
        for k in 0..2 {
            // (the dot in the hand is where the hand is)
            if self.held.is_some_and(|h| h.0 == k) {
                look.dots[k].snap(&dots[k]);
            } else {
                moving |= look.dots[k].follow(&dots[k], dt, false);
            }
        }
        for (bars, (first, heights)) in look.rows.iter_mut().zip(&rows) {
            moving |= bars.follow(*first, heights, dt);
        }
        moving |= look.strip_labels.gliding() || look.lik_labels.gliding() || look.lens_labels.gliding();
        look.moving = moving;
    }

    /// The bars of the third chart: for each row (or coin), the first bin and the heights.
    fn row_goals(&self) -> Vec<(i64, Vec<f64>)> {
        let s = &self.setup;
        match s.lens {
            Lens::Orders => {
                if s.model != Model::Coin {
                    return Vec::new();
                }
                let orders = choose(self.orders.n, self.orders.k).max(1);
                (0..2)
                    .map(|c| {
                        let shown = self.orders.shown(c);
                        let per = 1.0 / shown.max(4 * orders) as f64;
                        (0, self.orders.tally(c, shown).iter().map(|t| *t as f64 * per).collect())
                    })
                    .collect()
            }
            Lens::Better => {
                let (r, width) = est_range(s.model, s.truth);
                let shown = self.better.shown();
                let lo = r[0];
                self.better.rows.iter().map(|row| (0, binned(row, shown, lo, r[1], width, 100).0)).collect()
            }
            Lens::Check => {
                let marks = self.check_marks();
                let (r, width) = check_range(s.model, s.n, &[marks[0].unwrap_or(f64::NAN), marks[1].unwrap_or(f64::NAN)]);
                let shown = self.check.shown();
                self.check.rows.iter().map(|row| (0, binned(row, shown, r[0], r[1], width, 100).0)).collect()
            }
        }
    }

    // ----- the strips -------------------------------------------------------------------------

    fn source_words(&self, narrow: bool) -> String {
        let s = &self.setup;
        let base = match (s.source, narrow) {
            (Source::Own, false) => "$B$: a sample of its own from the model".to_string(),
            (Source::Own, true) => "$B$: own sample".to_string(),
            (Source::MadeUp, false) => format!("$B$: made up from $A$'s {} alone", s.model.stat_word()),
            (Source::MadeUp, true) => "$B$: made up".to_string(),
            (Source::Second, false) => r"$B$: a coin with $p = 0.8$, run until it gave $A$'s count".to_string(),
            (Source::Second, true) => r"$B$: $p = 0.8$".to_string(),
            (Source::Clustered, false) => "$B$: clustered counts with $A$'s total".to_string(),
            (Source::Clustered, true) => "$B$: clustered".to_string(),
            (Source::Matched, false) => "$B$: $A$ with three values moved".to_string(),
            (Source::Matched, true) => "$B$: moved".to_string(),
        };
        if self.by_hand[1] {
            format!("{base}, then moved by hand")
        } else {
            base
        }
    }

    fn draw_strips(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let m = s.model;
        let [a, b] = lay.strips;
        hud_panel(f, Vec2::new(a.0.x - 8.0, a.0.y - (if lay.narrow { 19.0 } else { 22.0 })), Vec2::new(b.1.x + 8.0, b.1.y + if lay.narrow { 19.0 } else { 23.0 }));
        let same = self.same();
        let a_words = if lay.narrow {
            "$A$".to_string()
        } else if self.by_hand[0] {
            "$A$: drawn from the model, then moved by hand".to_string()
        } else {
            format!("$A$: drawn from the model, ${} = {}$", m.param(), num_short(s.truth, 3))
        };
        let b_words = self.source_words(lay.narrow);
        let stats = [statistic_text(m, &self.samples[0], lay.narrow), statistic_text(m, &self.samples[1], lay.narrow)];
        let b_stat = if same {
            format!("{}, as $A$'s", stats[1])
        } else {
            stats[1].clone()
        };
        for (k, (words, stat, color)) in [(a_words, stats[0].clone(), DATA), (b_words, b_stat, OTHER)].into_iter().enumerate() {
            let rect = lay.strips[k];
            let y = rect.0.y - 4.0;
            let right = f.text_size(&stat, lay.text).x;
            f.text_px(Vec2::new(rect.1.x, y), stat.as_str(), lay.text, color, Align2::RIGHT_BOTTOM);
            // (the words shortened where they would run into the statistic)
            let room = rect.1.x - rect.0.x - right - 16.0;
            let words = if f.text_size(&words, lay.small).x <= room { words } else if k == 0 { "$A$".to_string() } else { "$B$".to_string() };
            f.text_px(Vec2::new(rect.0.x, y), words, lay.small, color.mix(pal::TEXT, 0.25), Align2::LEFT_BOTTOM);
        }
        if m == Model::Coin {
            for (k, rect) in lay.strips.iter().enumerate() {
                let color = if k == 0 { DATA } else { OTHER };
                let shown = &self.look.dots[k].shown;
                let n = self.samples[k].len();
                for (i, cell) in toss_cells(*rect, n).iter().enumerate() {
                    let fill = shown.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    hud_rect(f, cell.0, cell.1, color.a(0.12 + 0.78 * fill));
                    let edge = [cell.0, Vec2::new(cell.1.x, cell.0.y), cell.1, Vec2::new(cell.0.x, cell.1.y), cell.0];
                    plot::path_of(f, K_BOXES, &edge, 1.0, color.a(0.7));
                    let size = (cell.1.y - cell.0.y) * 0.5;
                    if size >= 7.0 {
                        let face = if fill >= 0.5 { r"$\mathrm{H}$" } else { r"$\mathrm{T}$" };
                        f.text_px((cell.0 + cell.1) * 0.5, face, size, if fill >= 0.5 { pal::WHITE.a(0.9) } else { color.a(0.8) }, Align2::CENTER_CENTER);
                    }
                }
            }
            return;
        }
        let range = self.strip_range();
        let goal = self.strip_goal();
        for (k, rect) in lay.strips.iter().enumerate() {
            let p = Plot::new(*rect, range, [0.0, 1.0]);
            plot::line_of(f, AXES, Vec2::new(rect.0.x, rect.1.y), rect.1, 1.0, pal::DIM.a(0.8));
            if k == 1 && m == Model::Counts {
                // whole numbers only, for counts
                let per = p.width() / (range[1] - range[0]).max(1e-6) as f32;
                let step = if per >= 24.0 { 1.0 } else if per >= 12.0 { 2.0 } else { 5.0 };
                for v in plot::Ticks::stepped(goal[0] as f64, goal[1] as f64, step).values() {
                    let x = p.px_x(v);
                    let seen = if x >= rect.0.x - 0.5 && x <= rect.1.x + 0.5 { 0.8 } else { 0.0 };
                    let x = x.max(rect.0.x).min(rect.1.x);
                    plot::line_of(f, AXES, Vec2::new(x, rect.1.y), Vec2::new(x, rect.1.y + 4.0), 1.0, pal::DIM.a(seen));
                    if seen > 0.0 {
                        f.text_px(Vec2::new(x, rect.1.y + 6.0), num(v, 0), lay.small, pal::DIM, Align2::CENTER_TOP);
                    }
                }
            } else if k == 1 {
                self.look.strip_x.x(f, &p, [goal[0] as f64, goal[1] as f64], "", lay.small);
            }
            // values beyond the strip (a Cauchy's), counted at its ends
            let (below, above) = self.samples[k].iter().fold((0, 0), |(l, h), v| (l + (*v < range[0]) as usize, h + (*v > range[1]) as usize));
            let color = if k == 0 { DATA } else { OTHER };
            if below > 0 {
                f.text_px(Vec2::new(rect.0.x + 2.0, rect.0.y + 2.0), format!("{below} further left"), lay.small, color, Align2::LEFT_TOP);
            }
            if above > 0 {
                f.text_px(Vec2::new(rect.1.x - 2.0, rect.0.y + 2.0), format!("{above} further right"), lay.small, color, Align2::RIGHT_TOP);
            }
        }
        // the truth, where it is a place on the line: across both strips
        let p = Plot::new((a.0, b.1), range, [0.0, 1.0]);
        let seen = if m.on_the_line() && s.truth >= range[0] && s.truth <= range[1] { 0.7 } else { 0.0 };
        let x = p.px_x(s.truth.max(range[0]).min(range[1]));
        plot::dashed_of(f, K_STRIP_MARKS, Vec2::new(x, a.0.y), Vec2::new(x, b.1.y), 1.2, TRUTH.a(seen));
        // the Cauchy's mean, median and quartiles, under each strip
        if m == Model::Cauchy {
            for (k, rect) in lay.strips.iter().enumerate() {
                let q = Plot::new(*rect, range, [0.0, 1.0]);
                let xs = &self.samples[k];
                let sv = sorted(xs);
                let color = if k == 0 { DATA } else { OTHER };
                let y = rect.1.y + 6.0;
                let at = |v: f64| q.px_x(v.max(range[0]).min(range[1]));
                let (q1, md, q3, mn) = (at(quantile_of(&sv, 0.25)), at(quantile_of(&sv, 0.5)), at(quantile_of(&sv, 0.75)), at(mean(xs)));
                let edge = [Vec2::new(q1, y - 3.0), Vec2::new(q3, y - 3.0), Vec2::new(q3, y + 3.0), Vec2::new(q1, y + 3.0), Vec2::new(q1, y - 3.0)];
                plot::path_of(f, K_BOXES, &edge, 1.2, color.a(0.9));
                plot::line_of(f, K_BOXES, Vec2::new(md, y - 5.0), Vec2::new(md, y + 5.0), 2.0, color);
                plot::line_of(f, K_BOXES, Vec2::new(mn - 4.0, y + 7.0), Vec2::new(mn + 4.0, y + 7.0), 2.0, color);
            }
        } else {
            // (the batch is drawn in every frame: empty here)
            plot::path_of(f, K_BOXES, &[], 1.0, Color::CLEAR);
        }
    }

    // ----- the likelihood -------------------------------------------------------------------

    fn lik_plot(&self, lay: &Layout) -> Plot {
        let g = &self.look.lik.shown;
        let goal;
        let g = if g.len() == 4 {
            g
        } else {
            goal = self.lik_goal_kept();
            &goal
        };
        Plot::new(lay.lik, [g[0] as f64, g[1] as f64], [g[2] as f64, g[3] as f64])
    }

    fn draw_likelihood(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.lik_plot(lay);
        if p.tiny() {
            return;
        }
        let s = self.setup;
        let m = s.model;
        p.backing(f, 42.0, 34.0, 46.0, 10.0);
        let title = if m == Model::Bell {
            if lay.narrow {
                r"the likelihood of $(\mu, \sigma)$: contours"
            } else {
                r"the likelihood of $(\mu, \sigma)$ from each sample: three contours"
            }
        } else if lay.narrow {
            "each sample's likelihood, over its peak"
        } else {
            "each sample's likelihood, divided by its own peak"
        };
        p.title(f, title, lay.big);
        // which line is whose, above the chart's right end
        if p.width() > 260.0 {
            let y = p.rect.0.y - 12.0;
            let mut x = p.rect.1.x;
            for (who, width, color) in [("$B$", 1.7, OTHER), ("$A$", 4.5, DATA.a(0.55))] {
                let w = f.text_size(who, lay.small).x;
                f.text_px(Vec2::new(x, y), who, lay.small, color.mix(pal::TEXT, 0.2), Align2::RIGHT_CENTER);
                x -= w + 5.0;
                plot::line_of(f, CURVES, Vec2::new(x - 22.0, y), Vec2::new(x, y), width, color);
                x -= 22.0 + 14.0;
            }
        }
        let goal = self.held_goals.as_ref().map(|g| g.1.clone()).unwrap_or_else(|| self.lik_goal_kept());
        self.look.lik_x.x(f, &p, [goal[0] as f64, goal[1] as f64], m.param_words(), lay.small);
        self.look.lik_y.y(f, &p, [goal[2] as f64, goal[3] as f64], if m == Model::Bell { r"$\sigma$" } else { "likelihood ÷ peak" }, lay.small);
        let (lines, tops) = self.drawn_lines(&p);
        let same = self.same();
        let mut labels = Vec::new();
        if m == Model::Bell {
            // the contours: A's wide, B's thin over them
            for (i, line) in lines.iter().enumerate() {
                let (kind, width, color) = if i < CONTOURS.len() { (K_CURVE_A, 4.0, DATA.a(0.55)) } else { (K_CURVE_B, 1.6, OTHER) };
                let pts: Vec<(f64, f64)> = if line.is_empty() { vec![(f64::NAN, f64::NAN)] } else { line.clone() };
                p.path_even(f, kind, pts, 220, width, color);
            }
            if let Some(top) = lines.get(1).and_then(|l| l.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))) {
                let at = p.at(top.0, top.1);
                labels.push(Label::new(at + Vec2::new(0.0, -5.0), Align2::CENTER_BOTTOM, "1.92 below the peak", pal::DIM.mix(pal::TEXT, 0.3)).key("level").leader(at));
            }
            let truth = p.at(s.truth, 1.0);
            let spot = f.hud(truth.max(p.rect.0).min(p.rect.1));
            plot::dot_batch(f, D_PEAKS).push(spot, 9.0, TRUTH.a(if plot::within(truth, p.rect, 0.5) { 1.0 } else { 0.0 }));
            labels.push(Label::new(truth + Vec2::new(8.0, 4.0), Align2::LEFT_TOP, format!(r"truth $\mu = {}$, $\sigma = 1$", num_short(s.truth, 3)), TRUTH).key("truth").leader(truth));
            for (k, who) in ["$A$", "$B$"].into_iter().enumerate() {
                let pk = tops[k];
                let at = if pk.0.is_finite() { p.at(pk.0, pk.1) } else { p.rect.0 };
                let seen = pk.0.is_finite() && plot::within(at, p.rect, 0.5);
                let spot = f.hud(at.max(p.rect.0).min(p.rect.1));
                plot::dot_batch(f, D_PEAKS).push(spot, if k == 0 { 9.0 } else { 6.0 }, (if k == 0 { ESTIMATE } else { OTHER }).a(if seen { 1.0 } else { 0.0 }));
                if let Some((mu, sigma)) = self.measured.peaks[k] {
                    let text = format!(r"{who}'s peak $({}, {})$", num_sig(mu, 3), num_sig(sigma, 3));
                    let off = if k == 0 { Vec2::new(-8.0, -6.0) } else { Vec2::new(-8.0, 8.0) };
                    let align = if k == 0 { Align2::RIGHT_BOTTOM } else { Align2::RIGHT_TOP };
                    labels.push(Label::new(at + off, align, text, if k == 0 { ESTIMATE } else { OTHER }).key(("peak", k)).leader(at));
                }
            }
            if bell_peak(&self.samples[0]).is_none() || bell_peak(&self.samples[1]).is_none() {
                f.caption_px(p.at(p.x[0], p.y[1]) + Vec2::new(10.0, 10.0), "all of a sample's values alike: its likelihood grows without end as σ shrinks; no peak", lay.small, ALARM, Align2::LEFT_TOP);
            }
        } else {
            let none = Vec::new();
            p.path_even(f, K_CURVE_A, lines.first().unwrap_or(&none).iter().copied(), 320, 4.5, DATA.a(0.55));
            p.path_even(f, K_CURVE_B, lines.get(1).unwrap_or(&none).iter().copied(), 320, 1.7, OTHER);
            // the likelihood interval's level
            let level = (-INTERVAL_DROP).exp();
            p.hline(f, MARKS, level, 1.0, pal::DIM.a(0.7), true);
            labels.push(Label::new(p.at(p.x[1], level) + Vec2::new(-4.0, -3.0), Align2::RIGHT_BOTTOM, "1.92 below the peak in logarithms", pal::DIM).key("level"));
            // the truth
            p.vline(f, MARKS, s.truth, 1.2, TRUTH.a(0.8), true);
            labels.push(Label::new(p.at(s.truth, p.y[1]) + Vec2::new(5.0, 4.0), Align2::LEFT_TOP, format!("truth ${} = {}$", m.param(), num_short(s.truth, 3)), TRUTH).or(p.at(s.truth, p.y[1]) + Vec2::new(-5.0, 4.0), Align2::RIGHT_TOP).key("truth"));
            // the peaks
            for (k, who) in ["$A$", "$B$"].into_iter().enumerate() {
                let top = tops[k].0;
                let at = p.at(top, 1.0);
                let seen = top.is_finite() && plot::within(at, p.rect, 0.5);
                let spot = f.hud(if at.is_finite() { at.max(p.rect.0).min(p.rect.1) } else { p.rect.0 });
                plot::dot_batch(f, D_PEAKS).push(spot, if k == 0 { 9.0 } else { 6.0 }, (if k == 0 { ESTIMATE } else { OTHER }).a(if seen { 1.0 } else { 0.0 }));
                let text = format!(r"{who}'s peak $\hat{{{}}} = {}$", m.param(), num_sig(self.measured.peaks[k].map_or(f64::NAN, |p| p.0), 3));
                let (off, align) = if k == 0 { (Vec2::new(7.0, -5.0), Align2::LEFT_BOTTOM) } else { (Vec2::new(7.0, 6.0), Align2::LEFT_TOP) };
                labels.push(Label::new(at + off, align, text, if k == 0 { ESTIMATE } else { OTHER }).or(at + Vec2::new(-off.x, off.y), if k == 0 { Align2::RIGHT_BOTTOM } else { Align2::RIGHT_TOP }).key(("peak", k)).leader(at));
            }
        }
        // what the chart shows, in words
        let gap = self.measured.gap;
        let (one, two) = if m == Model::Bell { ("one surface", "two surfaces") } else { ("one curve", "two curves") };
        let verdict = if same {
            format!("{one}: the same {}", m.stat_word())
        } else if gap < 0.005 {
            format!("{two} that nearly agree: the statistics differ a little")
        } else if m == Model::Cauchy && s.source == Source::Matched && !self.by_hand[1] {
            format!("two curves, mean, median and quartiles alike: gap ${}$", num_sig(gap, 2))
        } else {
            format!("{two}: the statistics differ; largest gap ${}$", num_sig(gap, 2))
        };
        let corner = p.rect.0 + Vec2::new(6.0, 6.0);
        if self.look.settling {
            labels.clear();
        }
        labels.insert(0, Label::new(corner, Align2::LEFT_TOP, verdict, if same { pal::TEXT } else { ALARM.mix(pal::TEXT, 0.3) }).key("verdict"));
        self.look.moving |= self.look.lik_labels.place(f, p.rect, lay.small, K_LIK_LEADERS, labels);
    }

    /// The likelihood's lines as drawn from the gliding values (two curves, or each
    /// sample's three contours), and the peaks of those values: worked out again only when
    /// the values or the chart's ranges have moved.
    fn drawn_lines(&mut self, p: &Plot) -> Drawn {
        let m = self.setup.model;
        let shown = [self.shown_values(0), self.shown_values(1)];
        let key = key_of(&[&shown[0], &shown[1], &p.x, &p.y], &[m.index() as u64]);
        if let Some((k, (lines, tops))) = &self.drawn {
            if *k == key {
                return (lines.clone(), *tops);
            }
        }
        let (lines, tops) = if m == Model::Bell {
            let lines: Vec<Vec<(f64, f64)>> = (0..2).flat_map(|k| CONTOURS.iter().map(|drop| bell_contour(&shown[k], *drop, 240)).collect::<Vec<_>>()).collect();
            (lines, [0, 1].map(|k| bell_peak(&shown[k]).unwrap_or((f64::NAN, f64::NAN))))
        } else {
            let lines = (0..2).map(|k| relative_curve(m, &shown[k], p.x[0], p.x[1], 361)).collect();
            (lines, [0, 1].map(|k| (peak(m, &shown[k]), 1.0)))
        };
        self.drawn = Some((key, (lines.clone(), tops)));
        (lines, tops)
    }

    /// A sample's values as drawn (gliding), for the curves.
    fn shown_values(&self, which: usize) -> Vec<f64> {
        let n = self.samples[which].len();
        let g = &self.look.dots[which].shown;
        if g.len() >= n {
            g[..n].iter().map(|v| *v as f64).collect()
        } else {
            self.samples[which].clone()
        }
    }

    // ----- the third chart -----------------------------------------------------------------------

    fn lens_x(&self) -> [f64; 2] {
        let g = &self.look.lens.shown;
        if g.len() == 2 {
            [g[0] as f64, g[1] as f64]
        } else {
            let goal = self.lens_goal();
            [goal[0] as f64, goal[1] as f64]
        }
    }

    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        let rect = lay.lens;
        let x = self.lens_x();
        let whole = Plot::new(rect, x, [0.0, 1.0]);
        if whole.tiny() {
            return;
        }
        whole.backing(f, 42.0, 34.0, 46.0, 10.0);
        let s = self.setup;
        let goal = self.lens_goal();
        let goal = [goal[0] as f64, goal[1] as f64];
        match s.lens {
            Lens::Orders => self.draw_orders(f, lay, &whole, goal),
            Lens::Better => self.draw_better(f, lay, &whole, goal),
            Lens::Check => self.draw_check(f, lay, &whole, goal),
        }
    }

    fn draw_orders(&mut self, f: &mut Frame, lay: &Layout, whole: &Plot, goal: [f64; 2]) {
        let o = &self.orders;
        let (n, k) = (o.n, o.k);
        let count = choose(n, k).max(1);
        let title = if lay.narrow {
            format!("the {} orders of {k} heads in {n}, kept runs", num_count(count))
        } else {
            format!("runs of {n} tosses, those with {k} heads kept: how often each of the {} orders came", num_count(count))
        };
        whole.title(f, &title, lay.big);
        let first = |heads: bool| -> String { (0..n).map(|i| if (i < k) == heads { 'H' } else { 'T' }).collect() };
        let name = if lay.narrow { "each order, heads first to heads last".to_string() } else { format!("each order, from {} to {}", first(true), first(false)) };
        self.look.lens_x.x(f, whole, goal, &name, lay.small);
        let (top, bottom) = (whole.rect.0.y, whole.rect.1.y);
        let mid = 0.5 * (top + bottom);
        let level = 1.0 / count as f64;
        let mut labels = Vec::new();
        for c in 0..2 {
            let band = if c == 0 { (whole.rect.0, Vec2::new(whole.rect.1.x, mid - 10.0)) } else { (Vec2::new(whole.rect.0.x, mid + 10.0), whole.rect.1) };
            let p = Plot::new(band, whole.x, [0.0, 2.6 * level]);
            let color = if c == 0 { DATA } else { OTHER };
            let heights = self.look.rows[c].heights();
            for (i, h) in heights.iter().enumerate() {
                let x = self.look.rows[c].first() as f64 + i as f64;
                p.bar(f, x - 0.5, x + 0.5, 0.0, *h, if count <= 130 { 0.5 } else { 0.0 }, color.a(0.75));
            }
            plot::line_of(f, AXES, Vec2::new(band.0.x, band.1.y), band.1, 1.0, pal::DIM.a(0.8));
            p.hline(f, K_LENS_DASH, level, 1.2, ASSUMED.a(0.9), true);
            let shown = self.orders.shown(c);
            let runs = self.orders.runs_for(c, shown);
            let text = format!(r"$p = {}$: {} kept, of {} runs", num_short(ORDER_P[c], 2), num_count(shown), num_count(runs));
            labels.push(Label::new(band.0 + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, text, color).key(("coin", c)));
        }
        let lp = Plot::new((Vec2::new(whole.rect.0.x, mid - 10.0 - (mid - 10.0 - top)), Vec2::new(whole.rect.1.x, mid - 10.0)), whole.x, [0.0, 2.6 * level]);
        labels.push(Label::new(lp.at(whole.x[1], level) + Vec2::new(-4.0, -3.0), Align2::RIGHT_BOTTOM, format!("every order alike, $1/{}$", num_count(count)), ASSUMED).key("level"));
        if let Some((_, _, pv)) = self.orders.alike([self.orders.shown(0), self.orders.shown(1)]) {
            if self.orders.shown(0) >= 50 && self.orders.shown(1) >= 50 {
                labels.push(Label::new(Vec2::new(whole.rect.1.x - 6.0, mid), Align2::RIGHT_CENTER, format!("the two piles against each other: chi-square $p = {}$", num_sig(pv, 2)), pal::TEXT).key("test"));
            }
        }
        self.look.moving |= self.look.lens_labels.place(f, whole.rect, lay.small, K_LENS_LEADERS, labels);
        // (the batches of the other lenses' lines, empty)
        plot::path_of(f, K_LENS, &[], 1.0, Color::CLEAR);
    }

    fn draw_better(&mut self, f: &mut Frame, lay: &Layout, whole: &Plot, goal: [f64; 2]) {
        let s = self.setup;
        let m = s.model;
        let rows = contest(m);
        let title = if lay.narrow { "unbiased estimates in 2 000 samples" } else { "unbiased estimates in 2 000 samples drawn as $A$ is, and their spread" };
        whole.title(f, title, lay.big);
        self.look.lens_x.x(f, whole, goal, target_words(m), lay.small);
        let (top, bottom) = (whole.rect.0.y, whole.rect.1.y);
        let band_h = (bottom - top) / rows.len() as f32;
        let (range, width) = est_range(m, s.truth);
        let truth = target(m, s.truth);
        let shown = self.better.shown();
        let mut labels = Vec::new();
        for (r, e) in rows.iter().enumerate() {
            let band = (Vec2::new(whole.rect.0.x, top + band_h * r as f32 + 6.0), Vec2::new(whole.rect.1.x, top + band_h * (r + 1) as f32 - 8.0));
            // each row's height from its whole pile, so that it does not change as it fills
            let tallest = self.better.rows.get(r).map_or(1.0, |row| binned(row, row.len(), range[0], range[1], width, 100).0.into_iter().fold(0.0f64, f64::max));
            let p = Plot::new(band, whole.x, [0.0, (tallest * 1.25).max(1e-3)]);
            let color = est_color(*e);
            let heights = self.look.rows[r].heights();
            for (i, h) in heights.iter().enumerate() {
                let x0 = range[0] + (self.look.rows[r].first() as f64 + i as f64) * width;
                p.bar(f, x0, x0 + width, 0.0, *h, 0.5, color.a(0.75));
            }
            plot::line_of(f, AXES, Vec2::new(band.0.x, band.1.y), band.1, 1.0, pal::DIM.a(0.6));
            // the mean and one standard deviation either side, under the pile: those of
            // the whole pile, coming into sight as the last of it lands (they would
            // shake about while it is a handful)
            let moments = self.better.moments(r, shown);
            let whole_pile = self.better.moments(r, PILE);
            let (mean_x, sd) = whole_pile.map_or((f64::NAN, 0.0), |(mm, v)| (mm, v.sqrt()));
            let y = band.1.y + 3.0;
            let (l, rgt) = (p.px_x(mean_x - sd).max(band.0.x).min(band.1.x), p.px_x(mean_x + sd).max(band.0.x).min(band.1.x));
            let seen = if mean_x.is_finite() { ((self.better.film.share() as f32 - 0.85) / 0.15).clamp(0.0, 1.0) } else { 0.0 };
            plot::line_of(f, K_LENS, Vec2::new(l, y), Vec2::new(rgt, y), 2.0, color.a(seen));
            let mx = p.px_x(mean_x).max(band.0.x).min(band.1.x);
            plot::line_of(f, K_LENS, Vec2::new(if mx.is_finite() { mx } else { band.0.x }, y - 4.0), Vec2::new(if mx.is_finite() { mx } else { band.0.x }, y + 4.0), 2.0, color.a(seen));
            let var = moments.map_or("".to_string(), |(_, v)| format!(", variance ${}$", num_sig(v, 3)));
            let words = if lay.narrow { format!("{}{var}", short_name(m, *e)) } else { format!("{}{var}", est_name(m, *e)) };
            labels.push(Label::new(band.0 + Vec2::new(6.0, 2.0), Align2::LEFT_TOP, words, color).or(Vec2::new(band.1.x - 6.0, band.0.y + 2.0), Align2::RIGHT_TOP).key(("row", r)));
        }
        // the truth through all the rows
        let tx = whole.px_x(truth);
        let seen = if truth >= whole.x[0] && truth <= whole.x[1] { 0.85 } else { 0.0 };
        plot::dashed_of(f, K_LENS_DASH, Vec2::new(tx.max(whole.rect.0.x).min(whole.rect.1.x), top), Vec2::new(tx.max(whole.rect.0.x).min(whole.rect.1.x), bottom), 1.3, TRUTH.a(seen));
        self.look.moving |= self.look.lens_labels.place(f, whole.rect, lay.small, K_LENS_LEADERS, labels);
    }

    fn draw_check(&mut self, f: &mut Frame, lay: &Layout, whole: &Plot, goal: [f64; 2]) {
        let s = self.setup;
        let m = s.model;
        let title = if lay.narrow {
            format!("made up from $A$'s {}: the check", m.stat_word())
        } else {
            format!("2 000 samples made up from $A$'s {}: {}", m.stat_word(), check_words(m))
        };
        whole.title(f, &title, lay.big);
        self.look.lens_x.x(f, whole, goal, check_words(m), lay.small);
        let marks = self.check_marks();
        let (range, width) = check_range(m, s.n, &[marks[0].unwrap_or(f64::NAN), marks[1].unwrap_or(f64::NAN)]);
        let tallest = self.check.rows.first().map_or(1.0, |row| binned(row, row.len(), range[0], range[1], width, 100).0.into_iter().fold(0.0f64, f64::max));
        let p = Plot::new(whole.rect, whole.x, [0.0, (tallest * 1.3).max(1e-3)]);
        let heights = self.look.rows[0].heights();
        for (i, h) in heights.iter().enumerate() {
            let x0 = range[0] + (self.look.rows[0].first() as f64 + i as f64) * width;
            p.bar(f, x0, x0 + width, 0.0, *h, 0.5, ASSUMED.a(0.6));
        }
        let shown = self.check.shown();
        let values: Vec<f64> = self.check.rows.first().map(|r| r[..shown.min(r.len())].to_vec()).unwrap_or_default();
        let mut labels = Vec::new();
        for (k, (who, color)) in [("$A$", DATA), ("$B$", OTHER)].into_iter().enumerate() {
            let v = marks[k];
            let x = v.map_or(f32::NAN, |v| p.px_x(v));
            let seen = if x.is_finite() && x >= p.rect.0.x - 0.5 && x <= p.rect.1.x + 0.5 { 1.0 } else { 0.0 };
            let x = if x.is_finite() { x.max(p.rect.0.x).min(p.rect.1.x) } else { p.rect.0.x };
            plot::line_of(f, K_LENS, Vec2::new(x, p.rect.0.y + 18.0 * k as f32), Vec2::new(x, p.rect.1.y), if k == 0 { 3.0 } else { 1.8 }, color.a(seen));
            if let Some(v) = v {
                let far = as_far(&values, v).map_or(String::new(), |share| format!(": {} % of the pile as far out", num(100.0 * share, 0)));
                let at = Vec2::new(x, p.rect.0.y + 4.0 + 20.0 * k as f32);
                labels.push(Label::new(at + Vec2::new(5.0, 0.0), Align2::LEFT_TOP, format!("{who} ${}${far}", num_sig(v, 3)), color).or(at + Vec2::new(-5.0, 0.0), Align2::RIGHT_TOP).key(("mark", k)));
            } else if k == 1 && m.whole() && !self.same() {
                labels.push(Label::new(p.rect.0 + Vec2::new(6.0, 24.0), Align2::LEFT_TOP, format!("$B$'s {} differs from $A$'s: its check would need its own pile", m.stat_word()), OTHER).key(("mark", k)));
            }
        }
        self.look.moving |= self.look.lens_labels.place(f, whole.rect, lay.small, K_LENS_LEADERS, labels);
    }
}

/// The estimates' names where there is little room.
fn short_name(m: Model, e: Est) -> &'static str {
    match (m, e) {
        (_, Est::Crude) => "crude",
        (_, Est::Third) => "share",
        (Model::Uniform, Est::Better) => r"$(n + 1)/n \cdot$ largest",
        (_, Est::Better) => "averaged",
    }
}

/// What B's buttons do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    NewA,
    Source(Source),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, within: f64) -> bool {
        (a - b).abs() <= within
    }

    /// A made-up sample has the statistic it was made from, for every model.
    #[test]
    fn made_up_samples_keep_the_statistic() {
        for m in MODELS {
            let (n, truth) = m.opening();
            for seed in 0..20u64 {
                let a = draw(m, truth, n, &mut Rng::new(seed));
                let b = made_up(m, &a, &mut Rng::new(seed + 100));
                assert_eq!(b.len(), n);
                assert!(same_statistic(m, &a, &b), "{m:?} seed {seed}: {:?} against {:?}", statistic(m, &a), statistic(m, &b));
            }
        }
    }

    /// Two samples with the same statistic have likelihoods whose ratio is the same at
    /// every value of the parameter (the factorisation), and relative curves that are
    /// one curve; a sample from the model with another statistic does not.
    #[test]
    fn the_same_statistic_gives_the_same_curve() {
        for m in MODELS {
            let (n, truth) = m.opening();
            let a = draw(m, truth, n, &mut Rng::new(3));
            let b = made_up(m, &a, &mut Rng::new(4));
            let c = draw(m, truth, n, &mut Rng::new(5));
            let thetas: Vec<[f64; 2]> = match m {
                Model::Coin => vec![[0.2, 0.0], [0.5, 0.0], [0.9, 0.0]],
                Model::Counts | Model::Waits => vec![[0.5, 0.0], [1.5, 0.0], [3.0, 0.0]],
                Model::Uniform => vec![[5.0, 0.0], [6.0, 0.0], [9.0, 0.0]],
                Model::Bell => vec![[0.0, 1.0], [1.5, 0.7], [-1.0, 2.0]],
                _ => vec![[-1.0, 0.0], [0.5, 0.0], [2.0, 0.0]],
            };
            let ratios: Vec<f64> = thetas.iter().map(|t| ln_ratio(m, &a, &b, *t)).collect();
            assert!(ratios.iter().all(|r| close(*r, ratios[0], 1e-9 * (1.0 + r.abs()))), "{m:?}: {ratios:?}");
            let range = match m {
                Model::Bell => [-2.0, 4.0, 0.2, 3.0],
                Model::Coin => [0.0, 1.0, 0.0, 1.0],
                Model::Uniform => [3.0, 9.0, 0.0, 1.0],
                Model::Cauchy => [-6.0, 6.0, 0.0, 1.0],
                _ => [0.01, 5.0, 0.0, 1.0],
            };
            assert!(curve_gap(m, &a, &b, range) < 1e-9, "{m:?}: {}", curve_gap(m, &a, &b, range));
            if !same_statistic(m, &a, &c) {
                let others: Vec<f64> = thetas.iter().map(|t| ln_ratio(m, &a, &c, *t)).collect();
                let spread = others.iter().copied().fold(f64::NEG_INFINITY, f64::max) - others.iter().copied().fold(f64::INFINITY, f64::min);
                // (the uniform's curves differ only where one is 0: its ratio is 1 where both live)
                if m != Model::Uniform {
                    assert!(spread > 1e-3, "{m:?}: {others:?}");
                }
                assert!(curve_gap(m, &a, &c, range) > 0.01, "{m:?}");
            }
        }
    }

    /// The peaks are the maxima (against a plain search), and `reach` finds where the
    /// log-likelihood has fallen by so much.
    #[test]
    fn peaks_and_reaches() {
        for m in MODELS.into_iter().filter(|m| *m != Model::Bell) {
            let (n, truth) = m.opening();
            for seed in 0..6u64 {
                let xs = draw(m, truth, n, &mut Rng::new(seed));
                let top = peak(m, &xs);
                let (lo, hi) = reach(m, &xs, 7.0);
                let best = (0..=20_000).map(|i| lo + (hi - lo) * i as f64 / 20_000.0).fold((f64::NAN, f64::NEG_INFINITY), |b, t| {
                    let v = ln_kernel(m, &xs, t);
                    if v > b.1 {
                        (t, v)
                    } else {
                        b
                    }
                });
                assert!(ln_kernel(m, &xs, top) >= best.1 - 1e-7, "{m:?} {seed}: peak {top} below the search's {}", best.0);
                for end in [lo, hi] {
                    let fall = ln_kernel(m, &xs, top) - ln_kernel(m, &xs, end);
                    let at_edge = matches!(m, Model::Coin) && (end == 0.0 || end == 1.0) || (m == Model::Uniform && end == top) || (end == 0.0 && matches!(m, Model::Counts));
                    assert!(at_edge || close(fall, 7.0, 1e-6), "{m:?} {seed}: falls {fall} at {end}");
                }
            }
        }
        // the bell's peak and contours
        let xs = draw(Model::Bell, 1.0, 8, &mut Rng::new(2));
        let (mu, sigma) = bell_peak(&xs).unwrap();
        let top = bell_ll(&xs, mu, sigma);
        for (dm, ds) in [(0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)] {
            assert!(bell_ll(&xs, mu + dm, sigma + ds) < top);
        }
        for drop in CONTOURS {
            let c = bell_contour(&xs, drop, 200);
            assert!(c.len() > 100);
            for (m2, s2) in c {
                assert!(close(top - bell_ll(&xs, m2, s2), drop, 1e-6), "contour {drop}: {}", top - bell_ll(&xs, m2, s2));
            }
        }
        assert!(bell_peak(&[2.0, 2.0, 2.0]).is_none() && bell_contour(&[2.0, 2.0], 1.0, 50).is_empty());
    }

    /// Given the statistic the rest does not involve the parameter: for the coin, the
    /// orders of k heads come out alike under two very different chances (a chi-square
    /// against flat), and the ranks of the orders run over 0 to C(n, k) − 1 once each.
    #[test]
    fn the_orders_given_the_count_do_not_depend_on_p() {
        for n in 1..=10usize {
            for k in 0..=n {
                let mut seen = vec![false; choose(n, k)];
                for mask in 0u32..(1 << n) {
                    if mask.count_ones() as usize == k {
                        let r = order_rank(mask, n, k);
                        assert!(!seen[r], "{n} {k}: rank {r} twice");
                        seen[r] = true;
                    }
                }
                assert!(seen.iter().all(|s| *s));
            }
        }
        // the first order is all heads first, the last all heads last
        assert_eq!(order_rank(0b0001111111, 10, 7), 0);
        assert_eq!(order_rank(0b1111111000, 10, 7), 119);
        let mut o = Orders::new(10, 7, 1);
        while !(o.done(0) && o.done(1)) {
            o.work(1_000_000);
        }
        for c in 0..2 {
            let t = o.tally(c, KEEP);
            let e = KEEP as f64 / 120.0;
            let stat: f64 = t.iter().map(|x| (*x as f64 - e).powi(2) / e).sum();
            let p = Law::survival(&Dist::ChiSquare { df: 119.0 }, stat);
            assert!(p > 0.001, "coin {c}: {stat}, p = {p}");
        }
        // the share kept is the binomial's chance of 7 heads
        let law = |p: f64| Law::density(&Dist::Binomial { n: 10, p }, 7.0);
        for c in 0..2 {
            let share = KEEP as f64 / o.runs[c] as f64;
            assert!(close(share / law(ORDER_P[c]), 1.0, 0.06), "coin {c}: {share}");
        }
    }

    /// The improved estimates are unbiased and their variances are as the formulas say
    /// (against sums over the statistic's distribution, or a large simulation).
    #[test]
    fn the_better_estimates_are_what_the_formulas_say() {
        // counts: E[(1 − 1/n)^S] = e^{−λ}, and its variance, by summing over S
        for (n, lam) in [(10usize, 1.0f64), (20, 3.0), (2, 0.5)] {
            let law = Dist::Poisson { mean: n as f64 * lam };
            let a = 1.0 - 1.0 / n as f64;
            let m1 = laws::sum_count(&law, |s| a.powf(s));
            let m2 = laws::sum_count(&law, |s| a.powf(2.0 * s));
            assert!(close(m1, (-lam).exp(), 1e-12));
            assert!(close(m2 - m1 * m1, exact_variance(Model::Counts, Est::Better, lam, n), 1e-12));
        }
        // waits: E[(1 − 1/S)^{n−1}] = e^{−λ}
        for (n, lam) in [(8usize, 1.0f64), (3, 2.0)] {
            let law = Dist::Gamma { shape: n as f64, rate: lam };
            let m1 = laws::integrate(|s| if s > 1.0 { (1.0 - 1.0 / s).powi(n as i32 - 1) * Law::density(&law, s) } else { 0.0 }, 1.0, f64::INFINITY);
            assert!(close(m1, (-lam).exp(), 1e-10), "{m1}");
        }
        // every model, by simulation: each estimate unbiased with its stated variance
        for m in MODELS {
            let (n, truth) = m.opening();
            let mut rng = Rng::new(99);
            let rows = contest(m);
            let mut sums = vec![(0.0, 0.0); rows.len()];
            let reps = 60_000;
            for _ in 0..reps {
                let xs = draw(m, truth, n, &mut rng);
                for (r, e) in rows.iter().enumerate() {
                    let v = estimate(m, *e, &xs).unwrap();
                    sums[r].0 += v;
                    sums[r].1 += v * v;
                }
            }
            for (r, e) in rows.iter().enumerate() {
                let mean_v = sums[r].0 / reps as f64;
                let var = sums[r].1 / reps as f64 - mean_v * mean_v;
                let want = exact_variance(m, *e, truth, n);
                let sd = want.sqrt();
                assert!(close(mean_v, target(m, truth), 5.0 * sd / (reps as f64).sqrt() + 1e-12), "{m:?} {e:?}: mean {mean_v}");
                assert!(close(var / want, 1.0, 0.05), "{m:?} {e:?}: variance {var} against {want}");
            }
            // averaging never adds variance: the improved is the least
            let better = exact_variance(m, Est::Better, truth, n);
            for e in rows {
                assert!(better <= exact_variance(m, *e, truth, n) + 1e-15);
            }
        }
    }

    /// B made to share the mean, the median and the quartiles shares them, keeps every
    /// value's place in the order, and its likelihood differs.
    #[test]
    fn the_matched_sample_keeps_its_summaries() {
        for seed in 0..30u64 {
            for n in [5usize, 7, 9, 12, 25] {
                let a = draw(Model::Cauchy, 0.0, n, &mut Rng::new(seed));
                let Some(b) = matched(&a) else { continue };
                let (sa, sb) = (sorted(&a), sorted(&b));
                for q in [0.25, 0.5, 0.75] {
                    assert!(close(quantile_of(&sa, q), quantile_of(&sb, q), 1e-12), "{seed} {n} at {q}");
                }
                assert!(close(mean(&a), mean(&b), 1e-9 * (1.0 + mean(&a).abs())));
                // every value keeps its rank
                for i in 0..n {
                    let ra = sa.partition_point(|v| *v < a[i]);
                    let rb = sb.partition_point(|v| *v < b[i]);
                    assert_eq!(ra, rb, "{seed} {n}: value {i} changed its place");
                }
            }
        }
        assert!(matched(&[1.0, 2.0, 3.0]).is_none());
    }

    /// The scene after experiment `k`, with its runs and piles done.
    fn after(k: usize) -> Sufficient {
        let mut s = Sufficient::create();
        s.set_up(k);
        s.finish();
        s
    }

    fn gap_of(s: &Sufficient) -> f64 {
        let g = s.lik_goal();
        curve_gap(s.setup.model, &s.samples[0], &s.samples[1], [g[0] as f64, g[1] as f64, (g[2] as f64).max(0.02), g[3] as f64])
    }

    /// Each caption's numbers, from the scene set up by the same function its button calls.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // seven heads: A and B, 7 heads each, in different orders, one curve at 0.7
        let s = after(0);
        let [a, b] = &s.samples;
        assert_eq!((a.iter().sum::<f64>(), b.iter().sum::<f64>()), (7.0, 7.0));
        assert_ne!(a, b);
        assert!(s.same() && gap_of(&s) < 1e-12 && close(peak(Model::Coin, a), 0.7, 1e-12));
        assert_eq!((s.orders.n, s.orders.k), (10, 7));
        assert_eq!([s.orders.shown(0), s.orders.shown(1)], [KEEP, KEEP]);
        assert_eq!([s.orders.runs_for(0, KEEP), s.orders.runs_for(1, KEEP)], [340_084, 14_944]);
        let (_, df, p) = s.orders.alike([KEEP, KEEP]).unwrap();
        assert_eq!(df, 119);
        assert!(close(p, 0.31, 0.005), "{p}");
        // two samples, one curve: waits, the same sum, its peak; both ordinary in the pile
        let s = after(1);
        let [a, b] = &s.samples;
        assert!(s.same() && gap_of(&s) < 1e-9);
        assert!(close(a.iter().sum::<f64>(), 6.16, 0.005), "{}", a.iter().sum::<f64>());
        assert!(close(peak(Model::Waits, a), 1.30, 0.005), "{}", peak(Model::Waits, a));
        let mut sorted_b = sorted(b);
        sorted_b.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
        assert_eq!(sorted_b.len(), 8);
        assert!(a.iter().all(|x| b.iter().all(|y| (x - y).abs() > 1e-9)), "no two values alike");
        let pile = &s.check.rows[0];
        let [va, vb] = s.check_marks().map(Option::unwrap);
        assert!(close(va, 0.78, 0.005) && close(vb, 0.57, 0.005), "{va} {vb}");
        let (fa, fb) = (as_far(pile, va).unwrap(), as_far(pile, vb).unwrap());
        assert!(close(fa, 0.66, 0.005) && close(fb, 0.20, 0.005), "{fa} {fb}");
        // only the largest: the largest, and the variances measured and exact
        let s = after(2);
        let [a, b] = &s.samples;
        assert!(close(largest(a), 3.79, 0.005) && largest(a) == largest(b), "{}", largest(a));
        assert!(s.same() && gap_of(&s) < 1e-12);
        let v: Vec<f64> = (0..3).map(|r| s.better.moments(r, PILE).unwrap().1).collect();
        assert!(close(v[2], 0.200, 0.0005) && close(v[0], 5.24, 0.005) && close(v[1], 0.686, 0.0005), "{v:?}");
        let ex: Vec<f64> = contest(Model::Uniform).iter().map(|e| exact_variance(Model::Uniform, *e, 4.0, 8)).collect();
        assert!(close(ex[2], 0.2, 1e-12) && close(ex[0], 5.33, 0.005) && close(ex[1], 0.667, 0.0005));
        // moving any value of B but its largest leaves the curve
        let mut moved = s.samples[1].clone();
        let top = moved.iter().position(|x| *x == largest(&moved)).unwrap();
        let other = (top + 1) % moved.len();
        moved[other] = 0.5 * moved[other] + 0.1;
        assert!(same_statistic(Model::Uniform, a, &moved));
        // no summary: the Cauchy's mean, median, quartiles alike, the curves apart
        let s = after(3);
        let [a, b] = &s.samples;
        let (sa, sb) = (sorted(a), sorted(b));
        for q in [0.25, 0.5, 0.75] {
            assert!(close(quantile_of(&sa, q), quantile_of(&sb, q), 1e-12));
        }
        assert!(close(mean(a), mean(b), 1e-12));
        assert!(!s.same());
        assert!(close(gap_of(&s), 0.76, 0.005), "{}", gap_of(&s));
        // (the quartiles are the 3rd and 7th of nine)
        assert!(quantile_of(&sa, 0.25) == sa[2] && quantile_of(&sa, 0.75) == sa[6]);
        // a better estimate: the counts' three estimates
        let s = after(4);
        let rows: Vec<(f64, f64)> = (0..3).map(|r| s.better.moments(r, PILE).unwrap()).collect();
        assert!(close(exact_variance(Model::Counts, Est::Crude, 1.0, 10), 0.233, 0.0005));
        assert!(close(rows[2].0, 0.367, 0.0005) && close(rows[2].1, 0.0132, 0.00005), "{rows:?}");
        assert!(close(exact_variance(Model::Counts, Est::Better, 1.0, 10), 0.0142, 0.00005));
        assert!(close(rows[1].1, 0.0222, 0.00005) && close(exact_variance(Model::Counts, Est::Third, 1.0, 10), 0.0233, 0.00005), "{rows:?}");
        assert!(close((-1.0f64).exp(), 0.368, 0.0005));
        // what the summary cannot see: the same total, one curve; B beyond every made-up
        // sample, A ordinary
        let s = after(5);
        let [a, b] = &s.samples;
        assert!(s.same() && gap_of(&s) < 1e-12);
        assert_eq!((a.iter().sum::<f64>(), b.iter().sum::<f64>()), (60.0, 60.0));
        let marks = s.check_marks();
        let (va, vb) = (marks[0].unwrap(), marks[1].unwrap());
        assert!(close(vb, 3.8, 0.05) && close(va, 0.84, 0.005), "{va} {vb}");
        let pile = &s.check.rows[0];
        let most = pile.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(most < vb && close(most, 2.6, 0.05), "B beyond every made-up sample: {most}");
        assert!(close(as_far(pile, va).unwrap(), 0.78, 0.005), "{}", as_far(pile, va).unwrap());
    }

    /// Nothing panics and every number stays finite at the ends of the sliders, with
    /// degenerate samples (all counts 0, all values alike), and in every window.
    #[test]
    fn the_ends_of_the_sliders_are_fine() {
        for m in MODELS {
            let (lo, hi) = m.sizes();
            let (t0, t1) = m.truths();
            for n in [lo, hi] {
                for truth in [t0, t1] {
                    for source in [Source::MadeUp, Source::Own, Source::Second, Source::Clustered, Source::Matched] {
                        for lens in [Lens::Orders, Lens::Better, Lens::Check] {
                            let mut s = Sufficient::create();
                            s.apply(Setup { model: m, n, truth, source, lens, seed: 1, b_seed: 1 });
                            s.advance(0.5, 0.016);
                            let goals = [s.lik_goal(), s.strip_goal(), s.lens_goal()];
                            for g in &goals {
                                assert!(g.iter().all(|v| v.is_finite()) && g[1] > g[0], "{m:?} {n} {truth} {source:?} {lens:?}: {goals:?}");
                            }
                            let _ = s.row_goals();
                            let _ = s.ratio_text();
                        }
                    }
                }
            }
        }
        // degenerate samples
        let cases: Vec<(Model, Vec<f64>)> = vec![
            (Model::Counts, vec![0.0; 5]),
            (Model::Coin, vec![0.0; 6]),
            (Model::Coin, vec![1.0; 6]),
            (Model::Bell, vec![2.0; 4]),
            (Model::BellMean, vec![2.0; 4]),
            (Model::Uniform, vec![0.001; 3]),
            (Model::Waits, vec![0.01; 3]),
            (Model::Cauchy, vec![1.0; 5]),
        ];
        for (m, xs) in cases {
            let mut s = Sufficient::create();
            s.apply(Setup { model: m, n: xs.len(), ..OPENING });
            s.samples = [xs.clone(), xs.clone()];
            s.refresh();
            for g in [s.lik_goal(), s.strip_goal(), s.lens_goal()] {
                assert!(g.iter().all(|v| v.is_finite()) && g[1] > g[0], "{m:?} {xs:?}: {g:?}");
            }
            let mut rng = Rng::new(1);
            let b = made_up(m, &xs, &mut rng);
            assert!(b.iter().all(|v| v.is_finite()));
            let _ = check_value(m, &xs);
        }
        for view in [Vec2::new(1600.0, 1000.0), Vec2::new(390.0, 800.0), Vec2::new(240.0, 180.0), Vec2::new(1100.0, 700.0), Vec2::new(800.0, 400.0)] {
            let lay = Layout::of(view, 0.0);
            for r in [lay.lik, lay.lens, lay.strips[0], lay.strips[1]] {
                assert!(r.0.is_finite() && r.1.is_finite() && r.1.x >= r.0.x && r.1.y >= r.0.y);
            }
        }
    }

    /// The seeds of the experiments (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for seed in 0..12u64 {
            let mut s = Sufficient::create();
            s.apply(Setup { seed, b_seed: seed, ..TRIALS[1].setup });
            let a = &s.samples[0];
            println!("waits {seed}: sum {} peak {}", a.iter().sum::<f64>(), peak(Model::Waits, a));
        }
        for seed in 0..12u64 {
            let mut s = Sufficient::create();
            s.apply(Setup { seed, ..TRIALS[2].setup });
            println!("uniform {seed}: largest {}", largest(&s.samples[0]));
        }
        for seed in 0..30u64 {
            let mut s = Sufficient::create();
            s.apply(Setup { seed, ..TRIALS[3].setup });
            let a = sorted(&s.samples[0]);
            println!("cauchy {seed}: gap {:.3} range {:.2} to {:.2}", gap_of(&s), a[0], a[a.len() - 1]);
        }
        for seed in 0..12u64 {
            let mut s = Sufficient::create();
            s.apply(Setup { seed, b_seed: seed, ..TRIALS[5].setup });
            s.finish();
            let m = s.check_marks();
            println!("clustered {seed}: total {} marks {:?} far {:?} failed {:?} b {:?}", s.samples[0].iter().sum::<f64>(), m, m[0].and_then(|v| as_far(&s.check.rows[0], v)), s.failed, s.samples[1]);
        }
        for k in 0..TRIALS.len() {
            let s = after(k);
            let m = s.setup.model;
            println!("TRIAL {}: gap {} same {}", TRIALS[k].button, gap_of(&s), s.same());
            for (w, xs) in s.samples.iter().enumerate() {
                println!("   sample {w}: {:?} stat {:?} peak {:?}", xs, statistic(m, xs), if m == Model::Bell { None } else { Some(peak(m, xs)) });
            }
            for r in 0..s.better.rows.len() {
                println!("   better row {r}: {:?} exact {}", s.better.moments(r, PILE), exact_variance(m, contest(m)[r], s.setup.truth, s.setup.n));
            }
            let marks = s.check_marks();
            let pile = &s.check.rows[0];
            println!("   check marks {:?} far {:?} {:?} pile max {}", marks, marks[0].and_then(|v| as_far(pile, v)), marks[1].and_then(|v| as_far(pile, v)), pile.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            if k == 0 {
                println!("   runs {:?} {:?}", [s.orders.runs_for(0, KEEP), s.orders.runs_for(1, KEEP)], s.orders.alike([KEEP, KEEP]));
            }
        }
    }
}
