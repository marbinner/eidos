//! Generating functions and cumulants. A distribution packed into one function of a
//! dummy variable t: the moment generating function M(t) = E[e^{tX}], whose derivatives
//! at 0 are the moments, and its logarithm K(t) = ln M(t), whose derivatives at 0 are
//! the cumulants (mean, variance, third cumulant, ...). Sums of independent numbers
//! multiply their M's and so add their K's and every cumulant.
//!
//! The left of the picture is one distribution chosen from nine: K (or M) with its
//! tangent and osculating parabola at 0 and its wall, and a handle on t; under it the
//! density weighted by e^{tx} (whose area is M(t)) or tilted, e^{tx} f(x) / M(t), whose
//! mean is K′(t). The right is one of five lenses: two K's and their sum; the K of a
//! standardised sum fading to the bell's parabola; the characteristic function, where
//! there is no M (the Cauchy, whose average is the Cauchy again); the bound on a tail
//! that M gives; and for counts, the generating function in s = e^t.
//!
//! Conventions (the library's): the exponential and the gamma by their RATE; the
//! log-normal's σ is the spread of ln X; the Pareto P(X > x) = (x_m/x)^α for x ≥ x_m; the
//! binomial counts successes in 20 tries; the cumulants are κ₁ the mean, κ₂ the variance,
//! κ₃ = E[(X − μ)³] and κ₄ = E[(X − μ)⁴] − 3κ₂². The probability generating function is
//! G(s) = E[s^X] (so M(t) = G(e^t)), the characteristic function φ(t) = E[e^{itX}].

use super::plot::{self, Axis, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, AnyLaw, IrwinHall, Law, Pareto};
use crate::math::stats::Dist;

pub const DEF: SceneDef = SceneDef {
    id: "mgf",
    title: "Generating functions and cumulants",
    group: TOGETHER,
    blurb: "One function that holds every moment of a distribution: why sums become products, why cumulants add, and how the bell appears when all but two of them fade.",
    make: |_| Box::new(MgfScene::create()),
};

// ----- the distributions -----------------------------------------------------------------

/// The binomial's number of tries, and the normal's mean.
const TRIES: u32 = 20;
const NORMAL_MEAN: f64 = 1.0;

/// The distributions on offer: six with an M round 0, three without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Normal,
    Uniform,
    Exponential,
    Gamma,
    Poisson,
    Binomial,
    LogNormal,
    Pareto,
    Cauchy,
}

impl Kind {
    const ALL: [Kind; 9] = [Kind::Normal, Kind::Uniform, Kind::Exponential, Kind::Gamma, Kind::Poisson, Kind::Binomial, Kind::LogNormal, Kind::Pareto, Kind::Cauchy];

    fn index(self) -> usize {
        Kind::ALL.iter().position(|k| *k == self).unwrap_or(0)
    }

    fn word(self) -> &'static str {
        match self {
            Kind::Normal => "normal",
            Kind::Uniform => "uniform",
            Kind::Exponential => "exponential",
            Kind::Gamma => "gamma",
            Kind::Poisson => "Poisson",
            Kind::Binomial => "binomial",
            Kind::LogNormal => "log-normal",
            Kind::Pareto => "Pareto",
            Kind::Cauchy => "Cauchy",
        }
    }

    /// Its parameter on the slider: the label, the least and greatest values, the one it
    /// starts at, and whether the slider is logarithmic. The Cauchy has none.
    fn param(self) -> Option<(&'static str, f64, f64, f64, bool)> {
        Some(match self {
            Kind::Normal => (r"spread $\sigma$ (mean 1)", 0.3, 2.5, 1.0, false),
            Kind::Uniform => (r"width $b$ (on 0 to $b$)", 0.5, 4.0, 2.0, false),
            Kind::Exponential => (r"rate $\lambda$", 0.3, 3.0, 1.0, true),
            Kind::Gamma => (r"shape $k$ (rate 1)", 0.3, 10.0, 2.0, true),
            Kind::Poisson => (r"mean $\lambda$", 0.2, 20.0, 3.0, true),
            Kind::Binomial => (r"chance $p$ (20 tries)", 0.02, 0.98, 0.3, false),
            Kind::LogNormal => (r"$\sigma$ of $\ln X$", 0.2, 1.5, 1.0, false),
            Kind::Pareto => (r"tail index $\alpha$ ($x_m = 1$)", 0.5, 6.0, 3.0, true),
            Kind::Cauchy => return None,
        })
    }

    /// A parameter kept inside its slider's range.
    fn tame(self, v: f64) -> f64 {
        match self.param() {
            Some((_, lo, hi, start, _)) => {
                if v.is_finite() {
                    v.max(lo).min(hi)
                } else {
                    start
                }
            }
            None => 0.0,
        }
    }

    fn law(self, param: f64) -> AnyLaw {
        let v = self.tame(param);
        match self {
            Kind::Normal => Dist::Normal { mean: NORMAL_MEAN, sd: v }.into(),
            Kind::Uniform => Dist::Uniform { lo: 0.0, hi: v }.into(),
            Kind::Exponential => Dist::Exponential { rate: v }.into(),
            Kind::Gamma => Dist::Gamma { shape: v, rate: 1.0 }.into(),
            Kind::Poisson => Dist::Poisson { mean: v }.into(),
            Kind::Binomial => Dist::Binomial { n: TRIES, p: v }.into(),
            Kind::LogNormal => Dist::LogNormal { mu: 0.0, sigma: v }.into(),
            Kind::Pareto => Pareto { scale: 1.0, shape: v }.into(),
            Kind::Cauchy => Dist::Cauchy { centre: 0.0, scale: 1.0 }.into(),
        }
    }

    fn counts(self) -> bool {
        matches!(self, Kind::Poisson | Kind::Binomial)
    }

    /// No M for any t > 0.
    fn heavy(self) -> bool {
        matches!(self, Kind::LogNormal | Kind::Pareto | Kind::Cauchy)
    }

    /// The t beyond which M is infinite, for the two with a wall: the rate.
    fn wall(self, param: f64) -> Option<f64> {
        match self {
            Kind::Exponential => Some(self.tame(param)),
            Kind::Gamma => Some(1.0),
            _ => None,
        }
    }

    /// What it is, in a few words (the picture's heading).
    fn name(self, param: f64) -> String {
        let v = num_short(self.tame(param), 3);
        match self {
            Kind::Normal => format!(r"the normal, mean 1, $\sigma = {v}$"),
            Kind::Uniform => format!(r"the uniform on 0 to ${v}$"),
            Kind::Exponential => format!(r"the exponential of rate $\lambda = {v}$"),
            Kind::Gamma => format!(r"the gamma of shape $k = {v}$, rate 1"),
            Kind::Poisson => format!(r"the Poisson of mean $\lambda = {v}$"),
            Kind::Binomial => format!(r"the binomial, 20 tries, $p = {v}$"),
            Kind::LogNormal => format!(r"the log-normal, $\sigma = {v}$"),
            Kind::Pareto => format!(r"the Pareto, $\alpha = {v}$, $x_m = 1$"),
            Kind::Cauchy => "the Cauchy (centre 0, scale 1)".to_string(),
        }
    }

    /// Where M is finite, in words.
    fn domain(self, param: f64) -> String {
        match self {
            Kind::Normal | Kind::Uniform | Kind::Poisson | Kind::Binomial => r"every $t$".to_string(),
            Kind::Exponential | Kind::Gamma => format!(r"$t < {}$", num_short(self.wall(param).unwrap_or(1.0), 3)),
            Kind::LogNormal | Kind::Pareto => r"$t \le 0$ only".to_string(),
            Kind::Cauchy => r"$t = 0$ only".to_string(),
        }
    }
}

// ----- the mathematics ---------------------------------------------------------------------

/// K(t) = ln M(t), or NaN where M is infinite. (The log-normal's by `lognormal_tilt`,
/// which is fast enough to draw from.)
fn k_of(law: &AnyLaw, t: f64) -> f64 {
    if let AnyLaw::Dist(Dist::LogNormal { mu, sigma }) = *law {
        return lognormal_tilt(mu, sigma, t).map_or(f64::NAN, |m| m.0);
    }
    law.cgf(t).filter(|v| v.is_finite()).unwrap_or(f64::NAN)
}

/// For the log-normal e^{μ + σZ} and t < 0: K(t), K′(t) and K″(t), from E[e^{tX}],
/// E[X e^{tX}] and E[X² e^{tX}] as integrals over z against the normal density, by the
/// trapezoid rule with steps of 0.04 from z = −10 to 12 (the integrands are smooth and
/// fall off fast at both ends, where the rule's error falls off faster than any power of
/// the step): 551 points, some ten microseconds, where the library's quadrature takes a
/// millisecond. The tests hold it to the library's to 1e-9. At t = 0, the mean and
/// variance; for t > 0, None (M is infinite).
fn lognormal_tilt(mu: f64, sigma: f64, t: f64) -> Option<(f64, f64, f64)> {
    if !(t <= 0.0 && sigma > 0.0 && sigma.is_finite() && mu.is_finite()) {
        return None;
    }
    if t == 0.0 {
        let m = (mu + 0.5 * sigma * sigma).exp();
        return Some((0.0, m, m * m * (sigma * sigma).exp_m1()));
    }
    let (step, lo, n) = (0.04, -10.0, 551);
    let (mut m0, mut m1, mut m2) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let z = lo + step * i as f64;
        let x = (mu + sigma * z).exp();
        let w = (t * x - 0.5 * z * z).exp();
        m0 += w;
        m1 += w * x;
        m2 += w * x * x;
    }
    let norm = step / (2.0 * std::f64::consts::PI).sqrt();
    let (m0, m1, m2) = (m0 * norm, m1 * norm, m2 * norm);
    if !(m0 > 0.0 && m0.is_finite()) {
        return None;
    }
    let mean = m1 / m0;
    Some((m0.ln(), mean, m2 / m0 - mean * mean))
}

/// The first four cumulants, where they are finite.
fn kappas(law: &AnyLaw) -> [Option<f64>; 4] {
    [1, 2, 3, 4].map(|k| law.cumulant(k).filter(|v| v.is_finite()))
}

/// The moments about 0, E[X], E[X²], E[X³], E[X⁴], from the cumulants.
fn raw_from_cumulants([k1, k2, k3, k4]: [f64; 4]) -> [f64; 4] {
    [
        k1,
        k2 + k1 * k1,
        k3 + 3.0 * k2 * k1 + k1 * k1 * k1,
        k4 + 4.0 * k3 * k1 + 3.0 * k2 * k2 + 6.0 * k2 * k1 * k1 + k1.powi(4),
    ]
}

/// The cumulants from the moments about 0.
fn cumulants_from_raw([m1, m2, m3, m4]: [f64; 4]) -> [f64; 4] {
    [
        m1,
        m2 - m1 * m1,
        m3 - 3.0 * m2 * m1 + 2.0 * m1.powi(3),
        m4 - 4.0 * m3 * m1 - 3.0 * m2 * m2 + 12.0 * m2 * m1 * m1 - 6.0 * m1.powi(4),
    ]
}

/// The moments about 0 of X + Y for independent X and Y, from theirs:
/// E[(X + Y)ᵏ] = Σⱼ C(k, j) E[Xʲ] E[Yᵏ⁻ʲ].
fn raw_of_sum(x: [f64; 4], y: [f64; 4]) -> [f64; 4] {
    let mx = |j: usize| if j == 0 { 1.0 } else { x[j - 1] };
    let my = |j: usize| if j == 0 { 1.0 } else { y[j - 1] };
    let choose = |k: usize, j: usize| -> f64 { (1..=j).map(|i| (k + 1 - i) as f64 / i as f64).product() };
    std::array::from_fn(|i| {
        let k = i + 1;
        (0..=k).map(|j| choose(k, j) * mx(j) * my(k - j)).sum()
    })
}

/// K′(t) and K″(t): the mean and variance of the law tilted by t. From the tilted law
/// where the library has it in its own family; otherwise by differences of K (five
/// points, or four on one side where t is at the edge of where M is finite).
fn tilt_moments(law: &AnyLaw, t: f64) -> Option<(f64, f64)> {
    if !t.is_finite() || !k_of(law, t).is_finite() {
        return None;
    }
    if let Some(l) = laws::tilt(law, t) {
        return Some((l.mean()?, l.variance()?));
    }
    if let AnyLaw::Dist(Dist::LogNormal { mu, sigma }) = *law {
        return lognormal_tilt(mu, sigma, t).map(|m| (m.1, m.2));
    }
    if t == 0.0 {
        return Some((law.mean()?, law.variance()?));
    }
    let scale = law.sd().filter(|s| *s > 0.0).map_or(1.0, |s| 1.0 / s);
    let h = 1e-3 * scale;
    let k = |s: f64| law.cgf(s).filter(|v| v.is_finite());
    let k0 = k(t)?;
    match (k(t - 2.0 * h), k(t - h), k(t + h), k(t + 2.0 * h)) {
        (Some(a), Some(b), Some(c), Some(d)) => {
            let d1 = (8.0 * (c - b) - (d - a)) / (12.0 * h);
            let d2 = (-d + 16.0 * c - 30.0 * k0 + 16.0 * b - a) / (12.0 * h * h);
            Some((d1, d2))
        }
        (Some(a), Some(b), _, _) => {
            let c = k(t - 3.0 * h)?;
            let d1 = (3.0 * k0 - 4.0 * b + a) / (2.0 * h);
            let d2 = (2.0 * k0 - 5.0 * b + 4.0 * a - c) / (h * h);
            Some((d1, d2))
        }
        _ => None,
    }
}

/// Where the weighted curve e^{tx} f(x) of a law with no M turns up for good (t ≠ 0):
/// the larger root of t = −(ln f)′(x) (for t < 0 the Cauchy's, on the left). None where
/// it rises everywhere (the Cauchy with |t| ≥ 1; a log-normal tilted hard).
fn turn_point(kind: Kind, param: f64, t: f64) -> Option<f64> {
    if !(t.is_finite() && t != 0.0) {
        return None;
    }
    match kind {
        Kind::LogNormal if t > 0.0 => {
            // −(ln f)′ = (ln x + σ²)/(σ² x), largest at x = e^{1 − σ²}, then falling to 0
            let s2 = kind.tame(param).powi(2);
            let g = |x: f64| (x.ln() + s2) / (s2 * x);
            let top = (1.0 - s2).exp();
            if g(top) <= t {
                return None;
            }
            let mut far = 2.0 * top;
            while g(far) > t && far < 1e12 {
                far *= 2.0;
            }
            laws::find_root(|x| g(x) - t, top, far)
        }
        Kind::Pareto if t > 0.0 => Some(((kind.tame(param) + 1.0) / t).max(1.0)),
        Kind::Cauchy => {
            let a = t.abs();
            (a < 1.0).then(|| t.signum() * (1.0 + (1.0 - a * a).sqrt()) / a)
        }
        _ => None,
    }
}

/// The x in [a, b] where a function of one peak is highest (golden sections).
fn peak_of(g: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let r = 0.5 * (5f64.sqrt() - 1.0);
    let (mut a, mut b) = (a, b);
    let (mut c, mut d) = (b - r * (b - a), a + r * (b - a));
    let (mut gc, mut gd) = (g(c), g(d));
    for _ in 0..120 {
        if gc > gd {
            b = d;
            (d, gd) = (c, gc);
            c = b - r * (b - a);
            gc = g(c);
        } else {
            a = c;
            (c, gc) = (d, gd);
            d = a + r * (b - a);
            gd = g(d);
        }
    }
    0.5 * (a + b)
}

/// The best bound on P(X ≥ a) that M gives, as (−ln of it, the best t): the largest gap
/// t a − K(t) for 0 ≤ t (where M is finite). K is convex, so the gap has one peak, where
/// K′(t) = a: the tilt that moves the mean to a. None where M is infinite for every
/// t > 0, and (0, 0) for a at or below the mean.
fn chernoff(law: &AnyLaw, a: f64, wall: Option<f64>) -> Option<(f64, f64)> {
    let mean = law.mean()?;
    if law.cgf(1e-6).is_none() || !a.is_finite() {
        return None;
    }
    if a <= mean {
        return Some((0.0, 0.0));
    }
    let gap = |t: f64| {
        let k = k_of(law, t);
        if k.is_finite() {
            t * a - k
        } else {
            f64::NEG_INFINITY
        }
    };
    let top = match wall {
        Some(w) => w * (1.0 - 1e-9),
        None => {
            // double out until the gap falls (or far enough: a bounded count's gap rises
            // for ever towards its limit at the top of the support)
            let mut t = law.sd().filter(|s| *s > 0.0).map_or(1.0, |s| 1.0 / s);
            while gap(2.0 * t) > gap(t) && t < 200.0 {
                t *= 2.0;
            }
            2.0 * t
        }
    };
    let best = peak_of(gap, 0.0, top);
    Some((gap(best).max(0.0), best))
}

/// P(X ≥ a), exactly (for a count, the chance of a or more).
fn tail_at(law: &AnyLaw, a: f64) -> f64 {
    if law.discrete() {
        law.survival(a.ceil() - 1.0)
    } else {
        law.survival(a)
    }
}

/// The K of the standardised sum of n independent copies, (S − nμ)/(σ√n), at t:
/// n K(t/(σ√n)) − √n μ t/σ. Its cumulants are 0, 1, κ₃/(σ³√n), κ₄/(σ⁴n), ...
fn k_standard_sum(law: &AnyLaw, mean: f64, sd: f64, n: f64, t: f64) -> f64 {
    let r = sd * n.sqrt();
    n * k_of(law, t / r) - n * mean * t / r
}

/// The law of the sum of n copies, where it has a name: so that its lean and excess can be
/// read from it, independently of the rule that they fall as 1/√n and 1/n.
fn sum_law(kind: Kind, param: f64, n: u32) -> Option<AnyLaw> {
    let v = kind.tame(param);
    let m = n as f64;
    Some(match kind {
        Kind::Normal => Dist::Normal { mean: m * NORMAL_MEAN, sd: v * m.sqrt() }.into(),
        // (scaled by the width, which changes neither the lean nor the excess)
        Kind::Uniform => IrwinHall { n: n.clamp(1, 10_000) }.into(),
        Kind::Exponential => Dist::Gamma { shape: m, rate: v }.into(),
        Kind::Gamma => Dist::Gamma { shape: m * v, rate: 1.0 }.into(),
        Kind::Poisson => Dist::Poisson { mean: m * v }.into(),
        Kind::Binomial => Dist::Binomial { n: TRIES * n, p: v }.into(),
        _ => return None,
    })
}

/// The characteristic function of the standard Cauchy, e^{−|t|}, and of the standard
/// bell, e^{−t²/2}; that of an average of n is φ(t/n)ⁿ: e^{−|t|} again, and e^{−t²/(2n)}.
fn cauchy_cf(t: f64) -> f64 {
    (-t.abs()).exp()
}

fn bell_cf_of_average(n: f64, t: f64) -> f64 {
    (-0.5 * t * t / n).exp()
}

/// The averages of `n` standard Cauchy numbers, `CF_AVERAGES` of them, from a seed.
fn cauchy_averages(n: usize, seed: u64) -> Vec<f64> {
    let law: AnyLaw = Dist::Cauchy { centre: 0.0, scale: 1.0 }.into();
    let mut rng = Rng::new(seed ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (0..CF_AVERAGES).map(|_| (0..n).map(|_| law.sample(&mut rng)).sum::<f64>() / n.max(1) as f64).collect()
}

/// The average of cos(t x) over a sample: its characteristic function's real part as
/// these numbers have it.
fn empirical_cf(values: &[f64], t: f64) -> f64 {
    values.iter().map(|x| (t * x).cos()).sum::<f64>() / values.len().max(1) as f64
}

/// A count's probability generating function G(s) = E[s^X] (s ≥ 0): M(ln s), and the
/// chance of 0 at s = 0.
fn pgf(law: &AnyLaw, s: f64) -> f64 {
    if s > 0.0 {
        law.mgf(s.ln()).unwrap_or(f64::NAN)
    } else if s == 0.0 {
        law.density(0.0)
    } else {
        f64::NAN
    }
}

/// The count left when each one counted is kept with chance q, as its own family has it:
/// G(1 − q + qs) is the binomial's with p q, the Poisson's with λ q.
fn thinned(law: &AnyLaw, q: f64) -> Option<AnyLaw> {
    match *law {
        AnyLaw::Dist(Dist::Binomial { n, p }) => Some(Dist::Binomial { n, p: p * q }.into()),
        AnyLaw::Dist(Dist::Poisson { mean }) => Some(Dist::Poisson { mean: mean * q }.into()),
        _ => None,
    }
}

/// The chance that k are kept, worked out from the count itself: Σⱼ P(X = j) C(j, k) qᵏ
/// (1 − q)ʲ⁻ᵏ, over j until the terms are negligible.
fn thinned_chance(law: &AnyLaw, q: f64, k: u32) -> f64 {
    // (none kept, or all)
    if q <= 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if q >= 1.0 {
        return law.density(k as f64);
    }
    let hi = law.upper_quantile(1e-17).min(100_000.0).max(k as f64) as u32;
    let lnq = q.ln();
    let ln1q = (-q).ln_1p();
    (k..=hi)
        .map(|j| {
            let ln_choose = crate::math::stats::ln_choose(j as f64, k as f64);
            let rest = if j > k { (j - k) as f64 * ln1q } else { 0.0 };
            law.density(j as f64) * (ln_choose + k as f64 * lnq + rest).exp()
        })
        .sum()
}

// ----- the pairs added ---------------------------------------------------------------------

/// The two independent numbers added in "add two", and the law their sum has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    Poissons,
    Gammas,
    Normals,
    Rates,
}

impl Pair {
    const ALL: [Pair; 4] = [Pair::Poissons, Pair::Gammas, Pair::Normals, Pair::Rates];

    fn index(self) -> usize {
        Pair::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }

    fn word(self) -> &'static str {
        match self {
            Pair::Poissons => "Poissons",
            Pair::Gammas => "gammas",
            Pair::Normals => "normals",
            Pair::Rates => "two rates",
        }
    }

    fn laws(self) -> (AnyLaw, AnyLaw) {
        match self {
            Pair::Poissons => (Dist::Poisson { mean: 2.0 }.into(), Dist::Poisson { mean: 3.0 }.into()),
            Pair::Gammas => (Dist::Gamma { shape: 2.0, rate: 1.0 }.into(), Dist::Gamma { shape: 3.0, rate: 1.0 }.into()),
            Pair::Normals => (Dist::Normal { mean: 1.0, sd: 1.0 }.into(), Dist::Normal { mean: -2.0, sd: 0.5 }.into()),
            Pair::Rates => (Dist::Gamma { shape: 2.0, rate: 1.0 }.into(), Dist::Gamma { shape: 2.0, rate: 4.0 }.into()),
        }
    }

    /// The law of X + Y in their family; for gammas of two rates, which have none, the
    /// gamma with the same mean and variance (whose K is not the sum's).
    fn named(self) -> AnyLaw {
        match self {
            Pair::Poissons => Dist::Poisson { mean: 5.0 }.into(),
            Pair::Gammas => Dist::Gamma { shape: 5.0, rate: 1.0 }.into(),
            Pair::Normals => Dist::Normal { mean: -1.0, sd: 1.25f64.sqrt() }.into(),
            Pair::Rates => {
                let (x, y) = self.laws();
                let m = x.mean().unwrap_or(1.0) + y.mean().unwrap_or(1.0);
                let v = x.variance().unwrap_or(1.0) + y.variance().unwrap_or(1.0);
                Dist::Gamma { shape: m * m / v, rate: m / v }.into()
            }
        }
    }

    /// The names of X, Y and the sum's law, as the chart writes them.
    fn names(self) -> [&'static str; 3] {
        match self {
            Pair::Poissons => [r"Poisson, $\lambda = 2$", r"Poisson, $\lambda = 3$", r"Poisson, $\lambda = 5$"],
            Pair::Gammas => [r"gamma, $k = 2$", r"gamma, $k = 3$", r"gamma, $k = 5$"],
            Pair::Normals => [r"normal $(1, 1^2)$", r"normal $(-2, 0.5^2)$", r"normal $(-1, 1.25)$"],
            Pair::Rates => [r"gamma, $k = 2$, rate 1", r"gamma, $k = 2$, rate 4", "the gamma with the same mean and variance"],
        }
    }

    /// The t range of its chart (short of any wall) and the K range.
    fn ranges(self) -> ([f64; 2], [f64; 2]) {
        match self {
            Pair::Poissons => ([-2.0, 1.2], [-5.5, 12.0]),
            Pair::Gammas => ([-2.0, 0.9], [-6.0, 12.0]),
            Pair::Normals => ([-2.0, 2.0], [-1.5, 5.0]),
            Pair::Rates => ([-2.0, 0.95], [-3.0, 8.0]),
        }
    }
}

/// The table of "add two": for X, Y and X + Y, the four cumulants and three moments
/// (E[X²], E[X³] about 0 and E[(X − μ)⁴] about the mean). X + Y's are worked out from its
/// moments, which independence gives from X's and Y's (`raw_of_sum`): so that the
/// cumulants are seen to add, not assumed to.
#[derive(Clone, Debug, PartialEq)]
struct SumTable {
    /// Rows: κ₁, κ₂, κ₃, κ₄, E[X²], E[X³], E[(X − μ)⁴]; columns X, Y, X + Y.
    rows: [[f64; 3]; 7],
}

impl SumTable {
    fn of(pair: Pair) -> SumTable {
        let (x, y) = pair.laws();
        let k = |l: &AnyLaw| kappas(l).map(|v| v.unwrap_or(f64::NAN));
        let (kx, ky) = (k(&x), k(&y));
        let (mx, my) = (raw_from_cumulants(kx), raw_from_cumulants(ky));
        let ms = raw_of_sum(mx, my);
        let ks = cumulants_from_raw(ms);
        let col = |k: [f64; 4], m: [f64; 4]| [k[0], k[1], k[2], k[3], m[1], m[2], k[3] + 3.0 * k[1] * k[1]];
        let (a, b, c) = (col(kx, mx), col(ky, my), col(ks, ms));
        SumTable { rows: std::array::from_fn(|i| [a[i], b[i], c[i]]) }
    }

    /// Whether row i of the sum is the sum of X's and Y's (to the digits shown).
    fn adds(&self, i: usize) -> bool {
        let [a, b, c] = self.rows[i];
        (a + b - c).abs() <= 1e-9 * (1.0 + c.abs())
    }
}

// ----- the experiments ---------------------------------------------------------------------

/// What the right of the picture shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Sum,
    Bell,
    NoM,
    Bound,
    Counts,
}

impl Lens {
    const ALL: [Lens; 5] = [Lens::Sum, Lens::Bell, Lens::NoM, Lens::Bound, Lens::Counts];

    fn index(self) -> usize {
        Lens::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn word(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Sum, false) => "add two",
            (Lens::Sum, true) => "add",
            (Lens::Bell, false) => "towards the bell",
            (Lens::Bell, true) => "bell",
            (Lens::NoM, false) => r"no $M$",
            (Lens::NoM, true) => r"no $M$",
            (Lens::Bound, false) => "a tail bound",
            (Lens::Bound, true) => "bound",
            (Lens::Counts, false) => "counts",
            (Lens::Counts, true) => "counts",
        }
    }
}

/// Which function the left's top chart draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Face {
    M,
    K,
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    kind: Kind,
    param: f64,
    face: Face,
    t: f64,
    lens: Lens,
    pair: Pair,
    /// The bell's n, the characteristic function's n, the tail's a, the thinning's q.
    bell_n: usize,
    cf_n: usize,
    a: f64,
    q: f64,
    /// t sweeps from −1 to 1 as the experiment starts.
    sweep: bool,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "slope and curvature",
        caption: r"A gamma of shape 2 and rate 1: mean 2, variance 2. Its $M(t)$, the average of $e^{tX}$, is 1 at $t = 0$, as every $M$ is. Its slope there is the mean, 2 (white: the tangent $1 + 2t$); its second derivative is the mean square $E[X^2] = 6$ (blue: the parabola $1 + 2t + 3t^2$, which hugs it at 0); the third would give $E[X^3] = 24$. Below: the density weighted by $e^{tx}$. The area under it is $M(t)$: 2.78 at $t = 0.4$. From $t = 1$ on, $e^{tx}$ outgrows the density's $e^{-x}$ and the area is infinite: the wall (pink). Drag the orange dot; click $K(t)$ for the logarithm.",
        kind: Kind::Gamma,
        param: 2.0,
        face: Face::M,
        t: 0.4,
        lens: Lens::Sum,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 12.0,
        q: 0.5,
        sweep: false,
    },
    Trial {
        button: "add two: the curves add",
        caption: r"Right: the $K$ of a Poisson of mean 2 (green) and of one of mean 3 (orange). For independent $X$ and $Y$ the sum's $K$ is $K_X + K_Y$ (yellow), and that is the $K$ of the Poisson of mean 5, $5(e^t - 1)$ (purple, under it): a sum of independent Poissons is a Poisson. So every cumulant adds: the means, the variances, the third and the fourth cumulants are 2 and 3, and 5 for the sum (the table, worked out from the sum's moments). The moments about 0 do not add: $E[X^3]$ is 22 and 57, and for the sum 205, not 79. The third moment about the mean is $\kappa_3$, and adds; the fourth, $\kappa_4 + 3\kappa_2^2$, does not: 14 and 30, and 80. Try the gammas (one rate), the normals, and “two rates”, whose sum is no gamma.",
        kind: Kind::Poisson,
        param: 2.0,
        face: Face::K,
        t: 0.5,
        lens: Lens::Sum,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 12.0,
        q: 0.5,
        sweep: false,
    },
    Trial {
        button: r"the lean fades like $1/\sqrt n$",
        caption: r"Add $n$ exponentials of rate 1 and standardise the sum: $(S - n)/\sqrt n$. Its $K$ is $nK(t/\sqrt n) - \sqrt n\,t$ and its cumulants are 0, 1, $2/\sqrt n$, $6/n$, …: past the second, each falls by one more factor $\sqrt n$. The curves for $n = 1$, 4, 16 and 64 close in on $t^2/2$ (blue), the $K$ of the standard bell, and the wall moves out to $t = \sqrt n$. At $t = 1$ the gap to $t^2/2$ is 0.27 at $n = 4$, 0.10 at 16, 0.046 at 64 and 0.022 at 256: in the end it halves each time $n$ grows fourfold, as $1/\sqrt n$ does. Below: the sum is a gamma of shape $n$, whose lean is $2/\sqrt n$ and excess $6/n$ (0.5 and 0.375 at $n = 16$), lines of slope $-1/2$ and $-1$. What is left as they fade is the parabola, the bell: the central limit theorem. (A theorem: the normals, counting a fixed number as one of spread 0, are the only distributions whose cumulants past the second are all 0, the only ones whose $K$ is a parabola.)",
        kind: Kind::Exponential,
        param: 1.0,
        face: Face::K,
        t: 0.4,
        lens: Lens::Bell,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 12.0,
        q: 0.5,
        sweep: false,
    },
    Trial {
        button: "no such function",
        caption: r"A log-normal ($\ln X$ normal with mean 0 and spread 1). Every moment exists, $E[X^k] = e^{k^2/2}$: 1.65, 7.39, 90.0, 2 981, … They grow so fast that $\sum_k E[X^k]\,t^k/k!$ diverges for every $t > 0$, and $M(t)$ is infinite there: below, at $t = 0.6$, the weighted curve turns up at $x = 3.96$ and grows without end (at $t = 0.1$ it turns up only at $x = 48.9$, but it does). $K$ exists only for $t \le 0$. The Pareto has only the moments of order below $\alpha$, and the Cauchy not even a mean. Right: what there always is instead, the characteristic function $E[e^{itX}]$. The Cauchy's is $e^{-|t|}$, and that of an average of $n$ is $(e^{-|t|/n})^n = e^{-|t|}$, the same: averaging Cauchy numbers does nothing. In these 1 000 simulated averages of 100, $\cos(t\bar x)$ averages to within 0.030 of $e^{-|t|}$ at each of the chart's 41 values of $t$.",
        kind: Kind::LogNormal,
        param: 1.0,
        face: Face::M,
        t: 0.6,
        lens: Lens::NoM,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 12.0,
        q: 0.5,
        sweep: false,
    },
    Trial {
        button: "tilt",
        caption: r"Tilting multiplies each chance by $e^{tk}$ and divides by $M(t)$, to make the total 1 again. For a Poisson of mean 3 that is a Poisson again, of mean $3e^t$: as $t$ sweeps up from $-1$ the bars walk through the Poissons, the tilted mean following the slope $K'(t)$ of the orange tangent (and its variance the curvature $K''(t)$, here $3e^t$ too). A normal tilted is the normal moved by $\sigma^2 t$; an exponential, the exponential of rate $\lambda - t$. Such families are the exponential families of the next scene. The sweep stops at $t = 0.98$, where the mean is 8: the tilt that gives the best bound on $P(X \ge 8)$ (right), 0.058, against the true 0.0119.",
        kind: Kind::Poisson,
        param: 3.0,
        face: Face::K,
        t: 1.0,
        lens: Lens::Bound,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 8.0,
        q: 0.5,
        sweep: true,
    },
    Trial {
        button: "a bound on the tail",
        caption: r"For every $t \ge 0$, $P(X \ge a) \le e^{-ta} M(t)$, since $e^{tX}$ is positive and at least $e^{ta}$ whenever $X \ge a$. The best $t$ makes $at - K(t)$ largest (left: the gap between the yellow line of slope $a$ and $K$), where $K'(t^*) = a$: the tilt that moves the mean to $a$. For a binomial of 20 tries with $p = 0.3$, at $a = 12$: $t^* = 1.25$, and the bound is 0.0215 against the true 0.00514, 4.2 times as large. From $a = 8$ to 18 the bound stays between 2.79 and 4.36 times the truth, which falls from 0.23 to $3.8 \times 10^{-8}$; at $a = 20$ both are $0.3^{20} = 3.5 \times 10^{-11}$. Chebyshev's bound (grey) falls only like $1/a^2$: 0.12 at $a = 12$. For a sum of two exponentials choose the gamma: the ratio then grows with $a$ (17 at $a = 10$, 54 at 30), but both fall as $e^{-a}$ times a power of $a$, the truth as $(1+a)e^{-a}$ and the bound as $\tfrac14 e^2 a^2 e^{-a}$: one power of $a$ apart.",
        kind: Kind::Binomial,
        param: 0.3,
        face: Face::K,
        t: f64::NAN,
        lens: Lens::Bound,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 12.0,
        q: 0.5,
        sweep: false,
    },
    Trial {
        button: "for counts",
        caption: r"For a count put $s = e^t$: $G(s) = E[s^X] = \sum_k P(X = k)\,s^k$, the probability generating function, and $M(t) = G(e^t)$. For a binomial of 20 tries with $p = 0.3$ it is the polynomial $(0.7 + 0.3s)^{20}$, and its coefficients are the chances of the counts. Its value at 0 is $P(X = 0) = 0.7^{20} = 0.000798$, its slope at 1 the mean, 6. At $s = 0.7$ the bright parts of the green bars, $P(X = k)\,0.7^k$, add up to $G(0.7) = 0.152$. Keep each success with chance $q = 0.5$, independently: the kept count's $G$ is $G(1 - q + qs) = (0.85 + 0.15s)^{20}$, one generating function inside another, and that is the binomial of 20 tries with $p = 0.15$ (orange bars, worked out from the count, under the purple dots). A Poisson thinned is a Poisson: $e^{\lambda(s - 1)}$ becomes $e^{\lambda q(s - 1)}$.",
        kind: Kind::Binomial,
        param: 0.3,
        face: Face::M,
        t: -0.356_674_943_938_732_4,
        lens: Lens::Counts,
        pair: Pair::Poissons,
        bell_n: 16,
        cf_n: 100,
        a: 12.0,
        q: 0.5,
        sweep: false,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;
/// Averages of Cauchy numbers simulated in "no M", and the seed.
const CF_AVERAGES: usize = 1000;
const CF_SEED: u64 = 7;
/// How long the tilt's sweep takes (seconds), from t = −1 to 1.
const SWEEP_SECONDS: f64 = 6.0;
/// Points along the curves of the charts.
const A_POINTS: usize = 241;
const B_POINTS: usize = 241;
const LENS_POINTS: usize = 201;
/// The n of the bell lens's faint curves, and the most n there.
const BELL_NS: [usize; 4] = [1, 4, 16, 64];
const BELL_MOST: usize = 1024;
/// The bell lens's chart of the lean and the excess: the n of its dots.
const FADE_NS: [usize; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

// ----- what is worked out when a setting changes -------------------------------------------

/// The left's top chart for a distribution, for each of its faces (K, M): the t range,
/// K on a grid across it, and the y range; and the cumulants at 0. Worked out when the
/// distribution changes. M is drawn over a range of its own, where it is not above 12:
/// it grows like e^{μt}, and over K's range it would be a wall of numbers.
#[derive(Clone, Debug)]
struct Gen {
    kind: Kind,
    param: f64,
    law: AnyLaw,
    /// For K (0) and M (1): the t range; K at `A_POINTS` values of t across it (NaN where
    /// M is infinite); the y range.
    ts: [[f64; 2]; 2],
    ks: [Vec<f64>; 2],
    ys: [[f64; 2]; 2],
    /// Where the handle may go: short of a wall (in either face, within its range).
    grip: [f64; 2],
    kap: [Option<f64>; 4],
}

/// The index of a face in `Gen`'s lists.
fn face_index(face: Face) -> usize {
    match face {
        Face::K => 0,
        Face::M => 1,
    }
}

/// The highest M the chart of M is drawn for.
const M_CAP: f64 = 12.0;

impl Gen {
    fn of(kind: Kind, param: f64) -> Gen {
        let param = kind.tame(param);
        let law = kind.law(param);
        let kap = kappas(&law);
        let sd = law.sd().filter(|s| s.is_finite() && *s > 0.0);
        let inv = sd.map_or(1.0, |s| 1.0 / s);
        let ts = match kind {
            Kind::Normal | Kind::Uniform | Kind::Poisson => [-3.0 * inv, 3.0 * inv],
            Kind::Exponential => [-3.0 * param, 1.25 * param],
            Kind::Gamma => [-3.0 * inv, 1.25],
            Kind::Binomial => [-3.0, 3.0],
            Kind::LogNormal | Kind::Pareto => [-3.0 * inv, 1.5 * inv],
            Kind::Cauchy => [-2.0, 2.0],
        };
        let grip = match kind.wall(param) {
            Some(w) => [ts[0], 0.8 * w],
            None => ts,
        };
        let grid = |r: [f64; 2]| -> Vec<f64> { (0..A_POINTS).map(|i| k_of(&law, r[0] + (r[1] - r[0]) * i as f64 / (A_POINTS - 1) as f64)).collect() };
        let ks = grid(ts);
        // K's range: its values, and the bell's parabola at the ends (where K runs up a
        // wall, the parabola's height keeps the chart on the part near 0)
        let parabola = |t: f64| match (kap[0], kap[1]) {
            (Some(m), Some(v)) => m * t + 0.5 * v * t * t,
            _ => 0.0,
        };
        let top_parabola = parabola(ts[0]).max(parabola(ts[1])).max(0.5);
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        for &k in ks.iter().filter(|k| k.is_finite()) {
            lo = lo.min(k);
            hi = hi.max(k);
        }
        hi = hi.min(1.6 * top_parabola).max(if kind.heavy() { 0.6 * top_parabola } else { 0.0 });
        if kind == Kind::Cauchy {
            (lo, hi) = (-1.0, 1.0);
        }
        let pad = 0.08 * (hi - lo).max(0.5);
        let y_k = [lo - pad, hi + pad];
        // M's t range: out to a little beyond where M reaches `M_CAP` on either side (and
        // its wall, if near), within K's
        let cap = M_CAP.ln();
        let edge = |end: f64| -> f64 {
            let end = match kind.wall(param) {
                Some(w) if end > 0.0 => end.min(w * (1.0 - 1e-9)),
                _ => end,
            };
            let k = k_of(&law, end);
            if kind.heavy() || !(k.is_finite() && k > cap) {
                return f64::INFINITY;
            }
            laws::find_root(|t| k_of(&law, t) - cap, 0.0, end).map_or(f64::INFINITY, |t| 1.6 * t.abs())
        };
        let (left, right) = (edge(ts[0]), edge(ts[1]));
        let ts_m = if kind.heavy() {
            ts
        } else {
            let hi = ts[1].min(right);
            [ts[0].max(-left).max(-2.0 * hi), hi]
        };
        let ks_m = grid(ts_m);
        let top_m = ks_m.iter().filter(|k| k.is_finite()).fold(0.0f64, |a, k| a.max(k.exp())).min(M_CAP);
        let y_m = [0.0, (1.15 * top_m).max(2.5)];
        Gen { kind, param, law, ts: [ts, ts_m], ks: [ks, ks_m], ys: [y_k, y_m], grip, kap }
    }

    /// The t of point i of a face's grid.
    fn t_at(&self, face: Face, i: usize) -> f64 {
        let r = self.ts[face_index(face)];
        r[0] + (r[1] - r[0]) * i as f64 / (A_POINTS - 1) as f64
    }

    /// Where the handle may be dragged in a face: its range, short of a wall (a law with no
    /// M may be dragged on into where it is infinite).
    fn bounds(&self, face: Face) -> [f64; 2] {
        let r = self.ts[face_index(face)];
        let hi = if self.kind.heavy() { r[1] } else { self.grip[1].min(r[1]) };
        [self.grip[0].max(r[0]), hi]
    }

    /// The mean and E[X²], where they exist.
    fn mean(&self) -> Option<f64> {
        self.kap[0]
    }

    fn mean_square(&self) -> Option<f64> {
        Some(self.kap[1]? + self.kap[0]?.powi(2))
    }
}

/// The tilt by the t of the handle: K(t), the tilted law's mean K′(t) and variance K″(t),
/// the tilted law in its own family where it has one, and (where there is no M) where
/// the weighted curve turns up.
#[derive(Clone, Debug)]
struct TiltNow {
    t: f64,
    k: Option<f64>,
    moments: Option<(f64, f64)>,
    closed: Option<AnyLaw>,
    turn: Option<f64>,
}

impl TiltNow {
    fn of(g: &Gen, t: f64) -> TiltNow {
        let k = Some(k_of(&g.law, t)).filter(|v| v.is_finite());
        TiltNow { t, k, moments: tilt_moments(&g.law, t), closed: laws::tilt(&g.law, t), turn: turn_point(g.kind, g.param, t) }
    }

    /// e^{tx} f(x) (weighted) or e^{tx} f(x) / M(t) (tilted) at x.
    fn weighted(&self, law: &AnyLaw, x: f64, tilted: bool) -> f64 {
        let l = law.ln_density(x);
        if l == f64::NEG_INFINITY || !l.is_finite() {
            return if l == f64::NEG_INFINITY { 0.0 } else { f64::NAN };
        }
        let norm = if tilted { self.k.unwrap_or(f64::NAN) } else { 0.0 };
        (l + self.t * x - norm).exp()
    }
}

/// What the left's lower chart is to show: its ranges, the density and the weighted or
/// tilted curve (for a count, their bars from `first`).
#[derive(Clone, Debug, Default)]
struct Lower {
    xs: [f64; 2],
    ys: [f64; 2],
    f: Vec<(f64, f64)>,
    g: Vec<(f64, f64)>,
    first: i64,
    f_bars: Vec<f64>,
    g_bars: Vec<f64>,
}

impl Lower {
    fn of(gen: &Gen, tilt: &TiltNow, face: Face) -> Lower {
        let law = &gen.law;
        let tilted = face == Face::K && tilt.k.is_some();
        // the range: the bulk of the law and of its tilt (where it has one in its family),
        // and for a law with no M, far enough to see the weighted curve turn up
        let q = |l: &AnyLaw, p: f64| (l.quantile(p), l.upper_quantile(p));
        let (mut lo, mut hi) = q(law, 0.002);
        if let Some(c) = &tilt.closed {
            let (a, b) = q(c, 0.002);
            lo = lo.min(a);
            hi = hi.max(b);
        }
        match gen.kind {
            Kind::Uniform => (lo, hi) = (-0.1 * gen.param, 1.1 * gen.param),
            Kind::LogNormal => {
                lo = 0.0;
                hi = law.upper_quantile(0.03);
                if let Some(x) = tilt.turn.filter(|_| tilt.t > 0.0) {
                    hi = hi.max((2.5 * x).min(law.upper_quantile(1e-4)));
                } else if tilt.t > 0.0 {
                    hi = law.upper_quantile(1e-3);
                }
            }
            Kind::Pareto => {
                lo = 0.5;
                hi = law.upper_quantile(0.02).min(10.0);
                if let Some(x) = tilt.turn.filter(|_| tilt.t > 0.0) {
                    hi = hi.max((2.5 * x).min(40.0));
                }
            }
            Kind::Cauchy => {
                let reach = tilt.turn.map_or(8.0, |x| (2.5 * x.abs()).clamp(8.0, 40.0));
                (lo, hi) = (-reach, reach);
            }
            _ => {}
        }
        if law.discrete() {
            lo = lo.floor() - 0.5;
            hi = hi.ceil() + 0.5;
        } else if !matches!(gen.kind, Kind::LogNormal | Kind::Pareto | Kind::Cauchy | Kind::Uniform) {
            let pad = 0.04 * (hi - lo);
            lo = if law.support().0 >= 0.0 { (lo - pad).max(-pad) } else { lo - pad };
            hi += pad;
        }
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            (lo, hi) = (-1.0, 1.0);
        }
        let mut out = Lower { xs: [lo, hi], ..Default::default() };
        let other = |x: f64| tilt.weighted(law, x, tilted);
        if law.discrete() {
            let (a, b) = ((lo + 0.5).round() as i64, (hi - 0.5).round() as i64);
            out.first = a;
            out.f_bars = (a..=b).map(|k| law.density(k as f64)).collect();
            out.g_bars = (a..=b).map(|k| other(k as f64)).collect();
        } else {
            let x_at = |i: usize| lo + (hi - lo) * i as f64 / (B_POINTS - 1) as f64;
            out.f = (0..B_POINTS).map(|i| (x_at(i), law.density(x_at(i)))).collect();
            out.g = (0..B_POINTS).map(|i| (x_at(i), other(x_at(i)))).collect();
        }
        // the height: the larger peak of the two (a density infinite at an end, the gamma's
        // of shape below 1, is cut at four times its height at the median; a weighted curve
        // that turns up for ever, at twice the density's peak)
        let peak = |v: &[f64]| v.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
        let fy: Vec<f64> = if law.discrete() { out.f_bars.clone() } else { out.f.iter().map(|p| p.1).collect() };
        let gy: Vec<f64> = if law.discrete() { out.g_bars.clone() } else { out.g.iter().map(|p| p.1).collect() };
        let mut top_f = peak(&fy);
        // (a density infinite at the lower end of its support is cut at four times its
        // height at the mean)
        let start = law.support().0;
        let centre = law.mean().unwrap_or_else(|| law.median());
        if !law.discrete() && start.is_finite() && centre.is_finite() && law.density(start + 1e-9 * (1.0 + start.abs())) > 1e3 * law.density(centre) {
            top_f = top_f.min(4.0 * law.density(centre).max(1e-9));
        }
        let mut top_g = peak(&gy);
        if gen.kind.heavy() && tilt.t > 0.0 {
            top_g = top_g.min(2.0 * top_f);
        } else if !law.discrete() {
            if let Some(m) = tilt.moments.map(|m| m.0) {
                let at = tilt.weighted(law, m, tilted);
                if at.is_finite() && at > 0.0 {
                    top_g = top_g.min(4.0 * at);
                }
            }
        }
        let top = top_f.max(top_g);
        out.ys = [0.0, if top.is_finite() && top > 0.0 { 1.15 * top } else { 1.0 }];
        out
    }
}

/// "add two": the three K's and the named law's across the pair's chart, and the table.
#[derive(Clone, Debug)]
struct SumView {
    pair: Pair,
    curves: [Vec<(f64, f64)>; 4],
    table: SumTable,
}

impl SumView {
    fn of(pair: Pair) -> SumView {
        let (x, y) = pair.laws();
        let named = pair.named();
        let (ts, _) = pair.ranges();
        let t_at = |i: usize| ts[0] + (ts[1] - ts[0]) * i as f64 / (LENS_POINTS - 1) as f64;
        let curve = |g: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> { (0..LENS_POINTS).map(|i| (t_at(i), g(t_at(i)))).collect() };
        SumView {
            pair,
            curves: [curve(&|t| k_of(&x, t)), curve(&|t| k_of(&y, t)), curve(&|t| k_of(&x, t) + k_of(&y, t)), curve(&|t| k_of(&named, t))],
            table: SumTable::of(pair),
        }
    }
}

/// "towards the bell": the K of the standardised sum for the faint n's and the chosen
/// one, and the lean and excess of the sum against n.
#[derive(Clone, Debug)]
struct BellView {
    key: (Kind, u64, usize),
    /// Whether the law has an M round 0 and a variance (else the lens says why not).
    able: bool,
    curves: Vec<Vec<(f64, f64)>>,
    /// The standardised third and fourth cumulants of one value (γ₁ and γ₂).
    lean: Option<f64>,
    excess: Option<f64>,
    /// The sum's own lean and excess at each of `FADE_NS`, where it has a named law.
    fade: Vec<(usize, Option<f64>, Option<f64>)>,
}

/// The bell lens's t range and K range.
const BELL_T: [f64; 2] = [-3.0, 3.0];
const BELL_Y: [f64; 2] = [-0.4, 4.6];

impl BellView {
    fn of(kind: Kind, param: f64, n: usize) -> BellView {
        let law = kind.law(param);
        let (mean, sd) = (law.mean(), law.sd().filter(|s| *s > 0.0));
        let able = !kind.heavy() && mean.is_some() && sd.is_some();
        let mut curves = Vec::new();
        if let (true, Some(mu), Some(s)) = (able, mean, sd) {
            for m in BELL_NS.iter().copied().chain([n]) {
                let pts = (0..LENS_POINTS)
                    .map(|i| {
                        let t = BELL_T[0] + (BELL_T[1] - BELL_T[0]) * i as f64 / (LENS_POINTS - 1) as f64;
                        (t, k_standard_sum(&law, mu, s, m as f64, t))
                    })
                    .collect();
                curves.push(pts);
            }
        }
        let fade = FADE_NS
            .iter()
            .map(|&m| match sum_law(kind, param, m as u32) {
                Some(l) => (m, l.skewness().filter(|v| v.is_finite()), l.excess_kurtosis().filter(|v| v.is_finite())),
                None => (m, None, None),
            })
            .collect();
        BellView { key: (kind, kind.tame(param).to_bits(), n), able, curves, lean: law.skewness().filter(|v| v.is_finite()), excess: law.excess_kurtosis().filter(|v| v.is_finite()), fade }
    }
}

/// "no M": the averages of Cauchy numbers simulated, and what their cosines average to.
#[derive(Clone, Debug)]
struct NoMView {
    n: usize,
    averages: Vec<f64>,
    /// (t, the average of cos(t x̄) over the averages) at evenly spaced t.
    dots: Vec<(f64, f64)>,
    /// The largest distance of those from e^{−|t|}.
    gap: f64,
}

/// The cf lens's t range, and how many dots across it.
const CF_T: [f64; 2] = [-5.0, 5.0];
const CF_DOTS: usize = 41;

impl NoMView {
    fn of(n: usize) -> NoMView {
        let averages = cauchy_averages(n, CF_SEED);
        let dots: Vec<(f64, f64)> = (0..CF_DOTS)
            .map(|i| {
                let t = CF_T[0] + (CF_T[1] - CF_T[0]) * i as f64 / (CF_DOTS - 1) as f64;
                (t, empirical_cf(&averages, t))
            })
            .collect();
        let gap = dots.iter().map(|&(t, v)| (v - cauchy_cf(t)).abs()).fold(0.0, f64::max);
        NoMView { n, averages, dots, gap }
    }
}

/// "a tail bound": across a, the exact P(X ≥ a), the bound from M and Chebyshev's, in
/// log₁₀ (−∞ where 0), for a from the mean to far in the tail.
#[derive(Clone, Debug)]
struct BoundView {
    key: (Kind, u64),
    /// Whether M gives a bound at all (it is infinite for every t > 0 otherwise).
    able: bool,
    a_range: [f64; 2],
    /// For a law with no M, a is drawn on a logarithmic axis (its tail reaches far):
    /// the chart's x is then log₁₀ a, and `xs` its range.
    log_a: bool,
    xs: [f64; 2],
    y_range: [f64; 2],
    exact: Vec<(f64, f64)>,
    bound: Vec<(f64, f64)>,
    cheb: Vec<(f64, f64)>,
}

impl BoundView {
    fn of(kind: Kind, param: f64) -> BoundView {
        let law = kind.law(param);
        let wall = kind.wall(param);
        let mean = law.mean();
        let able = !kind.heavy();
        let log_a = kind.heavy();
        let mut lo = mean.unwrap_or_else(|| law.median());
        let mut hi = law.upper_quantile(1e-12);
        if log_a {
            lo = law.median().max(1.0);
            hi = law.upper_quantile(1e-10);
        }
        if kind == Kind::Binomial {
            hi = TRIES as f64;
        }
        if kind == Kind::Uniform {
            hi = kind.tame(param);
        }
        if !(hi.is_finite() && hi > lo) {
            hi = lo + 1.0;
        }
        let a_at = |i: usize| {
            let s = i as f64 / (LENS_POINTS - 1) as f64;
            if log_a {
                lo * (hi / lo).powf(s)
            } else {
                lo + (hi - lo) * s
            }
        };
        // where a is drawn across the chart
        let x_of = |a: f64| if log_a { a.log10() } else { a };
        let log = |v: f64| if v > 0.0 { v.log10() } else { f64::NEG_INFINITY };
        let exact: Vec<(f64, f64)> = (0..LENS_POINTS).map(|i| (x_of(a_at(i)), log(tail_at(&law, a_at(i))))).collect();
        let bound: Vec<(f64, f64)> = (0..LENS_POINTS)
            .map(|i| {
                let a = a_at(i);
                (x_of(a), if able { chernoff(&law, a, wall).map_or(f64::NAN, |(e, _)| -e / std::f64::consts::LN_10) } else { f64::NAN })
            })
            .collect();
        let var = law.variance().filter(|v| v.is_finite());
        let cheb: Vec<(f64, f64)> = (0..LENS_POINTS)
            .map(|i| {
                let a = a_at(i);
                (x_of(a), match (mean, var) {
                    (Some(m), Some(v)) if a > m => (v / ((a - m) * (a - m))).min(1.0).log10(),
                    (Some(_), Some(_)) => 0.0,
                    _ => f64::NAN,
                })
            })
            .collect();
        let floor = exact.iter().map(|p| p.1).filter(|v| v.is_finite()).fold(0.0, f64::min);
        let y_range = [(floor - 0.5).floor().max(-14.0), 0.3];
        BoundView { key: (kind, kind.tame(param).to_bits()), able, a_range: [lo, hi], log_a, xs: [x_of(lo), x_of(hi)], y_range, exact, bound, cheb }
    }
}

/// "counts": G and the thinned G across s, and the bars of the chances.
#[derive(Clone, Debug)]
struct CountsView {
    key: (Kind, u64, u64),
    g: Vec<(f64, f64)>,
    thin: Vec<(f64, f64)>,
    /// Bars from k = 0: P(X = k); the thinned count's chances worked out from the count
    /// (`thinned_chance`); the named law's.
    chances: Vec<f64>,
    kept: Vec<f64>,
    named: Vec<f64>,
}

/// The counts lens's s range and G range.
const COUNTS_S: [f64; 2] = [0.0, 1.25];
const COUNTS_G: [f64; 2] = [0.0, 2.2];

impl CountsView {
    fn of(kind: Kind, param: f64, q: f64) -> CountsView {
        let law = kind.law(param);
        let q = q.max(0.0).min(1.0);
        let s_at = |i: usize| COUNTS_S[0] + (COUNTS_S[1] - COUNTS_S[0]) * i as f64 / (LENS_POINTS - 1) as f64;
        let g = (0..LENS_POINTS).map(|i| (s_at(i), pgf(&law, s_at(i)))).collect();
        let thin = (0..LENS_POINTS).map(|i| (s_at(i), pgf(&law, 1.0 - q + q * s_at(i)))).collect();
        // (out to where what is left is below 1e-12: the bars then add up to G(s))
        let top = law.upper_quantile(1e-12).min(60.0).max(4.0) as u32;
        let named_law = thinned(&law, q);
        CountsView {
            key: (kind, kind.tame(param).to_bits(), q.to_bits()),
            g,
            thin,
            chances: (0..=top).map(|k| law.density(k as f64)).collect(),
            kept: (0..=top).map(|k| thinned_chance(&law, q, k)).collect(),
            named: (0..=top).map(|k| named_law.map_or(f64::NAN, |l| l.density(k as f64))).collect(),
        }
    }
}

// ----- curves that glide -------------------------------------------------------------------

/// A line given as points that glides to new ones when they change (each point to its
/// new place, through `Glide`'s two eases), with gaps where it has no value: a point
/// whose y is not a number is left out at once, and keeps its old height for when it
/// comes back.
#[derive(Clone, Debug, Default)]
struct Track {
    xs: Glide,
    ys: Glide,
    gaps: Vec<bool>,
}

impl Track {
    /// Glide towards `pts` (`snap`: be there at once). Heights are held within `keep`
    /// (far beyond a chart's range is as good as at its edge, and gliding there would
    /// take a long way round). Says whether anything is still on its way.
    fn follow(&mut self, pts: &[(f64, f64)], keep: [f64; 2], dt: f32, snap: bool) -> bool {
        let snap = snap || self.ys.shown.len() != pts.len();
        let (lo, hi) = (keep[0].min(keep[1]), keep[0].max(keep[1]));
        let xs: Vec<f32> = pts.iter().map(|p| if p.0.is_finite() { p.0 as f32 } else { 0.0 }).collect();
        let ys: Vec<f32> = pts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if p.1.is_finite() {
                    p.1.max(lo).min(hi) as f32
                } else {
                    let was = if snap { None } else { self.ys.shown.get(i).copied() };
                    was.unwrap_or(lo as f32)
                }
            })
            .collect();
        self.gaps = pts.iter().map(|p| !p.1.is_finite()).collect();
        if snap {
            self.xs.snap(&xs);
            self.ys.snap(&ys);
            return false;
        }
        let a = self.xs.follow(&xs, dt, false);
        let b = self.ys.follow(&ys, dt, false);
        a || b
    }

    /// The points as drawn, with NaN in the gaps.
    fn points(&self) -> Vec<(f64, f64)> {
        (0..self.ys.shown.len()).map(|i| (self.xs.get(i) as f64, if self.gaps.get(i).copied().unwrap_or(true) { f64::NAN } else { self.ys.get(i) as f64 })).collect()
    }

    /// The height drawn at x, between the two nearest points (NaN in a gap or beyond).
    fn at(&self, x: f64) -> f64 {
        let pts = self.points();
        for w in pts.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            if x >= x0.min(x1) && x <= x0.max(x1) {
                let s = if x1 != x0 { (x - x0) / (x1 - x0) } else { 0.0 };
                return y0 + (y1 - y0) * s;
            }
        }
        f64::NAN
    }
}

// ----- the scene ---------------------------------------------------------------------------

pub struct MgfScene {
    kind: Kind,
    /// Each distribution's parameter, kept while another is shown.
    params: [f64; 9],
    t: f64,
    face: Face,
    lens: Lens,
    pair: Pair,
    bell_n: usize,
    cf_n: usize,
    a: f64,
    q: f64,
    /// The tilt's sweep of t, from −1 to `sweep_to`, while it plays.
    sweep: Option<plot::Film>,
    sweep_to: f64,
    gen: Gen,
    tilt: TiltNow,
    lower: Lower,
    lower_key: (Kind, u64, u64, Face),
    sum: SumView,
    bell: Option<BellView>,
    nom: Option<NoMView>,
    bound: Option<BoundView>,
    counts: Option<CountsView>,
    look: Look,
    canvas: Option<Vec2>,
    dragging: bool,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    /// The ranges of the charts: [x0, x1, y0, y1] each (the lens's for the chart on top).
    a_range: Glide,
    b_range: Glide,
    lens_range: Glide,
    /// The handle's t and the tail's a as drawn.
    t: Glide,
    a: Glide,
    /// The mean and the variance (or E[X²]) the tangent and parabola at 0 are drawn with.
    moments: Glide,
    a_curve: Track,
    b_f: Track,
    b_g: Track,
    b_bars: [plot::Bars; 2],
    lens_tracks: [Track; 6],
    lens_bars: [plot::Bars; 3],
    labels: [Labels; 4],
    axes: [Axis; 8],
    /// The lower chart's ranges as held (see `hold_range`), and the distribution they
    /// were held for.
    b_goal: [f64; 4],
    b_for: Option<(Kind, u64)>,
    moving: bool,
}

/// A chart's range [lo, hi] held while what it must show moves inside it: an end moves
/// out (with room to spare, `grow` of the span) only when the range no longer holds
/// what is wanted, and in only when it is further out than `shrink` of the span wanted.
/// A tilt changes the wanted range in every frame as t is dragged; held, the axes change
/// their ticks now and then instead of all the time. (An end that is `fixed` follows the
/// wanted one exactly.)
fn hold_range(held: &mut [f64; 2], want: [f64; 2], grow: f64, shrink: f64, fixed: [bool; 2]) {
    let span = (want[1] - want[0]).abs().max(1e-12);
    if !(held[0].is_finite() && held[1].is_finite() && held[1] > held[0]) {
        *held = want;
        return;
    }
    let [mut lo, mut hi] = *held;
    if fixed[0] {
        lo = want[0];
    } else if want[0] < lo || want[0] > lo + shrink * span {
        lo = want[0] - if want[0] < lo { grow * span } else { 0.0 };
    }
    if fixed[1] {
        hi = want[1];
    } else if want[1] > hi || want[1] < hi - shrink * span {
        hi = want[1] + if want[1] > hi { grow * span } else { 0.0 };
    }
    *held = [lo, hi];
}

// (which chart each `Labels` is for)
const L_A: usize = 0;
const L_B: usize = 1;
const L_LENS: usize = 2;
const L_LOWER: usize = 3;

impl MgfScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> MgfScene {
        let params = Kind::ALL.map(|k| k.param().map_or(0.0, |p| p.3));
        let gen = Gen::of(Kind::Gamma, 2.0);
        let tilt = TiltNow::of(&gen, 0.0);
        let mut s = MgfScene {
            kind: Kind::Gamma,
            params,
            t: 0.0,
            face: Face::M,
            lens: Lens::Sum,
            pair: Pair::Poissons,
            bell_n: 16,
            cf_n: 100,
            a: 12.0,
            q: 0.5,
            sweep: None,
            sweep_to: 1.0,
            lower: Lower::of(&gen, &tilt, Face::M),
            lower_key: (Kind::Gamma, 0, 0, Face::M),
            gen,
            tilt,
            sum: SumView::of(Pair::Poissons),
            bell: None,
            nom: None,
            bound: None,
            counts: None,
            look: Look::default(),
            canvas: None,
            dragging: false,
        };
        s.set_up(OPENING);
        s
    }

    fn param(&self) -> f64 {
        self.kind.tame(self.params[self.kind.index()])
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(tr) = TRIALS.get(k) else { return };
        self.kind = tr.kind;
        self.params[tr.kind.index()] = tr.param;
        self.face = tr.face;
        self.lens = tr.lens;
        self.pair = tr.pair;
        self.bell_n = tr.bell_n;
        self.cf_n = tr.cf_n;
        self.q = tr.q;
        self.sweep = None;
        self.refresh();
        self.a = self.tame_a(tr.a);
        self.t = if tr.t.is_finite() { tr.t } else { self.best_t().unwrap_or(0.0) };
        if tr.sweep {
            // from −1 to the tilt that moves the mean to a (the best t for the bound)
            self.sweep_to = self.best_t().unwrap_or(1.0);
            let mut film = plot::Film::new(1.0, SWEEP_SECONDS);
            film.play();
            self.sweep = Some(film);
            self.t = -1.0;
            // the lower chart's ranges held for the whole sweep: all the tilts it passes
            let mut goal = [f64::INFINITY, f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY];
            for i in 0..=40 {
                let t = -1.0 + (self.sweep_to + 1.0) * i as f64 / 40.0;
                let tilt = TiltNow::of(&self.gen, t);
                let l = Lower::of(&self.gen, &tilt, self.face);
                goal = [goal[0].min(l.xs[0]), goal[1].max(l.xs[1]), 0.0, goal[3].max(l.ys[1])];
            }
            self.look.b_goal = goal;
            self.look.b_for = Some((self.kind, self.param().to_bits()));
        }
        self.refresh();
    }

    /// The t at which the bound on P(X ≥ a) is best (where K′(t) = a).
    fn best_t(&self) -> Option<f64> {
        chernoff(&self.gen.law, self.a, self.kind.wall(self.param())).map(|(_, t)| t)
    }

    /// The tail's a kept on its chart (and on whole numbers for a count).
    fn tame_a(&self, a: f64) -> f64 {
        let b = BoundView::of(self.kind, self.param());
        let [lo, hi] = b.a_range;
        let a = if a.is_finite() { a.max(lo).min(hi) } else { lo };
        if self.gen.law.discrete() {
            a.round().max(lo.ceil()).min(hi)
        } else {
            a
        }
    }

    /// Bring what depends on the settings up to date with them (each part only when its
    /// own settings have changed).
    fn refresh(&mut self) {
        let param = self.param();
        if self.gen.kind != self.kind || self.gen.param != param {
            self.gen = Gen::of(self.kind, param);
        }
        let [lo, hi] = self.gen.bounds(self.face);
        self.t = if self.t.is_finite() { self.t.max(lo).min(hi) } else { 0.0 };
        if self.tilt.t != self.t || self.lower_key.0 != self.kind || self.lower_key.1 != param.to_bits() {
            self.tilt = TiltNow::of(&self.gen, self.t);
        }
        let key = (self.kind, param.to_bits(), self.t.to_bits(), self.face);
        if self.lower_key != key {
            self.lower = Lower::of(&self.gen, &self.tilt, self.face);
            self.lower_key = key;
        }
        self.bell_n = self.bell_n.clamp(1, BELL_MOST);
        self.cf_n = self.cf_n.clamp(1, 100);
        self.q = if self.q.is_finite() { self.q.max(0.0).min(1.0) } else { 0.5 };
        match self.lens {
            Lens::Sum => {
                if self.sum.pair != self.pair {
                    self.sum = SumView::of(self.pair);
                }
            }
            Lens::Bell => {
                let key = (self.kind, param.to_bits(), self.bell_n);
                if self.bell.as_ref().is_none_or(|b| b.key != key) {
                    self.bell = Some(BellView::of(self.kind, param, self.bell_n));
                }
            }
            Lens::NoM => {
                if self.nom.as_ref().is_none_or(|v| v.n != self.cf_n) {
                    self.nom = Some(NoMView::of(self.cf_n));
                }
            }
            Lens::Bound => {
                let key = (self.kind, param.to_bits());
                if self.bound.as_ref().is_none_or(|b| b.key != key) {
                    self.bound = Some(BoundView::of(self.kind, param));
                    self.a = self.tame_a(self.a);
                }
            }
            Lens::Counts => {
                if self.kind.counts() {
                    let key = (self.kind, param.to_bits(), self.q.to_bits());
                    if self.counts.as_ref().is_none_or(|c| c.key != key) {
                        self.counts = Some(CountsView::of(self.kind, param, self.q));
                    }
                }
            }
        }
    }

    /// A new distribution (or parameter): t is kept where it can be.
    fn choose(&mut self, kind: Kind) {
        if kind != self.kind {
            self.kind = kind;
            self.sweep = None;
            self.refresh();
        }
    }

    /// The scene's time `dt` on: the tilt's sweep.
    fn advance(&mut self, dt: f32) {
        if let Some(film) = &mut self.sweep {
            film.advance(dt);
            let s = film.share();
            // (eased at both ends, so that the sweep starts and stops gently)
            let e = s * s * (3.0 - 2.0 * s);
            self.t = -1.0 + (self.sweep_to + 1.0) * e;
            if !film.playing {
                self.t = self.sweep_to;
                self.sweep = None;
            }
        }
    }

    fn sweeping(&self) -> bool {
        self.sweep.as_ref().is_some_and(|f| f.playing)
    }
}

// ----- the layout --------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the top chart: the window is too small for the rest.
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    head: Vec2,
    head_width: f32,
    /// Room for a line under the heading.
    sub: bool,
    /// The buttons that choose M or K.
    faces: [Rect; 2],
    /// The two charts on the left (their plots' rectangles).
    a: Rect,
    b: Rect,
    tabs: [Rect; 5],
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
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let compact = view.y - top < if two { 460.0 } else { 600.0 } || view.x < 300.0;
        let mut lay = Layout { view, narrow, compact, big, text, small, head: Vec2::new(side, top), head_width: 1.0, sub: two, faces: [none; 2], a: none, b: none, tabs: [none; 5], lens: none };
        let face_w = if narrow { 52.0 } else { 60.0 };
        let face_h = if narrow { 22.0 } else { 24.0 };
        let faces = |x1: f32| -> [Rect; 2] { [r(x1 - 2.0 * face_w - 4.0, top, x1 - face_w - 4.0, top + face_h), r(x1 - face_w, top, x1, top + face_h)] };
        if compact {
            lay.narrow = true;
            (lay.big, lay.text, lay.small) = (13.0, 11.5, 10.5);
            let x1 = view.x - side;
            lay.faces = faces(x1);
            lay.head_width = (x1 - 2.0 * face_w - 12.0 - side).max(40.0);
            lay.a = r(side + 36.0, top + 70.0, x1 - 6.0, view.y - 36.0);
            return lay;
        }
        if two {
            let split = side + (view.x - 2.0 * side) * 0.48;
            let (x0, x1) = (side, split - 14.0);
            lay.faces = faces(x1);
            lay.head_width = (x1 - 2.0 * face_w - 16.0 - side).max(60.0);
            let y = top + if narrow { 46.0 } else { 54.0 };
            let avail = view.y - 10.0 - y;
            let ha = ((avail - 2.0 * 78.0) * 0.55).max(40.0);
            lay.a = r(x0 + 40.0, y + 44.0, x1 - 10.0, y + 44.0 + ha);
            let yb = lay.a.1.y + 40.0;
            lay.b = r(x0 + 40.0, yb + 44.0, x1 - 10.0, view.y - 10.0 - 34.0);
            let (rx0, rx1) = (split + 14.0, view.x - side);
            let row = plot::even_row(5, rx0, rx1, top, if narrow { 26.0 } else { 28.0 }, if narrow { 4.0 } else { 6.0 });
            lay.tabs = std::array::from_fn(|i| row.get(i).copied().unwrap_or(none));
            lay.lens = r(rx0, top + 40.0, rx1, view.y - 10.0);
        } else {
            let (x0, x1) = (side, view.x - side);
            lay.faces = faces(x1);
            lay.head_width = (x1 - 2.0 * face_w - 12.0 - side).max(60.0);
            let y = top + 40.0;
            let avail = view.y - 6.0 - y;
            let tabs_h = 26.0;
            let lens_h = (avail * 0.47).max(200.0);
            let charts_h = avail - lens_h - tabs_h - 10.0;
            let ha = ((charts_h - 2.0 * 66.0) * 0.55).max(30.0);
            lay.a = r(x0 + 36.0, y + 36.0, x1 - 6.0, y + 36.0 + ha);
            let yb = lay.a.1.y + 30.0;
            lay.b = r(x0 + 36.0, yb + 36.0, x1 - 6.0, y + charts_h - 30.0);
            let tabs_y = y + charts_h + 2.0;
            let row = plot::even_row(5, x0, x1, tabs_y, tabs_h, 4.0);
            lay.tabs = std::array::from_fn(|i| row.get(i).copied().unwrap_or(none));
            lay.lens = r(x0, tabs_y + tabs_h + 8.0, x1, view.y - 6.0);
        }
        lay
    }
}

// ----- colours and kinds of line -------------------------------------------------------------

/// The bell: the parabola of the bell with the same mean and variance, and t²/2.
const BELL: Color = pal::BLUE;
/// The tangent at 0, whose slope is the mean.
const TANGENT: Color = pal::TEXT;
/// A law named for what X + Y (or the thinned count) is.
const NAMED: Color = pal::PURPLE;
/// Kinds of line: the left's top chart, its lower chart, the lens's two charts, marks
/// that come and go, and the labels' leaders, a kind for each chart's (`LEADERS + which`),
/// so that labels coming and going in one chart do not move another's.
const K_A: u8 = OWN;
const K_B: u8 = OWN + 1;
const K_LENS: u8 = OWN + 2;
const K_LENS2: u8 = OWN + 3;
const K_MARKS: u8 = OWN + 4;
const LEADERS: u8 = OWN + 5;
/// Kinds of dot: single marks, the lens's dots, the simulated ones.
const D_MARK: u8 = 0;
const D_LENS: u8 = 1;
const D_SIM: u8 = 2;

fn hold_batches(f: &mut Frame) {
    plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, K_A, K_B, K_LENS, K_LENS2, K_MARKS, LEADERS, LEADERS + 1, LEADERS + 2, LEADERS + 3], &[MARKS, K_MARKS], &[D_MARK, D_LENS, D_SIM]);
}

/// A share of the chart's span, for the margins of a range.
fn spread([a, b]: [f64; 2]) -> f64 {
    (b - a).abs().max(1e-9)
}

/// A number for a sentence or a label (between dollars).
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

impl Scene for MgfScene {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.look.moving || self.sweeping() || self.dragging
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("drag: the orange dot along the curve, the yellow one along the tail    click: the buttons")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"A distribution can be packed into one function of a dummy variable $t$: the moment generating function $M(t)$, the average of $e^{tX}$. Where it is finite for every $t$ near 0, its derivatives at $t = 0$ are the moments. Its logarithm $K(t)$, the cumulant generating function, has as its derivatives there the mean, the variance and the further cumulants:",
        );
        ui::equation(ui, r"M(t) = E[e^{tX}] \\ = 1 + E[X]\,t + E[X^2]\,\frac{t^2}{2} + E[X^3]\,\frac{t^3}{6} + \cdots");
        ui::equation(ui, r"K(t) = \ln M(t) \\ = \kappa_1 t + \kappa_2 \frac{t^2}{2} + \kappa_3 \frac{t^3}{6} + \cdots");
        ui::note(
            ui,
            r"For independent $X$ and $Y$, $e^{t(X + Y)} = e^{tX} e^{tY}$ and the averages multiply: $M_{X+Y} = M_X M_Y$, so $K_{X+Y} = K_X + K_Y$, and every cumulant of a sum is the sum of theirs.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The distribution");
        let mut which = self.kind.index();
        let names: Vec<&str> = Kind::ALL.iter().map(|k| k.word()).collect();
        if ui::choice(ui, &names, &mut which) {
            self.choose(Kind::ALL[which]);
        }
        if let Some((label, lo, hi, _, log)) = self.kind.param() {
            let mut v = self.param() as f32;
            let moved = if log { ui::slider_log(ui, label, &mut v, lo as f32..=hi as f32) } else { ui::slider(ui, label, &mut v, lo as f32..=hi as f32) };
            if moved {
                self.params[self.kind.index()] = v as f64;
                self.sweep = None;
            }
        }
        ui::note(ui, &self.convention());
        let [lo, hi] = self.gen.bounds(self.face);
        let mut t = self.t as f32;
        if ui::slider(ui, "$t$", &mut t, lo as f32..=hi as f32) {
            self.t = t as f64;
            self.sweep = None;
        }
        ui::note(ui, r"Or drag the orange dot along the curve. The tilt by $t$ is drawn under it.");
        let mut face = (self.face == Face::K) as usize;
        if ui::choice(ui, &[r"$M(t)$", r"$K(t) = \ln M(t)$"], &mut face) {
            self.face = if face == 1 { Face::K } else { Face::M };
        }

        ui::section(ui, "The right-hand picture");
        let mut lens = self.lens.index();
        let words: Vec<&str> = Lens::ALL.iter().map(|l| l.word(false)).collect();
        if ui::choice(ui, &words, &mut lens) {
            self.lens = Lens::ALL[lens];
        }
        match self.lens {
            Lens::Sum => {
                let mut pair = self.pair.index();
                let words: Vec<&str> = Pair::ALL.iter().map(|p| p.word()).collect();
                if ui::choice(ui, &words, &mut pair) {
                    self.pair = Pair::ALL[pair];
                }
                ui::note(ui, r"Two independent numbers $X$ and $Y$, and their sum. “two rates”: gammas of shape 2 with rates 1 and 4.");
            }
            Lens::Bell => {
                let mut n = self.bell_n;
                if ui::slider_int_log(ui, "copies added, $n$", &mut n, 1..=BELL_MOST) {
                    self.bell_n = n;
                }
                ui::note(ui, r"The sum of $n$ independent copies of the distribution on the left, less $n\mu$, divided by $\sigma\sqrt n$: mean 0 and spread 1 for every $n$.");
            }
            Lens::NoM => {
                let mut n = self.cf_n;
                if ui::slider_int_log(ui, "numbers averaged, $n$", &mut n, 1..=100) {
                    self.cf_n = n;
                }
                ui::note(ui, r"The average of $n$ independent standard Cauchy numbers, simulated 1 000 times from a seed.");
            }
            Lens::Bound => {
                if let Some(b) = &self.bound {
                    let mut a = self.a as f32;
                    let range = b.a_range[0] as f32..=b.a_range[1] as f32;
                    let moved = if b.log_a { ui::slider_log(ui, "$a$", &mut a, range) } else { ui::slider(ui, "$a$", &mut a, range) };
                    if moved {
                        self.a = self.tame_a(a as f64);
                    }
                }
                ui::note(ui, r"The tail $P(X \ge a)$ of the distribution on the left, against the best bound $M$ gives. Or drag the yellow dot.");
            }
            Lens::Counts => {
                let mut q = self.q as f32;
                if ui::slider(ui, "kept with chance $q$", &mut q, 0.0..=1.0) {
                    self.q = q as f64;
                }
                ui::note(ui, "Each one counted is kept or not, independently, with this chance: what is left is the thinned count.");
            }
        }
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, r"green: the distribution: its density (or its chances), $M$ and $K$; in “add two”, $X$"),
                (OTHER, r"orange: the tilt by $t$: $e^{tx} f(x)$ and the tilted density, its mean $K'(t)$, the dot on $t$ and the tangent there; in “add two”, $Y$; the thinned count"),
                (TANGENT, "white: the tangent at 0, whose slope is the mean"),
                (BELL, r"blue: the bell: the parabola $\mu t + \sigma^2 t^2/2$ (the $K$ of the bell with the same mean and variance), $t^2/2$, and the bell's characteristic function"),
                (ESTIMATE, r"yellow: worked out from $M$: the sum's $K$, the bound on the tail"),
                (NAMED, "purple: the member of the family that the sum, or the thinned count, is"),
                (ALARM, r"pink: where $M$ is infinite"),
                (DATA, "cyan: averages of Cauchy numbers, simulated"),
                (pal::DIM, "grey: Chebyshev's bound, from the variance alone"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, r"Moment generating function $M(t)$:", r"the average of $e^{tX}$, where it is finite. When $M$ is finite on both sides of 0, its $k$-th derivative there is the moment $E[X^k]$.");
        ui::term(ui, r"Cumulant generating function $K(t)$:", r"$\ln M(t)$. Its derivatives at 0 are the cumulants.");
        ui::term(
            ui,
            "Cumulants:",
            r"$\kappa_1$ the mean, $\kappa_2$ the variance, $\kappa_3 = E[(X - \mu)^3]$, $\kappa_4 = E[(X - \mu)^4] - 3\kappa_2^2$, and so on. Each cumulant of a sum of independent numbers is the sum of theirs.",
        );
        ui::term(ui, "Lean and excess:", r"$\kappa_3/\sigma^3$ (the skewness) and $\kappa_4/\sigma^4$ (the excess kurtosis), both 0 for a bell.");
        ui::term(ui, "Moments:", r"$E[X^k]$, about 0; the central moments are about the mean, $E[(X - \mu)^k]$.");
        ui::term(ui, "Tilt:", r"$e^{tx} f(x)/M(t)$: the density leaned towards large $x$ for $t > 0$, small for $t < 0$. Its mean is $K'(t)$, its variance $K''(t)$.");
        ui::term(ui, "Standardised sum:", r"$(S - n\mu)/(\sigma\sqrt n)$ for $S$ the sum of $n$ copies: mean 0, spread 1.");
        ui::term(ui, r"Characteristic function $\varphi(t)$:", r"$E[e^{itX}] = E[\cos tX] + i\,E[\sin tX]$. It exists for every distribution, since $|e^{itX}| = 1$.");
        ui::term(ui, "Chernoff bound:", r"$P(X \ge a) \le e^{-ta} M(t)$ for every $t \ge 0$ (the average of $e^{tX}$ is at least $e^{ta}$ times the chance that $X \ge a$), at its best over $t$.");
        ui::term(ui, "Chebyshev's inequality:", r"$P(|X - \mu| \ge c) \le \sigma^2/c^2$, for any distribution with a variance.");
        ui::term(ui, r"Probability generating function $G(s)$:", r"$E[s^X] = \sum_k P(X = k)\,s^k$ for a count, so that $M(t) = G(e^t)$.");
        ui::term(ui, "Thinning:", r"keeping each one counted with chance $q$, independently of the rest.");

        ui::section(ui, "Numbers");
        ui::readout(ui, r"where $M$ is finite", self.kind.domain(self.param()));
        let kap = self.gen.kap;
        let say = |v: Option<f64>| v.map_or("none (infinite)".to_string(), |v| format!("${}$", n3(v)));
        ui::readout(ui, r"mean $\kappa_1$", if self.kind == Kind::Cauchy { "none".to_string() } else { say(kap[0]) });
        ui::readout(ui, r"variance $\kappa_2$", say(kap[1]));
        ui::readout(ui, r"$\kappa_3$", say(kap[2]));
        ui::readout(ui, r"$\kappa_4$", say(kap[3]));
        ui::readout(ui, "$t$", format!("${}$", num(self.t, 3)));
        match self.tilt.k {
            Some(k) => {
                ui::readout(ui, "$M(t)$", format!("${}$", n3(k.exp())));
                ui::readout(ui, "$K(t)$", format!("${}$", n3(k)));
            }
            None => ui::readout(ui, "$M(t)$", r"$\infty$"),
        }
        if let Some((m, v)) = self.tilt.moments {
            ui::readout(ui, r"$K'(t)$, the tilted mean", format!("${}$", n3(m)));
            ui::readout(ui, r"$K''(t)$, the tilted variance", format!("${}$", n3(v)));
        }
        ui::see_also(
            ui,
            &[
                ("moments", "the mean, the spread, the lean and the tails, one by one"),
                ("clt", "sums piling up into the bell"),
                ("expfamily", "the family that tilting walks through"),
                ("heavytails", "the Cauchy and the Pareto, which have no $M$"),
                ("normal", r"the one distribution whose $K$ is a parabola"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        self.dragging = false;
        if !tiny {
            self.buttons(f, &lay);
        }
        self.advance(f.dt);
        self.refresh();
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        self.draw_heading(f, &lay);
        self.draw_a(f, &lay);
        if !lay.compact {
            self.draw_b(f, &lay);
            match self.lens {
                Lens::Sum => self.draw_sum(f, &lay),
                Lens::Bell => self.draw_bell(f, &lay),
                Lens::NoM => self.draw_nom(f, &lay),
                Lens::Bound => self.draw_bound(f, &lay),
                Lens::Counts => self.draw_counts(f, &lay),
            }
        }
    }
}

impl MgfScene {
    /// The panel's line on the distribution chosen: its convention and its M.
    fn convention(&self) -> String {
        match self.kind {
            Kind::Normal => r"Mean 1, spread $\sigma$: $K(t) = t + \sigma^2 t^2/2$, a parabola and nothing more.".to_string(),
            Kind::Uniform => r"Every value from 0 to $b$ alike: $M(t) = (e^{bt} - 1)/(bt)$.".to_string(),
            Kind::Exponential => r"By its rate $\lambda$, the mean being $1/\lambda$ (some books write it by its mean): $M(t) = \lambda/(\lambda - t)$ for $t < \lambda$.".to_string(),
            Kind::Gamma => r"Shape $k$, rate 1 (by its rate, as the library has it; some books use the scale, one over the rate): $M(t) = (1 - t)^{-k}$ for $t < 1$. Shape 1 is the exponential.".to_string(),
            Kind::Poisson => r"$K(t) = \lambda(e^t - 1)$: every cumulant is $\lambda$.".to_string(),
            Kind::Binomial => r"Successes in 20 independent tries of chance $p$: $K(t) = 20 \ln(1 - p + pe^t)$.".to_string(),
            Kind::LogNormal => r"$X = e^Z$ with $Z$ normal of mean 0 and spread $\sigma$. Every moment exists, $E[X^k] = e^{k^2\sigma^2/2}$, yet $M(t)$ is infinite for every $t > 0$.".to_string(),
            Kind::Pareto => r"$P(X > x) = x^{-\alpha}$ for $x \ge 1$: the moments of order $\alpha$ and above are infinite, and $M(t)$ is infinite for every $t > 0$.".to_string(),
            Kind::Cauchy => r"Density $1/(\pi(1 + x^2))$: no mean, and $M(t)$ is infinite for every $t \ne 0$.".to_string(),
        }
    }

    /// The buttons over the picture: M or K, and the lenses.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        for (k, (face, word)) in [(Face::M, "$M(t)$"), (Face::K, "$K(t)$")].into_iter().enumerate() {
            if plot::button(f, lay.faces[k], word, size, self.face == face) {
                self.face = face;
            }
        }
        if lay.compact {
            return;
        }
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], lens.word(lay.narrow), size, self.lens == lens) {
                self.lens = lens;
            }
        }
    }

    /// The lens chart's ranges, [x0, x1, y0, y1].
    fn lens_goal(&self) -> [f64; 4] {
        match self.lens {
            Lens::Sum => {
                let (t, y) = self.pair.ranges();
                [t[0], t[1], y[0], y[1]]
            }
            Lens::Bell => [BELL_T[0], BELL_T[1], BELL_Y[0], BELL_Y[1]],
            Lens::NoM => [CF_T[0], CF_T[1], -0.15, 1.1],
            Lens::Bound => self.bound.as_ref().map_or([0.0, 1.0, -1.0, 0.3], |b| [b.xs[0], b.xs[1], b.y_range[0], b.y_range[1]]),
            Lens::Counts => [COUNTS_S[0], COUNTS_S[1], COUNTS_G[0], COUNTS_G[1]],
        }
    }

    /// Bring what is drawn towards what it shows (at once in a new window).
    fn follow(&mut self, dt: f32, snap: bool) {
        let g = &self.gen;
        let fi = face_index(self.face);
        let (ts, ys) = (g.ts[fi], g.ys[fi]);
        let a_goal = [ts[0], ts[1], ys[0], ys[1]];
        let lo = &self.lower;
        let b_key = (self.kind, self.param().to_bits());
        if self.sweeping() && self.look.b_for == Some(b_key) {
            // (held as the sweep set it)
        } else if snap || self.look.b_for != Some(b_key) {
            self.look.b_goal = [lo.xs[0], lo.xs[1], lo.ys[0], lo.ys[1]];
            self.look.b_for = Some(b_key);
        } else {
            let mut xs = [self.look.b_goal[0], self.look.b_goal[1]];
            let mut ys = [self.look.b_goal[2], self.look.b_goal[3]];
            hold_range(&mut xs, lo.xs, 0.12, 0.5, [false, false]);
            hold_range(&mut ys, lo.ys, 0.15, 0.8, [true, false]);
            self.look.b_goal = [xs[0], xs[1], ys[0], ys[1]];
        }
        let b_goal = self.look.b_goal;
        let lens_goal = self.lens_goal();
        let moments = match self.face {
            Face::K => [g.kap[0].unwrap_or(0.0), g.kap[1].unwrap_or(0.0)],
            Face::M => [g.mean().unwrap_or(0.0), g.mean_square().unwrap_or(0.0)],
        };
        let curve: Vec<(f64, f64)> = (0..A_POINTS)
            .map(|i| {
                let k = g.ks[fi].get(i).copied().unwrap_or(f64::NAN);
                (g.t_at(self.face, i), if self.face == Face::K { k } else { k.exp() })
            })
            .collect();
        let keep = |r: [f64; 2]| [r[0] - 3.0 * spread(r), r[1] + 3.0 * spread(r)];
        let as_f32 = |v: [f64; 4]| v.map(|x| x as f32);
        let look = &mut self.look;
        let mut moving = false;
        if snap {
            look.a_range.snap(&as_f32(a_goal));
            look.b_range.snap(&as_f32(b_goal));
            look.lens_range.snap(&as_f32(lens_goal));
            look.t.snap(&[self.t as f32]);
            look.a.snap(&[self.a as f32]);
            look.moments.snap(&[moments[0] as f32, moments[1] as f32]);
        } else {
            moving |= look.a_range.follow(&as_f32(a_goal), dt, false);
            moving |= look.b_range.follow(&as_f32(b_goal), dt, false);
            moving |= look.lens_range.follow(&as_f32(lens_goal), dt, false);
            moving |= look.t.follow(&[self.t as f32], dt, false);
            moving |= look.a.follow(&[self.a as f32], dt, false);
            moving |= look.moments.follow(&[moments[0] as f32, moments[1] as f32], dt, false);
        }
        moving |= look.a_curve.follow(&curve, keep([ys[0], ys[1]]), dt, snap);
        let b_keep = keep([lo.ys[0], lo.ys[1]]);
        moving |= look.b_f.follow(&lo.f, b_keep, dt, snap);
        moving |= look.b_g.follow(&lo.g, b_keep, dt, snap);
        if snap {
            look.b_bars[0].snap(lo.first, &lo.f_bars);
            look.b_bars[1].snap(lo.first, &lo.g_bars);
        } else {
            moving |= look.b_bars[0].follow(lo.first, &lo.f_bars, dt);
            moving |= look.b_bars[1].follow(lo.first, &lo.g_bars, dt);
        }
        // the lens's curves
        let lens_keep = keep([lens_goal[2], lens_goal[3]]);
        let lines: Vec<Vec<(f64, f64)>> = match self.lens {
            Lens::Sum => self.sum.curves.to_vec(),
            Lens::Bell => self.bell.as_ref().map_or(Vec::new(), |b| b.curves.clone()),
            Lens::NoM => {
                let n = self.cf_n as f64;
                vec![(0..LENS_POINTS)
                    .map(|i| {
                        let t = CF_T[0] + (CF_T[1] - CF_T[0]) * i as f64 / (LENS_POINTS - 1) as f64;
                        (t, bell_cf_of_average(n, t))
                    })
                    .collect()]
            }
            Lens::Bound => self.bound.as_ref().map_or(Vec::new(), |b| vec![b.exact.clone(), b.bound.clone(), b.cheb.clone()]),
            Lens::Counts => self.counts.as_ref().filter(|_| self.kind.counts()).map_or(Vec::new(), |c| vec![c.g.clone(), c.thin.clone()]),
        };
        for (k, track) in look.lens_tracks.iter_mut().enumerate() {
            match lines.get(k) {
                Some(pts) => moving |= track.follow(pts, lens_keep, dt, snap),
                None => {
                    track.follow(&[], lens_keep, dt, true);
                }
            }
        }
        if let (Lens::Counts, Some(c)) = (self.lens, self.counts.as_ref().filter(|_| self.kind.counts())) {
            for (bars, heights) in look.lens_bars.iter_mut().zip([&c.chances, &c.kept, &c.named]) {
                if snap {
                    bars.snap(0, heights);
                } else {
                    moving |= bars.follow(0, heights, dt);
                }
            }
        }
        look.moving = moving;
    }

    /// Labels placed in a chart, keeping clear of each other; animated while one glides.
    fn place(&mut self, f: &mut Frame, which: usize, within: Rect, size: f32, labels: Vec<Label>) {
        let moving = self.look.labels[which].place(f, within, size, LEADERS + which as u8, labels);
        self.look.moving |= moving;
    }

    /// The left's heading: which distribution, and what the charts are.
    fn draw_heading(&mut self, f: &mut Frame, lay: &Layout) {
        let head = capitalise(&self.kind.name(self.param()));
        f.text_px(lay.head, head, lay.big, pal::TEXT, Align2::LEFT_TOP);
        if lay.sub {
            let sub = format!(r"$M(t) = E[e^{{tX}}]$ is finite for {}. Drag the orange dot.", self.kind.domain(self.param()));
            wrapped_px(f, Vec2::new(lay.head.x, lay.head.y + lay.big + 7.0), lay.head_width, &sub, lay.small, pal::DIM);
        }
    }
}

// ----- drawing helpers -----------------------------------------------------------------------

/// The area under a line given as points (the chart's units) down to y = 0, kept inside
/// the chart: a weighted density's area, which is M(t).
fn shade_under(f: &mut Frame, p: &Plot, pts: &[(f64, f64)], color: Color) {
    if p.tiny() {
        return;
    }
    let ((left, top), (right, bottom)) = ((p.rect.0.x, p.rect.0.y), (p.rect.1.x, p.rect.1.y));
    let floor = p.px_y(0.0).max(top).min(bottom);
    for w in pts.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
            continue;
        }
        let (a, b) = (p.px_x(x0), p.px_x(x1));
        if b < left || a > right || b <= a {
            continue;
        }
        let (a, b) = (a.max(left), b.min(right));
        let (ya, yb) = (p.px_y(y0).max(top).min(bottom), p.px_y(y1).max(top).min(bottom));
        let c = [Vec2::new(a, floor), Vec2::new(a, ya), Vec2::new(b, yb), Vec2::new(b, floor)].map(|q| f.hud_at(1, q));
        f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
    }
}

/// A shaded band up the whole chart from x = a to b (kept inside it).
fn zone(f: &mut Frame, p: &Plot, a: f64, b: f64, color: Color) {
    let (lo, hi) = (p.px_x(a.min(b)).max(p.rect.0.x), p.px_x(a.max(b)).min(p.rect.1.x));
    if hi > lo + 0.5 {
        plot::fill(f, (Vec2::new(lo, p.rect.0.y), Vec2::new(hi, p.rect.1.y)), color);
    }
}

/// Buttons side by side, ending at `right`, from the top of `y`; the one clicked.
fn toggles(f: &mut Frame, words: &[&str], right: f32, y: f32, size: f32, on: Option<usize>) -> Option<usize> {
    let widths: Vec<f32> = words.iter().map(|w| f.text_size(w, size).x + 16.0).collect();
    let mut x = right - widths.iter().sum::<f32>() - 5.0 * (words.len().saturating_sub(1)) as f32;
    let mut hit = None;
    for (k, (w, word)) in widths.iter().zip(words).enumerate() {
        if plot::button(f, (Vec2::new(x, y), Vec2::new(x + w, y + size + 10.0)), word, size, on == Some(k)) {
            hit = Some(k);
        }
        x += w + 5.0;
    }
    hit
}

/// A line of points that are not numbers, drawn unseen: what a chart draws in place of a
/// line it has no value for, so that its batch keeps its count.
fn nothing(n: usize) -> Vec<(f64, f64)> {
    vec![(f64::NAN, f64::NAN); n]
}

impl MgfScene {
    /// Where M is infinite, as stretches of t.
    fn zones(&self) -> Vec<[f64; 2]> {
        let far = 1e9;
        match self.kind {
            Kind::Exponential | Kind::Gamma => vec![[self.kind.wall(self.param()).unwrap_or(1.0), far]],
            Kind::LogNormal | Kind::Pareto => vec![[0.0, far]],
            Kind::Cauchy => vec![[-far, 0.0], [0.0, far]],
            _ => Vec::new(),
        }
    }

    /// The left's top chart: K (or M), its tangent and parabola at 0, where it is
    /// infinite, and the handle on t with the tangent there.
    fn draw_a(&mut self, f: &mut Frame, lay: &Layout) {
        let r = &self.look.a_range;
        let p = Plot::new(lay.a, [r.get(0) as f64, r.get(1) as f64], [r.get(2) as f64, r.get(3) as f64]);
        if p.tiny() {
            return;
        }
        let size = lay.small;
        let face = self.face;
        p.backing(f, 40.0, 34.0, 44.0, 10.0);
        let title = match (face, lay.narrow) {
            _ if self.kind == Kind::Cauchy => r"$K(t) = \ln M(t)$: here finite only at $t = 0$",
            (Face::K, false) => r"$K(t) = \ln M(t)$: its slope at 0 is the mean, its curvature the variance",
            (Face::K, true) => r"$K(t) = \ln M(t)$: slope at 0 the mean",
            (Face::M, false) => r"$M(t) = E[e^{tX}]$: 1 at 0, its slope there the mean, its curvature $E[X^2]$",
            (Face::M, true) => r"$M(t) = E[e^{tX}]$: slope at 0 the mean",
        };
        f.text_px(Vec2::new(p.rect.0.x - 36.0, p.rect.0.y - 26.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        let zones = self.zones();
        for z in &zones {
            zone(f, &p, z[0], z[1], ALARM.a(0.06));
        }
        let base = if face == Face::K { 0.0 } else { 1.0 };
        p.vline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), false);
        p.hline(f, MARKS, base, 1.0, pal::DIM.a(0.4), true);
        // the tangent and the parabola at 0, from the moments as drawn
        let (m, v) = (self.look.moments.get(0) as f64, self.look.moments.get(1) as f64);
        let has = (self.gen.kap[0].is_some(), self.gen.kap[1].is_some());
        let line = |g: &dyn Fn(f64) -> f64, on: bool| -> Vec<(f64, f64)> {
            if !on {
                return nothing(2);
            }
            (0..=160).map(|i| p.x[0] + (p.x[1] - p.x[0]) * i as f64 / 160.0).map(|t| (t, g(t))).collect()
        };
        p.path_even(f, K_A, line(&|t| base + m * t, has.0), 160, 1.4, TANGENT.a(0.8));
        p.path_even(f, K_A, line(&|t| base + m * t + 0.5 * v * t * t, has.0 && has.1), 200, 1.8, BELL.a(0.9));
        // the curve
        let pts = self.look.a_curve.points();
        p.path_even(f, K_A, pts, 400, 2.6, TRUTH);
        p.dots(f, D_MARK, &[(0.0, base)], 7.0, TRUTH);
        // the handle on t
        let ts = self.look.t.get(0) as f64;
        let law = self.gen.law;
        let kt = if ts == self.tilt.t { self.tilt.k } else { Some(k_of(&law, ts)).filter(|v| v.is_finite()) };
        let y_of = |k: f64| if face == Face::K { k } else { k.exp() };
        let at = kt.map(y_of);
        let y_draw = at.unwrap_or(p.y[1]).max(p.y[0]).min(p.y[1]);
        let color = if kt.is_some() { OTHER } else { ALARM };
        // the tangent at t: slope K′(t) (on M, M(t) K′(t)); and in the bound's lens, the
        // line of slope a and its largest gap above K, at t*
        let slope = self.tilt.moments.map(|mm| if face == Face::K { mm.0 } else { mm.0 * kt.map_or(0.0, f64::exp) });
        let w = 0.16 * (p.x[1] - p.x[0]);
        let tangent_t = match (kt, slope) {
            (Some(k), Some(s)) if face == Face::K => vec![(ts - w, y_of(k) - s * w), (ts + w, y_of(k) + s * w)],
            _ => nothing(2),
        };
        p.path_even(f, K_A, tangent_t, 60, 2.0, OTHER.a(0.9));
        let best = (self.lens == Lens::Bound && face == Face::K).then(|| chernoff(&law, self.look.a.get(0) as f64, self.kind.wall(self.param()))).flatten().filter(|_| !self.kind.heavy());
        let a_shown = self.look.a.get(0) as f64;
        let (bound_line, gap_line) = match best {
            Some((e, tb)) => {
                let k = k_of(&law, tb);
                (vec![(0.0, 0.0), (p.x[1], a_shown * p.x[1])], vec![(tb, k), (tb, k + e)])
            }
            None => (nothing(2), nothing(2)),
        };
        p.path_even(f, K_A, bound_line, 80, 1.4, ESTIMATE.a(0.85));
        p.path_even(f, K_A, gap_line, 30, 2.4, ESTIMATE);
        if let Some((x, _)) = p.handle(f, 1, ts, y_draw, color) {
            let [lo, hi] = self.gen.bounds(face);
            self.t = x.max(lo).min(hi);
            self.sweep = None;
            self.dragging = true;
            self.look.t.snap(&[self.t as f32]);
            self.refresh();
        }
        // the axes
        let goal_x = self.gen.ts[face_index(face)];
        let goal_y = self.gen.ys[face_index(face)];
        self.look.axes[0].x(f, &p, goal_x, "$t$", size);
        self.look.axes[1].y(f, &p, goal_y, if face == Face::K { "$K(t)$" } else { "$M(t)$" }, size);
        // the labels, the most important first
        let mut labels = Vec::new();
        // (a point a label names is kept inside the chart, or its leader would run off it)
        let at_px = |t: f64, y: f64| p.at(t, y).max(p.rect.0).min(p.rect.1);
        match (kt, at) {
            (Some(k), Some(y)) => {
                let tail = |words: &'static str| if lay.narrow { "" } else { words };
                let text = match (face, self.tilt.moments) {
                    (Face::K, Some((mm, _))) => format!(r"$K'({}) = {}${}", num(ts, 2), n3(mm), tail(": the tilted mean")),
                    (Face::K, None) => format!(r"$K({}) = {}$", num(ts, 2), n3(k)),
                    (Face::M, _) => format!(r"$M({}) = {}${}", num(ts, 2), n3(k.exp()), tail(": the area below")),
                };
                let pt = at_px(ts, y);
                labels.push(Label::new(pt + Vec2::new(-10.0, -10.0), Align2::RIGHT_BOTTOM, text, OTHER).or(pt + Vec2::new(10.0, 10.0), Align2::LEFT_TOP).leader(pt).key("handle"));
            }
            _ => {
                let pt = at_px(ts, p.y[1]);
                labels.push(Label::new(pt + Vec2::new(-10.0, 6.0), Align2::RIGHT_TOP, format!(r"$M({}) = \infty$", num(ts, 2)), ALARM).or(pt + Vec2::new(10.0, 6.0), Align2::LEFT_TOP).leader(pt).key("handle"));
            }
        }
        if let Some(z) = zones.iter().find(|z| z[1] > p.x[0] && z[0] < p.x[1]) {
            let mid = 0.5 * (z[0].max(p.x[0]) + z[1].min(p.x[1]));
            let pt = Vec2::new(p.px_x(mid), p.rect.0.y + 4.0);
            labels.push(Label::new(pt, Align2::CENTER_TOP, r"$M = \infty$", ALARM).key("zone"));
        }
        if has.0 {
            // on the left, where the line is inside the chart
            let (lo, hi) = (p.y[0] + 0.12 * (p.y[1] - p.y[0]), p.y[1] - 0.12 * (p.y[1] - p.y[0]));
            let mut tt = 0.6 * p.x[0];
            let y = base + m * tt;
            if m != 0.0 && (y < lo || y > hi) {
                tt = ((if y < lo { lo } else { hi }) - base) / m;
            }
            let pt = at_px(tt, base + m * tt);
            let text = if lay.narrow { format!("mean ${}$", n3(m)) } else { format!("slope at 0: the mean, ${}$", n3(m)) };
            labels.push(Label::new(pt + Vec2::new(4.0, 8.0), Align2::LEFT_TOP, text, TANGENT).leader(pt).key("tangent"));
        }
        if has.0 && has.1 {
            let tt = 0.5 * p.x[1];
            let y = base + m * tt + 0.5 * v * tt * tt;
            let pt = at_px(tt, y.min(p.y[1] - 0.1 * (p.y[1] - p.y[0])));
            let text = match (face, lay.narrow) {
                (Face::K, false) => format!(r"the bell's: $\mu t + \sigma^2 t^2/2$, $\sigma^2 = {}$", n3(v)),
                (Face::K, true) => format!(r"the bell's, $\sigma^2 = {}$", n3(v)),
                (Face::M, false) => format!(r"$1 + \mu t + E[X^2]\,t^2/2$, $E[X^2] = {}$", n3(v)),
                (Face::M, true) => format!(r"$E[X^2] = {}$", n3(v)),
            };
            labels.push(Label::new(pt + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, text, BELL).or(pt + Vec2::new(8.0, 6.0), Align2::LEFT_TOP).leader(pt).key("parabola"));
        }
        // (last of those with leaders: it comes and goes with the lens)
        if let Some((e, tb)) = best {
            let pt = at_px(tb, k_of(&law, tb) + 0.5 * e);
            labels.push(Label::new(pt + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, format!(r"gap $a\,t - K(t)$: ${}$ at $t^* = {}$", n3(e), num(tb, 2)), ESTIMATE).or(pt + Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER).leader(pt).key("gap"));
        }
        let tc = p.x[0] + 0.1 * (p.x[1] - p.x[0]);
        let yc = self.look.a_curve.at(tc);
        if yc.is_finite() && yc > p.y[0] && yc < p.y[1] {
            let pt = at_px(tc, yc);
            let name = if face == Face::K { "$K(t)$" } else { "$M(t)$" };
            labels.push(Label::new(pt + Vec2::new(4.0, -8.0), Align2::LEFT_BOTTOM, name, TRUTH).or(pt + Vec2::new(4.0, 8.0), Align2::LEFT_TOP).key("curve"));
        }
        self.place(f, L_A, p.rect, size, labels);
    }

    /// The left's lower chart: the density, and the weighted curve (whose area is M(t)) or
    /// the tilted density (whose mean is K′(t)).
    fn draw_b(&mut self, f: &mut Frame, lay: &Layout) {
        let r = &self.look.b_range;
        let p = Plot::new(lay.b, [r.get(0) as f64, r.get(1) as f64], [r.get(2) as f64, r.get(3) as f64]);
        if p.tiny() {
            return;
        }
        let size = lay.small;
        let law = self.gen.law;
        let tilted = self.face == Face::K && self.tilt.k.is_some();
        p.backing(f, 40.0, 34.0, 44.0, 10.0);
        let title = match (tilted, lay.narrow) {
            (true, false) => r"the density $f(x)$, and tilted by $t$: $e^{tx} f(x)/M(t)$, a density again",
            (true, true) => r"$f(x)$, and tilted: $e^{tx} f(x)/M(t)$",
            (false, false) => r"the density $f(x)$, and weighted by $e^{tx}$: the area under $e^{tx} f(x)$ is $M(t)$",
            (false, true) => r"$f(x)$, and $e^{tx} f(x)$: its area is $M(t)$",
        };
        f.text_px(Vec2::new(p.rect.0.x - 36.0, p.rect.0.y - 26.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        let discrete = law.discrete();
        if discrete {
            let first = self.look.b_bars[0].first();
            for (i, h) in self.look.b_bars[0].heights().iter().enumerate() {
                let k = (first + i as i64) as f64;
                p.bar(f, k - 0.42, k, 0.0, *h, 0.0, TRUTH.a(0.55));
            }
            let first = self.look.b_bars[1].first();
            for (i, h) in self.look.b_bars[1].heights().iter().enumerate() {
                let k = (first + i as i64) as f64;
                p.bar(f, k, k + 0.42, 0.0, *h, 0.0, OTHER.a(0.75));
            }
        }
        let (fp, gp) = if discrete { (nothing(2), nothing(2)) } else { (self.look.b_f.points(), self.look.b_g.points()) };
        // (the area of a weighted curve that grows for ever is not shaded: it is infinite)
        if !discrete && !tilted && self.tilt.k.is_some() {
            shade_under(f, &p, &gp, OTHER.a(0.10));
        }
        p.path_even(f, K_B, fp, 360, 2.2, TRUTH);
        p.path_even(f, K_B, gp, 360, 2.2, OTHER);
        // the means: the law's and the tilted law's (K′(t))
        let mean = self.gen.mean();
        let tilted_mean = self.tilt.moments.map(|m| m.0).filter(|_| tilted);
        for (x, color) in [(mean, TRUTH), (tilted_mean, OTHER)] {
            let (a, b, seen) = match x.filter(|x| *x >= p.x[0] && *x <= p.x[1]) {
                Some(x) => (Vec2::new(p.px_x(x), p.rect.0.y), Vec2::new(p.px_x(x), p.rect.1.y), 0.85),
                None => (p.rect.0, p.rect.0, 0.0),
            };
            plot::dashed_of(f, K_MARKS, a, b, 1.3, color.a(seen));
        }
        // the axes
        let held = self.look.b_goal;
        self.look.axes[2].x(f, &p, [held[0], held[1]], if discrete { "$k$" } else { "$x$" }, size);
        self.look.axes[3].y(f, &p, [held[2], held[3]], if discrete { "chance" } else { "density" }, size);
        // the labels, each at a point that moves smoothly: the curve (or the tops of the
        // bars) over the mean of what it names (over the tilted mean K′(t) for the
        // weighted curve too, which is the tilted density scaled by M(t))
        let mut labels = Vec::new();
        let height = |k: usize, x: f64| -> f64 {
            if discrete {
                let b = &self.look.b_bars[k];
                let (first, h) = (b.first(), b.heights());
                let shift = if k == 0 { -0.21 } else { 0.21 };
                let u = x - shift - first as f64;
                let i = u.floor();
                let at = |i: f64| if i >= 0.0 { h.get(i as usize).copied().unwrap_or(0.0) } else { 0.0 };
                at(i) + (at(i + 1.0) - at(i)) * (u - i)
            } else if k == 0 {
                self.look.b_f.at(x)
            } else {
                self.look.b_g.at(x)
            }
        };
        let inside = |x: f64, y: f64| x.is_finite() && y.is_finite() && x >= p.x[0] && x <= p.x[1];
        let anchor = |k: usize, x: Option<f64>| -> Option<Vec2> {
            let x = x?;
            let y = height(k, x);
            inside(x, y).then(|| p.at(x, y.min(p.y[1])))
        };
        let heavy_up = self.kind.heavy() && self.tilt.t != 0.0 && self.tilt.k.is_none();
        let narrow = lay.narrow;
        let g_text = if tilted {
            match (self.tilt.moments, narrow) {
                (Some((m, v)), false) => format!(r"tilted: mean $K'(t) = {}$, variance $K''(t) = {}$", n3(m), n3(v)),
                (Some((m, _)), true) => format!(r"tilted: mean $K'(t) = {}$", n3(m)),
                (None, _) => "tilted".to_string(),
            }
        } else if heavy_up {
            match (self.tilt.turn, narrow) {
                (Some(x), false) => format!(r"$e^{{tx}} f(x)$ turns up at $x = {}$ and grows without end: no $M(t)$", n3(x)),
                (Some(x), true) => format!(r"turns up at $x = {}$: no $M(t)$", n3(x)),
                (None, _) => r"$e^{tx} f(x)$ grows without end: no $M(t)$".to_string(),
            }
        } else {
            match self.tilt.k {
                Some(k) => format!(r"$e^{{tx}} f(x)$: area $M(t) = {}$", n3(k.exp())),
                None => r"$e^{tx} f(x)$".to_string(),
            }
        };
        let g_at = if heavy_up { self.tilt.turn.map(|x| x * 1.25) } else { self.tilt.moments.map(|m| m.0) };
        let corner = Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 6.0);
        let label = match anchor(1, g_at) {
            Some(pt) => Label::new(pt + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, g_text, OTHER).or(pt + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).leader(pt),
            None => Label::new(corner, Align2::RIGHT_TOP, g_text, OTHER).leader(corner),
        };
        labels.push(label.key("other"));
        let name = if discrete { r"$P(X = k)$" } else { r"$f(x)$" };
        let f_at = mean.or_else(|| Some(law.median()));
        let label = match anchor(0, f_at) {
            Some(pt) => Label::new(pt + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, name, TRUTH).or(pt + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM).leader(pt),
            None => Label::new(p.rect.0 + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, name, TRUTH).leader(p.rect.0 + Vec2::new(6.0, 6.0)),
        };
        labels.push(label.key("f"));
        self.place(f, L_B, p.rect, size, labels);
    }
}

// ----- the lenses ----------------------------------------------------------------------------

impl MgfScene {
    /// The lens chart's plot in `rect`, with its ranges as drawn.
    fn lens_plot(&self, rect: Rect) -> Plot {
        let r = &self.look.lens_range;
        Plot::new(rect, [r.get(0) as f64, r.get(1) as f64], [r.get(2) as f64, r.get(3) as f64])
    }

    /// A heading over the lens, and under it a line of buttons ending at its right; where
    /// its charts can start.
    fn lens_head(&self, f: &mut Frame, lay: &Layout, title: &str) -> f32 {
        let (min, max) = lay.lens;
        let h = wrapped_px(f, Vec2::new(min.x, min.y), max.x - min.x, title, lay.big, pal::TEXT);
        min.y + h + 6.0
    }

    /// Lines of text from `y` down, each wrapped to the lens's width; where they end.
    fn lens_lines(f: &mut Frame, lay: &Layout, y: f32, lines: &[(String, Color)]) -> f32 {
        let (min, max) = lay.lens;
        let mut y = y;
        for (text, color) in lines {
            y += wrapped_px(f, Vec2::new(min.x, y), max.x - min.x, text, lay.small, *color) + 3.0;
        }
        y
    }

    /// "add two": the K's of X and of Y, their sum, and the K of the law the sum has; and
    /// the table of what adds and what does not.
    fn draw_sum(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let y = self.lens_head(f, lay, r"Add two independent numbers: the $K$'s add");
        let words: Vec<&str> = Pair::ALL.iter().map(|p| p.word()).collect();
        if let Some(k) = toggles(f, &words, max.x, y, size, Some(self.pair.index())) {
            self.pair = Pair::ALL[k];
            self.refresh();
        }
        let rows = 8.0;
        let row_h = size + 6.0;
        let table_h = rows * row_h + 6.0;
        let top = y + size + 10.0 + 22.0;
        let rect = (Vec2::new(min.x + 36.0, top), Vec2::new(max.x - 8.0, max.y - table_h - 34.0));
        let p = self.lens_plot(rect);
        if !p.tiny() {
            p.backing(f, 36.0, 34.0, 20.0, 8.0);
            p.vline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), false);
            p.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), true);
            let pts = |k: usize| self.look.lens_tracks[k].points();
            p.path_even(f, K_LENS, pts(3), 300, 6.0, NAMED.a(0.55));
            p.path_even(f, K_LENS, pts(0), 300, 2.0, TRUTH);
            p.path_even(f, K_LENS, pts(1), 300, 2.0, OTHER);
            p.path_even(f, K_LENS, pts(2), 300, 2.4, ESTIMATE);
            let (t, ys) = self.pair.ranges();
            self.look.axes[4].x(f, &p, t, "$t$", size);
            self.look.axes[5].y(f, &p, ys, "$K(t)$", size);
            let names = self.pair.names();
            let mut labels = Vec::new();
            let end = |k: usize, s: f64| -> Option<(Vec2, f64)> {
                let x = p.x[0] + s * (p.x[1] - p.x[0]);
                let y = self.look.lens_tracks[k].at(x);
                (y.is_finite() && y >= p.y[0] && y <= p.y[1]).then(|| (p.at(x, y), y))
            };
            if let Some((pt, _)) = end(2, 0.86) {
                labels.push(Label::new(pt + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, r"$K_X + K_Y$", ESTIMATE).leader(pt).key("sum"));
            }
            if let Some((pt, _)) = end(3, 0.93) {
                let text = if self.pair == Pair::Rates { names[2].to_string() } else { format!("{}: the same", names[2]) };
                labels.push(Label::new(pt + Vec2::new(-8.0, 8.0), Align2::RIGHT_TOP, text, NAMED).or(pt + Vec2::new(8.0, 8.0), Align2::LEFT_TOP).leader(pt).key("named"));
            }
            if let Some((pt, _)) = end(0, 0.12) {
                labels.push(Label::new(pt + Vec2::new(4.0, -6.0), Align2::LEFT_BOTTOM, format!("$X$: {}", names[0]), TRUTH).or(pt + Vec2::new(4.0, 6.0), Align2::LEFT_TOP).leader(pt).key("x"));
            }
            if let Some((pt, _)) = end(1, 0.3) {
                labels.push(Label::new(pt + Vec2::new(4.0, 6.0), Align2::LEFT_TOP, format!("$Y$: {}", names[1]), OTHER).or(pt + Vec2::new(4.0, -6.0), Align2::LEFT_BOTTOM).leader(pt).key("y"));
            }
            self.place(f, L_LENS, p.rect, size, labels);
        }
        // the table
        let table = &self.sum.table;
        let y0 = max.y - table_h;
        hud_panel(f, Vec2::new(min.x, y0 - 4.0), Vec2::new(max.x, max.y));
        let width = max.x - min.x;
        let cols = [min.x + 8.0, min.x + width * 0.42, min.x + width * 0.56, min.x + width * 0.72, min.x + width * 0.9];
        let heads = [("", pal::DIM), ("$X$", TRUTH), ("$Y$", OTHER), ("$X + Y$", ESTIMATE), ("adds?", pal::DIM)];
        for (c, (h, color)) in cols.iter().zip(heads) {
            let align = if h.is_empty() { Align2::LEFT_TOP } else { Align2::CENTER_TOP };
            f.text_px(Vec2::new(*c, y0), h, size, color, align);
        }
        let names = [r"mean $\kappa_1$", r"variance $\kappa_2$", r"$\kappa_3 = E[(X - \mu)^3]$", r"$\kappa_4$", r"$E[X^2]$", r"$E[X^3]$", r"$E[(X - \mu)^4]$"];
        for (i, name) in names.iter().enumerate() {
            let y = y0 + (i as f32 + 1.0) * row_h;
            f.text_px(Vec2::new(cols[0], y), *name, size, pal::TEXT, Align2::LEFT_TOP);
            for (j, color) in [TRUTH, OTHER, ESTIMATE].into_iter().enumerate() {
                f.text_px(Vec2::new(cols[j + 1], y), format!("${}$", num_short(table.rows[i][j], 4)), size, color, Align2::CENTER_TOP);
            }
            let (word, color) = if table.adds(i) { ("yes", TRUTH) } else { ("no", ALARM) };
            f.text_px(Vec2::new(cols[4], y), word, size, color, Align2::CENTER_TOP);
        }
    }

    /// "towards the bell": the K of the standardised sum of n copies against t²/2, and its
    /// lean and excess against n.
    fn draw_bell(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let n = self.bell_n;
        let y = self.lens_head(f, lay, &format!(r"The standardised sum of $n = {}$: its $K$ closes in on the bell's", num_count(n)));
        let choices = [1usize, 4, 16, 64, 256, 1024];
        let words: Vec<String> = choices.iter().map(|c| format!("$n = {}$", num_count(*c))).collect();
        let words: Vec<&str> = words.iter().map(|w| w.as_str()).collect();
        if let Some(k) = toggles(f, &words, max.x, y, size, choices.iter().position(|c| *c == n)) {
            self.bell_n = choices[k];
            self.refresh();
        }
        let Some(view) = self.bell.clone() else { return };
        let top = y + size + 10.0 + 12.0;
        if !view.able {
            let why = match self.kind {
                Kind::Cauchy => r"The Cauchy has no mean and no spread: its sum cannot be standardised. The average of $n$ of them is the Cauchy again (see “no $M$”).".to_string(),
                _ => format!(r"The {} has no $M(t)$ for $t > 0$, so no $K$ to draw on both sides of 0. Choose one that has: the exponential, say.", self.kind.word()),
            };
            Self::lens_lines(f, lay, top, &[(why, pal::TEXT)]);
            for k in 0..2 {
                let p = Plot::new((Vec2::ZERO, Vec2::ONE), [0.0, 1.0], [0.0, 1.0]);
                p.path_even(f, if k == 0 { K_LENS } else { K_LENS2 }, nothing(2), 2, 1.0, Color::CLEAR);
            }
            return;
        }
        let split = top + (max.y - top) * 0.56;
        let rect = (Vec2::new(min.x + 36.0, top + 6.0), Vec2::new(max.x - 8.0, split - 34.0));
        let p = self.lens_plot(rect);
        if !p.tiny() {
            p.backing(f, 36.0, 34.0, 12.0, 8.0);
            p.vline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), false);
            p.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), true);
            // where the chosen sum's M is infinite: the source's wall moved out to σ√n times it
            let wall = self.kind.wall(self.param()).zip(self.gen.law.sd()).map(|(w, s)| w * s * (n as f64).sqrt());
            if let Some(w) = wall {
                zone(f, &p, w, p.x[1] + 1.0, ALARM.a(0.08));
            }
            p.path_even(f, K_LENS, (0..=160).map(|i| p.x[0] + (p.x[1] - p.x[0]) * i as f64 / 160.0).map(|t| (t, 0.5 * t * t)), 240, 2.0, BELL);
            for k in 0..BELL_NS.len() {
                let alpha = 0.22 + 0.12 * k as f32;
                p.path_even(f, K_LENS, self.look.lens_tracks[k].points(), 300, 1.3, TRUTH.a(alpha));
            }
            p.path_even(f, K_LENS, self.look.lens_tracks[BELL_NS.len()].points(), 300, 2.6, TRUTH);
            self.look.axes[4].x(f, &p, BELL_T, "$t$", size);
            self.look.axes[5].y(f, &p, BELL_Y, "", size);
            let mut labels = Vec::new();
            let x = 2.4;
            let pt = p.at(x, 0.5 * x * x);
            labels.push(Label::new(pt + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, r"the bell's: $t^2/2$", BELL).leader(pt).key("bell"));
            let x = -2.2;
            let y = self.look.lens_tracks[BELL_NS.len()].at(x);
            if y.is_finite() && y > p.y[0] && y < p.y[1] {
                let pt = p.at(x, y);
                labels.push(Label::new(pt + Vec2::new(6.0, 8.0), Align2::LEFT_TOP, format!("$n = {}$", num_count(n)), TRUTH).leader(pt).key("n"));
            }
            let y1 = self.look.lens_tracks[0].at(x);
            if y1.is_finite() && y1 > p.y[0] && y1 < p.y[1] && n != 1 {
                let pt = p.at(x, y1);
                labels.push(Label::new(pt + Vec2::new(6.0, 8.0), Align2::LEFT_TOP, "$n = 1$", TRUTH.a(0.6)).leader(pt).key("one"));
            }
            if let Some(w) = wall.filter(|w| *w < p.x[1]) {
                let pt = Vec2::new(p.px_x(0.5 * (w + p.x[1])), p.rect.0.y + 4.0);
                labels.push(Label::new(pt, Align2::CENTER_TOP, r"$M = \infty$", ALARM).key("wall"));
            }
            self.place(f, L_LENS, p.rect, size, labels);
        }
        // the lean and the excess against n, on logarithmic axes
        let rect = (Vec2::new(min.x + 36.0, split + 42.0), Vec2::new(max.x - 8.0, max.y - 34.0));
        let xr = [-0.1, 3.1];
        let lean = view.lean.map(f64::abs).filter(|v| *v > 1e-12);
        let excess = view.excess.map(f64::abs).filter(|v| *v > 1e-12);
        let highest = lean.unwrap_or(0.0).max(excess.unwrap_or(0.0)).max(1e-6);
        let lowest = [lean.map(|l| l / (1024f64).sqrt()), excess.map(|e| e / 1024.0)].into_iter().flatten().fold(highest, f64::min);
        let yr = [(lowest.log10() - 0.3).floor(), (highest.log10() + 0.3).ceil()];
        let p = Plot::new(rect, xr, yr);
        if !p.tiny() {
            p.backing(f, 36.0, 34.0, 26.0, 8.0);
            f.text_px(Vec2::new(p.rect.0.x - 32.0, p.rect.0.y - 24.0), r"the sum's lean $|\kappa_3|/\sigma^3$ and excess $|\kappa_4|/\sigma^4$ against $n$", lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            let line = |c: Option<f64>, power: f64| -> Vec<(f64, f64)> {
                match c {
                    Some(c) => vec![(xr[0], c.log10() - power * xr[0]), (xr[1], c.log10() - power * xr[1])],
                    None => nothing(2),
                }
            };
            p.path_even(f, K_LENS2, line(lean, 0.5), 80, 1.2, TRUTH.a(0.6));
            p.path_even(f, K_LENS2, line(excess, 1.0), 80, 1.2, OTHER.a(0.6));
            let dots = |which: usize| -> Vec<(f64, f64)> {
                view.fade
                    .iter()
                    .map(|&(m, l, e)| {
                        let v = if which == 0 { l } else { e };
                        let v = v.map(f64::abs).filter(|v| *v > 1e-12);
                        ((m as f64).log10(), v.map_or(f64::NAN, f64::log10))
                    })
                    .collect()
            };
            p.dots(f, D_LENS, &dots(0), 6.0, TRUTH);
            p.dots(f, D_LENS, &dots(1), 6.0, OTHER);
            p.vline(f, K_MARKS, (n as f64).log10(), 1.2, pal::DIM.a(0.7), true);
            self.look.axes[6].log_x(f, &p, xr, "$n$", size);
            self.look.axes[7].log_y(f, &p, yr, "", size);
            let mut labels = Vec::new();
            let at = |c: f64, power: f64, x: f64| p.at(x, c.log10() - power * x);
            if let Some(c) = lean {
                let pt = at(c, 0.5, 2.3);
                labels.push(Label::new(pt + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, format!(r"lean ${}/\sqrt n$", n3(view.lean.unwrap_or(c))), TRUTH).or(pt + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).leader(pt).key("lean"));
            } else {
                let pt = Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0);
                labels.push(Label::new(pt, Align2::RIGHT_TOP, "lean 0 for every $n$: symmetric", TRUTH).key("lean"));
            }
            if let Some(c) = excess {
                let pt = at(c, 1.0, 1.0);
                labels.push(Label::new(pt + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, format!(r"excess ${}/n$", n3(view.excess.unwrap_or(c))), OTHER).or(pt + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).leader(pt).key("excess"));
            }
            self.place(f, L_LOWER, p.rect, size, labels);
        }
    }

    /// "no M": where there is no M there is the characteristic function. The Cauchy's,
    /// against the bell's, and the averages of n of each.
    fn draw_nom(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let n = self.cf_n;
        let y = self.lens_head(f, lay, r"No $M$, but always $\varphi(t) = E[e^{itX}]$: the Cauchy, averaged");
        let choices = [1usize, 10, 100];
        let words: Vec<String> = choices.iter().map(|c| format!("$n = {c}$")).collect();
        let words: Vec<&str> = words.iter().map(|w| w.as_str()).collect();
        if let Some(k) = toggles(f, &words, max.x, y, size, choices.iter().position(|c| *c == n)) {
            self.cf_n = choices[k];
            self.refresh();
        }
        let Some(view) = self.nom.clone() else { return };
        let lines = vec![
            (r"The Cauchy's $M(t)$ is infinite for every $t \ne 0$. But $|e^{itX}| = 1$, so $\varphi$ exists for every distribution: here it is real, the Cauchy being symmetric.".to_string(), pal::DIM),
            (r"The Cauchy's is $e^{-|t|}$, with a corner at 0: no slope there, and so no mean. That of an average of $n$ is $\varphi(t/n)^n = e^{-|t|}$ again: averaging Cauchy numbers changes nothing.".to_string(), pal::DIM),
            (format!(r"These {} averages of $n = {}$: the average of $\cos(t \bar x)$ within ${}$ of $e^{{-|t|}}$ across the chart.", num_count(view.averages.len()), num_count(view.n), num_sig(view.gap, 2)), DATA),
        ];
        let text_h: f32 = lines.iter().map(|(t, _)| wrapped_px_height(f, max.x - min.x, t, size) + 3.0).sum();
        let top = y + size + 10.0 + 12.0;
        let rect = (Vec2::new(min.x + 36.0, top + 6.0), Vec2::new(max.x - 8.0, max.y - text_h - 44.0));
        let p = self.lens_plot(rect);
        if !p.tiny() {
            p.backing(f, 36.0, 34.0, 12.0, 8.0);
            p.hline(f, MARKS, 0.0, 1.0, pal::DIM.a(0.4), true);
            let grid = |g: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> { (0..=240).map(|i| CF_T[0] + (CF_T[1] - CF_T[0]) * i as f64 / 240.0).map(|t| (t, g(t))).collect() };
            p.path_even(f, K_LENS, grid(&|t| bell_cf_of_average(1.0, t)), 300, 1.3, BELL.a(0.45));
            p.path_even(f, K_LENS, self.look.lens_tracks[0].points(), 300, 2.2, BELL);
            p.path_even(f, K_LENS, grid(&cauchy_cf), 300, 2.4, TRUTH);
            p.dots(f, D_SIM, &view.dots, 5.0, DATA);
            self.look.axes[4].x(f, &p, CF_T, "$t$", size);
            self.look.axes[5].y(f, &p, [-0.15, 1.1], r"$\varphi(t)$", size);
            let mut labels = Vec::new();
            let pt = p.at(2.2, cauchy_cf(2.2));
            labels.push(Label::new(pt + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, r"Cauchy: $e^{-|t|}$, for every $n$", TRUTH).leader(pt).key("cauchy"));
            let x = -(n as f64).sqrt().min(4.0);
            let pt = p.at(x, bell_cf_of_average(n as f64, x));
            labels.push(Label::new(pt + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, format!(r"bell, averaged: $e^{{-t^2/(2n)}}$, $n = {}$", num_count(n)), BELL).or(pt + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).leader(pt).key("bell"));
            self.place(f, L_LENS, p.rect, size, labels);
        }
        Self::lens_lines(f, lay, max.y - text_h, &lines);
    }

    /// "a tail bound": P(X ≥ a), the bound from M at its best t, and Chebyshev's, on a
    /// logarithmic axis, with a handle on a.
    fn draw_bound(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let y = self.lens_head(f, lay, r"$P(X \ge a) \le e^{-ta} M(t)$ for every $t \ge 0$: the best $t$");
        let Some(view) = self.bound.clone() else { return };
        let law = self.gen.law;
        let a = self.a;
        let exact = tail_at(&law, a);
        let best = chernoff(&law, a, self.kind.wall(self.param())).filter(|_| view.able);
        let mut lines = Vec::new();
        match best {
            Some((e, tb)) => {
                let bound = (-e).exp();
                lines.push((format!(r"At $a = {}$: $P(X \ge a) = {}$; the bound $e^{{-(at - K(t))}} = {}$ at the best $t^* = {}$, {} times as large.", num_short(a, 3), n3(exact), n3(bound), num(tb, 3), num_sig(bound / exact, 2)), ESTIMATE));
                lines.push((r"The best $t$ has $K'(t^*) = a$: tilted by it, the distribution's mean is $a$.".to_string(), pal::DIM));
            }
            None => {
                lines.push((format!(r"At $a = {}$: $P(X \ge a) = {}$. $M(t)$ is infinite for every $t > 0$, so it gives no bound: the tail falls more slowly than any $e^{{-ta}}$.", num_short(a, 3), n3(exact)), pal::TEXT));
            }
        }
        let text_h: f32 = lines.iter().map(|(t, _)| wrapped_px_height(f, max.x - min.x, t, size) + 3.0).sum();
        let rect = (Vec2::new(min.x + 40.0, y + 20.0), Vec2::new(max.x - 8.0, max.y - text_h - 44.0));
        let p = self.lens_plot(rect);
        if !p.tiny() {
            p.backing(f, 40.0, 34.0, 12.0, 8.0);
            p.path_even(f, K_LENS, self.look.lens_tracks[2].points(), 300, 1.6, pal::DIM);
            p.path_even(f, K_LENS, self.look.lens_tracks[1].points(), 300, 2.4, ESTIMATE);
            p.path_even(f, K_LENS, self.look.lens_tracks[0].points(), 400, 2.4, TRUTH);
            let to_x = |a: f64| if view.log_a { a.max(1e-300).log10() } else { a };
            let x_shown = to_x(self.look.a.get(0) as f64);
            p.vline(f, K_MARKS, x_shown, 1.2, ESTIMATE.a(0.6), true);
            let on = self.look.lens_tracks[1].at(x_shown);
            let on = if on.is_finite() { on } else { self.look.lens_tracks[0].at(x_shown) };
            let y_handle = if on.is_finite() { on.max(p.y[0]).min(p.y[1]) } else { p.y[0] };
            if let Some((x, _)) = p.handle(f, 2, x_shown, y_handle, ESTIMATE) {
                self.a = self.tame_a(if view.log_a { 10f64.powf(x) } else { x });
                self.dragging = true;
                self.look.a.snap(&[self.a as f32]);
            }
            if view.log_a {
                self.look.axes[4].log_x(f, &p, view.xs, "$a$", size);
            } else {
                self.look.axes[4].x(f, &p, view.xs, "$a$", size);
            }
            self.look.axes[5].log_y(f, &p, view.y_range, "", size);
            let mut labels = Vec::new();
            let near = |k: usize, s: f64| -> Option<Vec2> {
                let x = p.x[0] + s * (p.x[1] - p.x[0]);
                let y = self.look.lens_tracks[k].at(x);
                (y.is_finite() && y >= p.y[0] && y <= p.y[1]).then(|| p.at(x, y))
            };
            if let Some(pt) = near(0, 0.55) {
                labels.push(Label::new(pt + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, r"$P(X \ge a)$", TRUTH).leader(pt).key("exact"));
            }
            if let Some(pt) = near(1, 0.45) {
                labels.push(Label::new(pt + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, r"the bound from $M$", ESTIMATE).leader(pt).key("bound"));
            }
            if let Some(pt) = near(2, 0.7) {
                labels.push(Label::new(pt + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, r"Chebyshev: $\sigma^2/(a - \mu)^2$", pal::DIM).leader(pt).key("cheb"));
            }
            self.place(f, L_LENS, p.rect, size, labels);
        }
        Self::lens_lines(f, lay, max.y - text_h, &lines);
    }

    /// "counts": G(s) = E[s^X], whose coefficients are the chances, and the thinned count's
    /// G(1 − q + qs); the bars of both.
    fn draw_counts(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let y = self.lens_head(f, lay, r"For a count, $s = e^t$: $G(s) = E[s^X] = \sum_k P(X = k)\,s^k$");
        let counts = self.counts.clone().filter(|_| self.kind.counts());
        let Some(view) = counts else {
            let y = Self::lens_lines(f, lay, y + 6.0, &[(r"This is for counts: choose the Poisson or the binomial.".to_string(), pal::TEXT)]);
            if let Some(k) = toggles(f, &["Poisson", "binomial"], min.x + 200.0, y + 6.0, size, None) {
                self.choose(if k == 0 { Kind::Poisson } else { Kind::Binomial });
            }
            for k in [K_LENS, K_LENS2] {
                let p = Plot::new((Vec2::ZERO, Vec2::ONE), [0.0, 1.0], [0.0, 1.0]);
                p.path_even(f, k, nothing(2), 2, 1.0, Color::CLEAR);
            }
            return;
        };
        let qs = [0.25, 0.5, 0.75, 1.0];
        let words = [r"$q = 0.25$", r"$q = 0.5$", r"$q = 0.75$", r"$q = 1$"];
        if let Some(k) = toggles(f, &words, max.x, y, size, qs.iter().position(|q| *q == self.q)) {
            self.q = qs[k];
            self.refresh();
        }
        let law = self.gen.law;
        let s = self.look.t.get(0).exp() as f64;
        let g_s = pgf(&law, s);
        let named = thinned(&law, self.q);
        let named_word = match named {
            Some(AnyLaw::Dist(Dist::Binomial { n, p })) => format!(r"the binomial of {n} tries with $p = {}$", num_short(p, 3)),
            Some(AnyLaw::Dist(Dist::Poisson { mean })) => format!(r"the Poisson of mean ${}$", num_short(mean, 3)),
            _ => String::new(),
        };
        let lines = vec![
            (format!(r"Its value at 0 is $P(X = 0) = {}$, its slope at 1 the mean, ${}$. At $s = e^t = {}$ the bright parts of the green bars, $P(X = k)\,s^k$, add up to $G(s) = M(t) = {}$.", n3(law.density(0.0)), n3(law.mean().unwrap_or(f64::NAN)), num(s, 2), n3(g_s)), pal::DIM),
            (format!(r"Each kept with chance $q = {}$: $G(1 - q + qs)$ (orange) is the generating function of {} (purple dots).", num_short(self.q, 2), named_word), OTHER),
        ];
        let text_h: f32 = lines.iter().map(|(t, _)| wrapped_px_height(f, max.x - min.x, t, size) + 3.0).sum();
        let top = y + size + 10.0 + 8.0;
        let bottom = max.y - text_h - 6.0;
        let split = top + (bottom - top) * 0.5;
        let rect = (Vec2::new(min.x + 36.0, top + 6.0), Vec2::new(max.x - 8.0, split - 30.0));
        let p = self.lens_plot(rect);
        if !p.tiny() {
            p.backing(f, 36.0, 30.0, 12.0, 8.0);
            p.hline(f, MARKS, 1.0, 1.0, pal::DIM.a(0.4), true);
            p.vline(f, MARKS, 1.0, 1.0, pal::DIM.a(0.4), true);
            let mean = law.mean().unwrap_or(0.0);
            p.path_even(f, K_LENS, [(p.x[0], 1.0 + mean * (p.x[0] - 1.0)), (p.x[1], 1.0 + mean * (p.x[1] - 1.0))], 60, 1.3, TANGENT.a(0.7));
            p.path_even(f, K_LENS, self.look.lens_tracks[1].points(), 300, 2.2, OTHER);
            p.path_even(f, K_LENS, self.look.lens_tracks[0].points(), 300, 2.4, TRUTH);
            p.dots(f, D_LENS, &[(0.0, law.density(0.0)), (s, g_s)], 7.0, TRUTH);
            self.look.axes[4].x(f, &p, COUNTS_S, "$s$", size);
            self.look.axes[5].y(f, &p, COUNTS_G, "", size);
            let mut labels = Vec::new();
            if g_s.is_finite() && s <= p.x[1] {
                let pt = p.at(s, g_s.min(p.y[1]));
                labels.push(Label::new(pt + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, format!(r"$G({}) = {}$", num(s, 2), n3(g_s)), TRUTH).leader(pt).key("gs"));
            }
            // (on the tangent where it is inside the chart)
            let x = if mean > 0.0 { (1.0 + (0.9 * p.y[1] - 1.0) / mean).min(1.12) } else { 1.12 };
            let pt = p.at(x, 1.0 + mean * (x - 1.0)).max(p.rect.0).min(p.rect.1);
            labels.push(Label::new(pt + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, format!("slope at 1: the mean, ${}$", n3(mean)), TANGENT).leader(pt).key("slope"));
            self.place(f, L_LENS, p.rect, size, labels);
        }
        // the bars
        let kmax = view.chances.len().saturating_sub(1);
        let rect = (Vec2::new(min.x + 36.0, split + 14.0), Vec2::new(max.x - 8.0, bottom - 30.0));
        let top_bar = view.chances.iter().chain(&view.kept).copied().filter(|v| v.is_finite()).fold(0.0, f64::max).max(1e-3);
        let p = Plot::new(rect, [-0.5, kmax as f64 + 0.5], [0.0, 1.15 * top_bar]);
        if !p.tiny() {
            p.backing(f, 36.0, 30.0, 4.0, 8.0);
            let bars = |k: usize| self.look.lens_bars[k].heights();
            for (k, h) in bars(0).iter().enumerate() {
                let x = k as f64;
                p.bar(f, x - 0.42, x, 0.0, *h, 0.0, TRUTH.a(0.22));
                p.bar(f, x - 0.42, x, 0.0, *h * s.powi(k as i32), 0.0, TRUTH.a(0.85));
            }
            for (k, h) in bars(1).iter().enumerate() {
                let x = k as f64;
                p.bar(f, x, x + 0.42, 0.0, *h, 0.0, OTHER.a(0.8));
            }
            let named_dots: Vec<(f64, f64)> = bars(2).iter().enumerate().map(|(k, h)| (k as f64 + 0.21, *h)).collect();
            p.dots(f, D_LENS, &named_dots, 5.0, NAMED);
            p.x_axis(f, "$k$", size);
            p.y_axis(f, "", size);
        }
        Self::lens_lines(f, lay, max.y - text_h, &lines);
    }
}

/// A sentence's first letter in capitals.
fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(first) => first.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::stats as st;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The scene as an experiment sets it up (a sweep played to its end).
    fn scene(k: usize) -> MgfScene {
        let mut s = MgfScene::create();
        s.set_up(k);
        while s.sweeping() {
            s.advance(0.05);
            s.refresh();
        }
        s.refresh();
        s
    }

    /// The trial whose button says this.
    fn trial(button: &str) -> usize {
        TRIALS.iter().position(|t| t.button == button).expect(button)
    }

    /// ln E[e^{tX}] worked out directly: a sum over a count, an integral against the
    /// density otherwise (the library's quadrature, independent of its closed forms).
    fn k_direct(law: &AnyLaw, t: f64) -> f64 {
        laws::cgf_by_quadrature(law, t)
    }

    #[test]
    fn k_is_the_log_of_the_average_of_e_to_the_tx() {
        for kind in Kind::ALL.into_iter().filter(|k| !k.heavy()) {
            let p = kind.param().map_or(0.0, |p| p.3);
            let law = kind.law(p);
            let g = Gen::of(kind, p);
            let [lo, hi] = g.bounds(Face::K);
            for s in [0.05, 0.3, 0.6, 0.9] {
                let t = lo + (hi - lo) * s;
                let (a, b) = (k_of(&law, t), k_direct(&law, t));
                assert!(close(a, b, 1e-8 * (1.0 + b.abs())), "{kind:?} at {t}: {a} against {b}");
            }
        }
        // where M is infinite the library says so: beyond the walls, and for t > 0 for the
        // three with heavy tails (and t < 0 too for the Cauchy)
        assert!(Kind::Gamma.law(2.0).cgf(1.0).is_none() && Kind::Gamma.law(2.0).cgf(0.999).is_some());
        assert!(Kind::Exponential.law(1.5).cgf(1.5).is_none() && Kind::Exponential.law(1.5).cgf(1.49).is_some());
        for kind in [Kind::LogNormal, Kind::Pareto, Kind::Cauchy] {
            let law = kind.law(kind.param().map_or(0.0, |p| p.3));
            assert!(law.cgf(1e-6).is_none() && !k_of(&law, 1e-6).is_finite(), "{kind:?}");
            assert_eq!(law.cgf(-0.5).is_some(), kind != Kind::Cauchy, "{kind:?}");
        }
    }

    #[test]
    fn the_fast_log_normal_k_is_the_librarys() {
        for sigma in [0.2, 0.6, 1.0, 1.5] {
            let law: AnyLaw = Dist::LogNormal { mu: 0.0, sigma }.into();
            for t in [-1e-4, -0.01, -0.3, -1.0, -5.0] {
                let (k, m, v) = lognormal_tilt(0.0, sigma, t).unwrap();
                let lib = law.cgf(t).unwrap();
                assert!(close(k, lib, 1e-9 * (1.0 + lib.abs())), "σ = {sigma}, t = {t}: {k} against {lib}");
                // the tilted mean and variance, against the tilted law by quadrature
                let tl = laws::Tilted::new(&law, t).unwrap();
                let (tm, tv) = (tl.mean().unwrap(), tl.variance().unwrap());
                assert!(close(m, tm, 1e-7 * tm) && close(v, tv, 1e-6 * tv), "σ = {sigma}, t = {t}: {m} {v} against {tm} {tv}");
            }
        }
    }

    #[test]
    fn the_slope_and_curvature_of_k_at_0_are_the_mean_and_variance() {
        // K's derivatives at 0 by differences against the library's cumulants, and M's
        // against the moments
        for kind in Kind::ALL.into_iter().filter(|k| !k.heavy()) {
            let p = kind.param().map_or(0.0, |p| p.3);
            let law = kind.law(p);
            let k = kappas(&law);
            let h = 1e-3 / law.sd().unwrap();
            let kk = |t: f64| k_of(&law, t);
            let d1 = (8.0 * (kk(h) - kk(-h)) - (kk(2.0 * h) - kk(-2.0 * h))) / (12.0 * h);
            let d2 = (-kk(2.0 * h) + 16.0 * kk(h) - 30.0 * kk(0.0) + 16.0 * kk(-h) - kk(-2.0 * h)) / (12.0 * h * h);
            assert!(close(d1, k[0].unwrap(), 1e-7 * (1.0 + d1.abs())), "{kind:?}: {d1}");
            assert!(close(d2, k[1].unwrap(), 1e-5 * (1.0 + d2.abs())), "{kind:?}: {d2}");
            // and tilt_moments at 0 and near it
            let (m, v) = tilt_moments(&law, 0.0).unwrap();
            assert!(close(m, k[0].unwrap(), 1e-12 * (1.0 + m.abs())) && close(v, k[1].unwrap(), 1e-12 * (1.0 + v)));
            // the raw moments from the cumulants, against quadrature
            let raw = raw_from_cumulants(k.map(|v| v.unwrap()));
            for j in 1..=4u32 {
                let q = laws::moment_by_quadrature(&law, j, 0.0);
                assert!(close(raw[j as usize - 1], q, 1e-8 * (1.0 + q.abs())), "{kind:?} E[X^{j}]: {} against {q}", raw[j as usize - 1]);
            }
            assert_eq!(cumulants_from_raw(raw).map(|v| (v * 1e6).round()), k.map(|v| (v.unwrap() * 1e6).round()), "{kind:?}");
        }
    }

    #[test]
    fn slope_and_curvature_says_what_m_does() {
        let s = scene(trial("slope and curvature"));
        assert_eq!((s.kind, s.face, s.t, s.lens), (Kind::Gamma, Face::M, 0.4, Lens::Sum));
        let law = s.gen.law;
        assert_eq!(s.gen.kap[0], Some(2.0));
        assert!(close(s.gen.kap[1].unwrap(), 2.0, 1e-12) && close(s.gen.mean_square().unwrap(), 6.0, 1e-12));
        // M's derivatives at 0: 1, 2, 6 and the third 24
        let m = |t: f64| k_of(&law, t).exp();
        let h = 1e-3;
        assert!(close(m(0.0), 1.0, 1e-15));
        assert!(close((m(h) - m(-h)) / (2.0 * h), 2.0, 1e-5));
        assert!(close((m(h) - 2.0 * m(0.0) + m(-h)) / (h * h), 6.0, 1e-4));
        assert!(close((m(2.0 * h) - 2.0 * m(h) + 2.0 * m(-h) - m(-2.0 * h)) / (2.0 * h * h * h), 24.0, 1e-3));
        assert!(close(laws::moment_by_quadrature(&law, 3, 0.0), 24.0, 1e-9));
        // M(0.4) = 2.78: the area under the weighted curve, by quadrature
        let area = laws::integrate(|x| (0.4 * x + law.ln_density(x)).exp(), 0.0, f64::INFINITY);
        assert!(close(area, 1.0 / 0.36, 1e-9) && close(s.tilt.k.unwrap().exp(), area, 1e-9), "{area}");
        assert_eq!(n3(area), "2.78");
        // the wall: M infinite from t = 1
        assert_eq!(s.kind.wall(s.param()), Some(1.0));
        assert!(s.zones() == vec![[1.0, 1e9]]);
    }

    #[test]
    fn add_two_shows_cumulants_adding_and_moments_not() {
        let s = scene(trial("add two: the curves add"));
        assert_eq!((s.lens, s.pair), (Lens::Sum, Pair::Poissons));
        let t = &s.sum.table;
        let row = |i: usize| t.rows[i].map(|v| (v * 1e9).round() / 1e9);
        for i in 0..4 {
            assert_eq!(row(i), [2.0, 3.0, 5.0], "cumulant {}", i + 1);
            assert!(t.adds(i));
        }
        assert_eq!(row(4), [6.0, 12.0, 30.0]);
        assert_eq!(row(5), [22.0, 57.0, 205.0]);
        assert_eq!(row(6), [14.0, 30.0, 80.0]);
        assert!(!t.adds(4) && !t.adds(5) && !t.adds(6));
        // the sum's column against the Poisson of mean 5 itself, by quadrature
        let five = Pair::Poissons.named();
        assert!(close(laws::moment_by_quadrature(&five, 3, 0.0), 205.0, 1e-9));
        assert!(close(laws::moment_by_quadrature(&five, 4, 5.0), 80.0, 1e-9));
        for pair in Pair::ALL {
            let t = SumTable::of(pair);
            assert!((0..4).all(|i| t.adds(i)), "{pair:?}: cumulants add");
            assert!(!t.adds(4) && !t.adds(5) && !t.adds(6), "{pair:?}: moments do not");
            // K_X + K_Y against the named law's K: the same for three pairs, not for two rates
            let v = SumView::of(pair);
            let gap = v.curves[2].iter().zip(&v.curves[3]).map(|(a, b)| (a.1 - b.1).abs()).filter(|g| g.is_finite()).fold(0.0, f64::max);
            if pair == Pair::Rates {
                assert!(gap > 0.3, "{pair:?}: {gap}");
            } else {
                assert!(gap < 1e-9, "{pair:?}: {gap}");
            }
            // and the sum's mean and variance are the named law's
            let named = pair.named();
            assert!(close(t.rows[0][2], named.mean().unwrap(), 1e-9) && close(t.rows[1][2], named.variance().unwrap(), 1e-9), "{pair:?}");
        }
    }

    #[test]
    fn the_lean_fades_like_one_over_root_n() {
        let s = scene(trial(r"the lean fades like $1/\sqrt n$"));
        assert_eq!((s.kind, s.lens, s.bell_n), (Kind::Exponential, Lens::Bell, 16));
        let law = s.gen.law;
        // the gap at t = 1 between the standardised sum's K and t²/2
        let gap = |n: f64| k_standard_sum(&law, 1.0, 1.0, n, 1.0) - 0.5;
        let gaps = [4.0, 16.0, 64.0, 256.0].map(gap);
        let said = gaps.map(|g| num_sig(g, 2));
        assert_eq!(said, ["0.27", "0.10", "0.046", "0.022"]);
        // in the end halving at each fourfold n
        let ratios = [gaps[0] / gaps[1], gaps[1] / gaps[2], gaps[2] / gaps[3]];
        assert!(ratios.windows(2).all(|w| w[1] < w[0]) && close(ratios[2], 2.0, 0.15), "{ratios:?}");
        assert!(!gap(1.0).is_finite(), "the wall of one exponential is at t = 1");
        // the sum's own lean and excess (a gamma of shape n), on the lines 2/√n and 6/n
        let v = s.bell.as_ref().unwrap();
        assert!(close(v.lean.unwrap(), 2.0, 1e-12) && close(v.excess.unwrap(), 6.0, 1e-12));
        for &(n, l, e) in &v.fade {
            let n = n as f64;
            assert!(close(l.unwrap(), 2.0 / n.sqrt(), 1e-12) && close(e.unwrap(), 6.0 / n, 1e-12), "{n}");
        }
        assert_eq!((num_sig(2.0 / 4.0, 2), num_sig(6.0 / 16.0, 3)), ("0.50".to_string(), "0.375".to_string()));
        // the sum's cumulants by differences of its K: 0, 1, 2/√n, 6/n
        let n = 16.0;
        let ks = |t: f64| k_standard_sum(&law, 1.0, 1.0, n, t);
        let h = 0.01;
        let d3 = (ks(2.0 * h) - 2.0 * ks(h) + 2.0 * ks(-h) - ks(-2.0 * h)) / (2.0 * h.powi(3));
        let d4 = (ks(2.0 * h) - 4.0 * ks(h) + 6.0 * ks(0.0) - 4.0 * ks(-h) + ks(-2.0 * h)) / h.powi(4);
        assert!(close(d3, 0.5, 1e-3) && close(d4, 0.375, 2e-3), "{d3} {d4}");
        // the normal's is the parabola for every n, and its cumulants past the second are 0
        let normal = Kind::Normal.law(1.0);
        for n in [1.0, 7.0, 100.0] {
            for t in [-2.0, 0.5, 3.0] {
                assert!(close(k_standard_sum(&normal, 1.0, 1.0, n, t), 0.5 * t * t, 1e-12));
            }
        }
        assert_eq!(kappas(&normal)[2..], [Some(0.0), Some(0.0)]);
        // the wall of the sum of n: at √n
        let ks16 = |t: f64| k_standard_sum(&law, 1.0, 1.0, 16.0, t);
        assert!(ks16(3.99).is_finite() && !ks16(4.0).is_finite());
    }

    #[test]
    fn no_such_function_says_what_the_log_normal_and_the_cauchy_do() {
        let s = scene(trial("no such function"));
        assert_eq!((s.kind, s.face, s.t, s.lens, s.cf_n), (Kind::LogNormal, Face::M, 0.6, Lens::NoM, 100));
        let law = s.gen.law;
        // every moment, e^{k²/2}
        let said = ["1.65", "7.39", "90.0", "2 981"];
        for k in 1..=4u32 {
            let q = laws::moment_by_quadrature(&law, k, 0.0);
            let exact = (0.5 * (k * k) as f64).exp();
            assert!(close(q, exact, 1e-8 * exact), "{k}");
            let shown = if k < 4 { num_sig(exact, 3) } else { num_count(exact.round() as i64).replace('\u{2009}', " ") };
            assert_eq!(shown, said[k as usize - 1]);
        }
        // the series' terms at t = 0.1 grow without end, and M is infinite for t > 0
        let term = |k: i32, t: f64| (0.5 * (k * k) as f64 + k as f64 * t.ln() - st::ln_gamma(k as f64 + 1.0)).exp();
        assert!(term(40, 0.1) > term(20, 0.1) && term(20, 0.1) > 1.0);
        assert!(s.tilt.k.is_none() && law.cgf(0.6).is_none());
        // where the weighted curve turns up: 3.96 at t = 0.6, 48.9 at t = 0.1, and it is a
        // low point of e^{tx} f(x) there
        for (t, said) in [(0.6, "3.96"), (0.1, "48.9")] {
            let x = turn_point(Kind::LogNormal, 1.0, t).unwrap();
            assert_eq!(n3(x), said);
            let w = |x: f64| t * x + law.ln_density(x);
            assert!(w(x) < w(0.97 * x) && w(x) < w(1.03 * x), "{t}");
        }
        assert_eq!(s.tilt.turn.map(n3), Some("3.96".to_string()));
        // the Pareto with α = 3: a mean and a variance, no third moment; the Cauchy: no mean
        let pareto = Kind::Pareto.law(3.0);
        assert!(pareto.mean().is_some() && pareto.variance().is_some() && pareto.skewness().is_none());
        assert!(Kind::Cauchy.law(0.0).mean().is_none());
        // the Cauchy's characteristic function, and an average's: e^{−|t|}
        let cauchy = Kind::Cauchy.law(0.0);
        for t in [-3.0, -0.4, 0.0, 1.0, 4.0] {
            let (re, im) = cauchy.cf(t);
            assert!(close(re, cauchy_cf(t), 1e-12) && close(im, 0.0, 1e-12), "{t}");
            for n in [2.0, 10.0, 100.0] {
                assert!(close(cauchy_cf(t / n).powf(n), cauchy_cf(t), 1e-12));
                let bell = Dist::STANDARD_NORMAL.cf(t / n).0.powf(n);
                assert!(close(bell, bell_cf_of_average(n, t), 1e-12));
            }
        }
        // and the 1 000 simulated averages of 100: within 0.030 of it at the 41 t's
        let v = s.nom.as_ref().unwrap();
        assert_eq!((v.n, v.averages.len(), v.dots.len()), (100, 1000, 41));
        assert_eq!(num_sig(v.gap, 2), "0.030");
        // (about what chance allows: the cosines' spread over √1000 is at most 0.032)
        assert!(v.gap < 3.5 / (CF_AVERAGES as f64).sqrt());
    }

    #[test]
    fn tilting_walks_through_the_family() {
        let s = scene(trial("tilt"));
        assert_eq!((s.kind, s.face, s.lens), (Kind::Poisson, Face::K, Lens::Bound));
        assert!(close(s.t, (8.0f64 / 3.0).ln(), 1e-6), "{}", s.t);
        assert_eq!(num(s.t, 2), "0.98");
        let (m, v) = s.tilt.moments.unwrap();
        assert!(close(m, 8.0, 1e-6) && close(v, 8.0, 1e-6));
        // the tilted chances are the Poisson of mean 3eᵗ's, and K′(t) = 3eᵗ along the sweep
        let law = s.gen.law;
        for t in [-1.0, -0.2, 0.5, 0.98] {
            let m_t = k_of(&law, t).exp();
            let to = Dist::Poisson { mean: 3.0 * f64::exp(t) };
            for k in 0..30 {
                let tilted = law.density(k as f64) * (t * k as f64).exp() / m_t;
                assert!(close(tilted, Law::density(&to, k as f64), 1e-13), "{t}, {k}");
            }
            let (m, v) = tilt_moments(&law, t).unwrap();
            assert!(close(m, 3.0 * t.exp(), 1e-12) && close(v, 3.0 * t.exp(), 1e-12));
        }
        // a normal moves by σ²t; an exponential's rate becomes λ − t (tilted directly)
        for (kind, p, t) in [(Kind::Normal, 1.5, 0.7), (Kind::Exponential, 2.0, 1.3), (Kind::Gamma, 3.0, -0.6)] {
            let law = kind.law(p);
            let closed = laws::tilt(&law, t).unwrap();
            let k = k_of(&law, t);
            for x in [0.2, 1.0, 2.5] {
                let direct = (t * x + law.ln_density(x) - k).exp();
                assert!(close(direct, closed.density(x), 1e-12 * (1.0 + direct)), "{kind:?}");
            }
        }
        assert_eq!(laws::tilt(&Kind::Normal.law(1.5), 0.7), Some(Dist::Normal { mean: 1.0 + 1.5 * 1.5 * 0.7, sd: 1.5 }.into()));
        assert_eq!(laws::tilt(&Kind::Exponential.law(2.0), 1.3), Some(Dist::Exponential { rate: 0.7 }.into()));
        // the bound at a = 8, and the truth
        let (e, tb) = chernoff(&law, 8.0, None).unwrap();
        assert!(close(tb, s.t, 1e-6));
        assert_eq!((num_sig((-e).exp(), 2), n3(tail_at(&law, 8.0))), ("0.058".to_string(), "0.0119".to_string()));
    }

    #[test]
    fn the_bound_from_m_is_above_the_tail_and_falls_like_it() {
        let s = scene(trial("a bound on the tail"));
        assert_eq!((s.kind, s.lens, s.a), (Kind::Binomial, Lens::Bound, 12.0));
        let law = s.gen.law;
        // the best t is the tilt that moves the mean to a
        let (e, tb) = chernoff(&law, 12.0, None).unwrap();
        assert!(close(s.t, tb, 1e-9) && close(s.tilt.moments.unwrap().0, 12.0, 1e-6));
        assert_eq!(num(tb, 2), "1.25");
        // the exponent is the closed form a ln(a/np) + (n − a) ln((n − a)/(n(1 − p)))
        let rate = |a: f64| a * (a / 6.0).ln() + (20.0 - a) * ((20.0 - a) / 14.0).ln();
        assert!(close(e, rate(12.0), 1e-9));
        let (bound, exact) = ((-e).exp(), tail_at(&law, 12.0));
        assert_eq!((n3(bound), n3(exact), num_sig(bound / exact, 2)), ("0.0215".to_string(), "0.00514".to_string(), "4.2".to_string()));
        // from 8 to 18 between 2.79 and 4.36 times the truth, which falls from 0.23 to 3.8e-8
        let ratios: Vec<f64> = (8..=18).map(|a| (-chernoff(&law, a as f64, None).unwrap().0).exp() / tail_at(&law, a as f64)).collect();
        let (lo, hi) = ratios.iter().fold((f64::INFINITY, 0.0f64), |(l, h), r| (l.min(*r), h.max(*r)));
        // (a lower bound rounded down, an upper one up)
        assert!((2.79..2.80).contains(&lo) && hi > 4.35 && hi <= 4.36, "{lo} {hi}");
        assert_eq!((num_sig(tail_at(&law, 8.0), 2), num_sig(tail_at(&law, 18.0), 2)), ("0.23".to_string(), r"3.8 \times 10^{-8}".to_string()));
        // at a = 20 both are 0.3²⁰
        let top = (-chernoff(&law, 20.0, None).unwrap().0).exp();
        assert!(close(top, 0.3f64.powi(20), 1e-6 * 0.3f64.powi(20)) && close(tail_at(&law, 20.0), 0.3f64.powi(20), 1e-12 * 0.3f64.powi(20)));
        assert_eq!(num_sig(top, 2), r"3.5 \times 10^{-11}");
        // Chebyshev at 12: 4.2/36
        assert_eq!(num_sig(4.2 / 36.0, 2), "0.12");
        assert!(close(law.variance().unwrap(), 4.2, 1e-12));
        // a sum of two exponentials, the gamma of shape 2: 17 times at a = 10, 54 at 30,
        // the ratio growing in proportion to a
        let gamma = Kind::Gamma.law(2.0);
        let ratio = |a: f64| (-chernoff(&gamma, a, Some(1.0)).unwrap().0).exp() / tail_at(&gamma, a);
        assert_eq!((num_sig(ratio(10.0), 2), num_sig(ratio(30.0), 2)), ("17".to_string(), "54".to_string()));
        assert!(close(ratio(100.0) / ratio(50.0), 2.0, 0.05));
        // the two forms the caption gives: the truth (1 + a)e^{-a}, the bound (e²/4)a²e^{-a}
        for a in [10.0f64, 30.0] {
            let bound = (-chernoff(&gamma, a, Some(1.0)).unwrap().0).exp();
            assert!(close(tail_at(&gamma, a), (1.0 + a) * (-a).exp(), 1e-9 * (-a).exp()), "{a}");
            assert!(close(bound, 0.25 * 2f64.exp() * a * a * (-a).exp(), 1e-6 * a * a * (-a).exp()), "{a}: {bound}");
        }
        // never below the truth, for every law with an M, across its chart
        for kind in Kind::ALL.into_iter().filter(|k| !k.heavy()) {
            for &p in &[kind.param().unwrap().1, kind.param().unwrap().3, kind.param().unwrap().2] {
                let v = BoundView::of(kind, p);
                for (e, b) in v.exact.iter().zip(&v.bound) {
                    if e.1.is_finite() {
                        assert!(b.1 >= e.1 - 1e-9, "{kind:?} ({p}) at a = {}: bound {} below the truth {}", e.0, b.1, e.1);
                    }
                }
            }
        }
    }

    #[test]
    fn for_counts_the_chances_are_the_coefficients() {
        let s = scene(trial("for counts"));
        assert_eq!((s.kind, s.lens, s.q, s.face), (Kind::Binomial, Lens::Counts, 0.5, Face::M));
        let law = s.gen.law;
        let sv = s.t.exp();
        assert!(close(sv, 0.7, 1e-12));
        let g = pgf(&law, 0.7);
        assert!(close(g, 0.91f64.powi(20), 1e-12) && n3(g) == "0.152");
        assert!(close(pgf(&law, 0.0), 0.7f64.powi(20), 1e-15) && n3(pgf(&law, 0.0)) == r"7.98 \times 10^{-4}");
        assert_eq!(num_sig(0.7f64.powi(20), 3), r"7.98 \times 10^{-4}");
        // its slope at 1 is the mean
        let h = 1e-5;
        assert!(close((pgf(&law, 1.0 + h) - pgf(&law, 1.0 - h)) / (2.0 * h), 6.0, 1e-6));
        // the bars P(X = k) sᵏ add up to G(s), which is M(ln s)
        let c = s.counts.as_ref().unwrap();
        let sum: f64 = c.chances.iter().enumerate().map(|(k, p)| p * sv.powi(k as i32)).sum();
        assert!(close(sum, g, 1e-12) && close(s.tilt.k.unwrap().exp(), g, 1e-12), "{sum} {g}");
        // thinned: worked out from the count, it is the binomial with p q, whose G is G(1 − q + qs)
        let named = thinned(&law, 0.5).unwrap();
        assert_eq!(named, Dist::Binomial { n: 20, p: 0.15 }.into());
        for (k, (kept, nm)) in c.kept.iter().zip(&c.named).enumerate() {
            assert!(close(*kept, *nm, 1e-13), "{k}: {kept} against {nm}");
        }
        for s in [0.0, 0.3, 0.9, 1.2] {
            assert!(close(pgf(&law, 0.5 + 0.5 * s), pgf(&named, s), 1e-12) && close(pgf(&law, 0.5 + 0.5 * s), (0.85 + 0.15 * s).powi(20), 1e-12));
        }
        // a Poisson thinned is a Poisson
        let poisson = Kind::Poisson.law(4.0);
        let kept = thinned(&poisson, 0.3).unwrap();
        assert_eq!(kept, Dist::Poisson { mean: 1.2 }.into());
        for k in 0..12 {
            assert!(close(thinned_chance(&poisson, 0.3, k), kept.density(k as f64), 1e-14), "{k}");
        }
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let s = MgfScene::create();
        assert_eq!((s.kind, s.face, s.t, s.lens, s.pair), (TRIALS[OPENING].kind, TRIALS[OPENING].face, TRIALS[OPENING].t, TRIALS[OPENING].lens, TRIALS[OPENING].pair));
        // every caption is written, and every experiment sets the scene up without a fault
        for (k, t) in TRIALS.iter().enumerate() {
            assert!(t.caption.len() > 200, "{}", t.button);
            let s = scene(k);
            assert!(s.t.is_finite() && s.a.is_finite());
        }
    }

    #[test]
    fn every_setting_at_its_ends_gives_numbers_that_are_finite() {
        for kind in Kind::ALL {
            let ends: Vec<f64> = match kind.param() {
                Some((_, lo, hi, start, _)) => vec![lo, start, hi, f64::NAN, -1.0, 1e9],
                None => vec![0.0],
            };
            for p in ends {
                let g = Gen::of(kind, p);
                for face in [Face::K, Face::M] {
                    let fi = face_index(face);
                    assert!(g.ts[fi].iter().chain(&g.ys[fi]).all(|v| v.is_finite()), "{kind:?} {p} {face:?}: {:?} {:?}", g.ts[fi], g.ys[fi]);
                    assert!(g.ts[fi][1] > g.ts[fi][0] && g.ys[fi][1] > g.ys[fi][0], "{kind:?} {p}");
                    let [lo, hi] = g.bounds(face);
                    assert!(lo <= 0.0 && hi >= 0.0, "{kind:?} {p} {face:?}: {lo} {hi}");
                    for t in [lo, 0.5 * lo, 0.0, 0.5 * hi, hi] {
                        let tilt = TiltNow::of(&g, t);
                        let lower = Lower::of(&g, &tilt, face);
                        assert!(lower.xs.iter().chain(&lower.ys).all(|v| v.is_finite()) && lower.xs[1] > lower.xs[0] && lower.ys[1] > lower.ys[0], "{kind:?} {p} at {t}: {:?} {:?}", lower.xs, lower.ys);
                        if let Some((m, v)) = tilt.moments {
                            assert!(m.is_finite() && v.is_finite() && v >= -1e-9, "{kind:?} {p} at {t}: {m} {v}");
                        }
                    }
                }
                let b = BoundView::of(kind, p);
                assert!(b.a_range.iter().chain(&b.y_range).all(|v| v.is_finite()) && b.a_range[1] > b.a_range[0], "{kind:?} {p}");
                for n in [1, 3, BELL_MOST] {
                    let v = BellView::of(kind, p, n);
                    for c in &v.curves {
                        assert!(c.iter().all(|q| q.0.is_finite() && !q.1.is_infinite()), "{kind:?} {p} {n}");
                    }
                }
                if kind.counts() {
                    for q in [0.0, 0.5, 1.0] {
                        let c = CountsView::of(kind, p, q);
                        assert!(c.chances.iter().chain(&c.kept).all(|v| v.is_finite()), "{kind:?} {p} {q}");
                    }
                }
            }
        }
        // the scene itself, through each distribution, face and lens
        let mut s = MgfScene::create();
        for kind in Kind::ALL {
            s.choose(kind);
            for face in [Face::K, Face::M] {
                s.face = face;
                for lens in Lens::ALL {
                    s.lens = lens;
                    s.t = 1e9;
                    s.a = -1e9;
                    s.refresh();
                    s.a = s.tame_a(s.a);
                    assert!(s.t.is_finite() && s.a.is_finite(), "{kind:?} {face:?} {lens:?}");
                }
            }
        }
    }
}
