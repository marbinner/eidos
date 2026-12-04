//! The exponential family: one formula, f(x | η) = h(x) exp(η · T(x) − A(η)), that ten
//! distributions of the course fit, taken apart into its four parts.
//!
//! On the left, the member at the present η over its base h, and its statistic T(x)
//! drawn beneath it as the direction of tilt. On the right, one of four views: the
//! normaliser A(η) with its tangent (slope: the mean of T) and its curvature (the
//! variance of T), and beneath it the mean coordinate μ = A′(η) against η (for a member
//! with two natural parameters, A seen from above as contour lines, and the members in
//! mean coordinates beside it); fitting as matching, the line η T̄ against the curve A
//! and the log-likelihood as the gap between them; the Kullback–Leibler divergence
//! between two members as the gap between A and a tangent; and a distribution that is
//! not a member (the Cauchy) against one that is (the bell).
//!
//! Conventions are the library's (`laws::Family`): the geometric counts the toss on
//! which the first head comes (1, 2, …); the exponential and the gamma take a rate; the
//! gamma and the beta keep h = 1 (η = (k − 1, −λ) and (a − 1, b − 1)); the bell's
//! second natural parameter is −1/(2σ²); the three-way categorical takes its last
//! outcome as the reference, so that its two statistics are not redundant.

use super::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, MARKS, OWN};
use super::*;
use crate::math::laws::{Family, Law};

pub const DEF: SceneDef = SceneDef {
    id: "expfamily",
    title: "The exponential family",
    group: TOGETHER,
    blurb: "One formula that most named distributions fit: a natural parameter, a sufficient statistic and a normaliser whose slope is the mean and whose curvature is the variance.",
    make: |_| Box::new(ExpFamilyScene::create()),
};

// ----- the sizes of things ---------------------------------------------------------------

/// The binomial's number of tosses, fixed (so that it is a member with one parameter).
const BINOMIAL_N: u32 = 10;
/// Points along each curve drawn: across a chart, and along a line of the grid.
const CURVE_N: usize = 241;
const GRID_N: usize = 81;
/// The grid A is worked out on for its contour lines, each way.
const CONTOUR_N: usize = 90;
/// The lines of the grid carried into mean coordinates, each way.
const GRID_LINES: usize = 7;
/// The most values a sample for fitting may have.
const MOST_N: usize = 1000;
/// The film of the first experiment: η slides up from the first value to the second,
/// close to the wall, in the first `SWEEP_UP` of the film, and comes back to the third.
const SWEEP: [f64; 3] = [-3.9, -0.15, -0.5];
const SWEEP_UP: f64 = 0.8;
/// How tall the member's chart is during the film (the density at the start runs off it).
const SWEEP_TOP: f64 = 1.0;
const SWEEP_SECONDS: f64 = 7.0;
/// The non-member's centre θ: its range, and the values of the faint fan.
const THETA_RANGE: [f64; 2] = [-4.0, 4.0];
const FAN: [f64; 6] = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
/// The range of x the non-member's charts show.
const NON_X: [f64; 2] = [-7.0, 7.0];

// ----- the members --------------------------------------------------------------------------

/// The distributions offered, each a member of the exponential family as the library
/// writes it ([`Family`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Member {
    Coin,
    Binomial,
    Poisson,
    Geometric,
    Exponential,
    BellKnown,
    Bell,
    Gamma,
    Beta,
    ThreeWay,
}

impl Member {
    const ALL: [Member; 10] =
        [Member::Coin, Member::Binomial, Member::Poisson, Member::Geometric, Member::Exponential, Member::BellKnown, Member::Bell, Member::Gamma, Member::Beta, Member::ThreeWay];

    fn index(self) -> usize {
        Member::ALL.iter().position(|m| *m == self).unwrap_or(0)
    }

    fn family(self) -> Family {
        match self {
            Member::Coin => Family::Bernoulli,
            Member::Binomial => Family::Binomial { n: BINOMIAL_N },
            Member::Poisson => Family::Poisson,
            Member::Geometric => Family::Geometric,
            Member::Exponential => Family::Exponential,
            Member::BellKnown => Family::NormalKnownVariance { variance: 1.0 },
            Member::Bell => Family::Normal,
            Member::Gamma => Family::Gamma,
            Member::Beta => Family::Beta,
            Member::ThreeWay => Family::Categorical { k: 3 },
        }
    }

    /// The number of natural parameters (and of statistics).
    fn dim(self) -> usize {
        self.family().dim()
    }

    fn discrete(self) -> bool {
        matches!(self, Member::Coin | Member::Binomial | Member::Poisson | Member::Geometric | Member::ThreeWay)
    }

    /// Its name on a button.
    fn button(self) -> &'static str {
        match self {
            Member::Coin => "coin",
            Member::Binomial => "binomial",
            Member::Poisson => "Poisson",
            Member::Geometric => "geometric",
            Member::Exponential => "exponential",
            Member::BellKnown => r"bell, $\sigma$ known",
            Member::Bell => "bell",
            Member::Gamma => "gamma",
            Member::Beta => "beta",
            Member::ThreeWay => "three-way",
        }
    }

    /// Its name over the picture.
    fn title(self) -> &'static str {
        match self {
            Member::Coin => "A coin: heads (1) or tails (0), the Bernoulli",
            Member::Binomial => r"Heads in $n = 10$ tosses, the binomial ($n$ fixed)",
            Member::Poisson => "A count, the Poisson",
            Member::Geometric => "The toss on which the first head comes, the geometric",
            Member::Exponential => "A waiting time, the exponential",
            Member::BellKnown => r"A bell whose spread is known, $\sigma = 1$",
            Member::Bell => "A bell, its mean and its spread both parameters",
            Member::Gamma => r"The gamma, shape $k$ and rate $\lambda$",
            Member::Beta => r"The beta, shapes $a$ and $b$",
            Member::ThreeWay => r"One of three outcomes $\mathrm{A}$, $\mathrm{B}$, $\mathrm{C}$",
        }
    }

    /// Its four parts, as the library has them: the base, the statistic, the natural
    /// parameter and the normaliser.
    fn parts(self) -> &'static str {
        match self {
            Member::Coin => r"$h(x) = 1$ on $\{0, 1\}$,  $T(x) = x$,  $\eta = \ln\frac{p}{1 - p}$,  $A(\eta) = \ln(1 + e^{\eta})$",
            Member::Binomial => r"$h(x) = \binom{10}{x}$,  $T(x) = x$,  $\eta = \ln\frac{p}{1 - p}$,  $A(\eta) = 10\ln(1 + e^{\eta})$",
            Member::Poisson => r"$h(x) = 1/x!$,  $T(x) = x$,  $\eta = \ln\lambda$,  $A(\eta) = e^{\eta}$",
            Member::Geometric => r"$h(x) = 1$ on $\{1, 2, \ldots\}$,  $T(x) = x$,  $\eta = \ln(1 - p)$,  $A(\eta) = \eta - \ln(1 - e^{\eta})$",
            Member::Exponential => r"$h(x) = 1$ for $x \ge 0$,  $T(x) = x$,  $\eta = -\lambda$,  $A(\eta) = -\ln(-\eta)$",
            Member::BellKnown => r"$h(x) = e^{-x^2/2}/\sqrt{2\pi}$,  $T(x) = x$,  $\eta = \mu$,  $A(\eta) = \eta^2/2$",
            Member::Bell => {
                r"$h(x) = 1/\sqrt{2\pi}$,  $T(x) = (x, x^2)$,  $\eta = (\mu/\sigma^2, -1/(2\sigma^2))$,  $A(\eta) = -\eta_1^2/(4\eta_2) - \tfrac12\ln(-2\eta_2)$"
            }
            Member::Gamma => r"$h(x) = 1$ for $x > 0$,  $T(x) = (\ln x, x)$,  $\eta = (k - 1, -\lambda)$,  $A(\eta) = \ln\Gamma(\eta_1 + 1) - (\eta_1 + 1)\ln(-\eta_2)$",
            Member::Beta => r"$h(x) = 1$ on $(0, 1)$,  $T(x) = (\ln x, \ln(1 - x))$,  $\eta = (a - 1, b - 1)$,  $A(\eta) = \ln B(\eta_1 + 1, \eta_2 + 1)$",
            Member::ThreeWay => {
                r"$h = 1$,  $T(x) = ([x = \mathrm{A}], [x = \mathrm{B}])$,  $\eta = (\ln\frac{p_\mathrm{A}}{p_\mathrm{C}}, \ln\frac{p_\mathrm{B}}{p_\mathrm{C}})$,  $A(\eta) = \ln(1 + e^{\eta_1} + e^{\eta_2})$"
            }
        }
    }

    /// What η is in everyday terms.
    fn everyday(self) -> &'static str {
        match self {
            Member::Coin => r"$\eta$ is the log-odds of heads: 0 is a fair coin, and each 1 added multiplies the odds by $e = 2.72$.",
            Member::Binomial => r"$\eta$ is the log-odds of heads on each toss; $\binom{10}{x}$ counts the orders $x$ heads can come in.",
            Member::Poisson => r"$\eta$ is the logarithm of the mean count: each 1 added multiplies the mean by $e = 2.72$.",
            Member::Geometric => r"$\eta$ is the logarithm of the chance of tails: near 0, tails go on and on. Only $\eta < 0$ makes a distribution.",
            Member::Exponential => r"$\eta$ is minus the rate: the steeper the tilt down, the sooner the wait ends. Only $\eta < 0$ makes a distribution.",
            Member::BellKnown => r"$\eta = \mu/\sigma^2$, here the mean itself: tilting a bell slides it.",
            Member::Bell => r"$\eta_2 = -1/(2\sigma^2)$ sets the width (only $\eta_2 < 0$ makes a distribution); $\eta_1 = \mu/\sigma^2$ then the place.",
            Member::Gamma => r"$\eta_1$ weighs $\ln x$, pulling weight away from 0; $\eta_2 = -\lambda$ weighs $x$, holding it back from far out.",
            Member::Beta => r"$\eta_1$ weighs $\ln x$ and pulls weight towards 1; $\eta_2$ weighs $\ln(1 - x)$ and pulls it towards 0.",
            Member::ThreeWay => r"$\eta_1$ and $\eta_2$ are the log-odds of $\mathrm{A}$ and of $\mathrm{B}$ against $\mathrm{C}$.",
        }
    }

    /// The range of x the member's chart shows.
    fn x_range(self) -> [f64; 2] {
        match self {
            Member::Coin => [-0.7, 1.7],
            Member::Binomial => [-0.6, 10.6],
            Member::Poisson => [-0.6, 22.6],
            Member::Geometric => [0.4, 24.6],
            Member::Exponential => [0.0, 12.0],
            Member::BellKnown => [-6.0, 6.0],
            Member::Bell => [-8.0, 8.0],
            Member::Gamma => [0.0, 14.0],
            Member::Beta => [0.0, 1.0],
            Member::ThreeWay => [-0.7, 2.7],
        }
    }

    /// The ranges of the natural parameters the charts show (the second only for a
    /// member with two).
    fn eta_range(self) -> [[f64; 2]; 2] {
        match self {
            Member::Coin => [[-5.0, 5.0], [0.0, 1.0]],
            Member::Binomial => [[-4.0, 4.0], [0.0, 1.0]],
            Member::Poisson => [[-1.5, 2.5], [0.0, 1.0]],
            Member::Geometric => [[-3.0, 0.6], [0.0, 1.0]],
            Member::Exponential => [[-4.0, 0.6], [0.0, 1.0]],
            Member::BellKnown => [[-3.0, 3.0], [0.0, 1.0]],
            Member::Bell => [[-1.6, 1.6], [-3.0, 0.4]],
            Member::Gamma => [[-1.4, 6.0], [-4.0, 0.4]],
            Member::Beta => [[-1.4, 7.0], [-1.4, 7.0]],
            Member::ThreeWay => [[-4.0, 4.0], [-4.0, 4.0]],
        }
    }

    /// How far the natural parameters may be dragged: inside the range where A is
    /// finite, and short of where the member's chart would lose it.
    fn eta_limits(self) -> [[f64; 2]; 2] {
        match self {
            Member::Coin => [[-4.8, 4.8], [0.0, 0.0]],
            Member::Binomial => [[-3.8, 3.8], [0.0, 0.0]],
            Member::Poisson => [[-1.4, 2.4], [0.0, 0.0]],
            Member::Geometric => [[-2.9, -0.12], [0.0, 0.0]],
            Member::Exponential => [[-3.9, -0.12], [0.0, 0.0]],
            Member::BellKnown => [[-2.9, 2.9], [0.0, 0.0]],
            Member::Bell => [[-1.5, 1.5], [-2.9, -0.15]],
            Member::Gamma => [[-0.8, 5.8], [-3.9, -0.35]],
            Member::Beta => [[-0.8, 6.8], [-0.8, 6.8]],
            Member::ThreeWay => [[-3.9, 3.9], [-3.9, 3.9]],
        }
    }

    /// Where the natural parameter space ends inside the chart, along each axis: the
    /// value, and whether it is the values above it (true) or below it that make no
    /// distribution.
    fn walls(self) -> [Option<(f64, bool)>; 2] {
        match self {
            Member::Geometric | Member::Exponential => [Some((0.0, true)), None],
            Member::Bell => [None, Some((0.0, true))],
            Member::Gamma => [Some((-1.0, false)), Some((0.0, true))],
            Member::Beta => [Some((-1.0, false)), Some((-1.0, false))],
            _ => [None, None],
        }
    }

    /// Where its natural parameters start.
    fn start(self) -> [f64; 2] {
        match self {
            Member::Coin => [4f64.ln(), 0.0],
            Member::Binomial => [0.5, 0.0],
            Member::Poisson => [4f64.ln(), 0.0],
            Member::Geometric => [0.7f64.ln(), 0.0],
            Member::Exponential => [-0.5, 0.0],
            Member::BellKnown => [1.0, 0.0],
            Member::Bell => [0.5, -0.25],
            Member::Gamma => [1.0, -1.0],
            Member::Beta => [1.0, 2.0],
            Member::ThreeWay => [(0.5f64 / 0.2).ln(), (0.3f64 / 0.2).ln()],
        }
    }

    /// Its usual parameters at η, for a label: "$p = 0.80$".
    fn usual_text(self, eta: &[f64]) -> String {
        let u = self.family().usual(eta);
        let g = |i: usize| u.get(i).copied().unwrap_or(f64::NAN);
        match self {
            Member::Coin | Member::Binomial | Member::Geometric => format!("$p = {}$", num_sig(g(0), 3)),
            Member::Poisson | Member::Exponential => format!(r"$\lambda = {}$", num_sig(g(0), 3)),
            Member::BellKnown => format!(r"$\mu = {}$", num_sig(g(0), 3)),
            Member::Bell => format!(r"$\mu = {}$, $\sigma^2 = {}$", num_sig(g(0), 3), num_sig(g(1), 3)),
            Member::Gamma => format!(r"$k = {}$, $\lambda = {}$", num_sig(g(0), 3), num_sig(g(1), 3)),
            Member::Beta => format!("$a = {}$, $b = {}$", num_sig(g(0), 3), num_sig(g(1), 3)),
            Member::ThreeWay => format!(
                r"$p_\mathrm{{A}} = {}$, $p_\mathrm{{B}} = {}$, $p_\mathrm{{C}} = {}$",
                num_sig(g(0), 2),
                num_sig(g(1), 2),
                num_sig(g(2), 2)
            ),
        }
    }

    /// The statistics' names, for the strip that draws them.
    fn stat_names(self) -> [&'static str; 2] {
        match self {
            Member::Bell => ["$T_1 = x$", "$T_2 = x^2$"],
            Member::Gamma => [r"$T_1 = \ln x$", "$T_2 = x$"],
            Member::Beta => [r"$T_1 = \ln x$", r"$T_2 = \ln(1 - x)$"],
            Member::ThreeWay => [r"$T_1 = [x = \mathrm{A}]$", r"$T_2 = [x = \mathrm{B}]$"],
            _ => ["$T(x) = x$", ""],
        }
    }

    /// How far each statistic reaches over the chart, for drawing it to its own scale
    /// in the strip.
    fn stat_scale(self) -> [f64; 2] {
        let [lo, hi] = self.x_range();
        match self {
            Member::Bell => [hi.abs().max(lo.abs()), hi * hi],
            Member::Gamma => [3.0, hi],
            Member::Beta => [3.0, 3.0],
            Member::ThreeWay => [1.0, 1.0],
            _ => [hi.abs().max(lo.abs()), 1.0],
        }
    }

    /// The tallest the member's chart is made (a density that is infinite at an end, a
    /// narrow bell, would otherwise squash the rest).
    fn y_cap(self) -> f64 {
        match self {
            Member::Beta => 5.0,
            Member::Gamma => 1.6,
            Member::Exponential => 4.6,
            Member::Bell => 1.2,
            _ => 1.0,
        }
    }
}

// ----- the mathematics -----------------------------------------------------------------------

/// A(η), the logarithm of the normaliser (NaN where there is no member).
fn a_of(m: Member, eta: &[f64]) -> f64 {
    m.family().log_normaliser(&eta[..m.dim()])
}

/// ∇A(η) = E[T(X)], the mean coordinates (empty where there is no member).
fn mean_of(m: Member, eta: &[f64]) -> Vec<f64> {
    m.family().mean_statistic(&eta[..m.dim()])
}

/// ∇²A(η) = Cov[T(X)], row by row.
fn cov_of(m: Member, eta: &[f64]) -> Vec<f64> {
    m.family().covariance_statistic(&eta[..m.dim()])
}

/// The member's density (for a count, its probability) at x.
fn density(m: Member, eta: &[f64], x: f64) -> f64 {
    let l = m.family().ln_density(&eta[..m.dim()], x);
    if l.is_nan() {
        0.0
    } else {
        l.exp()
    }
}

/// The base h(x) (0 off the support).
fn base(m: Member, x: f64) -> f64 {
    let l = m.family().ln_base(x);
    if l.is_nan() {
        0.0
    } else {
        l.exp()
    }
}

/// The first statistic's mean, A′(η), for a member with one parameter.
fn mean1(m: Member, eta: f64) -> f64 {
    mean_of(m, &[eta, 0.0]).first().copied().unwrap_or(f64::NAN)
}

/// A″(η), the variance of T, for a member with one parameter.
fn var1(m: Member, eta: f64) -> f64 {
    cov_of(m, &[eta, 0.0]).first().copied().unwrap_or(f64::NAN)
}

/// The range of the mean of T for a member with one parameter: the values T̄ may take
/// for which a member has that mean (the ends belong to no member).
fn mean_space(m: Member) -> [f64; 2] {
    match m {
        Member::Coin => [0.0, 1.0],
        Member::Binomial => [0.0, BINOMIAL_N as f64],
        Member::Poisson | Member::Exponential => [0.0, f64::INFINITY],
        Member::Geometric => [1.0, f64::INFINITY],
        _ => [f64::NEG_INFINITY, f64::INFINITY],
    }
}

/// The natural parameter of the member whose mean of T is `mu` (one parameter): the
/// inverse of A′, from the usual parameter that mean gives. None where no member has
/// that mean (at or beyond an end of the mean space: a coin all heads, a count all 0).
fn eta_of_mean(m: Member, mu: f64) -> Option<f64> {
    let [lo, hi] = mean_space(m);
    if !(mu > lo && mu < hi) {
        return None;
    }
    let usual = match m {
        Member::Coin | Member::Poisson | Member::BellKnown => mu,
        Member::Binomial => mu / BINOMIAL_N as f64,
        Member::Geometric | Member::Exponential => 1.0 / mu,
        _ => return None,
    };
    m.family().natural(&[usual]).first().copied().filter(|e| e.is_finite())
}

/// The log-likelihood of n values whose average of T is `tbar`, divided by n and less
/// the part that does not involve η, (1/n) Σ ln h(xᵢ): η T̄ − A(η), the gap between the
/// line and the curve.
fn loglik_per_value(m: Member, eta: f64, tbar: f64) -> f64 {
    eta * tbar - a_of(m, &[eta, 0.0])
}

/// KL(P ‖ Q) for the members at η₁ and η₂ (one parameter), as the gap at η₂ between A
/// and its tangent at η₁.
fn divergence(m: Member, eta1: f64, eta2: f64) -> f64 {
    m.family().kl_divergence(&[eta1], &[eta2])
}

/// For the bell of spread 1 (a member): ln f(x | θ) − ln f(x | 0) = θx − θ²/2.
fn bell_ratio(theta: f64, x: f64) -> f64 {
    theta * x - 0.5 * theta * theta
}

/// For the Cauchy of width 1 (not a member): ln f(x | θ) − ln f(x | 0) = ln(1 + x²) −
/// ln(1 + (x − θ)²).
fn cauchy_ratio(theta: f64, x: f64) -> f64 {
    (x * x).ln_1p() - ((x - theta) * (x - theta)).ln_1p()
}

/// Where the Cauchy's curve is highest and lowest: x = θ/2 ± √(θ²/4 + 1), its slope
/// 2x/(1 + x²) − 2(x − θ)/(1 + (x − θ)²) being 0 there.
fn cauchy_extremes(theta: f64) -> [f64; 2] {
    let r = (0.25 * theta * theta + 1.0).sqrt();
    [0.5 * theta + r, 0.5 * theta - r]
}

/// The level lines of a function on a grid, by marching squares: for each level, the
/// pieces of line (pairs of points) where the function, interpolated along the cells'
/// edges, has that value. A cell with a corner that is not a number is left out.
fn contours(values: &[f64], n: usize, x: [f64; 2], y: [f64; 2], levels: &[f64]) -> Vec<Vec<Piece>> {
    let at = |i: usize, j: usize| values.get(j * n + i).copied().unwrap_or(f64::NAN);
    let px = |i: f64| x[0] + (x[1] - x[0]) * i / (n - 1) as f64;
    let py = |j: f64| y[0] + (y[1] - y[0]) * j / (n - 1) as f64;
    levels
        .iter()
        .map(|&c| {
            let mut out = Vec::new();
            if n < 2 {
                return out;
            }
            for j in 0..n - 1 {
                for i in 0..n - 1 {
                    let v = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    if v.iter().any(|v| !v.is_finite()) {
                        continue;
                    }
                    let corners = [(i as f64, j as f64), (i as f64 + 1.0, j as f64), (i as f64 + 1.0, j as f64 + 1.0), (i as f64, j as f64 + 1.0)];
                    // where the level crosses each edge (corner k to k + 1)
                    let mut cross: Vec<(f64, f64)> = Vec::with_capacity(4);
                    for k in 0..4 {
                        let (a, b) = (v[k], v[(k + 1) % 4]);
                        if (a < c) != (b < c) {
                            let t = (c - a) / (b - a);
                            let (p, q) = (corners[k], corners[(k + 1) % 4]);
                            cross.push((px(p.0 + (q.0 - p.0) * t), py(p.1 + (q.1 - p.1) * t)));
                        }
                    }
                    match cross.len() {
                        2 => out.push([cross[0], cross[1]]),
                        4 => {
                            // a saddle cell: pair the crossings by the value at the centre
                            let centre = 0.25 * v.iter().sum::<f64>();
                            if (centre < c) == (v[0] < c) {
                                out.push([cross[0], cross[3]]);
                                out.push([cross[1], cross[2]]);
                            } else {
                                out.push([cross[0], cross[1]]);
                                out.push([cross[2], cross[3]]);
                            }
                        }
                        _ => {}
                    }
                }
            }
            out
        })
        .collect()
}

/// A piece of a level line: its two ends.
type Piece = [(f64, f64); 2];

/// What is worked out once for a member with two natural parameters: A on a grid and
/// its level lines; the grid's lines carried into mean coordinates; the path T(x)
/// takes; and the ranges of the mean chart.
#[derive(Clone, Debug)]
struct Plane {
    member: Member,
    /// The level lines of A, with their levels, and the levels' spacing.
    lines: Vec<(f64, Vec<Piece>)>,
    step: f64,
    /// Lines of constant η₁ and of constant η₂, in mean coordinates.
    grid: Vec<Vec<(f64, f64)>>,
    /// The path of T(x) as x runs over the support (for the categorical, the triangle of
    /// its three values).
    path: Vec<(f64, f64)>,
    /// The mean chart's ranges.
    mean_x: [f64; 2],
    mean_y: [f64; 2],
}

impl Plane {
    fn of(m: Member) -> Plane {
        let [rx, ry] = m.eta_range();
        let n = CONTOUR_N;
        let mut values = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                let e = [rx[0] + (rx[1] - rx[0]) * i as f64 / (n - 1) as f64, ry[0] + (ry[1] - ry[0]) * j as f64 / (n - 1) as f64];
                values.push(a_of(m, &e));
            }
        }
        // the levels: round numbers through the range A takes over the draggable region
        let [lx, ly] = m.eta_limits();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..=20 {
            for j in 0..=20 {
                let e = [lx[0] + (lx[1] - lx[0]) * i as f64 / 20.0, ly[0] + (ly[1] - ly[0]) * j as f64 / 20.0];
                let a = a_of(m, &e);
                if a.is_finite() {
                    lo = lo.min(a);
                    hi = hi.max(a);
                }
            }
        }
        let step = plot::round_step(((hi - lo) / 14.0).max(1e-3));
        let first = (lo / step).ceil() as i64;
        let last = ((hi / step).floor() as i64).min(first + 40);
        let levels: Vec<f64> = (first..=last).map(|k| k as f64 * step).collect();
        let lines = levels.iter().copied().zip(contours(&values, n, rx, ry, &levels)).collect();
        // the grid carried over
        let along = |a: [f64; 2], k: usize, of: usize| a[0] + (a[1] - a[0]) * k as f64 / (of - 1) as f64;
        let mut grid = Vec::new();
        for k in 0..GRID_LINES {
            let e1 = along(lx, k, GRID_LINES);
            grid.push((0..GRID_N).map(|s| to_pair(&mean_of(m, &[e1, along(ly, s, GRID_N)]))).collect());
        }
        for k in 0..GRID_LINES {
            let e2 = along(ly, k, GRID_LINES);
            grid.push((0..GRID_N).map(|s| to_pair(&mean_of(m, &[along(lx, s, GRID_N), e2]))).collect());
        }
        let (path, mean_x, mean_y) = match m {
            Member::Bell => ((0..GRID_N).map(|s| along([-6.0, 6.0], s, GRID_N)).map(|x| (x, x * x)).collect(), [-6.0, 6.0], [0.0, 26.0]),
            Member::Gamma => ((0..GRID_N).map(|s| along([-6.0, 3.0], s, GRID_N)).map(|l| (l, l.exp())).collect(), [-6.0, 3.0], [0.0, 14.0]),
            Member::Beta => (
                (1..GRID_N).map(|s| along([0.0, 1.0], s, GRID_N + 1)).map(|x: f64| (x.ln(), (-x).ln_1p())).collect(),
                [-4.5, 0.2],
                [-4.5, 0.2],
            ),
            _ => (vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], [-0.05, 1.05], [-0.05, 1.05]),
        };
        Plane { member: m, lines, step, grid, path, mean_x, mean_y }
    }
}

/// The first two numbers of a slice, as a point (NaN where it is short).
fn to_pair(v: &[f64]) -> (f64, f64) {
    (v.first().copied().unwrap_or(f64::NAN), v.get(1).copied().unwrap_or(f64::NAN))
}

// ----- what the right-hand side shows, and the experiments --------------------------------

/// What the charts on the right show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// A(η) with its tangent and curvature, and the mean coordinate.
    Normaliser,
    /// Fitting as matching: the line η T̄ against A.
    Fit,
    /// The divergence between two members as a gap under a tangent.
    Distance,
    /// The Cauchy, which is not a member, against the bell, which is.
    NonMember,
}

impl Mode {
    const ALL: [Mode; 4] = [Mode::Normaliser, Mode::Fit, Mode::Distance, Mode::NonMember];

    fn index(self) -> usize {
        Mode::ALL.iter().position(|m| *m == self).unwrap_or(0)
    }

    fn word(self) -> &'static str {
        match self {
            Mode::Normaliser => "the normaliser",
            Mode::Fit => "fitting",
            Mode::Distance => "distance",
            Mode::NonMember => "not a member",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    member: Member,
    mode: Mode,
    eta: [f64; 2],
    /// The second member (distance).
    eta2: f64,
    /// Values in the sample, and whether one is drawn (fitting).
    n: usize,
    draw: bool,
    /// The non-member's centre.
    theta: f64,
    /// Play the film of η sliding up, A drawn as it goes.
    sweep: bool,
}

/// What every trial has unless it says otherwise.
const PLAIN: Trial = Trial {
    button: "",
    caption: "",
    member: Member::Exponential,
    mode: Mode::Normaliser,
    eta: [-0.5, 0.0],
    eta2: 0.0,
    n: 20,
    draw: false,
    theta: 2.0,
    sweep: false,
};

const TRIALS: [Trial; 7] = [
    Trial {
        button: "tilt a base",
        caption: r"The base is $h(x) = 1$ for $x \ge 0$ (grey): not a distribution, since its area is infinite. Multiplying it by $e^{\eta x}$ with $\eta < 0$ tilts it down to the right, and dividing by $e^{A(\eta)} = \int_0^\infty e^{\eta x}\,dx = 1/(-\eta)$ makes its area 1: the exponential with rate $\lambda = -\eta$. As $\eta$ slides up towards 0 the tilt weakens, the density spreads out, and $A(\eta) = -\ln(-\eta)$, drawn as it goes, climbs without bound: there is no member at $\eta \ge 0$. Back at $\eta = -0.5$, the slope of $A$ is 2, the mean of $x$, and its curvature 4, the variance.",
        member: Member::Exponential,
        eta: [SWEEP[2], 0.0],
        sweep: true,
        ..PLAIN
    },
    Trial {
        button: "a coin: log-odds",
        caption: r"For a coin $T(x) = x$ is 1 for heads, and $\eta = \ln(p/(1 - p))$ is the log-odds: at $\eta = 1.39$ the odds are 4 to 1, $p = 0.8$. $A(\eta) = \ln(1 + e^{\eta})$ runs from flat (tails nearly certain) to a slope of 1 (heads nearly certain). Its slope is $p$, so the chart below it, $\mu = A'(\eta) = 1/(1 + e^{-\eta})$, is the logistic curve, the curve logistic regression fits. Its curvature $p(1 - p) = 0.16$ is the variance of $x$, largest (0.25) at $\eta = 0$, the fair coin, where the logistic curve is steepest.",
        member: Member::Coin,
        eta: [1.386_294_361_119_890_6, 0.0],
        ..PLAIN
    },
    Trial {
        button: r"counts: $A$ is $e^{\eta}$",
        caption: r"For counts $h(x) = 1/x!$, $T(x) = x$, $\eta = \ln\lambda$ and $A(\eta) = e^{\eta}$, whose slope, curvature and every further derivative are $e^{\eta}$ again. So the mean and the variance of a Poisson count are both $\lambda$, here 4 ($\eta = 1.39$), and the chart of the mean below is the same curve as $A$. The base $1/x!$ has the shape of the Poisson with $\lambda = 1$, the member at $\eta = 0$; tilting by $e^{\eta x} = \lambda^x$ weighs the count $x$ by $\lambda^x$, and $A$ brings the total back to 1.",
        member: Member::Poisson,
        eta: [1.386_294_361_119_890_6, 0.0],
        ..PLAIN
    },
    Trial {
        button: "fit by matching",
        caption: r"Twenty simulated counts drawn from the Poisson with $\lambda = 3$ (green): their average is $\bar T = 3.05$. Their log-likelihood, divided by 20, is $\eta \bar T - A(\eta)$ and a part without $\eta$ in it: the gap between the straight line $\eta \bar T$ (cyan) and the curve $A$, drawn in yellow. A line less a convex curve has at most one peak, and it is where the curve's slope equals the line's: $A'(\hat\eta) = \bar T$. So the fitted member is the one whose mean is the sample's average, $\hat\lambda = 3.05$ ($\hat\eta = 1.12$), found on the chart below by going across from $\bar T$ to the curve and down. Drag $\bar T$ (the cyan dot on the left of that chart): the fit follows it, and nothing else about the sample matters.",
        member: Member::Poisson,
        mode: Mode::Fit,
        eta: [1.098_612_288_668_109_8, 0.0],
        n: 20,
        draw: true,
        ..PLAIN
    },
    Trial {
        button: "how far apart are two members?",
        caption: r"Two Poisson members, $P$ with $\lambda = 2$ (green) and $Q$ with $\lambda = 5$ (purple). The divergence $D(P \,\|\, Q)$ is the gap at $Q$'s $\eta$ between $A$ and the tangent at $P$'s: 1.17 nats, as the sum $\sum_x P(x) \ln(P(x)/Q(x))$ gives it. The other way round, the gap at $P$ under $Q$'s tangent, it is 1.58: the divergence is not symmetric. For nearby members it is close to half the curvature times the squared step, $\tfrac12 A''(\eta_P)(\eta_Q - \eta_P)^2$ (orange, below), and the curvature of $A$ is the Fisher information in $\eta$. Here the step is long, and that gives 0.84.",
        member: Member::Poisson,
        mode: Mode::Distance,
        eta: [std::f64::consts::LN_2, 0.0],
        eta2: 1.609_437_912_434_100_3,
        ..PLAIN
    },
    Trial {
        button: "two statistics: a bell",
        caption: r"A bell with both its mean and its spread as parameters has two statistics, $x$ and $x^2$, and two natural parameters, $\eta_1 = \mu/\sigma^2$ and $\eta_2 = -1/(2\sigma^2)$; only $\eta_2 < 0$ makes a distribution. $A$ is now a surface over the plane of $(\eta_1, \eta_2)$, seen from above as contour lines: convex, curving up in every direction, and rising without bound towards $\eta_2 = 0$. Its slope in each direction is the mean of that statistic: at $\eta = (0.5, -0.25)$, the bell with $\mu = 1$ and $\sigma^2 = 2$, $\nabla A = (E[x], E[x^2]) = (1, 3)$. Below, each member placed by those two means: the half-plane is carried one to one onto the region above the parabola $E[x^2] = E[x]^2$, which is the path of $T(x) = (x, x^2)$ itself.",
        member: Member::Bell,
        eta: [0.5, -0.25],
        ..PLAIN
    },
    Trial {
        button: "one that does not belong",
        caption: r"The Cauchy with centre $\theta$ is not a member. In a member, $\ln f(x \mid \theta) - \ln f(x \mid 0)$ is a tilt $\eta \cdot T(x)$ less a constant: for the bell of spread 1 it is $\theta x - \theta^2/2$, a straight line for every $\theta$ (above). For the Cauchy (below) it is $\ln(1 + x^2) - \ln(1 + (x - \theta)^2)$: at $\theta = 2$ a hump at $x = 2.41$ and a dip at $x = -0.41$, both 1.76 from 0, flat far out. As $\theta$ moves the hump moves with it, a new shape each time, and no fixed list of statistics $T(x)$ gives them all: the Cauchy's likelihood curve depends on every value of a sample, and in fact fixes the values themselves, up to their order.",
        mode: Mode::NonMember,
        theta: 2.0,
        ..PLAIN
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;
/// The seed of a sample to fit (each "draw a sample" takes the next).
const SEED: u64 = 7;

// ----- the scene ---------------------------------------------------------------------------

pub struct ExpFamilyScene {
    member: Member,
    mode: Mode,
    /// The natural parameters of the member shown (the second only for a member with
    /// two), or in fitting the member the sample is drawn from, or in distance P's.
    eta: [f64; 2],
    /// Q's natural parameter (distance).
    eta2: f64,
    /// Fitting: the number of values, their average of T, and the values (none when the
    /// average was set by hand).
    n: usize,
    tbar: f64,
    sample: Vec<f64>,
    seed: u64,
    /// The non-member's centre.
    theta: f64,
    /// The film of η sliding up (the first experiment), while it is on.
    film: Film,
    sweeping: bool,
    /// What is worked out once for a member with two natural parameters.
    plane: Option<Plane>,
    /// How tall the member's chart is (see `chart_top`).
    member_top: f64,
    look: Look,
    canvas: Option<Vec2>,
    dragging: bool,
}

/// What is drawn, gliding to what it shows.
#[derive(Default)]
struct Look {
    /// Lines and points by name, in the charts' units, each gliding to where it goes:
    /// when the member changes, one curve turns into the next instead of jumping.
    shapes: Vec<(&'static str, Glide)>,
    /// The bars of a count's probabilities.
    bars: plot::Bars,
    labels: [Labels; 4],
    axes: [Axis; 6],
    /// Seconds of real time this frame (the glides go on while the scene is paused).
    dt: f32,
    /// A new window: everything at once.
    snap: bool,
    moving: bool,
}

// (which chart each `Labels` and `Axis` is for)
const L_MEMBER: usize = 0;
const L_STRIP: usize = 1;
const L_UPPER: usize = 2;
const L_LOWER: usize = 3;

impl Look {
    /// The points `to` (the charts' units) as drawn this frame: gliding from where they
    /// were drawn last time under this name. A point that is not a number, or one far
    /// beyond `keep` (a chart's ranges, x then y), is held at the edge of a band round
    /// it, so that the glide never meets an infinity and what lies beyond is drawn
    /// pressed against the chart's edge, unseen.
    fn shape(&mut self, name: &'static str, to: &[(f64, f64)], keep: [[f64; 2]; 2]) -> Vec<(f64, f64)> {
        let band = |v: f64, [lo, hi]: [f64; 2]| {
            let span = (hi - lo).abs().max(1e-9);
            if v.is_nan() {
                lo - 3.0 * span
            } else {
                v.max(lo - 3.0 * span).min(hi + 3.0 * span)
            }
        };
        let goal: Vec<f32> = to.iter().flat_map(|&(x, y)| [band(x, keep[0]) as f32, band(y, keep[1]) as f32]).collect();
        let k = match self.shapes.iter().position(|(n, _)| *n == name) {
            Some(k) => k,
            None => {
                self.shapes.push((name, Glide::default()));
                self.shapes.len() - 1
            }
        };
        let glide = &mut self.shapes[k].1;
        if self.snap {
            glide.snap(&goal);
        } else {
            self.moving |= glide.follow(&goal, self.dt, false);
        }
        glide.shown.chunks(2).map(|p| (p[0] as f64, p.get(1).copied().unwrap_or(0.0) as f64)).collect()
    }

    /// A chart's ranges as drawn, gliding to `goal` (x then y).
    fn range(&mut self, name: &'static str, goal: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
        let far = [[-1e9, 1e9], [-1e9, 1e9]];
        let r = self.shape(name, &[(goal[0][0], goal[1][0]), (goal[0][1], goal[1][1])], far);
        let (a, b) = (r[0], r.get(1).copied().unwrap_or(r[0]));
        [[a.0, b.0], [a.1, b.1]]
    }

    /// One point as drawn.
    fn point(&mut self, name: &'static str, at: (f64, f64), keep: [[f64; 2]; 2]) -> (f64, f64) {
        self.shape(name, &[at], keep)[0]
    }

    /// A point of the screen as drawn, gliding there.
    fn screen(&mut self, name: &'static str, to: Vec2) -> Vec2 {
        let p = self.shape(name, &[(to.x as f64, to.y as f64)], [[-1e5, 1e5], [-1e5, 1e5]])[0];
        Vec2::new(p.0 as f32, p.1 as f32)
    }
}

impl ExpFamilyScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> ExpFamilyScene {
        let mut s = ExpFamilyScene {
            member: Member::Exponential,
            mode: Mode::Normaliser,
            eta: Member::Exponential.start(),
            eta2: 0.0,
            n: 20,
            tbar: 1.0,
            sample: Vec::new(),
            seed: SEED,
            theta: 2.0,
            film: Film::new(1.0, SWEEP_SECONDS),
            sweeping: false,
            plane: None,
            member_top: 0.0,
            look: Look::default(),
            canvas: None,
            dragging: false,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.member = t.member;
        self.mode = t.mode;
        self.eta = t.eta;
        self.eta2 = t.eta2;
        self.n = t.n;
        self.theta = t.theta;
        self.seed = SEED;
        self.sample.clear();
        self.tbar = mean1(self.member, self.eta[0]);
        if t.draw {
            self.draw_sample();
        }
        self.sweeping = t.sweep;
        self.film = Film::new(1.0, SWEEP_SECONDS);
        if t.sweep {
            self.eta[0] = SWEEP[0];
            self.film.play();
        }
        self.refresh();
    }

    /// Another member: its starting parameters, and the right-hand side kept as it was
    /// (unless that was the non-member, which belongs to no member).
    fn choose(&mut self, m: Member) {
        self.member = m;
        self.eta = m.start();
        self.eta2 = self.second_start();
        self.sample.clear();
        self.tbar = mean1(m, self.eta[0]);
        self.sweeping = false;
        self.film.pause();
        if self.mode == Mode::NonMember {
            self.mode = Mode::Normaliser;
        }
        self.refresh();
    }

    /// Another view on the right.
    fn show(&mut self, mode: Mode) {
        if mode == Mode::Distance && self.mode != Mode::Distance {
            self.eta2 = self.second_start();
        }
        if mode == Mode::Fit && self.mode != Mode::Fit && self.sample.is_empty() {
            self.tbar = mean1(self.member, self.eta[0]);
        }
        self.mode = mode;
        self.refresh();
    }

    /// Where Q starts: a third of the chart's width from P, inside the limits.
    fn second_start(&self) -> f64 {
        let [lim, _] = self.member.eta_limits();
        let step = 0.3 * (lim[1] - lim[0]);
        let up = self.eta[0] + step;
        if up <= lim[1] {
            up
        } else {
            (self.eta[0] - step).max(lim[0])
        }
    }

    /// Bring what depends on the settings up to date with them.
    fn refresh(&mut self) {
        let m = self.member;
        let [l1, l2] = m.eta_limits();
        self.eta[0] = self.eta[0].max(l1[0]).min(l1[1]);
        if m.dim() == 2 {
            self.eta[1] = self.eta[1].max(l2[0]).min(l2[1]);
        } else {
            self.eta[1] = 0.0;
        }
        self.eta2 = self.eta2.max(l1[0]).min(l1[1]);
        self.n = self.n.clamp(1, MOST_N);
        self.theta = self.theta.max(THETA_RANGE[0]).min(THETA_RANGE[1]);
        let [lo, hi] = self.tbar_limits();
        if !self.tbar.is_finite() {
            self.tbar = mean1(m, self.eta[0]);
        }
        self.tbar = self.tbar.max(lo).min(hi);
        if m.dim() == 2 && self.plane.as_ref().is_none_or(|p| p.member != m) {
            self.plane = Some(Plane::of(m));
        }
    }

    /// How far the sample's average may be dragged: the mean space, as far as the
    /// chart of the mean shows it (its ends included: a coin all heads).
    fn tbar_limits(&self) -> [f64; 2] {
        let [lo, hi] = mean_space(self.member);
        let [chart_lo, chart_hi] = self.mean_chart_range();
        [lo.max(chart_lo), hi.min(chart_hi)]
    }

    /// The range of the chart of the mean, for a member with one parameter: the means
    /// of the members it can be dragged through, and a little more.
    fn mean_chart_range(&self) -> [f64; 2] {
        let m = self.member;
        let [lim, _] = m.eta_limits();
        let (a, b) = (mean1(m, lim[0]), mean1(m, lim[1]));
        let [lo, hi] = mean_space(m);
        let span = (b - a).abs().max(1e-6);
        let bottom = if lo.is_finite() && a - lo < 0.2 * span { lo } else { a - 0.06 * span };
        let top = if hi.is_finite() && hi - b < 0.2 * span { hi } else { b + 0.06 * span };
        [bottom, top]
    }

    /// The range of A's chart, for a member with one parameter.
    fn a_chart_range(&self) -> [f64; 2] {
        let m = self.member;
        let [lim, _] = m.eta_limits();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..=60 {
            let a = a_of(m, &[lim[0] + (lim[1] - lim[0]) * i as f64 / 60.0, 0.0]);
            if a.is_finite() {
                lo = lo.min(a);
                hi = hi.max(a);
            }
        }
        let span = (hi - lo).max(1e-6);
        [if lo >= 0.0 && lo < 0.15 * span { 0.0 } else { lo - 0.08 * span }, hi + 0.08 * span]
    }

    /// n values from the member at η (T is x for every member with one parameter), and
    /// their average.
    fn draw_sample(&mut self) {
        let m = self.member;
        if m.dim() != 1 {
            return;
        }
        let usual = m.family().usual(&self.eta[..1]);
        let Some(law) = m.family().law(&usual) else { return };
        let mut rng = Rng::new(self.seed);
        self.sample = (0..self.n).map(|_| law.sample(&mut rng)).collect();
        self.tbar = self.sample.iter().sum::<f64>() / self.sample.len().max(1) as f64;
    }

    /// The fitted natural parameter (None where the average lies at an end of the mean
    /// space, where no member has it).
    fn fitted(&self) -> Option<f64> {
        eta_of_mean(self.member, self.tbar)
    }

    /// The film's η: up from the first value of the sweep to the second at an even
    /// pace, then back to the third, easing in and out.
    fn sweep_eta(&self) -> f64 {
        let s = self.film.share();
        if s < SWEEP_UP {
            SWEEP[0] + (SWEEP[1] - SWEEP[0]) * s / SWEEP_UP
        } else {
            let t = (s - SWEEP_UP) / (1.0 - SWEEP_UP);
            SWEEP[1] + (SWEEP[2] - SWEEP[1]) * t * t * (3.0 - 2.0 * t)
        }
    }

    /// How far up the film's η has been: as far as A is drawn.
    fn sweep_reach(&self) -> f64 {
        if self.film.share() < SWEEP_UP {
            self.eta[0]
        } else {
            f64::INFINITY
        }
    }

    /// The work of this frame: the film.
    fn advance(&mut self, dt: f32) {
        if self.sweeping {
            self.film.advance(dt);
            self.eta[0] = self.sweep_eta();
        }
    }

    /// Stop the film (a hand has taken η).
    fn take_hold(&mut self) {
        self.sweeping = false;
        self.film.pause();
    }
}

// ----- the layout ----------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the member's chart and the chart beside it: the window is too small for the
    /// rest.
    compact: bool,
    /// Text sizes: headings, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// The members' buttons and the views'.
    members: [Rect; 10],
    modes: [Rect; 4],
    /// The heading (its top-left corner) and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The member's chart and the strip of its statistic under it (their plots'
    /// rectangles), and the two charts on the right.
    member: Rect,
    strip: Rect,
    upper: Rect,
    lower: Rect,
}

impl Layout {
    /// `head_height` says how tall the heading is at a width (in a narrow window's
    /// sizes, or not).
    fn of(view: Vec2, inset: f32, head_height: impl Fn(f32, bool) -> f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let two = view.x >= 760.0;
        let narrow = view.x < 1000.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 22.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let compact = view.y - top < if two { 520.0 } else { 640.0 } || view.x < 300.0;
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            members: [none; 10],
            modes: [none; 4],
            head: Vec2::new(side, top),
            head_width: (view.x - 2.0 * side).max(60.0),
            member: none,
            strip: none,
            upper: none,
            lower: none,
        };
        if compact {
            // the member over A's chart (or beside it), no buttons, no strip
            (lay.big, lay.text, lay.small) = (13.0, 11.5, 10.5);
            if view.x > 1.4 * view.y {
                let mid = 0.5 * view.x;
                lay.member = r(side + 30.0, top + 34.0, mid - 16.0, view.y - 34.0);
                lay.upper = r(mid + 44.0, top + 34.0, view.x - side, view.y - 34.0);
            } else {
                let mid = top + 0.5 * (view.y - top);
                lay.member = r(side + 30.0, top + 34.0, view.x - side, mid - 30.0);
                lay.upper = r(side + 34.0, mid + 34.0, view.x - side, view.y - 30.0);
            }
            return lay;
        }
        let rows = |k: usize, x0: f32, x1: f32, y: f32, h: f32, gap: f32| plot::even_row(k, x0, x1, y, h, gap);
        let fill = |out: &mut [Rect], from: usize, row: Vec<Rect>| {
            for (i, rect) in row.into_iter().enumerate() {
                if let Some(slot) = out.get_mut(from + i) {
                    *slot = rect;
                }
            }
        };
        if two {
            // the members across the top (in two rows below 1000 pixels), then the member
            // and its statistic on the left and the two charts on the right
            let h = if narrow { 24.0 } else { 26.0 };
            let x1 = view.x - side;
            let below = if narrow {
                fill(&mut lay.members, 0, rows(5, side, x1, top, h, 4.0));
                fill(&mut lay.members, 5, rows(5, side, x1, top + h + 4.0, h, 4.0));
                top + 2.0 * h + 4.0
            } else {
                fill(&mut lay.members, 0, rows(10, side, x1, top, h, 5.0));
                top + h
            };
            let split = side + (view.x - 2.0 * side) * 0.48;
            let (lx1, rx0) = (split - 14.0, split + 26.0);
            lay.head = Vec2::new(side, below + 14.0);
            lay.head_width = (lx1 - side).max(60.0);
            let head_bottom = lay.head.y + head_height(lay.head_width, narrow);
            let bottom = view.y - 12.0;
            // the member's chart takes what the strip and its words leave
            let strip_h = ((bottom - head_bottom) * 0.16).clamp(50.0, 110.0);
            let strip_top = bottom - 8.0 - strip_h;
            lay.strip = r(side + 34.0, strip_top, lx1 - 8.0, strip_top + strip_h);
            lay.member = r(side + 34.0, head_bottom + 40.0, lx1 - 8.0, strip_top - 58.0);
            fill(&mut lay.modes, 0, rows(4, rx0, x1, below + 14.0, h, 5.0));
            let charts_top = below + 14.0 + h + 44.0;
            let block = ((bottom - charts_top) * 0.5).max(60.0);
            lay.upper = r(rx0 + 34.0, charts_top, x1 - 4.0, charts_top + block - 40.0);
            lay.lower = r(rx0 + 34.0, charts_top + block + 34.0, x1 - 4.0, bottom - 30.0);
        } else {
            // one column (a phone): the heading, the member and its statistic, the views'
            // buttons, the two charts; the members are chosen in the panel
            let x1 = view.x - side;
            lay.head = Vec2::new(side, top + 2.0);
            lay.head_width = (x1 - side).max(60.0);
            let head_bottom = lay.head.y + head_height(lay.head_width, narrow);
            let bottom = view.y - 4.0;
            // what the titles, axes and buttons take, and what is left for the charts
            let fixed = 40.0 + 30.0 + 18.0 + 10.0 + 24.0 + 40.0 + 30.0 + 40.0 + 26.0;
            let free = (bottom - head_bottom - fixed).max(120.0);
            let (member_h, strip_h) = (free * 0.29, (free * 0.11).clamp(28.0, 60.0));
            let chart_h = 0.5 * (free - member_h - strip_h);
            let mut y = head_bottom + 40.0;
            lay.member = r(side + 30.0, y, x1 - 4.0, y + member_h);
            y += member_h + 30.0 + 18.0;
            lay.strip = r(side + 30.0, y, x1 - 4.0, y + strip_h);
            y += strip_h + 10.0;
            fill(&mut lay.modes, 0, rows(4, side, x1, y, 24.0, 3.0));
            y += 24.0 + 40.0;
            lay.upper = r(side + 30.0, y, x1 - 4.0, y + chart_h);
            y += chart_h + 30.0 + 40.0;
            lay.lower = r(side + 30.0, y, x1 - 4.0, (y + chart_h).min(bottom - 26.0));
        }
        lay
    }
}

// ----- colours and kinds of line ---------------------------------------------------------------

/// The member at the present η: its density, its point on every chart. (The course's
/// colour for the distribution the data come from.)
const MEMBER: Color = TRUTH;
/// The statistic T(x) and its mean: the tangent's slope, the curve of the mean.
const STAT: Color = pal::BLUE;
/// The curvature of A: the variance of T.
const CURVE: Color = OTHER;
/// The normaliser A itself.
const NORMALISER: Color = pal::TEXT;
/// The base h.
const BASE: Color = pal::DIM;
/// The second member Q (distance), as the planned-for q of the scene on entropy.
const SECOND: Color = ASSUMED;
/// The divergence, as in the scene on entropy.
const GAP: Color = ALARM;
/// Where there is no member: A is infinite.
const WALL: Color = ALARM;

/// The lines, each kind on its own: the labels' leaders, the member's density, a second
/// density, the base, the statistic, the normaliser, the tangents and lines, the curve
/// of the mean, the guides, the contour lines, the grid in mean coordinates, the fans,
/// the gaps.
const LEADERS: u8 = OWN;
const DENSITY: u8 = OWN + 1;
const DENSITY2: u8 = OWN + 2;
const BASE_LINE: u8 = OWN + 3;
const STAT_LINE: u8 = OWN + 4;
const A_LINE: u8 = OWN + 5;
const TANGENTS: u8 = OWN + 6;
const MEAN_LINE: u8 = OWN + 7;
const GUIDES: u8 = OWN + 8;
const CONTOURS: u8 = OWN + 9;
const GRID: u8 = OWN + 10;
const FANS: u8 = OWN + 11;
const GAPS: u8 = OWN + 12;
const WALLS: u8 = OWN + 13;
const GAP_CURVE: u8 = OWN + 14;
/// The kinds of dot: the base's and the statistic's values at whole numbers, points on
/// the charts, the sample's shares, a second member's probabilities.
const D_BASE: u8 = 0;
const D_STAT: u8 = 1;
const D_POINTS: u8 = 2;
const D_SAMPLE: u8 = 3;
const D_SECOND: u8 = 4;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, MARKS, plot::BUTTONS, LEADERS, DENSITY, DENSITY2, BASE_LINE, STAT_LINE, A_LINE, TANGENTS, MEAN_LINE, GUIDES, CONTOURS, GRID, FANS, GAPS, WALLS, GAP_CURVE],
        &[MARKS],
        &[D_BASE, D_STAT, D_POINTS, D_SAMPLE, D_SECOND],
    );
}

/// The handles.
const H_ETA: u32 = 1;
const H_ETA2: u32 = 2;
const H_MEAN: u32 = 3;
const H_TBAR: u32 = 4;
const H_PLANE: u32 = 5;
const H_THETA: u32 = 6;

/// A share as a number to `figures` significant figures, between dollars.
fn val(v: f64, figures: usize) -> String {
    format!("${}$", num_sig(v, figures))
}

impl Scene for ExpFamilyScene {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.look.moving || (self.sweeping && self.film.playing) || self.dragging
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("green dot: drag the natural parameter    on the chart of the mean: drag the mean (or the sample's average)    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"A coin, a count, a waiting time, a bell, the gamma, the beta, one of several outcomes: they look unrelated, and they are one formula,",
        );
        ui::equation(ui, r"f(x \mid \eta) = h(x)\, e^{\eta \cdot T(x) - A(\eta)}");
        ui::note(
            ui,
            r"with four parts. The base $h(x)$ is what is there before any parameter acts. The statistic $T(x)$ is what of $x$ the parameter cares about. The natural parameter $\eta$ says how hard the base is tilted along $T$. And $A(\eta)$, the logarithm of the normaliser, is whatever makes the total 1. $A$ does all the work: its slope is the mean of $T$ and its curvature the variance of $T$.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The member");
        let mut m = self.member.index();
        let names: Vec<&str> = Member::ALL.iter().map(|m| m.button()).collect();
        if ui::choice(ui, &names, &mut m) {
            self.choose(Member::ALL[m]);
        }
        ui::note(ui, self.member.parts());
        ui::note(ui, self.member.everyday());
        ui::note(
            ui,
            r"Each member's four parts are as the library writes them. The geometric counts the toss on which the first head comes (1, 2, …; some books count the tails before it). The exponential and the gamma take a rate $\lambda$, not a scale. For the gamma and the beta some books take $\eta = (k, -\lambda)$ and $(a, b)$ with $h = 1/x$ and $1/(x(1 - x))$; here $h = 1$. The three-way outcome takes $\mathrm{C}$ as its reference.",
        );
        let [l1, l2] = self.member.eta_limits();
        if self.member.dim() == 1 {
            let mut e = self.eta[0] as f32;
            if ui::slider(ui, r"natural parameter $\eta$", &mut e, l1[0] as f32..=l1[1] as f32) {
                self.eta[0] = e as f64;
                self.take_hold();
            }
        } else {
            let mut e = [self.eta[0] as f32, self.eta[1] as f32];
            let a = ui::slider(ui, r"$\eta_1$", &mut e[0], l1[0] as f32..=l1[1] as f32);
            let b = ui::slider(ui, r"$\eta_2$", &mut e[1], l2[0] as f32..=l2[1] as f32);
            if a || b {
                self.eta = [e[0] as f64, e[1] as f64];
            }
        }

        ui::section(ui, "The view on the right");
        let mut mode = self.mode.index();
        let words: Vec<&str> = Mode::ALL.iter().map(|m| m.word()).collect();
        if ui::choice(ui, &words, &mut mode) {
            self.show(Mode::ALL[mode]);
        }
        let one = self.member.dim() == 1;
        match self.mode {
            Mode::Normaliser => ui::note(ui, r"$A$ with its tangent and its curvature at $\eta$, and below it the mean of $T$ against $\eta$. Drag the green dot on either chart."),
            Mode::Fit if one => {
                ui::note(ui, r"Values drawn from the green member, and the member fitted to them by maximum likelihood (yellow).");
                let mut n = self.n;
                if ui::slider_int_log(ui, "values $n$", &mut n, 1..=MOST_N) {
                    self.n = n;
                    if !self.sample.is_empty() {
                        self.draw_sample();
                    }
                }
                if ui.button("draw a sample").clicked() {
                    self.seed = self.seed.wrapping_add(1);
                    self.draw_sample();
                }
                let [lo, hi] = self.tbar_limits();
                let mut t = self.tbar as f32;
                if ui::slider(ui, r"their average $\bar T$", &mut t, lo as f32..=hi as f32) {
                    self.tbar = t as f64;
                    self.sample.clear();
                }
                ui::note(ui, r"Set by hand, the average stands for any sample that has it: the fit is the same.");
            }
            Mode::Distance if one => {
                let mut e = self.eta2 as f32;
                if ui::slider(ui, r"$Q$'s natural parameter", &mut e, l1[0] as f32..=l1[1] as f32) {
                    self.eta2 = e as f64;
                }
                ui::note(ui, r"$P$ is the green member, $Q$ the purple one. Drag either along $A$.");
            }
            Mode::NonMember => {
                let mut t = self.theta as f32;
                if ui::slider(ui, r"centre $\theta$", &mut t, THETA_RANGE[0] as f32..=THETA_RANGE[1] as f32) {
                    self.theta = t as f64;
                }
                ui::note(
                    ui,
                    r"Three that are not members. The uniform on 0 to $\theta$: its range moves with $\theta$, and in the formula only the tilt may depend on the parameter, not the base. The Cauchy and Student's $t$ with an unknown centre: their log-density changes shape with $\theta$ (drawn here). A mixture of two bells with an unknown share: the logarithm of a sum does not come apart into $\eta \cdot T(x)$.",
                );
            }
            _ => ui::note(ui, r"Fitting and distance are drawn for the members with one natural parameter: choose one above."),
        }
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (MEMBER, r"green: the member at $\eta$ (in fitting, the one the sample is drawn from; in distance, $P$)"),
                (BASE, r"grey: the base $h(x)$, drawn to its own scale"),
                (NORMALISER, r"white: the normaliser $A(\eta)$; seen from above, its contour lines"),
                (STAT, r"blue: the statistic $T(x)$, and its mean $A'(\eta)$: the tangent's slope, the curve of the mean"),
                (CURVE, r"orange: the curvature of $A$, the variance of $T$; in distance, half the curvature times the squared step"),
                (DATA, r"cyan: a sample, its average $\bar T$, and the line $\eta \bar T$"),
                (ESTIMATE, r"yellow: the fitted $\hat\eta$ and its member"),
                (SECOND, r"purple: a second member $Q$"),
                (ALARM, r"pink: the divergence; where there is no member ($A$ infinite)"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Exponential family:", r"the distributions $h(x)\, e^{\eta \cdot T(x) - A(\eta)}$ for one $h$ and one $T$, $\eta$ ranging over the values where $A$ is finite.");
        ui::term(ui, "Base:", r"$h(x)$, the part of the density that does not depend on the parameter.");
        ui::term(ui, "Statistic:", r"$T(x)$, one number or a few. The data of a sample of independent values enter the likelihood only through the sum of $T$ over the values: it is sufficient.");
        ui::term(ui, "Natural parameter:", r"$\eta$, the weight on $T$ in the exponent; the values where $A$ is finite are the natural parameter space.");
        ui::term(ui, "Normaliser:", r"$A(\eta) = \ln \sum_x h(x)\, e^{\eta T(x)}$ (an integral for a density): the logarithm of the total of the tilted base.");
        ui::term(ui, "Mean coordinate:", r"$\mu = A'(\eta) = E[T(X)]$: a second way to name each member.");
        ui::term(ui, "Convex:", r"curving up everywhere: every chord lies above the curve. $A$ is, since its curvature is a variance.");
        ui::term(
            ui,
            "Minimal:",
            r"no fixed combination of the statistics is constant. Then the variance of $T$ is never 0, $A$ curves up strictly, and $\eta \mapsto \mu$ is one to one. (Three indicators for three outcomes, always adding up to 1, would not be minimal.)",
        );
        ui::term(ui, "Log-odds:", r"$\ln(p/(1 - p))$; its inverse $1/(1 + e^{-\eta})$ is the logistic curve.");
        ui::term(ui, "Softmax:", r"$p_i = e^{\eta_i}/(1 + e^{\eta_1} + e^{\eta_2})$ for the three-way outcome: the gradient of its $A$.");
        ui::term(ui, "Kullback–Leibler divergence:", r"$D(P \,\|\, Q) = E_P[\ln(P(X)/Q(X))]$, in nats: never below 0, 0 only when $Q = P$, in general not the same both ways.");
        ui::term(ui, "Fisher information:", r"how sharply the distribution changes with the parameter; in $\eta$ it is $A''(\eta)$, the variance of $T$.");

        ui::section(ui, "Why this family");
        ui::note(
            ui,
            r"It is what maximum entropy gives: of all distributions with given averages of $T$, the member with those averages has the least average of $\ln(f(X)/h(X))$ (the Kullback–Leibler divergence from $h$ scaled to total 1, when $h$'s total is finite), and where $h$ is flat, the largest entropy.",
        );
        ui::note(
            ui,
            r"Its samples of independent values can be summed up by a fixed number of statistics, the totals of $T$, however large they grow. And among smooth enough models of values on a continuous scale, whose range does not depend on the parameter, it is the only kind that can, if the summary must change smoothly with the values (without that, any sample could be packed into a single number).",
        );
        ui::note(ui, r"Every member has a conjugate prior of one form, proportional to $e^{\eta \cdot \chi - \nu A(\eta)}$: updating adds the data's total of $T$ to $\chi$ and their number to $\nu$.");
        ui::note(
            ui,
            r"Make $\eta$ a straight-line function of some inputs, with a member for the response: the coin gives logistic regression, the Poisson Poisson regression, and the bell of known spread least squares, all one scheme.",
        );

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("mgf", r"$A(\eta + t) - A(\eta)$ is the cumulant generating function of $T$: tilting"),
                ("sufficient", "why the totals of $T$ are all a sample has to say"),
                ("conjugate", "the priors that keep their form"),
                ("maxent", "the family as the answer to maximum entropy"),
                ("fisherinfo", "the curvature as information"),
                ("logistic", r"the log-odds made a straight line"),
                ("multireg", "least squares, the bell's case of the same scheme"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let heading = self.heading();
        let lay = Layout::of(f.view_size(), f.top_inset, |w, narrow| {
            let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
            wrapped_px_height(f, w, &heading[0], big) + 6.0 + wrapped_px_height(f, w, &heading[1], text) + 4.0 + wrapped_px_height(f, w, &heading[2], small)
        });
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        self.dragging = false;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        self.advance(f.dt);
        self.refresh();
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.look.dt = f.real_dt;
        self.look.snap = snap;
        self.look.moving = false;
        if tiny {
            return;
        }
        if !lay.compact {
            self.draw_heading(f, &lay, &heading);
            self.draw_strip(f, &lay);
        }
        self.draw_member(f, &lay);
        let one = self.member.dim() == 1;
        match self.mode {
            Mode::NonMember => self.draw_non_member(f, &lay),
            _ if !one => self.draw_plane(f, &lay),
            Mode::Normaliser => self.draw_normaliser(f, &lay),
            Mode::Fit => self.draw_fit(f, &lay),
            Mode::Distance => self.draw_distance(f, &lay),
        }
    }
}

// ----- the panel's numbers, the heading, the buttons ---------------------------------------------

impl ExpFamilyScene {
    fn numbers(&self, ui: &mut egui::Ui) {
        let m = self.member;
        if self.mode == Mode::NonMember {
            let t = self.theta;
            let [top, bottom] = cauchy_extremes(t);
            ui::readout(ui, r"centre $\theta$", val(t, 3));
            ui::readout(ui, "the Cauchy's curve is highest at", format!("$x = {}$", num_sig(top, 3)));
            ui::readout(ui, "and lowest at", format!("$x = {}$", num_sig(bottom, 3)));
            ui::readout(ui, "how far from 0, either way", val(cauchy_ratio(t, top), 3));
            return;
        }
        let e = &self.eta[..m.dim()];
        if m.dim() == 1 {
            ui::readout_colored(ui, r"natural parameter $\eta$", val(e[0], 3), MEMBER);
        } else {
            ui::readout_colored(ui, r"natural parameters $\eta$", format!("${}$", tuple(e, 2)), MEMBER);
        }
        ui::readout(ui, "the member", m.usual_text(e));
        ui::readout(ui, r"$A(\eta)$", val(a_of(m, e), 4));
        if m.dim() == 1 {
            ui::readout_colored(ui, r"mean of $T$, $A'(\eta)$", val(mean1(m, e[0]), 4), STAT);
            ui::readout_colored(ui, r"variance of $T$, $A''(\eta)$", val(var1(m, e[0]), 4), CURVE);
        } else {
            let mu = mean_of(m, e);
            let c = cov_of(m, e);
            ui::readout_colored(ui, r"means $\nabla A(\eta) = E[T]$", format!("${}$", tuple(&mu, 3)), STAT);
            if c.len() == 4 {
                ui::readout_colored(ui, r"covariance $\nabla^2 A(\eta)$", format!("${}$", bmatrix(&[[c[0], c[1]], [c[2], c[3]]], 3)), CURVE);
            }
        }
        if m.dim() != 1 {
            return;
        }
        match self.mode {
            Mode::Fit => {
                ui::readout_colored(ui, r"the sample's average $\bar T$", val(self.tbar, 4), DATA);
                if !self.sample.is_empty() {
                    ui::readout(ui, "values in it", num_count(self.sample.len()));
                }
                match self.fitted() {
                    Some(eh) => {
                        ui::readout_colored(ui, r"fitted $\hat\eta$", val(eh, 4), ESTIMATE);
                        ui::readout(ui, "the fitted member", m.usual_text(&[eh]));
                        ui::readout(ui, r"the gap $\hat\eta \bar T - A(\hat\eta)$", val(loglik_per_value(m, eh, self.tbar), 4));
                        ui::readout(ui, r"information $n A''(\hat\eta)$", val(self.n as f64 * var1(m, eh), 4));
                    }
                    None => ui::readout_colored(ui, r"fitted $\hat\eta$", r"none (no top)", ESTIMATE),
                }
            }
            Mode::Distance => {
                let (e1, e2) = (self.eta[0], self.eta2);
                ui::readout_colored(ui, r"$Q$'s $\eta$", val(e2, 3), SECOND);
                ui::readout_colored(ui, r"$D(P \,\|\, Q)$, nats", val(divergence(m, e1, e2), 4), GAP);
                ui::readout_colored(ui, r"$D(Q \,\|\, P)$, nats", val(divergence(m, e2, e1), 4), GAP);
                ui::readout_colored(ui, r"$\tfrac12 A''(\eta_P)(\eta_Q - \eta_P)^2$", val(0.5 * var1(m, e1) * (e2 - e1).powi(2), 4), CURVE);
            }
            _ => {}
        }
    }

    /// The heading: the member's name, its four parts, and what η is.
    fn heading(&self) -> [String; 3] {
        if self.mode == Mode::NonMember {
            return [
                "Not a member: the Cauchy".to_string(),
                r"$f(x \mid \theta) = \dfrac{1}{\pi(1 + (x - \theta)^2)}$, against a member, the bell $f(x \mid \theta) = e^{-(x - \theta)^2/2}/\sqrt{2\pi}$".to_string(),
                r"In the bell's log-density, $x$ and $\theta$ meet only in $\theta x$: a statistic $T(x) = x$ tilted by $\theta$. In the Cauchy's they meet inside $\ln(1 + (x - \theta)^2)$.".to_string(),
            ];
        }
        let m = self.member;
        [m.title().to_string(), m.parts().to_string(), m.everyday().to_string()]
    }

    /// The buttons over the picture: the members, and the views.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        for (k, m) in Member::ALL.into_iter().enumerate() {
            if plot::button(f, lay.members[k], m.button(), size, self.member == m && self.mode != Mode::NonMember) {
                self.choose(m);
            }
        }
        for (k, mode) in Mode::ALL.into_iter().enumerate() {
            if plot::button(f, lay.modes[k], mode.word(), size, self.mode == mode) {
                self.show(mode);
            }
        }
    }

    fn draw_heading(&mut self, f: &mut Frame, lay: &Layout, heading: &[String; 3]) {
        let mut y = lay.head.y;
        y += wrapped_px(f, Vec2::new(lay.head.x, y), lay.head_width, &heading[0], lay.big, pal::TEXT) + 6.0;
        y += wrapped_px(f, Vec2::new(lay.head.x, y), lay.head_width, &heading[1], lay.text, pal::TEXT) + 4.0;
        wrapped_px(f, Vec2::new(lay.head.x, y), lay.head_width, &heading[2], lay.small, pal::DIM);
    }

    /// Labels placed in a chart, keeping clear of each other.
    fn place(&mut self, f: &mut Frame, which: usize, within: Rect, size: f32, labels: Vec<Label>) {
        let moving = self.look.labels[which].place(f, within, size, LEADERS, labels);
        self.look.moving |= moving;
    }
}

// ----- the member's chart and its statistic ------------------------------------------------------

/// The whole numbers in a range.
fn whole_numbers([lo, hi]: [f64; 2]) -> std::ops::RangeInclusive<i64> {
    (lo.ceil() as i64)..=(hi.floor() as i64)
}

/// `n` evenly spaced values across a range.
fn across([lo, hi]: [f64; 2], n: usize) -> impl Iterator<Item = f64> {
    let n = n.max(2);
    (0..n).map(move |i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
}

/// The axis of a count: whole numbers only (every one where there is room, else every
/// second, fifth, ...), or names in their places (`names`, from 0). The ticks of the
/// range `goal` (the chart's own when it is at rest), each unseen where it is beyond the
/// chart while the range glides.
fn count_axis(f: &mut Frame, p: &Plot, goal: [f64; 2], names: Option<&[&str]>, size: f32) {
    if p.tiny() {
        return;
    }
    let (min, max) = p.rect;
    plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
    let per = p.width() as f64 / (goal[1] - goal[0]).max(1e-9);
    let step = plot::round_step(48.0 / per.max(1e-9)).max(1.0);
    for k in plot::Ticks::stepped(goal[0].ceil(), goal[1].floor(), step).values() {
        let x = p.px_x(k);
        let seen = if x >= min.x - 0.5 && x <= max.x + 0.5 { 1.0 } else { 0.0 };
        let x = x.max(min.x).min(max.x);
        plot::line_of(f, AXES, Vec2::new(x, max.y), Vec2::new(x, max.y + 4.0), 1.0, pal::DIM.a(0.8 * seen));
        let text = match names {
            Some(n) => n.get(k as usize).copied().unwrap_or("").to_string(),
            None => num_count(k as i64),
        };
        f.text_px(Vec2::new(x, max.y + 6.0), text, size, pal::DIM.a(seen), Align2::CENTER_TOP);
    }
    if names.is_none() {
        f.text_px(Vec2::new(0.5 * (min.x + max.x), max.y + 8.0 + size), "$x$", size, pal::DIM, Align2::CENTER_TOP);
    }
}

/// The three-way outcome's names.
const OUTCOMES: [&str; 3] = [r"$\mathrm{A}$", r"$\mathrm{B}$", r"$\mathrm{C}$"];

/// A member as the member's chart draws it: its natural parameters and its colour.
type Shown = ([f64; 2], Color);

impl ExpFamilyScene {
    /// What the member's chart shows: the main member (its η and colour, or none where a
    /// fit has no top), and a second.
    fn member_curves(&self) -> (Option<[f64; 2]>, Color, Option<Shown>) {
        let one = self.member.dim() == 1;
        match self.mode {
            Mode::Fit if one => (self.fitted().map(|e| [e, 0.0]), ESTIMATE, Some((self.eta, MEMBER))),
            Mode::Distance if one => (Some(self.eta), MEMBER, Some(([self.eta2, 0.0], SECOND))),
            _ => (Some(self.eta), MEMBER, None),
        }
    }

    fn draw_member(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.member;
        let non = self.mode == Mode::NonMember;
        let xr = if non { NON_X } else { m.x_range() };
        let theta = self.theta;
        let (main, main_color, second) = self.member_curves();
        // what each draws: a density (for a count, its probabilities at whole numbers);
        // a density's ends a hair inside, where the support's own end would give 0 for a
        // density that is not 0 near it
        let hair = 1e-9 * (xr[1] - xr[0]);
        let inside = |x: f64| if m.discrete() { x } else { x.max(xr[0] + hair).min(xr[1] - hair) };
        let dens = |e: [f64; 2], x: f64| density(m, &e, inside(x));
        let ks: Vec<i64> = if m.discrete() && !non { whole_numbers(xr).collect() } else { Vec::new() };
        let main_pts: Vec<(f64, f64)> = match (non, main) {
            (true, _) => across(xr, CURVE_N).map(|x| (x, st_normal(x - theta))).collect(),
            (false, Some(e)) if !m.discrete() => across(xr, CURVE_N).map(|x| (x, dens(e, x))).collect(),
            _ => across(xr, CURVE_N).map(|x| (x, 0.0)).collect(),
        };
        let probs: Vec<f64> = match main {
            Some(e) if !non => ks.iter().map(|&k| dens(e, k as f64)).collect(),
            // (a fit with no top: the limit, all on the average, an end of the range)
            None if !non => ks.iter().map(|&k| if (k as f64 - self.tbar).abs() < 0.5 { 1.0 } else { 0.0 }).collect(),
            _ => Vec::new(),
        };
        let second_pts: Vec<(f64, f64)> = match second {
            _ if non => across(xr, CURVE_N).map(|x| (x, 1.0 / (std::f64::consts::PI * (1.0 + (x - theta) * (x - theta))))).collect(),
            Some((e, _)) if !m.discrete() => across(xr, CURVE_N).map(|x| (x, dens(e, x))).collect(),
            _ => across(xr, CURVE_N).map(|x| (x, 0.0)).collect(),
        };
        let second_probs: Vec<(f64, f64)> = match second {
            Some((e, _)) if m.discrete() && !non => ks.iter().map(|&k| (k as f64, dens(e, k as f64))).collect(),
            _ => Vec::new(),
        };
        // the sample: shares of whole numbers, or a histogram
        let sample_on = self.mode == Mode::Fit && !self.sample.is_empty() && !non && m.dim() == 1;
        let shares: Vec<(f64, f64)> = if sample_on && m.discrete() {
            let n = self.sample.len() as f64;
            ks.iter()
                .map(|&k| (k as f64, self.sample.iter().filter(|&&v| v == k as f64).count() as f64 / n))
                .filter(|&(_, s)| s > 0.0)
                .collect()
        } else {
            Vec::new()
        };
        let bins = 24usize;
        let bin_w = (xr[1] - xr[0]) / bins as f64;
        let (hist, counts): (Vec<f64>, Vec<u64>) = if sample_on && !m.discrete() {
            let mut c = vec![0u64; bins];
            for &v in &self.sample {
                let b = ((v - xr[0]) / bin_w).floor();
                if b >= 0.0 && b < bins as f64 {
                    c[b as usize] += 1;
                }
            }
            let n = self.sample.len() as f64;
            (c.iter().map(|&k| k as f64 / (n * bin_w)).collect(), c)
        } else {
            (Vec::new(), Vec::new())
        };
        // how tall the chart is
        let peak = main_pts
            .iter()
            .chain(&second_pts)
            .map(|p| p.1)
            .chain(probs.iter().copied())
            .chain(second_probs.iter().map(|p| p.1))
            .chain(shares.iter().map(|p| p.1))
            .chain(hist.iter().copied())
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max);
        let cap = if non { 1.0 } else { m.y_cap() };
        let top = self.chart_top((1.15 * peak).min(cap).max(0.05));
        // the base, in the view of the normaliser, drawn to its own scale
        let base_on = self.mode == Mode::Normaliser && !non;
        let base_at = |x: f64| -> f64 {
            if m.discrete() {
                // (between whole numbers, on the straight line from one to the next)
                let (a, b) = (x.floor(), x.floor() + 1.0);
                let t = x - a;
                base(m, a) * (1.0 - t) + base(m, b) * t
            } else {
                base(m, inside(x))
            }
        };
        let base_max = across(xr, CURVE_N).map(base_at).chain(ks.iter().map(|&k| base(m, k as f64))).filter(|v| v.is_finite()).fold(0.0, f64::max);
        // (its shape, 1 at its highest: it is drawn at 0.8 of the chart's height as shown)
        let base_norm = if base_max > 0.0 { 1.0 / base_max } else { 0.0 };
        let base_pts: Vec<(f64, f64)> = across(xr, CURVE_N).map(|x| (x, base_at(x) * base_norm)).collect();

        // the chart
        let keep = [xr, [0.0, top]];
        let range = self.look.range("member", keep);
        let p = Plot::new(lay.member, range[0], range[1]);
        if p.tiny() {
            return;
        }
        let small = lay.small;
        p.backing(f, 34.0, 30.0, 40.0, 10.0);
        let title = match self.mode {
            Mode::NonMember if lay.narrow => r"a bell and a Cauchy, both centred at $\theta$",
            Mode::NonMember => r"two curves centred at $\theta$: a bell (a member) and a Cauchy (not one)",
            Mode::Fit if m.dim() == 1 && lay.narrow => "the fitted member (yellow) and the sample",
            Mode::Fit if m.dim() == 1 => "the fitted member (yellow), the sample, and the member it was drawn from",
            Mode::Distance if m.dim() == 1 => r"two members, $P$ (green) and $Q$ (purple)",
            _ if m.dim() == 2 => r"the member at $\eta$: $f(x \mid \eta) = h(x)\, e^{\eta_1 T_1(x) + \eta_2 T_2(x) - A(\eta)}$",
            _ => r"the member at $\eta$: $f(x \mid \eta) = h(x)\, e^{\eta T(x) - A(\eta)}$",
        };
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
        // the bars of a count (they glide; a member that is not a count lets them go)
        let dt = self.look.dt;
        if self.look.snap {
            self.look.bars.snap(ks.first().copied().unwrap_or(0), &probs);
        } else {
            let first = ks.first().copied().unwrap_or(self.look.bars.first());
            self.look.moving |= self.look.bars.follow(first, &probs, dt);
        }
        // (narrow where there are few values: a coin's two bars are not slabs)
        let unit = p.width() / (p.x[1] - p.x[0]).max(1e-9) as f32;
        let bar_w = (60.0 / unit.max(1e-3)).min(0.86) as f64;
        let bars_color = main_color.a(0.6);
        let first = self.look.bars.first();
        for (i, h) in self.look.bars.heights().into_iter().enumerate() {
            let k = (first + i as i64) as f64;
            p.bar(f, k - 0.5 * bar_w, k + 0.5 * bar_w, 0.0, h, 0.0, bars_color);
        }
        // the sample
        if !hist.is_empty() && !p.histogram(f, xr[0], bin_w, &hist, &counts, DATA.a(0.32), small) {
            // (no room for the counts: the heights say it)
        }
        // the curves: the main member, a second, the base
        let seen = |on: bool| if on { 1.0 } else { 0.0 };
        let main_seen = self.look.point("member-seen", (seen(non || (main.is_some() && !m.discrete())), 0.0), [[0.0, 1.0], [0.0, 1.0]]).0;
        let second_seen = self.look.point("second-seen", (seen(non || (second.is_some() && !m.discrete())), 0.0), [[0.0, 1.0], [0.0, 1.0]]).0;
        let base_seen = self.look.point("base-seen", (seen(base_on && !m.discrete()), 0.0), [[0.0, 1.0], [0.0, 1.0]]).0;
        let base_y = |v: f64| p.y[0] + 0.8 * (p.y[1] - p.y[0]) * v;
        let shown_base: Vec<(f64, f64)> = self.look.shape("base", &base_pts, [xr, [0.0, 1.0]]).into_iter().map(|(x, v)| (x, base_y(v))).collect();
        p.path_even(f, BASE_LINE, shown_base.clone(), 300, 1.4, BASE.a(0.75 * base_seen as f32));
        let shown_second = self.look.shape("second", &second_pts, keep);
        let second_color = if non { OTHER } else { second.map_or(MEMBER, |s| s.1) };
        p.path_even(f, DENSITY2, shown_second.clone(), 300, if self.mode == Mode::Fit { 1.4 } else { 2.0 }, second_color.a(second_seen as f32));
        let shown_main = self.look.shape("density", &main_pts, keep);
        let curve_color = if non { MEMBER } else { main_color };
        p.path_even(f, DENSITY, shown_main.clone(), 300, 2.4, curve_color.a(main_seen as f32));
        // the base's values at whole numbers, the second member's probabilities, the
        // sample's shares: dots
        let base_dots: Vec<(f64, f64)> = if base_on && m.discrete() { ks.iter().map(|&k| (k as f64, base_y(base(m, k as f64) * base_norm))).collect() } else { Vec::new() };
        p.dots(f, D_BASE, &base_dots, 8.0, BASE.mix(pal::TEXT, 0.3));
        p.dots(f, D_SECOND, &second_probs, 7.0, second_color);
        p.dots(f, D_SAMPLE, &shares, 7.0, DATA);
        // the non-member's handle: the centre
        if non {
            if let (_, Some((x, _))) = self.grip(f, &p, H_THETA, "handle-a", (theta, st_normal(0.0)), MEMBER) {
                self.theta = x.max(THETA_RANGE[0]).min(THETA_RANGE[1]);
                self.dragging = true;
            }
        }
        // the axes
        if m.discrete() && !non {
            count_axis(f, &p, xr, if m == Member::ThreeWay { Some(&OUTCOMES) } else { None }, small);
        } else {
            self.look.axes[0].x(f, &p, xr, "$x$", small);
        }
        self.look.axes[1].y(f, &p, [0.0, top], "", small);
        // the labels
        let mut labels = Vec::new();
        let highest = |pts: &[(f64, f64)]| pts.iter().copied().filter(|q| q.1.is_finite()).fold((f64::NAN, f64::NEG_INFINITY), |a, q| if q.1 > a.1 { q } else { a });
        let e_text = |e: [f64; 2]| m.usual_text(&e[..m.dim()]);
        if non {
            let (x, y) = self.look.point("main-anchor", (theta, st_normal(0.0).min(top)), keep);
            let at = p.at(x, y);
            labels.push(Label::new(at + Vec2::new(10.0, -2.0), Align2::LEFT_BOTTOM, "the bell", MEMBER).or(at + Vec2::new(-10.0, -2.0), Align2::RIGHT_BOTTOM));
            let (x2, y2) = self.look.point("second-anchor", (theta + 2.5, 1.0 / (std::f64::consts::PI * 7.25)), keep);
            let at2 = p.at(x2, y2);
            labels.push(Label::new(at2 + Vec2::new(6.0, -8.0), Align2::LEFT_BOTTOM, "the Cauchy: heavier tails", OTHER).leader(at2));
        } else {
            let main_name = match self.mode {
                Mode::Fit if m.dim() == 1 => match main {
                    Some(e) => format!("fitted: {}", e_text(e)),
                    None => r"no member has this average: the limit, a certainty".to_string(),
                },
                Mode::Distance if m.dim() == 1 => format!("$P$: {}", e_text(self.eta)),
                _ => e_text(self.eta),
            };
            let anchor = if m.discrete() {
                let (i, best) = probs.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
                (ks.get(i).copied().unwrap_or(0) as f64, best.max(0.0))
            } else {
                highest(&shown_main)
            };
            let anchor = self.look.point("main-anchor", (anchor.0, anchor.1.min(top)), keep);
            let at = p.at(anchor.0, anchor.1);
            labels.push(Label::new(at + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, main_name, main_color).or(at + Vec2::new(-10.0, -4.0), Align2::RIGHT_BOTTOM).key("main"));
            if let Some((e, c)) = second {
                let name = match self.mode {
                    Mode::Fit => format!("drawn from: {}", e_text(e)),
                    _ => format!("$Q$: {}", e_text(e)),
                };
                let (x, y) = if m.discrete() { second_probs.iter().copied().fold((f64::NAN, f64::NEG_INFINITY), |a, q| if q.1 > a.1 { q } else { a }) } else { highest(&shown_second) };
                let (x, y) = self.look.point("second-anchor", (x, y.min(top)), keep);
                let at = p.at(x, y);
                labels.push(Label::new(at + Vec2::new(10.0, -14.0), Align2::LEFT_BOTTOM, name, c).or(at + Vec2::new(-10.0, -14.0), Align2::RIGHT_BOTTOM).leader(at).key("second"));
            }
            if base_on {
                let (x, y) = if m.discrete() {
                    base_dots.get(base_dots.len().min(2).saturating_sub(1)).copied().unwrap_or((xr[0], 0.0))
                } else {
                    shown_base.get(shown_base.len() * 3 / 4).copied().unwrap_or((xr[0], 0.0))
                };
                let at = p.at(x, y);
                labels.push(Label::new(at + Vec2::new(0.0, -6.0), Align2::CENTER_BOTTOM, r"the base $h(x)$, to its own scale", BASE).or(at + Vec2::new(0.0, 6.0), Align2::CENTER_TOP).key("base"));
            }
            if sample_on {
                let name = format!(r"the sample: {} values, average $\bar T = {}$", num_count(self.sample.len()), num_sig(self.tbar, 3));
                labels.push(Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, name, DATA).key("sample"));
            } else if self.mode == Mode::Fit && m.dim() == 1 {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, r"no sample: $\bar T$ set by hand", DATA).key("sample"));
            }
        }
        self.place(f, L_MEMBER, p.rect, small, labels);
    }

    /// How tall the member's chart is, for a peak that needs `need`: a round number (1,
    /// 1.5, 2, 3, 4, 6 or 8 times a power of ten) kept while the peak stays between 0.4
    /// and 1 of it, so that the axis changes seldom and glides when it does; and while the
    /// film of the first experiment is on, fixed, so that the density is seen to flatten.
    fn chart_top(&mut self, need: f64) -> f64 {
        if self.sweeping {
            return SWEEP_TOP;
        }
        let t = self.member_top;
        if !(t > 0.0 && need <= t && need >= 0.4 * t) {
            let k = 10f64.powf(need.max(1e-6).log10().floor());
            self.member_top = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0].iter().map(|l| l * k).find(|v| *v >= need).unwrap_or(10.0 * k);
        }
        self.member_top
    }

    /// The statistic under the member's chart, each part to its own scale, on the same
    /// range of x.
    fn draw_strip(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.member;
        let non = self.mode == Mode::NonMember;
        let xr = if non { NON_X } else { m.x_range() };
        let range = self.look.range("strip", [xr, [-1.25, 1.25]]);
        let p = Plot::new(lay.strip, range[0], range[1]);
        if p.tiny() {
            return;
        }
        let small = lay.small;
        p.backing(f, 34.0, 8.0, 22.0, 10.0);
        let words = match (non, m.dim(), lay.narrow) {
            (true, _, _) => r"the bell's statistic, $T(x) = x$; the Cauchy has no smooth statistic of a fixed size",
            (false, 1, false) => r"the statistic $T(x)$, to its own scale: raising $\eta$ moves weight to where $T(x)$ is large",
            (false, 1, true) => r"the statistic $T(x)$: raising $\eta$ moves weight to where it is large",
            (false, _, false) => r"the statistics, each to its own scale: raising $\eta_i$ moves weight to where $T_i(x)$ is large",
            (false, _, true) => r"the statistics: raising $\eta_i$ moves weight to where $T_i$ is large",
        };
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 12.0), words, small, pal::DIM, Align2::LEFT_CENTER);
        p.hline(f, AXES, 0.0, 1.0, pal::DIM.a(0.5), false);
        let scale = if non { [NON_X[1], 1.0] } else { m.stat_scale() };
        let dims = if non { 1 } else { m.dim() };
        let colors = [STAT, STAT.mix(pal::TEXT, 0.45)];
        let stat = |c: usize, x: f64| -> f64 {
            if non {
                return x / scale[0];
            }
            m.family().statistic(x).get(c).copied().unwrap_or(f64::NAN) / scale[c]
        };
        let names = if non { ["$T(x) = x$", ""] } else { m.stat_names() };
        let mut labels = Vec::new();
        let keep = [xr, [-1.25, 1.25]];
        let discrete = m.discrete() && !non;
        let mut dots: Vec<(f64, f64)> = Vec::new();
        for c in 0..2 {
            let on = c < dims;
            let pts: Vec<(f64, f64)> = across(xr, CURVE_N).map(|x| (x, if on && !discrete { stat(c, x) } else { 0.0 })).collect();
            let shown = self.look.shape(if c == 0 { "stat0" } else { "stat1" }, &pts, keep);
            let seen = self.look.point(if c == 0 { "stat0-seen" } else { "stat1-seen" }, (if on && !discrete { 1.0 } else { 0.0 }, 0.0), [[0.0, 1.0], [0.0, 1.0]]).0;
            p.path_even(f, STAT_LINE, shown.clone(), 240, 2.0, colors[c].a(seen as f32));
            if on && discrete {
                dots.extend(whole_numbers(xr).map(|k| (k as f64 + if c == 1 { 0.12 } else { 0.0 }, stat(c, k as f64))));
            }
            if on {
                // (named in the corner, one under the other)
                let at = Vec2::new(p.rect.0.x + 4.0, p.rect.0.y + 2.0 + c as f32 * (small + 8.0));
                labels.push(Label::new(at, Align2::LEFT_TOP, names[c], colors[c]).key(("stat", c as u32)));
            }
        }
        // (dots of the two statistics apart, the second a little to the right)
        let placed: Vec<(Vec3, Color)> = dots
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                let at = p.at(x, y);
                let inside = at.is_finite() && plot::within(at, p.rect, 0.5);
                let c = if discrete && dims == 2 && i >= whole_numbers(xr).count() { colors[1] } else { colors[0] };
                // (one beyond the chart pressed against its edge, unseen: dots that come in
                // as the range glides do not leap from a corner)
                let at = if at.is_finite() { at.max(p.rect.0).min(p.rect.1) } else { p.rect.0 };
                (f.hud(at), if inside { c } else { Color::CLEAR })
            })
            .collect();
        let batch = plot::dot_batch(f, D_STAT);
        for (at, c) in placed {
            batch.push(at, 6.0, c);
        }
        self.place(f, L_STRIP, p.rect, small, labels);
    }
}

/// The standard bell's density.
fn st_normal(z: f64) -> f64 {
    crate::math::stats::normal_pdf(z)
}

// ----- the charts on the right: one natural parameter ------------------------------------------

impl ExpFamilyScene {
    /// Shade where there is no member (A is infinite) beyond the member's walls, with a
    /// line at each wall; `axes` says along which of the chart's axes the natural
    /// parameters lie (x only, or x and y).
    fn walls(&self, f: &mut Frame, p: &Plot, both: bool, size: f32) -> Vec<Label> {
        let m = self.member;
        let (min, max) = p.rect;
        let mut labels = Vec::new();
        for (axis, wall) in m.walls().into_iter().enumerate() {
            let Some((w, above)) = wall else { continue };
            if axis == 1 && !both {
                continue;
            }
            let (from, to) = if axis == 0 {
                let x = p.px_x(w).max(min.x).min(max.x);
                if above {
                    (Vec2::new(x, min.y), max)
                } else {
                    (min, Vec2::new(x, max.y))
                }
            } else {
                let y = p.px_y(w).max(min.y).min(max.y);
                if above {
                    (min, Vec2::new(max.x, y))
                } else {
                    (Vec2::new(min.x, y), max)
                }
            };
            if to.x - from.x > 1.0 && to.y - from.y > 1.0 {
                plot::fill(f, (from, to), WALL.a(0.06));
                let (at, align) = if axis == 0 { (Vec2::new(0.5 * (from.x + to.x), min.y + 6.0), Align2::CENTER_TOP) } else { (Vec2::new(max.x - 8.0, 0.5 * (from.y + to.y)), Align2::RIGHT_CENTER) };
                let long = r"no member: $A = \infty$";
                let room = if axis == 0 { to.x - from.x } else { to.x - from.x - 16.0 };
                let words = if f.text_size(long, size).x + 16.0 < room { long } else { r"$A = \infty$" };
                labels.push(Label::new(at, align, words, WALL).key(("wall", axis as u32)));
            }
            if axis == 0 {
                p.vline(f, WALLS, w, 1.2, WALL.a(0.6), false);
            } else {
                p.hline(f, WALLS, w, 1.2, WALL.a(0.6), false);
            }
        }
        labels
    }

    /// A's chart for a member with one parameter: its backing, title, walls, the curve
    /// (drawn as far as η while the film plays) and its axes. The plot, for what the
    /// view adds.
    fn a_chart(&mut self, f: &mut Frame, lay: &Layout, title: &str, ar: [f64; 2]) -> Option<(Plot, Vec<Label>)> {
        let m = self.member;
        let er = m.eta_range()[0];
        let keep = [er, ar];
        let range = self.look.range("upper", keep);
        let p = Plot::new(lay.upper, range[0], range[1]);
        if p.tiny() {
            return None;
        }
        p.backing(f, 34.0, 30.0, 40.0, 10.0);
        f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
        let walls = self.walls(f, &p, false, lay.small);
        let pts: Vec<(f64, f64)> = across(er, CURVE_N).map(|e| (e, a_of(m, &[e, 0.0]))).collect();
        let shown = self.look.shape("a-curve", &pts, keep);
        let upto = if self.sweeping { (self.sweep_reach() - er[0]) / (er[1] - er[0]) * (CURVE_N - 1) as f64 } else { f64::INFINITY };
        p.reveal(f, A_LINE, &shown, upto, false, 300, 2.2, NORMALISER);
        self.look.axes[2].x(f, &p, er, r"$\eta$", lay.small);
        self.look.axes[3].y(f, &p, ar, "", lay.small);
        // (named where it leaves the chart, or at its right end)
        let mut labels = walls;
        if let Some(&(x, y)) = shown.get(CURVE_N / 8).filter(|_| upto >= (CURVE_N / 8) as f64) {
            let at = p.at(x, y);
            labels.push(Label::new(at + Vec2::new(0.0, -8.0), Align2::CENTER_BOTTOM, r"$A(\eta)$", NORMALISER).or(at + Vec2::new(0.0, 8.0), Align2::CENTER_TOP).key("A"));
        }
        Some((p, labels))
    }

    /// The chart of the mean of T against η, for a member with one parameter: backing,
    /// title, walls, the curve, the axes.
    fn mean_chart(&mut self, f: &mut Frame, lay: &Layout, title: &str) -> Option<(Plot, Vec<Label>)> {
        let m = self.member;
        let er = m.eta_range()[0];
        let mr = self.mean_chart_range();
        let keep = [er, mr];
        let range = self.look.range("lower", keep);
        let q = Plot::new(lay.lower, range[0], range[1]);
        if q.tiny() {
            return None;
        }
        q.backing(f, 34.0, 30.0, 40.0, 10.0);
        f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
        let walls = self.walls(f, &q, false, lay.small);
        let pts: Vec<(f64, f64)> = across(er, CURVE_N).map(|e| (e, mean1(m, e))).collect();
        let shown = self.look.shape("mean-curve", &pts, keep);
        q.path_even(f, MEAN_LINE, shown, 300, 2.2, STAT);
        self.look.axes[4].x(f, &q, er, r"$\eta$", lay.small);
        self.look.axes[5].y(f, &q, mr, "", lay.small);
        Some((q, walls))
    }

    /// The title of the chart of the mean, by member.
    fn mean_title(&self, narrow: bool) -> &'static str {
        match (self.member, narrow) {
            (Member::Coin, false) => r"the mean coordinate $\mu = A'(\eta) = p$: the logistic curve",
            (Member::Coin, true) => r"$\mu = A'(\eta) = p$: the logistic curve",
            (Member::Poisson, false) => r"the mean coordinate $\mu = A'(\eta) = e^{\eta}$: the same curve as $A$",
            (Member::Poisson, true) => r"$\mu = A'(\eta) = e^{\eta}$, the same as $A$",
            (_, false) => r"the mean coordinate $\mu = A'(\eta) = E[T(x)]$",
            (_, true) => r"$\mu = A'(\eta) = E[T(x)]$",
        }
    }

    /// The title of A's chart.
    fn a_title(&self, narrow: bool) -> &'static str {
        match (self.member.discrete(), narrow) {
            (true, false) => r"the normaliser $A(\eta) = \ln \sum_x h(x)\, e^{\eta T(x)}$",
            (false, false) => r"the normaliser $A(\eta) = \ln \int h(x)\, e^{\eta T(x)}\, dx$",
            (_, true) => r"the normaliser $A(\eta)$",
        }
    }

    /// A handle on a chart at `at` (the chart's units): where it is drawn (the chart's
    /// units), gliding there on the screen, and where the pointer has taken it while it
    /// is dragged. The screen place is kept by `slot`, not by what the handle stands for,
    /// so that the first handle of one view glides to where the first of the next is.
    fn grip(&mut self, f: &mut Frame, p: &Plot, id: u32, slot: &'static str, at: (f64, f64), color: Color) -> ((f64, f64), Option<(f64, f64)>) {
        let target = p.at(at.0, at.1);
        let target = if target.is_finite() { target.max(p.rect.0).min(p.rect.1) } else { p.rect.0 };
        let s = self.look.screen(slot, target);
        let shown = (p.x_at(s.x), p.y_at(s.y));
        (shown, p.handle(f, id, shown.0, shown.1, color))
    }

    /// Take η from a handle dragged to x.
    fn drag_eta(&mut self, x: f64) {
        let [lim, _] = self.member.eta_limits();
        self.eta[0] = x.max(lim[0]).min(lim[1]);
        self.take_hold();
        self.dragging = true;
    }

    fn draw_normaliser(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.member;
        let e = self.eta[0];
        let (a, mu, v) = (a_of(m, &[e, 0.0]), mean1(m, e), var1(m, e));
        let er = m.eta_range()[0];
        let ar = self.a_chart_range();
        let small = lay.small;
        let title = self.a_title(lay.narrow);
        if let Some((p, walls)) = self.a_chart(f, lay, title, ar) {
            let keep = [er, ar];
            let tangent = self.look.shape("tangent", &[(er[0], a + mu * (er[0] - e)), (er[1], a + mu * (er[1] - e))], keep);
            p.path_even(f, TANGENTS, tangent.clone(), 60, 1.8, STAT);
            let w = 0.22 * (er[1] - er[0]);
            let parabola: Vec<(f64, f64)> = across([e - w, e + w], 61).map(|t| (t, a + mu * (t - e) + 0.5 * v * (t - e) * (t - e))).collect();
            let parabola = self.look.shape("parabola", &parabola, keep);
            p.path_even(f, TANGENTS, parabola.clone(), 120, 1.6, CURVE);
            let (at, dragged) = self.grip(f, &p, H_ETA, "handle-a", (e, a), MEMBER);
            p.path_even(f, GUIDES, [(at.0, p.y[0]), at], 20, 1.0, MEMBER.a(0.45));
            if let Some((x, _)) = dragged {
                self.drag_eta(x);
            }
            // the labels: the point, the tangent's slope, the curvature
            let pt = p.at(at.0, at.1);
            let mut labels = walls;
            labels.push(
                Label::new(pt + Vec2::new(-12.0, -10.0), Align2::RIGHT_BOTTOM, format!(r"$\eta = {}$, $A(\eta) = {}$", num_sig(e, 3), num_sig(a, 3)), MEMBER)
                    .or(pt + Vec2::new(12.0, 10.0), Align2::LEFT_TOP)
                    .key("point"),
            );
            let t_at = tangent_point(&p, &tangent, 0.82);
            labels.push(
                Label::new(t_at + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, if lay.narrow { format!(r"slope: $E[T] = {}$", num_sig(mu, 3)) } else { format!(r"slope $A'(\eta) = {}$: the mean of $T$", num_sig(mu, 3)) }, STAT)
                    .or(t_at + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM)
                    .leader(t_at)
                    .key("slope"),
            );
            let end = parabola.last().copied().unwrap_or(at);
            let c_at = p.at(end.0, end.1).max(p.rect.0).min(p.rect.1);
            labels.push(
                Label::new(c_at + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, if lay.narrow { format!(r"curvature: $\operatorname{{Var}} T = {}$", num_sig(v, 3)) } else { format!(r"curvature $A''(\eta) = {}$: the variance of $T$", num_sig(v, 3)) }, CURVE)
                    .or(c_at + Vec2::new(-4.0, -2.0), Align2::RIGHT_BOTTOM)
                    .leader(c_at)
                    .key("curvature"),
            );
            self.place(f, L_UPPER, p.rect, small, labels);
        }
        let title = self.mean_title(lay.narrow);
        if let Some((q, walls)) = self.mean_chart(f, lay, title) {
            let mr = self.mean_chart_range();
            let keep = [er, mr];
            let (at, dragged) = self.grip(f, &q, H_MEAN, "handle-b", (e, mu), MEMBER);
            q.path_even(f, GUIDES, [(q.x[0], at.1), at], 30, 1.0, STAT.a(0.5));
            let w = 0.1 * (er[1] - er[0]);
            let slope = self.look.shape("mean-slope", &[(e - w, mu - v * w), (e + w, mu + v * w)], keep);
            q.path_even(f, TANGENTS, slope, 40, 2.0, CURVE);
            if let Some((_, y)) = dragged {
                if let Some(x) = eta_of_mean(m, y) {
                    self.drag_eta(x);
                }
                self.dragging = true;
            }
            let pt = q.at(at.0, at.1);
            let left = Vec2::new(q.rect.0.x, pt.y);
            let mut labels = walls;
            labels.push(Label::new(left + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, format!(r"$\mu = {}$", num_sig(mu, 3)), STAT).or(left + Vec2::new(6.0, 4.0), Align2::LEFT_TOP).key("mu"));
            labels.push(Label::new(pt + Vec2::new(12.0, 8.0), Align2::LEFT_TOP, r"its slope: $A''(\eta)$ again", CURVE).or(pt + Vec2::new(-12.0, -8.0), Align2::RIGHT_BOTTOM).key("slope"));
            self.place(f, L_LOWER, q.rect, small, labels);
        }
    }

    fn draw_fit(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.member;
        let tb = self.tbar;
        let fit = self.fitted();
        let er = m.eta_range()[0];
        // (room below A for the gap, which is negative away from its top)
        let ar = self.a_chart_range();
        let ar = [ar[0] - 0.55 * (ar[1] - ar[0]), ar[1]];
        let keep = [er, ar];
        let small = lay.small;
        let title = if lay.narrow { r"the line $\eta \bar T$ against $A(\eta)$" } else { r"the line $\eta \bar T$ against $A(\eta)$: their gap is the log-likelihood over $n$" };
        if let Some((p, walls)) = self.a_chart(f, lay, title, ar) {
            let line = self.look.shape("fit-line", &[(er[0], er[0] * tb), (er[1], er[1] * tb)], keep);
            p.path_even(f, TANGENTS, line.clone(), 60, 2.0, DATA);
            // the gap as a curve of its own: highest at the fit
            let gap: Vec<(f64, f64)> = across(er, CURVE_N).map(|t| (t, loglik_per_value(m, t, tb))).collect();
            let gap = self.look.shape("fit-gap-curve", &gap, keep);
            p.path_even(f, GAP_CURVE, gap.clone(), 300, 2.0, ESTIMATE);
            let mut labels = walls;
            match fit {
                Some(eh) => {
                    let (ah, lh) = (a_of(m, &[eh, 0.0]), loglik_per_value(m, eh, tb));
                    let parallel = self.look.shape("fit-tangent", &[(er[0], ah + tb * (er[0] - eh)), (er[1], ah + tb * (er[1] - eh))], keep);
                    p.path_even(f, TANGENTS, parallel, 60, 1.2, ESTIMATE.a(0.6));
                    let bar = self.look.shape("fit-gap", &[(eh, ah), (eh, eh * tb)], keep);
                    p.path_even(f, GAPS, bar, 30, 2.6, ESTIMATE);
                    let top = self.look.point("fit-top", (eh, lh), keep);
                    p.dots(f, D_POINTS, &[top], 9.0, ESTIMATE);
                    p.path_even(f, GUIDES, [(top.0, p.y[0]), top], 20, 1.0, ESTIMATE.a(0.45));
                    let at = p.at(top.0, top.1);
                    labels.push(
                        Label::new(at + Vec2::new(10.0, 6.0), Align2::LEFT_TOP, format!(r"the gap $\eta \bar T - A(\eta)$: highest, {}, at $\hat\eta = {}$", num_sig(lh, 3), num_sig(eh, 3)), ESTIMATE)
                            .or(at + Vec2::new(-10.0, 6.0), Align2::RIGHT_TOP)
                            .key("gap"),
                    );
                }
                None => {
                    let side = if tb <= mean_space(m)[0] { r"$\eta \to -\infty$" } else { r"$\eta \to \infty$" };
                    labels.push(
                        Label::new(Vec2::new(p.rect.0.x + 8.0, p.rect.0.y + 6.0), Align2::LEFT_TOP, format!(r"$\bar T = {}$, an end: the gap keeps rising as {}, and has no top", num_sig(tb, 3), side), ESTIMATE)
                            .key("gap"),
                    );
                }
            }
            if let (_, Some((x, _))) = self.grip(f, &p, H_ETA, "handle-a", (self.eta[0], a_of(m, &self.eta[..1])), MEMBER) {
                self.drag_eta(x);
                self.sample.clear();
            }
            let l_at = tangent_point(&p, &line, 0.9);
            labels.push(Label::new(l_at + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, r"$\eta \bar T$", DATA).or(l_at + Vec2::new(6.0, 6.0), Align2::LEFT_TOP).leader(l_at).key("line"));
            self.place(f, L_UPPER, p.rect, small, labels);
        }
        let title = if lay.narrow { r"across from $\bar T$, down to $\hat\eta$" } else { r"$A'(\hat\eta) = \bar T$: across from $\bar T$ to the curve, and down to $\hat\eta$" };
        if let Some((q, walls)) = self.mean_chart(f, lay, title) {
            let mr = self.mean_chart_range();
            let keep = [er, mr];
            let foot = fit.unwrap_or(if tb <= mean_space(m)[0] { er[0] } else { er[1] });
            let across_line = self.look.shape("fit-across", &[(er[0], tb), (foot, tb)], keep);
            q.path_even(f, GUIDES, across_line, 40, 1.6, DATA);
            let down = self.look.shape("fit-down", &[(foot, tb), (foot, mr[0])], keep);
            let seen = if fit.is_some() { 1.0 } else { 0.0 };
            q.path_even(f, GAPS, down, 30, 1.6, ESTIMATE.a(seen));
            let (handle, dragged) = self.grip(f, &q, H_TBAR, "handle-b", (er[0], tb), DATA);
            if let Some((_, y)) = dragged {
                let [lo, hi] = self.tbar_limits();
                self.tbar = y.max(lo).min(hi);
                self.sample.clear();
                self.dragging = true;
            }
            let pt = q.at(handle.0, handle.1);
            let mut labels = walls;
            labels.push(Label::new(pt + Vec2::new(12.0, -4.0), Align2::LEFT_BOTTOM, format!(r"$\bar T = {}$", num_sig(tb, 3)), DATA).or(pt + Vec2::new(12.0, 4.0), Align2::LEFT_TOP).key("tbar"));
            if let Some(eh) = fit {
                let bottom = q.at(eh, q.y[0]);
                labels.push(
                    Label::new(bottom + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$\hat\eta = {}$: {}", num_sig(eh, 3), m.usual_text(&[eh])), ESTIMATE)
                        .or(bottom + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM)
                        .key("fit"),
                );
            }
            self.place(f, L_LOWER, q.rect, small, labels);
        }
    }

    fn draw_distance(&mut self, f: &mut Frame, lay: &Layout) {
        let m = self.member;
        let (e1, e2) = (self.eta[0], self.eta2);
        let (a1, a2) = (a_of(m, &[e1, 0.0]), a_of(m, &[e2, 0.0]));
        let (mu1, mu2, v1) = (mean1(m, e1), mean1(m, e2), var1(m, e1));
        let (d12, d21) = (divergence(m, e1, e2), divergence(m, e2, e1));
        let er = m.eta_range()[0];
        let ar = self.a_chart_range();
        let keep = [er, ar];
        let small = lay.small;
        let title = if lay.narrow { "the divergence as a gap under a tangent" } else { r"the divergence: the gap between $A$ and the tangent at $P$, at $Q$" };
        if let Some((p, walls)) = self.a_chart(f, lay, title, ar) {
            let tan1 = self.look.shape("tangent", &[(er[0], a1 + mu1 * (er[0] - e1)), (er[1], a1 + mu1 * (er[1] - e1))], keep);
            p.path_even(f, TANGENTS, tan1.clone(), 60, 1.8, STAT);
            let tan2 = self.look.shape("tangent-q", &[(er[0], a2 + mu2 * (er[0] - e2)), (er[1], a2 + mu2 * (er[1] - e2))], keep);
            p.path_even(f, TANGENTS, tan2, 60, 1.2, SECOND.a(0.7));
            let gap = self.look.shape("gap-pq", &[(e2, a1 + mu1 * (e2 - e1)), (e2, a2)], keep);
            p.path_even(f, GAPS, gap.clone(), 30, 3.0, GAP);
            let back = self.look.shape("gap-qp", &[(e1, a2 + mu2 * (e1 - e2)), (e1, a1)], keep);
            p.path_even(f, GAPS, back.clone(), 30, 2.0, GAP.a(0.55));
            let (pa, dragged) = self.grip(f, &p, H_ETA, "handle-a", (e1, a1), MEMBER);
            if let Some((x, _)) = dragged {
                self.drag_eta(x);
            }
            let (qa, dragged) = self.grip(f, &p, H_ETA2, "handle-b", (e2, a2), SECOND);
            if let Some((x, _)) = dragged {
                let [lim, _] = m.eta_limits();
                self.eta2 = x.max(lim[0]).min(lim[1]);
                self.dragging = true;
            }
            let mid = |g: &[(f64, f64)]| {
                let (s, t) = (g[0], g.get(1).copied().unwrap_or(g[0]));
                p.at(s.0, 0.5 * (s.1 + t.1))
            };
            let (g1, g2) = (mid(&gap), mid(&back));
            let right = e2 >= e1;
            let (out, align, other) = if right { (Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, Align2::RIGHT_CENTER) } else { (Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER, Align2::LEFT_CENTER) };
            let mut labels = walls;
            labels.extend([
                Label::new(g1 + out, align, format!(r"$D(P \,\|\, Q) = {}$", num_sig(d12, 3)), GAP).or(g1 - out, other).key("pq"),
                Label::new(g2 - out, other, format!(r"$D(Q \,\|\, P) = {}$", num_sig(d21, 3)), GAP.mix(pal::TEXT, 0.3)).or(g2 + out, align).key("qp"),
                Label::new(p.at(pa.0, pa.1) + Vec2::new(-10.0, -10.0), Align2::RIGHT_BOTTOM, "$P$", MEMBER).or(p.at(pa.0, pa.1) + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM).key("P"),
                Label::new(p.at(qa.0, qa.1) + Vec2::new(-10.0, -10.0), Align2::RIGHT_BOTTOM, "$Q$", SECOND).or(p.at(qa.0, qa.1) + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM).key("Q"),
            ]);
            self.place(f, L_UPPER, p.rect, small, labels);
        }
        // below: the divergence from P to every member, against the parabola
        let half = |t: f64| 0.5 * v1 * (t - e1) * (t - e1);
        let top = (1.7 * d12.max(half(e2)).max(d21)).max(0.05);
        let range = self.look.range("lower", [er, [0.0, top]]);
        let q = Plot::new(lay.lower, range[0], range[1]);
        if q.tiny() {
            return;
        }
        q.backing(f, 34.0, 30.0, 40.0, 10.0);
        let title = if lay.narrow { r"$D(P \,\|\, \cdot)$ and $\tfrac12 A''(\eta_P)\,\delta^2$" } else { r"from $P$ to each member: $D(P \,\|\, \cdot)$, and $\tfrac12 A''(\eta_P)\,(\eta - \eta_P)^2$" };
        f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
        let mut labels = self.walls(f, &q, false, small);
        let keep = [er, [0.0, top]];
        let kl: Vec<(f64, f64)> = across(er, CURVE_N).map(|t| (t, divergence(m, e1, t))).collect();
        let kl = self.look.shape("mean-curve", &kl, keep);
        q.path_even(f, MEAN_LINE, kl, 300, 2.2, GAP);
        let par: Vec<(f64, f64)> = across(er, CURVE_N).map(|t| (t, half(t))).collect();
        let par = self.look.shape("half-parabola", &par, keep);
        q.path_even(f, TANGENTS, par, 300, 1.6, CURVE);
        let guide = self.look.shape("q-guide", &[(e2, 0.0), (e2, d12.max(half(e2)))], keep);
        q.path_even(f, GUIDES, guide, 20, 1.0, SECOND.a(0.6));
        let dots = [(e2, d12), (e2, half(e2))];
        let shown: Vec<(f64, f64)> = dots.iter().enumerate().map(|(i, &d)| self.look.point(if i == 0 { "kl-dot" } else { "half-dot" }, d, keep)).collect();
        q.dots(f, D_POINTS, &shown[..1], 8.0, GAP);
        q.dots(f, D_SECOND, &shown[1..], 7.0, CURVE);
        self.look.axes[4].x(f, &q, er, r"$\eta$", small);
        self.look.axes[5].y(f, &q, [0.0, top], "nats", small);
        let (k_at, h_at) = (q.at(shown[0].0, shown[0].1), q.at(shown[1].0, shown[1].1));
        labels.extend([
            Label::new(k_at + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, val(d12, 3), GAP).or(k_at + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM).key("kl"),
            Label::new(h_at + Vec2::new(10.0, 6.0), Align2::LEFT_TOP, val(half(e2), 3), CURVE).or(h_at + Vec2::new(-10.0, 6.0), Align2::RIGHT_TOP).key("half"),
        ]);
        self.place(f, L_LOWER, q.rect, small, labels);
    }
}

/// A point on a line drawn across a chart (its first and last points), a share of the
/// way along its seen part: where to name it.
fn tangent_point(p: &Plot, line: &[(f64, f64)], share: f64) -> Vec2 {
    let (a, b) = (line.first().copied().unwrap_or((0.0, 0.0)), line.last().copied().unwrap_or((0.0, 0.0)));
    let (pa, pb) = (p.at(a.0, a.1), p.at(b.0, b.1));
    // the part inside the chart
    let pts = plot::clip(&[pa, pb], p.rect);
    let inside: Vec<Vec2> = pts.into_iter().filter(|q| q.is_finite()).collect();
    match inside[..] {
        [s, t, ..] => s.lerp(t, share as f32),
        _ => p.rect.0.lerp(p.rect.1, 0.5),
    }
}

// ----- two natural parameters, and the non-member ---------------------------------------------------

impl ExpFamilyScene {
    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let Some(plane) = self.plane.take() else { return };
        self.draw_plane_with(f, lay, &plane);
        self.plane = Some(plane);
    }

    fn draw_plane_with(&mut self, f: &mut Frame, lay: &Layout, plane: &Plane) {
        let m = self.member;
        let [r1, r2] = m.eta_range();
        let e = self.eta;
        let small = lay.small;
        let keep = [r1, r2];
        let range = self.look.range("upper", keep);
        let p = Plot::new(lay.upper, range[0], range[1]);
        if !p.tiny() {
            p.backing(f, 34.0, 30.0, 40.0, 10.0);
            let title = if lay.narrow {
                format!(r"$A(\eta_1, \eta_2)$ from above: a line every {}", num_short(plane.step, 3))
            } else {
                format!(r"the normaliser $A(\eta_1, \eta_2)$ seen from above: a contour line every {}", num_short(plane.step, 3))
            };
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
            if self.mode != Mode::Normaliser {
                f.text_px(
                    Vec2::new(p.rect.0.x + 6.0, p.rect.1.y - 6.0),
                    "fitting and distance are drawn for one natural parameter",
                    small,
                    pal::DIM,
                    Align2::LEFT_BOTTOM,
                );
            }
            let walls = self.walls(f, &p, true, small);
            // (every piece in every frame, those beyond the chart unseen and pressed
            // against its edge, so that the batch keeps its count while the chart's range
            // glides)
            for (_, pieces) in &plane.lines {
                for [a, b] in pieces {
                    let (pa, pb) = (p.at(a.0, a.1), p.at(b.0, b.1));
                    let seen = plot::within(pa, p.rect, 0.5) && plot::within(pb, p.rect, 0.5);
                    let press = |v: Vec2| if v.is_finite() { v.max(p.rect.0).min(p.rect.1) } else { p.rect.0 };
                    plot::line_of(f, CONTOURS, press(pa), press(pb), 1.0, if seen { NORMALISER.a(0.3) } else { Color::CLEAR });
                }
            }
            self.look.axes[2].x(f, &p, r1, r"$\eta_1$", small);
            self.look.axes[3].y(f, &p, r2, r"$\eta_2$", small);
            let (at, dragged) = self.grip(f, &p, H_PLANE, "handle-a", (e[0], e[1]), MEMBER);
            if let Some((x, y)) = dragged {
                let [l1, l2] = m.eta_limits();
                self.eta = [x.max(l1[0]).min(l1[1]), y.max(l2[0]).min(l2[1])];
                self.dragging = true;
            }
            let pt = p.at(at.0, at.1);
            let mut labels = walls;
            labels.push(
                Label::new(pt + Vec2::new(12.0, -8.0), Align2::LEFT_BOTTOM, format!(r"$\eta = {}$, $A(\eta) = {}$", tuple(&e, 2), num_sig(a_of(m, &e), 3)), MEMBER)
                    .or(pt + Vec2::new(-12.0, -8.0), Align2::RIGHT_BOTTOM)
                    .key("point"),
            );
            self.place(f, L_UPPER, p.rect, small, labels);
        }
        // the members by their means
        let keep = [plane.mean_x, plane.mean_y];
        let range = self.look.range("lower", keep);
        let q = Plot::new(lay.lower, range[0], range[1]);
        if q.tiny() {
            return;
        }
        q.backing(f, 34.0, 30.0, 40.0, 10.0);
        let (title, names) = match m {
            Member::Bell => (r"the same members by their means, $\nabla A(\eta) = (E[x], E[x^2])$", ["$E[x]$", "$E[x^2]$"]),
            Member::Gamma => (r"the same members by their means, $\nabla A(\eta) = (E[\ln x], E[x])$", [r"$E[\ln x]$", "$E[x]$"]),
            Member::Beta => (r"the same members by their means, $\nabla A(\eta) = (E[\ln x], E[\ln(1 - x)])$", [r"$E[\ln x]$", r"$E[\ln(1 - x)]$"]),
            _ => (r"the same members by their means: $\nabla A(\eta) = (p_\mathrm{A}, p_\mathrm{B})$, the softmax", [r"$p_\mathrm{A}$", r"$p_\mathrm{B}$"]),
        };
        let title = if lay.narrow { r"the same members by their means $\nabla A(\eta)$" } else { title };
        f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
        for line in &plane.grid {
            q.path_even(f, GRID, line.iter().copied(), 120, 1.0, NORMALISER.a(0.22));
        }
        q.path_even(f, GRID, plane.path.iter().copied(), 240, 2.0, STAT);
        self.look.axes[4].x(f, &q, plane.mean_x, names[0], small);
        self.look.axes[5].y(f, &q, plane.mean_y, names[1], small);
        let mu = to_pair(&mean_of(m, &e));
        let at = self.look.point("mean-dot", mu, keep);
        q.dots(f, D_POINTS, &[at], 11.0, MEMBER);
        let pt = q.at(at.0, at.1);
        // (the path named near its middle, inside the chart)
        let mid = plane.path.iter().map(|&(x, y)| q.at(x, y)).filter(|s| plot::within(*s, q.rect, -4.0)).nth(if m == Member::ThreeWay { 0 } else { 6 });
        let mut labels = vec![Label::new(pt + Vec2::new(12.0, -8.0), Align2::LEFT_BOTTOM, format!(r"$\nabla A(\eta) = {}$", tuple(&[mu.0, mu.1], 2)), MEMBER)
            .or(pt + Vec2::new(-12.0, -8.0), Align2::RIGHT_BOTTOM)
            .key("point")];
        if let Some(s) = mid {
            let words = match m {
                Member::ThreeWay => r"the values of $T$: the corners, each outcome certain",
                Member::Beta => r"the path of $T(x)$ itself: every member's means lie below it",
                _ => r"the path of $T(x)$ itself: every member's means lie above it",
            };
            labels.push(Label::new(s + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, words, STAT).or(s + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).leader(s).key("path"));
        }
        self.place(f, L_LOWER, q.rect, small, labels);
    }

    fn draw_non_member(&mut self, f: &mut Frame, lay: &Layout) {
        let t = self.theta;
        let small = lay.small;
        for (upper, rect) in [(true, lay.upper), (false, lay.lower)] {
            let yr = if upper { [-8.0, 8.0] } else { [-3.2, 3.2] };
            let keep = [NON_X, yr];
            let range = self.look.range(if upper { "upper" } else { "lower" }, keep);
            let p = Plot::new(rect, range[0], range[1]);
            if p.tiny() {
                continue;
            }
            p.backing(f, 34.0, 30.0, 40.0, 10.0);
            let title = match (upper, lay.narrow) {
                (true, false) => r"a member, the bell: $\ln f(x \mid \theta) - \ln f(x \mid 0) = \theta x - \theta^2/2$",
                (true, true) => r"the bell: $\theta x - \theta^2/2$",
                (false, false) => r"not one, the Cauchy: $\ln f(x \mid \theta) - \ln f(x \mid 0) = \ln\frac{1 + x^2}{1 + (x - \theta)^2}$",
                (false, true) => r"the Cauchy: $\ln\frac{1 + x^2}{1 + (x - \theta)^2}$",
            };
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 30.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
            p.hline(f, AXES, 0.0, 1.0, pal::DIM.a(0.4), false);
            let g = |th: f64, x: f64| if upper { bell_ratio(th, x) } else { cauchy_ratio(th, x) };
            let color = if upper { MEMBER } else { OTHER };
            for &th in &FAN {
                let pts: Vec<(f64, f64)> = across(NON_X, 121).map(|x| (x, g(th, x))).collect();
                p.path_even(f, FANS, pts, 160, 1.0, color.a(0.25));
            }
            let pts: Vec<(f64, f64)> = across(NON_X, CURVE_N).map(|x| (x, g(t, x))).collect();
            let shown = self.look.shape(if upper { "a-curve" } else { "mean-curve" }, &pts, keep);
            p.path_even(f, if upper { A_LINE } else { MEAN_LINE }, shown, 300, 2.4, color);
            let axes = if upper { 2 } else { 4 };
            self.look.axes[axes].x(f, &p, NON_X, "$x$", small);
            self.look.axes[axes + 1].y(f, &p, yr, "", small);
            let mut labels = Vec::new();
            if upper {
                let x = 0.75 * NON_X[1];
                let at = p.at(x, bell_ratio(t, x).max(yr[0]).min(yr[1]));
                labels.push(
                    Label::new(at + Vec2::new(-8.0, -8.0), Align2::RIGHT_BOTTOM, format!(r"$\theta = {}$: a straight line, slope $\theta$", num_sig(t, 3)), MEMBER)
                        .or(at + Vec2::new(8.0, 8.0), Align2::LEFT_TOP)
                        .leader(at)
                        .key("line"),
                );
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, r"faint: other $\theta$, all straight lines", MEMBER.a(0.7)).key("fan"));
            } else {
                let [top, bottom] = cauchy_extremes(t);
                let ext = [(top, cauchy_ratio(t, top)), (bottom, cauchy_ratio(t, bottom))];
                let shown: Vec<(f64, f64)> = ext.iter().enumerate().map(|(i, &e)| self.look.point(if i == 0 { "hump" } else { "dip" }, e, keep)).collect();
                p.dots(f, D_POINTS, &shown, 8.0, OTHER);
                let (a, b) = (p.at(shown[0].0, shown[0].1), p.at(shown[1].0, shown[1].1));
                labels.push(Label::new(a + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!(r"top at $x = {}$", num_sig(top, 3)), OTHER).or(a + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).key("top"));
                labels.push(Label::new(b + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP, format!(r"bottom at $x = {}$", num_sig(bottom, 3)), OTHER).or(b + Vec2::new(8.0, 6.0), Align2::LEFT_TOP).key("bottom"));
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, r"faint: other $\theta$, each a shape of its own", OTHER.a(0.8)).key("fan"));
            }
            self.place(f, if upper { L_UPPER } else { L_LOWER }, p.rect, small, labels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::laws;
    use crate::math::stats::Dist;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The scene as an experiment sets it up, its film run to the end.
    fn run(k: usize) -> ExpFamilyScene {
        let mut s = ExpFamilyScene::create();
        s.set_up(k);
        for _ in 0..1000 {
            s.advance(1.0 / 60.0);
        }
        s.refresh();
        s
    }

    /// The members with one natural parameter.
    fn ones() -> impl Iterator<Item = Member> {
        Member::ALL.into_iter().filter(|m| m.dim() == 1)
    }

    /// Each member's law as the library has it, at its starting η (None for the
    /// categorical).
    fn law_of(m: Member, eta: &[f64]) -> Option<laws::AnyLaw> {
        m.family().law(&m.family().usual(&eta[..m.dim()]))
    }

    /// A number of points across the draggable region, for a member with one or two
    /// parameters.
    fn etas(m: Member) -> Vec<[f64; 2]> {
        let [l1, l2] = m.eta_limits();
        let mut out = Vec::new();
        for i in 0..=6 {
            for j in 0..=if m.dim() == 2 { 6 } else { 0 } {
                out.push([l1[0] + (l1[1] - l1[0]) * i as f64 / 6.0, l2[0] + (l2[1] - l2[0]) * j as f64 / 6.0]);
            }
        }
        out
    }

    #[test]
    fn each_member_is_its_named_law_and_scipys() {
        // the density from the four parts, h(x) e^{η T(x) − A(η)}, against the named law
        // and against scipy.stats at the members' starting points
        let cases: [(Member, f64, f64); 9] = [
            (Member::Coin, 1.0, 0.8),
            (Member::Binomial, 6.0, 0.248_164_781_709_660_4),
            (Member::Poisson, 3.0, 0.195_366_814_813_164_54),
            (Member::Geometric, 3.0, 0.147),
            (Member::Exponential, 1.0, 0.303_265_329_856_316_7),
            (Member::BellKnown, 0.5, 0.352_065_326_764_299_5),
            (Member::Bell, 0.0, 0.219_695_644_733_861_22),
            (Member::Gamma, 1.5, 0.334_695_240_222_644_74),
            (Member::Beta, 0.3, 1.764),
        ];
        for (m, x, scipy) in cases {
            let e = m.start();
            assert!(close(density(m, &e, x), scipy, 1e-12 * scipy.max(1.0)), "{m:?}: {}", density(m, &e, x));
            let law = law_of(m, &e).unwrap();
            for t in [0.2, 1.0, 2.0, 3.0, 7.0] {
                let t = if m == Member::Beta { t / 8.0 } else { t };
                let want = law.density(t);
                assert!(close(density(m, &e, t), want, 1e-12 * want.max(1.0)), "{m:?} at {t}");
            }
        }
        // the three-way outcome: (0.5, 0.3, 0.2)
        let e = Member::ThreeWay.start();
        for (k, p) in [0.5, 0.3, 0.2].into_iter().enumerate() {
            assert!(close(density(Member::ThreeWay, &e, k as f64), p, 1e-14));
        }
    }

    #[test]
    fn the_slope_of_a_is_the_mean_of_t_and_its_curvature_the_variance() {
        // A′ and A″ (and ∇A, ∇²A) against E[T] and Var T worked out from the law itself, by
        // sums and quadrature, and against differences of A; and every member sums to 1
        for m in Member::ALL {
            if m == Member::ThreeWay {
                continue;
            }
            for e in etas(m) {
                let law = law_of(m, &e).unwrap();
                // (a beta of shapes below 1 is infinite at both ends, and quadrature loses
                // what lies within 1e-16 of the end at 1, as the library says: a few parts
                // in ten million of its total, and of E[ln(1 − x)] a part in a thousand
                // when a shape is below a half. There the differences of A are the check.)
                let sharp = m == Member::Beta && e.iter().any(|v| *v < -0.5);
                let tol = if m == Member::Beta { 1e-5 } else { 1e-7 };
                let total = laws::expect(&law, |_| 1.0);
                assert!(close(total, 1.0, 0.1 * tol), "{m:?} {e:?}: {total}");
                let t = |c: usize| move |x: f64| m.family().statistic(x)[c];
                let mu = mean_of(m, &e);
                let cov = cov_of(m, &e);
                let d = m.dim();
                for c in 0..d {
                    if !sharp {
                        let ex = laws::expect(&law, t(c));
                        assert!(close(mu[c], ex, tol * ex.abs().max(1.0)), "{m:?} {e:?} mean {c}: {} against {ex}", mu[c]);
                    }
                    for c2 in 0..d {
                        if !sharp {
                            let ex2 = laws::expect(&law, |x| (t(c)(x) - mu[c]) * (t(c2)(x) - mu[c2]));
                            assert!(close(cov[c * d + c2], ex2, 10.0 * tol * ex2.abs().max(1.0)), "{m:?} {e:?} cov {c}{c2}: {} against {ex2}", cov[c * d + c2]);
                        }
                        let h = 1e-5;
                        let (mut up, mut down) = (e, e);
                        up[c2] += h;
                        down[c2] -= h;
                        let slope = (mean_of(m, &up)[c] - mean_of(m, &down)[c]) / (2.0 * h);
                        assert!(close(slope, cov[c * d + c2], 1e-5 * slope.abs().max(1.0)), "{m:?} {e:?} cov {c}{c2} by differences");
                    }
                    // and the slope by differences of A itself
                    let h = 1e-5;
                    let mut up = e;
                    let mut down = e;
                    up[c] += h;
                    down[c] -= h;
                    let slope = (a_of(m, &up) - a_of(m, &down)) / (2.0 * h);
                    assert!(close(slope, mu[c], 1e-6 * mu[c].abs().max(1.0)), "{m:?} {e:?} slope {c}");
                }
            }
        }
        // the three-way: its gradient is the softmax, its Hessian diag(p) − p pᵀ
        let m = Member::ThreeWay;
        for e in etas(m) {
            let z = 1.0 + e[0].exp() + e[1].exp();
            let p = [e[0].exp() / z, e[1].exp() / z];
            let mu = mean_of(m, &e);
            assert!(close(mu[0], p[0], 1e-14) && close(mu[1], p[1], 1e-14));
            let c = cov_of(m, &e);
            assert!(close(c[0], p[0] * (1.0 - p[0]), 1e-14) && close(c[1], -p[0] * p[1], 1e-14));
            assert!(close(a_of(m, &e), z.ln(), 1e-13));
        }
    }

    #[test]
    fn a_is_convex_and_the_mean_map_one_to_one() {
        // the variance of T is positive (a positive definite matrix with two), so A curves
        // up and η ↦ μ rises; and the inverse of A′ takes each mean back to its η
        for m in ones() {
            let [lim, _] = m.eta_limits();
            let mut last = f64::NEG_INFINITY;
            for i in 0..=200 {
                let e = lim[0] + (lim[1] - lim[0]) * i as f64 / 200.0;
                assert!(var1(m, e) > 0.0, "{m:?} {e}");
                let mu = mean1(m, e);
                assert!(mu > last, "{m:?}: the mean falls at {e}");
                last = mu;
                let back = eta_of_mean(m, mu).unwrap();
                assert!(close(back, e, 1e-9 * e.abs().max(1.0)), "{m:?}: {e} came back as {back}");
            }
        }
        for m in Member::ALL.into_iter().filter(|m| m.dim() == 2) {
            for e in etas(m) {
                let c = cov_of(m, &e);
                assert!(c[0] > 0.0 && c[0] * c[3] - c[1] * c[2] > 0.0, "{m:?} {e:?}");
            }
            // two members never share their means (on a grid of the draggable region)
            let means: Vec<(f64, f64)> = etas(m).iter().map(|e| to_pair(&mean_of(m, e))).collect();
            for i in 0..means.len() {
                for j in 0..i {
                    let (a, b) = (means[i], means[j]);
                    assert!((a.0 - b.0).abs() + (a.1 - b.1).abs() > 1e-6, "{m:?}");
                }
            }
        }
    }

    #[test]
    fn tilt_a_base() {
        let mut s = ExpFamilyScene::create();
        assert!(s.sweeping && s.film.playing && s.member == Member::Exponential);
        assert_eq!(s.eta[0], SWEEP[0]);
        for _ in 0..1000 {
            s.advance(1.0 / 60.0);
        }
        assert!(!s.film.playing && close(s.eta[0], -0.5, 1e-12));
        // (on the way it came within 0.15 of the wall)
        assert_eq!(SWEEP[1], -0.15);
        let m = Member::Exponential;
        // e^{A(η)} is the area under the tilted base, ∫₀^∞ e^{ηx} dx = 1/(−η)
        for e in [-4.0, -0.5, -0.12] {
            let area = laws::integrate(|x| base(m, x) * (e * x).exp(), 0.0, f64::INFINITY);
            assert!(close(area, -1.0 / e, 1e-10 / -e), "{e}");
            assert!(close(a_of(m, &[e, 0.0]), area.ln(), 1e-10));
        }
        // no member at η ≥ 0, and A climbs without bound towards it
        assert!(a_of(m, &[0.0, 0.0]).is_nan() && a_of(m, &[0.3, 0.0]).is_nan());
        assert!(a_of(m, &[-1e-6, 0.0]) > 13.0);
        // the numbers of the caption at η = −0.5
        let e = s.eta[0];
        assert_eq!(num_sig(mean1(m, e), 3), "2.00");
        assert_eq!(num_sig(var1(m, e), 3), "4.00");
        assert!(close(a_of(m, &[e, 0.0]), std::f64::consts::LN_2, 1e-15));
        let law = law_of(m, &s.eta).unwrap();
        assert_eq!((law.mean(), law.variance()), (Some(2.0), Some(4.0)));
    }

    #[test]
    fn a_coin_log_odds() {
        let s = run(1);
        assert_eq!((s.member, s.mode), (Member::Coin, Mode::Normaliser));
        let m = Member::Coin;
        let e = s.eta[0];
        assert_eq!(num_sig(e, 3), "1.39");
        assert!(close(mean1(m, e), 0.8, 1e-15));
        // odds of 4 to 1, A = ln 5, the variance 0.16, largest (1/4) at η = 0
        assert!(close(e.exp(), 4.0, 1e-14) && close(a_of(m, &[e, 0.0]), 5f64.ln(), 1e-15));
        assert!(close(var1(m, e), 0.16, 1e-15));
        let most = (-500..=500).map(|i| i as f64 / 100.0).map(|t| (t, var1(m, t))).fold((0.0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        assert!(most.0 == 0.0 && close(most.1, 0.25, 1e-15));
        // A runs from flat to a slope of 1; the mean is the logistic curve
        assert!(mean1(m, -4.8) < 0.01 && mean1(m, 4.8) > 0.99);
        for t in [-3.0, 0.0, 2.5] {
            assert!(close(mean1(m, t), 1.0 / (1.0 + (-t).exp()), 1e-15));
        }
    }

    #[test]
    fn counts_a_is_e_to_the_eta() {
        let s = run(2);
        assert_eq!((s.member, s.mode), (Member::Poisson, Mode::Normaliser));
        let m = Member::Poisson;
        let e = s.eta[0];
        // A, its slope, its curvature and its third derivative are all λ = 4
        let a = |t: f64| a_of(m, &[t, 0.0]);
        let h = 1e-3;
        let third = (a(e + 2.0 * h) - 2.0 * a(e + h) + 2.0 * a(e - h) - a(e - 2.0 * h)) / (2.0 * h * h * h);
        for v in [a(e), mean1(m, e), var1(m, e), third] {
            assert!(close(v, 4.0, 1e-5), "{v}");
        }
        assert_eq!(num_sig(mean1(m, e), 3), "4.00");
        // the base 1/x! is the Poisson with λ = 1, scaled: the member at η = 0
        for k in 0..10 {
            let x = k as f64;
            assert!(close(base(m, x) * (-1f64).exp(), density(m, &[0.0, 0.0], x), 1e-15));
            // and tilting weighs x by λˣ: f(x | η) / f(x | 0) ∝ 4ˣ
            let r = density(m, &s.eta, x) / density(m, &[0.0, 0.0], x);
            assert!(close(r, 4f64.powi(k) * (1.0 - 4.0f64).exp(), 1e-9 * r));
        }
    }

    #[test]
    fn fit_by_matching() {
        let s = run(3);
        assert_eq!((s.member, s.mode, s.n), (Member::Poisson, Mode::Fit, 20));
        assert!(close(s.eta[0], 3f64.ln(), 1e-15));
        assert_eq!(s.sample.len(), 20);
        let m = Member::Poisson;
        let tb = s.tbar;
        assert_eq!(num_sig(tb, 3), "3.05");
        assert!(close(tb, s.sample.iter().sum::<f64>() / 20.0, 1e-15));
        let eh = s.fitted().unwrap();
        assert_eq!(num_sig(eh, 3), "1.12");
        assert_eq!(num_sig(eh.exp(), 3), "3.05");
        // the fit matches: A′(η̂) = T̄
        assert!(close(mean1(m, eh), tb, 1e-12));
        // the log-likelihood worked out from the sample itself, value by value, is
        // n(η T̄ − A(η)) + Σ ln h(xᵢ), and it is highest at η̂ (on a fine grid)
        let ll = |e: f64| s.sample.iter().map(|&x| m.family().ln_density(&[e], x)).sum::<f64>();
        let rest: f64 = s.sample.iter().map(|&x| m.family().ln_base(x)).sum();
        for e in [-1.0, 0.3, eh, 2.0] {
            assert!(close(ll(e), 20.0 * loglik_per_value(m, e, tb) + rest, 1e-10));
        }
        for i in 0..=400 {
            let e = -1.5 + 4.0 * i as f64 / 400.0;
            assert!(ll(e) <= ll(eh) + 1e-12, "{e}");
        }
        assert_eq!(num_sig(loglik_per_value(m, eh, tb), 3), "0.351");
        // and in every member with one parameter, for averages across the mean space
        for m in ones() {
            let [lo, hi] = s_limits(m);
            for i in 1..20 {
                let tb = lo + (hi - lo) * i as f64 / 20.0;
                let Some(eh) = eta_of_mean(m, tb) else { panic!("{m:?} {tb}") };
                assert!(close(mean1(m, eh), tb, 1e-9 * tb.abs().max(1.0)));
                for d in [-0.3, -0.01, 0.01, 0.3].into_iter().filter(|d| m.family().in_domain(&[eh + d])) {
                    assert!(loglik_per_value(m, eh + d, tb) < loglik_per_value(m, eh, tb), "{m:?} {tb} {d}");
                }
            }
        }
    }

    /// The range of averages a fit may be asked for, inside the mean space.
    fn s_limits(m: Member) -> [f64; 2] {
        let mut s = ExpFamilyScene::create();
        s.choose(m);
        s.tbar_limits()
    }

    #[test]
    fn how_far_apart_are_two_members() {
        let s = run(4);
        assert_eq!((s.member, s.mode), (Member::Poisson, Mode::Distance));
        let m = Member::Poisson;
        let (e1, e2) = (s.eta[0], s.eta2);
        assert!(close(e1.exp(), 2.0, 1e-14) && close(e2.exp(), 5.0, 1e-14));
        let (p, q) = (law_of(m, &[e1]).unwrap(), law_of(m, &[e2]).unwrap());
        let (d12, d21) = (divergence(m, e1, e2), divergence(m, e2, e1));
        // the gap under the tangent is the divergence worked out as a sum
        assert!(close(d12, laws::kl_by_quadrature(&p, &q), 1e-12) && close(d21, laws::kl_by_quadrature(&q, &p), 1e-12));
        assert_eq!((num_sig(d12, 3), num_sig(d21, 3)), ("1.17".to_string(), "1.58".to_string()));
        let half = 0.5 * var1(m, e1) * (e2 - e1).powi(2);
        assert_eq!(num_sig(half, 2), "0.84");
        // and the gap as drawn: A at η₂ less the tangent at η₁ there
        let gap = a_of(m, &[e2]) - (a_of(m, &[e1]) + mean1(m, e1) * (e2 - e1));
        assert!(close(gap, d12, 1e-13));
        // for every member, near steps: the divergence comes to half the curvature times
        // the squared step, and the curvature is the Fisher information by quadrature
        for m in ones() {
            for e in etas(m).iter().map(|e| e[0]).skip(1).take(5) {
                let (p, q) = (law_of(m, &[e]).unwrap(), law_of(m, &[e + 0.3]).unwrap());
                assert!(close(divergence(m, e, e + 0.3), laws::kl_by_quadrature(&p, &q), 1e-9), "{m:?} {e}");
                let d = 1e-3;
                let ratio = divergence(m, e, e + d) / (0.5 * var1(m, e) * d * d);
                assert!(close(ratio, 1.0, 2e-3), "{m:?} {e}: {ratio}");
                let fisher = laws::fisher_by_quadrature(|t| law_of(m, &[t]).unwrap(), e);
                assert!(close(fisher, var1(m, e), 1e-6 * var1(m, e)), "{m:?} {e}: {fisher}");
            }
        }
    }

    #[test]
    fn two_statistics_a_bell() {
        let s = run(5);
        assert_eq!((s.member, s.mode), (Member::Bell, Mode::Normaliser));
        let m = Member::Bell;
        let u = m.family().usual(&s.eta);
        assert!(close(u[0], 1.0, 1e-15) && close(u[1], 2.0, 1e-15));
        let mu = mean_of(m, &s.eta);
        assert!(close(mu[0], 1.0, 1e-15) && close(mu[1], 3.0, 1e-15));
        // only η₂ < 0 makes a distribution, and A rises without bound towards η₂ = 0
        assert!(a_of(m, &[0.5, 0.0]).is_nan() && a_of(m, &[0.0, 0.0]).is_nan());
        assert!(a_of(m, &[0.0, -1e-6]) > 6.0 && a_of(m, &[0.5, -1e-6]) > 1000.0);
        // every member's means lie above the parabola E[x²] = E[x]², and every point above
        // it is some member's
        for e in etas(m) {
            let mu = mean_of(m, &e);
            assert!(mu[1] > mu[0] * mu[0]);
        }
        for (a, b) in [(0.0, 0.5), (2.0, 4.1), (-3.0, 20.0)] {
            let (mean, var) = (a, b - a * a);
            let e = m.family().natural(&[mean, var]);
            let back = mean_of(m, &e);
            assert!(close(back[0], a, 1e-12) && close(back[1], b, 1e-12));
        }
        // the plane's contour lines lie on their levels
        let plane = s.plane.as_ref().unwrap();
        assert_eq!(plane.step, 0.5);
        for (level, pieces) in &plane.lines {
            for [a, b] in pieces.iter().take(40) {
                for p in [a, b] {
                    assert!(close(a_of(m, &[p.0, p.1]), *level, 0.08 * plane.step.max(level.abs())), "{level} at {p:?}");
                }
            }
        }
    }

    #[test]
    fn one_that_does_not_belong() {
        let s = run(6);
        assert_eq!((s.mode, s.theta), (Mode::NonMember, 2.0));
        let t = s.theta;
        let [top, bottom] = cauchy_extremes(t);
        assert_eq!((num_sig(top, 3), num_sig(bottom, 3)), ("2.41".to_string(), "−0.414".to_string()));
        let (hi, lo) = (cauchy_ratio(t, top), cauchy_ratio(t, bottom));
        assert_eq!((num_sig(hi, 3), num_sig(-lo, 3)), ("1.76".to_string(), "1.76".to_string()));
        // they are the highest and lowest (on a fine grid), and the curve dies away far out
        for i in 0..=2000 {
            let x = -20.0 + 40.0 * i as f64 / 2000.0;
            assert!(cauchy_ratio(t, x) <= hi + 1e-12 && cauchy_ratio(t, x) >= lo - 1e-12);
        }
        assert!(cauchy_ratio(t, 1e4).abs() < 1e-3);
        // the curve is the Cauchy's own: ln f(x | θ) − ln f(x | 0)
        let cauchy = |th: f64| laws::StudentT { df: 1.0, location: th, scale: 1.0 };
        for x in [-3.0, 0.4, 2.0, 9.0] {
            assert!(close(cauchy_ratio(t, x), cauchy(t).ln_density(x) - cauchy(0.0).ln_density(x), 1e-12));
            assert!(close(bell_ratio(t, x), Law::ln_density(&Dist::Normal { mean: t, sd: 1.0 }, x) - Law::ln_density(&Dist::STANDARD_NORMAL, x), 1e-12));
        }
        // the bell's curves are straight lines; the Cauchy's are not even of the form
        // a + b x + c x² (the bell with both parameters' statistics): the best such fit
        // misses by more than a whole unit, over the chart's range
        let xs: Vec<f64> = across(NON_X, 241).collect();
        let worst = |g: &dyn Fn(f64) -> f64| {
            let (mut sm, mut sx, mut sxx, mut sx3, mut sx4, mut sy, mut sxy, mut sxxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for &x in &xs {
                let y = g(x);
                sm += 1.0;
                sx += x;
                sxx += x * x;
                sx3 += x * x * x;
                sx4 += x * x * x * x;
                sy += y;
                sxy += x * y;
                sxxy += x * x * y;
            }
            let mut a = [sm, sx, sxx, sx, sxx, sx3, sxx, sx3, sx4];
            let mut rhs = [sy, sxy, sxxy];
            let fit = crate::math::linalg::solve(&mut a, &mut rhs, 3).unwrap();
            xs.iter().map(|&x| (g(x) - fit[0] - fit[1] * x - fit[2] * x * x).abs()).fold(0.0, f64::max)
        };
        assert!(worst(&|x| bell_ratio(t, x)) < 1e-9);
        assert!(worst(&|x| cauchy_ratio(t, x)) > 1.0);
        // and no single shape T serves two values of θ: the curve for θ = 2 is no
        // a + b × (the curve for θ = 1)
        let (g1, g2): (Vec<f64>, Vec<f64>) = xs.iter().map(|&x| (cauchy_ratio(1.0, x), cauchy_ratio(2.0, x))).unzip();
        let n = xs.len() as f64;
        let (m1, m2) = (g1.iter().sum::<f64>() / n, g2.iter().sum::<f64>() / n);
        let b = g1.iter().zip(&g2).map(|(a, c)| (a - m1) * (c - m2)).sum::<f64>() / g1.iter().map(|a| (a - m1).powi(2)).sum::<f64>();
        let miss = g1.iter().zip(&g2).map(|(a, c)| (c - m2 - b * (a - m1)).abs()).fold(0.0, f64::max);
        assert!(miss > 0.5, "{miss}");
    }

    #[test]
    fn why_this_family_maximum_entropy_and_conjugate_priors() {
        // the exponential has the largest entropy of these laws on x ≥ 0 with mean 2
        let exp = Dist::Exponential { rate: 0.5 };
        let h = Law::entropy(&exp).unwrap();
        assert!(close(h, 1.0 + 2f64.ln(), 1e-12));
        let rivals: Vec<laws::AnyLaw> = vec![Dist::Gamma { shape: 2.0, rate: 1.0 }.into(), Dist::Uniform { lo: 0.0, hi: 4.0 }.into(), Dist::LogNormal { mu: 2f64.ln() - 0.5, sigma: 1.0 }.into()];
        for r in &rivals {
            assert!(close(r.mean().unwrap(), 2.0, 1e-12));
            assert!(r.entropy().unwrap() < h - 0.05);
        }
        // the bell, among laws of mean 0 and variance 1
        let bell = Law::entropy(&Dist::STANDARD_NORMAL).unwrap();
        let others: Vec<laws::AnyLaw> = vec![
            laws::Laplace { location: 0.0, scale: 0.5f64.sqrt() }.into(),
            laws::Logistic { location: 0.0, scale: 3f64.sqrt() / std::f64::consts::PI }.into(),
            Dist::Uniform { lo: -3f64.sqrt(), hi: 3f64.sqrt() }.into(),
        ];
        for r in &others {
            assert!(close(r.variance().unwrap(), 1.0, 1e-12));
            assert!(r.entropy().unwrap() < bell - 0.01);
        }
        // relative to the base: for counts with mean 4, the Poisson is closer to 1/x! than
        // the geometric (counted from 0) and the binomial (20, 0.2) with the same mean
        // (Σ p(k) ln(p(k)/h(k)) with h(k) = 1/k!)
        let dist_to_base = |law: &dyn Fn(f64) -> f64| {
            (0..400)
                .map(|k| {
                    let p = law(k as f64);
                    if p > 0.0 {
                        p * (p.ln() + laws::ln_gamma1p(k as f64))
                    } else {
                        0.0
                    }
                })
                .sum::<f64>()
        };
        let pois = dist_to_base(&|x| density(Member::Poisson, &[4f64.ln(), 0.0], x));
        let geo = dist_to_base(&|x| 0.2 * 0.8f64.powf(x));
        let bin = dist_to_base(&|x| Law::density(&Dist::Binomial { n: 20, p: 0.2 }, x));
        assert!(pois < geo && pois < bin, "{pois} {geo} {bin}");
        // a prior ∝ e^{ηχ − νA(η)} times the likelihood of counts is that prior with
        // χ + ΣT and ν + n: their ratio does not depend on η
        let m = Member::Poisson;
        let (chi, nu) = (3.0, 2.0);
        let data = [2.0, 5.0, 0.0, 3.0];
        let prior = |e: f64, c: f64, v: f64| e * c - v * a_of(m, &[e]);
        let ratio = |e: f64| prior(e, chi, nu) + data.iter().map(|&x| m.family().ln_density(&[e], x)).sum::<f64>() - prior(e, chi + 10.0, nu + 4.0);
        for e in [-1.0, 0.0, 1.3, 2.0] {
            assert!(close(ratio(e), ratio(0.5), 1e-12));
        }
    }

    #[test]
    fn ends_and_odd_settings_stay_finite() {
        // a sample's average at an end of the mean space: no fit, and nothing breaks
        let mut s = run(3);
        for (m, tb) in [(Member::Poisson, 0.0), (Member::Coin, 1.0), (Member::Coin, 0.0), (Member::Geometric, 1.0), (Member::Binomial, 10.0)] {
            s.choose(m);
            s.show(Mode::Fit);
            s.tbar = tb;
            s.refresh();
            assert_eq!(s.fitted(), None, "{m:?}");
            assert!(loglik_per_value(m, -3.0, tb).is_finite());
        }
        // every member at the corners of its draggable region, in every view
        for m in Member::ALL {
            let [l1, l2] = m.eta_limits();
            for e in [[l1[0], l2[0]], [l1[1], l2[1]], [l1[0], l2[1]], [l1[1], l2[0]]] {
                assert!(a_of(m, &e).is_finite(), "{m:?} {e:?}");
                assert!(mean_of(m, &e).iter().chain(&cov_of(m, &e)).all(|v| v.is_finite()), "{m:?} {e:?}");
                let [x0, x1] = m.x_range();
                for i in 0..=50 {
                    assert!(density(m, &e, x0 + (x1 - x0) * i as f64 / 50.0).is_finite());
                }
            }
        }
        // settings past their ends are brought back in
        let mut s = ExpFamilyScene::create();
        s.choose(Member::Exponential);
        s.eta = [5.0, 0.0];
        s.eta2 = f64::NAN.max(-100.0);
        s.theta = 99.0;
        s.tbar = f64::NAN;
        s.n = 0;
        s.refresh();
        assert!(s.eta[0] <= -0.12 && s.eta2 >= -3.9 && s.theta == 4.0 && s.tbar.is_finite() && s.n == 1);
        // a fit of one value
        s.show(Mode::Fit);
        s.draw_sample();
        assert_eq!(s.sample.len(), 1);
        assert!(s.fitted().is_some());
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let s = ExpFamilyScene::create();
        assert_eq!((s.member, s.mode), (TRIALS[OPENING].member, TRIALS[OPENING].mode));
    }

    #[test]
    fn the_film_is_the_same_however_its_frames_fall() {
        let (mut a, mut b) = (ExpFamilyScene::create(), ExpFamilyScene::create());
        for _ in 0..120 {
            a.advance(1.0 / 60.0);
        }
        for _ in 0..240 {
            b.advance(1.0 / 120.0);
        }
        // (the frames' f32 seconds add up to 2 within a few parts in ten million)
        assert!(close(a.eta[0], b.eta[0], 1e-5));
        assert!(close(a.eta[0], SWEEP[0] + (SWEEP[1] - SWEEP[0]) * 2.0 / (SWEEP_UP * SWEEP_SECONDS), 1e-5));
    }
}
