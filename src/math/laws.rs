//! More distributions, and what ties distributions together: one interface for all of
//! them, the exponential family, conjugate pairs, Fisher information.
//!
//! The scenes on distributions stand on this file. It builds on [`super::stats`] (whose
//! [`Dist`] and special functions stay as they are) and adds:
//!
//! - [`Law`]: one trait for every distribution of one number, so that a scene can treat
//!   any of them alike: density, cumulative probability, survival (computed directly, so
//!   right far in the upper tail), quantiles of both tails, moments, entropy, hazard,
//!   moment and cumulant generating functions, cumulants, the characteristic function,
//!   draws. [`Dist`] implements it, as do the further distributions here ([`More`]
//!   gathers them in one enum; [`AnyLaw`] holds either kind).
//! - Several outcomes at once: [`Categorical`], [`Multinomial`], [`Dirichlet`].
//! - Order and extremes: [`OrderStat`] (the k-th smallest of n draws from any law),
//!   [`max_limit`] (the centring and scaling under which the largest of n draws tends to
//!   a Gumbel, Fréchet or reversed Weibull law), records.
//! - The exponential family ([`Family`]), exponential tilting ([`Tilted`], [`tilt`]),
//!   conjugate pairs ([`BetaPrior`], [`GammaPrior`], [`NormalPrior`],
//!   [`NormalInverseGamma`], [`Dirichlet::posterior`], [`ParetoPrior`]), Fisher
//!   information ([`Model`], [`fisher_normal`], [`fisher_gamma`],
//!   [`fisher_by_quadrature`]) and the Kullback–Leibler divergence.
//! - The numerical tools all of it rests on: [`integrate`] (double-exponential
//!   quadrature, right over infinite ranges and at integrable singularities at the
//!   ends), [`find_root`] (Brent), [`sum_count`] (a sum over a count's support that
//!   stops where the tail is negligible), [`expect`] (an expectation under any law), and
//!   the special functions [`digamma`], [`trigamma`], [`zeta`], [`ln_gamma1p`].
//!
//! Everything is f64. Nothing panics: parameters outside their ranges (a probability
//! outside 0 to 1, a shape of 0 or less, a count of 0 where a count must be positive,
//! anything not finite) make a law invalid, and an invalid law gives NaN, `None` or an
//! empty result from every method. Each item's documentation says what it computes, for
//! which parameters, and how accurately; "accurate to 1e-13" means relative error unless
//! it says absolute.

// (Nothing uses this yet: the scenes on the distributions are its users.)
#![allow(dead_code)]
// (`!(x > a)` is written so on purpose throughout: unlike `x <= a` it is true of a NaN too,
// which is how a number that is not one is turned away.)
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::rng::Rng;
use super::stats::{beta_i, gamma_p, gamma_q, ln_beta, ln_choose, ln_gamma, normal_cdf, normal_pdf, normal_quantile, unit, Dist};
use std::f64::consts::{FRAC_PI_2, LN_2, PI};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The Euler–Mascheroni constant γ.
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// ζ(3), Apéry's constant.
pub const ZETA3: f64 = 1.202_056_903_159_594_3;
/// ln √(2π).
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

// ----- special functions ---------------------------------------------------------------

/// The digamma function ψ(x) = d/dx ln Γ(x). Defined for every x that is not 0 or a
/// negative whole number (NaN there, and for NaN). Accurate to about 1e-15 absolute
/// (relative near its zero at x ≈ 1.4616 is lost, as for any function at a zero).
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        // the reflection formula ψ(1 − x) − ψ(x) = π cot(πx)
        return digamma(1.0 - x) - PI / (PI * x).tan();
    }
    let (mut x, mut acc) = (x, 0.0);
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let r = 1.0 / (x * x);
    acc + x.ln() - 0.5 / x - r * (1.0 / 12.0 - r * (1.0 / 120.0 - r * (1.0 / 252.0 - r * (1.0 / 240.0 - r * (1.0 / 132.0 - r * (691.0 / 32760.0 - r / 12.0))))))
}

/// The trigamma function ψ′(x), the second derivative of ln Γ. Defined for x that is not 0
/// or a negative whole number; accurate to about 1e-15.
pub fn trigamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        // ψ′(1 − x) + ψ′(x) = π² / sin²(πx)
        let s = (PI * x).sin();
        return PI * PI / (s * s) - trigamma(1.0 - x);
    }
    let (mut x, mut acc) = (x, 0.0);
    while x < 10.0 {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    let r = 1.0 / (x * x);
    acc + 1.0 / x
        + 0.5 * r
        + r / x * (1.0 / 6.0 - r * (1.0 / 30.0 - r * (1.0 / 42.0 - r * (1.0 / 30.0 - r * (5.0 / 66.0 - r * (691.0 / 2730.0 - r * 7.0 / 6.0))))))
}

/// The Riemann zeta function ζ(s) = Σ 1/nˢ for real s > 1 (+∞ at s = 1, NaN below 1).
/// By the Euler–Maclaurin formula after nine terms; accurate to about 1e-15.
pub fn zeta(s: f64) -> f64 {
    if s.is_nan() || s < 1.0 {
        return f64::NAN;
    }
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s > 60.0 {
        return 1.0 + 2f64.powf(-s) + 3f64.powf(-s);
    }
    const N: f64 = 10.0;
    let mut sum = 0.0;
    for n in 1..10 {
        sum += (n as f64).powf(-s);
    }
    sum += N.powf(1.0 - s) / (s - 1.0) + 0.5 * N.powf(-s);
    // Σ B₂ⱼ / (2j)! · s(s+1)…(s+2j−2) · N^(−s−2j+1)
    const B: [f64; 7] = [1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0, -691.0 / 2730.0, 7.0 / 6.0];
    let (mut fact, mut rising, mut power) = (1.0, s, N.powf(-s - 1.0));
    for (j, b) in B.iter().enumerate() {
        let j = j as f64 + 1.0;
        fact *= (2.0 * j - 1.0) * (2.0 * j);
        sum += b / fact * rising * power;
        rising *= (s + 2.0 * j - 1.0) * (s + 2.0 * j);
        power /= N * N;
    }
    sum
}

/// ζ(k) for k = 0 to 64 (the first two unused), worked out once.
fn zeta_table() -> &'static [f64; 65] {
    static TABLE: std::sync::OnceLock<[f64; 65]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0; 65];
        for (k, v) in t.iter_mut().enumerate().skip(2) {
            *v = zeta(k as f64);
        }
        t
    })
}

/// ln Γ(1 + x), accurate to about 1e-16 absolute even where it is near 0 (x near 0 or 1),
/// where `ln_gamma(1.0 + x)` loses its digits. For x > −1.
pub fn ln_gamma1p(x: f64) -> f64 {
    if x.is_nan() || x <= -1.0 {
        return f64::NAN;
    }
    if x.abs() <= 0.5 {
        // −γx + Σ (−1)ᵏ ζ(k) xᵏ / k
        let z = zeta_table();
        let (mut sum, mut power) = (-EULER_GAMMA * x, -x);
        for (k, zk) in z.iter().enumerate().skip(2) {
            power *= -x;
            let term = zk * power / k as f64;
            sum += term;
            if term.abs() < 1e-18 * sum.abs().max(1e-300) {
                break;
            }
        }
        return sum;
    }
    if x > 0.5 && x <= 1.5 {
        // Γ(1 + x) = x Γ(1 + (x − 1))
        return x.ln() + ln_gamma1p(x - 1.0);
    }
    if x < -0.5 {
        // Γ(1 + x) = Γ(2 + x) / (1 + x)
        return ln_gamma1p(x + 1.0) - x.ln_1p();
    }
    ln_gamma(1.0 + x)
}

/// ln((eᵘ − 1) / u), 0 at u = 0, without overflow for large u or loss of digits near 0.
fn ln_expm1_ratio(u: f64) -> f64 {
    if u.abs() < 1e-3 {
        let u2 = u * u;
        return u / 2.0 + u2 / 24.0 - u2 * u2 / 2880.0;
    }
    if u > 0.0 {
        u + (-(-u).exp_m1()).ln() - u.ln()
    } else {
        (-(u.exp_m1())).ln() - (-u).ln()
    }
}

/// x ln x, with 0 ln 0 = 0.
fn xlnx(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x * x.ln()
    }
}

// ----- complex numbers (for characteristic functions) ----------------------------------

/// A complex number in f64: what characteristic functions are computed in.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    const ZERO: Cx = Cx { re: 0.0, im: 0.0 };
    const ONE: Cx = Cx { re: 1.0, im: 0.0 };
    const I: Cx = Cx { re: 0.0, im: 1.0 };

    fn new(re: f64, im: f64) -> Cx {
        Cx { re, im }
    }
    fn real(re: f64) -> Cx {
        Cx { re, im: 0.0 }
    }
    /// r e^{iθ}.
    fn polar(r: f64, theta: f64) -> Cx {
        let (s, c) = theta.sin_cos();
        Cx { re: r * c, im: r * s }
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
    fn conj(self) -> Cx {
        Cx { re: self.re, im: -self.im }
    }
    fn scale(self, k: f64) -> Cx {
        Cx { re: self.re * k, im: self.im * k }
    }
    fn exp(self) -> Cx {
        Cx::polar(self.re.exp(), self.im)
    }
    /// eᶻ − 1, kept accurate where it is small.
    fn exp_m1(self) -> Cx {
        let (s, c) = self.im.sin_cos();
        let half = (0.5 * self.im).sin();
        Cx { re: self.re.exp_m1() * c - 2.0 * half * half, im: self.re.exp() * s }
    }
    /// The principal logarithm.
    fn ln(self) -> Cx {
        Cx { re: self.abs().ln(), im: self.arg() }
    }
    /// The principal power zᵖ for real p.
    fn powf(self, p: f64) -> Cx {
        if self.re == 0.0 && self.im == 0.0 {
            return if p > 0.0 { Cx::ZERO } else { Cx::real(f64::INFINITY) };
        }
        (self.ln().scale(p)).exp()
    }
    fn finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn pair(self) -> (f64, f64) {
        (self.re, self.im)
    }
}

impl Add for Cx {
    type Output = Cx;
    fn add(self, o: Cx) -> Cx {
        Cx { re: self.re + o.re, im: self.im + o.im }
    }
}
impl Sub for Cx {
    type Output = Cx;
    fn sub(self, o: Cx) -> Cx {
        Cx { re: self.re - o.re, im: self.im - o.im }
    }
}
impl Mul for Cx {
    type Output = Cx;
    fn mul(self, o: Cx) -> Cx {
        Cx { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}
impl Div for Cx {
    type Output = Cx;
    fn div(self, o: Cx) -> Cx {
        // (Smith's method: no overflow from squaring the divisor)
        if o.re.abs() >= o.im.abs() {
            let r = o.im / o.re;
            let d = o.re + o.im * r;
            Cx { re: (self.re + self.im * r) / d, im: (self.im - self.re * r) / d }
        } else {
            let r = o.re / o.im;
            let d = o.re * r + o.im;
            Cx { re: (self.re * r + self.im) / d, im: (self.im * r - self.re) / d }
        }
    }
}
impl Neg for Cx {
    type Output = Cx;
    fn neg(self) -> Cx {
        Cx { re: -self.re, im: -self.im }
    }
}

/// ln Γ(z) for complex z with Re z ≥ 1/2 (Lanczos, as `stats::ln_gamma`); the imaginary
/// part is right only up to a multiple of 2π, which is all that exp of it needs.
fn ln_gamma_cx(z: Cx) -> Cx {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - Cx::ONE;
    let mut a = Cx::real(C[0]);
    let t = z + Cx::real(G + 0.5);
    for (i, c) in C.iter().enumerate().skip(1) {
        a = a + Cx::real(*c) / (z + Cx::real(i as f64));
    }
    Cx::real(LN_SQRT_2PI) + (z + Cx::real(0.5)) * t.ln() - t + a.ln()
}

// ----- numerical tools: quadrature --------------------------------------------------------

/// What a quadrature found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadrature {
    /// The value of the integral.
    pub value: f64,
    /// The change in the value at the last halving of the step: an upper bound on the
    /// error for smooth integrands (double-exponential rules double their correct digits
    /// with each halving, so the true error is usually far smaller).
    pub error: f64,
    /// How many times the integrand was evaluated.
    pub evaluations: usize,
}

/// What a quadrature can add up: real numbers and complex ones.
trait Field: Copy {
    fn zero() -> Self;
    fn plus(self, o: Self) -> Self;
    fn minus(self, o: Self) -> Self;
    fn times(self, k: f64) -> Self;
    fn norm(self) -> f64;
}
impl Field for f64 {
    fn zero() -> f64 {
        0.0
    }
    fn plus(self, o: f64) -> f64 {
        self + o
    }
    fn minus(self, o: f64) -> f64 {
        self - o
    }
    fn times(self, k: f64) -> f64 {
        self * k
    }
    fn norm(self) -> f64 {
        self.abs()
    }
}
impl Field for Cx {
    fn zero() -> Cx {
        Cx::ZERO
    }
    fn plus(self, o: Cx) -> Cx {
        self + o
    }
    fn minus(self, o: Cx) -> Cx {
        self - o
    }
    fn times(self, k: f64) -> Cx {
        self.scale(k)
    }
    fn norm(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
}

/// The change of variable a double-exponential rule makes for each kind of range.
#[derive(Clone, Copy, Debug)]
enum DeMap {
    /// [a, b]: tanh-sinh, x = c + h tanh(π/2 sinh t).
    Finite { a: f64, b: f64, half: f64 },
    /// [a, ∞): exp-sinh, x = a + s exp(π/2 sinh t).
    Upper { a: f64, s: f64 },
    /// (−∞, b]: x = b − s exp(π/2 sinh t).
    Lower { b: f64, s: f64 },
    /// (−∞, ∞): sinh-sinh, x = c + s sinh(π/2 sinh t).
    Whole { c: f64, s: f64 },
}

impl DeMap {
    /// The node and its weight at t, or None where the change of variable has run into an
    /// end of the range (the node would round onto it) or out of the numbers.
    fn node(self, t: f64) -> Option<(f64, f64)> {
        let (x, w) = match self {
            DeMap::Finite { a, b, half } => {
                // the distance to the nearer end, computed directly so that nodes crowd
                // into an end without rounding onto it (where a density may be infinite)
                let u = FRAC_PI_2 * t.abs().sinh();
                let e = (-2.0 * u).exp();
                let d = half * 2.0 * e / (1.0 + e);
                let w = half * FRAC_PI_2 * t.cosh() * 4.0 * e / ((1.0 + e) * (1.0 + e));
                let x = if t >= 0.0 { b - d } else { a + d };
                if !(x > a && x < b) {
                    return None;
                }
                (x, w)
            }
            DeMap::Upper { a, s } => {
                let v = (FRAC_PI_2 * t.sinh()).exp();
                let x = a + s * v;
                if !(x > a) {
                    return None;
                }
                (x, s * FRAC_PI_2 * t.cosh() * v)
            }
            DeMap::Lower { b, s } => {
                let v = (FRAC_PI_2 * t.sinh()).exp();
                let x = b - s * v;
                if !(x < b) {
                    return None;
                }
                (x, s * FRAC_PI_2 * t.cosh() * v)
            }
            DeMap::Whole { c, s } => {
                let u = FRAC_PI_2 * t.sinh();
                (c + s * u.sinh(), s * FRAC_PI_2 * t.cosh() * u.cosh())
            }
        };
        (x.is_finite() && w.is_finite() && w > 0.0).then_some((x, w))
    }
}

/// The double-exponential rule: trapezoids in t after the change of variable, the step
/// halved until two estimates agree to `tol` relative to the integral of |f|.
fn de_integrate<V: Field, F: FnMut(f64) -> V>(f: &mut F, map: DeMap, tol: f64) -> (V, f64, usize) {
    const T_MAX: f64 = 6.8;
    const MAX_LEVEL: i32 = 12;
    let mut total = V::zero();
    let mut l1 = 0.0;
    let mut evals = 0usize;
    let mut previous: Option<V> = None;
    let mut err = f64::INFINITY;
    for level in 0..=MAX_LEVEL {
        let h = 0.5f64.powi(level);
        let step = if level == 0 { 1 } else { 2 };
        for side in [1.0, -1.0] {
            // (at the first level t = 0 is counted once, on the first side)
            let mut k: i64 = if level == 0 && side < 0.0 {
                1
            } else if level == 0 {
                0
            } else {
                1
            };
            let mut quiet = 0;
            loop {
                let t = k as f64 * h;
                if t > T_MAX {
                    break;
                }
                let Some((x, w)) = map.node(side * t) else { break };
                let term = f(x).times(w);
                evals += 1;
                let size = term.norm();
                if !size.is_finite() {
                    if t > 3.0 {
                        // (an overflow at a node crowded into an end: the rest is beyond reach)
                        break;
                    }
                    return (term, f64::NAN, evals);
                }
                total = total.plus(term);
                l1 += size;
                if t >= 1.0 && size <= 1e-18 * l1 {
                    quiet += 1;
                    if quiet >= 3 {
                        break;
                    }
                } else {
                    quiet = 0;
                }
                k += step;
            }
        }
        let estimate = total.times(h);
        if let Some(p) = previous {
            err = estimate.minus(p).norm();
            if level >= 4 && err <= tol * l1 * h {
                return (estimate, err, evals);
            }
            if l1 == 0.0 && level >= 3 {
                return (estimate, 0.0, evals);
            }
        }
        previous = Some(estimate);
    }
    (previous.unwrap_or(V::zero()), err, evals)
}

/// The map for a range, or None for an empty or meaningless one.
fn de_map(a: f64, b: f64, scale: f64) -> Option<DeMap> {
    let s = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    match (a.is_finite(), b.is_finite()) {
        (true, true) => Some(DeMap::Finite { a, b, half: 0.5 * (b - a) }),
        (true, false) => Some(DeMap::Upper { a, s }),
        (false, true) => Some(DeMap::Lower { b, s }),
        (false, false) => Some(DeMap::Whole { c: 0.0, s }),
    }
}

/// ∫ₐᵇ f(x) dx by double-exponential quadrature (tanh-sinh on a finite range, exp-sinh on
/// a half-line, sinh-sinh on the whole line), to a relative accuracy `tol` (1e-12 is a
/// good choice; 1e-15 is the floor). Either end may be infinite. It is accurate for
/// smooth integrands and for integrable singularities at the ends (x^(−0.9) at 0, the
/// density of a gamma of shape below 1): its nodes crowd into each end without touching
/// it, so f is never evaluated at a or b. Near an end other than 0 they can come no
/// closer than the spacing of doubles there (1e-16 at 1), so a singularity at such an end
/// loses what lies that close to it (2e-8 of ∫ (1 − x²)^{−1/2} over −1 to 1): move it to 0
/// by a change of variable. A kink or jump inside the range slows it down a
/// great deal: split the range there ([`integrate_pieces`]). `scale` is the width of the
/// bulk on an infinite range (1 if unsure; a poor choice costs evaluations, not
/// accuracy); the whole line is centred on 0. Mass below 1e-300 from an end cannot be
/// reached by any node. NaN if an end is NaN or the integrand is NaN at a node inside;
/// −∫ᵇₐ if b < a.
pub fn quadrature(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64, scale: f64) -> Quadrature {
    if a.is_nan() || b.is_nan() {
        return Quadrature { value: f64::NAN, error: f64::NAN, evaluations: 0 };
    }
    if a == b {
        return Quadrature { value: 0.0, error: 0.0, evaluations: 0 };
    }
    if b < a {
        let q = quadrature(f, b, a, tol, scale);
        return Quadrature { value: -q.value, ..q };
    }
    let tol = if tol.is_finite() && tol > 0.0 { tol.max(1e-15) } else { 1e-12 };
    let map = de_map(a, b, scale).unwrap_or(DeMap::Whole { c: 0.0, s: 1.0 });
    let (value, error, evaluations) = de_integrate(&mut f, map, tol);
    Quadrature { value, error, evaluations }
}

/// ∫ₐᵇ f(x) dx to a relative accuracy of about 1e-12: [`quadrature`] with scale 1.
pub fn integrate(f: impl FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
    quadrature(f, a, b, 1e-12, 1.0).value
}

/// ∫ f over the range from the first point to the last, split at every point between:
/// the way to integrate across kinks, jumps and narrow peaks. The points must rise; the
/// first and last may be infinite (an infinite end piece takes the width of its finite
/// neighbour as its scale).
pub fn integrate_pieces(mut f: impl FnMut(f64) -> f64, points: &[f64]) -> f64 {
    pieces(&mut f, points, 1e-12)
}

fn pieces<V: Field, F: FnMut(f64) -> V>(f: &mut F, points: &[f64], tol: f64) -> V {
    let mut sum = V::zero();
    if points.len() < 2 {
        return sum;
    }
    for i in 0..points.len() - 1 {
        let (a, b) = (points[i], points[i + 1]);
        if !(b > a) {
            continue;
        }
        // the scale of an infinite piece: the width of the finite piece next to it
        let scale = if !a.is_finite() && i + 2 < points.len() {
            points[i + 2] - b
        } else if !b.is_finite() && i >= 1 {
            a - points[i - 1]
        } else {
            1.0
        };
        let Some(map) = de_map(a, b, scale) else { continue };
        let (v, _, _) = de_integrate(f, map, tol);
        sum = sum.plus(v);
    }
    sum
}

/// The complex version of [`integrate`] over (a, b), split at `points` inside.
fn integrate_cx(mut f: impl FnMut(f64) -> Cx, points: &[f64]) -> Cx {
    pieces(&mut f, points, 1e-12)
}

// ----- numerical tools: roots, maxima, sums ---------------------------------------------

/// A root of f between a and b, where f(a) and f(b) differ in sign (Brent's method:
/// inverse quadratic interpolation and secant steps, falling back on bisection). The
/// root is found to within a few units in the last place of x. None if the ends are not
/// finite, f is NaN at either, or f does not change sign; a or b itself if f is 0 there.
pub fn find_root(mut f: impl FnMut(f64) -> f64, a: f64, b: f64) -> Option<f64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let (mut a, mut b) = (a, b);
    let (mut fa, mut fb) = (f(a), f(b));
    if fa.is_nan() || fb.is_nan() {
        return None;
    }
    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    if (fa > 0.0) == (fb > 0.0) {
        return None;
    }
    let (mut c, mut fc) = (a, fa);
    let mut d = b - a;
    let mut e = d;
    for _ in 0..300 {
        if (fb > 0.0) == (fc > 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 2.0 * f64::EPSILON * b.abs() + 1e-300;
        let m = 0.5 * (c - b);
        if m.abs() <= tol || fb == 0.0 {
            return Some(b);
        }
        if e.abs() >= tol && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * m * s, 1.0 - s)
            } else {
                let q = fa / fc;
                let r = fb / fc;
                (s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0)), (q - 1.0) * (r - 1.0) * (s - 1.0))
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if 2.0 * p < (3.0 * m * q - (tol * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = d;
            }
        } else {
            d = m;
            e = d;
        }
        a = b;
        fa = fb;
        b += if d.abs() > tol { d } else { tol.copysign(m) };
        fb = f(b);
        if fb.is_nan() {
            return None;
        }
    }
    Some(b)
}

/// The x in [a, b] where f is largest, by golden sections (for a function with one peak
/// there); to about 1e-9 of the width.
fn maximise(mut f: impl FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
    const R: f64 = 0.618_033_988_749_894_9;
    let (mut a, mut b) = (a, b);
    let mut c = b - R * (b - a);
    let mut d = a + R * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..200 {
        if (b - a).abs() <= 1e-12 * (a.abs() + b.abs()) + 1e-300 {
            break;
        }
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - R * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + R * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// A sum kept with Neumaier's compensation, so that a hundred thousand terms lose no
/// more than a digit.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    s: f64,
    c: f64,
}
impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        if self.s.abs() >= x.abs() {
            self.c += (self.s - t) + x;
        } else {
            self.c += (x - t) + self.s;
        }
        self.s = t;
    }
    fn value(&self) -> f64 {
        self.s + self.c
    }
}

/// How many terms a sum over a count may take before it gives up (and returns what it
/// has): enough for a Poisson of mean 1e12 to the edge of its bulk.
const MAX_TERMS: usize = 50_000_000;

/// Σ g(k) P(X = k) over the support of a count, walking out both ways from its mode (or
/// median) and stopping on each side once the terms have fallen below 1e-18 of the sum
/// (for a finite support of up to a million values, every term is taken). Use it where
/// the terms eventually fall: for a probability, a moment, an entropy, an mgf where it
/// exists. Accurate to about 1e-15 of the sum of |terms|. NaN for a law that does not
/// count or is invalid.
pub fn sum_count<L: Law + ?Sized>(law: &L, g: impl FnMut(f64) -> f64) -> f64 {
    sum_count_with(law, g).0
}

/// [`sum_count`], and the probability it covered.
fn sum_count_with<L: Law + ?Sized>(law: &L, mut g: impl FnMut(f64) -> f64) -> (f64, f64) {
    if !law.valid() || !law.discrete() {
        return (f64::NAN, f64::NAN);
    }
    let (lo, hi) = law.support();
    let start = law.mode().filter(|m| m.is_finite()).unwrap_or_else(|| law.median());
    let start = if start.is_finite() { start.max(lo).min(hi).round() } else { lo };
    let whole = lo.is_finite() && hi.is_finite() && hi - lo <= 1e6;
    let (mut total, mut covered) = (Sum::default(), Sum::default());
    let mut terms = 0usize;
    for dir in [1.0, -1.0] {
        let mut k = if dir > 0.0 { start } else { start - 1.0 };
        let mut last = f64::INFINITY;
        let mut quiet = 0;
        while k >= lo && k <= hi && terms < MAX_TERMS {
            let p = law.density(k);
            terms += 1;
            if p > 0.0 {
                let term = g(k) * p;
                total.add(term);
                covered.add(p);
                if !whole && p <= last && (term.abs() <= 1e-18 * total.value().abs() || term == 0.0) && p <= 1e-18 * covered.value() {
                    quiet += 1;
                    if quiet >= 3 {
                        break;
                    }
                } else {
                    quiet = 0;
                }
            } else if !whole && p == 0.0 && (k - start).abs() > 1.0 {
                quiet += 1;
                if quiet >= 3 {
                    break;
                }
            }
            last = p;
            k += dir;
        }
    }
    (total.value(), covered.value())
}

/// Σ P(X = k) from k = `from` stepping by `dir` (±1) to `to` inclusive, stopping once the
/// terms are falling and below 1e-18 of the sum: a tail of a count, added directly.
fn tail_sum<L: Law + ?Sized>(law: &L, from: f64, to: f64, dir: f64) -> f64 {
    let mut sum = Sum::default();
    let mut k = from;
    let mut last = f64::INFINITY;
    let mut n = 0usize;
    while (dir > 0.0 && k <= to) || (dir < 0.0 && k >= to) {
        let p = law.density(k);
        sum.add(p);
        if p < last && p <= 1e-18 * sum.value() {
            break;
        }
        last = p;
        k += dir;
        n += 1;
        if n > MAX_TERMS {
            break;
        }
    }
    sum.value()
}

// ----- the one interface ------------------------------------------------------------------

/// A distribution of one number: what every distribution here, and [`Dist`], can do.
///
/// For a count (`discrete()` true) the "density" is the probability of exactly that
/// whole number (0 between whole numbers), integrals are sums, and the entropy is
/// Shannon's. Parameters outside their ranges make the law invalid (`valid()` false), and
/// then every method gives NaN, `None`, or (NaN, NaN). Methods that return `Option` give
/// `None` where the quantity does not exist (the mean of a Cauchy, the variance of a
/// Pareto of shape 2 or less, the mgf of a Student t at t ≠ 0) and are documented on
/// each law. Infinite x is allowed everywhere (a density of 0 there, a cdf of 0 or 1).
pub trait Law {
    /// Whether the parameters are in their ranges.
    fn valid(&self) -> bool;
    /// Whether it puts its probability on whole numbers (a count).
    fn discrete(&self) -> bool;
    /// The least and greatest values it can take (infinite where there is no end).
    fn support(&self) -> (f64, f64);
    /// The density at x; for a count, the probability of exactly x.
    fn density(&self, x: f64) -> f64;
    /// ln of the density, computed in logarithms where that keeps digits far in the
    /// tails (−∞ where the density is 0).
    fn ln_density(&self, x: f64) -> f64 {
        self.density(x).ln()
    }
    /// P(X ≤ x).
    fn cdf(&self, x: f64) -> f64;
    /// P(X > x), computed directly (not as 1 − cdf), so that it keeps its digits far in
    /// the upper tail: right to about 1e-13 down to the smallest numbers, unless a law
    /// says otherwise.
    fn survival(&self, x: f64) -> f64;
    /// The value below which a share p lies: the x with cdf(x) = p; for a count, the
    /// least whole number with cdf(k) ≥ p. The ends of the support at p = 0 and 1.
    fn quantile(&self, p: f64) -> f64;
    /// The value above which a share q lies: the x with survival(x) = q (for a count,
    /// the least whole number with survival(k) ≤ q), found directly, so that q may be
    /// 1e-12 or 1e-300 where `quantile(1 − q)` would have lost every digit.
    fn upper_quantile(&self, q: f64) -> f64 {
        quantile_upper_by_search(self, q)
    }
    /// The median: `quantile(0.5)` (for a count, the least k with cdf(k) ≥ 1/2).
    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
    /// Where the density is highest. For a count where two whole numbers tie, the larger.
    /// Where the density is infinite at an end of the support (a gamma of shape below 1),
    /// that end. `None` where there is no single highest point (a uniform, a U-shaped
    /// beta).
    fn mode(&self) -> Option<f64>;
    /// The mean, where it exists.
    fn mean(&self) -> Option<f64>;
    /// The variance, where it is finite.
    fn variance(&self) -> Option<f64>;
    /// The standard deviation, where it is finite.
    fn sd(&self) -> Option<f64> {
        self.variance().map(f64::sqrt)
    }
    /// The third standardised moment E[(X − μ)³] / σ³, where it is finite and σ > 0.
    fn skewness(&self) -> Option<f64>;
    /// The fourth standardised moment less 3 (0 for a normal), where finite and σ > 0.
    fn excess_kurtosis(&self) -> Option<f64>;
    /// The entropy in nats, −E[ln f(X)]: Shannon's for a count, the differential entropy
    /// for a density (which may be negative). `None` where it is not finite.
    fn entropy(&self) -> Option<f64>;
    /// The hazard at x: the density over the survival, f(x) / P(X > x); for a count, the
    /// chance of stopping at k given not stopped before, P(X = k) / P(X ≥ k). NaN where
    /// the survival is 0.
    fn hazard(&self, x: f64) -> f64 {
        let f = self.density(x);
        let s = if self.discrete() { f + self.survival(x) } else { self.survival(x) };
        if s > 0.0 {
            f / s
        } else {
            f64::NAN
        }
    }
    /// The moment generating function E[e^{tX}], `None` where it is infinite at this t.
    /// It may overflow to +∞ where it exists but exceeds the numbers: use `cgf` there.
    fn mgf(&self, t: f64) -> Option<f64> {
        self.cgf(t).map(f64::exp)
    }
    /// The cumulant generating function ln E[e^{tX}], `None` where the mgf is infinite.
    fn cgf(&self, t: f64) -> Option<f64>;
    /// The k-th cumulant, for k = 1 to 4 (the mean, the variance, the third central
    /// moment, the fourth central moment less three times the squared variance); `None`
    /// where it does not exist, and for any other k.
    fn cumulant(&self, k: u32) -> Option<f64> {
        let v = self.variance();
        match k {
            1 => self.mean(),
            2 => v,
            3 => Some(self.skewness()? * v?.powf(1.5)),
            4 => Some(self.excess_kurtosis()? * v? * v?),
            _ => None,
        }
    }
    /// The characteristic function E[e^{itX}] as (real part, imaginary part). It exists
    /// for every law and every t; (NaN, NaN) only for an invalid law or t.
    fn cf(&self, t: f64) -> (f64, f64);
    /// One draw.
    fn sample(&self, rng: &mut Rng) -> f64;
    /// Points inside the support where the density is not smooth (a kink or a jump):
    /// integration over the law splits there. Empty for most laws.
    fn breaks(&self) -> Vec<f64> {
        Vec::new()
    }
}

// ----- what any law can have computed numerically ----------------------------------------

/// Points that split a law's support into pieces each holding a fair share of its
/// probability: the ends, quantiles at 1e-12, 0.001, 0.1, 0.5, 0.9, 0.999 and 1 − 1e-12
/// (the outermost so that an end far from the bulk, such as the lower end −1e7 of a GEV of
/// shape 1e-7, leaves only a piece of negligible probability), and its breaks.
fn landmarks<L: Law + ?Sized>(law: &L) -> Vec<f64> {
    let (lo, hi) = law.support();
    let mut pts = vec![lo];
    for p in [1e-12, 1e-3, 0.1, 0.5, 0.9] {
        pts.push(law.quantile(p));
    }
    pts.push(law.upper_quantile(1e-3));
    pts.push(law.upper_quantile(1e-12));
    pts.extend(law.breaks());
    pts.push(hi);
    tidy_points(pts, lo, hi)
}

/// Sorted, without repeats or NaN, from exactly lo to exactly hi (points inside closer
/// than 1e-14 to each other or to an end are dropped).
fn tidy_points(mut pts: Vec<f64>, lo: f64, hi: f64) -> Vec<f64> {
    let apart = |a: f64, b: f64| a != b && !(a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-14 * a.abs().max(b.abs()));
    pts.retain(|&x| !x.is_nan() && x > lo && x < hi && apart(x, lo) && apart(x, hi));
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|a, b| !apart(*a, *b));
    let mut out = Vec::with_capacity(pts.len() + 2);
    out.push(lo);
    out.extend(pts);
    if hi != lo || out.len() == 1 {
        out.push(hi);
    }
    out
}

/// E[g(X)]: a sum over the support for a count ([`sum_count`]), an integral against the
/// density otherwise, split at the law's quantiles and breaks so that the double-
/// exponential rule sees one smooth piece at a time. Accurate to about 1e-12 when the
/// expectation exists and g is smooth; it cannot tell when the expectation does not
/// exist, so ask only for those that do. NaN for an invalid law.
pub fn expect<L: Law + ?Sized>(law: &L, mut g: impl FnMut(f64) -> f64) -> f64 {
    if !law.valid() {
        return f64::NAN;
    }
    if law.discrete() {
        return sum_count(law, g);
    }
    let pts = landmarks(law);
    expect_over(law, &mut g, &pts)
}

/// E[g(X)] for a law with a density, split at the given points.
fn expect_over<L: Law + ?Sized>(law: &L, g: &mut dyn FnMut(f64) -> f64, pts: &[f64]) -> f64 {
    law_integral(law, g, pts, 1e-13)
}

/// Whether the density is infinite at this finite end of the support, away from 0: there
/// no node can come closer than the spacing of doubles (1e-16 at 1), and a density like
/// (1 − x)^{−1/2} has some 1e-8 of its probability in that sliver.
fn singular_end<L: Law + ?Sized>(law: &L, end: f64) -> bool {
    end.is_finite() && end != 0.0 && law.ln_density(end) == f64::INFINITY
}

/// ∫ g(x) f(x) dx over the pieces between the points (for a law with a density). An end
/// piece at a [`singular_end`] is integrated in the probability instead, ∫ g(Q(u)) du with
/// Q the quantile from that end, which reaches the sliver no x can.
fn law_integral<V: Field, L: Law + ?Sized>(law: &L, g: &mut dyn FnMut(f64) -> V, pts: &[f64], tol: f64) -> V {
    let n = pts.len();
    if n < 2 {
        return V::zero();
    }
    let (mut first, mut last) = (0, n - 1);
    let mut sum = V::zero();
    if n > 2 && singular_end(law, pts[0]) {
        let p = law.cdf(pts[1]);
        let mut h = |u: f64| g(law.quantile(u));
        sum = sum.plus(pieces(&mut h, &[0.0, p], tol));
        first = 1;
    }
    if last > first + 1 && singular_end(law, pts[n - 1]) {
        let q = law.survival(pts[n - 2]);
        let mut h = |u: f64| g(law.upper_quantile(u));
        sum = sum.plus(pieces(&mut h, &[0.0, q], tol));
        last = n - 2;
    }
    let mut f = |x: f64| {
        let d = law.density(x);
        if d == 0.0 {
            V::zero()
        } else {
            g(x).times(d)
        }
    };
    sum.plus(pieces(&mut f, &pts[first..=last], tol))
}

/// E[(X − c)ᵏ] by quadrature (a sum for a count): the independent check of every moment
/// formula here. Ask only for moments that exist.
pub fn moment_by_quadrature<L: Law + ?Sized>(law: &L, k: u32, c: f64) -> f64 {
    expect(law, |x| (x - c).powi(k as i32))
}

/// The entropy −E[ln f(X)] by quadrature (Shannon's, by summation, for a count). A density
/// infinite at an end other than 0 (a beta with b < 1 at 1) leaves an error of about 1e-8:
/// ln f cannot be evaluated within 1e-16 of the end.
pub fn entropy_by_quadrature<L: Law + ?Sized>(law: &L) -> f64 {
    expect(law, |x| -law.ln_density(x))
}

/// ln E[e^{tX}] by quadrature: shifted by t times the median, so that it does not
/// overflow for moderate t. Ask only where the mgf exists.
pub fn cgf_by_quadrature<L: Law + ?Sized>(law: &L, t: f64) -> f64 {
    if t == 0.0 {
        return 0.0;
    }
    let m = law.median();
    let m = if m.is_finite() { m } else { 0.0 };
    expect(law, |x| (t * (x - m)).exp()).ln() + t * m
}

/// The characteristic function by quadrature: E[cos tX] and E[sin tX], the support cut at
/// the quantiles 1e-16 and 1 − 1e-16 and split into pieces of half a period. Absolute
/// error about 1e-13 for a law with light tails; for a heavy tail it needs very many
/// pieces (at most twenty thousand are taken, and the error then grows).
pub fn cf_by_quadrature<L: Law + ?Sized>(law: &L, t: f64) -> (f64, f64) {
    if !law.valid() || t.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if t == 0.0 {
        return (1.0, 0.0);
    }
    if law.discrete() {
        let re = sum_count(law, |k| (t * k).cos());
        let im = sum_count(law, |k| (t * k).sin());
        return (re, im);
    }
    let (lo, hi) = law.support();
    let a = if lo.is_finite() { lo } else { law.quantile(1e-16) };
    let b = if hi.is_finite() { hi } else { law.upper_quantile(1e-16) };
    let mut pts = landmarks(law);
    pts.retain(|x| *x >= a && *x <= b);
    pts.push(a);
    pts.push(b);
    let pts = tidy_points(pts, a, b);
    // pieces no longer than half a period (twenty thousand at most in all)
    let half = PI / t.abs();
    let wanted: f64 = pts.windows(2).map(|w| ((w[1] - w[0]) / half).ceil().max(1.0)).sum();
    let thin = (20_000.0 / wanted).min(1.0);
    let mut fine = vec![pts[0]];
    for w in pts.windows(2) {
        let n = ((w[1] - w[0]) / half * thin).ceil().max(1.0);
        for i in 1..=n as usize {
            fine.push(w[0] + (w[1] - w[0]) * i as f64 / n);
        }
    }
    let mut g = |x: f64| Cx::polar(1.0, t * x);
    law_integral(law, &mut g, &fine, 1e-12).pair()
}

/// The mode found by searching: the highest of the density at 201 quantiles, refined by
/// golden sections between its neighbours (to about 1e-8 of the spread; for a count, the
/// best whole number nearby, the larger on a tie). An end of the support where the
/// density grows without bound counts as the highest point.
pub fn mode_by_search<L: Law + ?Sized>(law: &L) -> f64 {
    if !law.valid() {
        return f64::NAN;
    }
    let (lo, hi) = law.support();
    let grid: Vec<f64> = (0..=200).map(|i| law.quantile((i as f64 + 0.5) / 201.5)).collect();
    let mut best = 0;
    for (i, &x) in grid.iter().enumerate() {
        if law.ln_density(x) > law.ln_density(grid[best]) {
            best = i;
        }
    }
    if law.discrete() {
        return climb(law, grid[best]);
    }
    let a = if best == 0 { lo.max(grid[0] - (grid[1] - grid[0]) * 10.0) } else { grid[best - 1] };
    let b = if best == 200 { hi.min(grid[200] + (grid[200] - grid[199]) * 10.0) } else { grid[best + 1] };
    let x = maximise(|x| law.ln_density(x), a, b);
    // an end where the density grows without bound
    if best == 0 && lo.is_finite() && law.ln_density(lo + (x - lo) * 1e-6) > law.ln_density(x) {
        return lo;
    }
    if best == 200 && hi.is_finite() && law.ln_density(hi - (hi - x) * 1e-6) > law.ln_density(x) {
        return hi;
    }
    x
}

/// The most probable whole number near `start`, found by stepping uphill (the larger on a
/// tie).
fn climb<L: Law + ?Sized>(law: &L, start: f64) -> f64 {
    let (lo, hi) = law.support();
    let mut k = if start.is_finite() { start.max(lo).min(hi).round() } else { lo };
    for _ in 0..10_000_000 {
        let here = law.density(k);
        if k + 1.0 <= hi && here > 0.0 && law.density(k + 1.0) >= here {
            k += 1.0;
        } else if k - 1.0 >= lo && law.density(k - 1.0) > here {
            k -= 1.0;
        } else {
            break;
        }
    }
    k
}

/// A step to take when looking for a bracket: the standard deviation, or 1 where there is
/// none (the search doubles it). Never from quantiles, which may be searched for with it.
fn spread<L: Law + ?Sized>(law: &L) -> f64 {
    law.variance().filter(|v| v.is_finite() && *v > 0.0).map_or(1.0, f64::sqrt)
}

/// The least whole number k in the support with `ok(k)`, where `ok` is false below some
/// point and true from it on, found by doubling out from `start` and halving back.
fn least_count(lo: f64, hi: f64, start: f64, step: f64, mut ok: impl FnMut(f64) -> bool) -> f64 {
    let step = step.max(1.0).ceil();
    let mut b = start.max(lo).min(hi).round();
    let mut a;
    if ok(b) {
        // walk down until it fails
        let mut w = step;
        a = b - w;
        while a > lo && ok(a) {
            b = a;
            w *= 2.0;
            a = (b - w).max(lo);
            if w > 1e300 {
                break;
            }
        }
        if a <= lo {
            a = lo;
            if ok(a) {
                return a;
            }
        }
    } else {
        let mut w = step;
        a = b;
        b = (a + w).min(hi);
        while !ok(b) {
            if b >= hi {
                return hi;
            }
            a = b;
            w *= 2.0;
            b = (a + w).min(hi);
            if w > 1e300 {
                return hi;
            }
        }
    }
    // ok(a) is false, ok(b) true
    while b - a > 1.0 {
        let m = (0.5 * (a + b)).floor();
        let m = if m <= a { a + 1.0 } else { m };
        if m <= a || m >= b {
            // (beyond 2⁵³ neighbouring numbers are more than 1 apart: nothing lies between)
            break;
        }
        if ok(m) {
            b = m;
        } else {
            a = m;
        }
    }
    b
}

/// The quantile found by searching: for a count, the least k with cdf(k) ≥ p (by
/// doubling and halving); otherwise the root of cdf(x) = p by Brent's method (of
/// survival(x) = 1 − p above the median, where that keeps more digits), to a few units in
/// the last place.
pub fn quantile_by_search<L: Law + ?Sized>(law: &L, p: f64) -> f64 {
    if !law.valid() || p.is_nan() {
        return f64::NAN;
    }
    let (lo, hi) = law.support();
    if p <= 0.0 {
        return lo;
    }
    if p >= 1.0 {
        return hi;
    }
    let centre = law.mean().filter(|m| m.is_finite()).unwrap_or(0.0).max(lo).min(hi);
    let step = spread(law);
    if law.discrete() {
        let guess = (centre + step * normal_quantile(p)).max(lo).min(hi);
        return least_count(lo, hi, guess, step, |k| law.cdf(k) >= p);
    }
    let g = |x: f64| if p <= 0.5 { law.cdf(x) - p } else { (1.0 - p) - law.survival(x) };
    bracket_and_solve(lo, hi, centre, step, g)
}

/// The root of an increasing g, bracketed by stepping out from `centre` (doubling the
/// step) or from the ends of the support where they are finite.
fn bracket_and_solve(lo: f64, hi: f64, centre: f64, step: f64, g: impl Fn(f64) -> f64) -> f64 {
    let mut a = if lo.is_finite() { lo } else { centre - step };
    let mut b = if hi.is_finite() { hi } else { centre + step };
    let mut w = step;
    while !lo.is_finite() && g(a) > 0.0 && w < 1e300 {
        w *= 2.0;
        a = centre - w;
    }
    w = step;
    while !hi.is_finite() && g(b) < 0.0 && w < 1e300 {
        w *= 2.0;
        b = centre + w;
    }
    find_root(g, a, b).unwrap_or(f64::NAN)
}

/// The upper quantile found by searching: for a count, the least k with survival(k) ≤
/// q; otherwise the root of ln survival(x) = ln q (in logarithms, so that q = 1e-300 is
/// found as well as q = 0.1).
pub fn quantile_upper_by_search<L: Law + ?Sized>(law: &L, q: f64) -> f64 {
    if !law.valid() || q.is_nan() {
        return f64::NAN;
    }
    let (lo, hi) = law.support();
    if q >= 1.0 {
        return lo;
    }
    if q <= 0.0 {
        return hi;
    }
    if q >= 0.5 && !law.discrete() {
        return law.quantile(1.0 - q);
    }
    let centre = law.median().max(lo).min(hi);
    let step = spread(law);
    if law.discrete() {
        return least_count(lo, hi, centre, step, |k| law.survival(k) <= q);
    }
    let lq = q.ln();
    let g = |x: f64| lq - law.survival(x).ln().max(-1e10);
    let a = centre;
    let mut b = if hi.is_finite() { hi } else { centre + step };
    let mut w = step;
    while !hi.is_finite() && g(b) < 0.0 && w < 1e300 {
        w *= 2.0;
        b = centre + w;
    }
    find_root(g, a, b).unwrap_or(f64::NAN)
}

/// Brings the characteristic function of −X from that of X, and of a + bX.
fn cf_affine(cf: (f64, f64), a: f64, t: f64) -> (f64, f64) {
    (Cx::new(cf.0, cf.1) * Cx::polar(1.0, a * t)).pair()
}

// ----- probabilities of counts in logarithms (Loader's method) ---------------------------

/// ln Γ(n + 1) − (n + ½) ln n + n − ln √(2π): the error in Stirling's formula, for n ≥ 0.
fn stirlerr(n: f64) -> f64 {
    if n <= 15.0 {
        if n == 0.0 {
            return 0.0;
        }
        return ln_gamma1p(n) - (n + 0.5) * n.ln() + n - LN_SQRT_2PI;
    }
    const S0: f64 = 1.0 / 12.0;
    const S1: f64 = 1.0 / 360.0;
    const S2: f64 = 1.0 / 1260.0;
    const S3: f64 = 1.0 / 1680.0;
    const S4: f64 = 1.0 / 1188.0;
    let nn = n * n;
    if n > 500.0 {
        return (S0 - S1 / nn) / n;
    }
    if n > 80.0 {
        return (S0 - (S1 - S2 / nn) / nn) / n;
    }
    if n > 35.0 {
        return (S0 - (S1 - (S2 - S3 / nn) / nn) / nn) / n;
    }
    (S0 - (S1 - (S2 - (S3 - S4 / nn) / nn) / nn) / nn) / n
}

/// x ln(x / m) + m − x, kept accurate where x is near m (the deviance part of Loader's
/// formulas).
fn bd0(x: f64, m: f64) -> f64 {
    if x == 0.0 {
        return m;
    }
    if (x - m).abs() < 0.1 * (x + m) {
        let v = (x - m) / (x + m);
        let mut s = (x - m) * v;
        let mut ej = 2.0 * x * v;
        let v2 = v * v;
        for j in 1..1000 {
            ej *= v2;
            let s1 = s + ej / (2 * j + 1) as f64;
            if s1 == s {
                return s1;
            }
            s = s1;
        }
        return s;
    }
    x * (x / m).ln() + m - x
}

/// ln of the binomial probability C(n, x) pˣ qⁿ⁻ˣ (q = 1 − p given separately so that
/// either may be tiny), for real 0 ≤ x ≤ n, accurate to about 1e-15 for any n (Loader's
/// saddle-point form; `ln_choose` loses digits for large n).
fn ln_binom_raw(x: f64, n: f64, p: f64, q: f64) -> f64 {
    if x < 0.0 || x > n {
        return f64::NEG_INFINITY;
    }
    if p == 0.0 {
        return if x == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if q == 0.0 {
        return if x == n { 0.0 } else { f64::NEG_INFINITY };
    }
    if x == 0.0 {
        if n == 0.0 {
            return 0.0;
        }
        return if p < 0.1 { -bd0(n, n * q) - n * p } else { n * q.ln() };
    }
    if x == n {
        return if q < 0.1 { -bd0(n, n * p) - n * q } else { n * p.ln() };
    }
    let lc = stirlerr(n) - stirlerr(x) - stirlerr(n - x) - bd0(x, n * p) - bd0(n - x, n * q);
    lc - 0.5 * ((2.0 * PI).ln() + x.ln() + (-x / n).ln_1p())
}

/// ln of the Poisson probability e^{−m} mˣ / x! for real x ≥ 0 (Loader's form).
fn ln_poisson_raw(x: f64, m: f64) -> f64 {
    if m == 0.0 {
        return if x == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if x == 0.0 {
        return -m;
    }
    -stirlerr(x) - bd0(x, m) - 0.5 * ((2.0 * PI).ln() + x.ln())
}

/// Whether x is a whole number in [lo, hi].
fn whole_in(x: f64, lo: f64, hi: f64) -> bool {
    x >= lo && x <= hi && x == x.floor() && x.is_finite()
}

// ----- the fourteen of stats::Dist --------------------------------------------------------

/// [`Dist`] behind the one interface.
///
/// Its own methods (`pdf`, `cdf`, `quantile`, `mean`, `variance`, `sample`) are used as
/// they are, except where they lose digits in a tail, and there the trait's methods
/// differ: through the trait (`Law::cdf(&d, x)`, or any generic code) the Cauchy's lower
/// tail is computed as atan2(1, −z)/π rather than ½ + atan(z)/π (which is 0 below
/// −1e16 and has a relative error of 1e-4 at −1e12); the binomial's lower tail as
/// I₁₋ₚ(n − k, k + 1) rather than 1 − Iₚ(k + 1, n − k) (which is 0 or wrong below 1e-16);
/// the geometric's as −expm1(k ln1p(−p)) rather than 1 − (1 − p)ᵏ (wrong for p below
/// 1e-8); and the binomial's and Poisson's probabilities by Loader's saddle-point form
/// (accurate to 1e-15 for any n, where `ln_choose` loses a digit per factor of ten in n
/// beyond a thousand). Quantiles of those three go through the corrected cdf.
///
/// Conventions are those of `Dist`: the exponential and gamma take a rate; the geometric
/// counts the try on which the first success comes (1, 2, …; for the number of failures
/// before it, subtract 1, or use [`NegativeBinomial`] with r = 1); the log-normal's `mu`
/// and `sigma` are the mean and standard deviation of its logarithm.
impl Law for Dist {
    fn valid(&self) -> bool {
        Dist::valid(self)
    }

    fn discrete(&self) -> bool {
        Dist::discrete(self)
    }

    fn support(&self) -> (f64, f64) {
        Dist::support(self)
    }

    fn density(&self, x: f64) -> f64 {
        match *self {
            Dist::Binomial { .. } | Dist::Poisson { .. } => Law::ln_density(self, x).exp(),
            _ => self.pdf(x),
        }
    }

    fn ln_density(&self, x: f64) -> f64 {
        if !Dist::valid(self) || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = Dist::support(self);
        if x < lo || x > hi || x.is_infinite() || (Dist::discrete(self) && x != x.floor()) {
            return f64::NEG_INFINITY;
        }
        match *self {
            Dist::Normal { mean, sd } => {
                let z = (x - mean) / sd;
                -0.5 * z * z - sd.ln() - LN_SQRT_2PI
            }
            Dist::Uniform { lo, hi } => -(hi - lo).ln(),
            Dist::Exponential { rate } => rate.ln() - rate * x,
            Dist::Gamma { shape, rate } => ln_gamma_density(shape, rate, x),
            Dist::ChiSquare { df } => ln_gamma_density(0.5 * df, 0.5, x),
            Dist::Beta { a, b } => {
                if x == 0.0 || x == 1.0 {
                    return self.pdf(x).ln();
                }
                (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - ln_beta(a, b)
            }
            Dist::StudentT { df } if df <= 1e6 => {
                ln_gamma(0.5 * (df + 1.0)) - ln_gamma(0.5 * df) - 0.5 * (df * PI).ln() - 0.5 * (df + 1.0) * (x * x / df).ln_1p()
            }
            Dist::F { d1, d2 } if x > 0.0 => 0.5 * (d1 * (d1 * x).ln() + d2 * d2.ln() - (d1 + d2) * (d1 * x + d2).ln()) - x.ln() - ln_beta(0.5 * d1, 0.5 * d2),
            Dist::Cauchy { centre, scale } => {
                let z = (x - centre) / scale;
                -(PI * scale).ln() - (z * z).ln_1p()
            }
            Dist::LogNormal { mu, sigma } => {
                if x <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                let z = (x.ln() - mu) / sigma;
                -0.5 * z * z - (x * sigma).ln() - LN_SQRT_2PI
            }
            Dist::Bernoulli { p } => {
                if x == 1.0 {
                    p.ln()
                } else {
                    (-p).ln_1p()
                }
            }
            Dist::Binomial { n, p } => ln_binom_raw(x, n as f64, p, 1.0 - p),
            Dist::Poisson { mean } => ln_poisson_raw(x, mean),
            Dist::Geometric { p } => {
                if p == 1.0 {
                    return if x == 1.0 { 0.0 } else { f64::NEG_INFINITY };
                }
                (x - 1.0) * (-p).ln_1p() + p.ln()
            }
            _ => self.pdf(x).ln(),
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if !Dist::valid(self) || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = Dist::support(self);
        if x < lo {
            return 0.0;
        }
        if x >= hi {
            return 1.0;
        }
        match *self {
            Dist::Cauchy { centre, scale } => 1f64.atan2(-(x - centre) / scale) / PI,
            Dist::Binomial { n, p } => {
                let k = x.floor();
                if p == 0.0 {
                    return 1.0;
                }
                if p == 1.0 {
                    return 0.0;
                }
                beta_i(n as f64 - k, k + 1.0, 1.0 - p)
            }
            Dist::Geometric { p } => -(x.floor() * (-p).ln_1p()).exp_m1(),
            _ => Dist::cdf(self, x),
        }
    }

    fn survival(&self, x: f64) -> f64 {
        if !Dist::valid(self) || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = Dist::support(self);
        if x < lo {
            return 1.0;
        }
        if x >= hi {
            return 0.0;
        }
        match *self {
            Dist::Normal { mean, sd } => normal_cdf(-(x - mean) / sd),
            Dist::Uniform { lo, hi } => (hi - x) / (hi - lo),
            Dist::Exponential { rate } => (-rate * x).exp(),
            Dist::Gamma { shape, rate } => gamma_q(shape, rate * x),
            Dist::Beta { a, b } => beta_i(b, a, 1.0 - x),
            Dist::ChiSquare { df } => gamma_q(0.5 * df, 0.5 * x),
            Dist::StudentT { .. } => Dist::cdf(self, -x),
            Dist::F { d1, d2 } => beta_i(0.5 * d2, 0.5 * d1, d2 / (d1 * x + d2)),
            Dist::Cauchy { centre, scale } => 1f64.atan2((x - centre) / scale) / PI,
            Dist::LogNormal { mu, sigma } => {
                if x <= 0.0 {
                    1.0
                } else {
                    normal_cdf(-(x.ln() - mu) / sigma)
                }
            }
            Dist::Bernoulli { p } => p,
            Dist::Binomial { n, p } => {
                let k = x.floor();
                if p == 0.0 {
                    return 0.0;
                }
                if p == 1.0 {
                    return 1.0;
                }
                beta_i(k + 1.0, n as f64 - k, p)
            }
            Dist::Poisson { mean } => gamma_p(x.floor() + 1.0, mean),
            Dist::Geometric { p } => (x.floor() * (-p).ln_1p()).exp(),
        }
    }

    fn quantile(&self, p: f64) -> f64 {
        if !Dist::valid(self) || p.is_nan() {
            return f64::NAN;
        }
        match *self {
            Dist::Binomial { .. } => quantile_by_search(self, p),
            Dist::Geometric { p: s } => {
                if p <= 0.0 {
                    return 1.0;
                }
                if p >= 1.0 {
                    return f64::INFINITY;
                }
                if s == 1.0 {
                    return 1.0;
                }
                let guess = ((-p).ln_1p() / (-s).ln_1p()).ceil().max(1.0);
                least_count(1.0, f64::INFINITY, guess, 1.0, |k| Law::cdf(self, k) >= p)
            }
            Dist::Cauchy { centre, scale } if p > 0.0 && p < 1.0 => {
                // (from the nearer end, so that both tails keep their digits)
                if p < 0.5 {
                    centre - scale / (PI * p).tan()
                } else {
                    centre + scale / (PI * (1.0 - p)).tan()
                }
            }
            _ => Dist::quantile(self, p),
        }
    }

    fn upper_quantile(&self, q: f64) -> f64 {
        if !Dist::valid(self) || q.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = Dist::support(self);
        if q >= 1.0 {
            return lo;
        }
        if q <= 0.0 {
            return hi;
        }
        match *self {
            Dist::Normal { mean, sd } => mean - sd * normal_quantile(q),
            Dist::LogNormal { mu, sigma } => (mu - sigma * normal_quantile(q)).exp(),
            Dist::Exponential { rate } => -q.ln() / rate,
            Dist::Uniform { lo, hi } => hi - (hi - lo) * q,
            Dist::Cauchy { centre, scale } => centre + scale / (PI * q).tan(),
            Dist::StudentT { .. } => -Law::quantile(self, q),
            _ => quantile_upper_by_search(self, q),
        }
    }

    fn median(&self) -> f64 {
        match *self {
            Dist::Normal { mean, .. } => mean,
            Dist::Cauchy { centre, .. } if Dist::valid(self) => centre,
            Dist::StudentT { .. } if Dist::valid(self) => 0.0,
            Dist::LogNormal { mu, .. } if Dist::valid(self) => mu.exp(),
            _ => Law::quantile(self, 0.5),
        }
    }

    fn mode(&self) -> Option<f64> {
        if !Dist::valid(self) {
            return None;
        }
        match *self {
            Dist::Normal { mean, .. } => Some(mean),
            Dist::Uniform { .. } => None,
            Dist::Exponential { .. } => Some(0.0),
            Dist::Gamma { shape, rate } => Some(((shape - 1.0) / rate).max(0.0)),
            Dist::ChiSquare { df } => Some((df - 2.0).max(0.0)),
            Dist::Beta { a, b } => {
                if a > 1.0 && b > 1.0 {
                    Some((a - 1.0) / (a + b - 2.0))
                } else if a == 1.0 && b == 1.0 || a < 1.0 && b < 1.0 {
                    None
                } else if a <= 1.0 && b >= 1.0 {
                    Some(0.0)
                } else {
                    Some(1.0)
                }
            }
            Dist::StudentT { .. } => Some(0.0),
            Dist::F { d1, d2 } => Some(if d1 > 2.0 { (d1 - 2.0) / d1 * d2 / (d2 + 2.0) } else { 0.0 }),
            Dist::Cauchy { centre, .. } => Some(centre),
            Dist::LogNormal { mu, sigma } => Some((mu - sigma * sigma).exp()),
            Dist::Bernoulli { p } => Some(if p >= 0.5 { 1.0 } else { 0.0 }),
            Dist::Binomial { n, p } => Some(((n as f64 + 1.0) * p).floor().min(n as f64)),
            Dist::Poisson { mean } => Some(mean.floor()),
            Dist::Geometric { .. } => Some(1.0),
        }
    }

    fn mean(&self) -> Option<f64> {
        Dist::mean(self)
    }

    fn variance(&self) -> Option<f64> {
        Dist::variance(self)
    }

    fn skewness(&self) -> Option<f64> {
        if !Dist::valid(self) {
            return None;
        }
        match *self {
            Dist::Normal { .. } | Dist::Uniform { .. } => Some(0.0),
            Dist::Exponential { .. } => Some(2.0),
            Dist::Gamma { shape, .. } => Some(2.0 / shape.sqrt()),
            Dist::ChiSquare { df } => Some((8.0 / df).sqrt()),
            Dist::Beta { a, b } => Some(2.0 * (b - a) * (a + b + 1.0).sqrt() / ((a + b + 2.0) * (a * b).sqrt())),
            Dist::StudentT { df } => (df > 3.0).then_some(0.0),
            Dist::F { d1, d2 } => (d2 > 6.0).then(|| (2.0 * d1 + d2 - 2.0) * (8.0 * (d2 - 4.0)).sqrt() / ((d2 - 6.0) * (d1 * (d1 + d2 - 2.0)).sqrt())),
            Dist::Cauchy { .. } => None,
            Dist::LogNormal { sigma, .. } => {
                let w = (sigma * sigma).exp_m1();
                Some((w + 3.0) * w.sqrt())
            }
            Dist::Bernoulli { p } => (p > 0.0 && p < 1.0).then(|| (1.0 - 2.0 * p) / (p * (1.0 - p)).sqrt()),
            Dist::Binomial { n, p } => (n > 0 && p > 0.0 && p < 1.0).then(|| (1.0 - 2.0 * p) / (n as f64 * p * (1.0 - p)).sqrt()),
            Dist::Poisson { mean } => Some(1.0 / mean.sqrt()),
            Dist::Geometric { p } => (p < 1.0).then(|| (2.0 - p) / (1.0 - p).sqrt()),
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if !Dist::valid(self) {
            return None;
        }
        match *self {
            Dist::Normal { .. } => Some(0.0),
            Dist::Uniform { .. } => Some(-1.2),
            Dist::Exponential { .. } => Some(6.0),
            Dist::Gamma { shape, .. } => Some(6.0 / shape),
            Dist::ChiSquare { df } => Some(12.0 / df),
            Dist::Beta { a, b } => {
                let s = a + b;
                Some(6.0 * ((a - b) * (a - b) * (s + 1.0) - a * b * (s + 2.0)) / (a * b * (s + 2.0) * (s + 3.0)))
            }
            Dist::StudentT { df } => (df > 4.0).then(|| 6.0 / (df - 4.0)),
            Dist::F { d1, d2 } => (d2 > 8.0).then(|| {
                12.0 * (d1 * (5.0 * d2 - 22.0) * (d1 + d2 - 2.0) + (d2 - 4.0) * (d2 - 2.0) * (d2 - 2.0)) / (d1 * (d2 - 6.0) * (d2 - 8.0) * (d1 + d2 - 2.0))
            }),
            Dist::Cauchy { .. } => None,
            Dist::LogNormal { sigma, .. } => {
                let s2 = sigma * sigma;
                Some((4.0 * s2).exp() + 2.0 * (3.0 * s2).exp() + 3.0 * (2.0 * s2).exp() - 6.0)
            }
            Dist::Bernoulli { p } => (p > 0.0 && p < 1.0).then(|| (1.0 - 6.0 * p * (1.0 - p)) / (p * (1.0 - p))),
            Dist::Binomial { n, p } => (n > 0 && p > 0.0 && p < 1.0).then(|| (1.0 - 6.0 * p * (1.0 - p)) / (n as f64 * p * (1.0 - p))),
            Dist::Poisson { mean } => Some(1.0 / mean),
            Dist::Geometric { p } => (p < 1.0).then(|| 6.0 + p * p / (1.0 - p)),
        }
    }

    fn entropy(&self) -> Option<f64> {
        if !Dist::valid(self) {
            return None;
        }
        Some(match *self {
            Dist::Normal { sd, .. } => 0.5 + LN_SQRT_2PI + sd.ln(),
            Dist::Uniform { lo, hi } => (hi - lo).ln(),
            Dist::Exponential { rate } => 1.0 - rate.ln(),
            Dist::Gamma { shape, rate } => shape - rate.ln() + ln_gamma(shape) + (1.0 - shape) * digamma(shape),
            Dist::ChiSquare { df } => {
                let k = 0.5 * df;
                k + LN_2 + ln_gamma(k) + (1.0 - k) * digamma(k)
            }
            Dist::Beta { a, b } => ln_beta(a, b) - (a - 1.0) * digamma(a) - (b - 1.0) * digamma(b) + (a + b - 2.0) * digamma(a + b),
            Dist::StudentT { df } => 0.5 * (df + 1.0) * (digamma(0.5 * (df + 1.0)) - digamma(0.5 * df)) + 0.5 * df.ln() + ln_beta(0.5 * df, 0.5),
            Dist::F { d1, d2 } => {
                let (a, b) = (0.5 * d1, 0.5 * d2);
                ln_beta(a, b) - (a - 1.0) * (digamma(a) - digamma(b)) + (a + b) * (digamma(a + b) - digamma(b)) + (d2 / d1).ln()
            }
            Dist::Cauchy { scale, .. } => (4.0 * PI * scale).ln(),
            Dist::LogNormal { mu, sigma } => mu + 0.5 + LN_SQRT_2PI + sigma.ln(),
            Dist::Bernoulli { p } => -xlnx(p) - xlnx(1.0 - p),
            Dist::Binomial { .. } | Dist::Poisson { .. } => sum_count(self, |k| -Law::ln_density(self, k)),
            Dist::Geometric { p } => (-xlnx(1.0 - p) - xlnx(p)) / p,
        })
    }

    fn cgf(&self, t: f64) -> Option<f64> {
        if !Dist::valid(self) || t.is_nan() {
            return None;
        }
        if t == 0.0 {
            return Some(0.0);
        }
        match *self {
            Dist::Normal { mean, sd } => Some(mean * t + 0.5 * sd * sd * t * t),
            Dist::Uniform { lo, hi } => Some(t * lo + ln_expm1_ratio(t * (hi - lo))),
            Dist::Exponential { rate } => (t < rate).then(|| -(-t / rate).ln_1p()),
            Dist::Gamma { shape, rate } => (t < rate).then(|| -shape * (-t / rate).ln_1p()),
            Dist::ChiSquare { df } => (t < 0.5).then(|| -0.5 * df * (-2.0 * t).ln_1p()),
            Dist::Beta { a, b } => Some(ln_kummer(a, a + b, t)),
            Dist::StudentT { .. } | Dist::F { .. } | Dist::Cauchy { .. } => None,
            Dist::LogNormal { mu, sigma } => (t < 0.0).then(|| lognormal_cgf(mu, sigma, t)),
            Dist::Bernoulli { p } => Some(bernoulli_cgf(p, t)),
            Dist::Binomial { n, p } => Some(n as f64 * bernoulli_cgf(p, t)),
            Dist::Poisson { mean } => Some(mean * t.exp_m1()),
            Dist::Geometric { p } => {
                if p == 1.0 {
                    return Some(t);
                }
                let lq = (-p).ln_1p();
                (t < -lq).then(|| p.ln() + t - (-(t + lq).exp_m1()).ln())
            }
        }
    }

    fn cf(&self, t: f64) -> (f64, f64) {
        if !Dist::valid(self) || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        match *self {
            Dist::Normal { mean, sd } => Cx::polar((-0.5 * sd * sd * t * t).exp(), mean * t).pair(),
            Dist::Uniform { lo, hi } => {
                let h = 0.5 * t * (hi - lo);
                Cx::polar(h.sin() / h, 0.5 * t * (lo + hi)).pair()
            }
            Dist::Exponential { rate } => (Cx::real(rate) / Cx::new(rate, -t)).pair(),
            Dist::Gamma { shape, rate } => Cx::new(1.0, -t / rate).powf(-shape).pair(),
            Dist::ChiSquare { df } => Cx::new(1.0, -2.0 * t).powf(-0.5 * df).pair(),
            Dist::Beta { .. } => cf_by_quadrature(self, t),
            Dist::StudentT { df } => (student_cf(df, t), 0.0),
            Dist::F { d1, d2 } => f_cf(d1, d2, t),
            Dist::Cauchy { centre, scale } => Cx::polar((-scale * t.abs()).exp(), centre * t).pair(),
            Dist::LogNormal { mu, sigma } => lognormal_cf(mu, sigma, t),
            Dist::Bernoulli { p } => (1.0 - p + p * t.cos(), p * t.sin()),
            Dist::Binomial { n, p } => Cx::new(1.0 - p + p * t.cos(), p * t.sin()).powf(n as f64).pair(),
            Dist::Poisson { mean } => Cx::polar((mean * (t.cos() - 1.0)).exp(), mean * t.sin()).pair(),
            Dist::Geometric { p } => {
                let e = Cx::polar(1.0, t);
                (e.scale(p) / (Cx::ONE - e.scale(1.0 - p))).pair()
            }
        }
    }

    fn sample(&self, rng: &mut Rng) -> f64 {
        Dist::sample(self, rng)
    }
}

/// ln of the gamma density of this shape and rate at x ≥ 0.
fn ln_gamma_density(shape: f64, rate: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if shape < 1.0 {
            f64::INFINITY
        } else if shape == 1.0 {
            rate.ln()
        } else {
            f64::NEG_INFINITY
        };
    }
    shape * rate.ln() + (shape - 1.0) * x.ln() - rate * x - ln_gamma(shape)
}

/// ln(1 − p + p eᵗ) without overflow or loss of digits.
fn bernoulli_cgf(p: f64, t: f64) -> f64 {
    if t <= 0.0 {
        (p * t.exp_m1()).ln_1p()
    } else {
        t + ((1.0 - p) * (-t).exp_m1()).ln_1p()
    }
}

/// ln of Kummer's function M(a, c, t) = Σ (a)ⱼ / (c)ⱼ tʲ / j! for a, c > 0 (the mgf of a
/// beta at t is M(a, a + b, t)), summed with positive terms only (through Kummer's
/// transformation M(a, c, t) = eᵗ M(c − a, c, −t) for t < 0) and rescaled as it grows.
fn ln_kummer(a: f64, c: f64, t: f64) -> f64 {
    if t < 0.0 {
        return t + ln_kummer(c - a, c, -t);
    }
    if c - a == 0.0 || t == 0.0 {
        // (c = a: M = eᵗ)
        return if c - a == 0.0 { t } else { 0.0 };
    }
    let (mut sum, mut term, mut offset) = (1.0, 1.0, 0.0);
    let mut j = 0.0;
    while j < 1e6 {
        term *= (a + j) * t / ((c + j) * (j + 1.0));
        sum += term;
        j += 1.0;
        if sum > 1e280 {
            sum *= 1e-280;
            term *= 1e-280;
            offset += 280.0 * std::f64::consts::LN_10;
        }
        if term < 1e-17 * sum && j > t {
            break;
        }
    }
    sum.ln() + offset
}

/// The characteristic function of Student's t, E[exp(−t²ν / 2V)] with V chi-square of ν
/// degrees of freedom (a normal whose variance is ν/V): a smooth integral with no
/// oscillation. Real, since the t is symmetric.
fn student_cf(df: f64, t: f64) -> f64 {
    if t == 0.0 {
        return 1.0;
    }
    let v = Dist::ChiSquare { df };
    expect(&v, |w| (-0.5 * t * t * df / w).exp())
}

/// The characteristic function of F(d1, d2): E[(1 − 2it d2 / (d1 V))^(−d1/2)] with V
/// chi-square of d2 (the chi-square on top has characteristic function (1 − 2is)^(−d1/2)).
fn f_cf(d1: f64, d2: f64, t: f64) -> (f64, f64) {
    let v = Dist::ChiSquare { df: d2 };
    let pts = landmarks(&v);
    let z = integrate_cx(
        |w| {
            let d = v.pdf(w);
            if d == 0.0 {
                return Cx::ZERO;
            }
            let u = 2.0 * t * d2 / (d1 * w);
            // (1 − iu)^(−d1/2) = exp(−(d1/2)(½ ln(1 + u²) − i atan u))
            Cx::polar(d * (-0.25 * d1 * (u * u).ln_1p()).exp(), 0.5 * d1 * u.atan())
        },
        &pts,
    );
    z.pair()
}

/// ln E[exp(t e^{μ+σZ})] for t < 0, by quadrature over Z, scaled by the integrand's peak.
fn lognormal_cgf(mu: f64, sigma: f64, t: f64) -> f64 {
    // φ(z) = t e^{μ+σz} − z²/2 peaks where tσ e^{μ+σz} = z (a negative z)
    let phi = |z: f64| t * (mu + sigma * z).exp() - 0.5 * z * z;
    let dphi = |z: f64| t * sigma * (mu + sigma * z).exp() - z;
    let mut a = -1.0;
    while dphi(a) < 0.0 && a > -1e6 {
        a *= 2.0;
    }
    let peak = find_root(dphi, a, 0.0).unwrap_or(0.0);
    ln_integral_exp(phi, f64::NEG_INFINITY, f64::INFINITY, peak) - LN_SQRT_2PI
}

/// ln ∫ₐᵇ exp(φ(x)) dx for a φ with one peak at `peak`: the integrand is divided by its
/// value there, so that nothing overflows, and the range split at the peak and a few of
/// its widths either side.
fn ln_integral_exp(phi: impl Fn(f64) -> f64, a: f64, b: f64, peak: f64) -> f64 {
    let c = phi(peak);
    let c = if c.is_finite() { c } else { 0.0 };
    // the width from the curvature at the peak
    let h = 1e-4 * peak.abs().max(1e-3);
    let curv = (phi(peak + h) - 2.0 * c + phi(peak - h)) / (h * h);
    let w = if curv < 0.0 && curv.is_finite() { 1.0 / (-curv).sqrt() } else { 1.0 };
    let mut pts = vec![a, peak - 8.0 * w, peak - 2.0 * w, peak, peak + 2.0 * w, peak + 8.0 * w, b];
    pts.retain(|x| *x >= a && *x <= b);
    let pts = tidy_points(pts, a, b);
    let v = integrate_pieces(|x| (phi(x) - c).exp(), &pts);
    c + v.ln()
}

/// The characteristic function of the log-normal: ∫ exp(it e^{μ+σz}) φ(z) dz with the
/// path moved up by iθ (θ = min(π/(2σ), 2.5)), where the integrand decays instead of
/// oscillating without end. Absolute error about 1e-13 (the shift multiplies the
/// integrand by at most e^{θ²/2} ≈ 23 before the parts cancel).
fn lognormal_cf(mu: f64, sigma: f64, t: f64) -> (f64, f64) {
    if t < 0.0 {
        let (re, im) = lognormal_cf(mu, sigma, -t);
        return (re, -im);
    }
    let theta = (FRAC_PI_2 / sigma).min(2.5);
    let (s, c) = (sigma * theta).sin_cos();
    let z = integrate_cx(
        |z| {
            let e = t * (mu + sigma * z).exp();
            // exp(i t e^{μ+σ(z+iθ)} − (z + iθ)²/2) / √(2π)
            let re = -e * s - 0.5 * (z * z - theta * theta) - LN_SQRT_2PI;
            let im = e * c - z * theta;
            if re < -745.0 {
                Cx::ZERO
            } else {
                Cx::polar(re.exp(), im)
            }
        },
        &[f64::NEG_INFINITY, 0.0, f64::INFINITY],
    );
    z.pair()
}

/// E[exp(i t x(Y))] for Y gamma of this shape and rate 1, along the ray arg y = θ in the
/// right half-plane, where the integrand decays instead of oscillating: x must be
/// analytic there, and θ chosen (by the caller) so that t·Im x(y) ≥ 0 along the ray.
fn ray_cf(t: f64, shape: f64, theta: f64, x: impl Fn(Cx) -> Cx) -> (f64, f64) {
    let rot = Cx::polar(1.0, theta);
    let lg = ln_gamma(shape);
    let z = integrate_cx(
        |r| {
            let y = rot.scale(r);
            let e = Cx::I * x(y).scale(t) + Cx::new((shape - 1.0) * r.ln() - lg, (shape - 1.0) * theta) - y;
            if e.re < -745.0 {
                Cx::ZERO
            } else {
                e.exp() * rot
            }
        },
        &[0.0, 1.0, f64::INFINITY],
    );
    z.pair()
}

// ----- the further distributions ------------------------------------------------------------

/// What the moments of V = e^{ξW} come to, W a standard Gumbel for maxima (W = −ln E, E
/// exponential of mean 1). The generalised extreme value law is μ + σ(V − 1)/ξ, the
/// Weibull λV with ξ = −1/k, the Fréchet sV with ξ = 1/α, so all three take their
/// moments from here.
#[derive(Clone, Copy, Debug)]
struct GumbelPower {
    /// ln E[V] = ln Γ(1 − ξ) (for ξ < 1).
    k1: f64,
    /// E[(R − 1)²] / ξ² with R = V / E[V]: smooth through ξ = 0, where it is ζ(2) = π²/6
    /// (for ξ < 1/2).
    s2: Option<f64>,
    /// The skewness of (V − 1)/ξ (for ξ < 1/3); the skewness of V is this times the sign
    /// of ξ.
    skew: Option<f64>,
    /// The excess kurtosis of V (for ξ < 1/4).
    kurt: Option<f64>,
}

/// The moments of V = e^{ξW} (see [`GumbelPower`]). With Dⱼ = ln Γ(1 − jξ) − j ln Γ(1 − ξ),
/// E[(R−1)²] = e^{D₂} − 1, and the third and fourth central moments are rearranged so that
/// no two large numbers are subtracted: for |ξ| ≤ 0.1 the Dⱼ come from their power series
/// in ξ (Σ ζ(k)(jᵏ − j)ξᵏ/k), so all of it is accurate to about 1e-14 right through ξ = 0.
fn gumbel_power(xi: f64) -> GumbelPower {
    let k1 = if xi < 1.0 { ln_gamma1p(-xi) } else { f64::NAN };
    let em1r = |x: f64| if x.abs() < 1e-300 { 1.0 } else { x.exp_m1() / x };
    let (a_over, c3_over, d4_over);
    if xi.abs() <= 0.1 {
        let z = zeta_table();
        let (mut sa, mut sc, mut sd) = (0.0, 0.0, 0.0);
        for k in 2..=64usize {
            let kf = k as f64;
            let (p2, p3, p4) = (2f64.powi(k as i32), 3f64.powi(k as i32), 4f64.powi(k as i32));
            sa += z[k] * (p2 - 2.0) * xi.powi(k as i32 - 2) / kf;
            if k >= 3 {
                sc += z[k] * (p3 - 3.0 * p2 + 3.0) * xi.powi(k as i32 - 3) / kf;
            }
            if k >= 4 {
                sd += z[k] * (p4 - 4.0 * p3 + 6.0 * p2 - 4.0) * xi.powi(k as i32 - 4) / kf;
            }
        }
        (a_over, c3_over, d4_over) = (sa, sc, sd);
    } else {
        let kj = |j: f64| if j * xi < 1.0 { ln_gamma1p(-j * xi) } else { f64::NAN };
        let d2 = kj(2.0) - 2.0 * k1;
        let d3 = kj(3.0) - 3.0 * k1;
        let d4 = kj(4.0) - 4.0 * k1;
        let c3 = d3 - 3.0 * d2;
        a_over = d2 / (xi * xi);
        c3_over = c3 / (xi * xi * xi);
        d4_over = (d4 - 6.0 * d2 - 4.0 * c3) / (xi * xi * xi * xi);
    }
    let a = a_over * xi * xi;
    let s2 = (xi < 0.5).then(|| a_over * em1r(a));
    let c3 = c3_over * xi * xi * xi;
    let d4 = d4_over * xi.powi(4);
    let (skew, kurt);
    if a > 50.0 {
        // (a spread so wide that the leading powers dominate: no cancellation is left)
        let d2 = a;
        let d3 = c3 + 3.0 * a;
        let d4j = d4 + 6.0 * a + 4.0 * c3;
        let base = (-d2).exp_m1().abs();
        skew = (xi < 1.0 / 3.0).then(|| (d3 - 1.5 * d2).exp() * (1.0 - 3.0 * (d2 - d3).exp() + 2.0 * (-d3).exp()) / base.powf(1.5) * xi.signum());
        kurt = (xi < 0.25).then(|| (d4j - 2.0 * d2).exp() * (1.0 - 4.0 * (d3 - d4j).exp() + 6.0 * (d2 - d4j).exp() - 3.0 * (-d4j).exp()) / (base * base) - 3.0);
    } else {
        let s2v = a_over * em1r(a);
        let ea = a.exp();
        let e = c3.exp();
        let c3r = c3_over * em1r(c3);
        let s3 = (3.0 * a).exp() * c3r + s2v * s2v * xi * (ea + 2.0);
        let poly = ea.powi(4) + 2.0 * ea.powi(3) + 3.0 * ea * ea - 3.0;
        let s4 = s2v * s2v * poly
            + (6.0 * a).exp() * e.powi(4) * d4_over * em1r(d4)
            + c3r * ((6.0 * a).exp() * c3r * xi * xi * (e * e + 2.0 * e + 3.0) + 4.0 * (3.0 * a).exp() * 3.0 * a_over * em1r(3.0 * a) * xi);
        skew = (xi < 1.0 / 3.0).then(|| s3 / s2v.powf(1.5));
        kurt = (xi < 0.25).then(|| s4 / (s2v * s2v) - 3.0);
    }
    GumbelPower { k1, s2, skew, kurt }
}

/// E[exp(t x(E))] for E exponential of mean 1, by quadrature over E, as ln: the mgf of a
/// law that is a function of an exponential number, with `peak` where t x(e) − e is
/// largest (or near it).
fn ln_mgf_of_exponential(t: f64, x: impl Fn(f64) -> f64, peak: f64) -> f64 {
    ln_integral_exp(|e| t * x(e) - e, 0.0, f64::INFINITY, peak.max(1e-300))
}

/// The negative binomial: the number of failures before the r-th success in independent
/// tries each succeeding with probability p, P(X = k) = Γ(k + r) / (k! Γ(r)) pʳ (1 − p)ᵏ
/// for k = 0, 1, 2, …; r need not be whole (r > 0, 0 < p ≤ 1; p = 1 is the certainty of
/// 0). The other convention counts the tries, X + r. With r = 1 it is the geometric
/// number of failures (stats' `Geometric` counts tries: subtract 1). It is a Poisson
/// whose mean is gamma-distributed (shape r, rate p/(1 − p)), and so the posterior
/// predictive of the gamma–Poisson pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NegativeBinomial {
    /// The number of successes awaited, r > 0 (need not be whole).
    pub r: f64,
    /// The chance of success on each try, 0 < p ≤ 1.
    pub p: f64,
}

impl Law for NegativeBinomial {
    fn valid(&self) -> bool {
        self.r > 0.0 && self.r.is_finite() && self.p > 0.0 && self.p <= 1.0
    }
    fn discrete(&self) -> bool {
        true
    }
    fn support(&self) -> (f64, f64) {
        (0.0, if self.p == 1.0 { 0.0 } else { f64::INFINITY })
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if !whole_in(x, 0.0, f64::INFINITY) {
            return f64::NEG_INFINITY;
        }
        // (r / (r + k)) × the binomial probability of r successes in r + k tries
        (self.r / (self.r + x)).ln() + ln_binom_raw(self.r, self.r + x, self.p, 1.0 - self.p)
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return 0.0;
        }
        if self.p == 1.0 || x == f64::INFINITY {
            return 1.0;
        }
        beta_i(self.r, x.floor() + 1.0, self.p)
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return 1.0;
        }
        if self.p == 1.0 || x == f64::INFINITY {
            return 0.0;
        }
        beta_i(x.floor() + 1.0, self.r, 1.0 - self.p)
    }
    fn quantile(&self, p: f64) -> f64 {
        quantile_by_search(self, p)
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then(|| if self.r > 1.0 { ((self.r - 1.0) * (1.0 - self.p) / self.p).floor() } else { 0.0 })
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then(|| self.r * (1.0 - self.p) / self.p)
    }
    fn variance(&self) -> Option<f64> {
        self.valid().then(|| self.r * (1.0 - self.p) / (self.p * self.p))
    }
    fn skewness(&self) -> Option<f64> {
        (self.valid() && self.p < 1.0).then(|| (2.0 - self.p) / (self.r * (1.0 - self.p)).sqrt())
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        (self.valid() && self.p < 1.0).then(|| 6.0 / self.r + self.p * self.p / (self.r * (1.0 - self.p)))
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| sum_count(self, |k| -self.ln_density(k)))
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() {
            return None;
        }
        if self.p == 1.0 || t == 0.0 {
            return Some(0.0);
        }
        let lq = (-self.p).ln_1p();
        (t < -lq).then(|| self.r * (self.p.ln() - (-(t + lq).exp_m1()).ln()))
    }
    fn cumulant(&self, k: u32) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        let (r, p, q) = (self.r, self.p, 1.0 - self.p);
        match k {
            1 => Some(r * q / p),
            2 => Some(r * q / (p * p)),
            3 => Some(r * q * (1.0 + q) / p.powi(3)),
            4 => Some(r * q * (1.0 + 4.0 * q + q * q) / p.powi(4)),
            _ => None,
        }
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        // (p / (1 − q e^{it}))^r: 1 − q e^{it} has a positive real part, so the
        // principal power is the continuous one
        let d = Cx::ONE - Cx::polar(1.0 - self.p, t);
        (Cx::real(self.p) / d).powf(self.r).pair()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if self.p == 1.0 {
            return 0.0;
        }
        // a Poisson count whose mean is a gamma draw
        let mean = Dist::Gamma { shape: self.r, rate: self.p / (1.0 - self.p) }.sample(rng);
        if mean > 0.0 && mean.is_finite() {
            Dist::Poisson { mean }.sample(rng)
        } else {
            0.0
        }
    }
}

/// The hypergeometric: the number of successes among `draws` taken without replacement
/// from a `population` of which `successes` are successes. P(X = k) = C(K, k) C(N − K, n −
/// k) / C(N, n) on max(0, n + K − N) … min(n, K). Valid when K ≤ N and n ≤ N (a population
/// of 0 is the certainty of 0). Probabilities by Loader's form, accurate to about 1e-14
/// for populations of any size; the cdf and survival add up the smaller tail directly.
/// As N grows with K/N = p fixed it tends to the binomial (n, p).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hypergeometric {
    /// N, how many items there are.
    pub population: u32,
    /// K ≤ N, how many of them are successes.
    pub successes: u32,
    /// n ≤ N, how many are drawn, without replacement.
    pub draws: u32,
}

impl Hypergeometric {
    fn nkn(&self) -> (f64, f64, f64) {
        (self.population as f64, self.successes as f64, self.draws as f64)
    }
    /// Skewness and excess kurtosis by summation (for populations of three or fewer,
    /// where the closed forms divide by zero).
    fn moments_by_sum(&self) -> (f64, f64) {
        let m = self.mean().unwrap_or(0.0);
        let v = sum_count(self, |k| (k - m).powi(2));
        let s = sum_count(self, |k| (k - m).powi(3)) / v.powf(1.5);
        let c = sum_count(self, |k| (k - m).powi(4)) / (v * v) - 3.0;
        (s, c)
    }
}

impl Law for Hypergeometric {
    fn valid(&self) -> bool {
        self.successes <= self.population && self.draws <= self.population
    }
    fn discrete(&self) -> bool {
        true
    }
    fn support(&self) -> (f64, f64) {
        let (big_n, k, n) = self.nkn();
        ((n + k - big_n).max(0.0), n.min(k))
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if !whole_in(x, lo, hi) {
            return f64::NEG_INFINITY;
        }
        let (big_n, k, n) = self.nkn();
        if n == 0.0 || n == big_n {
            return 0.0;
        }
        // (the binomial probabilities of each part at p = n/N, whose powers cancel)
        let p = n / big_n;
        let q = (big_n - n) / big_n;
        ln_binom_raw(x, k, p, q) + ln_binom_raw(n - x, big_n - k, p, q) - ln_binom_raw(n, big_n, p, q)
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x < lo {
            return 0.0;
        }
        if x >= hi {
            return 1.0;
        }
        let k = x.floor();
        if k < self.mean().unwrap_or(0.0) {
            tail_sum(self, k, lo, -1.0).min(1.0)
        } else {
            (1.0 - tail_sum(self, k + 1.0, hi, 1.0)).max(0.0)
        }
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x < lo {
            return 1.0;
        }
        if x >= hi {
            return 0.0;
        }
        let k = x.floor();
        if k < self.mean().unwrap_or(0.0) {
            (1.0 - tail_sum(self, k, lo, -1.0)).max(0.0)
        } else {
            tail_sum(self, k + 1.0, hi, 1.0).min(1.0)
        }
    }
    fn quantile(&self, p: f64) -> f64 {
        quantile_by_search(self, p)
    }
    fn mode(&self) -> Option<f64> {
        let (big_n, k, n) = self.nkn();
        self.valid().then(|| ((n + 1.0) * (k + 1.0) / (big_n + 2.0)).floor().max(self.support().0).min(self.support().1))
    }
    fn mean(&self) -> Option<f64> {
        let (big_n, k, n) = self.nkn();
        self.valid().then(|| if big_n == 0.0 { 0.0 } else { n * k / big_n })
    }
    fn variance(&self) -> Option<f64> {
        let (big_n, k, n) = self.nkn();
        self.valid().then(|| if big_n <= 1.0 { 0.0 } else { n * k * (big_n - k) * (big_n - n) / (big_n * big_n * (big_n - 1.0)) })
    }
    fn skewness(&self) -> Option<f64> {
        let (big_n, k, n) = self.nkn();
        if !self.valid() || self.variance()? <= 0.0 {
            return None;
        }
        if big_n <= 3.0 {
            return Some(self.moments_by_sum().0);
        }
        Some((big_n - 2.0 * k) * (big_n - 1.0).sqrt() * (big_n - 2.0 * n) / ((n * k * (big_n - k) * (big_n - n)).sqrt() * (big_n - 2.0)))
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        let (big_n, k, n) = self.nkn();
        if !self.valid() || self.variance()? <= 0.0 {
            return None;
        }
        if big_n <= 3.0 {
            return Some(self.moments_by_sum().1);
        }
        let num = (big_n - 1.0) * big_n * big_n * (big_n * (big_n + 1.0) - 6.0 * k * (big_n - k) - 6.0 * n * (big_n - n))
            + 6.0 * n * k * (big_n - k) * (big_n - n) * (5.0 * big_n - 6.0);
        Some(num / (n * k * (big_n - k) * (big_n - n) * (big_n - 2.0) * (big_n - 3.0)))
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| sum_count(self, |k| -self.ln_density(k)))
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        (self.valid() && !t.is_nan()).then(|| finite_cgf(self, t))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        cf_by_quadrature(self, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if self.draws <= 2000 {
            // the draws one by one
            let (mut left, mut good, mut got) = (self.population as f64, self.successes as f64, 0.0);
            for _ in 0..self.draws {
                if unit(rng) * left < good {
                    got += 1.0;
                    good -= 1.0;
                }
                left -= 1.0;
            }
            got
        } else {
            self.quantile(unit(rng))
        }
    }
}

/// ln Σ P(X = k) e^{tk} over a count's finite support, as a running log-sum-exp (over a
/// support of more than two million values, a sum that stops where the terms vanish).
fn finite_cgf<L: Law + ?Sized>(law: &L, t: f64) -> f64 {
    if t == 0.0 {
        return 0.0;
    }
    let (lo, hi) = law.support();
    if hi - lo > 2e6 {
        return cgf_by_quadrature(law, t);
    }
    let (mut m, mut s) = (f64::NEG_INFINITY, 0.0);
    let mut k = lo;
    while k <= hi {
        let v = law.ln_density(k) + t * k;
        if v > m {
            s = s * (m - v).exp() + 1.0;
            m = v;
        } else if v > f64::NEG_INFINITY {
            s += (v - m).exp();
        }
        k += 1.0;
    }
    m + s.ln()
}

/// Every whole number from `lo` to `hi` (inclusive) equally likely, P(X = k) = 1/n with
/// n = hi − lo + 1; valid when lo ≤ hi.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscreteUniform {
    /// The least value.
    pub lo: i64,
    /// The greatest value, at least `lo`.
    pub hi: i64,
}

impl DiscreteUniform {
    fn n(&self) -> f64 {
        (self.hi as i128 - self.lo as i128 + 1) as f64
    }
}

impl Law for DiscreteUniform {
    fn valid(&self) -> bool {
        self.lo <= self.hi
    }
    fn discrete(&self) -> bool {
        true
    }
    fn support(&self) -> (f64, f64) {
        (self.lo as f64, self.hi as f64)
    }
    fn density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if whole_in(x, self.lo as f64, self.hi as f64) {
            1.0 / self.n()
        } else {
            0.0
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x < lo {
            0.0
        } else if x >= hi {
            1.0
        } else {
            (x.floor() - lo + 1.0) / self.n()
        }
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x < lo {
            1.0
        } else if x >= hi {
            0.0
        } else {
            (hi - x.floor()) / self.n()
        }
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if p <= 0.0 {
            return lo;
        }
        let guess = (lo + (p * self.n()).ceil() - 1.0).max(lo).min(hi);
        least_count(lo, hi, guess, 1.0, |k| self.cdf(k) >= p)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        quantile_upper_by_search(self, q)
    }
    fn mode(&self) -> Option<f64> {
        (self.valid() && self.lo == self.hi).then_some(self.lo as f64)
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then_some(0.5 * (self.lo as f64 + self.hi as f64))
    }
    fn variance(&self) -> Option<f64> {
        let n = self.n();
        self.valid().then(|| (n * n - 1.0) / 12.0)
    }
    fn skewness(&self) -> Option<f64> {
        (self.valid() && self.lo < self.hi).then_some(0.0)
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        let n2 = self.n() * self.n();
        (self.valid() && self.lo < self.hi).then(|| -6.0 * (n2 + 1.0) / (5.0 * (n2 - 1.0)))
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| self.n().ln())
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() {
            return None;
        }
        // e^{t lo} (e^{tn} − 1) / (n (e^t − 1))
        let n = self.n();
        Some(t * self.lo as f64 + ln_expm1_ratio(t * n) - ln_expm1_ratio(t))
    }
    fn cumulant(&self, k: u32) -> Option<f64> {
        let n2 = self.n() * self.n();
        match k {
            1 => self.mean(),
            2 => self.variance(),
            3 => self.valid().then_some(0.0),
            4 => self.valid().then(|| -(n2 * n2 - 1.0) / 120.0),
            _ => None,
        }
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let n = self.n();
        let s = (0.5 * t).sin();
        if s == 0.0 {
            // (t a whole multiple of 2π: every e^{itk} is 1)
            return (1.0, 0.0);
        }
        Cx::polar((0.5 * n * t).sin() / (n * s), 0.5 * t * (self.lo as f64 + self.hi as f64)).pair()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        (self.lo as f64 + (unit(rng) * self.n()).floor()).min(self.hi as f64)
    }
}

/// The beta-binomial: a binomial count of n tries whose chance is itself drawn from a
/// beta (a, b); P(X = k) = C(n, k) B(k + a, n − k + b) / B(a, b) on 0 … n (a, b > 0; n = 0
/// is the certainty of 0). The posterior predictive of the beta–binomial pair. Its
/// probabilities go through `ln_beta`, accurate to about 1e-13 for n up to a thousand
/// and losing a digit per factor of ten beyond.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaBinomial {
    /// The number of tries.
    pub n: u32,
    /// The first shape of the beta the chance is drawn from, a > 0.
    pub a: f64,
    /// The second shape, b > 0.
    pub b: f64,
}

impl Law for BetaBinomial {
    fn valid(&self) -> bool {
        self.a > 0.0 && self.a.is_finite() && self.b > 0.0 && self.b.is_finite()
    }
    fn discrete(&self) -> bool {
        true
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n as f64)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if !whole_in(x, 0.0, n) {
            return f64::NEG_INFINITY;
        }
        ln_choose(n, x) + ln_beta(x + self.a, n - x + self.b) - ln_beta(self.a, self.b)
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if x < 0.0 {
            return 0.0;
        }
        if x >= n {
            return 1.0;
        }
        let k = x.floor();
        if k < self.mean().unwrap_or(0.0) {
            tail_sum(self, k, 0.0, -1.0).min(1.0)
        } else {
            (1.0 - tail_sum(self, k + 1.0, n, 1.0)).max(0.0)
        }
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if x < 0.0 {
            return 1.0;
        }
        if x >= n {
            return 0.0;
        }
        let k = x.floor();
        if k < self.mean().unwrap_or(0.0) {
            (1.0 - tail_sum(self, k, 0.0, -1.0)).max(0.0)
        } else {
            tail_sum(self, k + 1.0, n, 1.0).min(1.0)
        }
    }
    fn quantile(&self, p: f64) -> f64 {
        quantile_by_search(self, p)
    }
    fn mode(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        let n = self.n as f64;
        if n == 0.0 {
            return Some(0.0);
        }
        let (a, b) = (self.a, self.b);
        let better = |i: f64, j: f64| self.ln_density(i) >= self.ln_density(j) - 1e-12;
        if a < 1.0 && b < 1.0 {
            // U-shaped: one of the ends
            return Some(if better(n, 0.0) { n } else { 0.0 });
        }
        if a < 1.0 && b >= 1.0 {
            return Some(0.0);
        }
        if a >= 1.0 && b < 1.0 {
            return Some(n);
        }
        // one peak: climb from the mode of the beta, scaled
        let mut k = if a + b > 2.0 { (n * (a - 1.0) / (a + b - 2.0)).round() } else { (0.5 * n).round() };
        let mut steps = 0;
        loop {
            steps += 1;
            if k < n && better(k + 1.0, k) && steps < 10_000_000 {
                k += 1.0;
            } else if k > 0.0 && !better(k, k - 1.0) && steps < 10_000_000 {
                k -= 1.0;
            } else {
                return Some(k);
            }
        }
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then(|| self.n as f64 * self.a / (self.a + self.b))
    }
    fn variance(&self) -> Option<f64> {
        let (n, a, b) = (self.n as f64, self.a, self.b);
        self.valid().then(|| n * a * b * (a + b + n) / ((a + b) * (a + b) * (a + b + 1.0)))
    }
    fn skewness(&self) -> Option<f64> {
        let (n, a, b) = (self.n as f64, self.a, self.b);
        (self.valid() && n > 0.0).then(|| (a + b + 2.0 * n) * (b - a) / (a + b + 2.0) * ((1.0 + a + b) / (n * a * b * (n + a + b))).sqrt())
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        let (n, a, b) = (self.n as f64, self.a, self.b);
        let s = a + b;
        (self.valid() && n > 0.0).then(|| {
            s * s * (1.0 + s) / (n * a * b * (s + 2.0) * (s + 3.0) * (s + n))
                * (s * (s - 1.0 + 6.0 * n) + 3.0 * a * b * (n - 2.0) + 6.0 * n * n - 3.0 * a * b * n * (6.0 - n) / s - 18.0 * a * b * n * n / (s * s))
                - 3.0
        })
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| sum_count(self, |k| -self.ln_density(k)))
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        (self.valid() && !t.is_nan()).then(|| finite_cgf(self, t))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        cf_by_quadrature(self, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let p = Dist::Beta { a: self.a, b: self.b }.sample(rng);
        Dist::Binomial { n: self.n, p: p.max(0.0).min(1.0) }.sample(rng)
    }
}

/// The Pareto: P(X > x) = (x_m / x)^α for x ≥ x_m (`scale` x_m > 0, `shape` α > 0), density
/// α x_mᵅ / x^{α+1}. Its moments of order α and above are infinite; the mgf exists only for
/// t ≤ 0. The prior of the Pareto–uniform pair. (scipy's `pareto(b = α, scale = x_m)`.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pareto {
    /// x_m > 0, the least value.
    pub scale: f64,
    /// α > 0, the tail index.
    pub shape: f64,
}

impl Pareto {
    /// E[Xʲ] = α x_mʲ / (α − j), for j < α.
    fn raw(&self, j: f64) -> Option<f64> {
        (self.valid() && self.shape > j).then(|| self.shape * self.scale.powf(j) / (self.shape - j))
    }
}

impl Law for Pareto {
    fn valid(&self) -> bool {
        self.scale > 0.0 && self.scale.is_finite() && self.shape > 0.0 && self.shape.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (self.scale, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < self.scale || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.shape.ln() - self.scale.ln() - (self.shape + 1.0) * (x / self.scale).ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= self.scale {
            return 0.0;
        }
        -(-self.shape * (x / self.scale).ln()).exp_m1()
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= self.scale {
            return 1.0;
        }
        (-self.shape * (x / self.scale).ln()).exp()
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        if p >= 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-(-p.max(0.0)).ln_1p() / self.shape).exp()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        if q >= 1.0 {
            return self.scale;
        }
        self.scale * (-q.max(0.0).ln() / self.shape).exp()
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then_some(self.scale)
    }
    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
    fn mean(&self) -> Option<f64> {
        self.raw(1.0)
    }
    fn variance(&self) -> Option<f64> {
        let a = self.shape;
        (self.valid() && a > 2.0).then(|| self.scale * self.scale * a / ((a - 1.0) * (a - 1.0) * (a - 2.0)))
    }
    fn skewness(&self) -> Option<f64> {
        let a = self.shape;
        (self.valid() && a > 3.0).then(|| 2.0 * (1.0 + a) / (a - 3.0) * ((a - 2.0) / a).sqrt())
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        let a = self.shape;
        (self.valid() && a > 4.0).then(|| 6.0 * (a * a * a + a * a - 6.0 * a - 2.0) / (a * (a - 3.0) * (a - 4.0)))
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| (self.scale / self.shape).ln() + 1.0 / self.shape + 1.0)
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() || t > 0.0 {
            return None;
        }
        if t == 0.0 {
            return Some(0.0);
        }
        // α ∫₁^∞ e^{t x_m u} u^{−α−1} du: the integrand is largest at u = 1
        let (a, s) = (self.shape, t * self.scale);
        let v = quadrature(|u| (s * (u - 1.0) - (a + 1.0) * u.ln()).exp(), 1.0, f64::INFINITY, 1e-13, (1.0 / -s).min(1.0)).value;
        Some(s + a.ln() + v.ln())
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        pareto_cf(self.scale, self.shape, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.scale * (-unit(rng).ln() / self.shape).exp()
    }
}

/// The Pareto's characteristic function α ∫₁^∞ e^{isu} u^{−α−1} du (s = t x_m), with the
/// path turned onto u = 1 + iv, where it decays as e^{−sv}:
/// α i e^{is} ∫₀^∞ e^{−sv} (1 + iv)^{−α−1} dv.
fn pareto_cf(xm: f64, a: f64, t: f64) -> (f64, f64) {
    if t == 0.0 {
        return (1.0, 0.0);
    }
    if t < 0.0 {
        let (re, im) = pareto_cf(xm, a, -t);
        return (re, -im);
    }
    let s = t * xm;
    let z = integrate_cx(|v| Cx::polar((-s * v - 0.5 * (a + 1.0) * (v * v).ln_1p()).exp(), -(a + 1.0) * v.atan()), &[0.0, 1.0, f64::INFINITY]);
    (Cx::I * Cx::polar(a, s) * z).pair()
}

/// The Weibull: P(X > x) = exp(−(x/λ)ᵏ) for x ≥ 0 (`scale` λ > 0, `shape` k > 0); X = λEᵏ
/// with E exponential of mean 1, the exponential at k = 1. The other convention writes
/// exp(−βxᵏ) with β = λ^{−k}. −X is the reversed Weibull, the generalised extreme value
/// law with ξ = −1/k, location −λ and scale λ/k (the limit of a maximum bounded above).
/// (scipy's `weibull_min(c = k, scale = λ)`.) Moments are accurate to about 1e-13 for
/// shapes from 0.05 up; below that they overflow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weibull {
    /// λ > 0.
    pub scale: f64,
    /// k > 0: below 1 the hazard falls, above 1 it rises.
    pub shape: f64,
}

impl Law for Weibull {
    fn valid(&self) -> bool {
        self.scale > 0.0 && self.scale.is_finite() && self.shape > 0.0 && self.shape.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (l, k) = (self.scale, self.shape);
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if k < 1.0 {
                f64::INFINITY
            } else if k == 1.0 {
                -l.ln()
            } else {
                f64::NEG_INFINITY
            };
        }
        let lz = (x / l).ln();
        (k / l).ln() + (k - 1.0) * lz - (k * lz).exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        -(-(x / self.scale).powf(self.shape)).exp_m1()
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        (-(x / self.scale).powf(self.shape)).exp()
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        if p >= 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-(-p.max(0.0)).ln_1p()).powf(1.0 / self.shape)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        if q >= 1.0 {
            return 0.0;
        }
        self.scale * (-q.max(0.0).ln()).powf(1.0 / self.shape)
    }
    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
    fn mode(&self) -> Option<f64> {
        let k = self.shape;
        self.valid().then(|| if k > 1.0 { self.scale * ((k - 1.0) / k).powf(1.0 / k) } else { 0.0 })
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then(|| self.scale * ln_gamma1p(1.0 / self.shape).exp())
    }
    fn variance(&self) -> Option<f64> {
        let g = gumbel_power(-1.0 / self.shape);
        (self.valid()).then(|| (self.scale / self.shape).powi(2) * (2.0 * g.k1).exp() * g.s2.unwrap_or(f64::NAN))
    }
    fn skewness(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        // (the skewness of V = e^{ξW} with ξ = −1/k is minus that of (V − 1)/ξ)
        gumbel_power(-1.0 / self.shape).skew.map(|s| -s)
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        gumbel_power(-1.0 / self.shape).kurt
    }
    fn entropy(&self) -> Option<f64> {
        let k = self.shape;
        self.valid().then(|| EULER_GAMMA * (1.0 - 1.0 / k) + (self.scale / k).ln() + 1.0)
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() {
            return None;
        }
        let (l, k) = (self.scale, self.shape);
        if t == 0.0 {
            return Some(0.0);
        }
        if k == 1.0 {
            return (t * l < 1.0).then(|| -(-t * l).ln_1p());
        }
        if t > 0.0 && k < 1.0 {
            return None;
        }
        // E[exp(tλ E^{1/k})]: for t > 0 (k > 1) the exponent peaks at e* = (tλ/k)^{k/(k−1)}
        let peak = if t > 0.0 { (t * l / k).powf(k / (k - 1.0)) } else { (-t * l / k).powf(k / (k + 1.0)).min(1.0) };
        Some(ln_mgf_of_exponential(t, |e| l * e.powf(1.0 / k), peak))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        let (l, k) = (self.scale, self.shape);
        let theta = t.signum() * (PI / 3.0).min(k * PI / 3.0);
        ray_cf(t, 1.0, theta, |y| (y.ln().scale(1.0 / k)).exp().scale(l))
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.scale * (-unit(rng).ln()).powf(1.0 / self.shape)
    }
}

/// The Gumbel for maxima: P(X ≤ x) = exp(−e^{−(x−μ)/β}) (`location` μ, `scale` β > 0), the
/// limit of the largest of many draws from a law with an exponential tail. The Gumbel for
/// minima is the law of −X: P(X > x) = exp(−e^{(x−μ′)/β}) with μ′ = −μ. Its cumulants are
/// κ₁ = μ + γβ and κₙ = (n − 1)! ζ(n) βⁿ. (scipy's `gumbel_r`.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gumbel {
    /// μ, the mode.
    pub location: f64,
    /// β > 0.
    pub scale: f64,
}

impl Law for Gumbel {
    fn valid(&self) -> bool {
        self.location.is_finite() && self.scale > 0.0 && self.scale.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.location) / self.scale;
        -z - (-z).exp() - self.scale.ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        (-(-(x - self.location) / self.scale).exp()).exp()
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        -(-(-(x - self.location) / self.scale).exp()).exp_m1()
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        self.location - self.scale * (-p.max(0.0).min(1.0).ln()).ln()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        self.location - self.scale * (-(-q.max(0.0).min(1.0)).ln_1p()).ln()
    }
    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then_some(self.location)
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then_some(self.location + EULER_GAMMA * self.scale)
    }
    fn variance(&self) -> Option<f64> {
        self.valid().then(|| PI * PI / 6.0 * self.scale * self.scale)
    }
    fn skewness(&self) -> Option<f64> {
        self.valid().then(|| 12.0 * 6f64.sqrt() * ZETA3 / PI.powi(3))
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        self.valid().then_some(2.4)
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| self.scale.ln() + EULER_GAMMA + 1.0)
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        // e^{μt} Γ(1 − βt), for βt < 1
        (self.valid() && t * self.scale < 1.0).then(|| self.location * t + ln_gamma1p(-self.scale * t))
    }
    fn cumulant(&self, k: u32) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        match k {
            1 => self.mean(),
            2..=4 => {
                let fact = (1..k).product::<u32>() as f64;
                Some(fact * zeta(k as f64) * self.scale.powi(k as i32))
            }
            _ => None,
        }
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        // e^{iμt} Γ(1 − iβt)
        (ln_gamma_cx(Cx::new(1.0, -self.scale * t)).exp() * Cx::polar(1.0, self.location * t)).pair()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.location - self.scale * (-unit(rng).ln()).ln()
    }
}

/// The Fréchet: P(X ≤ x) = exp(−(x/s)^{−α}) for x > 0 (`shape` α > 0, `scale` s > 0), the
/// limit of the largest of many draws from a law with a tail like x^{−α}. X = sE^{−1/α}
/// with E exponential of mean 1; it is the generalised extreme value law with ξ = 1/α,
/// location s and scale s/α. Its moments of order α and above are infinite; the mgf
/// exists only for t ≤ 0. For a location m, use m + X. (scipy's `invweibull(c = α,
/// scale = s)`.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frechet {
    /// α > 0, the tail index.
    pub shape: f64,
    /// s > 0.
    pub scale: f64,
}

impl Law for Frechet {
    fn valid(&self) -> bool {
        self.scale > 0.0 && self.scale.is_finite() && self.shape > 0.0 && self.shape.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (a, s) = (self.shape, self.scale);
        let lz = (x / s).ln();
        (a / s).ln() - (1.0 + a) * lz - (-a * lz).exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        (-(x / self.scale).powf(-self.shape)).exp()
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        -(-(x / self.scale).powf(-self.shape)).exp_m1()
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        if p <= 0.0 {
            return 0.0;
        }
        self.scale * (-p.min(1.0).ln()).powf(-1.0 / self.shape)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        if q >= 1.0 {
            return 0.0;
        }
        self.scale * (-(-q.max(0.0)).ln_1p()).powf(-1.0 / self.shape)
    }
    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
    fn mode(&self) -> Option<f64> {
        let a = self.shape;
        self.valid().then(|| self.scale * (a / (1.0 + a)).powf(1.0 / a))
    }
    fn mean(&self) -> Option<f64> {
        (self.valid() && self.shape > 1.0).then(|| self.scale * ln_gamma1p(-1.0 / self.shape).exp())
    }
    fn variance(&self) -> Option<f64> {
        if !self.valid() || self.shape <= 2.0 {
            return None;
        }
        let g = gumbel_power(1.0 / self.shape);
        Some((self.scale / self.shape).powi(2) * (2.0 * g.k1).exp() * g.s2?)
    }
    fn skewness(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        gumbel_power(1.0 / self.shape).skew
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        gumbel_power(1.0 / self.shape).kurt
    }
    fn entropy(&self) -> Option<f64> {
        let a = self.shape;
        self.valid().then(|| 1.0 + EULER_GAMMA / a + EULER_GAMMA + (self.scale / a).ln())
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() || t > 0.0 {
            return None;
        }
        if t == 0.0 {
            return Some(0.0);
        }
        let (a, s) = (self.shape, self.scale);
        // E[exp(t s E^{−1/α})]: the exponent peaks at e* = (|t| s / α)^{α/(α+1)}
        let peak = (-t * s / a).powf(a / (a + 1.0));
        Some(ln_mgf_of_exponential(t, |e| s * e.powf(-1.0 / a), peak))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        let (a, s) = (self.shape, self.scale);
        let theta = -t.signum() * (PI / 3.0).min(a * PI / 3.0);
        ray_cf(t, 1.0, theta, |y| (y.ln().scale(-1.0 / a)).exp().scale(s))
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.scale * (-unit(rng).ln()).powf(-1.0 / self.shape)
    }
}

/// The generalised extreme value law: P(X ≤ x) = exp(−(1 + ξz)^{−1/ξ}), z = (x − μ)/σ,
/// where 1 + ξz > 0 (`location` μ, `scale` σ > 0, `shape` ξ any real number). The three
/// limits of a normalised maximum are one family: ξ = 0 is the Gumbel (exp(−e^{−z}),
/// taken as the limit, smoothly: nothing jumps at ξ = 0); ξ > 0 the Fréchet type, bounded
/// below at μ − σ/ξ with a tail like x^{−1/ξ}; ξ < 0 the reversed Weibull type, bounded
/// above at μ − σ/ξ. Convention: hydrologists and scipy (`genextreme(c)`) write c = −ξ.
/// The mean exists for ξ < 1, the variance for ξ < 1/2, the skewness for ξ < 1/3, the
/// kurtosis for ξ < 1/4; all are accurate to about 1e-13 right through ξ = 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gev {
    /// μ.
    pub location: f64,
    /// σ > 0.
    pub scale: f64,
    /// ξ, any real number (0 is the Gumbel).
    pub shape: f64,
}

impl Gev {
    /// ln t(x), where t(x) = (1 + ξz)^{−1/ξ} (e^{−z} at ξ = 0) and P(X ≤ x) = e^{−t}: −∞ or
    /// +∞ beyond the ends of the support.
    fn ln_t(&self, x: f64) -> f64 {
        let z = (x - self.location) / self.scale;
        let xi = self.shape;
        if xi == 0.0 {
            return -z;
        }
        let a = xi * z;
        if a <= -1.0 {
            // beyond the end: below a lower end (ξ > 0) t is infinite; above an upper end
            // (ξ < 0) it is 0
            return if xi > 0.0 { f64::INFINITY } else { f64::NEG_INFINITY };
        }
        -a.ln_1p() / xi
    }
    /// μ + σ (e^{−ξ ln y} − 1)/ξ: the x at which t(x) = y.
    fn at_t(&self, ln_y: f64) -> f64 {
        let xi = self.shape;
        if xi == 0.0 {
            return self.location - self.scale * ln_y;
        }
        self.location + self.scale * (-xi * ln_y).exp_m1() / xi
    }
}

impl Law for Gev {
    fn valid(&self) -> bool {
        self.location.is_finite() && self.scale > 0.0 && self.scale.is_finite() && self.shape.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        let end = self.location - self.scale / self.shape;
        if self.shape > 0.0 {
            (end, f64::INFINITY)
        } else if self.shape < 0.0 {
            (f64::NEG_INFINITY, end)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        }
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x.is_infinite() || x < lo || x > hi {
            return f64::NEG_INFINITY;
        }
        if x == hi && self.shape < 0.0 {
            return if self.shape < -1.0 {
                f64::INFINITY
            } else if self.shape == -1.0 {
                -self.scale.ln()
            } else {
                f64::NEG_INFINITY
            };
        }
        if x == lo && self.shape > 0.0 {
            return f64::NEG_INFINITY;
        }
        let lt = self.ln_t(x);
        (self.shape + 1.0) * lt - lt.exp() - self.scale.ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        (-self.ln_t(x).exp()).exp()
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        -(-self.ln_t(x).exp()).exp_m1()
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if p <= 0.0 {
            return lo;
        }
        if p >= 1.0 {
            return hi;
        }
        self.at_t((-p.ln()).ln())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if q >= 1.0 {
            return lo;
        }
        if q <= 0.0 {
            return hi;
        }
        self.at_t((-(-q).ln_1p()).ln())
    }
    fn median(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.at_t(LN_2.ln())
    }
    fn mode(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        let xi = self.shape;
        if xi <= -1.0 {
            return Some(self.support().1);
        }
        // (the density, in t, is t^{ξ+1} e^{−t}: highest where t = 1 + ξ)
        Some(self.at_t(xi.ln_1p()))
    }
    fn mean(&self) -> Option<f64> {
        let xi = self.shape;
        if !self.valid() || xi >= 1.0 {
            return None;
        }
        let ey = if xi == 0.0 { EULER_GAMMA } else { ln_gamma1p(-xi).exp_m1() / xi };
        Some(self.location + self.scale * ey)
    }
    fn variance(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        let g = gumbel_power(self.shape);
        Some(self.scale * self.scale * (2.0 * g.k1).exp() * g.s2?)
    }
    fn skewness(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        gumbel_power(self.shape).skew
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        gumbel_power(self.shape).kurt
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| self.scale.ln() + EULER_GAMMA * (1.0 + self.shape) + 1.0)
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() {
            return None;
        }
        let (mu, s, xi) = (self.location, self.scale, self.shape);
        if t == 0.0 {
            return Some(0.0);
        }
        if xi == 0.0 {
            return (t * s < 1.0).then(|| mu * t + ln_gamma1p(-s * t));
        }
        if xi == -1.0 {
            // X = μ + σ − σE: e^{t(μ+σ)} / (1 + tσ)
            return (t * s > -1.0).then(|| t * (mu + s) - (t * s).ln_1p());
        }
        if t > 0.0 && xi > 0.0 || t < 0.0 && xi < -1.0 {
            return None;
        }
        // E[exp(t x(E))] with x(e) = μ + σ(e^{−ξ ln e} − 1)/ξ: for t < 0 (ξ > −1) the
        // exponent peaks at e* = (|t|σ)^{1/(1+ξ)}; for t > 0 (ξ < 0) at e → 0
        let peak = if t < 0.0 { (-t * s).powf(1.0 / (1.0 + xi)) } else { 1e-300 };
        let x = |e: f64| self.at_t(e.ln());
        if t > 0.0 {
            // (bounded above: scale by the upper end)
            let hi = self.support().1;
            let v = integrate_pieces(|e| (t * (x(e) - hi) - e).exp(), &[0.0, 1.0, f64::INFINITY]);
            return Some(t * hi + v.ln());
        }
        Some(ln_mgf_of_exponential(t, x, peak))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        let (mu, s, xi) = (self.location, self.scale, self.shape);
        if xi == 0.0 {
            return Gumbel { location: mu, scale: s }.cf(t);
        }
        // X = μ + σ expm1(−ξ ln E)/ξ along the ray arg E = θ, where t Im X ≥ 0
        let theta = -t.signum() * (PI / 3.0).min(PI / (3.0 * xi.abs()));
        let (re, im) = ray_cf(t, 1.0, theta, |y| (y.ln().scale(-xi)).exp_m1().scale(s / xi));
        cf_affine((re, im), mu, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.at_t((-unit(rng).ln()).ln())
    }
}

/// The Laplace (double exponential): density e^{−|x−μ|/b} / (2b) (`location` μ, `scale` b
/// > 0). Variance 2b², excess kurtosis 3; the mgf e^{μt} / (1 − b²t²) exists for |t| < 1/b.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Laplace {
    /// μ, the mean, median and mode.
    pub location: f64,
    /// b > 0.
    pub scale: f64,
}

impl Law for Laplace {
    fn valid(&self) -> bool {
        self.location.is_finite() && self.scale > 0.0 && self.scale.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        -(x - self.location).abs() / self.scale - (2.0 * self.scale).ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.location) / self.scale;
        if z < 0.0 {
            0.5 * z.exp()
        } else {
            1.0 - 0.5 * (-z).exp()
        }
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.location) / self.scale;
        if z > 0.0 {
            0.5 * (-z).exp()
        } else {
            1.0 - 0.5 * z.exp()
        }
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        let p = p.max(0.0).min(1.0);
        if p < 0.5 {
            self.location + self.scale * (2.0 * p).ln()
        } else {
            self.location - self.scale * (2.0 * (1.0 - p)).ln()
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        let q = q.max(0.0).min(1.0);
        if q < 0.5 {
            self.location - self.scale * (2.0 * q).ln()
        } else {
            self.location + self.scale * (2.0 * (1.0 - q)).ln()
        }
    }
    fn median(&self) -> f64 {
        if self.valid() {
            self.location
        } else {
            f64::NAN
        }
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then_some(self.location)
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then_some(self.location)
    }
    fn variance(&self) -> Option<f64> {
        self.valid().then_some(2.0 * self.scale * self.scale)
    }
    fn skewness(&self) -> Option<f64> {
        self.valid().then_some(0.0)
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        self.valid().then_some(3.0)
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| 1.0 + (2.0 * self.scale).ln())
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        let bt = self.scale * t;
        (self.valid() && bt.abs() < 1.0).then(|| self.location * t - (-bt * bt).ln_1p())
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let bt = self.scale * t;
        Cx::polar(1.0 / (1.0 + bt * bt), self.location * t).pair()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let e = -unit(rng).ln();
        if unit(rng) < 0.5 {
            self.location - self.scale * e
        } else {
            self.location + self.scale * e
        }
    }
    fn breaks(&self) -> Vec<f64> {
        vec![self.location]
    }
}

/// The logistic: P(X ≤ x) = 1 / (1 + e^{−(x−μ)/s}) (`location` μ, `scale` s > 0). Variance
/// π²s²/3, excess kurtosis 6/5; the mgf e^{μt} πst / sin(πst) exists for |st| < 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Logistic {
    /// μ, the mean, median and mode.
    pub location: f64,
    /// s > 0.
    pub scale: f64,
}

impl Law for Logistic {
    fn valid(&self) -> bool {
        self.location.is_finite() && self.scale > 0.0 && self.scale.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let z = ((x - self.location) / self.scale).abs();
        -z - 2.0 * (-z).exp().ln_1p() - self.scale.ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        1.0 / (1.0 + (-(x - self.location) / self.scale).exp())
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        1.0 / (1.0 + ((x - self.location) / self.scale).exp())
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        self.location + self.scale * (p.ln() - (-p).ln_1p())
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        self.location + self.scale * ((-q).ln_1p() - q.ln())
    }
    fn median(&self) -> f64 {
        if self.valid() {
            self.location
        } else {
            f64::NAN
        }
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then_some(self.location)
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then_some(self.location)
    }
    fn variance(&self) -> Option<f64> {
        self.valid().then(|| PI * PI / 3.0 * self.scale * self.scale)
    }
    fn skewness(&self) -> Option<f64> {
        self.valid().then_some(0.0)
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        self.valid().then_some(1.2)
    }
    fn entropy(&self) -> Option<f64> {
        self.valid().then(|| self.scale.ln() + 2.0)
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        let u = PI * self.scale * t;
        if !self.valid() || !((self.scale * t).abs() < 1.0) {
            return None;
        }
        let r = if u.abs() < 1e-4 { u * u / 6.0 + u.powi(4) * 7.0 / 360.0 } else { (u / u.sin()).ln() };
        Some(self.location * t + r)
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let u = PI * self.scale * t;
        let r = if u.abs() < 1e-8 {
            1.0
        } else if u.abs() > 700.0 {
            2.0 * u.abs() * (-u.abs()).exp()
        } else {
            u / u.sinh()
        };
        Cx::polar(r, self.location * t).pair()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        self.quantile(unit(rng))
    }
}

/// The inverse gamma: the law of 1/Y for Y gamma of shape α and rate β (`shape` α > 0,
/// `scale` β > 0), density βᵅ / Γ(α) x^{−α−1} e^{−β/x}. The prior on a normal's variance in
/// the normal–inverse-gamma pair. Moments of order α and above are infinite; the mgf
/// exists only for t ≤ 0. (scipy's `invgamma(a = α, scale = β)`.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseGamma {
    /// α > 0.
    pub shape: f64,
    /// β > 0.
    pub scale: f64,
}

impl Law for InverseGamma {
    fn valid(&self) -> bool {
        self.shape > 0.0 && self.shape.is_finite() && self.scale > 0.0 && self.scale.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (a, b) = (self.shape, self.scale);
        a * b.ln() - ln_gamma(a) - (a + 1.0) * x.ln() - b / x
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        gamma_q(self.shape, self.scale / x)
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        gamma_p(self.shape, self.scale / x)
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        if p <= 0.0 {
            return 0.0;
        }
        if p >= 1.0 {
            return f64::INFINITY;
        }
        // the share p below x is the share p of the gamma above β/x
        self.scale / Dist::Gamma { shape: self.shape, rate: 1.0 }.upper_quantile(p)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        if q <= 0.0 {
            return f64::INFINITY;
        }
        if q >= 1.0 {
            return 0.0;
        }
        self.scale / Law::quantile(&Dist::Gamma { shape: self.shape, rate: 1.0 }, q)
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then(|| self.scale / (self.shape + 1.0))
    }
    fn mean(&self) -> Option<f64> {
        (self.valid() && self.shape > 1.0).then(|| self.scale / (self.shape - 1.0))
    }
    fn variance(&self) -> Option<f64> {
        let a = self.shape;
        (self.valid() && a > 2.0).then(|| self.scale * self.scale / ((a - 1.0) * (a - 1.0) * (a - 2.0)))
    }
    fn skewness(&self) -> Option<f64> {
        let a = self.shape;
        (self.valid() && a > 3.0).then(|| 4.0 * (a - 2.0).sqrt() / (a - 3.0))
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        let a = self.shape;
        (self.valid() && a > 4.0).then(|| (30.0 * a - 66.0) / ((a - 3.0) * (a - 4.0)))
    }
    fn entropy(&self) -> Option<f64> {
        let a = self.shape;
        self.valid().then(|| a + self.scale.ln() + ln_gamma(a) - (1.0 + a) * digamma(a))
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() || t > 0.0 {
            return None;
        }
        if t == 0.0 {
            return Some(0.0);
        }
        // E[exp(tβ/Y)], Y gamma (α, 1): the exponent tβ/y + (α − 1) ln y − y peaks at y*
        let (a, b) = (self.shape, self.scale);
        let peak = 0.5 * ((a - 1.0) + ((a - 1.0) * (a - 1.0) - 4.0 * t * b).sqrt());
        let v = ln_integral_exp(|y| t * b / y + (a - 1.0) * y.ln() - y, 0.0, f64::INFINITY, peak.max(1e-300));
        Some(v - ln_gamma(a))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        let b = self.scale;
        ray_cf(t, self.shape, -t.signum() * PI / 3.0, |y| Cx::real(b) / y)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let g = Dist::Gamma { shape: self.shape, rate: 1.0 }.sample(rng);
        self.scale / g.max(1e-300)
    }
}

/// The Irwin–Hall: the sum of n independent uniform numbers on 0 to 1 (valid for 1 ≤ n ≤
/// 10 000; beyond, where the cost below would be a tenth of a second a call, use the
/// normal of mean n/2 and variance n/12, whose largest cdf gap is under 1e-5), density (1/(n−1)!) Σₖ (−1)ᵏ C(n, k)(x − k)ⁿ⁻¹ on 0 to n. That alternating sum
/// loses a digit for every few n, so the density is computed instead as the B-spline it
/// is, by the recursion fₙ(x) = (x fₙ₋₁(x) + (n − x) fₙ₋₁(x − 1)) / (n − 1), whose terms are
/// all positive: accurate to about 1e-14 for every n, at a cost growing as n² (n = 100:
/// about ten microseconds). The cdf is Σₖ fₙ₊₁(x − k), the survival the cdf at n − x.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IrwinHall {
    /// How many uniform numbers are added, 1 to 10 000.
    pub n: u32,
}

impl IrwinHall {
    /// f_m(x − j) for j = 0 … ⌊x⌋, for m = n (density) or n + 1 (for the cdf).
    fn spline(m: u32, x: f64) -> Vec<f64> {
        let jmax = x.floor().max(0.0) as usize;
        let mut v: Vec<f64> = (0..=jmax + 1).map(|j| if (0.0..1.0).contains(&(x - j as f64)) { 1.0 } else { 0.0 }).collect();
        for k in 2..=m as usize {
            let kf = k as f64;
            for j in 0..=jmax {
                let y = x - j as f64;
                v[j] = (y * v[j] + (kf - y) * v[j + 1]) / (kf - 1.0);
            }
        }
        v.truncate(jmax + 1);
        v
    }
    /// P(X ≤ x) for 0 ≤ x ≤ n, as a sum of positive terms.
    fn lower(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        Self::spline(self.n + 1, x).iter().sum::<f64>().min(1.0)
    }
}

impl Law for IrwinHall {
    fn valid(&self) -> bool {
        self.n >= 1 && self.n <= 10_000
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (0.0, self.n as f64)
    }
    fn density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if x < 0.0 || x > n {
            return 0.0;
        }
        if self.n == 1 {
            return 1.0;
        }
        // (by symmetry, from the nearer end: fewer terms)
        let y = if x > 0.5 * n { n - x } else { x };
        Self::spline(self.n, y)[0]
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if x <= 0.0 {
            return 0.0;
        }
        if x >= n {
            return 1.0;
        }
        if x <= 0.5 * n {
            self.lower(x)
        } else {
            1.0 - self.lower(n - x)
        }
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if x <= 0.0 {
            return 1.0;
        }
        if x >= n {
            return 0.0;
        }
        if x >= 0.5 * n {
            self.lower(n - x)
        } else {
            1.0 - self.lower(x)
        }
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if p <= 0.0 {
            return 0.0;
        }
        if p >= 1.0 {
            return n;
        }
        if p == 0.5 {
            return 0.5 * n;
        }
        // (from the nearer end, in logarithms, so that tiny shares are found as well)
        let (q, flip) = if p < 0.5 { (p, false) } else { (1.0 - p, true) };
        let lq = q.ln();
        let x = find_root(|x| self.lower(x).ln().max(-1e10) - lq, 0.0, 0.5 * n).unwrap_or(f64::NAN);
        if flip {
            n - x
        } else {
            x
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        let n = self.n as f64;
        if q >= 1.0 {
            return 0.0;
        }
        if q <= 0.0 {
            return n;
        }
        n - self.quantile(q)
    }
    fn median(&self) -> f64 {
        if self.valid() {
            0.5 * self.n as f64
        } else {
            f64::NAN
        }
    }
    fn mode(&self) -> Option<f64> {
        (self.valid() && self.n >= 2).then_some(0.5 * self.n as f64)
    }
    fn mean(&self) -> Option<f64> {
        self.valid().then_some(0.5 * self.n as f64)
    }
    fn variance(&self) -> Option<f64> {
        self.valid().then(|| self.n as f64 / 12.0)
    }
    fn skewness(&self) -> Option<f64> {
        self.valid().then_some(0.0)
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        self.valid().then(|| -1.2 / self.n as f64)
    }
    fn entropy(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        if self.n == 1 {
            return Some(0.0);
        }
        Some(entropy_by_quadrature(self))
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        (self.valid() && !t.is_nan()).then(|| self.n as f64 * ln_expm1_ratio(t))
    }
    fn cumulant(&self, k: u32) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        let n = self.n as f64;
        match k {
            1 => Some(0.5 * n),
            2 => Some(n / 12.0),
            3 => Some(0.0),
            4 => Some(-n / 120.0),
            _ => None,
        }
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let h = 0.5 * t;
        let s = if h.abs() < 1e-8 { 1.0 } else { h.sin() / h };
        let n = self.n as f64;
        Cx::polar(s.powi(self.n as i32), n * h).pair()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        (0..self.n).map(|_| unit(rng)).sum()
    }
    fn breaks(&self) -> Vec<f64> {
        (1..self.n).map(|k| k as f64).collect()
    }
}

/// Student's t with a location and scale: μ + sT for T a standard Student t of `df` ν > 0
/// degrees of freedom (stats' `StudentT`). The posterior predictive of the
/// normal–inverse-gamma pair. The mean exists for ν > 1, the variance s²ν/(ν − 2) for
/// ν > 2; the mgf only at t = 0; ν = 1 is the Cauchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudentT {
    /// ν > 0, the degrees of freedom.
    pub df: f64,
    /// μ, the median and mode.
    pub location: f64,
    /// s > 0.
    pub scale: f64,
}

impl StudentT {
    fn t(&self) -> Dist {
        Dist::StudentT { df: self.df }
    }
    fn z(&self, x: f64) -> f64 {
        (x - self.location) / self.scale
    }
}

impl Law for StudentT {
    fn valid(&self) -> bool {
        self.df > 0.0 && self.df.is_finite() && self.location.is_finite() && self.scale > 0.0 && self.scale.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.t().pdf(self.z(x)) / self.scale
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        Law::ln_density(&self.t(), self.z(x)) - self.scale.ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        Law::cdf(&self.t(), self.z(x))
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        Law::survival(&self.t(), self.z(x))
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.location + self.scale * Law::quantile(&self.t(), p)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.location + self.scale * Law::upper_quantile(&self.t(), q)
    }
    fn median(&self) -> f64 {
        if self.valid() {
            self.location
        } else {
            f64::NAN
        }
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then_some(self.location)
    }
    fn mean(&self) -> Option<f64> {
        (self.valid() && self.df > 1.0).then_some(self.location)
    }
    fn variance(&self) -> Option<f64> {
        (self.valid() && self.df > 2.0).then(|| self.scale * self.scale * self.df / (self.df - 2.0))
    }
    fn skewness(&self) -> Option<f64> {
        (self.valid() && self.df > 3.0).then_some(0.0)
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        (self.valid() && self.df > 4.0).then(|| 6.0 / (self.df - 4.0))
    }
    fn entropy(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        Some(Law::entropy(&self.t())? + self.scale.ln())
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        (self.valid() && t == 0.0).then_some(0.0)
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        cf_affine((student_cf(self.df, self.scale * t), 0.0), self.location, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.location + self.scale * self.t().sample(rng)
    }
}

/// The Lomax (Pareto of the second kind): P(X > x) = (1 + x/β)^{−α} for x ≥ 0 (`shape` α >
/// 0, `scale` β > 0); X + β is Pareto (β, α). It is an exponential whose rate is gamma-
/// distributed (shape α, rate β), and so the posterior predictive of the gamma–
/// exponential pair. Moments of order α and above are infinite. (scipy's `lomax(c = α,
/// scale = β)`.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lomax {
    /// α > 0, the tail index.
    pub shape: f64,
    /// β > 0.
    pub scale: f64,
}

impl Lomax {
    fn pareto(&self) -> Pareto {
        Pareto { scale: self.scale, shape: self.shape }
    }
}

impl Law for Lomax {
    fn valid(&self) -> bool {
        self.pareto().valid()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        (self.shape / self.scale).ln() - (self.shape + 1.0) * (x / self.scale).ln_1p()
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        -(-self.shape * (x / self.scale).ln_1p()).exp_m1()
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        (-self.shape * (x / self.scale).ln_1p()).exp()
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        if p >= 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-(-p.max(0.0)).ln_1p() / self.shape).exp_m1()
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        if q >= 1.0 {
            return 0.0;
        }
        self.scale * (-q.max(0.0).ln() / self.shape).exp_m1()
    }
    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then_some(0.0)
    }
    fn mean(&self) -> Option<f64> {
        (self.valid() && self.shape > 1.0).then(|| self.scale / (self.shape - 1.0))
    }
    fn variance(&self) -> Option<f64> {
        self.pareto().variance()
    }
    fn skewness(&self) -> Option<f64> {
        self.pareto().skewness()
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        self.pareto().excess_kurtosis()
    }
    fn entropy(&self) -> Option<f64> {
        self.pareto().entropy()
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        Some(self.pareto().cgf(t)? - t * self.scale)
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        cf_affine(self.pareto().cf(t), -self.scale, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.scale * (-unit(rng).ln() / self.shape).exp_m1()
    }
}

/// The posterior predictive of the Pareto–uniform pair: X uniform on 0 to θ with θ Pareto
/// (m, α). It is a mixture: with chance α/(α + 1) uniform on 0 to m, else Pareto (m, α);
/// the density is α / ((α + 1) m) below m and α mᵅ / ((α + 1) x^{α+1}) above (`scale` m > 0,
/// `shape` α > 0). Flat below m, so it has no single mode. E[Xʲ] = α mʲ / ((α − j)(j + 1))
/// for j < α.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformPareto {
    /// m > 0, the least value of the Pareto on θ.
    pub scale: f64,
    /// α > 0, its tail index.
    pub shape: f64,
}

impl UniformPareto {
    fn weight(&self) -> f64 {
        self.shape / (self.shape + 1.0)
    }
    fn raw(&self, j: f64) -> f64 {
        self.shape * self.scale.powf(j) / ((self.shape - j) * (j + 1.0))
    }
    fn central(&self, j: i32) -> Option<f64> {
        if !(self.valid() && self.shape > j as f64) {
            return None;
        }
        let m = self.raw(1.0);
        // Σ C(j, i) E[Xⁱ] (−m)^{j−i}
        let mut s = 0.0;
        let mut c = 1.0;
        for i in 0..=j {
            let ei = if i == 0 { 1.0 } else { self.raw(i as f64) };
            s += c * ei * (-m).powi(j - i);
            c = c * (j - i) as f64 / (i + 1) as f64;
        }
        Some(s)
    }
}

impl Law for UniformPareto {
    fn valid(&self) -> bool {
        self.scale > 0.0 && self.scale.is_finite() && self.shape > 0.0 && self.shape.is_finite()
    }
    fn discrete(&self) -> bool {
        false
    }
    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (m, a) = (self.scale, self.shape);
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x < m {
            (a / ((a + 1.0) * m)).ln()
        } else {
            (a / ((a + 1.0) * m)).ln() - (a + 1.0) * (x / m).ln()
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (m, a) = (self.scale, self.shape);
        if x <= 0.0 {
            0.0
        } else if x < m {
            a * x / ((a + 1.0) * m)
        } else {
            1.0 - (m / x).powf(a) / (a + 1.0)
        }
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (m, a) = (self.scale, self.shape);
        if x <= 0.0 {
            1.0
        } else if x < m {
            ((a + 1.0) * m - a * x) / ((a + 1.0) * m)
        } else {
            (-a * (x / m).ln()).exp() / (a + 1.0)
        }
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        let (m, a) = (self.scale, self.shape);
        if p <= 0.0 {
            return 0.0;
        }
        if p >= 1.0 {
            return f64::INFINITY;
        }
        if p < self.weight() {
            p * (a + 1.0) * m / a
        } else {
            m * ((a + 1.0) * (1.0 - p)).powf(-1.0 / a)
        }
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        let (m, a) = (self.scale, self.shape);
        if q >= 1.0 {
            return 0.0;
        }
        if q <= 0.0 {
            return f64::INFINITY;
        }
        if q > 1.0 / (a + 1.0) {
            (1.0 - q) * (a + 1.0) * m / a
        } else {
            m * ((a + 1.0) * q).powf(-1.0 / a)
        }
    }
    fn mode(&self) -> Option<f64> {
        None
    }
    fn mean(&self) -> Option<f64> {
        (self.valid() && self.shape > 1.0).then(|| self.raw(1.0))
    }
    fn variance(&self) -> Option<f64> {
        self.central(2)
    }
    fn skewness(&self) -> Option<f64> {
        Some(self.central(3)? / self.central(2)?.powf(1.5))
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        Some(self.central(4)? / self.central(2)?.powi(2) - 3.0)
    }
    fn entropy(&self) -> Option<f64> {
        let a = self.shape;
        self.valid().then(|| self.scale.ln() + ((a + 1.0) / a).ln() + 1.0 / a)
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() {
            return None;
        }
        let w = self.weight();
        let u = Law::cgf(&Dist::Uniform { lo: 0.0, hi: self.scale }, t)?;
        let p = Pareto { scale: self.scale, shape: self.shape }.cgf(t)?;
        Some((w * u.exp() + (1.0 - w) * p.exp()).ln())
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        if !self.valid() || t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == 0.0 {
            return (1.0, 0.0);
        }
        let w = self.weight();
        let u = Law::cf(&Dist::Uniform { lo: 0.0, hi: self.scale }, t);
        let p = Pareto { scale: self.scale, shape: self.shape }.cf(t);
        (w * u.0 + (1.0 - w) * p.0, w * u.1 + (1.0 - w) * p.1)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let theta = Pareto { scale: self.scale, shape: self.shape }.sample(rng);
        theta * unit(rng)
    }
    fn breaks(&self) -> Vec<f64> {
        vec![self.scale]
    }
}

// ----- one enum for the further laws, and one for every law -------------------------------

/// Every method of [`Law`], passed on to the law inside each variant.
macro_rules! delegate_law {
    ($ty:ident { $($v:ident),* $(,)? }) => {
        impl Law for $ty {
            fn valid(&self) -> bool { match self { $($ty::$v(d) => Law::valid(d)),* } }
            fn discrete(&self) -> bool { match self { $($ty::$v(d) => Law::discrete(d)),* } }
            fn support(&self) -> (f64, f64) { match self { $($ty::$v(d) => Law::support(d)),* } }
            fn density(&self, x: f64) -> f64 { match self { $($ty::$v(d) => Law::density(d, x)),* } }
            fn ln_density(&self, x: f64) -> f64 { match self { $($ty::$v(d) => Law::ln_density(d, x)),* } }
            fn cdf(&self, x: f64) -> f64 { match self { $($ty::$v(d) => Law::cdf(d, x)),* } }
            fn survival(&self, x: f64) -> f64 { match self { $($ty::$v(d) => Law::survival(d, x)),* } }
            fn quantile(&self, p: f64) -> f64 { match self { $($ty::$v(d) => Law::quantile(d, p)),* } }
            fn upper_quantile(&self, q: f64) -> f64 { match self { $($ty::$v(d) => Law::upper_quantile(d, q)),* } }
            fn median(&self) -> f64 { match self { $($ty::$v(d) => Law::median(d)),* } }
            fn mode(&self) -> Option<f64> { match self { $($ty::$v(d) => Law::mode(d)),* } }
            fn mean(&self) -> Option<f64> { match self { $($ty::$v(d) => Law::mean(d)),* } }
            fn variance(&self) -> Option<f64> { match self { $($ty::$v(d) => Law::variance(d)),* } }
            fn skewness(&self) -> Option<f64> { match self { $($ty::$v(d) => Law::skewness(d)),* } }
            fn excess_kurtosis(&self) -> Option<f64> { match self { $($ty::$v(d) => Law::excess_kurtosis(d)),* } }
            fn entropy(&self) -> Option<f64> { match self { $($ty::$v(d) => Law::entropy(d)),* } }
            fn hazard(&self, x: f64) -> f64 { match self { $($ty::$v(d) => Law::hazard(d, x)),* } }
            fn mgf(&self, t: f64) -> Option<f64> { match self { $($ty::$v(d) => Law::mgf(d, t)),* } }
            fn cgf(&self, t: f64) -> Option<f64> { match self { $($ty::$v(d) => Law::cgf(d, t)),* } }
            fn cumulant(&self, k: u32) -> Option<f64> { match self { $($ty::$v(d) => Law::cumulant(d, k)),* } }
            fn cf(&self, t: f64) -> (f64, f64) { match self { $($ty::$v(d) => Law::cf(d, t)),* } }
            fn sample(&self, rng: &mut Rng) -> f64 { match self { $($ty::$v(d) => Law::sample(d, rng)),* } }
            fn breaks(&self) -> Vec<f64> { match self { $($ty::$v(d) => Law::breaks(d)),* } }
        }
    };
}

/// The distributions of one number beyond stats' fourteen, as one enum of values (each
/// variant holds the law of the same name, which is also a [`Law`] by itself).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum More {
    /// See [`NegativeBinomial`].
    NegativeBinomial(NegativeBinomial),
    /// See [`Hypergeometric`].
    Hypergeometric(Hypergeometric),
    /// See [`DiscreteUniform`].
    DiscreteUniform(DiscreteUniform),
    /// See [`BetaBinomial`].
    BetaBinomial(BetaBinomial),
    /// See [`Pareto`].
    Pareto(Pareto),
    /// See [`Weibull`].
    Weibull(Weibull),
    /// See [`Gumbel`].
    Gumbel(Gumbel),
    /// See [`Frechet`].
    Frechet(Frechet),
    /// See [`Gev`].
    Gev(Gev),
    /// See [`Laplace`].
    Laplace(Laplace),
    /// See [`Logistic`].
    Logistic(Logistic),
    /// See [`InverseGamma`].
    InverseGamma(InverseGamma),
    /// See [`IrwinHall`].
    IrwinHall(IrwinHall),
    /// See [`StudentT`].
    StudentT(StudentT),
    /// See [`Lomax`].
    Lomax(Lomax),
    /// See [`UniformPareto`].
    UniformPareto(UniformPareto),
}

delegate_law!(More {
    NegativeBinomial,
    Hypergeometric,
    DiscreteUniform,
    BetaBinomial,
    Pareto,
    Weibull,
    Gumbel,
    Frechet,
    Gev,
    Laplace,
    Logistic,
    InverseGamma,
    IrwinHall,
    StudentT,
    Lomax,
    UniformPareto,
});

/// Any distribution of one number here: one of stats' fourteen or one of the further
/// ones. What a function returns when the law it gives may be of either kind (a
/// posterior predictive, the law of an exponential family's member). `From` makes one
/// from a `Dist`, a `More` or any of the laws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnyLaw {
    /// One of stats' fourteen.
    Dist(Dist),
    /// One of the further laws.
    More(More),
}

delegate_law!(AnyLaw { Dist, More });

impl From<Dist> for AnyLaw {
    fn from(d: Dist) -> AnyLaw {
        AnyLaw::Dist(d)
    }
}
impl From<More> for AnyLaw {
    fn from(m: More) -> AnyLaw {
        AnyLaw::More(m)
    }
}

macro_rules! into_more {
    ($($v:ident),*) => {
        $(
            impl From<$v> for More {
                fn from(d: $v) -> More {
                    More::$v(d)
                }
            }
            impl From<$v> for AnyLaw {
                fn from(d: $v) -> AnyLaw {
                    AnyLaw::More(More::$v(d))
                }
            }
        )*
    };
}

into_more!(
    NegativeBinomial,
    Hypergeometric,
    DiscreteUniform,
    BetaBinomial,
    Pareto,
    Weibull,
    Gumbel,
    Frechet,
    Gev,
    Laplace,
    Logistic,
    InverseGamma,
    IrwinHall,
    StudentT,
    Lomax,
    UniformPareto
);

// ----- several outcomes at once -----------------------------------------------------------

/// Normalised weights: None unless every weight is finite and at least 0 and they do not
/// all vanish.
fn normalise(weights: &[f64]) -> Option<Vec<f64>> {
    if weights.is_empty() || weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
        return None;
    }
    let total: f64 = weights.iter().sum();
    (total > 0.0 && total.is_finite()).then(|| weights.iter().map(|w| w / total).collect())
}

/// One of k categories, 0 … k − 1, each with its own chance.
#[derive(Clone, Debug, PartialEq)]
pub struct Categorical {
    probs: Vec<f64>,
    cumulative: Vec<f64>,
}

impl Categorical {
    /// From weights in proportion to the chances (normalised here). Invalid, with no
    /// categories, if a weight is negative or not finite, or all are 0.
    pub fn new(weights: &[f64]) -> Categorical {
        let probs = normalise(weights).unwrap_or_default();
        let mut acc = 0.0;
        let cumulative = probs
            .iter()
            .map(|p| {
                acc += p;
                acc
            })
            .collect();
        Categorical { probs, cumulative }
    }
    /// Whether the weights made a categorical (some positive, none negative or not finite).
    pub fn valid(&self) -> bool {
        !self.probs.is_empty()
    }
    /// The number of categories (0 if invalid).
    pub fn len(&self) -> usize {
        self.probs.len()
    }
    /// Whether it is invalid, with no categories.
    pub fn is_empty(&self) -> bool {
        self.probs.is_empty()
    }
    /// The chances, adding up to 1.
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }
    /// The chance of category i (0 beyond the last).
    pub fn prob(&self, i: usize) -> f64 {
        self.probs.get(i).copied().unwrap_or(0.0)
    }
    /// ln of the chance of category i (−∞ beyond the last).
    pub fn ln_prob(&self, i: usize) -> f64 {
        self.prob(i).ln()
    }
    /// The entropy in nats, −Σ pᵢ ln pᵢ (NaN if invalid).
    pub fn entropy(&self) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        -self.probs.iter().map(|&p| xlnx(p)).sum::<f64>()
    }
    /// One draw (by searching the running totals); None if invalid.
    pub fn sample(&self, rng: &mut Rng) -> Option<usize> {
        if !self.valid() {
            return None;
        }
        let u = unit(rng) * self.cumulative[self.cumulative.len() - 1];
        let i = self.cumulative.partition_point(|&c| c <= u);
        // (never a category of chance 0, even where rounding puts u on its edge)
        let mut i = i.min(self.probs.len() - 1);
        while self.probs[i] == 0.0 && i > 0 {
            i -= 1;
        }
        Some(i)
    }
}

/// The counts in each of k categories after n independent draws from a categorical: P(x)
/// = n! Π pᵢ^{xᵢ} / xᵢ!.
#[derive(Clone, Debug, PartialEq)]
pub struct Multinomial {
    /// The number of draws.
    pub n: u32,
    probs: Vec<f64>,
}

impl Multinomial {
    /// n draws from categories with chances in proportion to `weights` (invalid, with no
    /// categories, under the same conditions as [`Categorical::new`]).
    pub fn new(n: u32, weights: &[f64]) -> Multinomial {
        Multinomial { n, probs: normalise(weights).unwrap_or_default() }
    }
    /// Whether the weights made a multinomial.
    pub fn valid(&self) -> bool {
        !self.probs.is_empty()
    }
    /// The chances of the categories, adding up to 1.
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }
    /// ln P(counts): −∞ if they do not add up to n or have the wrong length (or put a
    /// count on a category of chance 0); NaN if invalid.
    pub fn ln_prob(&self, counts: &[u32]) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        if counts.len() != self.probs.len() || counts.iter().map(|&c| c as u64).sum::<u64>() != self.n as u64 {
            return f64::NEG_INFINITY;
        }
        let mut s = ln_gamma(self.n as f64 + 1.0);
        for (&c, &p) in counts.iter().zip(&self.probs) {
            if c > 0 {
                if p == 0.0 {
                    return f64::NEG_INFINITY;
                }
                s += c as f64 * p.ln() - ln_gamma(c as f64 + 1.0);
            }
        }
        s
    }
    /// P(counts).
    pub fn prob(&self, counts: &[u32]) -> f64 {
        self.ln_prob(counts).exp()
    }
    /// One table of counts, by drawing each count as a binomial of what is left; empty if
    /// invalid.
    pub fn sample(&self, rng: &mut Rng) -> Vec<u32> {
        if !self.valid() {
            return Vec::new();
        }
        let k = self.probs.len();
        let mut out = vec![0u32; k];
        let (mut left, mut rest) = (self.n, 1.0);
        for i in 0..k - 1 {
            if left == 0 {
                break;
            }
            let p = if rest > 0.0 { (self.probs[i] / rest).max(0.0).min(1.0) } else { 1.0 };
            let x = (Dist::Binomial { n: left, p }.sample(rng) as u32).min(left);
            out[i] = x;
            left -= x;
            rest -= self.probs[i];
        }
        out[k - 1] += left;
        out
    }
    /// The mean counts n pᵢ.
    pub fn mean(&self) -> Vec<f64> {
        self.probs.iter().map(|p| self.n as f64 * p).collect()
    }
    /// The covariances n (pᵢ [i = j] − pᵢ pⱼ), k × k, row by row.
    pub fn covariance(&self) -> Vec<f64> {
        let k = self.probs.len();
        let n = self.n as f64;
        let mut c = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let pi = self.probs[i];
                c[i * k + j] = n * (if i == j { pi } else { 0.0 } - pi * self.probs[j]);
            }
        }
        c
    }
    /// The count in category i alone: binomial (n, pᵢ).
    pub fn marginal(&self, i: usize) -> Dist {
        Dist::Binomial { n: self.n, p: self.probs.get(i).copied().unwrap_or(f64::NAN) }
    }
}

/// The Dirichlet: shares x₁ … x_k ≥ 0 adding up to 1, with density Γ(α₀) / Πᵢ Γ(αᵢ) Πᵢ
/// xᵢ^{αᵢ−1} (α₀ = Σ αᵢ) with respect to the first k − 1 shares. Each αᵢ > 0, k ≥ 2. It is
/// the law of independent gammas of shapes αᵢ divided by their sum, and the conjugate
/// prior of the multinomial.
#[derive(Clone, Debug, PartialEq)]
pub struct Dirichlet {
    /// The concentrations αᵢ > 0, one for each share (at least two).
    pub alpha: Vec<f64>,
}

impl Dirichlet {
    /// A Dirichlet with these concentrations.
    pub fn new(alpha: &[f64]) -> Dirichlet {
        Dirichlet { alpha: alpha.to_vec() }
    }
    /// Whether there are at least two concentrations, all positive and finite.
    pub fn valid(&self) -> bool {
        self.alpha.len() >= 2 && self.alpha.iter().all(|a| *a > 0.0 && a.is_finite())
    }
    fn total(&self) -> f64 {
        self.alpha.iter().sum()
    }
    /// ln of the density at x: −∞ off the simplex (a negative share, or shares that do not
    /// add up to 1 within 1e-9, or the wrong number of them); NaN if invalid.
    pub fn ln_density(&self, x: &[f64]) -> f64 {
        if !self.valid() || x.iter().any(|v| v.is_nan()) {
            return f64::NAN;
        }
        if x.len() != self.alpha.len() || x.iter().any(|v| *v < 0.0) || (x.iter().sum::<f64>() - 1.0).abs() > 1e-9 {
            return f64::NEG_INFINITY;
        }
        let mut s = ln_gamma(self.total());
        for (&a, &xi) in self.alpha.iter().zip(x) {
            s += (a - 1.0) * xi.ln() - ln_gamma(a);
        }
        if s.is_nan() {
            // (a share of exactly 0 with αᵢ = 1 contributes 0 ln 0 = 0)
            let mut s = ln_gamma(self.total());
            for (&a, &xi) in self.alpha.iter().zip(x) {
                s += if a == 1.0 { 0.0 } else { (a - 1.0) * xi.ln() } - ln_gamma(a);
            }
            return s;
        }
        s
    }
    /// One draw: independent gammas normalised by their sum, worked in logarithms so that
    /// tiny shapes (whose gammas underflow to 0) still give shares adding up to 1. Empty
    /// if invalid.
    pub fn sample(&self, rng: &mut Rng) -> Vec<f64> {
        if !self.valid() {
            return Vec::new();
        }
        let logs: Vec<f64> = self
            .alpha
            .iter()
            .map(|&a| {
                if a < 1.0 {
                    // a gamma of shape a is one of shape a + 1 times U^{1/a}
                    Dist::Gamma { shape: a + 1.0, rate: 1.0 }.sample(rng).ln() + unit(rng).ln() / a
                } else {
                    Dist::Gamma { shape: a, rate: 1.0 }.sample(rng).ln()
                }
            })
            .collect();
        let m = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = logs.iter().map(|l| (l - m).exp()).collect();
        let s: f64 = w.iter().sum();
        w.iter().map(|v| v / s).collect()
    }
    /// The mean shares αᵢ / α₀.
    pub fn mean(&self) -> Vec<f64> {
        let t = self.total();
        self.alpha.iter().map(|a| a / t).collect()
    }
    /// The covariances (αᵢ α₀ [i = j] − αᵢ αⱼ) / (α₀² (α₀ + 1)), k × k, row by row.
    pub fn covariance(&self) -> Vec<f64> {
        let k = self.alpha.len();
        let t = self.total();
        let mut c = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let (ai, aj) = (self.alpha[i], self.alpha[j]);
                c[i * k + j] = (if i == j { ai * t } else { 0.0 } - ai * aj) / (t * t * (t + 1.0));
            }
        }
        c
    }
    /// The share xᵢ alone: beta (αᵢ, α₀ − αᵢ).
    pub fn marginal(&self, i: usize) -> Dist {
        let a = self.alpha.get(i).copied().unwrap_or(f64::NAN);
        Dist::Beta { a, b: self.total() - a }
    }
    /// The posterior after seeing these counts in each category (the multinomial
    /// likelihood): Dirichlet (αᵢ + countᵢ). Invalid if the lengths differ.
    pub fn posterior(&self, counts: &[f64]) -> Dirichlet {
        if counts.len() != self.alpha.len() {
            return Dirichlet { alpha: Vec::new() };
        }
        Dirichlet { alpha: self.alpha.iter().zip(counts).map(|(a, c)| a + c).collect() }
    }
    /// The posterior predictive of the next draw: the categorical with chances αᵢ / α₀.
    /// (The count of category i among m further draws is beta-binomial (m, αᵢ, α₀ − αᵢ).)
    pub fn predictive(&self) -> Categorical {
        if !self.valid() {
            return Categorical::new(&[]);
        }
        Categorical::new(&self.alpha)
    }
}

// ----- order and extremes ------------------------------------------------------------------

/// The k-th smallest of n independent draws from a law (k = 1 the smallest, k = n the
/// largest; valid for 1 ≤ k ≤ n and a valid law). Through the beta distribution: P(X₍ₖ₎ ≤
/// x) = P(Beta(k, n − k + 1) ≤ F(x)), computed as I_{F(x)}(k, n − k + 1) and the survival as
/// I_{S(x)}(n − k + 1, k) from the law's own survival, so that both tails keep their
/// digits; the density (for a law with one) is the beta density at F(x) times f(x); the
/// quantile is the law's quantile of the beta's (exact, counts included). Its moments,
/// entropy and mgf are found by quadrature, and given only where the law's own exist
/// (which is enough but not always needed: the median of three Cauchy draws has a mean,
/// but `mean` says None).
pub struct OrderStat<'a, L: Law + ?Sized> {
    /// The law each draw comes from.
    pub law: &'a L,
    /// Which, counting from the smallest (1 to n).
    pub k: u32,
    /// How many draws.
    pub n: u32,
}

impl<L: Law + ?Sized> Clone for OrderStat<'_, L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<L: Law + ?Sized> Copy for OrderStat<'_, L> {}

impl<'a, L: Law + ?Sized> OrderStat<'a, L> {
    /// The k-th smallest of n draws from `law`.
    pub fn new(law: &'a L, k: u32, n: u32) -> Self {
        OrderStat { law, k, n }
    }
    /// The smallest of n draws.
    pub fn smallest(law: &'a L, n: u32) -> Self {
        OrderStat { law, k: 1, n }
    }
    /// The largest of n draws.
    pub fn largest(law: &'a L, n: u32) -> Self {
        OrderStat { law, k: n, n }
    }
    fn ab(&self) -> (f64, f64) {
        (self.k as f64, self.n as f64 - self.k as f64 + 1.0)
    }
    /// P(X₍ₖ₎ ≤ x) from the law's F(x) and S(x).
    fn cdf_from(&self, f: f64, s: f64) -> f64 {
        let (a, b) = self.ab();
        if self.k == self.n {
            // Fⁿ, with ln F from the survival where F is near 1
            let lf = if s < 0.5 { (-s).ln_1p() } else { f.ln() };
            return (a * lf).exp();
        }
        if self.k == 1 {
            let ls = if f < 0.5 { (-f).ln_1p() } else { s.ln() };
            return -(b * ls).exp_m1();
        }
        beta_i(a, b, f)
    }
    fn survival_from(&self, f: f64, s: f64) -> f64 {
        let (a, b) = self.ab();
        if self.k == self.n {
            let lf = if s < 0.5 { (-s).ln_1p() } else { f.ln() };
            return -(a * lf).exp_m1();
        }
        if self.k == 1 {
            let ls = if f < 0.5 { (-f).ln_1p() } else { s.ln() };
            return (b * ls).exp();
        }
        beta_i(b, a, s)
    }
    fn moment_exists(&self, j: u32) -> bool {
        match j {
            1 => self.law.mean().is_some(),
            2 => self.law.variance().is_some(),
            3 => self.law.skewness().is_some() || self.law.variance().is_some() && self.law.excess_kurtosis().is_some(),
            _ => self.law.excess_kurtosis().is_some(),
        }
    }
}

impl<L: Law + ?Sized> Law for OrderStat<'_, L> {
    fn valid(&self) -> bool {
        self.law.valid() && self.k >= 1 && self.k <= self.n
    }
    fn discrete(&self) -> bool {
        self.law.discrete()
    }
    fn support(&self) -> (f64, f64) {
        self.law.support()
    }
    fn density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if self.law.discrete() {
            let p = self.law.density(x);
            if p == 0.0 {
                return 0.0;
            }
            let (f1, s1) = (self.law.cdf(x), self.law.survival(x));
            let (f0, s0) = (self.law.cdf(x - 1.0), self.law.survival(x - 1.0));
            let c1 = self.cdf_from(f1, s1);
            return if c1 <= 0.5 { c1 - self.cdf_from(f0, s0) } else { self.survival_from(f0, s0) - self.survival_from(f1, s1) }.max(0.0);
        }
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        if self.law.discrete() {
            return self.density(x).ln();
        }
        let lf = self.law.ln_density(x);
        if lf == f64::NEG_INFINITY {
            return lf;
        }
        let (a, b) = self.ab();
        let (f, s) = (self.law.cdf(x), self.law.survival(x));
        let lcdf = if s < 0.5 { (-s).ln_1p() } else { f.ln() };
        let lsur = if f < 0.5 { (-f).ln_1p() } else { s.ln() };
        let part = |w: f64, l: f64| if w == 1.0 { 0.0 } else { (w - 1.0) * l };
        part(a, lcdf) + part(b, lsur) - ln_beta(a, b) + lf
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        self.cdf_from(self.law.cdf(x), self.law.survival(x))
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        self.survival_from(self.law.cdf(x), self.law.survival(x))
    }
    fn quantile(&self, p: f64) -> f64 {
        if !self.valid() || p.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.ab();
        let x = if p <= 0.5 {
            self.law.quantile(Law::quantile(&Dist::Beta { a, b }, p))
        } else {
            // the survival share of the beta the other way round
            self.law.upper_quantile(Law::quantile(&Dist::Beta { a: b, b: a }, 1.0 - p))
        };
        if !(self.law.discrete() && x.is_finite() && p > 0.0 && p < 1.0) {
            return x;
        }
        // (for a count the beta's quantile comes back within a rounding of the law's cdf at
        // a whole number, which can put the answer one count off: settle it by the cdf)
        let (lo, hi) = self.law.support();
        least_count(lo, hi, x, 1.0, |k| self.cdf(k) >= p)
    }
    fn upper_quantile(&self, q: f64) -> f64 {
        if !self.valid() || q.is_nan() {
            return f64::NAN;
        }
        let (a, b) = self.ab();
        let x = self.law.upper_quantile(Law::quantile(&Dist::Beta { a: b, b: a }, q));
        if !(self.law.discrete() && x.is_finite() && q > 0.0 && q < 1.0) {
            return x;
        }
        let (lo, hi) = self.law.support();
        least_count(lo, hi, x, 1.0, |k| self.survival(k) <= q)
    }
    fn mode(&self) -> Option<f64> {
        self.valid().then(|| mode_by_search(self))
    }
    fn mean(&self) -> Option<f64> {
        (self.valid() && self.moment_exists(1)).then(|| expect(self, |x| x))
    }
    fn variance(&self) -> Option<f64> {
        if !(self.valid() && self.moment_exists(2)) {
            return None;
        }
        let m = self.mean()?;
        Some(moment_by_quadrature(self, 2, m))
    }
    fn skewness(&self) -> Option<f64> {
        if !(self.valid() && self.moment_exists(3)) {
            return None;
        }
        let m = self.mean()?;
        let v = self.variance()?;
        (v > 0.0).then(|| moment_by_quadrature(self, 3, m) / v.powf(1.5))
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        if !(self.valid() && self.moment_exists(4)) {
            return None;
        }
        let m = self.mean()?;
        let v = self.variance()?;
        (v > 0.0).then(|| moment_by_quadrature(self, 4, m) / (v * v) - 3.0)
    }
    fn entropy(&self) -> Option<f64> {
        (self.valid() && self.law.entropy().is_some()).then(|| entropy_by_quadrature(self))
    }
    fn cgf(&self, t: f64) -> Option<f64> {
        if !self.valid() || t.is_nan() {
            return None;
        }
        // (E e^{tX₍ₖ₎} ≤ n E e^{tX}: it exists where the law's does)
        self.law.cgf(t)?;
        Some(cgf_by_quadrature(self, t))
    }
    fn cf(&self, t: f64) -> (f64, f64) {
        cf_by_quadrature(self, t)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        // the beta share as a ratio of gammas, so that both F and S = 1 − F are exact
        let (a, b) = self.ab();
        let g1 = Dist::Gamma { shape: a, rate: 1.0 }.sample(rng);
        let g2 = Dist::Gamma { shape: b, rate: 1.0 }.sample(rng);
        let (f, s) = (g1 / (g1 + g2), g2 / (g1 + g2));
        if f < s {
            self.law.quantile(f)
        } else {
            self.law.upper_quantile(s)
        }
    }
    fn breaks(&self) -> Vec<f64> {
        self.law.breaks()
    }
}

/// Which of the three laws a normalised maximum tends to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extreme {
    /// exp(−e^{−x}): from laws with tails like e^{−x} (exponential, normal).
    Gumbel,
    /// exp(−x^{−α}) for x > 0: from laws with tails like x^{−α} (Pareto, Cauchy with α = 1).
    Frechet { alpha: f64 },
    /// exp(−(−x)^α) for x < 0: from laws bounded above, near the end like (end − x)^α
    /// (uniform with α = 1).
    ReversedWeibull { alpha: f64 },
}

/// The centring and scaling under which the largest of n draws tends to a limit:
/// (Mₙ − centre) / scale → `limit` as n grows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaxLimit {
    /// bₙ.
    pub centre: f64,
    /// aₙ > 0.
    pub scale: f64,
    /// The standard limit as a generalised extreme value law: Gumbel GEV(0, 1, 0),
    /// Fréchet(α) GEV(1, 1/α, 1/α), reversed Weibull(α) GEV(−1, 1/α, −1/α).
    pub limit: Gev,
    /// Which of the three limits it is.
    pub family: Extreme,
}

impl MaxLimit {
    /// The law that approximates Mₙ itself: centre + scale × the limit.
    pub fn law_of_max(&self) -> Gev {
        Gev { location: self.centre + self.scale * self.limit.location, scale: self.scale * self.limit.scale, shape: self.limit.shape }
    }
}

const GUMBEL_LIMIT: Gev = Gev { location: 0.0, scale: 1.0, shape: 0.0 };

fn frechet_limit(alpha: f64) -> Gev {
    Gev { location: 1.0, scale: 1.0 / alpha, shape: 1.0 / alpha }
}

fn reversed_weibull_limit(alpha: f64) -> Gev {
    Gev { location: -1.0, scale: 1.0 / alpha, shape: -1.0 / alpha }
}

/// The classical norming constants of the largest of n ≥ 2 draws, for the laws where
/// they are known in closed form:
///
/// - exponential (rate λ): bₙ = ln n / λ, aₙ = 1/λ, Gumbel (exact in the limit; the gap
///   between the cdfs falls as 1/n);
/// - normal (μ, σ): the classical asymptotic constants bₙ = μ + σ(√(2 ln n) − (ln ln n +
///   ln 4π) / (2√(2 ln n))), aₙ = σ / √(2 ln n), Gumbel (the gap falls only as 1/ln n;
///   [`normal_max_by_quantile`] gives the better constants bₙ = Φ⁻¹(1 − 1/n));
/// - uniform (lo, hi): bₙ = hi, aₙ = (hi − lo)/n, reversed Weibull with α = 1;
/// - Pareto (x_m, α): bₙ = 0, aₙ = x_m n^{1/α}, Fréchet with this α;
/// - Cauchy (c, γ): bₙ = c, aₙ = γn/π, Fréchet with α = 1.
///
/// None for any other law, an invalid one, or n < 2.
pub fn max_limit(law: &AnyLaw, n: f64) -> Option<MaxLimit> {
    if !(n >= 2.0) || !law.valid() {
        return None;
    }
    let (centre, scale, limit, family) = match *law {
        AnyLaw::Dist(Dist::Exponential { rate }) => (n.ln() / rate, 1.0 / rate, GUMBEL_LIMIT, Extreme::Gumbel),
        AnyLaw::Dist(Dist::Normal { mean, sd }) => {
            let r = (2.0 * n.ln()).sqrt();
            (mean + sd * (r - (n.ln().ln() + (4.0 * PI).ln()) / (2.0 * r)), sd / r, GUMBEL_LIMIT, Extreme::Gumbel)
        }
        AnyLaw::Dist(Dist::Uniform { lo, hi }) => (hi, (hi - lo) / n, reversed_weibull_limit(1.0), Extreme::ReversedWeibull { alpha: 1.0 }),
        AnyLaw::More(More::Pareto(Pareto { scale, shape })) => (0.0, scale * n.powf(1.0 / shape), frechet_limit(shape), Extreme::Frechet { alpha: shape }),
        AnyLaw::Dist(Dist::Cauchy { centre, scale }) => (centre, scale * n / PI, frechet_limit(1.0), Extreme::Frechet { alpha: 1.0 }),
        _ => return None,
    };
    Some(MaxLimit { centre, scale, limit, family })
}

/// The normal's norming constants by its quantile: bₙ = μ + σΦ⁻¹(1 − 1/n), aₙ = 1 / (n
/// f(bₙ)) (f the normal density), for n ≥ 2. They make the Gumbel limit far closer at
/// moderate n than the classical ones of [`max_limit`] (though still only as 1/ln n).
pub fn normal_max_by_quantile(mean: f64, sd: f64, n: f64) -> Option<MaxLimit> {
    if !(n >= 2.0) || !(Dist::Normal { mean, sd }).valid() {
        return None;
    }
    let z = -normal_quantile(1.0 / n);
    Some(MaxLimit { centre: mean + sd * z, scale: sd / (n * normal_pdf(z)), limit: GUMBEL_LIMIT, family: Extreme::Gumbel })
}

/// The expected number of records (draws larger than every one before) among n
/// independent draws from any law with a density: the harmonic number 1 + 1/2 + … + 1/n
/// (the k-th draw is a record with chance 1/k), about ln n + γ. Exact to rounding (0 for
/// n = 0).
pub fn expected_records(n: u64) -> f64 {
    harmonic(n, 1)
}

/// The variance of the number of records among n draws: Σ (1/k − 1/k²).
pub fn records_variance(n: u64) -> f64 {
    harmonic(n, 1) - harmonic(n, 2)
}

/// Σ_{k=1}^{n} 1/kᵖ for p = 1 or 2, by the Euler–Maclaurin formula beyond a thousand terms.
fn harmonic(n: u64, p: i32) -> f64 {
    if n <= 1000 {
        let mut s = Sum::default();
        for k in (1..=n).rev() {
            s.add(1.0 / (k as f64).powi(p));
        }
        return s.value();
    }
    let x = n as f64;
    if p == 1 {
        x.ln() + EULER_GAMMA + 0.5 / x - 1.0 / (12.0 * x * x) + 1.0 / (120.0 * x.powi(4))
    } else {
        PI * PI / 6.0 - 1.0 / x + 0.5 / (x * x) - 1.0 / (6.0 * x.powi(3)) + 1.0 / (30.0 * x.powi(5))
    }
}

// ----- the exponential family --------------------------------------------------------------

/// ln(1 + e^η) without overflow.
fn softplus(eta: f64) -> f64 {
    eta.max(0.0) + (-eta.abs()).exp().ln_1p()
}

/// 1 / (1 + e^{−η}).
fn logistic(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// A member of the exponential family, its density written h(x) exp(η · T(x) − A(η)).
///
/// Every member has *usual* parameters (those of the law it is) and *natural* ones η,
/// passed as slices of their dimension; the statistic T(x), its mean ∇A(η) and its
/// covariance ∇²A(η) are slices too (a covariance row by row). In this table, x is one
/// observation (for the categorical, the index of its category):
///
/// | member | usual | η | T(x) | A(η) | h(x) |
/// |---|---|---|---|---|---|
/// | `Bernoulli` | [p] | ln(p/(1−p)) | x | ln(1 + e^η) | 1 on {0, 1} |
/// | `Binomial { n }` | [p] | ln(p/(1−p)) | x | n ln(1 + e^η) | C(n, x) |
/// | `Poisson` | [λ] | ln λ | x | e^η | 1/x! |
/// | `Geometric` (tries 1, 2, …) | [p] | ln(1−p) | x | η − ln(1 − e^η) | 1 |
/// | `NegativeBinomial { r }` (failures) | [p] | ln(1−p) | x | −r ln(1 − e^η) | Γ(x+r)/(x! Γ(r)) |
/// | `Exponential` | [rate λ] | −λ | x | −ln(−η) | 1 on x ≥ 0 |
/// | `NormalKnownVariance { variance }` | [μ] | μ/σ² | x | σ²η²/2 | the N(0, σ²) density |
/// | `Normal` | [μ, σ²] (variance, not sd) | [μ/σ², −1/(2σ²)] | [x, x²] | −η₁²/(4η₂) − ½ln(−2η₂) | 1/√(2π) |
/// | `Gamma` | [shape k, rate λ] | [k − 1, −λ] | [ln x, x] | ln Γ(η₁+1) − (η₁+1) ln(−η₂) | 1 on x > 0 |
/// | `Beta` | [a, b] | [a − 1, b − 1] | [ln x, ln(1−x)] | ln B(η₁+1, η₂+1) | 1 on (0, 1) |
/// | `Categorical { k }` | [p₀ … p_{k−1}] | ln(pᵢ/p_{k−1}), i < k−1 | [x = i], i < k−1 | ln(1 + Σ e^{ηᵢ}) | 1 |
///
/// (Books differ on the gamma and beta: some take η = (k, −λ) with h = 1/x, or η = (a, b)
/// with h = 1/(x(1−x)); the forms here keep h = 1.) A wrong-length slice or a parameter
/// outside its range gives an empty Vec or NaN; a probability of 0 or 1 gives an
/// infinite natural parameter, which the rest accepts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    /// 1 with chance p, else 0.
    Bernoulli,
    /// The successes in n tries, n fixed.
    Binomial { n: u32 },
    /// A count of mean λ.
    Poisson,
    /// The try on which the first success comes (1, 2, …).
    Geometric,
    /// The failures before the r-th success, r fixed.
    NegativeBinomial { r: f64 },
    /// A waiting time of rate λ.
    Exponential,
    /// The normal with its variance known: only the mean is a parameter.
    NormalKnownVariance { variance: f64 },
    /// The normal with both mean and variance parameters.
    Normal,
    /// The gamma, shape and rate both parameters.
    Gamma,
    /// The beta, both shapes parameters.
    Beta,
    /// One of k categories (indices 0 to k − 1).
    Categorical { k: usize },
}

impl Family {
    /// The number of natural parameters (k − 1 for the categorical).
    pub fn dim(&self) -> usize {
        match *self {
            Family::Normal | Family::Gamma | Family::Beta => 2,
            Family::Categorical { k } => k.saturating_sub(1),
            _ => 1,
        }
    }

    /// The number of usual parameters (k for the categorical).
    pub fn usual_dim(&self) -> usize {
        match *self {
            Family::Categorical { k } => k,
            _ => self.dim(),
        }
    }

    /// Whether η is in the natural parameter space (where A is finite).
    pub fn in_domain(&self, eta: &[f64]) -> bool {
        if eta.len() != self.dim() || eta.iter().any(|e| e.is_nan()) {
            return false;
        }
        match *self {
            Family::NegativeBinomial { r } => r > 0.0 && r.is_finite() && eta[0] < 0.0,
            Family::Geometric | Family::Exponential => eta[0] < 0.0,
            Family::Normal => eta[0].is_finite() && eta[1] < 0.0,
            Family::Gamma => eta[0] > -1.0 && eta[1] < 0.0 && eta[0].is_finite(),
            Family::Beta => eta[0] > -1.0 && eta[1] > -1.0 && eta[0].is_finite() && eta[1].is_finite(),
            Family::NormalKnownVariance { variance } => variance > 0.0 && variance.is_finite() && eta[0].is_finite(),
            _ => true,
        }
    }

    /// The natural parameters from the usual ones (empty if the slice has the wrong
    /// length).
    pub fn natural(&self, usual: &[f64]) -> Vec<f64> {
        if usual.len() != self.usual_dim() {
            return Vec::new();
        }
        let logit = |p: f64| p.ln() - (-p).ln_1p();
        match *self {
            Family::Bernoulli | Family::Binomial { .. } => vec![logit(usual[0])],
            Family::Poisson => vec![usual[0].ln()],
            Family::Geometric | Family::NegativeBinomial { .. } => vec![(-usual[0]).ln_1p()],
            Family::Exponential => vec![-usual[0]],
            Family::NormalKnownVariance { variance } => vec![usual[0] / variance],
            Family::Normal => vec![usual[0] / usual[1], -0.5 / usual[1]],
            Family::Gamma => vec![usual[0] - 1.0, -usual[1]],
            Family::Beta => vec![usual[0] - 1.0, usual[1] - 1.0],
            Family::Categorical { k } => {
                if k == 0 {
                    return Vec::new();
                }
                let last = usual[k - 1];
                (0..k - 1).map(|i| (usual[i] / last).ln()).collect()
            }
        }
    }

    /// The usual parameters from the natural ones.
    pub fn usual(&self, eta: &[f64]) -> Vec<f64> {
        if eta.len() != self.dim() {
            return Vec::new();
        }
        match *self {
            Family::Bernoulli | Family::Binomial { .. } => vec![logistic(eta[0])],
            Family::Poisson => vec![eta[0].exp()],
            Family::Geometric | Family::NegativeBinomial { .. } => vec![-eta[0].exp_m1()],
            Family::Exponential => vec![-eta[0]],
            Family::NormalKnownVariance { variance } => vec![eta[0] * variance],
            Family::Normal => {
                let v = -0.5 / eta[1];
                vec![eta[0] * v, v]
            }
            Family::Gamma => vec![eta[0] + 1.0, -eta[1]],
            Family::Beta => vec![eta[0] + 1.0, eta[1] + 1.0],
            Family::Categorical { .. } => {
                let a = self.log_normaliser(eta);
                let mut p: Vec<f64> = eta.iter().map(|e| (e - a).exp()).collect();
                p.push((-a).exp());
                p
            }
        }
    }

    /// The sufficient statistic T(x).
    pub fn statistic(&self, x: f64) -> Vec<f64> {
        match *self {
            Family::Normal => vec![x, x * x],
            Family::Gamma => vec![x.ln(), x],
            Family::Beta => vec![x.ln(), (-x).ln_1p()],
            Family::Categorical { k } => (0..k.saturating_sub(1)).map(|i| if x == i as f64 { 1.0 } else { 0.0 }).collect(),
            _ => vec![x],
        }
    }

    /// ln h(x), the base measure: −∞ off the support.
    pub fn ln_base(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let whole = |lo: f64, hi: f64| whole_in(x, lo, hi);
        match *self {
            Family::Bernoulli => {
                if whole(0.0, 1.0) {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::Binomial { n } => {
                if whole(0.0, n as f64) {
                    ln_choose(n as f64, x)
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::Poisson => {
                if whole(0.0, f64::INFINITY) {
                    -ln_gamma(x + 1.0)
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::Geometric => {
                if whole(1.0, f64::INFINITY) {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::NegativeBinomial { r } => {
                if whole(0.0, f64::INFINITY) {
                    ln_gamma(x + r) - ln_gamma(x + 1.0) - ln_gamma(r)
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::Exponential => {
                if x >= 0.0 && x.is_finite() {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::NormalKnownVariance { variance } => -0.5 * x * x / variance - 0.5 * variance.ln() - LN_SQRT_2PI,
            Family::Normal => -LN_SQRT_2PI,
            Family::Gamma => {
                if x > 0.0 && x.is_finite() {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::Beta => {
                if x > 0.0 && x < 1.0 {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            Family::Categorical { k } => {
                if k > 0 && whole(0.0, (k - 1) as f64) {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
        }
    }

    /// The log-normaliser A(η) (the cumulant generating function of T, shifted): NaN
    /// outside the natural parameter space.
    pub fn log_normaliser(&self, eta: &[f64]) -> f64 {
        if !self.in_domain(eta) {
            return f64::NAN;
        }
        match *self {
            Family::Bernoulli => softplus(eta[0]),
            Family::Binomial { n } => n as f64 * softplus(eta[0]),
            Family::Poisson => eta[0].exp(),
            Family::Geometric => eta[0] - (-eta[0].exp_m1()).ln(),
            Family::NegativeBinomial { r } => -r * (-eta[0].exp_m1()).ln(),
            Family::Exponential => -(-eta[0]).ln(),
            Family::NormalKnownVariance { variance } => 0.5 * variance * eta[0] * eta[0],
            Family::Normal => -eta[0] * eta[0] / (4.0 * eta[1]) - 0.5 * (-2.0 * eta[1]).ln(),
            Family::Gamma => ln_gamma(eta[0] + 1.0) - (eta[0] + 1.0) * (-eta[1]).ln(),
            Family::Beta => ln_beta(eta[0] + 1.0, eta[1] + 1.0),
            Family::Categorical { .. } => {
                let m = eta.iter().cloned().fold(0.0, f64::max);
                m + ((-m).exp() + eta.iter().map(|e| (e - m).exp()).sum::<f64>()).ln()
            }
        }
    }

    /// ∇A(η) = E[T(X)].
    pub fn mean_statistic(&self, eta: &[f64]) -> Vec<f64> {
        if !self.in_domain(eta) {
            return Vec::new();
        }
        match *self {
            Family::Bernoulli => vec![logistic(eta[0])],
            Family::Binomial { n } => vec![n as f64 * logistic(eta[0])],
            Family::Poisson => vec![eta[0].exp()],
            Family::Geometric => vec![-1.0 / eta[0].exp_m1()],
            Family::NegativeBinomial { r } => vec![-r * eta[0].exp() / eta[0].exp_m1()],
            Family::Exponential => vec![-1.0 / eta[0]],
            Family::NormalKnownVariance { variance } => vec![variance * eta[0]],
            Family::Normal => {
                let (m, v) = (-eta[0] / (2.0 * eta[1]), -0.5 / eta[1]);
                vec![m, m * m + v]
            }
            Family::Gamma => vec![digamma(eta[0] + 1.0) - (-eta[1]).ln(), -(eta[0] + 1.0) / eta[1]],
            Family::Beta => {
                let s = digamma(eta[0] + eta[1] + 2.0);
                vec![digamma(eta[0] + 1.0) - s, digamma(eta[1] + 1.0) - s]
            }
            Family::Categorical { .. } => {
                let mut p = self.usual(eta);
                p.pop();
                p
            }
        }
    }

    /// ∇²A(η) = Cov[T(X)], row by row (dim × dim).
    pub fn covariance_statistic(&self, eta: &[f64]) -> Vec<f64> {
        if !self.in_domain(eta) {
            return Vec::new();
        }
        match *self {
            Family::Bernoulli => {
                let p = logistic(eta[0]);
                vec![p * (1.0 - p)]
            }
            Family::Binomial { n } => {
                let p = logistic(eta[0]);
                vec![n as f64 * p * (1.0 - p)]
            }
            Family::Poisson => vec![eta[0].exp()],
            Family::Geometric => {
                let d = eta[0].exp_m1();
                vec![eta[0].exp() / (d * d)]
            }
            Family::NegativeBinomial { r } => {
                let d = eta[0].exp_m1();
                vec![r * eta[0].exp() / (d * d)]
            }
            Family::Exponential => vec![1.0 / (eta[0] * eta[0])],
            Family::NormalKnownVariance { variance } => vec![variance],
            Family::Normal => {
                let (e1, e2) = (eta[0], eta[1]);
                let c11 = -0.5 / e2;
                let c12 = e1 / (2.0 * e2 * e2);
                let c22 = -e1 * e1 / (2.0 * e2 * e2 * e2) + 0.5 / (e2 * e2);
                vec![c11, c12, c12, c22]
            }
            Family::Gamma => {
                let (k, lam) = (eta[0] + 1.0, -eta[1]);
                vec![trigamma(k), 1.0 / lam, 1.0 / lam, k / (lam * lam)]
            }
            Family::Beta => {
                let s = trigamma(eta[0] + eta[1] + 2.0);
                vec![trigamma(eta[0] + 1.0) - s, -s, -s, trigamma(eta[1] + 1.0) - s]
            }
            Family::Categorical { .. } => {
                let p = self.mean_statistic(eta);
                let d = p.len();
                let mut c = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..d {
                        c[i * d + j] = if i == j { p[i] } else { 0.0 } - p[i] * p[j];
                    }
                }
                c
            }
        }
    }

    /// ln h(x) + η · T(x) − A(η): the log-density (log-probability) of the member at x.
    pub fn ln_density(&self, eta: &[f64], x: f64) -> f64 {
        let lb = self.ln_base(x);
        if lb == f64::NEG_INFINITY {
            return lb;
        }
        let t = self.statistic(x);
        if t.len() != eta.len() {
            return f64::NAN;
        }
        let dot: f64 = eta.iter().zip(&t).map(|(e, t)| if *t == 0.0 { 0.0 } else { e * t }).sum();
        lb + dot - self.log_normaliser(eta)
    }

    /// The law the member is, from its usual parameters (None for the categorical, which
    /// is [`Categorical`], not a law of one number).
    pub fn law(&self, usual: &[f64]) -> Option<AnyLaw> {
        if usual.len() != self.usual_dim() {
            return None;
        }
        let u = usual;
        Some(match *self {
            Family::Bernoulli => Dist::Bernoulli { p: u[0] }.into(),
            Family::Binomial { n } => Dist::Binomial { n, p: u[0] }.into(),
            Family::Poisson => Dist::Poisson { mean: u[0] }.into(),
            Family::Geometric => Dist::Geometric { p: u[0] }.into(),
            Family::NegativeBinomial { r } => NegativeBinomial { r, p: u[0] }.into(),
            Family::Exponential => Dist::Exponential { rate: u[0] }.into(),
            Family::NormalKnownVariance { variance } => Dist::Normal { mean: u[0], sd: variance.sqrt() }.into(),
            Family::Normal => Dist::Normal { mean: u[0], sd: u[1].sqrt() }.into(),
            Family::Gamma => Dist::Gamma { shape: u[0], rate: u[1] }.into(),
            Family::Beta => Dist::Beta { a: u[0], b: u[1] }.into(),
            Family::Categorical { .. } => return None,
        })
    }

    /// The Kullback–Leibler divergence KL(P_{η₁} ‖ P_{η₂}) = E₁[ln p₁/p₂] between two members,
    /// as the Bregman divergence of A: A(η₂) − A(η₁) − (η₂ − η₁) · ∇A(η₁). Exact to rounding;
    /// NaN outside the natural parameter space.
    pub fn kl_divergence(&self, eta1: &[f64], eta2: &[f64]) -> f64 {
        if !self.in_domain(eta1) || !self.in_domain(eta2) {
            return f64::NAN;
        }
        let g = self.mean_statistic(eta1);
        let dot: f64 = eta1.iter().zip(eta2).zip(&g).map(|((a, b), g)| (b - a) * g).sum();
        self.log_normaliser(eta2) - self.log_normaliser(eta1) - dot
    }
}

/// KL(p ‖ q) = E_p[ln p(X) − ln q(X)] by quadrature (a sum for a count), for any two laws:
/// +∞ if p puts probability where q has none (its support is not inside q's, or one
/// counts and the other does not). Accurate to about 1e-12 absolute where it is finite.
pub fn kl_by_quadrature<P: Law + ?Sized, Q: Law + ?Sized>(p: &P, q: &Q) -> f64 {
    if !p.valid() || !q.valid() {
        return f64::NAN;
    }
    let ((pl, ph), (ql, qh)) = (p.support(), q.support());
    if p.discrete() != q.discrete() || pl < ql || ph > qh {
        return f64::INFINITY;
    }
    expect(p, |x| p.ln_density(x) - q.ln_density(x))
}

// ----- exponential tilting -------------------------------------------------------------------

/// The exponential tilt of a law: density e^{tx} f(x) / M(t), for a t where the law's mgf
/// M exists. Tilting a member of an exponential family moves its natural parameter by t
/// (see [`tilt`], which gives that member); this works for any law, by quadrature: the
/// cdf and survival are integrals of the tilted density (sums for a count), its moments
/// and entropy quadratures, its quantiles roots of those. Its cgf is exact: K(t + s) −
/// K(t).
pub struct Tilted<'a, L: Law + ?Sized> {
    /// The law tilted.
    pub law: &'a L,
    /// The tilt: the density is multiplied by e^{tx} and renormalised.
    pub t: f64,
    /// ln M(t).
    k: f64,
    pts: Vec<f64>,
}

impl<'a, L: Law + ?Sized> Tilted<'a, L> {
    /// The tilt by t, or None where the law's mgf does not exist at t.
    pub fn new(law: &'a L, t: f64) -> Option<Self> {
        let k = law.cgf(t)?;
        if !k.is_finite() {
            return None;
        }
        let mut pts = if law.discrete() { Vec::new() } else { landmarks(law) };
        // (where the tilt moves the bulk: the tilted mean, roughly)
        if !law.discrete() {
            let h = 1e-4 * (1.0 + t.abs());
            if let (Some(a), Some(b)) = (law.cgf(t + h), law.cgf(t - h)) {
                let (lo, hi) = law.support();
                pts.push(((a - b) / (2.0 * h)).max(lo).min(hi));
            }
            let (lo, hi) = law.support();
            pts = tidy_points(pts, lo, hi);
        }
        Some(Tilted { law, t, k, pts })
    }
    /// The moments exist where the mgf exists a little either side of t.
    fn moments_exist(&self) -> bool {
        let h = 1e-6 * (1.0 + self.t.abs());
        self.t == 0.0 || self.law.cgf(self.t + h).is_some() && self.law.cgf(self.t - h).is_some()
    }
    fn integral(&self, mut g: impl FnMut(f64) -> f64, a: f64, b: f64) -> f64 {
        let mut pts: Vec<f64> = self.pts.iter().copied().filter(|x| *x > a && *x < b).collect();
        pts.push(a);
        pts.push(b);
        let pts = tidy_points(pts, a, b);
        integrate_pieces(
            |x| {
                let d = self.density(x);
                if d == 0.0 {
                    0.0
                } else {
                    g(x) * d
                }
            },
            &pts,
        )
    }
}

impl<L: Law + ?Sized> Law for Tilted<'_, L> {
    fn valid(&self) -> bool {
        self.law.valid() && self.k.is_finite()
    }
    fn discrete(&self) -> bool {
        self.law.discrete()
    }
    fn support(&self) -> (f64, f64) {
        self.law.support()
    }
    fn density(&self, x: f64) -> f64 {
        self.ln_density(x).exp()
    }
    fn ln_density(&self, x: f64) -> f64 {
        let l = self.law.ln_density(x);
        if l == f64::NEG_INFINITY {
            return l;
        }
        l + self.t * x - self.k
    }
    fn cdf(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x < lo {
            return 0.0;
        }
        if x >= hi {
            return 1.0;
        }
        if self.discrete() {
            return tail_sum(self, x.floor(), lo, -1.0).min(1.0);
        }
        self.integral(|_| 1.0, lo, x).max(0.0).min(1.0)
    }
    fn survival(&self, x: f64) -> f64 {
        if !self.valid() || x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x < lo {
            return 1.0;
        }
        if x >= hi {
            return 0.0;
        }
        if self.discrete() {
            return tail_sum(self, x.floor() + 1.0, hi, 1.0).min(1.0);
        }
        self.integral(|_| 1.0, x, hi).max(0.0).min(1.0)
    }
    fn quantile(&self, p: f64) -> f64 {
        quantile_by_search(self, p)
    }
    fn mode(&self) -> Option<f64> {
        if !self.valid() {
            return None;
        }
        if self.discrete() {
            // (uphill from the law's own mode: the sums start from the mode, so it must not
            // come from quantiles, which come from the sums)
            let start = self.law.mode().unwrap_or_else(|| self.law.median());
            return Some(climb(self, start));
        }
        Some(mode_by_search(self))
    }
    fn mean(&self) -> Option<f64> {
        if self.t == 0.0 {
            return self.law.mean();
        }
        (self.valid() && self.moments_exist()).then(|| {
            if self.discrete() {
                sum_count(self, |x| x)
            } else {
                self.integral(|x| x, self.support().0, self.support().1)
            }
        })
    }
    fn variance(&self) -> Option<f64> {
        if self.t == 0.0 {
            return self.law.variance();
        }
        let m = self.mean()?;
        Some(if self.discrete() { sum_count(self, |x| (x - m).powi(2)) } else { self.integral(|x| (x - m).powi(2), self.support().0, self.support().1) })
    }
    fn skewness(&self) -> Option<f64> {
        if self.t == 0.0 {
            return self.law.skewness();
        }
        let (m, v) = (self.mean()?, self.variance()?);
        let m3 = if self.discrete() { sum_count(self, |x| (x - m).powi(3)) } else { self.integral(|x| (x - m).powi(3), self.support().0, self.support().1) };
        (v > 0.0).then(|| m3 / v.powf(1.5))
    }
    fn excess_kurtosis(&self) -> Option<f64> {
        if self.t == 0.0 {
            return self.law.excess_kurtosis();
        }
        let (m, v) = (self.mean()?, self.variance()?);
        let m4 = if self.discrete() { sum_count(self, |x| (x - m).powi(4)) } else { self.integral(|x| (x - m).powi(4), self.support().0, self.support().1) };
        (v > 0.0).then(|| m4 / (v * v) - 3.0)
    }
    fn entropy(&self) -> Option<f64> {
        if self.t == 0.0 {
            return self.law.entropy();
        }
        if !(self.valid() && self.moments_exist()) {
            return None;
        }
        // −E_t[ln f + tX − K] = E_t[−ln f] − t E_t[X] + K
        Some(if self.discrete() {
            sum_count(self, |x| -self.ln_density(x))
        } else {
            self.integral(|x| -self.ln_density(x), self.support().0, self.support().1)
        })
    }
    fn cgf(&self, s: f64) -> Option<f64> {
        if !self.valid() || s.is_nan() {
            return None;
        }
        Some(self.law.cgf(self.t + s)? - self.k)
    }
    fn cf(&self, s: f64) -> (f64, f64) {
        cf_by_quadrature(self, s)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        self.quantile(unit(rng))
    }
    fn breaks(&self) -> Vec<f64> {
        self.law.breaks()
    }
}

/// The exponential tilt by t as a law of the same family, where tilting stays in it
/// (where the mgf exists at t): normal (μ + σ²t, σ); exponential (λ − t); gamma (k, λ − t);
/// chi-square (as the gamma (df/2, 1/2 − t)); Bernoulli and binomial (p eᵗ / (1 − p + p eᵗ));
/// Poisson (λeᵗ); geometric and negative binomial (1 − (1 − p)eᵗ). None for any other law
/// (use [`Tilted`]) or where the mgf does not exist.
pub fn tilt(law: &AnyLaw, t: f64) -> Option<AnyLaw> {
    if !law.valid() || !t.is_finite() || law.cgf(t).is_none() {
        return None;
    }
    let tilted_p = |p: f64| logistic(t + p.ln() - (-p).ln_1p());
    Some(match *law {
        AnyLaw::Dist(d) => match d {
            Dist::Normal { mean, sd } => Dist::Normal { mean: mean + sd * sd * t, sd }.into(),
            Dist::Exponential { rate } => Dist::Exponential { rate: rate - t }.into(),
            Dist::Gamma { shape, rate } => Dist::Gamma { shape, rate: rate - t }.into(),
            Dist::ChiSquare { df } => Dist::Gamma { shape: 0.5 * df, rate: 0.5 - t }.into(),
            Dist::Bernoulli { p } => Dist::Bernoulli { p: tilted_p(p) }.into(),
            Dist::Binomial { n, p } => Dist::Binomial { n, p: tilted_p(p) }.into(),
            Dist::Poisson { mean } => Dist::Poisson { mean: mean * t.exp() }.into(),
            Dist::Geometric { p } => Dist::Geometric { p: -(t + (-p).ln_1p()).exp_m1() }.into(),
            _ => return None,
        },
        AnyLaw::More(More::NegativeBinomial(NegativeBinomial { r, p })) => NegativeBinomial { r, p: -(t + (-p).ln_1p()).exp_m1() }.into(),
        _ => return None,
    })
}

// ----- conjugate pairs ---------------------------------------------------------------------------

/// A beta (a, b) prior on the chance θ of a Bernoulli or binomial count. After s
/// successes and f failures (in any number of tries; these are the sufficient
/// statistics) the posterior is beta (a + s, b + f); the posterior predictive of the
/// number of successes in m further tries is beta-binomial (m, a′, b′) (for one try, a
/// Bernoulli with chance a′/(a′ + b′)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaPrior {
    /// The first shape, a > 0.
    pub a: f64,
    /// The second shape, b > 0.
    pub b: f64,
}

impl BetaPrior {
    /// The prior (or posterior) as a law.
    pub fn law(&self) -> Dist {
        Dist::Beta { a: self.a, b: self.b }
    }
    /// After this many successes and failures: beta (a + successes, b + failures).
    pub fn posterior(&self, successes: f64, failures: f64) -> BetaPrior {
        BetaPrior { a: self.a + successes, b: self.b + failures }
    }
    /// The posterior predictive of the successes in `tries` more tries.
    pub fn predictive(&self, tries: u32) -> BetaBinomial {
        BetaBinomial { n: tries, a: self.a, b: self.b }
    }
}

/// A gamma (shape α, rate β) prior on a rate λ: of a Poisson count, or of an exponential
/// waiting time.
///
/// - Poisson: after n counts adding up to S, gamma (α + S, β + n); the predictive of the
///   next count is negative binomial (r = α′, p = β′ / (β′ + 1)) (failures convention).
/// - Exponential: after n waiting times adding up to S, gamma (α + n, β + S); the
///   predictive of the next waiting time is Lomax (α′, β′).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GammaPrior {
    /// α > 0.
    pub shape: f64,
    /// β > 0.
    pub rate: f64,
}

impl GammaPrior {
    /// The prior (or posterior) as a law.
    pub fn law(&self) -> Dist {
        Dist::Gamma { shape: self.shape, rate: self.rate }
    }
    /// After `count` Poisson counts adding up to `total`.
    pub fn posterior_poisson(&self, total: f64, count: f64) -> GammaPrior {
        GammaPrior { shape: self.shape + total, rate: self.rate + count }
    }
    /// The posterior predictive of the next Poisson count.
    pub fn predictive_poisson(&self) -> NegativeBinomial {
        NegativeBinomial { r: self.shape, p: self.rate / (self.rate + 1.0) }
    }
    /// After `count` exponential waiting times adding up to `total`.
    pub fn posterior_exponential(&self, total: f64, count: f64) -> GammaPrior {
        GammaPrior { shape: self.shape + count, rate: self.rate + total }
    }
    /// The posterior predictive of the next waiting time.
    pub fn predictive_exponential(&self) -> Lomax {
        Lomax { shape: self.shape, scale: self.rate }
    }
}

/// A normal (m, v) prior on the mean μ of normal observations whose variance σ² is known.
/// After n observations with sample mean x̄ the posterior is normal with precision 1/v +
/// n/σ² and mean (m/v + n x̄/σ²) / precision; the predictive of the next observation is
/// normal with that mean and variance σ² + the posterior variance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalPrior {
    /// m, the prior mean of μ.
    pub mean: f64,
    /// v > 0, the prior variance of μ.
    pub variance: f64,
}

impl NormalPrior {
    /// The prior (or posterior) on μ as a law.
    pub fn law(&self) -> Dist {
        Dist::Normal { mean: self.mean, sd: self.variance.sqrt() }
    }
    /// After `count` observations with this mean, each with variance `noise_variance`.
    pub fn posterior(&self, count: f64, sample_mean: f64, noise_variance: f64) -> NormalPrior {
        let precision = 1.0 / self.variance + count / noise_variance;
        let mean = (self.mean / self.variance + count * sample_mean / noise_variance) / precision;
        let mean = if count == 0.0 { self.mean } else { mean };
        NormalPrior { mean, variance: 1.0 / precision }
    }
    /// The posterior predictive of the next observation.
    pub fn predictive(&self, noise_variance: f64) -> Dist {
        Dist::Normal { mean: self.mean, sd: (self.variance + noise_variance).sqrt() }
    }
}

/// The normal–inverse-gamma prior on the mean μ and variance σ² of normal observations,
/// both unknown: σ² ~ inverse gamma (shape α, scale β), and given σ², μ ~ normal (m, σ²/κ)
/// (parameters `mean` m, `kappa` κ > 0, `shape` α > 0, `scale` β > 0). After n observations
/// with sample mean x̄ and sum of squared deviations SS = Σ(xᵢ − x̄)² (the sufficient
/// statistics): κ′ = κ + n, m′ = (κm + n x̄)/κ′, α′ = α + n/2, β′ = β + SS/2 + κn(x̄ − m)² /
/// (2κ′). The predictive of the next observation is Student's t with 2α′ degrees of
/// freedom, location m′ and scale √(β′(κ′ + 1)/(α′κ′)); the marginal of μ is t with 2α′, m′,
/// √(β′/(α′κ′)); the marginal of σ² is the inverse gamma (α′, β′).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalInverseGamma {
    /// m, the centre of μ.
    pub mean: f64,
    /// κ > 0: μ has variance σ²/κ given σ² (κ prior observations' worth).
    pub kappa: f64,
    /// α > 0, the inverse gamma's shape.
    pub shape: f64,
    /// β > 0, the inverse gamma's scale.
    pub scale: f64,
}

impl NormalInverseGamma {
    /// Whether the four parameters are in their ranges.
    pub fn valid(&self) -> bool {
        self.mean.is_finite() && self.kappa > 0.0 && self.kappa.is_finite() && InverseGamma { shape: self.shape, scale: self.scale }.valid()
    }
    /// ln of the joint density of (μ, σ²): the inverse gamma's at σ² times the normal's
    /// (m, σ²/κ) at μ.
    pub fn ln_density(&self, mu: f64, variance: f64) -> f64 {
        if !self.valid() {
            return f64::NAN;
        }
        let ig = InverseGamma { shape: self.shape, scale: self.scale }.ln_density(variance);
        if ig == f64::NEG_INFINITY {
            return ig;
        }
        let v = variance / self.kappa;
        ig - 0.5 * (mu - self.mean).powi(2) / v - 0.5 * v.ln() - LN_SQRT_2PI
    }
    /// After `count` observations with this mean and sum of squared deviations from it.
    pub fn posterior(&self, count: f64, sample_mean: f64, sum_squares: f64) -> NormalInverseGamma {
        let k = self.kappa + count;
        let m = if count == 0.0 { self.mean } else { (self.kappa * self.mean + count * sample_mean) / k };
        let shift = if count == 0.0 { 0.0 } else { self.kappa * count * (sample_mean - self.mean).powi(2) / (2.0 * k) };
        NormalInverseGamma { mean: m, kappa: k, shape: self.shape + 0.5 * count, scale: self.scale + 0.5 * sum_squares + shift }
    }
    /// The posterior predictive of the next observation: Student's t.
    pub fn predictive(&self) -> StudentT {
        StudentT { df: 2.0 * self.shape, location: self.mean, scale: (self.scale * (self.kappa + 1.0) / (self.shape * self.kappa)).sqrt() }
    }
    /// The marginal law of μ: Student's t.
    pub fn mean_marginal(&self) -> StudentT {
        StudentT { df: 2.0 * self.shape, location: self.mean, scale: (self.scale / (self.shape * self.kappa)).sqrt() }
    }
    /// The marginal law of σ²: the inverse gamma.
    pub fn variance_marginal(&self) -> InverseGamma {
        InverseGamma { shape: self.shape, scale: self.scale }
    }
}

/// A Pareto (scale m, shape α) prior on the upper end θ of uniform observations on 0 to θ.
/// After n observations whose largest is M (the sufficient statistics), Pareto (max(m,
/// M), α + n); the predictive of the next observation is [`UniformPareto`] (m′, α′).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParetoPrior {
    /// m > 0, the least value θ can take.
    pub scale: f64,
    /// α > 0.
    pub shape: f64,
}

impl ParetoPrior {
    /// The prior (or posterior) on θ as a law.
    pub fn law(&self) -> Pareto {
        Pareto { scale: self.scale, shape: self.shape }
    }
    /// After `count` observations whose largest is `largest`.
    pub fn posterior(&self, count: f64, largest: f64) -> ParetoPrior {
        let scale = if count > 0.0 { self.scale.max(largest) } else { self.scale };
        ParetoPrior { scale, shape: self.shape + count }
    }
    /// The posterior predictive of the next observation.
    pub fn predictive(&self) -> UniformPareto {
        UniformPareto { scale: self.scale, shape: self.shape }
    }
}

// ----- Fisher information ------------------------------------------------------------------------

/// A model with one parameter θ, for Fisher information: the law it gives at θ and the
/// information I(θ) = E[(∂/∂θ ln f(X; θ))²] = −E[∂²/∂θ² ln f(X; θ)] of one observation, in
/// closed form, in the usual parameter:
///
/// | model | θ | I(θ) |
/// |---|---|---|
/// | `Bernoulli` | p | 1/(p(1−p)) |
/// | `Binomial { n }` | p | n/(p(1−p)) |
/// | `Poisson` | λ | 1/λ |
/// | `Geometric` (tries) | p | 1/(p²(1−p)) |
/// | `NegativeBinomial { r }` (failures) | p | r/(p²(1−p)) |
/// | `Exponential` | rate λ | 1/λ² |
/// | `NormalMean { sd }` | μ | 1/σ² |
/// | `NormalVariance { mean }` | σ² | 1/(2σ⁴) |
/// | `GammaRate { shape }` | rate λ | k/λ² |
/// | `GammaShape { rate }` | shape k | ψ′(k) |
/// | `Categorical`-like members have matrices: see [`Family::covariance_statistic`] |
///
/// In the natural parameter of an exponential family the information is A″(η); under a
/// change of parameter it changes by the square of the derivative ([`reparametrise`]).
/// The uniform on 0 to θ is left out: its support moves with θ, the score has a mean of
/// −1/θ rather than 0, and the identities fail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    /// θ = p.
    Bernoulli,
    /// θ = p, with n tries.
    Binomial { n: u32 },
    /// θ = λ.
    Poisson,
    /// θ = p (tries until the first success).
    Geometric,
    /// θ = p, with r fixed (failures).
    NegativeBinomial { r: f64 },
    /// θ = the rate λ.
    Exponential,
    /// θ = μ, the standard deviation known.
    NormalMean { sd: f64 },
    /// θ = σ², the mean known.
    NormalVariance { mean: f64 },
    /// θ = the rate λ, the shape known.
    GammaRate { shape: f64 },
    /// θ = the shape k, the rate known.
    GammaShape { rate: f64 },
}

impl Model {
    /// The law of one observation at θ.
    pub fn law(&self, theta: f64) -> AnyLaw {
        match *self {
            Model::Bernoulli => Dist::Bernoulli { p: theta }.into(),
            Model::Binomial { n } => Dist::Binomial { n, p: theta }.into(),
            Model::Poisson => Dist::Poisson { mean: theta }.into(),
            Model::Geometric => Dist::Geometric { p: theta }.into(),
            Model::NegativeBinomial { r } => NegativeBinomial { r, p: theta }.into(),
            Model::Exponential => Dist::Exponential { rate: theta }.into(),
            Model::NormalMean { sd } => Dist::Normal { mean: theta, sd }.into(),
            Model::NormalVariance { mean } => Dist::Normal { mean, sd: theta.sqrt() }.into(),
            Model::GammaRate { shape } => Dist::Gamma { shape, rate: theta }.into(),
            Model::GammaShape { rate } => Dist::Gamma { shape: theta, rate }.into(),
        }
    }
    /// I(θ) in closed form (NaN where the law at θ is invalid or the information is
    /// infinite, as at p = 0 or 1).
    pub fn fisher(&self, theta: f64) -> f64 {
        if !self.law(theta).valid() {
            return f64::NAN;
        }
        let p = theta;
        let v = match *self {
            Model::Bernoulli => 1.0 / (p * (1.0 - p)),
            Model::Binomial { n } => n as f64 / (p * (1.0 - p)),
            Model::Poisson => 1.0 / theta,
            Model::Geometric => 1.0 / (p * p * (1.0 - p)),
            Model::NegativeBinomial { r } => r / (p * p * (1.0 - p)),
            Model::Exponential => 1.0 / (theta * theta),
            Model::NormalMean { sd } => 1.0 / (sd * sd),
            Model::NormalVariance { .. } => 0.5 / (theta * theta),
            Model::GammaRate { shape } => shape / (theta * theta),
            Model::GammaShape { .. } => trigamma(theta),
        };
        if v.is_finite() {
            v
        } else {
            f64::NAN
        }
    }
}

/// The information matrix of the normal in (μ, σ²) (row by row): diag(1/σ², 1/(2σ⁴)). In
/// (μ, σ) it is diag(1/σ², 2/σ²) ([`reparametrise_matrix`] takes one to the other).
pub fn fisher_normal(mean: f64, variance: f64) -> [f64; 4] {
    if !(mean.is_finite() && variance > 0.0 && variance.is_finite()) {
        return [f64::NAN; 4];
    }
    [1.0 / variance, 0.0, 0.0, 0.5 / (variance * variance)]
}

/// The information matrix of the gamma in (shape k, rate λ): [[ψ′(k), −1/λ], [−1/λ, k/λ²]].
pub fn fisher_gamma(shape: f64, rate: f64) -> [f64; 4] {
    if !(Dist::Gamma { shape, rate }).valid() {
        return [f64::NAN; 4];
    }
    [trigamma(shape), -1.0 / rate, -1.0 / rate, shape / (rate * rate)]
}

/// The information in a new parameter φ from that in θ: I_φ = I_θ (dθ/dφ)².
pub fn reparametrise(info: f64, dtheta_dphi: f64) -> f64 {
    info * dtheta_dphi * dtheta_dphi
}

/// The information matrix in new parameters φ from that in θ: Jᵀ I J, with J the d × d
/// Jacobian ∂θᵢ/∂φⱼ (row by row). Empty if the lengths do not fit d.
pub fn reparametrise_matrix(info: &[f64], jacobian: &[f64], d: usize) -> Vec<f64> {
    if info.len() != d * d || jacobian.len() != d * d {
        return Vec::new();
    }
    let mut out = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            let mut s = 0.0;
            for i in 0..d {
                for j in 0..d {
                    s += jacobian[i * d + a] * info[i * d + j] * jacobian[j * d + b];
                }
            }
            out[a * d + b] = s;
        }
    }
    out
}

/// The step for a numerical derivative in θ.
fn step_for(theta: f64) -> f64 {
    1e-3 * theta.abs().max(1e-3)
}

/// ∂/∂θ ln f(x; θ) by central differences with one Richardson step (error of order h⁴).
fn score_at<L: Law, F: Fn(f64) -> L>(law_at: &F, theta: f64, h: f64, x: f64) -> f64 {
    let d = |h: f64| (law_at(theta + h).ln_density(x) - law_at(theta - h).ln_density(x)) / (2.0 * h);
    (4.0 * d(0.5 * h) - d(h)) / 3.0
}

/// The Fisher information of a model with one parameter, E[score²], by quadrature (a sum
/// for a count) of the squared score under the law at θ, the score found by central
/// differences of `ln_density` in θ (with a Richardson step: about 1e-10 relative). For
/// tests of the closed forms, and for scenes with models of their own.
pub fn fisher_by_quadrature<L: Law, F: Fn(f64) -> L>(law_at: F, theta: f64) -> f64 {
    let h = step_for(theta);
    let law = law_at(theta);
    expect(&law, |x| score_at(&law_at, theta, h, x).powi(2))
}

/// The Fisher information as −E[∂²/∂θ² ln f], the second derivative by central
/// differences (with a Richardson step: about 1e-8 relative).
pub fn fisher_by_curvature<L: Law, F: Fn(f64) -> L>(law_at: F, theta: f64) -> f64 {
    let h = step_for(theta);
    let law = law_at(theta);
    expect(&law, |x| {
        let l0 = law_at(theta).ln_density(x);
        let d2 = |h: f64| (law_at(theta + h).ln_density(x) - 2.0 * l0 + law_at(theta - h).ln_density(x)) / (h * h);
        -(4.0 * d2(0.5 * h) - d2(h)) / 3.0
    })
}

/// The Fisher information matrix E[score scoreᵀ] of a model with several parameters, by
/// quadrature, the partial scores by central differences: d × d, row by row.
pub fn fisher_matrix_by_quadrature<L: Law, F: Fn(&[f64]) -> L>(law_at: F, theta: &[f64]) -> Vec<f64> {
    let d = theta.len();
    let law = law_at(theta);
    let mut out = vec![0.0; d * d];
    for a in 0..d {
        for b in a..d {
            let partial = |i: usize, x: f64| {
                let h = step_for(theta[i]);
                let at = |s: f64| {
                    let mut t = theta.to_vec();
                    t[i] += s;
                    law_at(&t).ln_density(x)
                };
                let dh = |h: f64| (at(h) - at(-h)) / (2.0 * h);
                (4.0 * dh(0.5 * h) - dh(h)) / 3.0
            };
            let v = expect(&law, |x| partial(a, x) * partial(b, x));
            out[a * d + b] = v;
            out[b * d + a] = v;
        }
    }
    out
}

// ----- comparing laws ----------------------------------------------------------------------------

/// The largest gap between two cdfs, sup over x of |F_a(x) − F_b(x)|, and where it is.
/// Where either law counts, at both sides of every jump (k and just below it) over the
/// stretch holding all but 1e-12 of either's probability: exact for two counts or a count
/// against a continuous law. Between two continuous laws, on 4000 points spread by both
/// laws' quantiles and refined at the largest (to about 1e-10). (The binomial (n, 0.3)
/// against the normal of the same mean and variance, without a continuity correction:
/// 0.084 at n = 10, 0.027 at n = 100, 0.0084 at n = 1000; against the Poisson of the
/// same mean, (n, 2/n): 0.0130 at n = 20, 0.0012 at n = 200.)
pub fn largest_cdf_gap<A: Law + ?Sized, B: Law + ?Sized>(a: &A, b: &B) -> (f64, f64) {
    if !a.valid() || !b.valid() {
        return (f64::NAN, f64::NAN);
    }
    let gap = |x: f64| (a.cdf(x) - b.cdf(x)).abs();
    let lo = a.quantile(1e-12).min(b.quantile(1e-12));
    let hi = a.upper_quantile(1e-12).max(b.upper_quantile(1e-12));
    let (mut best, mut at) = (0.0, lo);
    if a.discrete() || b.discrete() {
        let (lo, hi) = (lo.floor(), hi.ceil());
        if hi - lo > 1e7 {
            return (f64::NAN, f64::NAN);
        }
        let mut k = lo;
        while k <= hi {
            // at k (right after a jump) and just below it (before)
            for x in [k, k - 1e-9 * (1.0 + k.abs())] {
                let g = gap(x);
                if g > best {
                    best = g;
                    at = x;
                }
            }
            k += 1.0;
        }
        return (best, at);
    }
    let mut xs: Vec<f64> = (1..2000).map(|i| a.quantile(i as f64 / 2000.0)).chain((1..2000).map(|i| b.quantile(i as f64 / 2000.0))).collect();
    xs.push(lo);
    xs.push(hi);
    xs.retain(|x| x.is_finite());
    xs.sort_by(f64::total_cmp);
    let mut i_best = 0;
    for (i, &x) in xs.iter().enumerate() {
        let g = gap(x);
        if g > best {
            best = g;
            at = x;
            i_best = i;
        }
    }
    if xs.len() > 2 {
        let l = xs[i_best.saturating_sub(1)];
        let r = xs[(i_best + 1).min(xs.len() - 1)];
        let x = maximise(gap, l, r);
        if gap(x) > best {
            best = gap(x);
            at = x;
        }
    }
    (best, at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// |a − b| within tol of |b| (or of 1, where b is small).
    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + b.abs())
    }

    /// |a − b| within tol of |b|.
    fn rel(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs()
    }

    /// Every distribution the generic checks run over: stats' fourteen (with several
    /// parameters each) and every further law, in regimes that differ (shapes below and
    /// above 1, U-shapes, heavy tails where only some moments exist, the GEV through 0).
    fn every() -> Vec<(&'static str, AnyLaw)> {
        vec![
            ("normal", Dist::Normal { mean: 1.0, sd: 2.0 }.into()),
            ("uniform", Dist::Uniform { lo: -1.0, hi: 3.0 }.into()),
            ("exponential", Dist::Exponential { rate: 0.7 }.into()),
            ("gamma 0.6", Dist::Gamma { shape: 0.6, rate: 2.0 }.into()),
            ("gamma 4.5", Dist::Gamma { shape: 4.5, rate: 0.5 }.into()),
            ("beta U", Dist::Beta { a: 0.5, b: 0.5 }.into()),
            ("beta", Dist::Beta { a: 3.0, b: 7.0 }.into()),
            ("chi-square", Dist::ChiSquare { df: 3.0 }.into()),
            ("student 2.5", Dist::StudentT { df: 2.5 }.into()),
            ("student 5.5", Dist::StudentT { df: 5.5 }.into()),
            ("student 30", Dist::StudentT { df: 30.0 }.into()),
            ("F", Dist::F { d1: 4.0, d2: 12.0 }.into()),
            ("F 6 30", Dist::F { d1: 6.0, d2: 30.0 }.into()),
            ("cauchy", Dist::Cauchy { centre: 0.5, scale: 2.0 }.into()),
            ("log-normal", Dist::LogNormal { mu: 0.2, sigma: 0.6 }.into()),
            ("bernoulli", Dist::Bernoulli { p: 0.3 }.into()),
            ("binomial", Dist::Binomial { n: 12, p: 0.35 }.into()),
            ("binomial 400", Dist::Binomial { n: 400, p: 0.02 }.into()),
            ("poisson", Dist::Poisson { mean: 3.4 }.into()),
            ("poisson 60", Dist::Poisson { mean: 60.0 }.into()),
            ("geometric", Dist::Geometric { p: 0.2 }.into()),
            ("negative binomial", NegativeBinomial { r: 2.5, p: 0.3 }.into()),
            ("negative binomial 0.5", NegativeBinomial { r: 0.5, p: 0.8 }.into()),
            ("hypergeometric", Hypergeometric { population: 50, successes: 20, draws: 10 }.into()),
            ("hypergeometric 1000", Hypergeometric { population: 1000, successes: 300, draws: 50 }.into()),
            ("discrete uniform", DiscreteUniform { lo: -3, hi: 7 }.into()),
            ("beta-binomial U", BetaBinomial { n: 25, a: 0.5, b: 0.7 }.into()),
            ("beta-binomial", BetaBinomial { n: 30, a: 2.0, b: 9.0 }.into()),
            ("pareto 2.5", Pareto { scale: 1.5, shape: 2.5 }.into()),
            ("pareto 6.5", Pareto { scale: 1.0, shape: 6.5 }.into()),
            ("weibull 1.7", Weibull { scale: 2.0, shape: 1.7 }.into()),
            ("weibull 0.5", Weibull { scale: 1.0, shape: 0.5 }.into()),
            ("gumbel", Gumbel { location: 1.0, scale: 2.0 }.into()),
            ("frechet 3", Frechet { shape: 3.0, scale: 2.0 }.into()),
            ("frechet 6.5", Frechet { shape: 6.5, scale: 1.0 }.into()),
            ("gev 0.15", Gev { location: 0.5, scale: 1.5, shape: 0.15 }.into()),
            ("gev -0.4", Gev { location: 0.0, scale: 1.0, shape: -0.4 }.into()),
            ("gev 1e-7", Gev { location: 0.0, scale: 1.0, shape: 1e-7 }.into()),
            ("gev -1.5", Gev { location: 0.0, scale: 1.0, shape: -1.5 }.into()),
            ("laplace", Laplace { location: 1.0, scale: 2.0 }.into()),
            ("logistic", Logistic { location: 1.0, scale: 2.0 }.into()),
            ("inverse gamma 3.5", InverseGamma { shape: 3.5, scale: 2.0 }.into()),
            ("inverse gamma 6.5", InverseGamma { shape: 6.5, scale: 1.0 }.into()),
            ("irwin-hall 1", IrwinHall { n: 1 }.into()),
            ("irwin-hall 2", IrwinHall { n: 2 }.into()),
            ("irwin-hall 5", IrwinHall { n: 5 }.into()),
            ("irwin-hall 12", IrwinHall { n: 12 }.into()),
            ("student loc-scale", StudentT { df: 4.0, location: 1.0, scale: 3.0 }.into()),
            ("student loc-scale 6", StudentT { df: 6.0, location: -2.0, scale: 0.5 }.into()),
            ("lomax 2.5", Lomax { shape: 2.5, scale: 1.5 }.into()),
            ("lomax 6.5", Lomax { shape: 6.5, scale: 2.0 }.into()),
            ("uniform-pareto 2.5", UniformPareto { scale: 1.7, shape: 2.5 }.into()),
            ("uniform-pareto 6.5", UniformPareto { scale: 1.0, shape: 6.5 }.into()),
        ]
    }

    /// A dozen points across the bulk and into the tails.
    fn dozen(law: &AnyLaw) -> Vec<f64> {
        let mut xs: Vec<f64> = [0.002, 0.02, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9].iter().map(|&p| law.quantile(p)).collect();
        xs.extend([0.1, 0.02, 0.002].iter().map(|&q| law.upper_quantile(q)));
        xs
    }

    /// P(a < X ≤ b) independently of the law's cdf (P(X ≤ b) when a is −∞): the density
    /// integrated (split at the law's quantiles and breaks), or the probabilities added
    /// one by one.
    fn mass(law: &AnyLaw, a: f64, b: f64) -> f64 {
        let (lo, hi) = law.support();
        let whole = a == f64::NEG_INFINITY;
        let (a, b) = (a.max(lo), b.min(hi));
        if law.discrete() {
            let mut s = Sum::default();
            let mut k = if whole { lo } else { a.floor() + 1.0 };
            let mut n = 0;
            while k <= b && n < 10_000_000 {
                let p = law.density(k);
                s.add(p);
                if k > law.upper_quantile(1e-30) {
                    break;
                }
                k += 1.0;
                n += 1;
            }
            return s.value();
        }
        let mut pts = landmarks(law);
        pts.retain(|x| *x > a && *x < b);
        pts.insert(0, a);
        pts.push(b);
        integrate_pieces(|x| law.density(x), &pts)
    }

    /// How much a direct integral of the density cannot reach: a beta with b < 1 has 6e-9
    /// of its probability within 1e-16 of 1, where no double lies. (The library's own
    /// quadratures work round it; a test that integrates the density directly cannot.)
    fn sliver(name: &str) -> f64 {
        match name {
            "beta U" => 1e-8,
            // (a density like (end − x)^{−1/3}: 3e-11 in the last 1e-16)
            "gev -1.5" => 1e-10,
            _ => 0.0,
        }
    }

    #[test]
    fn every_law_has_probability_one_in_all() {
        for (name, law) in every() {
            assert!(law.valid(), "{name}");
            let total = mass(&law, f64::NEG_INFINITY, f64::INFINITY);
            assert!(near(total, 1.0, 1e-11 + sliver(name)), "{name}: {total}");
            // and through the library's own expectation
            let e = expect(&law, |_| 1.0);
            assert!(near(e, 1.0, 1e-11), "{name}: expect(1) = {e}");
        }
    }

    #[test]
    fn the_cdf_is_the_integral_of_the_density() {
        for (name, law) in every() {
            for x in dozen(&law) {
                let below = mass(&law, f64::NEG_INFINITY, x);
                let above = mass(&law, x, f64::INFINITY);
                let (c, s) = (law.cdf(x), law.survival(x));
                assert!(near(c, below, 1e-11 + sliver(name)), "{name} at {x}: cdf {c}, integral {below}");
                assert!(rel(s, above, 1e-9) || near(s, above, 1e-14 + sliver(name)), "{name} at {x}: survival {s}, integral {above}");
                assert!(near(c + s, 1.0, 1e-14), "{name} at {x}: {c} + {s}");
            }
        }
    }

    #[test]
    fn far_tails_are_right() {
        // P(X > x) (or P(X ≤ x) where the last is false) at points far out, against scipy's
        // special functions (gammainc, betainc, stdtr, fdtrc, ndtr: complemented
        // directly), tail sums of scipy's log-probabilities added in logarithms, the closed
        // forms worked in Python with log1p and expm1, or exact rational values. (scipy
        // 1.5's own `sf` is 1 − cdf for the Gumbel, GEV, Fréchet and Laplace, 3e-4 out at
        // 1e-13, so those are not used.)
        let cases: Vec<(&str, AnyLaw, f64, f64, bool)> = vec![
            ("normal", Dist::Normal { mean: 1.0, sd: 2.0 }.into(), 25.0, 1.776482112077653e-33, true),
            ("normal lower", Dist::Normal { mean: 1.0, sd: 2.0 }.into(), -45.0, 2.3306370062206495e-117, false),
            ("exponential", Dist::Exponential { rate: 0.7 }.into(), 50.0, 6.305116760146989e-16, true),
            ("gamma small shape", Dist::Gamma { shape: 0.6, rate: 2.0 }.into(), 20.0, 6.459905483477696e-19, true),
            ("gamma small shape lower", Dist::Gamma { shape: 0.6, rate: 2.0 }.into(), 1e-20, 1.6963520187076004e-12, false),
            ("gamma", Dist::Gamma { shape: 4.5, rate: 0.5 }.into(), 150.0, 8.819629954805395e-28, true),
            ("beta", Dist::Beta { a: 3.0, b: 7.0 }.into(), 0.999, 3.5937028000000226e-20, true),
            ("beta lower", Dist::Beta { a: 3.0, b: 7.0 }.into(), 1e-05, 8.399622007559917e-14, false),
            ("beta U", Dist::Beta { a: 0.5, b: 0.5 }.into(), 0.99999999999999, 6.36365303472142e-08, true),
            ("chi-square", Dist::ChiSquare { df: 3.0 }.into(), 150.0, 2.6349139284880416e-32, true),
            ("student 2.5", Dist::StudentT { df: 2.5 }.into(), 100000.0, 2.2747519231756245e-13, true),
            ("student 30", Dist::StudentT { df: 30.0 }.into(), 15.0, 8.766648278742426e-16, true),
            ("F", Dist::F { d1: 4.0, d2: 12.0 }.into(), 500.0, 3.1346695863619194e-13, true),
            ("cauchy", Dist::Cauchy { centre: 0.5, scale: 2.0 }.into(), 10000000000.0, 6.366197723994124e-11, true),
            ("cauchy lower", Dist::Cauchy { centre: 0.5, scale: 2.0 }.into(), -1000000000000.0, 6.366197723672631e-13, false),
            ("log-normal", Dist::LogNormal { mu: 0.2, sigma: 0.6 }.into(), 270.42640742615254, 1.1285884059538324e-19, true),
            ("binomial", Dist::Binomial { n: 12, p: 0.35 }.into(), 10.0, 7.868756325903315e-05, true),
            ("binomial 400", Dist::Binomial { n: 400, p: 0.02 }.into(), 60.0, 2.314575978646036e-34, true),
            ("binomial lower", Dist::Binomial { n: 100, p: 0.9 }.into(), 50.0, 5.83203878573432e-24, false),
            ("poisson", Dist::Poisson { mean: 3.4 }.into(), 40.0, 6.701772992824659e-30, true),
            ("poisson 60", Dist::Poisson { mean: 60.0 }.into(), 150.0, 5.298776822681326e-23, true),
            ("geometric", Dist::Geometric { p: 0.2 }.into(), 150.0, 2.9073548971824516e-15, true),
            ("geometric lower", Dist::Geometric { p: 1e-10 }.into(), 1.0, 1e-10, false),
            ("negative binomial", NegativeBinomial { r: 2.5, p: 0.3 }.into(), 100.0, 2.994009228137559e-14, true),
            ("negative binomial small r", NegativeBinomial { r: 0.5, p: 0.8 }.into(), 60.0, 1.8547425909192554e-44, true),
            ("hypergeometric", Hypergeometric { population: 50, successes: 20, draws: 10 }.into(), 9.0, 1.7985883651357505e-05, true),
            ("hypergeometric large", Hypergeometric { population: 1000, successes: 300, draws: 50 }.into(), 40.0, 7.529702347347522e-15, true),
            ("hypergeometric lower", Hypergeometric { population: 1000, successes: 300, draws: 50 }.into(), 1.0, 2.501983212999926e-07, false),
            ("beta-binomial", BetaBinomial { n: 25, a: 0.5, b: 0.7 }.into(), 24.0, 0.05389555422846033, true),
            ("beta-binomial 2", BetaBinomial { n: 30, a: 2.0, b: 9.0 }.into(), 25.0, 2.311184649145294e-05, true),
            ("pareto", Pareto { scale: 1.5, shape: 2.5 }.into(), 1000000.0, 2.755675960631076e-15, true),
            ("weibull", Weibull { scale: 2.0, shape: 1.7 }.into(), 30.0, 4.315090594702892e-44, true),
            ("weibull small shape", Weibull { scale: 1.0, shape: 0.5 }.into(), 800.0, 5.203518136127939e-13, true),
            ("weibull lower", Weibull { scale: 2.0, shape: 1.7 }.into(), 1e-06, 1.9419990242704786e-11, false),
            ("gumbel", Gumbel { location: 1.0, scale: 2.0 }.into(), 60.0, 1.5428112031917688e-13, true),
            ("gumbel lower", Gumbel { location: 1.0, scale: 2.0 }.into(), -5.0, 1.8921786948382924e-09, false),
            ("frechet", Frechet { shape: 3.0, scale: 2.0 }.into(), 10000.0, 7.999999999968e-12, true),
            ("gev positive", Gev { location: 0.5, scale: 1.5, shape: 0.3 }.into(), 10000.0, 9.906389188128119e-12, true),
            ("gev negative", Gev { location: 0.0, scale: 1.0, shape: -0.4 }.into(), 2.4999, 1.011928851251293e-11, true),
            ("gev zero", Gev { location: 0.0, scale: 1.0, shape: 0.0 }.into(), 30.0, 9.357622968839737e-14, true),
            ("laplace", Laplace { location: 1.0, scale: 2.0 }.into(), 60.0, 7.714056015959439e-14, true),
            ("logistic", Logistic { location: 1.0, scale: 2.0 }.into(), 60.0, 1.5428112031916497e-13, true),
            ("inverse gamma", InverseGamma { shape: 3.5, scale: 2.0 }.into(), 10000.0, 9.725079839464375e-15, true),
            ("inverse gamma lower", InverseGamma { shape: 3.5, scale: 2.0 }.into(), 0.02, 1.147781224014262e-39, false),
            ("irwin-hall 5", IrwinHall { n: 5 }.into(), 4.9, 8.333333333333334e-08, true),
            ("irwin-hall 12", IrwinHall { n: 12 }.into(), 10.0, 8.526067553845331e-06, true),
            ("irwin-hall 30 lower", IrwinHall { n: 30 }.into(), 0.5, 3.511074584737332e-42, false),
            ("student loc-scale", StudentT { df: 4.0, location: 1.0, scale: 3.0 }.into(), 601.0, 1.874687541010709e-09, true),
            ("lomax", Lomax { shape: 2.5, scale: 1.5 }.into(), 1000000.0, 2.755665626873353e-15, true),
            ("uniform-pareto", UniformPareto { scale: 1.7, shape: 2.5 }.into(), 100000.0, 3.4045072165814397e-13, true),
        ];
        let mut worst = 0.0f64;
        for (name, law, x, want, upper) in cases {
            let got = if upper { law.survival(x) } else { law.cdf(x) };
            let e = (got - want).abs() / want;
            worst = worst.max(e);
            assert!(e < 1e-11, "{name} at {x}: {got:e} for {want:e} (relative error {e:e})");
        }
        eprintln!("far tails: worst relative error {worst:e}");
    }

    #[test]
    fn quantiles_undo_the_cdf_in_both_tails() {
        for (name, law) in every() {
            for x in dozen(&law) {
                if law.discrete() {
                    assert_eq!(law.quantile(law.cdf(x)), x, "{name} at {x}");
                    assert_eq!(law.upper_quantile(law.survival(x)), x, "{name} at {x}: upper");
                } else {
                    let y = law.quantile(law.cdf(x));
                    assert!(near(y, x, 1e-9), "{name} at {x}: quantile(cdf) = {y}");
                    let z = law.upper_quantile(law.survival(x));
                    assert!(near(z, x, 1e-9), "{name} at {x}: upper_quantile(survival) = {z}");
                }
            }
            // far out, where quantile(1 − q) would have nothing left
            if !law.discrete() && law.support().1 == f64::INFINITY {
                for q in [1e-12, 1e-30] {
                    let x = law.upper_quantile(q);
                    if x < law.support().1 {
                        let s = law.survival(x);
                        assert!(rel(s, q, 1e-8), "{name}: survival(upper_quantile({q:e})) = {s:e}");
                    }
                }
            }
            let (lo, hi) = law.support();
            assert_eq!((law.quantile(0.0), law.quantile(1.0)), (lo, hi), "{name}");
            assert_eq!((law.upper_quantile(1.0), law.upper_quantile(0.0)), (lo, hi), "{name}");
        }
    }

    /// The mean and central moments by quadrature, where the law says they exist.
    #[test]
    fn moments_are_the_integrals() {
        for (name, law) in every() {
            let Some(m) = law.mean() else { continue };
            let qm = moment_by_quadrature(&law, 1, 0.0);
            assert!(near(m, qm, 1e-10), "{name}: mean {m}, quadrature {qm}");
            let Some(v) = law.variance() else { continue };
            let qv = moment_by_quadrature(&law, 2, m);
            assert!(rel(v, qv, 1e-9), "{name}: variance {v}, quadrature {qv}");
            if let Some(s) = law.skewness() {
                let qs = moment_by_quadrature(&law, 3, m) / qv.powf(1.5);
                assert!(near(s, qs, 1e-8), "{name}: skewness {s}, quadrature {qs}");
                assert!(near(law.cumulant(3).unwrap(), qs * qv.powf(1.5), 1e-8 * qv.powf(1.5)), "{name}: third cumulant");
            }
            if let Some(k) = law.excess_kurtosis() {
                let qk = moment_by_quadrature(&law, 4, m) / (qv * qv) - 3.0;
                assert!(near(k, qk, 1e-8), "{name}: excess kurtosis {k}, quadrature {qk}");
                assert!(near(law.cumulant(4).unwrap(), qk * qv * qv, 1e-8 * qv * qv), "{name}: fourth cumulant");
            }
            assert!(near(law.cumulant(1).unwrap(), qm, 1e-10) && rel(law.cumulant(2).unwrap(), qv, 1e-9), "{name}: cumulants");
            assert!(law.cumulant(0).is_none() && law.cumulant(5).is_none(), "{name}");
        }
    }

    #[test]
    fn what_does_not_exist_says_so() {
        let none_mean: Vec<AnyLaw> = vec![
            Dist::Cauchy { centre: 0.0, scale: 1.0 }.into(),
            Pareto { scale: 1.0, shape: 1.0 }.into(),
            Frechet { shape: 0.8, scale: 1.0 }.into(),
            Gev { location: 0.0, scale: 1.0, shape: 1.0 }.into(),
            InverseGamma { shape: 1.0, scale: 1.0 }.into(),
            StudentT { df: 1.0, location: 0.0, scale: 1.0 }.into(),
            Lomax { shape: 0.9, scale: 1.0 }.into(),
            UniformPareto { scale: 1.0, shape: 1.0 }.into(),
        ];
        for law in none_mean {
            assert!(law.mean().is_none() && law.variance().is_none() && law.skewness().is_none(), "{law:?}");
        }
        assert!(Pareto { scale: 1.0, shape: 2.0 }.variance().is_none() && Pareto { scale: 1.0, shape: 2.01 }.variance().is_some());
        assert!(Gev { location: 0.0, scale: 1.0, shape: 0.5 }.variance().is_none() && Gev { location: 0.0, scale: 1.0, shape: 0.49 }.variance().is_some());
        assert!(
            Gev { location: 0.0, scale: 1.0, shape: 0.25 }.excess_kurtosis().is_none()
                && Gev { location: 0.0, scale: 1.0, shape: 0.24 }.excess_kurtosis().is_some()
        );
        assert!(Frechet { shape: 3.0, scale: 1.0 }.skewness().is_none() && Frechet { shape: 3.01, scale: 1.0 }.skewness().is_some());
        assert!(InverseGamma { shape: 4.0, scale: 1.0 }.excess_kurtosis().is_none());
        assert!(Law::excess_kurtosis(&Dist::StudentT { df: 4.0 }).is_none() && Law::skewness(&Dist::StudentT { df: 3.5 }).is_some());
        // mgfs that do not exist away from 0
        for law in [AnyLaw::from(Dist::Cauchy { centre: 0.0, scale: 1.0 }), Dist::StudentT { df: 9.0 }.into(), Dist::F { d1: 3.0, d2: 9.0 }.into()] {
            assert_eq!((law.mgf(0.0), law.mgf(1e-9), law.mgf(-1e-9)), (Some(1.0), None, None), "{law:?}");
        }
        for law in [
            AnyLaw::from(Dist::LogNormal { mu: 0.0, sigma: 1.0 }),
            Pareto { scale: 1.0, shape: 3.0 }.into(),
            Frechet { shape: 3.0, scale: 1.0 }.into(),
            InverseGamma { shape: 3.0, scale: 1.0 }.into(),
            Weibull { scale: 1.0, shape: 0.7 }.into(),
            Gev { location: 0.0, scale: 1.0, shape: 0.2 }.into(),
        ] {
            assert!(law.mgf(1e-9).is_none() && law.mgf(-0.5).is_some(), "{law:?}");
        }
        assert!(Law::mgf(&Dist::Exponential { rate: 2.0 }, 2.0).is_none() && Law::mgf(&Dist::Exponential { rate: 2.0 }, 1.999).is_some());
        assert!(Laplace { location: 0.0, scale: 0.5 }.mgf(2.0).is_none() && Laplace { location: 0.0, scale: 0.5 }.mgf(-1.99).is_some());
        assert!(Gumbel { location: 0.0, scale: 0.5 }.mgf(2.0).is_none() && Gumbel { location: 0.0, scale: 0.5 }.mgf(-50.0).is_some());
        assert!(Gev { location: 0.0, scale: 1.0, shape: -1.5 }.mgf(-0.1).is_none() && Gev { location: 0.0, scale: 1.0, shape: -1.5 }.mgf(3.0).is_some());
        // no single mode
        assert!(Law::mode(&Dist::Uniform { lo: 0.0, hi: 1.0 }).is_none() && Law::mode(&Dist::Beta { a: 0.5, b: 0.7 }).is_none());
        assert!(DiscreteUniform { lo: 0, hi: 3 }.mode().is_none() && UniformPareto { scale: 1.0, shape: 2.0 }.mode().is_none());
    }

    #[test]
    fn entropy_is_the_integral() {
        for (name, law) in every() {
            let Some(h) = law.entropy() else { continue };
            // (for a count without a closed form the law sums with its own logarithms; this
            // sums p ln p from the probabilities)
            let q = if law.discrete() { -expect(&law, |k| law.density(k).ln()) } else { entropy_by_quadrature(&law) };
            assert!(near(h, q, 1e-9 + 3.0 * sliver(name)), "{name}: entropy {h}, quadrature {q}");
        }
        // against values summed or integrated elsewhere (scipy's probabilities; the
        // Irwin–Hall's exact piecewise polynomial at Gauss–Legendre nodes)
        let known: Vec<(AnyLaw, f64)> = vec![
            (Dist::Binomial { n: 12, p: 0.35 }.into(), 1.9166696370926384),
            (Dist::Binomial { n: 400, p: 0.02 }.into(), 2.4379863350023845),
            (Dist::Poisson { mean: 3.4 }.into(), 1.9995315141091008),
            (Dist::Poisson { mean: 60.0 }.into(), 3.464710097858271),
            (NegativeBinomial { r: 2.5, p: 0.3 }.into(), 2.741115364084302),
            (NegativeBinomial { r: 0.5, p: 0.8 }.into(), 0.3911386217166196),
            (Hypergeometric { population: 50, successes: 20, draws: 10 }.into(), 1.7538238792584526),
            (Hypergeometric { population: 1000, successes: 300, draws: 50 }.into(), 2.5683099159517964),
            (BetaBinomial { n: 25, a: 0.5, b: 0.7 }.into(), 3.1360174244493644),
            (BetaBinomial { n: 30, a: 2.0, b: 9.0 }.into(), 2.6637915626681568),
            (IrwinHall { n: 2 }.into(), 0.5),
            (IrwinHall { n: 5 }.into(), 0.9795579390171241),
            (IrwinHall { n: 12 }.into(), 1.4187061074463425),
        ];
        for (law, want) in known {
            let h = law.entropy().unwrap();
            assert!(near(h, want, 1e-12), "{law:?}: {h} for {want}");
        }
    }

    /// The first four derivatives at 0 of a function, by central differences with one
    /// Richardson step.
    fn derivatives(f: impl Fn(f64) -> f64, h: f64) -> [f64; 4] {
        let d = |h: f64| {
            let (m2, m1, z, p1, p2) = (f(-2.0 * h), f(-h), f(0.0), f(h), f(2.0 * h));
            [
                (p1 - m1) / (2.0 * h),
                (p1 - 2.0 * z + m1) / (h * h),
                (p2 - 2.0 * p1 + 2.0 * m1 - m2) / (2.0 * h * h * h),
                (p2 - 4.0 * p1 + 6.0 * z - 4.0 * m1 + m2) / (h * h * h * h),
            ]
        };
        let (a, b) = (d(h), d(0.5 * h));
        [(4.0 * b[0] - a[0]) / 3.0, (4.0 * b[1] - a[1]) / 3.0, (4.0 * b[2] - a[2]) / 3.0, (4.0 * b[3] - a[3]) / 3.0]
    }

    #[test]
    fn the_derivatives_of_the_mgf_at_0_are_the_moments() {
        let mut checked = 0;
        for (name, law) in every() {
            let (Some(m), Some(v)) = (law.mean(), law.variance()) else { continue };
            let sd = v.sqrt();
            let h = 0.01 / sd;
            if law.cgf(2.0 * h).is_none() || law.cgf(-2.0 * h).is_none() {
                continue;
            }
            checked += 1;
            // the mgf itself: M′(0) = E[X] (a step on the scale of |μ| + σ, as its higher
            // derivatives grow with the mean)
            let dm = derivatives(|t| law.mgf(t).unwrap(), 0.02 / (sd + m.abs()));
            assert!(near(dm[0], m, 1e-7 * (1.0 + sd / (1.0 + m.abs()))), "{name}: M'(0) = {}, mean {m}", dm[0]);
            // the mgf of X − μ, e^{−μt} M(t): its derivatives are the central moments
            let dc = derivatives(|t| (law.cgf(t).unwrap() - m * t).exp(), h);
            for j in 2..=4 {
                let q = moment_by_quadrature(&law, j as u32, m);
                let tol = [0.0, 0.0, 1e-7, 1e-6, 1e-5][j];
                assert!((dc[j - 1] - q).abs() <= tol * sd.powi(j as i32) * 10.0, "{name}: derivative {j} {} for the moment {q}", dc[j - 1]);
            }
            // and those of the cgf are the cumulants
            let dk = derivatives(|t| law.cgf(t).unwrap(), h);
            for j in 1..=4 {
                if let Some(kj) = law.cumulant(j) {
                    let tol = [0.0, 1e-7, 1e-7, 1e-6, 1e-5][j as usize];
                    assert!(
                        (dk[j as usize - 1] - kj).abs() <= tol * sd.powi(j as i32) * 10.0 + 1e-7 * if j == 1 { m.abs() } else { 0.0 },
                        "{name}: cgf derivative {j} {} for the cumulant {kj}",
                        dk[j as usize - 1]
                    );
                }
            }
        }
        assert!(checked >= 30, "only {checked} laws had an mgf near 0");
    }

    #[test]
    fn draws_follow_the_cdf() {
        // the Kolmogorov–Smirnov distance between 20 000 draws and the cdf, for a fixed
        // seed; for a law with a density it exceeds 1.95/√n once in a thousand samples (for
        // a count, the distance taken at both sides of each jump is smaller still)
        let n = 20_000;
        let band = 1.95 / (n as f64).sqrt();
        let mut worst = 0.0f64;
        for (i, (name, law)) in every().into_iter().enumerate() {
            let mut rng = Rng::new(1000 + i as u64);
            let mut x: Vec<f64> = (0..n).map(|_| law.sample(&mut rng)).collect();
            assert!(x.iter().all(|v| !v.is_nan()), "{name}: a NaN draw");
            let (lo, hi) = law.support();
            assert!(x.iter().all(|v| *v >= lo && *v <= hi), "{name}: a draw outside the support");
            x.sort_by(f64::total_cmp);
            let mut d = 0.0f64;
            let mut j = 0;
            while j < n {
                let mut k = j;
                while k + 1 < n && x[k + 1] == x[j] {
                    k += 1;
                }
                let v = x[j];
                let f = law.cdf(v);
                let below = if law.discrete() { f - law.density(v) } else { f };
                d = d.max((((k + 1) as f64 / n as f64) - f).abs()).max(((j as f64 / n as f64) - below).abs());
                j = k + 1;
            }
            worst = worst.max(d * (n as f64).sqrt());
            assert!(d < band, "{name}: distance {d} beyond {band}");
        }
        eprintln!("draws: largest distance times √n = {worst:.3} (band 1.95)");
    }

    #[test]
    fn the_mode_is_where_the_density_peaks() {
        for (name, law) in every() {
            let Some(m) = law.mode() else { continue };
            let top = law.ln_density(m);
            let grid: Vec<f64> = (1..200).map(|i| law.quantile(i as f64 / 200.0)).collect();
            for x in grid {
                assert!(law.ln_density(x) <= top + 1e-12, "{name}: density at {x} above that at the mode {m}");
            }
            if law.discrete() {
                let (lo, hi) = law.support();
                if m + 1.0 <= hi {
                    // (where two tie, the larger)
                    assert!(law.density(m + 1.0) < law.density(m) * (1.0 - 1e-13), "{name}: the mode {m} is not the larger of a tie");
                }
                if m - 1.0 >= lo {
                    assert!(law.density(m - 1.0) <= law.density(m), "{name}");
                }
            } else if top.is_finite() {
                let dx = 1e-4 * law.sd().unwrap_or(1.0).min(law.quantile(0.75) - law.quantile(0.25));
                for x in [m - dx, m + dx] {
                    assert!(law.ln_density(x) <= top + 1e-12, "{name}: density at {x} above that at the mode {m}");
                }
            }
        }
        // ties
        assert_eq!(Law::mode(&Dist::Poisson { mean: 3.0 }), Some(3.0));
        assert_eq!(Law::mode(&Dist::Binomial { n: 9, p: 0.5 }), Some(5.0));
        assert_eq!(NegativeBinomial { r: 3.0, p: 0.5 }.mode(), Some(2.0));
        assert_eq!(Law::mode(&Dist::Bernoulli { p: 0.5 }), Some(1.0));
        // a density infinite at an end
        assert_eq!(Law::mode(&Dist::Gamma { shape: 0.5, rate: 1.0 }), Some(0.0));
        assert_eq!(Gev { location: 0.0, scale: 1.0, shape: -1.5 }.mode(), Some(1.0 / 1.5));
    }

    /// Laws whose tails are light enough for the characteristic function by direct
    /// quadrature over its quantiles' range.
    fn light(name: &str) -> bool {
        !["cauchy", "student 2.5", "student 5.5", "F", "pareto 2.5", "frechet 3", "inverse gamma 3.5", "student loc-scale", "lomax 2.5", "uniform-pareto 2.5"]
            .contains(&name)
    }

    #[test]
    fn the_characteristic_function_is_the_integral() {
        for (name, law) in every() {
            let s = law.sd().unwrap_or_else(|| law.quantile(0.75) - law.quantile(0.25));
            assert_eq!(law.cf(0.0), (1.0, 0.0), "{name}");
            for &u in &[0.3, 1.0, 2.5] {
                let t = u / s;
                let (re, im) = law.cf(t);
                let (re2, im2) = law.cf(-t);
                assert!(near(re, re2, 1e-12) && near(im, -im2, 1e-12), "{name}: cf(−t) is not the conjugate");
                assert!(re * re + im * im <= 1.0 + 1e-10, "{name}: |cf({t})| > 1");
                if light(name) {
                    let (qre, qim) = cf_by_quadrature(&law, t);
                    assert!((re - qre).abs() < 1e-9 && (im - qim).abs() < 1e-9, "{name} at {t}: cf ({re}, {im}), quadrature ({qre}, {qim})");
                }
            }
            // near 0, the slope is i times the mean and the curvature minus E[X²] (where
            // the fourth moment is finite, so that the differences converge as h²)
            if let (Some(m), Some(v), Some(_)) = (law.mean(), law.variance(), law.excess_kurtosis()) {
                let h = 1e-3 / s;
                let (_, ip) = law.cf(h);
                let (rp, _) = law.cf(h);
                assert!(near(ip / h, m, 1e-5 * (1.0 + s)), "{name}: Im cf′(0) = {}, mean {m}", ip / h);
                assert!(
                    near(2.0 * (1.0 - rp) / (h * h), v + m * m, 1e-4 * (1.0 + v + m * m)),
                    "{name}: Re cf″(0) = {}, E[X²] = {}",
                    -2.0 * (1.0 - rp) / (h * h),
                    v + m * m
                );
            }
        }
        // heavy tails, against closed forms: Student's t with 1, 3 and 5 degrees of
        // freedom, and the inverse gamma of shape ½ (the Lévy law)
        for &t in &[0.4f64, 1.3] {
            assert!(near(Law::cf(&Dist::StudentT { df: 1.0 }, t).0, (-t).exp(), 1e-12));
            assert!(near(Law::cf(&Dist::StudentT { df: 3.0 }, t).0, [0.846686862268961, 0.3421525618424405][(t > 1.0) as usize], 1e-12));
            assert!(near(Law::cf(&Dist::StudentT { df: 5.0 }, t).0, [0.8835453294128766, 0.3674120411914809][(t > 1.0) as usize], 1e-12));
            let b = 0.7;
            let r = (2.0 * b * t).sqrt();
            let (re, im) = InverseGamma { shape: 0.5, scale: b }.cf(t);
            let want = Cx::polar((-r).exp(), r);
            assert!(near(re, want.re, 1e-11) && near(im, want.im, 1e-11), "Lévy at {t}: ({re}, {im}) for {want:?}");
        }
    }

    #[test]
    fn the_hazard_has_its_known_forms() {
        let e = Dist::Exponential { rate: 0.7 };
        let w = Weibull { scale: 2.0, shape: 1.7 };
        let g = Dist::Geometric { p: 0.2 };
        let nb = NegativeBinomial { r: 1.0, p: 0.2 };
        for &x in &[0.3, 2.0, 9.0, 40.0] {
            assert!(near(Law::hazard(&e, x), 0.7, 1e-12));
            assert!(near(w.hazard(x), 1.7 / 2.0 * (x / 2.0).powf(0.7), 1e-12), "{x}");
        }
        for k in 1..60 {
            assert!(near(Law::hazard(&g, k as f64), 0.2, 1e-12) && near(nb.hazard(k as f64 - 1.0), 0.2, 1e-12), "{k}");
        }
        // far out, where the density and survival are both tiny
        assert!(rel(Law::hazard(&Dist::Normal { mean: 0.0, sd: 1.0 }, 30.0), 30.0 * (1.0 + 1.0 / 900.0 - 2.0 / 810_000.0), 1e-6));
    }

    // ----- relations between distributions -----------------------------------------------

    #[test]
    fn a_sum_of_geometric_counts_is_negative_binomial() {
        // r tries-until-success counts (1, 2, …) add up to r plus a negative binomial count
        // of failures; the convolution is added up term by term
        let (r, p) = (3usize, 0.3);
        let g = Dist::Geometric { p };
        let top = 400;
        let mut conv = vec![0.0; top + 1];
        conv[0] = 1.0;
        for _ in 0..r {
            let mut next = vec![0.0; top + 1];
            for (s, &c) in conv.iter().enumerate() {
                if c == 0.0 {
                    continue;
                }
                for k in 1..=top - s {
                    next[s + k] += c * Law::density(&g, k as f64);
                }
            }
            conv = next;
        }
        let nb = NegativeBinomial { r: r as f64, p };
        for k in 0..120 {
            assert!(rel(conv[r + k], nb.density(k as f64), 1e-12), "{k}: {} for {}", conv[r + k], nb.density(k as f64));
        }
    }

    #[test]
    fn a_poisson_with_a_gamma_mean_is_negative_binomial() {
        let (r, p) = (2.5, 0.3);
        let mix = Dist::Gamma { shape: r, rate: p / (1.0 - p) };
        let nb = NegativeBinomial { r, p };
        for k in 0..40 {
            let q = expect(&mix, |l| Law::density(&Dist::Poisson { mean: l }, k as f64));
            assert!(rel(q, nb.density(k as f64), 1e-11), "{k}: {q} for {}", nb.density(k as f64));
        }
    }

    #[test]
    fn a_binomial_with_a_beta_chance_is_beta_binomial() {
        for (n, a, b) in [(25u32, 0.5, 0.7), (30, 2.0, 9.0)] {
            let mix = Dist::Beta { a, b };
            let bb = BetaBinomial { n, a, b };
            for k in 0..=n {
                let q = expect(&mix, |t| Law::density(&Dist::Binomial { n, p: t }, k as f64));
                assert!(rel(q, bb.density(k as f64), 1e-9), "{n} {a} {b} at {k}: {q} for {}", bb.density(k as f64));
            }
        }
    }

    #[test]
    fn the_hypergeometric_tends_to_the_binomial() {
        let b = Dist::Binomial { n: 20, p: 0.3 };
        let mut last = 1.0;
        for big in [100u32, 1000, 10_000, 100_000] {
            let h = Hypergeometric { population: big, successes: (0.3 * big as f64) as u32, draws: 20 };
            let (gap, _) = largest_cdf_gap(&h, &b);
            eprintln!("hypergeometric (N = {big}, K = 0.3N, n = 20) against binomial (20, 0.3): largest cdf gap {gap:.3e}");
            // (the gap falls as n/N)
            let scaled = gap * big as f64;
            assert!(gap < last && scaled > 1.0 && scaled < 6.0, "{big}: {gap}");
            last = gap;
        }
    }

    #[test]
    fn the_binomial_tends_to_the_poisson_and_the_normal() {
        // against the Poisson of the same mean λ = 2: below Le Cam's bound np² = λ²/n
        let mut last = 1.0;
        for n in [20u32, 200, 2000] {
            let (gap, _) = largest_cdf_gap(&Dist::Binomial { n, p: 2.0 / n as f64 }, &Dist::Poisson { mean: 2.0 });
            eprintln!("binomial ({n}, 2/n) against Poisson (2): largest cdf gap {gap:.4}");
            assert!(gap < 4.0 / n as f64 && gap < last);
            last = gap;
        }
        // against the normal of the same mean and variance (no continuity correction):
        // below the Berry–Esseen bound 0.4748 (p² + q²)/√(npq)
        let mut last = 1.0;
        for n in [10u32, 100, 1000, 10_000] {
            let (p, q) = (0.3, 0.7);
            let nf = n as f64;
            let normal = Dist::Normal { mean: nf * p, sd: (nf * p * q).sqrt() };
            let (gap, _) = largest_cdf_gap(&Dist::Binomial { n, p }, &normal);
            eprintln!("binomial ({n}, 0.3) against its normal: largest cdf gap {gap:.4}");
            assert!(gap < 0.4748 * (p * p + q * q) / (nf * p * q).sqrt() && gap < last);
            last = gap;
        }
    }

    #[test]
    fn the_gamma_of_half_whole_shape_and_rate_half_is_the_chi_square() {
        for k in 1..=7 {
            let df = k as f64;
            let (g, c) = (Dist::Gamma { shape: 0.5 * df, rate: 0.5 }, Dist::ChiSquare { df });
            for &x in &[0.01, 0.3, 1.0, 2.7, 8.0, 30.0, 120.0] {
                assert!(rel(Law::density(&g, x), Law::density(&c, x), 1e-13));
                assert!(rel(Law::cdf(&g, x), Law::cdf(&c, x), 1e-13) && rel(Law::survival(&g, x), Law::survival(&c, x), 1e-13));
            }
        }
    }

    #[test]
    fn a_gamma_survival_is_a_poisson_cdf() {
        // P(Gamma(k, λ) > t) = P(Poisson(λt) < k): the waiting time for the k-th event
        // exceeds t when fewer than k events come by t
        let lam = 1.7;
        for k in 1..=9 {
            let g = Dist::Gamma { shape: k as f64, rate: lam };
            for &t in &[0.05, 0.6, 2.0, 5.5, 20.0] {
                let pois = Dist::Poisson { mean: lam * t };
                let (a, b) = (Law::survival(&g, t), Law::cdf(&pois, k as f64 - 1.0));
                assert!(rel(a, b, 1e-12), "k {k}, t {t}: {a} for {b}");
            }
        }
    }

    #[test]
    fn a_beta_cdf_is_a_binomial_survival() {
        // P(Beta(k, n − k + 1) ≤ p) = P(Binomial(n, p) ≥ k): the k-th smallest of n uniform
        // numbers is below p when at least k of them are
        let n = 15;
        for k in 1..=n {
            let b = Dist::Beta { a: k as f64, b: (n - k + 1) as f64 };
            for &p in &[0.01, 0.1, 0.5, 0.83, 0.995] {
                let bin = Dist::Binomial { n, p };
                let (x, y) = (Law::cdf(&b, p), Law::survival(&bin, k as f64 - 1.0));
                assert!(rel(x, y, 1e-12), "k {k}, p {p}: {x} for {y}");
            }
        }
    }

    #[test]
    fn a_squared_student_t_is_an_f() {
        for df in [3.0, 7.5, 30.0] {
            let (t, f) = (Dist::StudentT { df }, Dist::F { d1: 1.0, d2: df });
            for &x in &[0.01f64, 0.4, 1.0, 3.0, 12.0, 200.0] {
                let r = x.sqrt();
                // P(T² ≤ x) = 1 − 2 P(T > √x); the density f_T(√x)/√x
                assert!(rel(Law::survival(&f, x), 2.0 * Law::survival(&t, r), 1e-12), "{df} at {x}");
                assert!(rel(Law::cdf(&f, x), Law::cdf(&t, r) - Law::cdf(&t, -r), 1e-12), "{df} at {x}");
                assert!(rel(Law::density(&f, x), Law::density(&t, r) / r, 1e-12), "{df} at {x}");
            }
        }
    }

    #[test]
    fn a_student_t_with_one_degree_of_freedom_is_the_cauchy() {
        let (t, c) = (Dist::StudentT { df: 1.0 }, Dist::Cauchy { centre: 0.0, scale: 1.0 });
        for &x in &[-1e6, -30.0, -1.0, 0.0, 0.5, 4.0, 1e4] {
            assert!(rel(Law::density(&t, x), Law::density(&c, x), 1e-13), "{x}");
            assert!(rel(Law::cdf(&t, x), Law::cdf(&c, x), 1e-12) && rel(Law::survival(&t, x), Law::survival(&c, x), 1e-12), "{x}");
        }
        for &p in &[1e-9, 0.1, 0.5, 0.75, 0.999] {
            assert!(near(Law::quantile(&t, p), Law::quantile(&c, p), 1e-9), "{p}");
        }
        for &u in &[0.2, 1.0, 3.0] {
            assert!(near(Law::cf(&t, u).0, Law::cf(&c, u).0, 1e-12));
        }
        assert_eq!((Law::mean(&t), Law::variance(&t)), (None, None));
    }

    #[test]
    fn the_kth_smallest_of_n_uniform_numbers_is_beta() {
        let u = Dist::Uniform { lo: 0.0, hi: 1.0 };
        let n = 7;
        for k in 1..=n {
            let o = OrderStat::new(&u, k, n);
            let b = Dist::Beta { a: k as f64, b: (n - k + 1) as f64 };
            for &x in &[1e-6, 0.05, 0.3, 0.5, 0.77, 0.99, 1.0 - 1e-9] {
                assert!(rel(o.density(x), Law::density(&b, x), 1e-12), "{k} at {x}");
                assert!(rel(o.cdf(x), Law::cdf(&b, x), 1e-12) && rel(o.survival(x), Law::survival(&b, x), 1e-11), "{k} at {x}");
            }
            for &p in &[0.01, 0.5, 0.9] {
                assert!(near(o.quantile(p), Law::quantile(&b, p), 1e-12), "{k} at {p}");
            }
            // and the k-th of seven sorted draws follows it
            let mut rng = Rng::new(40 + k as u64);
            let mut draws: Vec<f64> = (0..20_000)
                .map(|_| {
                    let mut x: Vec<f64> = (0..n).map(|_| unit(&mut rng)).collect();
                    x.sort_by(f64::total_cmp);
                    x[k as usize - 1]
                })
                .collect();
            draws.sort_by(f64::total_cmp);
            let d = draws
                .iter()
                .enumerate()
                .map(|(i, &x)| ((i + 1) as f64 / 20_000.0 - Law::cdf(&b, x)).abs().max((i as f64 / 20_000.0 - Law::cdf(&b, x)).abs()))
                .fold(0.0, f64::max);
            assert!(d < 1.95 / 20_000f64.sqrt(), "{k}: {d}");
        }
    }

    #[test]
    fn normalised_gammas_are_dirichlet_and_a_share_is_beta() {
        let alpha = [1.5, 2.0, 0.7];
        let dir = Dirichlet::new(&alpha);
        // the density integrates to 1 over the simplex, and integrating out the other
        // shares leaves the beta (αᵢ, α₀ − αᵢ)
        let inner = |x1: f64| integrate(|x2| dir.ln_density(&[x1, x2, 1.0 - x1 - x2]).exp(), 0.0, 1.0 - x1);
        let total = integrate(inner, 0.0, 1.0);
        assert!(near(total, 1.0, 1e-10), "{total}");
        let m = dir.marginal(0);
        for &x1 in &[0.01, 0.2, 0.5, 0.9] {
            assert!(rel(inner(x1), m.pdf(x1), 1e-10), "{x1}: {} for {}", inner(x1), m.pdf(x1));
        }
        // gammas drawn here, divided by their sum: their mean and covariance are the
        // Dirichlet's, and their first share follows the beta
        let mut rng = Rng::new(5);
        let n = 40_000;
        let draws: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let g: Vec<f64> = alpha.iter().map(|&a| Dist::Gamma { shape: a, rate: 1.0 }.sample(&mut rng)).collect();
                let s: f64 = g.iter().sum();
                g.iter().map(|v| v / s).collect()
            })
            .collect();
        let (mean, cov) = (dir.mean(), dir.covariance());
        for i in 0..3 {
            let mi = draws.iter().map(|d| d[i]).sum::<f64>() / n as f64;
            let se = (cov[i * 3 + i] / n as f64).sqrt();
            assert!((mi - mean[i]).abs() < 5.0 * se, "share {i}: {mi} for {}", mean[i]);
            for j in 0..3 {
                let mj = mean[j];
                let c = draws.iter().map(|d| (d[i] - mean[i]) * (d[j] - mj)).sum::<f64>() / n as f64;
                assert!((c - cov[i * 3 + j]).abs() < 0.05 * cov[i * 3 + i].abs().max(cov[j * 3 + j].abs()), "cov {i} {j}: {c} for {}", cov[i * 3 + j]);
            }
        }
        let mut first: Vec<f64> = draws.iter().map(|d| d[0]).collect();
        first.sort_by(f64::total_cmp);
        let d = first
            .iter()
            .enumerate()
            .map(|(i, &x)| ((i + 1) as f64 / n as f64 - m.cdf(x)).abs().max((i as f64 / n as f64 - m.cdf(x)).abs()))
            .fold(0.0, f64::max);
        assert!(d < 1.95 / (n as f64).sqrt(), "{d}");
        // and the library's own draws, even of tiny shapes, are shares adding up to 1
        let tiny = Dirichlet::new(&[1e-3, 2e-3, 0.5]);
        for _ in 0..1000 {
            let x = tiny.sample(&mut rng);
            assert!(x.iter().all(|v| v.is_finite() && *v >= 0.0) && near(x.iter().sum::<f64>(), 1.0, 1e-14));
        }
        let x = dir.sample(&mut rng);
        assert!(dir.ln_density(&x).is_finite());
    }

    #[test]
    fn independent_poisson_counts_given_their_total_are_multinomial() {
        let lam = [1.2, 3.5, 0.7];
        let total: f64 = lam.iter().sum();
        let n = 6u32;
        let multi = Multinomial::new(n, &lam);
        let all = Dist::Poisson { mean: total };
        let mut sum = 0.0;
        for a in 0..=n {
            for b in 0..=n - a {
                let c = n - a - b;
                let joint: f64 = [a, b, c].iter().zip(&lam).map(|(&k, &l)| Law::density(&Dist::Poisson { mean: l }, k as f64)).product();
                let given = joint / Law::density(&all, n as f64);
                assert!(rel(given, multi.prob(&[a, b, c]), 1e-13), "{a} {b} {c}");
                sum += multi.prob(&[a, b, c]);
            }
        }
        assert!(near(sum, 1.0, 1e-14));
    }

    #[test]
    fn the_largest_of_n_exponentials_less_ln_n_tends_to_the_gumbel() {
        let e = Dist::Exponential { rate: 1.0 };
        let g = Gumbel { location: 0.0, scale: 1.0 };
        for n in [10u32, 100, 1000, 10_000] {
            let m = OrderStat::largest(&e, n);
            let shifted = |x: f64| m.cdf(x + (n as f64).ln());
            let gap = (0..4000).map(|i| -4.0 + 16.0 * i as f64 / 4000.0).map(|x| (shifted(x) - g.cdf(x)).abs()).fold(0.0, f64::max);
            eprintln!("largest of {n} exponentials less ln n against the Gumbel: largest cdf gap {gap:.3e}");
            // (it falls as 2e^{−2}/n ≈ 0.27/n)
            assert!(gap * n as f64 > 0.2 && gap * n as f64 <= 0.3, "{n}: {gap}");
        }
        // and the norming constants say the same
        let lim = max_limit(&e.into(), 1000.0).unwrap();
        assert_eq!((lim.centre, lim.scale, lim.family), (1000f64.ln(), 1.0, Extreme::Gumbel));
    }

    // ----- the exponential family --------------------------------------------------------

    #[test]
    fn the_exponential_family_is_its_members() {
        let members: Vec<(Family, Vec<f64>, Vec<f64>)> = vec![
            (Family::Bernoulli, vec![0.3], vec![0.8]),
            (Family::Binomial { n: 12 }, vec![0.35], vec![0.6]),
            (Family::Poisson, vec![3.4], vec![1.1]),
            (Family::Geometric, vec![0.2], vec![0.45]),
            (Family::NegativeBinomial { r: 2.5 }, vec![0.3], vec![0.55]),
            (Family::Exponential, vec![0.7], vec![2.0]),
            (Family::NormalKnownVariance { variance: 2.25 }, vec![1.3], vec![-0.4]),
            (Family::Normal, vec![1.0, 4.0], vec![-0.5, 1.5]),
            (Family::Gamma, vec![2.5, 1.5], vec![0.6, 2.0]),
            (Family::Beta, vec![3.0, 7.0], vec![0.5, 2.5]),
        ];
        for (fam, u1, u2) in members {
            let eta = fam.natural(&u1);
            assert_eq!(eta.len(), fam.dim());
            let back = fam.usual(&eta);
            assert!(back.iter().zip(&u1).all(|(a, b)| rel(*a, *b, 1e-13)), "{fam:?}: {back:?} for {u1:?}");
            let law = fam.law(&u1).unwrap();
            // h exp(η·T − A) is the density
            let xs: Vec<f64> = if law.discrete() { (0..40).map(|k| k as f64).filter(|&k| law.density(k) > 0.0).collect() } else { dozen(&law) };
            for &x in &xs {
                let (a, b) = (fam.ln_density(&eta, x).exp(), law.density(x));
                assert!(rel(a, b, 1e-12), "{fam:?} at {x}: {a} for {b}");
            }
            // A is the log of the integral of h e^{η·T}
            let a = if law.discrete() {
                let (lo, hi) = law.support();
                let mut s = Sum::default();
                let mut k = lo;
                while k <= hi.min(lo + 2000.0) {
                    s.add((fam.ln_base(k) + eta.iter().zip(fam.statistic(k)).map(|(e, t)| e * t).sum::<f64>()).exp());
                    k += 1.0;
                }
                s.value().ln()
            } else {
                let (lo, hi) = law.support();
                let mut pts = landmarks(&law);
                pts.retain(|x| *x > lo && *x < hi);
                pts.insert(0, lo);
                pts.push(hi);
                integrate_pieces(|x| (fam.ln_base(x) + eta.iter().zip(fam.statistic(x)).map(|(e, t)| e * t).sum::<f64>()).exp(), &pts).ln()
            };
            assert!(near(a, fam.log_normaliser(&eta), 1e-11), "{fam:?}: A = {} by quadrature {a}", fam.log_normaliser(&eta));
            // ∇A is the mean of T and ∇²A its covariance
            let d = fam.dim();
            let mt = fam.mean_statistic(&eta);
            let ct = fam.covariance_statistic(&eta);
            for i in 0..d {
                let qi = expect(&law, |x| fam.statistic(x)[i]);
                assert!(near(mt[i], qi, 1e-10), "{fam:?}: E[T{i}] = {} by quadrature {qi}", mt[i]);
                for j in 0..d {
                    let qj = expect(&law, |x| fam.statistic(x)[j]);
                    let c = expect(&law, |x| (fam.statistic(x)[i] - qi) * (fam.statistic(x)[j] - qj));
                    assert!(near(ct[i * d + j], c, 1e-9), "{fam:?}: Cov[T{i}, T{j}] = {} by quadrature {c}", ct[i * d + j]);
                }
            }
            // the divergence through A is the divergence by quadrature
            let eta2 = fam.natural(&u2);
            let law2 = fam.law(&u2).unwrap();
            let (kb, kq) = (fam.kl_divergence(&eta, &eta2), kl_by_quadrature(&law, &law2));
            assert!(near(kb, kq, 1e-10), "{fam:?}: KL {kb} by quadrature {kq}");
            assert!(fam.kl_divergence(&eta, &eta).abs() < 1e-13);
        }
        // the categorical
        let fam = Family::Categorical { k: 4 };
        let (p, q) = ([0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.4, 0.1]);
        let (eta, eta2) = (fam.natural(&p), fam.natural(&q));
        assert_eq!(eta.len(), 3);
        let cat = Categorical::new(&p);
        for i in 0..4 {
            assert!(rel(fam.ln_density(&eta, i as f64).exp(), cat.prob(i), 1e-13));
            assert!(rel(fam.usual(&eta)[i], p[i], 1e-13));
        }
        let mt = fam.mean_statistic(&eta);
        let ct = fam.covariance_statistic(&eta);
        for i in 0..3 {
            assert!(rel(mt[i], p[i], 1e-13));
            for j in 0..3 {
                let c: f64 = (0..4).map(|x| p[x] * (if x == i { 1.0 } else { 0.0 } - p[i]) * (if x == j { 1.0 } else { 0.0 } - p[j])).sum();
                assert!(near(ct[i * 3 + j], c, 1e-14));
            }
        }
        let kl: f64 = (0..4).map(|i| p[i] * (p[i] / q[i]).ln()).sum();
        assert!(near(fam.kl_divergence(&eta, &eta2), kl, 1e-13));
        // the natural parameter space
        assert!(
            fam.log_normaliser(&[1.0]).is_nan() && Family::Exponential.log_normaliser(&[0.5]).is_nan() && Family::Normal.mean_statistic(&[1.0, 0.1]).is_empty()
        );
    }

    #[test]
    fn tilting_moves_the_natural_parameter() {
        let laws: Vec<(AnyLaw, f64)> = vec![
            (Dist::Normal { mean: 1.0, sd: 2.0 }.into(), 0.4),
            (Dist::Exponential { rate: 0.7 }.into(), 0.3),
            (Dist::Gamma { shape: 2.5, rate: 1.5 }.into(), -0.8),
            (Dist::ChiSquare { df: 3.0 }.into(), 0.2),
            (Dist::Bernoulli { p: 0.3 }.into(), 1.1),
            (Dist::Binomial { n: 12, p: 0.35 }.into(), -0.6),
            (Dist::Poisson { mean: 3.4 }.into(), 0.5),
            (Dist::Geometric { p: 0.2 }.into(), 0.1),
            (NegativeBinomial { r: 2.5, p: 0.3 }.into(), 0.2),
        ];
        for (law, t) in laws {
            let closed = tilt(&law, t).unwrap();
            let gen = Tilted::new(&law, t).unwrap();
            let xs: Vec<f64> = if law.discrete() { (0..25).map(|k| k as f64).collect() } else { dozen(&closed) };
            for x in xs {
                assert!(near(gen.density(x), closed.density(x), 1e-12), "{law:?} by {t} at {x}: {} for {}", gen.density(x), closed.density(x));
            }
            assert!(near(gen.mean().unwrap(), closed.mean().unwrap(), 1e-9), "{law:?}");
            assert!(near(gen.cdf(closed.quantile(0.3)), closed.cdf(closed.quantile(0.3)), 1e-10), "{law:?}");
        }
        assert!(tilt(&Dist::Exponential { rate: 0.7 }.into(), 0.7).is_none() && tilt(&Weibull { scale: 1.0, shape: 2.0 }.into(), 0.1).is_none());
        // any law with an mgf: the tilted Weibull's mean is the slope of the cgf
        let w = Weibull { scale: 1.0, shape: 2.0 };
        let tw = Tilted::new(&w, 1.5).unwrap();
        let h = 1e-4;
        let slope = (w.cgf(1.5 + h).unwrap() - w.cgf(1.5 - h).unwrap()) / (2.0 * h);
        assert!(near(expect(&tw, |_| 1.0), 1.0, 1e-11));
        assert!(near(tw.mean().unwrap(), slope, 1e-7), "{} for {slope}", tw.mean().unwrap());
        for &p in &[0.05, 0.5, 0.95] {
            assert!(near(tw.cdf(tw.quantile(p)), p, 1e-10));
        }
        assert!(near(tw.cgf(0.2).unwrap(), w.cgf(1.7).unwrap() - w.cgf(1.5).unwrap(), 1e-14));
        // and a count
        let bb = BetaBinomial { n: 30, a: 2.0, b: 9.0 };
        let tb = Tilted::new(&bb, 0.3).unwrap();
        let slope = (bb.cgf(0.3 + h).unwrap() - bb.cgf(0.3 - h).unwrap()) / (2.0 * h);
        assert!(near(sum_count(&tb, |_| 1.0), 1.0, 1e-12) && near(tb.mean().unwrap(), slope, 1e-7));
        assert!(Tilted::new(&Pareto { scale: 1.0, shape: 2.0 }, 0.1).is_none());
    }

    // ----- conjugate pairs ----------------------------------------------------------------

    /// prior × likelihood, normalised by quadrature, at θ.
    fn by_bayes(prior: &dyn Law, lik: &dyn Fn(f64) -> f64, theta: f64) -> f64 {
        let z = expect(prior, lik);
        prior.density(theta) * lik(theta) / z
    }

    #[test]
    fn beta_and_bernoulli() {
        let prior = BetaPrior { a: 2.0, b: 3.0 };
        let (s, f) = (7.0, 4.0);
        let post = prior.posterior(s, f);
        let lik = |t: f64| t.powf(s) * (1.0 - t).powf(f);
        for &t in &[0.05, 0.3, 0.6, 0.9] {
            assert!(rel(post.law().pdf(t), by_bayes(&prior.law(), &lik, t), 1e-11), "{t}");
        }
        // the predictive of five more tries: the binomial averaged over the posterior
        let pred = post.predictive(5);
        for k in 0..=5 {
            let q = expect(&post.law(), |t| Law::density(&Dist::Binomial { n: 5, p: t }, k as f64));
            assert!(rel(pred.density(k as f64), q, 1e-11), "{k}");
        }
        assert!(near(post.predictive(1).density(1.0), 9.0 / 16.0, 1e-14));
    }

    #[test]
    fn gamma_and_poisson_and_gamma_and_exponential() {
        let prior = GammaPrior { shape: 2.5, rate: 1.5 };
        let counts = [3.0, 0.0, 5.0, 2.0];
        let post = prior.posterior_poisson(counts.iter().sum(), counts.len() as f64);
        let lik = |l: f64| counts.iter().map(|&k| Law::density(&Dist::Poisson { mean: l }, k)).product::<f64>();
        for &l in &[0.4, 1.5, 3.0, 6.0] {
            assert!(rel(post.law().pdf(l), by_bayes(&prior.law(), &lik, l), 1e-11), "{l}");
        }
        let pred = post.predictive_poisson();
        for k in 0..20 {
            let q = expect(&post.law(), |l| Law::density(&Dist::Poisson { mean: l }, k as f64));
            assert!(rel(pred.density(k as f64), q, 1e-11), "{k}");
        }
        let times = [0.5, 1.2, 0.3];
        let post = prior.posterior_exponential(times.iter().sum(), times.len() as f64);
        let lik = |l: f64| times.iter().map(|&x| l * (-l * x).exp()).product::<f64>();
        for &l in &[0.4, 1.5, 3.0, 6.0] {
            assert!(rel(post.law().pdf(l), by_bayes(&prior.law(), &lik, l), 1e-11), "{l}");
        }
        let pred = post.predictive_exponential();
        for &x in &[0.01, 0.5, 2.0, 10.0, 100.0] {
            let q = expect(&post.law(), |l| l * (-l * x).exp());
            assert!(rel(pred.density(x), q, 1e-11), "{x}");
        }
    }

    #[test]
    fn normal_and_normal_with_known_variance() {
        let prior = NormalPrior { mean: 1.0, variance: 4.0 };
        let noise = 2.25;
        let data = [0.3, 2.1, 1.4, -0.5];
        let n = data.len() as f64;
        let xbar = data.iter().sum::<f64>() / n;
        let post = prior.posterior(n, xbar, noise);
        let lik = |m: f64| data.iter().map(|&x| Dist::Normal { mean: m, sd: noise.sqrt() }.pdf(x)).product::<f64>();
        for &m in &[-1.0, 0.5, 0.9, 2.0] {
            assert!(rel(post.law().pdf(m), by_bayes(&prior.law(), &lik, m), 1e-11), "{m}");
        }
        let pred = post.predictive(noise);
        for &x in &[-3.0, 0.0, 0.8, 4.0] {
            let q = expect(&post.law(), |m| Dist::Normal { mean: m, sd: noise.sqrt() }.pdf(x));
            assert!(rel(Law::density(&pred, x), q, 1e-11), "{x}");
        }
    }

    #[test]
    fn normal_with_both_unknown_and_the_normal_inverse_gamma() {
        let prior = NormalInverseGamma { mean: 0.5, kappa: 2.0, shape: 3.0, scale: 2.0 };
        let data = [1.1, -0.3, 0.9, 2.2, 0.4];
        let n = data.len() as f64;
        let xbar = data.iter().sum::<f64>() / n;
        let ss: f64 = data.iter().map(|x| (x - xbar).powi(2)).sum();
        let post = prior.posterior(n, xbar, ss);
        let lik = |m: f64, v: f64| data.iter().map(|&x| Dist::Normal { mean: m, sd: v.sqrt() }.pdf(x)).product::<f64>();
        // the prior's joint density integrates to 1 (2-D quadrature: σ² outside, μ inside)
        let joint = |f: &dyn Fn(f64, f64) -> f64| {
            let ig = post.variance_marginal();
            let mut pts = landmarks(&ig);
            pts[0] = 0.0;
            integrate_pieces(|v| integrate_pieces(|m| f(m, v), &[f64::NEG_INFINITY, post.mean - 3.0, post.mean, post.mean + 3.0, f64::INFINITY]), &pts)
        };
        let z = joint(&|m, v| prior.ln_density(m, v).exp() * lik(m, v));
        for &(m, v) in &[(0.8, 0.5), (0.2, 1.4), (1.5, 0.9), (0.9, 3.0)] {
            let bayes = prior.ln_density(m, v).exp() * lik(m, v) / z;
            assert!(rel(post.ln_density(m, v).exp(), bayes, 1e-9), "({m}, {v}): {} for {bayes}", post.ln_density(m, v).exp());
        }
        assert!(near(joint(&|m, v| post.ln_density(m, v).exp()), 1.0, 1e-10));
        // the predictive: the normal averaged over the joint posterior
        let pred = post.predictive();
        for &x in &[-2.0, 0.5, 1.0, 4.0] {
            let q = joint(&|m, v| post.ln_density(m, v).exp() * Dist::Normal { mean: m, sd: v.sqrt() }.pdf(x));
            assert!(rel(pred.density(x), q, 1e-9), "{x}: {} for {q}", pred.density(x));
        }
        // and the marginal of μ
        for &m in &[0.0, 0.8, 2.0] {
            let ig = post.variance_marginal();
            let q = expect(&ig, |v| (post.ln_density(m, v) - ig.ln_density(v)).exp());
            assert!(rel(post.mean_marginal().density(m), q, 1e-10), "{m}");
        }
    }

    #[test]
    fn dirichlet_and_multinomial() {
        let prior = Dirichlet::new(&[1.5, 2.0, 0.7]);
        let counts = [3.0, 1.0, 4.0];
        let post = prior.posterior(&counts);
        assert_eq!(post.alpha, vec![4.5, 3.0, 4.7]);
        let lik = |p: &[f64]| p.iter().zip(&counts).map(|(p, c)| p.powf(*c)).product::<f64>();
        let simplex = |f: &dyn Fn(&[f64]) -> f64| integrate(|x1| integrate(|x2| f(&[x1, x2, 1.0 - x1 - x2]), 0.0, 1.0 - x1), 0.0, 1.0);
        let z = simplex(&|p| prior.ln_density(p).exp() * lik(p));
        for p in [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.33, 0.33, 0.34]] {
            let bayes = prior.ln_density(&p).exp() * lik(&p) / z;
            assert!(rel(post.ln_density(&p).exp(), bayes, 1e-9), "{p:?}");
        }
        // the predictive of the next category: the posterior mean of its chance
        let pred = post.predictive();
        for i in 0..3 {
            let q = simplex(&|p| post.ln_density(p).exp() * p[i]);
            assert!(rel(pred.prob(i), q, 1e-9), "{i}: {} for {q}", pred.prob(i));
        }
    }

    #[test]
    fn pareto_and_uniform() {
        let prior = ParetoPrior { scale: 1.0, shape: 2.0 };
        let data = [0.4, 1.7, 0.9];
        let post = prior.posterior(data.len() as f64, 1.7);
        assert_eq!((post.scale, post.shape), (1.7, 5.0));
        let lik = |t: f64| data.iter().map(|&x| if x <= t { 1.0 / t } else { 0.0 }).product::<f64>();
        let pl = prior.law();
        let z = integrate_pieces(|t| pl.density(t) * lik(t), &[1.0, 1.7, f64::INFINITY]);
        for &t in &[1.8, 2.5, 6.0, 40.0] {
            assert!(rel(post.law().density(t), pl.density(t) * lik(t) / z, 1e-11), "{t}");
        }
        assert_eq!(post.law().density(1.6), 0.0);
        let pred = post.predictive();
        for &x in &[0.5f64, 1.69, 1.71, 3.0, 20.0] {
            // (split where the uniform's density jumps, at θ = x)
            let law = post.law();
            let q = integrate_pieces(|t| if x <= t { law.density(t) / t } else { 0.0 }, &[law.scale, x.max(law.scale), f64::INFINITY]);
            assert!(rel(pred.density(x), q, 1e-10), "{x}: {} for {q}", pred.density(x));
        }
    }

    // ----- Fisher information -------------------------------------------------------------

    #[test]
    fn fisher_information_is_the_squared_score_and_the_curvature() {
        let models: Vec<(Model, f64)> = vec![
            (Model::Bernoulli, 0.3),
            (Model::Binomial { n: 12 }, 0.35),
            (Model::Poisson, 3.4),
            (Model::Geometric, 0.2),
            (Model::NegativeBinomial { r: 2.5 }, 0.3),
            (Model::Exponential, 0.7),
            (Model::NormalMean { sd: 1.5 }, 0.4),
            (Model::NormalVariance { mean: 1.0 }, 2.5),
            (Model::GammaRate { shape: 2.5 }, 1.5),
            (Model::GammaShape { rate: 1.5 }, 2.5),
        ];
        for (m, theta) in models {
            let closed = m.fisher(theta);
            let sq = fisher_by_quadrature(|t| m.law(t), theta);
            let cu = fisher_by_curvature(|t| m.law(t), theta);
            assert!(rel(sq, closed, 1e-8) && rel(cu, closed, 1e-6), "{m:?}: {closed}, squared score {sq}, curvature {cu}");
        }
        assert!(Model::Bernoulli.fisher(0.0).is_nan() && Model::Poisson.fisher(-1.0).is_nan());
        // matrices: the normal in (μ, σ²) and the gamma in (k, λ)
        let num = fisher_matrix_by_quadrature(|t| Dist::Normal { mean: t[0], sd: t[1].sqrt() }, &[0.7, 2.5]);
        for (a, b) in num.iter().zip(fisher_normal(0.7, 2.5)) {
            assert!(near(*a, b, 1e-8), "{num:?}");
        }
        let num = fisher_matrix_by_quadrature(|t| Dist::Gamma { shape: t[0], rate: t[1] }, &[2.5, 1.5]);
        for (a, b) in num.iter().zip(fisher_gamma(2.5, 1.5)) {
            assert!(near(*a, b, 1e-8), "{num:?}");
        }
        // a change of parameter: the normal in (μ, σ), with ∂σ²/∂σ = 2σ
        let s = 2.5f64.sqrt();
        let in_sd = reparametrise_matrix(&fisher_normal(0.7, 2.5), &[1.0, 0.0, 0.0, 2.0 * s], 2);
        let num = fisher_matrix_by_quadrature(|t| Dist::Normal { mean: t[0], sd: t[1] }, &[0.7, s]);
        for (a, b) in num.iter().zip(&in_sd) {
            assert!(near(*a, *b, 1e-8), "{num:?} for {in_sd:?}");
        }
        assert!(rel(in_sd[3], 2.0 / 2.5, 1e-14));
        // in an exponential family's natural parameter the information is A″(η): the
        // Bernoulli in η = logit p, with dp/dη = p(1 − p)
        let p = 0.3;
        let eta = Family::Bernoulli.natural(&[p]);
        assert!(rel(reparametrise(Model::Bernoulli.fisher(p), p * (1.0 - p)), Family::Bernoulli.covariance_statistic(&eta)[0], 1e-14));
        let lam = 3.4;
        let eta = Family::Poisson.natural(&[lam]);
        assert!(rel(reparametrise(Model::Poisson.fisher(lam), lam), Family::Poisson.covariance_statistic(&eta)[0], 1e-14));
    }

    // ----- order and extremes -------------------------------------------------------------

    #[test]
    fn order_statistics_of_any_law() {
        // the smallest of n exponentials is exponential of n times the rate
        let e = Dist::Exponential { rate: 0.7 };
        let m = OrderStat::smallest(&e, 5);
        let e5 = Dist::Exponential { rate: 3.5 };
        for &x in &[1e-9, 0.1, 1.0, 5.0, 30.0] {
            assert!(
                rel(m.density(x), Law::density(&e5, x), 1e-12) && rel(m.cdf(x), Law::cdf(&e5, x), 1e-12) && rel(m.survival(x), Law::survival(&e5, x), 1e-12),
                "{x}"
            );
        }
        // the largest: mean H_n / λ and variance Σ 1/(kλ)² (Rényi), by quadrature
        let big = OrderStat::largest(&e, 8);
        let hn: f64 = (1..=8).map(|k| 1.0 / k as f64).sum();
        let h2: f64 = (1..=8).map(|k| 1.0 / (k * k) as f64).sum();
        assert!(rel(big.mean().unwrap(), hn / 0.7, 1e-10) && rel(big.variance().unwrap(), h2 / 0.49, 1e-9));
        // a middle one of a normal: probability one, the cdf its integral, quantiles, draws
        let z = Dist::Normal { mean: 1.0, sd: 2.0 };
        let o = OrderStat::new(&z, 3, 7);
        assert!(near(expect(&o, |_| 1.0), 1.0, 1e-11));
        for &p in &[0.001, 0.1, 0.5, 0.9, 0.999] {
            let x = o.quantile(p);
            assert!(near(o.cdf(x), p, 1e-12), "{p}");
            let below = integrate_pieces(|u| o.density(u), &[f64::NEG_INFINITY, o.quantile(0.01).min(x - 1.0), x]);
            assert!(near(below, p, 1e-10), "{p}: {below}");
        }
        // (below the middle, skewed to the left: the mirror image of the fifth of seven)
        let o5 = OrderStat::new(&z, 5, 7);
        assert!(o.skewness().unwrap() < 0.0 && near(o.skewness().unwrap(), -o5.skewness().unwrap(), 1e-9));
        assert!(near(o.mean().unwrap() - 1.0, -(o5.mean().unwrap() - 1.0), 1e-10) && near(o.mode().unwrap() - 1.0, -(o5.mode().unwrap() - 1.0), 1e-7));
        // the k-th smallest is at most x when at least k of the n draws are
        for &x in &[-2.0, 0.5, 1.0, 4.0] {
            let bin = Dist::Binomial { n: 7, p: Law::cdf(&z, x) };
            assert!(rel(o.cdf(x), Law::survival(&bin, 2.0), 1e-12), "{x}");
        }
        // of a count
        let pois = Dist::Poisson { mean: 3.0 };
        let c = OrderStat::new(&pois, 2, 5);
        assert!(near(sum_count(&c, |_| 1.0), 1.0, 1e-13));
        let mut acc = 0.0;
        for k in 0..15 {
            acc += c.density(k as f64);
            assert!(near(c.cdf(k as f64), acc, 1e-13), "{k}");
            let bin = Dist::Binomial { n: 5, p: Law::cdf(&pois, k as f64) };
            assert!(rel(c.cdf(k as f64), Law::survival(&bin, 1.0), 1e-12), "{k}");
            // (from 12 on the cdf is 1 to the last digit, and the quantile of 1 is the
            // upper end of the support)
            if c.cdf(k as f64) < 1.0 {
                assert_eq!(c.quantile(c.cdf(k as f64)), k as f64);
                assert_eq!(c.upper_quantile(c.survival(k as f64)), k as f64);
            }
        }
        // draws from both follow their cdfs
        for (law, seed) in [(&o as &dyn Law, 3u64), (&c as &dyn Law, 4)] {
            let mut rng = Rng::new(seed);
            let mut x: Vec<f64> = (0..20_000).map(|_| law.sample(&mut rng)).collect();
            x.sort_by(f64::total_cmp);
            let n = x.len() as f64;
            let mut d = 0.0f64;
            for (i, &v) in x.iter().enumerate() {
                let below = if law.discrete() { law.cdf(v) - law.density(v) } else { law.cdf(v) };
                let upto = x.partition_point(|w| *w <= v) as f64 / n;
                let under = x.partition_point(|w| *w < v) as f64 / n;
                d = d.max((upto - law.cdf(v)).abs()).max((under - below).abs());
                let _ = i;
            }
            assert!(d < 1.95 / n.sqrt(), "{d}");
        }
        // far tails of the largest of many: 1 − (1 − S)ⁿ, kept to the last digit
        let big = OrderStat::largest(&z, 1000);
        for &x in &[15.0, 21.0, 27.0] {
            let s = Law::survival(&z, x);
            let series = 1000.0 * s * (1.0 - 499.5 * s);
            assert!(rel(big.survival(x), series, 1e-12), "{x}: {} for {series}", big.survival(x));
        }
        let small = OrderStat::smallest(&z, 1000);
        assert!(rel(small.cdf(-25.0), 1000.0 * Law::cdf(&z, -25.0), 1e-12));
        assert!(rel(big.upper_quantile(1e-20), Law::upper_quantile(&z, 1e-23), 1e-6));
        // invalid ones
        assert!(!OrderStat::new(&z, 0, 3).valid() && !OrderStat::new(&z, 4, 3).valid() && OrderStat::new(&z, 4, 3).cdf(0.0).is_nan());
    }

    #[test]
    fn the_largest_of_many_tends_to_its_limit() {
        // the gap between the cdf of (Mₙ − bₙ)/aₙ and the limit, over a grid, at growing n
        fn gap(law: &AnyLaw, lim: &MaxLimit, n: u32) -> f64 {
            let m = OrderStat::largest(law, n);
            let (lo, hi) = (lim.limit.quantile(1e-6), lim.limit.upper_quantile(1e-6));
            (0..=3000).map(|i| lo + (hi - lo) * i as f64 / 3000.0).map(|x| (m.cdf(lim.centre + lim.scale * x) - lim.limit.cdf(x)).abs()).fold(0.0, f64::max)
        }
        let laws: Vec<(&str, AnyLaw, f64)> = vec![
            ("exponential", Dist::Exponential { rate: 2.0 }.into(), 0.4),
            ("uniform", Dist::Uniform { lo: -1.0, hi: 3.0 }.into(), 0.4),
            ("pareto", Pareto { scale: 1.5, shape: 2.5 }.into(), 0.4),
            ("cauchy", Dist::Cauchy { centre: 0.5, scale: 2.0 }.into(), 3.0),
            ("normal", Dist::Normal { mean: 1.0, sd: 2.0 }.into(), 1e9),
        ];
        for (name, law, c) in laws {
            let mut last = 1.0;
            for n in [10u32, 100, 1000, 10_000] {
                let lim = max_limit(&law, n as f64).unwrap();
                let g = gap(&law, &lim, n);
                eprintln!("{name}: largest of {n}, normalised, against its limit: largest cdf gap {g:.3e}");
                assert!(g < last, "{name} at {n}: {g}");
                // (within c/n for all but the normal, whose gap falls only as 1/ln n)
                assert!(g < c / n as f64, "{name} at {n}: {g}");
                last = g;
            }
        }
        // the normal's quantile constants do better than the classical ones
        let z: AnyLaw = Dist::Normal { mean: 1.0, sd: 2.0 }.into();
        for n in [100u32, 10_000] {
            let (classical, quantile) = (max_limit(&z, n as f64).unwrap(), normal_max_by_quantile(1.0, 2.0, n as f64).unwrap());
            let (g1, g2) = (gap(&z, &classical, n), gap(&z, &quantile, n));
            eprintln!("normal, largest of {n}: gap {g1:.3e} with the classical constants, {g2:.3e} with the quantile ones");
            assert!(g2 < g1);
        }
        let lim = max_limit(&Pareto { scale: 1.5, shape: 2.5 }.into(), 50.0).unwrap();
        assert_eq!(lim.family, Extreme::Frechet { alpha: 2.5 });
        assert!(near(lim.law_of_max().cdf(10.0), lim.limit.cdf((10.0 - lim.centre) / lim.scale), 1e-14));
        assert!(max_limit(&Gumbel { location: 0.0, scale: 1.0 }.into(), 10.0).is_none() && max_limit(&Dist::Exponential { rate: 1.0 }.into(), 1.0).is_none());
    }

    #[test]
    fn records() {
        assert_eq!(expected_records(0), 0.0);
        assert_eq!(expected_records(1), 1.0);
        assert!(near(expected_records(4), 25.0 / 12.0, 1e-15));
        // the asymptotic form beyond a thousand against the sum
        for n in [1001u64, 5000, 123_456] {
            let s: f64 = (1..=n).rev().map(|k| 1.0 / k as f64).sum();
            let s2: f64 = (1..=n).rev().map(|k| 1.0 / (k as f64 * k as f64)).sum();
            assert!(near(expected_records(n), s, 1e-14) && near(records_variance(n), s - s2, 1e-13), "{n}");
        }
        // and a simulation: the number of records among 50 draws
        let mut rng = Rng::new(11);
        let trials = 20_000;
        let counts: Vec<f64> = (0..trials)
            .map(|_| {
                let (mut best, mut r) = (f64::NEG_INFINITY, 0.0);
                for _ in 0..50 {
                    let x = unit(&mut rng);
                    if x > best {
                        best = x;
                        r += 1.0;
                    }
                }
                r
            })
            .collect();
        let m = counts.iter().sum::<f64>() / trials as f64;
        let v = counts.iter().map(|c| (c - m).powi(2)).sum::<f64>() / (trials - 1) as f64;
        let se = (records_variance(50) / trials as f64).sqrt();
        assert!((m - expected_records(50)).abs() < 5.0 * se, "{m}");
        assert!(rel(v, records_variance(50), 0.05), "{v}");
    }

    // ----- several outcomes ---------------------------------------------------------------

    #[test]
    fn categorical_and_multinomial() {
        let cat = Categorical::new(&[1.0, 0.0, 3.0, 6.0]);
        assert_eq!(cat.probs(), &[0.1, 0.0, 0.3, 0.6]);
        let mut rng = Rng::new(2);
        let mut seen = [0usize; 4];
        let n = 60_000;
        for _ in 0..n {
            seen[cat.sample(&mut rng).unwrap()] += 1;
        }
        assert_eq!(seen[1], 0);
        let chi2: f64 = [0, 2, 3].iter().map(|&i| (seen[i] as f64 - n as f64 * cat.prob(i)).powi(2) / (n as f64 * cat.prob(i))).sum();
        assert!(chi2 < 13.8, "{seen:?}: chi-squared {chi2}");
        assert!(near(cat.entropy(), -(0.1f64 * 0.1f64.ln() + 0.3 * 0.3f64.ln() + 0.6 * 0.6f64.ln()), 1e-15));
        assert!(!Categorical::new(&[]).valid() && !Categorical::new(&[1.0, -1.0]).valid() && Categorical::new(&[0.0, 0.0]).sample(&mut rng).is_none());
        // the multinomial: probabilities over every table add up to 1, and its mean and
        // covariance are theirs
        let m = Multinomial::new(6, &[0.2, 0.5, 0.3]);
        let (mut total, mut mean, mut cov) = (0.0, [0.0; 3], [0.0; 9]);
        let (em, ec) = (m.mean(), m.covariance());
        for a in 0..=6u32 {
            for b in 0..=6 - a {
                let x = [a, b, 6 - a - b];
                let p = m.prob(&x);
                total += p;
                for i in 0..3 {
                    mean[i] += p * x[i] as f64;
                    for j in 0..3 {
                        cov[i * 3 + j] += p * (x[i] as f64 - em[i]) * (x[j] as f64 - em[j]);
                    }
                }
            }
        }
        assert!(near(total, 1.0, 1e-14));
        assert!((0..3).all(|i| near(mean[i], em[i], 1e-13)) && (0..9).all(|i| near(cov[i], ec[i], 1e-13)));
        assert_eq!(m.ln_prob(&[1, 1, 1]), f64::NEG_INFINITY);
        assert!(rel(m.prob(&[6, 0, 0]), 0.2f64.powi(6), 1e-13) && m.marginal(1) == Dist::Binomial { n: 6, p: 0.5 });
        // draws: each table adds up to n, and the counts average to the mean
        let mut sums = [0.0; 3];
        for _ in 0..20_000 {
            let x = m.sample(&mut rng);
            assert_eq!(x.iter().sum::<u32>(), 6);
            for i in 0..3 {
                sums[i] += x[i] as f64;
            }
        }
        for i in 0..3 {
            assert!((sums[i] / 20_000.0 - em[i]).abs() < 5.0 * (ec[i * 3 + i] / 20_000.0).sqrt(), "{i}");
        }
        let big = Multinomial::new(1000, &[0.25, 0.25, 0.5]);
        assert_eq!(big.sample(&mut rng).iter().sum::<u32>(), 1000);
    }

    // ----- the numerical tools -------------------------------------------------------------

    #[test]
    fn integrals_with_known_values() {
        let cases: Vec<(&str, f64, f64)> = vec![
            ("x^-0.9 on 0..1", integrate(|x| x.powf(-0.9), 0.0, 1.0), 10.0),
            ("x^-0.5 e^-x on 0..inf", integrate(|x| x.powf(-0.5) * (-x).exp(), 0.0, f64::INFINITY), PI.sqrt()),
            ("e^-x^2 on the line", integrate(|x| (-x * x).exp(), f64::NEG_INFINITY, f64::INFINITY), PI.sqrt()),
            ("ln x on 0..1", integrate(|x| x.ln(), 0.0, 1.0), -1.0),
            ("x^-2 on 1..inf", integrate(|x| 1.0 / (x * x), 1.0, f64::INFINITY), 1.0),
            ("1/(1+x^2) on the line", integrate(|x| 1.0 / (1.0 + x * x), f64::NEG_INFINITY, f64::INFINITY), PI),
            ("sin on 0..pi", integrate(f64::sin, 0.0, PI), 2.0),
            ("e^x on -inf..0", integrate(f64::exp, f64::NEG_INFINITY, 0.0), 1.0),
            ("reversed", integrate(|x| x, 1.0, 0.0), -0.5),
            ("gamma 0.1 density", integrate(|x| Dist::Gamma { shape: 0.1, rate: 1.0 }.pdf(x), 0.0, f64::INFINITY), 1.0),
        ];
        for (name, got, want) in cases {
            assert!(near(got, want, 2e-12), "{name}: {got} for {want}");
        }
        assert!(integrate(|x| x, f64::NAN, 1.0).is_nan() && integrate(|_| f64::NAN, 0.0, 1.0).is_nan());
        assert_eq!(integrate(|x| x, 2.0, 2.0), 0.0);
        let q = quadrature(|x| (-x).exp(), 0.0, f64::INFINITY, 1e-14, 1.0);
        assert!(near(q.value, 1.0, 1e-15) && q.error < 1e-12 && q.evaluations < 2000, "{q:?}");
        // a singularity at an end other than 0 loses what lies within the spacing of
        // doubles there (1e-16 at ±1): about 2e-8 of π here
        let lost = PI - integrate(|x| 1.0 / (1.0 - x * x).sqrt(), -1.0, 1.0);
        assert!(lost > 0.0 && lost < 5e-8, "{lost}");
        // pieces across a kink
        assert!(near(integrate_pieces(|x: f64| x.abs(), &[-1.0, 0.0, 2.0]), 2.5, 1e-14));
    }

    #[test]
    fn roots_and_sums() {
        let r = find_root(|x| x.cos() - x, 0.0, 1.0).unwrap();
        assert!((r - 0.739_085_133_215_160_7).abs() < 1e-15);
        assert!(near(find_root(|x| x * x * x - 2.0, 0.0, 5.0).unwrap(), 2f64.cbrt(), 1e-15));
        assert!(find_root(|x| x * x + 1.0, -1.0, 1.0).is_none() && find_root(|x| x, f64::NEG_INFINITY, 1.0).is_none());
        assert_eq!(find_root(|x| x - 1.0, 1.0, 3.0), Some(1.0));
        // a tiny root, found relative to itself
        assert!(rel(find_root(|x| x - 1e-200, 0.0, 1.0).unwrap(), 1e-200, 1e-12));
        // sums over a count's support that stop in the tail
        assert!(near(sum_count(&Dist::Poisson { mean: 1e5 }, |_| 1.0), 1.0, 1e-12));
        assert!(rel(sum_count(&Dist::Poisson { mean: 1e5 }, |k| k), 1e5, 1e-12));
        assert!(near(sum_count(&NegativeBinomial { r: 0.01, p: 0.01 }, |_| 1.0), 1.0, 1e-11));
        assert!(sum_count(&Dist::Normal { mean: 0.0, sd: 1.0 }, |_| 1.0).is_nan());
    }

    #[test]
    fn special_functions_have_their_known_values() {
        assert!(near(digamma(1.0), -EULER_GAMMA, 1e-15));
        assert!(near(digamma(0.5), -EULER_GAMMA - 2.0 * LN_2, 1e-15));
        assert!(near(digamma(10.5), 2.303_001_034_297_686_5, 1e-15));
        assert!(near(digamma(-0.5), 0.036_489_973_978_576_52, 1e-14));
        assert!(near(digamma(1e-8), -1e8 - EULER_GAMMA, 1e-15));
        assert!(digamma(0.0).is_nan() && digamma(-2.0).is_nan());
        assert!(near(trigamma(1.0), PI * PI / 6.0, 1e-15) && near(trigamma(0.5), PI * PI / 2.0, 1e-15));
        assert!(near(trigamma(7.25), 0.147_879_233_158_932_2, 1e-15));
        assert!(near(zeta(2.0), PI * PI / 6.0, 1e-15) && near(zeta(3.0), ZETA3, 1e-15) && near(zeta(4.0), PI.powi(4) / 90.0, 1e-15));
        assert!(
            near(zeta(1.5), 2.612_375_348_685_488, 1e-14)
                && near(zeta(1.01), 100.577_943_338_496_8, 1e-12)
                && near(zeta(30.0), 1.0 + 2f64.powi(-30) + 3f64.powi(-30), 1e-15)
        );
        for &x in &[1e-12, -3e-9, 0.2, -0.4, 0.5, 0.9, 1.3, -0.7, 2.5, 30.0] {
            let want = ln_gamma(1.0 + x);
            assert!((ln_gamma1p(x) - want).abs() < 2e-15 * (1.0 + want.abs()), "{x}: {} for {want}", ln_gamma1p(x));
        }
        // where ln_gamma(1 + x) has lost its digits
        // (1 + 1e-12 is not 1e-12 away from 1 in binary: divide by the step really taken)
        let step = (1.0 + 1e-12) - 1.0;
        assert!(rel(ln_gamma1p(1e-12), -EULER_GAMMA * 1e-12, 1e-11) && rel(ln_gamma1p(1.0 + 1e-12) / step, 1.0 - EULER_GAMMA, 1e-9));
        // the complex ln Γ: |Γ(1 + iy)|² = πy / sinh(πy), |Γ(½ + iy)|² = π / cosh(πy)
        for &y in &[0.3, 2.0, 15.0] {
            let a = ln_gamma_cx(Cx::new(1.0, y)).re;
            let b = ln_gamma_cx(Cx::new(0.5, y)).re;
            assert!(near(2.0 * a, (PI * y / (PI * y).sinh()).ln(), 1e-13) && near(2.0 * b, (PI / (PI * y).cosh()).ln(), 1e-13), "{y}");
        }
    }

    #[test]
    fn the_gev_is_one_family_through_zero() {
        // the moments, cdf and cf are smooth through ξ = 0: at ±1e-9 they are the Gumbel's
        let g = Gumbel { location: 0.3, scale: 1.7 };
        for xi in [1e-9, -1e-9, 1e-14] {
            let v = Gev { location: 0.3, scale: 1.7, shape: xi };
            assert!(near(v.mean().unwrap(), g.mean().unwrap(), 1e-8) && near(v.variance().unwrap(), g.variance().unwrap(), 1e-8), "{xi}");
            assert!(near(v.skewness().unwrap(), g.skewness().unwrap(), 1e-8) && near(v.excess_kurtosis().unwrap(), g.excess_kurtosis().unwrap(), 1e-8), "{xi}");
            for &x in &[-3.0, 0.0, 2.0, 25.0] {
                // (they differ in truth by about ξz²/2 relative, 1e-7 at z = 15)
                assert!(near(v.cdf(x), g.cdf(x), 1e-8) && rel(v.survival(x), g.survival(x), 1e-6), "{xi} at {x}");
            }
            let (a, b) = (v.cf(0.8), g.cf(0.8));
            assert!(near(a.0, b.0, 1e-8) && near(a.1, b.1, 1e-8), "{xi}: {a:?} for {b:?}");
        }
        // the series and the gamma functions agree where they meet (|ξ| = 0.1)
        for xi in [0.1, -0.1] {
            let (a, b) = (gumbel_power(xi), gumbel_power(xi * (1.0 + 1e-12)));
            assert!(
                near(a.s2.unwrap(), b.s2.unwrap(), 1e-11) && near(a.skew.unwrap(), b.skew.unwrap(), 1e-11) && near(a.kurt.unwrap(), b.kurt.unwrap(), 1e-10),
                "{xi}"
            );
        }
        // the Fréchet and the reversed Weibull are members
        let f = Frechet { shape: 3.0, scale: 2.0 };
        let fg = Gev { location: 2.0, scale: 2.0 / 3.0, shape: 1.0 / 3.0 };
        let w = Weibull { scale: 2.0, shape: 1.7 };
        let wg = Gev { location: -2.0, scale: 2.0 / 1.7, shape: -1.0 / 1.7 };
        for &x in &[0.3, 1.0, 2.5, 9.0] {
            // (the member's location and scale are rounded, 2/3 and 1/3, and a probability
            // e^{−296} carries that rounding 296 times over: the tolerance grows with the
            // exponent)
            let tol = |p: f64| 1e-14 * (10.0 + 10.0 * p.ln().abs());
            assert!(
                rel(f.cdf(x), fg.cdf(x), tol(f.cdf(x))) && rel(f.density(x), fg.density(x), tol(f.cdf(x))),
                "{x}: {:e} {:e}; {:e} {:e}",
                f.cdf(x),
                fg.cdf(x),
                f.density(x),
                fg.density(x)
            );
            assert!(
                rel(w.survival(x), wg.cdf(-x), tol(w.survival(x))) && rel(w.density(x), wg.density(-x), 10.0 * tol(w.survival(x))),
                "{x}: {:e} {:e}; {:e} {:e}",
                w.survival(x),
                wg.cdf(-x),
                w.density(x),
                wg.density(-x)
            );
        }
        assert!(rel(f.variance().unwrap(), fg.variance().unwrap(), 1e-13) && rel(w.skewness().unwrap(), -wg.skewness().unwrap(), 1e-12));
        // Weibull moments against Γ(1 + j/k)
        let k = 1.7;
        let g = |j: f64| ln_gamma(1.0 + j / k).exp();
        assert!(rel(w.variance().unwrap(), 4.0 * (g(2.0) - g(1.0) * g(1.0)), 1e-13));
        let m3 = g(3.0) - 3.0 * g(1.0) * g(2.0) + 2.0 * g(1.0).powi(3);
        assert!(rel(w.skewness().unwrap(), m3 / (g(2.0) - g(1.0) * g(1.0)).powf(1.5), 1e-12));
    }

    #[test]
    fn nothing_panics_at_the_ends_of_the_ranges() {
        // (every parameter at and beyond the ends of its range, as sliders and arithmetic
        // can make them; shapes beyond a million are left out only because stats' series
        // then take up to four million terms a call, which makes the sweep take hours)
        let mut laws: Vec<AnyLaw> = Vec::new();
        let edges = [0.0, -1.0, 1e-300, 1e-12, 1.0, 1e6, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let probs = [0.0, 1e-300, 1e-12, 0.5, 1.0 - 1e-16, 1.0, 1.5, f64::NAN];
        for &a in &edges {
            for &b in &[1.0, 1e-9, 0.0, f64::NAN, 1e6] {
                laws.push(Dist::Normal { mean: a, sd: b }.into());
                laws.push(Dist::Gamma { shape: a, rate: b }.into());
                laws.push(Dist::Beta { a, b }.into());
                laws.push(Pareto { scale: b, shape: a }.into());
                laws.push(Weibull { scale: b, shape: a }.into());
                laws.push(Gumbel { location: a, scale: b }.into());
                laws.push(Frechet { shape: a, scale: b }.into());
                laws.push(Gev { location: 0.0, scale: b, shape: a.max(-1e3).min(1e3) }.into());
                laws.push(Gev { location: a, scale: b, shape: -0.2 }.into());
                laws.push(Laplace { location: a, scale: b }.into());
                laws.push(Logistic { location: a, scale: b }.into());
                laws.push(InverseGamma { shape: a, scale: b }.into());
                laws.push(StudentT { df: a, location: 0.0, scale: b }.into());
                laws.push(Lomax { shape: a, scale: b }.into());
                laws.push(UniformPareto { scale: b, shape: a }.into());
                laws.push(BetaBinomial { n: 7, a, b }.into());
                laws.push(Dist::F { d1: a, d2: b }.into());
                laws.push(Dist::LogNormal { mu: a, sigma: b }.into());
                laws.push(Dist::Cauchy { centre: a, scale: b }.into());
            }
        }
        for &p in &probs {
            laws.push(Dist::Bernoulli { p }.into());
            laws.push(Dist::Binomial { n: 0, p }.into());
            laws.push(Dist::Binomial { n: 9, p }.into());
            laws.push(Dist::Geometric { p }.into());
            laws.push(NegativeBinomial { r: 0.0, p }.into());
        }
        for &p in &[0.0, 1e-4, 0.5, 1.0, 1.5, f64::NAN] {
            laws.push(NegativeBinomial { r: 2.0, p }.into());
            laws.push(NegativeBinomial { r: 1e-9, p }.into());
        }
        for &m in &[0.0, 1e-300, 1e-9, 3.0, 1e6, f64::INFINITY, f64::NAN] {
            laws.push(Dist::Poisson { mean: m }.into());
            laws.push(Dist::Exponential { rate: m }.into());
            laws.push(Dist::ChiSquare { df: m }.into());
            laws.push(Dist::StudentT { df: m }.into());
        }
        for (big, k, n) in [(0u32, 0u32, 0u32), (10, 0, 5), (10, 10, 5), (10, 3, 10), (10, 3, 0), (5, 9, 2), (3, 1, 2)] {
            laws.push(Hypergeometric { population: big, successes: k, draws: n }.into());
        }
        for (lo, hi) in [(3i64, 3i64), (5, 2), (i64::MIN, i64::MAX)] {
            laws.push(DiscreteUniform { lo, hi }.into());
        }
        for n in [0u32, 1, 2, 60, 20_000] {
            laws.push(IrwinHall { n }.into());
            laws.push(BetaBinomial { n, a: 0.5, b: 0.5 }.into());
        }
        let xs = [0.0, -1.0, 0.5, 1.0, 3.0, 1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let ts = [0.0, 1e-9, -0.5, 2.0, -1e3, 1e3, f64::INFINITY, f64::NAN];
        let mut rng = Rng::new(9);
        let mut slowest: Vec<(f64, String)> = Vec::new();
        for law in &laws {
            let clock = std::time::Instant::now();
            let _ = (law.valid(), law.discrete(), law.support(), law.median(), law.mode(), law.mean(), law.variance(), law.sd());
            let _ = (law.skewness(), law.excess_kurtosis(), law.entropy(), law.breaks());
            for k in 0..6 {
                let _ = law.cumulant(k);
            }
            for &x in &xs {
                let _ = (law.density(x), law.ln_density(x), law.cdf(x), law.survival(x), law.hazard(x));
            }
            for &p in &probs {
                let _ = (law.quantile(p), law.upper_quantile(p));
            }
            for &t in &ts {
                let _ = (law.mgf(t), law.cgf(t));
            }
            for &t in &[0.0, 0.7, -3.0, f64::NAN] {
                let _ = law.cf(t);
            }
            for _ in 0..3 {
                let x = law.sample(&mut rng);
                assert!(x.is_nan() || law.valid(), "{law:?}: a number from an invalid law");
            }
            if !law.valid() {
                assert!(law.density(0.5).is_nan() && law.cdf(0.5).is_nan() && law.quantile(0.5).is_nan() && law.mean().is_none(), "{law:?}");
            }
            slowest.push((clock.elapsed().as_secs_f64(), format!("{law:?}")));
        }
        slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (t, l) in slowest.iter().take(5) {
            eprintln!("slowest in the sweep: {t:.3} s for {l}");
        }
        // the rest of the library on what is left over
        let z = Dist::Normal { mean: 0.0, sd: 1.0 };
        for (k, n) in [(0u32, 0u32), (1, 1), (3, 2), (5, 5)] {
            let o = OrderStat::new(&z, k, n);
            let _ = (o.cdf(0.3), o.density(0.3), o.quantile(0.3), o.sample(&mut rng), o.mean());
        }
        let _ = (Tilted::new(&z, f64::NAN).is_none(), Tilted::new(&Dist::Exponential { rate: 1.0 }, 1.0).is_none());
        for fam in [
            Family::Bernoulli,
            Family::Normal,
            Family::Gamma,
            Family::Beta,
            Family::Categorical { k: 0 },
            Family::Categorical { k: 1 },
            Family::NegativeBinomial { r: 0.0 },
        ] {
            for eta in [vec![], vec![0.5], vec![0.5, -1.0], vec![f64::NAN, f64::INFINITY], vec![1.0; 5]] {
                let _ = (
                    fam.natural(&eta),
                    fam.usual(&eta),
                    fam.log_normaliser(&eta),
                    fam.mean_statistic(&eta),
                    fam.covariance_statistic(&eta),
                    fam.ln_density(&eta, 0.5),
                    fam.law(&eta),
                    fam.kl_divergence(&eta, &eta),
                );
            }
            let _ = (fam.statistic(f64::NAN), fam.ln_base(f64::NAN), fam.ln_base(3.0));
        }
        for m in [Model::Bernoulli, Model::Binomial { n: 0 }, Model::GammaShape { rate: 1.0 }, Model::NegativeBinomial { r: -1.0 }] {
            for t in [0.0, 1.0, -1.0, f64::NAN, 1e300] {
                let _ = m.fisher(t);
            }
        }
        let _ = (fisher_normal(0.0, 0.0), fisher_gamma(f64::NAN, 1.0), reparametrise_matrix(&[1.0], &[1.0, 2.0], 1));
        let _ = (
            BetaPrior { a: 0.0, b: f64::NAN }.posterior(1.0, 2.0).predictive(3).density(1.0),
            GammaPrior { shape: 0.0, rate: 0.0 }.predictive_poisson().mean(),
        );
        let _ = (
            NormalPrior { mean: 0.0, variance: 0.0 }.posterior(0.0, 1.0, 0.0),
            NormalInverseGamma { mean: 0.0, kappa: 0.0, shape: 0.0, scale: 0.0 }.predictive().cdf(1.0),
        );
        let _ = (
            ParetoPrior { scale: 0.0, shape: 0.0 }.posterior(0.0, f64::NAN).predictive().quantile(0.5),
            Dirichlet::new(&[]).posterior(&[1.0]).predictive().sample(&mut rng),
        );
        let _ = (
            Dirichlet::new(&[0.0, 1.0]).sample(&mut rng),
            Dirichlet::new(&[1.0, 1.0]).ln_density(&[0.5]),
            Multinomial::new(3, &[]).sample(&mut rng),
            Multinomial::new(0, &[1.0]).sample(&mut rng),
        );
        let _ = (
            largest_cdf_gap(&z, &Dist::Normal { mean: 0.0, sd: 0.0 }),
            kl_by_quadrature(&z, &Dist::Exponential { rate: 1.0 }),
            max_limit(&Dist::Normal { mean: 0.0, sd: 1.0 }.into(), f64::NAN),
        );
        assert_eq!(kl_by_quadrature(&z, &Dist::Exponential { rate: 1.0 }), f64::INFINITY);
    }

    /// Times of the costly calls in this build (run with `cargo test --profile fast --lib
    /// math::laws::tests::timings -- --ignored --nocapture --test-threads=1`).
    #[test]
    #[ignore]
    fn timings() {
        use std::time::Instant;
        let time = |what: &str, reps: usize, f: &mut dyn FnMut(usize)| {
            let t = Instant::now();
            for i in 0..reps {
                f(i);
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            eprintln!("{what:<52} {us:>10.2} µs");
        };
        let ps: Vec<f64> = (0..100).map(|i| (i as f64 + 0.5) / 100.0).collect();
        let mut sink = 0.0;
        for (name, law) in every() {
            time(&format!("quantile: {name}"), 300, &mut |i| sink += law.quantile(ps[i % 100]));
        }
        for (name, law) in every() {
            time(&format!("density + cdf + survival: {name}"), 3000, &mut |i| {
                let x = law.quantile(ps[(i * 37) % 100]);
                sink += law.density(x) + law.cdf(x) + law.survival(x);
            });
        }
        let z = Dist::Normal { mean: 1.0, sd: 2.0 };
        let g = Dist::Gamma { shape: 0.6, rate: 2.0 };
        time("expect: E[X²] of a normal", 300, &mut |_| sink += expect(&z, |x| x * x));
        time("expect: E[X²] of a gamma (0.6)", 300, &mut |_| sink += expect(&g, |x| x * x));
        time("integrate: x^-0.9 on 0..1", 1000, &mut |_| sink += integrate(|x| x.powf(-0.9), 0.0, 1.0));
        let o = OrderStat::new(&z, 3, 7);
        time("order statistic (3 of 7, normal): cdf", 10_000, &mut |i| sink += o.cdf(-3.0 + 0.0006 * i as f64));
        time("order statistic (3 of 7, normal): density", 10_000, &mut |i| sink += o.density(-3.0 + 0.0006 * i as f64));
        time("order statistic (3 of 7, normal): quantile", 1000, &mut |i| sink += o.quantile(ps[i % 100]));
        let w = Weibull { scale: 2.0, shape: 1.7 };
        time("weibull: cf (ray quadrature)", 300, &mut |i| sink += w.cf(0.1 * (i % 50) as f64).0);
        time("weibull: mgf at t > 0 (quadrature)", 300, &mut |i| sink += w.mgf(0.01 * (i % 50) as f64).unwrap());
        let ln = Dist::LogNormal { mu: 0.2, sigma: 0.6 };
        time("log-normal: cf (shifted path)", 300, &mut |i| sink += Law::cf(&ln, 0.1 * (i % 50) as f64).0);
        time("student 5.5: cf (normal mixture)", 300, &mut |i| sink += Law::cf(&Dist::StudentT { df: 5.5 }, 0.1 * (i % 50) as f64).0);
        time("beta: cf (quadrature)", 300, &mut |i| sink += Law::cf(&Dist::Beta { a: 3.0, b: 7.0 }, 0.5 * (i % 50) as f64).0);
        time("gev 0.15: skewness", 1000, &mut |_| sink += Gev { location: 0.5, scale: 1.5, shape: 0.15 }.skewness().unwrap());
        let ih = IrwinHall { n: 30 };
        time("irwin-hall 30: density", 10_000, &mut |i| sink += ih.density(0.003 * i as f64));
        time("irwin-hall 30: cdf", 10_000, &mut |i| sink += ih.cdf(0.003 * i as f64));
        let h = Hypergeometric { population: 1000, successes: 300, draws: 50 };
        time("hypergeometric (1000, 300, 50): cdf", 10_000, &mut |i| sink += h.cdf((i % 50) as f64));
        time("entropy by quadrature: gamma (0.6)", 100, &mut |_| sink += entropy_by_quadrature(&g));
        time("kl by quadrature: two gammas", 100, &mut |_| sink += kl_by_quadrature(&g, &Dist::Gamma { shape: 2.0, rate: 1.0 }));
        time("fisher by quadrature: gamma shape", 100, &mut |_| sink += fisher_by_quadrature(|k| Dist::Gamma { shape: k, rate: 1.5 }, 2.5));
        let tw = Tilted::new(&w, 1.5).unwrap();
        time("tilted weibull: cdf (quadrature)", 300, &mut |i| sink += tw.cdf(0.01 * (i % 300) as f64));
        time("tilted weibull: quantile", 30, &mut |i| sink += tw.quantile(ps[(i * 3) % 100]));
        eprintln!("(checksum {sink:e})");
    }
}
