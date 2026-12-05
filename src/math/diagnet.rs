//! A regression with more weights than data in which each weight is a product of two,
//! β = w₁ ⊙ w₂ (the weight on input i is βᵢ = w₁ᵢw₂ᵢ): for the scene `proddiag`.
//!
//! n data points with d inputs each: X is n × d (row j is the j-th data point) and y has
//! n entries. The model is y = Σᵢ w₁ᵢ w₂ᵢ xᵢ (w₂ acts first, w₁ second, as in the other
//! scenes on linear networks), and the loss is half the mean squared error,
//! L = ½·mean (Xβ − y)² = |Xβ − y|²/(2n). With more inputs than data (d > n, X of rank
//! n) a whole flat of β fits y exactly: which of them a training rule finds is the
//! question. Its gradient in β is g = Xᵀ(Xβ − y)/n, and in the weights
//! ∂L/∂w₁ᵢ = gᵢw₂ᵢ, ∂L/∂w₂ᵢ = gᵢw₁ᵢ.
//!
//! What is here, each with its tests at the foot:
//! - the loss, its gradient and its Hessian in the 2d weights, and the sharpness (the
//!   Hessian's largest eigenvalue); at an exact fit, the same from an n × n matrix
//!   ([`Problem::fit_sharpness`]);
//! - one step of gradient descent in the weights ([`Problem::step`]), which multiplies
//!   each input's w₁ᵢ² − w₂ᵢ² by 1 − η²gᵢ²;
//! - gradient flow, which keeps each δᵢ = w₁ᵢ² − w₂ᵢ², so that the products obey a law
//!   of their own, β̇ᵢ = −√(δᵢ² + 4βᵢ²)·gᵢ ([`Problem::flow_rate`]), followed by
//!   Runge–Kutta steps ([`Problem::flow_for`]), and how long it takes to bring the loss
//!   down to a level ([`Problem::flow_time_to`]);
//! - where the flow ends, exactly ([`Problem::flow_end`]): βᵢ = (δᵢ/2)·sinh(2(Xᵀν)ᵢ) for
//!   the ν that makes Xβ = y, the exact fit of least Σᵢ q(βᵢ) ([`potential`]); and where
//!   descent ends, from where it is once its gradient is small ([`Problem::descent_end`]);
//! - the two exact fits it lies between: the shortest ([`Problem::smallest`]) and the one
//!   of least Σ|βᵢ| ([`Problem::least_sum`]);
//! - the data the scene draws ([`draw`]).
//!
//! Everything is f64. Nothing panics on any size or number a control can produce.

use super::linalg;
use super::product::Mat;
use super::rng::Rng;
use super::sparse;

/// The data: X (n × d) and y (n entries), with the largest eigenvalue of XᵀX/n kept.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    /// X, n × d: row j is the j-th data point.
    pub x: Mat,
    /// y: n entries.
    pub y: Vec<f64>,
    /// The largest eigenvalue of XᵀX/n (that of XXᵀ/n), which bounds how stiff the flow is.
    top: f64,
}

/// The two weights of every input.
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    pub w1: Vec<f64>,
    pub w2: Vec<f64>,
}

impl Weights {
    /// The start of the scene: w₁ᵢ = α and w₂ᵢ = 0 for every input, so that β = 0 whatever
    /// α is, and every δᵢ = w₁ᵢ² − w₂ᵢ² = α².
    pub fn start(d: usize, alpha: f64) -> Weights {
        Weights { w1: vec![alpha; d], w2: vec![0.0; d] }
    }

    /// β = w₁ ⊙ w₂.
    pub fn beta(&self) -> Vec<f64> {
        self.w1.iter().zip(&self.w2).map(|(a, b)| a * b).collect()
    }

    /// δ = w₁² − w₂², input by input: what gradient flow keeps.
    pub fn kept(&self) -> Vec<f64> {
        self.w1.iter().zip(&self.w2).map(|(a, b)| a * a - b * b).collect()
    }

    pub fn finite(&self) -> bool {
        self.w1.iter().chain(&self.w2).all(|v| v.is_finite())
    }
}

/// The weights of one input with product `beta` and w₁² − w₂² = `kept`: the pair with
/// w₁ ≥ 0 where kept ≥ 0 (w₂ ≥ 0 where it is below), the one gradient flow from the
/// scene's start is at. Then w₁² + w₂² = √(kept² + 4·beta²).
pub fn weights_of(beta: f64, kept: f64) -> (f64, f64) {
    let both = (kept * kept + 4.0 * beta * beta).sqrt();
    if kept >= 0.0 {
        let w1 = (0.5 * (both + kept)).max(0.0).sqrt();
        (w1, if w1 > 0.0 { beta / w1 } else { 0.0 })
    } else {
        let w2 = (0.5 * (both - kept)).max(0.0).sqrt();
        (if w2 > 0.0 { beta / w2 } else { 0.0 }, w2)
    }
}

/// q(b) for an input whose w₁² − w₂² is δ: the function whose sum over the inputs the
/// flow's end makes least among the exact fits ([`Problem::flow_end`]). With a = |δ|,
///
///   q(b) = (b/2)·arcsinh(2b/a) − ¼√(a² + 4b²) + a/4,
///
/// so that q(0) = 0 and q′(b) = ½·arcsinh(2b/a) ([`potential_slope`]). For |b| much
/// smaller than a it is about b²/(2a); for |b| much larger, about (|b|/2)·(ln(4|b|/a) − 1),
/// that is |b|·ln(1/√a) plus terms that grow more slowly as a shrinks. (a = 0 is taken
/// as the least positive number.)
pub fn potential(b: f64, kept: f64) -> f64 {
    let a = kept.abs().max(f64::MIN_POSITIVE);
    0.5 * b * (2.0 * b / a).asinh() - 0.25 * (a * a + 4.0 * b * b).sqrt() + 0.25 * a
}

/// q′(b) = ½·arcsinh(2b/|δ|): see [`potential`].
pub fn potential_slope(b: f64, kept: f64) -> f64 {
    let a = kept.abs().max(f64::MIN_POSITIVE);
    0.5 * (2.0 * b / a).asinh()
}

/// How many of the weights are "in use": at least `share` of the largest in size.
pub fn in_use(beta: &[f64], share: f64) -> usize {
    let big = beta.iter().fold(0.0f64, |m, b| m.max(b.abs()));
    if !(big > 0.0 && big.is_finite()) {
        return 0;
    }
    beta.iter().filter(|b| b.abs() >= share * big).count()
}

/// The length |β|.
pub fn length(beta: &[f64]) -> f64 {
    beta.iter().map(|b| b * b).sum::<f64>().sqrt()
}

/// The sum of the sizes Σ|βᵢ|.
pub fn size_sum(beta: &[f64]) -> f64 {
    beta.iter().map(|b| b.abs()).sum()
}

/// |a − b|.
pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum::<f64>().sqrt()
}

/// The exact fit of least Σ|βᵢ|, and whether it is the only one.
#[derive(Clone, Debug, PartialEq)]
pub struct LeastSum {
    pub beta: Vec<f64>,
    /// Whether no other exact fit has as small a sum: Some(true) where that is proven, by
    /// trying every choice of n inputs (when there are few enough choices) or by a strict
    /// certificate (|(Xᵀν)ᵢ| < 1 off the inputs in use, and those inputs' columns
    /// independent); Some(false) where the search found others that tie (`ties`); None
    /// where the certificate the homotopy returned is not strict, which proves nothing
    /// either way.
    pub unique: Option<bool>,
    /// Where every choice was tried: every exact fit that ties for the least sum and uses
    /// at most n inputs (each a corner of the set of fits of least sum, which is every
    /// mixture of them); empty where the certificate was used.
    pub ties: Vec<Vec<f64>>,
}

/// The most choices of n inputs out of d that [`Problem::least_sum`] tries one by one.
pub const SEARCH_MOST: usize = 3000;

/// The error each step of the flow may make ([`Problem::flow_to`]): this much of the
/// products' size, and no less than this much absolutely.
const FLOW_RTOL: f64 = 1e-10;
const FLOW_ATOL: f64 = 1e-15;

/// Where gradient flow of the products has got: the products, the time, the rate there,
/// and the length the next step is to try (0: not yet chosen).
#[derive(Clone, Debug, PartialEq)]
pub struct Flowing {
    pub beta: Vec<f64>,
    pub t: f64,
    rate: Vec<f64>,
    dt: f64,
}

impl Flowing {
    /// At time 0 at `beta`.
    pub fn new(beta: &[f64]) -> Flowing {
        Flowing { beta: beta.to_vec(), t: 0.0, rate: Vec::new(), dt: 0.0 }
    }
}

impl Problem {
    /// The problem for X (n × d) and y (shorter or longer than n: cut or filled with 0).
    pub fn new(x: Mat, y: Vec<f64>) -> Problem {
        let n = x.rows;
        let mut y = y;
        y.resize(n, 0.0);
        let mut p = Problem { x, y, top: 0.0 };
        p.top = p.gram_top();
        p
    }

    /// d, the number of inputs (and of weights β).
    pub fn inputs(&self) -> usize {
        self.x.cols
    }

    /// n, the number of data points.
    pub fn points(&self) -> usize {
        self.x.rows
    }

    /// The largest eigenvalue of XᵀX/n, from the n × n matrix XXᵀ/n.
    fn gram_top(&self) -> f64 {
        let n = self.points();
        if n == 0 || !self.x.finite() {
            return 0.0;
        }
        let m = self.x.times(&self.x.t()).scaled(1.0 / n as f64);
        linalg::eig_sym(&m.at, n).0.first().copied().unwrap_or(0.0).max(0.0)
    }

    /// The largest eigenvalue of XᵀX/n.
    pub fn top(&self) -> f64 {
        self.top
    }

    /// Xβ.
    pub fn predict(&self, beta: &[f64]) -> Vec<f64> {
        let d = self.inputs();
        (0..self.points()).map(|k| self.x.at[k * d..(k + 1) * d].iter().zip(beta).map(|(a, b)| a * b).sum()).collect()
    }

    /// r = Xβ − y.
    pub fn residual(&self, beta: &[f64]) -> Vec<f64> {
        self.predict(beta).iter().zip(&self.y).map(|(p, y)| p - y).collect()
    }

    /// L = |Xβ − y|²/(2n) (0 with no data).
    pub fn loss(&self, beta: &[f64]) -> f64 {
        let n = self.points().max(1) as f64;
        self.residual(beta).iter().map(|r| r * r).sum::<f64>() / (2.0 * n)
    }

    /// g = Xᵀ(Xβ − y)/n, the gradient of the loss in β.
    pub fn gradient(&self, beta: &[f64]) -> Vec<f64> {
        let (n, d) = (self.points(), self.inputs());
        let r = self.residual(beta);
        let mut g = vec![0.0; d];
        for (k, rk) in r.iter().enumerate() {
            if *rk != 0.0 {
                for (gj, a) in g.iter_mut().zip(&self.x.at[k * d..(k + 1) * d]) {
                    *gj += a * rk;
                }
            }
        }
        let n = n.max(1) as f64;
        g.iter_mut().for_each(|v| *v /= n);
        g
    }

    /// K = XᵀX/n (d × d).
    pub fn gram(&self) -> Mat {
        self.x.t().times(&self.x).scaled(1.0 / self.points().max(1) as f64)
    }

    /// The gradient in the weights: (∂L/∂w₁, ∂L/∂w₂) = (g ⊙ w₂, g ⊙ w₁).
    pub fn weight_gradient(&self, w: &Weights) -> (Vec<f64>, Vec<f64>) {
        let g = self.gradient(&w.beta());
        (g.iter().zip(&w.w2).map(|(g, b)| g * b).collect(), g.iter().zip(&w.w1).map(|(g, a)| g * a).collect())
    }

    /// One step of gradient descent of length η in the weights: w₁ ← w₁ − η g ⊙ w₂,
    /// w₂ ← w₂ − η g ⊙ w₁, both from where they were. In u = w₁ + w₂ and v = w₁ − w₂ it is
    /// u ← (1 − ηg)u and v ← (1 + ηg)v, input by input, so that δ = uv is multiplied by
    /// 1 − η²gᵢ².
    pub fn step(&self, w: &Weights, eta: f64) -> Weights {
        let (g1, g2) = self.weight_gradient(w);
        Weights { w1: w.w1.iter().zip(&g1).map(|(a, g)| a - eta * g).collect(), w2: w.w2.iter().zip(&g2).map(|(b, g)| b - eta * g).collect() }
    }

    /// The Hessian of the loss in the 2d weights (w₁ first, then w₂), K = XᵀX/n:
    /// ∂²L/∂w₁ᵢ∂w₁ⱼ = Kᵢⱼw₂ᵢw₂ⱼ, ∂²L/∂w₁ᵢ∂w₂ⱼ = Kᵢⱼw₂ᵢw₁ⱼ + [i = j]gᵢ, ∂²L/∂w₂ᵢ∂w₂ⱼ =
    /// Kᵢⱼw₁ᵢw₁ⱼ. (JᵀKJ with J = [diag w₂, diag w₁] the derivative of β, plus g where the
    /// two weights of one input meet.)
    pub fn hessian(&self, w: &Weights) -> Mat {
        let d = self.inputs();
        let k = self.gram();
        let g = self.gradient(&w.beta());
        let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
        Mat::from_fn(2 * d, 2 * d, |r, c| {
            let (i, j) = (r % d, c % d);
            let kij = k.get(i, j);
            let diag = if i == j { at(&g, i) } else { 0.0 };
            match (r < d, c < d) {
                (true, true) => kij * at(&w.w2, i) * at(&w.w2, j),
                (true, false) => kij * at(&w.w2, i) * at(&w.w1, j) + diag,
                (false, true) => kij * at(&w.w1, i) * at(&w.w2, j) + diag,
                (false, false) => kij * at(&w.w1, i) * at(&w.w1, j),
            }
        })
    }

    /// The sharpness: the largest eigenvalue of the Hessian in the weights (by Jacobi
    /// rotations of the 2d × 2d matrix). NaN where the weights are not numbers.
    pub fn sharpness(&self, w: &Weights) -> f64 {
        if !w.finite() || self.inputs() == 0 {
            return f64::NAN;
        }
        let h = self.hessian(w);
        linalg::eig_sym(&h.at, h.rows).0.first().copied().unwrap_or(f64::NAN)
    }

    /// The Hessian times a direction (v₁, v₂) shaped like (w₁, w₂), without forming it:
    /// with dβ = w₂ ⊙ v₁ + w₁ ⊙ v₂, (w₂ ⊙ K dβ + g ⊙ v₂, w₁ ⊙ K dβ + g ⊙ v₁).
    pub fn hessian_times(&self, w: &Weights, v1: &[f64], v2: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (n, d) = (self.points(), self.inputs());
        let g = self.gradient(&w.beta());
        let db: Vec<f64> = (0..d).map(|i| w.w2[i] * v1[i] + w.w1[i] * v2[i]).collect();
        let xdb: Vec<f64> = (0..n).map(|k| self.x.at[k * d..(k + 1) * d].iter().zip(&db).map(|(a, b)| a * b).sum()).collect();
        let mut kdb = vec![0.0; d];
        for (k, v) in xdb.iter().enumerate() {
            for (o, a) in kdb.iter_mut().zip(&self.x.at[k * d..(k + 1) * d]) {
                *o += a * v;
            }
        }
        let nn = n.max(1) as f64;
        let h1 = (0..d).map(|i| w.w2[i] * kdb[i] / nn + g[i] * v2[i]).collect();
        let h2 = (0..d).map(|i| w.w1[i] * kdb[i] / nn + g[i] * v1[i]).collect();
        (h1, h2)
    }

    /// The sharpness and its direction (a unit vector shaped like (w₁, w₂)), by repeated
    /// products with the Hessian shifted up by max |gᵢ| (which leaves it no negative
    /// eigenvalue: its part from g has eigenvalues ±gᵢ), started from `start` if given (the
    /// direction found a moment ago) and otherwise from a fixed one, for at most `most`
    /// products: until the estimate changes by less than 1e-13 of its size. Much cheaper
    /// than [`Problem::sharpness`] for many inputs; slower to settle where the two largest
    /// eigenvalues nearly tie.
    pub fn sharpest(&self, w: &Weights, start: Option<&[f64]>, most: usize) -> (f64, Vec<f64>) {
        let d = self.inputs();
        if !w.finite() || d == 0 {
            return (f64::NAN, vec![0.0; 2 * d]);
        }
        let g = self.gradient(&w.beta());
        let shift = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let unit = |v: &mut Vec<f64>| {
            let len = length(v);
            if len > 0.0 && len.is_finite() {
                v.iter_mut().for_each(|x| *x /= len);
                true
            } else {
                false
            }
        };
        // (a direction found a moment ago, with a little of a fixed one that leans every way
        // mixed in: a start that missed the sharpest direction altogether would never find it)
        let generic: Vec<f64> = (0..2 * d).map(|i| 1.0 + 0.37 * ((i * 7919) % 13) as f64).collect();
        let mut v: Vec<f64> = match start {
            Some(s) if s.len() == 2 * d && s.iter().all(|x| x.is_finite()) => {
                let g = length(&generic);
                s.iter().zip(&generic).map(|(a, b)| a + 0.05 * b / g).collect()
            }
            _ => generic.clone(),
        };
        if !unit(&mut v) {
            v = generic.clone();
            unit(&mut v);
        }
        let mut value = f64::NAN;
        let mut restarted = false;
        for k in 0..most.max(1) {
            let (h1, h2) = self.hessian_times(w, &v[..d], &v[d..]);
            let hv: Vec<f64> = h1.into_iter().chain(h2).collect();
            let now: f64 = hv.iter().zip(&v).map(|(a, b)| a * b).sum();
            let mut next: Vec<f64> = hv.iter().zip(&v).map(|(a, b)| a + shift * b).collect();
            if !unit(&mut next) {
                // (the shifted Hessian is 0 along v: from the fixed direction once more, and if
                // it is 0 along that too, there is no curvature at all)
                if restarted {
                    return (now.max(0.0), v);
                }
                restarted = true;
                v = generic.clone();
                unit(&mut v);
                continue;
            }
            v = next;
            let settled = k >= 3 && (now - value).abs() <= 1e-13 * (now.abs() + shift + 1e-300);
            value = now;
            if settled {
                break;
            }
        }
        (value, v)
    }

    /// At an exact fit (g = 0) the Hessian is JᵀKJ, whose nonzero eigenvalues are those of
    /// the n × n matrix (1/n)·X diag(w₁ᵢ² + w₂ᵢ²) Xᵀ: its largest. (Anywhere else this is
    /// only the part of the sharpness that does not come from g.)
    pub fn fit_sharpness(&self, w: &Weights) -> f64 {
        let (n, d) = (self.points(), self.inputs());
        if n == 0 || !w.finite() {
            return if n == 0 { 0.0 } else { f64::NAN };
        }
        let s: Vec<f64> = w.w1.iter().zip(&w.w2).map(|(a, b)| a * a + b * b).collect();
        let m = Mat::from_fn(n, n, |a, b| (0..d).map(|j| self.x.get(a, j) * s.get(j).copied().unwrap_or(0.0) * self.x.get(b, j)).sum::<f64>() / n as f64);
        linalg::eig_sym(&m.at, n).0.first().copied().unwrap_or(f64::NAN)
    }

    /// The shortest exact fit, Xᵀ(XXᵀ)⁻¹y: the one nearest 0. None if the rows of X are
    /// not independent.
    pub fn smallest(&self) -> Option<Vec<f64>> {
        let n = self.points();
        if n == 0 {
            return Some(vec![0.0; self.inputs()]);
        }
        let mut m = self.x.times(&self.x.t()).at;
        let mut y = self.y.clone();
        let lambda = linalg::solve(&mut m, &mut y, n)?;
        let beta = self.x.t().times(&Mat { rows: n, cols: 1, at: lambda }).at;
        beta.iter().all(|v| v.is_finite()).then_some(beta)
    }

    /// The exact fit of least Σ|βᵢ|: by trying every choice of n inputs where there are at
    /// most [`SEARCH_MOST`] (a least sum is always reached at a fit that uses at most n
    /// inputs, one with n independent columns and the rest 0), else by the homotopy of
    /// `sparse::basis_pursuit` with its certificate. None if nothing fits exactly.
    pub fn least_sum(&self) -> Option<LeastSum> {
        let (n, d) = (self.points(), self.inputs());
        if n == 0 {
            return Some(LeastSum { beta: vec![0.0; d], unique: Some(true), ties: vec![vec![0.0; d]] });
        }
        if choices(d, n) <= SEARCH_MOST {
            let ties = self.least_sum_by_search()?;
            let beta = ties.first()?.clone();
            return Some(LeastSum { unique: Some(ties.len() == 1), beta, ties });
        }
        let s = sparse::basis_pursuit(&self.x.at, n, d, &self.y)?;
        let beta = s.x;
        let fits = sparse::norm2(&self.residual(&beta)) <= 1e-9 * (1.0 + sparse::norm2(&self.y));
        if !fits {
            return None;
        }
        // the certificate: strict off the support, and the support's columns independent
        let big = beta.iter().fold(0.0f64, |m, b| m.max(b.abs()));
        let support: Vec<usize> = (0..d).filter(|&i| beta[i].abs() > 1e-9 * big).collect();
        let mut xtnu = vec![0.0; d];
        sparse::apply_t(&self.x.at, n, d, &s.nu, &mut xtnu);
        let off = (0..d).filter(|i| !support.contains(i)).fold(0.0f64, |m, i| m.max(xtnu[i].abs()));
        let cols = Mat::from_fn(n, support.len(), |r, c| self.x.get(r, support[c]));
        let k = support.len();
        let mut gram = cols.t().times(&cols).at;
        let independent = k <= n && (k == 0 || linalg::solve(&mut gram, &mut vec![0.0; k], k).is_some());
        Some(LeastSum { beta, unique: (off < 1.0 - 1e-7 && independent).then_some(true), ties: Vec::new() })
    }

    /// Every exact fit of least Σ|βᵢ| among those that use at most n inputs, found by
    /// solving for every choice of n inputs (each exact fit counted once: two that differ
    /// by no more than rounding are one). None if no choice fits. For small sizes only:
    /// d choose n systems of n equations.
    pub fn least_sum_by_search(&self) -> Option<Vec<Vec<f64>>> {
        let (n, d) = (self.points(), self.inputs());
        if n == 0 || n > d {
            return None;
        }
        let scale = 1.0 + sparse::norm2(&self.y);
        let mut best = f64::INFINITY;
        let mut found: Vec<Vec<f64>> = Vec::new();
        let mut pick: Vec<usize> = (0..n).collect();
        loop {
            let mut m: Vec<f64> = (0..n).flat_map(|r| pick.iter().map(move |&c| (r, c))).map(|(r, c)| self.x.get(r, c)).collect();
            let mut y = self.y.clone();
            if let Some(b) = linalg::solve(&mut m, &mut y, n) {
                let mut beta = vec![0.0; d];
                for (k, &c) in pick.iter().enumerate() {
                    beta[c] = b[k];
                }
                // (an exact fit to rounding, whatever the conditioning)
                if beta.iter().all(|v| v.is_finite()) && sparse::norm2(&self.residual(&beta)) <= 1e-9 * scale {
                    let sum = size_sum(&beta);
                    let tol = 1e-9 * (1.0 + best.min(sum));
                    if sum < best - tol {
                        best = sum;
                        found = vec![beta];
                    } else if sum <= best + tol && !found.iter().any(|f| distance(f, &beta) <= 1e-8 * scale) {
                        found.push(beta);
                    }
                }
            }
            // the next choice, in order
            let Some(i) = (0..n).rev().find(|&i| pick[i] < d - n + i) else { break };
            pick[i] += 1;
            for j in i + 1..n {
                pick[j] = pick[j - 1] + 1;
            }
        }
        (!found.is_empty()).then_some(found)
    }

    /// The rate of the products under gradient flow, input by input: with δᵢ = w₁ᵢ² − w₂ᵢ²
    /// fixed (the flow keeps it), w₁ᵢ² + w₂ᵢ² = √(δᵢ² + 4βᵢ²), and
    ///
    ///   β̇ᵢ = ẇ₁ᵢw₂ᵢ + w₁ᵢẇ₂ᵢ = −(w₁ᵢ² + w₂ᵢ²)·gᵢ = −√(δᵢ² + 4βᵢ²)·gᵢ.
    ///
    /// Each weight learns at a speed set by its own size: about δ for |β| ≪ δ, about 2|β|
    /// for |β| ≫ δ.
    pub fn flow_rate(&self, kept: &[f64], beta: &[f64]) -> Vec<f64> {
        let g = self.gradient(beta);
        g.iter().zip(beta).zip(kept).map(|((g, b), k)| -(k * k + 4.0 * b * b).sqrt() * g).collect()
    }

    /// One step of Dormand and Prince's method (fifth order, with a fourth-order result
    /// beside it) of the flow of the products, of length `dt`, from `beta` where the rate
    /// is `rate`: the products after it, the rate there (the first stage of the next step),
    /// and the size of the error estimate as a share of what is allowed (at most 1: the
    /// step is good).
    fn dp_step(&self, kept: &[f64], beta: &[f64], rate: &[f64], dt: f64) -> (Vec<f64>, Vec<f64>, f64) {
        const A: [[f64; 6]; 6] = [
            [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
            [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
            [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0],
            [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0],
            [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
        ];
        // (the fifth-order weights less the fourth-order ones)
        const E: [f64; 7] = [71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0];
        let d = beta.len();
        let mut k: Vec<Vec<f64>> = Vec::with_capacity(7);
        k.push(if rate.len() == d { rate.to_vec() } else { self.flow_rate(kept, beta) });
        let mut next = beta.to_vec();
        for row in A.iter() {
            let s = k.len();
            next = (0..d).map(|i| beta[i] + dt * (0..s).map(|j| row[j] * k[j][i]).sum::<f64>()).collect();
            k.push(self.flow_rate(kept, &next));
        }
        // (the last stage is at the new point: the step's result, and the next step's first rate)
        let err = (0..d).fold(0.0f64, |m, i| {
            let e = dt * (0..7).map(|j| E[j] * k[j][i]).sum::<f64>();
            let allowed = FLOW_ATOL + FLOW_RTOL * beta[i].abs().max(next[i].abs());
            m.max(e.abs() / allowed)
        });
        let last = k.pop().unwrap_or_default();
        (next, last, err)
    }

    /// Gradient flow of the products onward from `f` to time `goal` (landing on it exactly),
    /// each input keeping its δᵢ, in steps of Dormand and Prince's method whose length is
    /// chosen to keep each step's error under about 1e-10 of the products' size: at most
    /// `most` steps (tried or taken). Says how many it took; `f.t` says where it got (short
    /// of `goal` if the steps ran out, or if the numbers stopped being finite).
    pub fn flow_to(&self, kept: &[f64], f: &mut Flowing, goal: f64, most: usize) -> usize {
        let mut steps = 0;
        if f.rate.len() != f.beta.len() {
            f.rate = self.flow_rate(kept, &f.beta);
        }
        if !(f.dt > 0.0 && f.dt.is_finite()) {
            // (a first try: a hundredth over the rate's size, at most a hundredth of the time)
            let speed = f.rate.iter().fold(0.0f64, |m, r| m.max(r.abs())) / (1e-12 + f.beta.iter().fold(0.0f64, |m, b| m.max(b.abs())));
            f.dt = (0.01 / speed.max(1e-9)).min(0.01 * (goal - f.t).abs().max(1e-6)).max(1e-9);
        }
        while f.t < goal && steps < most {
            let dt = f.dt.min(goal - f.t);
            let (next, rate, err) = self.dp_step(kept, &f.beta, &f.rate, dt);
            steps += 1;
            let ok = err.is_finite() && next.iter().all(|v| v.is_finite());
            if !ok {
                f.dt *= 0.1;
                if f.dt < 1e-12 {
                    break;
                }
                continue;
            }
            // the next length to try, from this one's error (a fifth power)
            let grow = if err > 0.0 { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) } else { 5.0 };
            if err <= 1.0 {
                f.beta = next;
                f.rate = rate;
                f.t = if dt >= goal - f.t { goal } else { f.t + dt };
                // (a step cut short to land on the goal does not set the next one's length)
                if dt == f.dt || grow < 1.0 {
                    f.dt = dt * grow;
                }
            } else {
                f.dt = dt * grow;
            }
        }
        steps
    }

    /// Gradient flow of the products for a time t ≥ 0 from `beta`, each input keeping its
    /// δᵢ ([`Problem::flow_to`]): where it got, the time covered (t unless the steps ran
    /// out), and the steps taken.
    pub fn flow_for(&self, kept: &[f64], beta: &[f64], t: f64, most: usize) -> (Vec<f64>, f64, usize) {
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let mut f = Flowing::new(beta);
        let steps = self.flow_to(kept, &mut f, t, most);
        (f.beta, f.t, steps)
    }

    /// How long gradient flow from `beta` (each input keeping its δᵢ) takes to bring the
    /// loss down to `level`: the crossing found within the step that makes it, by halving
    /// that step (the loss falls all the way along the flow). Some(0) if it is there
    /// already; None if it is not there by time `t_most` or within `most` steps.
    pub fn flow_time_to(&self, kept: &[f64], beta: &[f64], level: f64, t_most: f64, most: usize) -> Option<f64> {
        let mut f = Flowing::new(beta);
        if self.loss(&f.beta) <= level {
            return Some(0.0);
        }
        f.rate = self.flow_rate(kept, &f.beta);
        let mut steps = 0;
        while steps < most && f.t < t_most {
            // (one accepted step at a time)
            let was = f.clone();
            steps += self.flow_to(kept, &mut f, t_most, 1);
            if f.t == was.t {
                if f.dt < 1e-12 {
                    return None;
                }
                continue;
            }
            if self.loss(&f.beta) <= level {
                // (within this step: halve it, from where it began)
                let dt = f.t - was.t;
                let (mut lo, mut hi) = (0.0, dt);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    let (at, _, _) = self.dp_step(kept, &was.beta, &was.rate, mid);
                    if self.loss(&at) <= level {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(was.t + 0.5 * (lo + hi));
            }
        }
        None
    }

    /// Where gradient flow from `from`, each input keeping its δᵢ = `kept[i]`, ends: the
    /// limit as time goes on (it is approached, never reached).
    ///
    /// Along the flow ½·arcsinh(2βᵢ/|δᵢ|) changes at the rate −gᵢ = −(Xᵀr)ᵢ/n, so its change
    /// is always (Xᵀν)ᵢ for some ν (ν = −∫r dt/n): βᵢ = (|δᵢ|/2)·sinh(2(Xᵀν)ᵢ + cᵢ), cᵢ =
    /// arcsinh(2βᵢ(0)/|δᵢ|) (for δᵢ = 0, βᵢ = βᵢ(0)·e^{2 sgn(βᵢ(0)) (Xᵀν)ᵢ}). Where it
    /// ends, Xβ = y as well: so it ends at the exact fit of least Σᵢ (q(βᵢ) − cᵢβᵢ/2)
    /// ([`potential`]; from the scene's start every cᵢ is 0). The ν is found by Newton's
    /// method on the convex function whose gradient is Xβ(ν) − y, with a line search.
    /// None if nothing fits exactly, or the method does not settle.
    pub fn flow_end(&self, kept: &[f64], from: &[f64]) -> Option<Vec<f64>> {
        let (n, d) = (self.points(), self.inputs());
        if kept.len() < d || from.len() < d {
            return None;
        }
        let shift: Vec<f64> = (0..d).map(|i| if kept[i] != 0.0 { (2.0 * from[i] / kept[i].abs()).asinh() } else { 0.0 }).collect();
        // each input's β, dβ/dz and the part of the convex function, at z
        let input = |i: usize, z: f64| -> (f64, f64, f64) {
            let a = kept[i].abs();
            if a > 0.0 {
                let s = 2.0 * z + shift[i];
                (0.5 * a * s.sinh(), a * s.cosh(), 0.25 * a * s.cosh())
            } else {
                let b0 = from[i];
                let e = (2.0 * b0.signum() * z).exp();
                (b0 * e, 2.0 * b0.abs() * e, 0.5 * b0.abs() * e)
            }
        };
        let z_of = |nu: &[f64]| -> Vec<f64> { (0..d).map(|i| (0..n).map(|k| self.x.get(k, i) * nu[k]).sum()).collect() };
        let value = |nu: &[f64]| -> f64 {
            let z = z_of(nu);
            (0..d).map(|i| input(i, z[i]).2).sum::<f64>() - nu.iter().zip(&self.y).map(|(a, b)| a * b).sum::<f64>()
        };
        let mut nu = vec![0.0; n];
        let scale = 1.0 + sparse::norm2(&self.y);
        for _ in 0..200 {
            let z = z_of(&nu);
            let parts: Vec<(f64, f64, f64)> = (0..d).map(|i| input(i, z[i])).collect();
            let beta: Vec<f64> = parts.iter().map(|p| p.0).collect();
            let grad = self.residual(&beta);
            if !grad.iter().all(|v| v.is_finite()) {
                return None;
            }
            if sparse::norm2(&grad) <= 1e-12 * scale {
                return Some(beta);
            }
            let mut h: Vec<f64> = (0..n * n).map(|ab| (0..d).map(|i| self.x.get(ab / n, i) * parts[i].1 * self.x.get(ab % n, i)).sum()).collect();
            let mut rhs = grad.clone();
            let step = linalg::solve(&mut h, &mut rhs, n)?;
            // (a whole step that brings the fit closer is taken as it is: near the end the
            // fall in the convex function is lost in its rounding, while the fit is not)
            let full: Vec<f64> = nu.iter().zip(&step).map(|(a, s)| a - s).collect();
            let z = z_of(&full);
            let miss = sparse::norm2(&self.residual(&(0..d).map(|i| input(i, z[i]).0).collect::<Vec<f64>>()));
            if miss.is_finite() && miss < sparse::norm2(&grad) {
                nu = full;
                continue;
            }
            let slope: f64 = grad.iter().zip(&step).map(|(a, b)| a * b).sum();
            let now = value(&nu);
            let mut t = 0.5;
            loop {
                let next: Vec<f64> = nu.iter().zip(&step).map(|(a, s)| a - t * s).collect();
                let v = value(&next);
                if v.is_finite() && v <= now - 0.25 * t * slope {
                    nu = next;
                    break;
                }
                t *= 0.5;
                if t < 1e-14 {
                    // (no step lowers it: as low as rounding lets it go)
                    let z = z_of(&nu);
                    let beta: Vec<f64> = (0..d).map(|i| input(i, z[i]).0).collect();
                    return (sparse::norm2(&self.residual(&beta)) <= 1e-9 * scale).then_some(beta);
                }
            }
        }
        let z = z_of(&nu);
        let beta: Vec<f64> = (0..d).map(|i| input(i, z[i]).0).collect();
        (sparse::norm2(&self.residual(&beta)) <= 1e-9 * scale).then_some(beta)
    }

    /// Where gradient descent with step `eta` goes on to from the weights `w`, once its
    /// gradient is small there: where the flow from w ends with each δᵢ frozen at its value
    /// at w ([`Problem::flow_end`]), with the weights there. None if there is no such end,
    /// or if it is too sharp a place for descent to rest at (ηS ≥ 2).
    ///
    /// A step changes zᵢ = ½·arcsinh(2βᵢ/δᵢ) by −artanh(ηgᵢ) and multiplies δᵢ by
    /// 1 − η²gᵢ² ([`Problem::step`]). Once every |ηgᵢ| is small the first is −ηgᵢ up to
    /// (ηgᵢ)³, a change that is always Xᵀ times something, as the flow's is; and the second
    /// is 1 up to η²gᵢ². So descent ends where this flow does, up to Σ η²gᵢ² over the steps
    /// still to come: the tests measure how near against long runs of descent.
    pub fn descent_end(&self, w: &Weights, eta: f64) -> Option<Weights> {
        let kept = w.kept();
        let end = self.flow_end(&kept, &w.beta())?;
        let (w1, w2) = end.iter().zip(&kept).map(|(b, k)| weights_of(*b, *k)).unzip();
        let at = Weights { w1, w2 };
        (eta * self.fit_sharpness(&at) < 2.0).then_some(at)
    }
}

/// d choose n, or more than [`SEARCH_MOST`] (saturating).
pub fn choices(d: usize, n: usize) -> usize {
    if n > d {
        return 0;
    }
    let n = n.min(d - n);
    let mut c: u128 = 1;
    for i in 0..n {
        c = c * (d - i) as u128 / (i + 1) as u128;
        if c > 1_000_000 {
            return usize::MAX;
        }
    }
    c as usize
}

/// The most inputs and data points [`draw`] makes.
pub const MOST: usize = 24;

/// The scene's data: X (n × d) with independent standard normal entries; a truth β* with
/// `m` of its d weights in use, each of size between 0.5 and 1.5 and of either sign, the
/// rest 0; and y = Xβ* + σε, ε standard normal. Drawn from one table of MOST × MOST
/// entries (and MOST of everything else) for the seed, of which the first n rows and d
/// columns are taken, so that a change of n, d, m or σ keeps whatever it can: the inputs
/// in use are the m of the first d with the highest of a draw of priorities. Returns the
/// problem and β*.
pub fn draw(d: usize, n: usize, m: usize, seed: u64, noise: f64) -> (Problem, Vec<f64>) {
    let (d, n) = (d.min(MOST), n.min(MOST));
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(17));
    let table: Vec<f64> = (0..MOST * MOST).map(|_| rng.normal() as f64).collect();
    let errors: Vec<f64> = (0..MOST).map(|_| rng.normal() as f64).collect();
    let priority: Vec<f64> = (0..MOST).map(|_| rng.f32() as f64).collect();
    let sizes: Vec<f64> = (0..MOST).map(|_| 0.5 + rng.f32() as f64).collect();
    let signs: Vec<f64> = (0..MOST).map(|_| if rng.bool(0.5) { 1.0 } else { -1.0 }).collect();
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|a, b| priority[*b].total_cmp(&priority[*a]));
    let mut truth = vec![0.0; d];
    for &i in order.iter().take(m.min(d)) {
        truth[i] = signs[i] * sizes[i];
    }
    let x = Mat::from_fn(n, d, |r, c| table[r * MOST + c]);
    let noise = if noise.is_finite() { noise } else { 0.0 };
    let mut p = Problem::new(x, vec![0.0; n]);
    p.y = p.predict(&truth).iter().zip(&errors).map(|(f, e)| f + noise * e).collect();
    (p, truth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::product::Pair;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The flow of the products by fixed Runge–Kutta steps (fourth order) of length `dt`:
    /// the independent check on [`Problem::flow_for`].
    fn fixed_flow(p: &Problem, kept: &[f64], beta: &[f64], t: f64, dt: f64) -> Vec<f64> {
        let along = |b: &[f64], k: &[f64], s: f64| -> Vec<f64> { b.iter().zip(k).map(|(b, k)| b + s * k).collect() };
        let n = (t / dt).ceil().max(1.0) as usize;
        let h = t / n as f64;
        let mut b = beta.to_vec();
        for _ in 0..n {
            let k1 = p.flow_rate(kept, &b);
            let k2 = p.flow_rate(kept, &along(&b, &k1, 0.5 * h));
            let k3 = p.flow_rate(kept, &along(&b, &k2, 0.5 * h));
            let k4 = p.flow_rate(kept, &along(&b, &k3, h));
            b = (0..b.len()).map(|i| b[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])).collect();
        }
        b
    }

    /// The adaptive flow agrees with fixed steps far shorter than its own, from starts of
    /// every size, early and late.
    #[test]
    fn the_flow_by_adaptive_steps_is_the_flow_by_short_fixed_ones() {
        for (p, _) in [draw(12, 5, 2, 2, 0.0), draw(6, 3, 3, 7, 0.2), draw(24, 10, 4, 3, 0.0)] {
            let d = p.inputs();
            for alpha in [3.0, 0.3, 1e-4] {
                let kept = vec![alpha * alpha; d];
                // (the fixed steps carried on from one time to the next)
                let (mut b, mut was) = (vec![0.0; d], 0.0);
                // (a large start is over sooner, and its fixed steps are the shortest)
                let times = if alpha > 1.0 { [0.2, 1.0, 4.0] } else { [0.7, 6.0, 40.0] };
                for t in times {
                    let (a, done, _) = p.flow_for(&kept, &vec![0.0; d], t, 10_000_000);
                    b = fixed_flow(&p, &kept, &b, t - was, 0.004 / (1.0 + alpha * alpha * p.top()));
                    was = t;
                    assert!(done == t && distance(&a, &b) < 1e-7 * (1.0 + length(&b)), "{d} {alpha} {t}: {}", distance(&a, &b));
                }
            }
        }
    }

    /// Gradient flow in the weights themselves, by many short Runge–Kutta steps: what the
    /// flow of the products is checked against.
    fn weight_flow(p: &Problem, w: &Weights, t: f64, steps: usize) -> Weights {
        let dt = t / steps as f64;
        let down = |w: &Weights| {
            let (a, b) = p.weight_gradient(w);
            (a.iter().map(|v| -v).collect::<Vec<f64>>(), b.iter().map(|v| -v).collect::<Vec<f64>>())
        };
        let along = |w: &Weights, k: &(Vec<f64>, Vec<f64>), s: f64| Weights {
            w1: w.w1.iter().zip(&k.0).map(|(a, b)| a + s * b).collect(),
            w2: w.w2.iter().zip(&k.1).map(|(a, b)| a + s * b).collect(),
        };
        let mut w = w.clone();
        for _ in 0..steps {
            let k1 = down(&w);
            let k2 = down(&along(&w, &k1, 0.5 * dt));
            let k3 = down(&along(&w, &k2, 0.5 * dt));
            let k4 = down(&along(&w, &k3, dt));
            let d = w.w1.len();
            w = Weights {
                w1: (0..d).map(|i| w.w1[i] + dt / 6.0 * (k1.0[i] + 2.0 * k2.0[i] + 2.0 * k3.0[i] + k4.0[i])).collect(),
                w2: (0..d).map(|i| w.w2[i] + dt / 6.0 * (k1.1[i] + 2.0 * k2.1[i] + 2.0 * k3.1[i] + k4.1[i])).collect(),
            };
        }
        w
    }

    fn examples() -> Vec<(Problem, Vec<f64>)> {
        vec![draw(12, 5, 2, 1, 0.0), draw(6, 3, 3, 7, 0.2), draw(2, 1, 1, 3, 0.0), draw(8, 8, 8, 4, 0.1), draw(20, 6, 2, 9, 0.0)]
    }

    #[test]
    fn the_gradient_and_the_hessian_are_the_derivatives() {
        let mut rng = Rng::new(2);
        for (p, _) in examples() {
            let d = p.inputs();
            let w = Weights { w1: (0..d).map(|_| rng.normal() as f64).collect(), w2: (0..d).map(|_| rng.normal() as f64).collect() };
            let loss = |w: &Weights| p.loss(&w.beta());
            let (g1, g2) = p.weight_gradient(&w);
            let h = p.hessian(&w);
            let e = 1e-6;
            for j in 0..2 * d {
                let nudge = |s: f64| {
                    let mut v = w.clone();
                    if j < d {
                        v.w1[j] += s;
                    } else {
                        v.w2[j - d] += s;
                    }
                    v
                };
                let fd = (loss(&nudge(e)) - loss(&nudge(-e))) / (2.0 * e);
                let g = if j < d { g1[j] } else { g2[j - d] };
                assert!(close(fd, g, 1e-6 * (1.0 + g.abs())), "{j}: {fd} {g}");
                // a column of the Hessian is the change of the gradient
                let (a1, a2) = p.weight_gradient(&nudge(e));
                let (b1, b2) = p.weight_gradient(&nudge(-e));
                for i in 0..2 * d {
                    let fd = if i < d { (a1[i] - b1[i]) / (2.0 * e) } else { (a2[i - d] - b2[i - d]) / (2.0 * e) };
                    assert!(close(fd, h.get(i, j), 1e-5 * (1.0 + fd.abs())), "{i} {j}: {fd} {}", h.get(i, j));
                }
            }
            // the gradient in β: the loss along a direction
            let beta = w.beta();
            let g = p.gradient(&beta);
            let dir: Vec<f64> = (0..d).map(|_| rng.normal() as f64).collect();
            let at = |s: f64| p.loss(&beta.iter().zip(&dir).map(|(b, v)| b + s * v).collect::<Vec<f64>>());
            let fd = (at(e) - at(-e)) / (2.0 * e);
            let exact: f64 = g.iter().zip(&dir).map(|(a, b)| a * b).sum();
            assert!(close(fd, exact, 1e-6 * (1.0 + exact.abs())));
        }
    }

    /// The flow keeps every δᵢ, and the products of the flow in the weights obey the law
    /// β̇ᵢ = −√(δᵢ² + 4βᵢ²)·gᵢ: the two integrated side by side agree.
    #[test]
    fn the_flow_keeps_each_imbalance_and_the_products_follow_their_own_law() {
        for (p, _) in examples() {
            for alpha in [1.5, 0.3, 0.05] {
                let (mut w, mut was) = (Weights::start(p.inputs(), alpha), 0.0);
                for t in [0.5, 3.0, 12.0] {
                    // (carried on from one time to the next, about 3 000 steps to a unit of time)
                    w = weight_flow(&p, &w, t - was, (3000.0 * (t - was)) as usize);
                    was = t;
                    assert!(w.kept().iter().all(|k| close(*k, alpha * alpha, 1e-10)), "{:?}", w.kept());
                    let kept = vec![alpha * alpha; p.inputs()];
                    let (b, done, _) = p.flow_for(&kept, &vec![0.0; p.inputs()], t, 1_000_000);
                    assert_eq!(done, t);
                    let wb = w.beta();
                    assert!(distance(&b, &wb) < 1e-7 * (1.0 + length(&wb)), "{alpha} {t}: {}", distance(&b, &wb));
                    // and the weights are those with this product and this imbalance
                    for i in 0..p.inputs() {
                        let (a, c) = weights_of(b[i], alpha * alpha);
                        assert!(close(a, w.w1[i], 1e-6) && close(c, w.w2[i], 1e-6));
                    }
                }
            }
        }
        for (beta, kept) in [(0.7, 0.04), (-2.0, 1e-8), (0.0, 1.0), (0.3, -0.5), (-1.0, 0.0)] {
            let (a, b) = weights_of(beta, kept);
            assert!(close(a * b, beta, 1e-12) && close(a * a - b * b, kept, 1e-12) && close(a * a + b * b, (kept * kept + 4.0 * beta * beta).sqrt(), 1e-12));
        }
    }

    /// A step multiplies each δᵢ by exactly 1 − η²gᵢ²; and from the scene's start, while
    /// every |ηgᵢ| < 1, β after K steps is (δᵢ/2)·sinh(−2Σₖ artanh(ηgᵢ,ₖ)) with δᵢ where it
    /// is then: the same form as the flow's end, with a sum of artanh in place of Xᵀν.
    #[test]
    fn a_step_multiplies_each_imbalance_and_descent_has_a_form_of_its_own() {
        for (p, _) in examples() {
            let d = p.inputs();
            for (alpha, eta) in [(1.0, 0.05), (0.1, 0.2), (0.01, 0.3)] {
                let mut w = Weights::start(d, alpha);
                let mut sums = vec![0.0; d];
                for _ in 0..300 {
                    let g = p.gradient(&w.beta());
                    let before = w.kept();
                    let next = p.step(&w, eta);
                    for i in 0..d {
                        assert!(close(next.kept()[i], before[i] * (1.0 - eta * eta * g[i] * g[i]), 1e-13 * (1.0 + before[i].abs())));
                        assert!((eta * g[i]).abs() < 1.0);
                        sums[i] += (eta * g[i]).atanh();
                    }
                    w = next;
                    let (b, k) = (w.beta(), w.kept());
                    for i in 0..d {
                        let grow = (-2.0 * sums[i]).sinh();
                        let form = 0.5 * k[i] * grow;
                        // (δ = w₁² − w₂² is a difference of two nearly equal numbers once δ has
                        // shrunk: its rounding, ~1e-16·(w₁² + w₂²), times the growth)
                        let rounding = 1e-15 * (w.w1[i] * w.w1[i] + w.w2[i] * w.w2[i]) * grow.abs();
                        assert!(close(form, b[i], 1e-9 * (1.0 + b[i].abs()) + rounding), "{i}: {form} {}", b[i]);
                    }
                }
            }
        }
    }

    /// Where descent ends, worked out from where it is once its loss is under a millionth
    /// of the start's, is where descent run on for a long time gets to; and it is not where
    /// the flow from the start ends. A place too sharp to rest at is no end.
    #[test]
    fn descent_ends_where_the_flow_with_its_late_imbalances_ends() {
        let cases =
            [(draw(12, 5, 2, 1, 0.0), 0.5, 0.1), (draw(6, 3, 3, 7, 0.2), 1.0, 0.05), (draw(20, 6, 2, 9, 0.0), 0.3, 0.2), (draw(2, 1, 1, 3, 0.0), 0.2, 0.3)];
        for ((p, _), alpha, eta) in cases {
            let d = p.inputs();
            let level = 1e-6 * p.loss(&vec![0.0; d]);
            let mut w = Weights::start(d, alpha);
            let mut k = 0;
            while p.loss(&w.beta()) > level && k < 100_000 {
                w = p.step(&w, eta);
                k += 1;
            }
            let end = p.descent_end(&w, eta).expect("an end");
            assert!(sparse::norm2(&p.residual(&end.beta())) < 1e-10 && close(end.beta()[0], end.w1[0] * end.w2[0], 1e-15));
            for _ in 0..100_000 {
                w = p.step(&w, eta);
            }
            let gap = distance(&w.beta(), &end.beta());
            let flow = p.flow_end(&vec![alpha * alpha; d], &vec![0.0; d]).expect("an end");
            assert!(gap < 1e-7 && distance(&end.beta(), &flow) > 1e3 * gap, "{d} {alpha} {eta}: {gap} {}", distance(&end.beta(), &flow));
            // (with a step too long for the sharpness there, none)
            let s = p.fit_sharpness(&end);
            assert!(p.descent_end(&w, 2.0 / s * 0.999).is_some() && p.descent_end(&w, 2.0 / s * 1.001).is_none());
        }
    }

    /// Where the flow ends, by Newton's method, is where the flow integrated for a long
    /// time is; and it is the exact fit of least Σq: every exact fit near it has a larger
    /// sum, and the gradient of the sum there is a combination of the rows of X.
    #[test]
    fn the_flow_ends_where_newton_says_at_the_fit_of_least_sum_of_q() {
        let mut rng = Rng::new(11);
        for (p, _) in examples() {
            let d = p.inputs();
            for alpha in [2.0, 0.8, 0.3, 0.03] {
                let kept = vec![alpha * alpha; d];
                let end = p.flow_end(&kept, &vec![0.0; d]).expect("an end");
                assert!(sparse::norm2(&p.residual(&end)) < 1e-10);
                // the flow closes in on it (for a small start slowly at the last: the inputs
                // not in use move at a speed of about α²)
                let gaps: Vec<f64> = [50.0, 100.0, 200.0].iter().map(|t| distance(&p.flow_for(&kept, &vec![0.0; d], *t, 10_000_000).0, &end)).collect();
                assert!(gaps[2] <= gaps[1] + 1e-10 && gaps[1] <= gaps[0] + 1e-10, "{alpha}: {gaps:?}");
                // (with as many data as inputs the one fit is reached slowly: X is far from
                // having its columns at right angles)
                if alpha >= 0.8 && p.points() < d {
                    assert!(gaps[2] < 1e-7, "{alpha}: {gaps:?}");
                }
                // nothing near it that fits has a smaller Σq
                let q = |b: &[f64]| b.iter().map(|v| potential(*v, alpha * alpha)).sum::<f64>();
                let null = null_directions(&p);
                for _ in 0..50 {
                    let mut other = end.clone();
                    for v in &null {
                        let s = 0.3 * rng.normal() as f64;
                        other.iter_mut().zip(v).for_each(|(o, v)| *o += s * v);
                    }
                    assert!(sparse::norm2(&p.residual(&other)) < 1e-9);
                    assert!(q(&other) >= q(&end) - 1e-12);
                }
                // q′(βᵢ) = (Xᵀν)ᵢ: its part off the rows of X is nothing
                let slope: Vec<f64> = end.iter().map(|b| potential_slope(*b, alpha * alpha)).collect();
                for v in &null {
                    let off: f64 = slope.iter().zip(v).map(|(a, b)| a * b).sum();
                    assert!(off.abs() < 1e-9, "{off}");
                }
            }
        }
        // from a start of its own: the end of a flow from somewhere along the way is the
        // same end
        let (p, _) = draw(10, 4, 2, 5, 0.0);
        let kept = vec![0.09; 10];
        let (mid, _, _) = p.flow_for(&kept, &[0.0; 10], 2.0, 1_000_000);
        let a = p.flow_end(&kept, &[0.0; 10]).expect("end");
        let b = p.flow_end(&kept, &mid).expect("end");
        assert!(distance(&a, &b) < 1e-9);
    }

    /// An orthonormal basis of the directions β can move in and still fit (the null space
    /// of X), from the SVD of X.
    fn null_directions(p: &Problem) -> Vec<Vec<f64>> {
        let (n, d) = (p.points(), p.inputs());
        // (the SVD of the d × n transpose: its first n columns of U span the rows of X)
        let svd = p.x.t().svd();
        let mut basis: Vec<Vec<f64>> = (0..n.min(d)).map(|k| svd.u.column(k)).collect();
        let mut out = Vec::new();
        for j in 0..d {
            let mut v = vec![0.0; d];
            v[j] = 1.0;
            for b in basis.iter() {
                let s: f64 = v.iter().zip(b).map(|(a, c)| a * c).sum();
                v.iter_mut().zip(b).for_each(|(a, c)| *a -= s * c);
            }
            let len = length(&v);
            if len > 1e-6 {
                v.iter_mut().for_each(|a| *a /= len);
                basis.push(v.clone());
                out.push(v);
            }
        }
        out
    }

    /// q′ is q's slope; q is about b²/(2a) for a large start and about |b|·ln(1/√a) for a
    /// small one (their ratio tends to 1).
    #[test]
    fn the_potential_and_its_two_ends() {
        for kept in [9.0, 1.0, 1e-2, 1e-8] {
            for b in [-2.0, -0.3, 0.0, 0.01, 1.5] {
                let e = 1e-6;
                let fd = (potential(b + e, kept) - potential(b - e, kept)) / (2.0 * e);
                assert!(close(fd, potential_slope(b, kept), 1e-6), "{kept} {b}");
                assert!(potential(b, kept) >= 0.0);
            }
        }
        // a large start: like b²/(2a)
        for b in [0.1, 0.5, 1.0] {
            let a = 1e4;
            assert!(close(potential(b, a) / (b * b / (2.0 * a)), 1.0, 1e-6));
        }
        // a small one: like |b|·ln(1/√a), the ratio nearer 1 the smaller the start
        let ratio = |a: f64| potential(1.3, a) / (1.3 * (1.0 / a.sqrt()).ln());
        let r: Vec<f64> = [1e-4, 1e-8, 1e-16, 1e-32].iter().map(|a| ratio(*a)).collect();
        assert!(r.windows(2).all(|w| (w[1] - 1.0).abs() < (w[0] - 1.0).abs()) && (r[3] - 1.0).abs() < 0.03, "{r:?}");
    }

    /// The shortest fit fits, and is at right angles to every way of moving along the
    /// fits; the least sum found by the homotopy has the sum the search finds, and the
    /// search finds a tie where there is one.
    #[test]
    fn the_shortest_fit_and_the_fit_of_least_sum() {
        for (p, _) in examples() {
            let s = p.smallest().expect("shortest");
            assert!(sparse::norm2(&p.residual(&s)) < 1e-10);
            for v in null_directions(&p) {
                assert!(s.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>().abs() < 1e-10);
            }
        }
        for (d, n, m, seed) in [(12, 5, 2, 1), (10, 4, 4, 2), (9, 3, 1, 3), (14, 6, 3, 4), (8, 2, 8, 5)] {
            let (p, _) = draw(d, n, m, seed, 0.0);
            let search = p.least_sum_by_search().expect("search");
            let s = sparse::basis_pursuit(&p.x.at, n, d, &p.y).expect("homotopy");
            assert!(close(size_sum(&search[0]), size_sum(&s.x), 1e-9), "{d} {n}");
            if search.len() == 1 {
                assert!(distance(&search[0], &s.x) < 1e-8);
            }
            // (what the scene's method says is never contradicted by the search)
            let ls = p.least_sum().expect("least sum");
            match ls.unique {
                Some(u) => assert_eq!(u, search.len() == 1, "{d} {n}"),
                None => assert!(ls.ties.is_empty() && choices(d, n) > SEARCH_MOST),
            }
            assert!(close(size_sum(&ls.beta), size_sum(&search[0]), 1e-9));
        }
        // a tie: one equation, two weights with |x₁| = |x₂|: the two corners
        let p = Problem::new(Mat::from_rows(&[&[1.0, -1.0]]), vec![1.0]);
        let ls = p.least_sum().expect("least sum");
        assert!(ls.unique == Some(false) && ls.ties.len() == 2);
        assert!(ls.ties.iter().any(|t| close(t[0], 1.0, 1e-12) && t[1] == 0.0) && ls.ties.iter().any(|t| t[0] == 0.0 && close(t[1], -1.0, 1e-12)));
        // a column of zeros: that weight is 0 in both answers
        let p = Problem::new(Mat::from_rows(&[&[0.0, 2.0]]), vec![1.0]);
        let ls = p.least_sum().expect("least sum");
        assert!(ls.unique == Some(true) && ls.beta == vec![0.0, 0.5] && p.smallest().expect("shortest") == vec![0.0, 0.5]);
        // the certificate where there are too many choices to try, against the homotopy
        let (p, _) = draw(24, 10, 3, 6, 0.0);
        assert!(choices(24, 10) > SEARCH_MOST);
        let ls = p.least_sum().expect("least sum");
        assert!(ls.ties.is_empty() && sparse::norm2(&p.residual(&ls.beta)) < 1e-9);
        assert_eq!(choices(12, 5), 792);
        assert_eq!(choices(5, 6), 0);
    }

    /// A large start ends near the shortest fit, a small one near the fit of least sum,
    /// nearer the further the start goes either way.
    #[test]
    fn a_large_start_ends_at_the_shortest_fit_and_a_small_one_at_the_least_sum() {
        for (d, n, m, seed) in [(12, 5, 2, 1), (10, 4, 4, 2), (9, 3, 1, 3)] {
            let (p, _) = draw(d, n, m, seed, 0.0);
            let short = p.smallest().expect("shortest");
            let least = p.least_sum().expect("least sum");
            assert_eq!(least.unique, Some(true));
            let end = |alpha: f64| p.flow_end(&vec![alpha * alpha; d], &vec![0.0; d]).expect("end");
            let to_short: Vec<f64> = [1.0, 3.0, 10.0, 30.0].iter().map(|a| distance(&end(*a), &short)).collect();
            assert!(to_short.windows(2).all(|w| w[1] < w[0]) && to_short[3] < 1e-3, "{to_short:?}");
            let to_least: Vec<f64> = [0.1, 0.01, 1e-3, 1e-4].iter().map(|a| distance(&end(*a), &least.beta)).collect();
            // (how fast depends on the data: for the first, from 0.47 to 0.11)
            assert!(to_least.windows(2).all(|w| w[1] < w[0]) && to_least[3] < 0.25 * to_least[0], "{d}: {to_least:?}");
        }
    }

    /// At an exact fit the sharpness is the largest eigenvalue of (1/n)·X diag(w₁² + w₂²)
    /// Xᵀ; and so, where the flow from a large start ends, about α² times the largest
    /// eigenvalue of XXᵀ/n.
    #[test]
    fn the_sharpness_at_an_exact_fit() {
        for (p, _) in examples() {
            let d = p.inputs();
            for alpha in [2.0, 0.4, 0.05] {
                let kept = vec![alpha * alpha; d];
                let end = p.flow_end(&kept, &vec![0.0; d]).expect("end");
                let (w1, w2): (Vec<f64>, Vec<f64>) = end.iter().map(|b| weights_of(*b, alpha * alpha)).unzip();
                let w = Weights { w1, w2 };
                assert!(close(p.sharpness(&w), p.fit_sharpness(&w), 1e-9 * (1.0 + p.sharpness(&w))), "{alpha}");
                // (w₁ᵢ² + w₂ᵢ² = √(α⁴ + 4βᵢ²) ≥ α²: at least α² times the largest eigenvalue of XXᵀ/n)
                assert!(p.fit_sharpness(&w) >= alpha * alpha * p.top() * (1.0 - 1e-12));
            }
            let w = Weights::start(d, 30.0);
            assert!(close(p.fit_sharpness(&w) / (900.0 * p.top()), 1.0, 1e-12));
        }
    }

    /// The sharpness by products with the Hessian is its largest eigenvalue; started from
    /// the direction it found, it comes back to it.
    #[test]
    fn the_sharpness_by_products_is_the_largest_eigenvalue() {
        let mut rng = Rng::new(4);
        for (p, _) in examples() {
            let d = p.inputs();
            for spread in [0.1, 1.0, 2.0] {
                let w = Weights { w1: (0..d).map(|_| spread * rng.normal() as f64).collect(), w2: (0..d).map(|_| spread * rng.normal() as f64).collect() };
                let exact = p.sharpness(&w);
                let (value, dir) = p.sharpest(&w, None, 20_000);
                assert!(close(value, exact, 1e-8 * (1.0 + exact.abs())), "{d} {spread}: {value} {exact}");
                let (again, _) = p.sharpest(&w, Some(&dir), 300);
                assert!(close(again, exact, 1e-8 * (1.0 + exact.abs())));
                // (and it is the Hessian's product)
                let h = p.hessian(&w);
                let (h1, h2) = p.hessian_times(&w, &dir[..d], &dir[d..]);
                for (i, hv) in h1.iter().chain(&h2).enumerate() {
                    let direct: f64 = (0..2 * d).map(|j| h.get(i, j) * dir[j]).sum();
                    assert!(close(*hv, direct, 1e-10 * (1.0 + direct.abs())));
                }
            }
        }
    }

    /// Started each time from the direction found at the point before, along a run of
    /// descent with a long step, it is the largest eigenvalue at every point.
    #[test]
    fn the_sharpness_followed_along_a_run_is_the_largest_eigenvalue() {
        let (p, _) = draw(12, 5, 2, 26, 0.0);
        for (alpha, eta) in [(1e-3, 0.4), (0.3, 0.1), (3.0, 0.02)] {
            let mut w = Weights::start(12, alpha);
            let mut dir: Option<Vec<f64>> = None;
            for k in 0..400 {
                let (s, v) = p.sharpest(&w, dir.as_deref(), 600);
                if k % 7 == 0 {
                    let exact = p.sharpness(&w);
                    assert!(close(s, exact, 1e-6 * (1.0 + exact.abs())), "{alpha} {eta} step {k}: {s} {exact}");
                }
                dir = Some(v);
                w = p.step(&w, eta);
            }
        }
    }

    /// When XᵀX/n is the identity the inputs do not interact: each input's two weights move
    /// as a `product::Pair` with slope (Xᵀy/n)ᵢ and scale 1, under the flow and under descent.
    #[test]
    fn with_inputs_that_do_not_interact_each_is_a_pair() {
        // four data points, two inputs: columns at right angles, each of mean square 1
        let x = Mat::from_rows(&[&[1.0, 1.0], &[1.0, -1.0], &[-1.0, 1.0], &[-1.0, -1.0]]);
        let p = Problem::new(x, vec![2.0, -0.4, 0.6, -1.0]);
        let k = p.gram();
        assert!(close(k.get(0, 0), 1.0, 1e-15) && close(k.get(1, 1), 1.0, 1e-15) && k.get(0, 1).abs() < 1e-15);
        let slopes: Vec<f64> = p.gradient(&[0.0, 0.0]).iter().map(|g| -g).collect();
        for alpha in [1.0, 0.1] {
            let kept = vec![alpha * alpha; 2];
            for t in [0.5, 2.0, 8.0] {
                let (b, _, _) = p.flow_for(&kept, &[0.0, 0.0], t, 1_000_000);
                for i in 0..2 {
                    let pair = Pair::new(slopes[i], 1.0).flow([alpha, 0.0], t);
                    assert!(close(pair[0] * pair[1], b[i], 1e-8), "{i} {t}: {} {}", pair[0] * pair[1], b[i]);
                }
            }
            let mut w = Weights::start(2, alpha);
            let mut pairs = [[alpha, 0.0]; 2];
            for _ in 0..100 {
                w = p.step(&w, 0.3);
                for i in 0..2 {
                    pairs[i] = Pair::new(slopes[i], 1.0).step(pairs[i], 0.3);
                    assert!(close(pairs[i][0], w.w1[i], 1e-12) && close(pairs[i][1], w.w2[i], 1e-12));
                }
            }
        }
    }

    /// The time to bring the loss down to a level is where the loss crosses it, to the
    /// accuracy of a far finer run.
    #[test]
    fn the_time_to_a_loss_is_where_it_crosses() {
        let (p, _) = draw(12, 5, 2, 1, 0.0);
        let d = 12;
        for alpha in [1.0, 0.1, 0.01] {
            let kept = vec![alpha * alpha; d];
            let level = 0.01 * p.loss(&vec![0.0; d]);
            let t = p.flow_time_to(&kept, &vec![0.0; d], level, 500.0, 10_000_000).expect("a time");
            let before = p.flow_for(&kept, &vec![0.0; d], t - 1e-4, 10_000_000).0;
            let after = p.flow_for(&kept, &vec![0.0; d], t + 1e-4, 10_000_000).0;
            assert!(p.loss(&before) > level && p.loss(&after) < level, "{alpha}: {t}");
        }
        assert_eq!(p.flow_time_to(&vec![1.0; d], &vec![0.0; d], 1e9, 5.0, 100), Some(0.0));
        assert_eq!(p.flow_time_to(&vec![1.0; d], &vec![0.0; d], 0.0, 5.0, 100), None);
    }

    /// The data: the shared table, the truth's sizes and count, the noise; and every size
    /// a control can produce.
    #[test]
    fn the_data_are_drawn_as_said() {
        let (p, truth) = draw(12, 5, 3, 8, 0.0);
        assert_eq!((p.points(), p.inputs(), truth.len()), (5, 12, 12));
        assert_eq!(truth.iter().filter(|b| **b != 0.0).count(), 3);
        assert!(truth.iter().all(|b| *b == 0.0 || (b.abs() >= 0.5 && b.abs() <= 1.5)));
        assert!(sparse::norm2(&p.residual(&truth)) < 1e-12);
        // a larger m keeps the weights in use and adds more; more data keeps the rows
        let (q, more) = draw(12, 7, 5, 8, 0.0);
        assert!(truth.iter().zip(&more).all(|(a, b)| *a == 0.0 || a == b));
        assert!((0..5).all(|r| (0..12).all(|c| p.x.get(r, c) == q.x.get(r, c))));
        let (noisy, _) = draw(12, 5, 3, 8, 0.5);
        assert!(sparse::norm2(&noisy.residual(&truth)) > 0.1);
        for (d, n, m) in [(2, 1, 0), (24, 24, 24), (24, 1, 1), (3, 3, 0)] {
            let (p, t) = draw(d, n, m, 0, 1.0);
            assert!(p.x.finite() && p.y.iter().all(|v| v.is_finite()) && t.len() == d && p.top().is_finite());
        }
    }
}
