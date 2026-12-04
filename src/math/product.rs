//! Two linear layers in a row, y = W₁W₂x, fitted by least squares: the loss with its
//! gradient and its curvature, gradient descent (a step of length η down the gradient),
//! gradient flow (the path those steps trace as η shrinks to nothing), and what each of
//! the two keeps and changes.
//!
//! Notation, the scenes' own: W₂ acts first. With n inputs, a hidden width h and m
//! outputs, W₂ is h × n and W₁ is m × h; their product P = W₁W₂ is the m × n map that is
//! learned. (Many texts number the layers the other way.)
//!
//! - [`Pair`]: the smallest case, two numbers w₁ and w₂ and the loss ½c(w₁w₂ − a)².
//!   Everything about it is in closed form: the flow from any start for any time, where
//!   it ends, how long it takes, and what one step of gradient descent does.
//! - [`Mat`] and [`Task`]: matrices of any small size. The loss, the gradients, the
//!   product of the Hessian with a direction, the sharpness, one step, the flow by
//!   Runge–Kutta, the quantity the flow keeps ([`imbalance`]), the target's modes
//!   ([`Svd`], [`strengths`]) and starts lined up with them ([`aligned`]), for which every
//!   mode moves as a [`Pair`] of its own.
//!
//! Everything is f64. Nothing panics on any size or number a control can produce: a
//! product of matrices whose sizes do not match is a matrix of NaN, and a non-finite input
//! gives non-finite output.

use super::linalg;
use super::rng::Rng;
use super::stats::normal;

// ----- two numbers ------------------------------------------------------------------------

/// Two weights in a row fitted to one slope: L(w₁, w₂) = ½ c (w₁w₂ − a)².
///
/// For data (xᵢ, yᵢ) and the model y = w₁w₂x, half the mean squared error is this plus a
/// part the weights cannot change, with c the mean of x² and a the least-squares slope
/// (the mean of xy over the mean of x²).
///
/// Its minima are the whole curve w₁w₂ = a (the floor); the origin is a saddle when
/// a ≠ 0. Gradient flow keeps w₁² − w₂² ([`imbalance2`]), so every path is a piece of a
/// hyperbola; gradient descent multiplies it by 1 − η²c²r² at every step, r = w₁w₂ − a.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    /// a: the slope to fit.
    pub target: f64,
    /// c > 0: the mean of x², which scales the loss and with it every rate.
    pub scale: f64,
}

/// w₁² − w₂²: what gradient flow keeps fixed for two numbers.
pub fn imbalance2(w: [f64; 2]) -> f64 {
    w[0] * w[0] - w[1] * w[1]
}

/// Where a run of gradient descent ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fate {
    /// It comes to rest on the floor (its steps have shrunk below a millionth of a
    /// millionth of its size): where, and after how many steps.
    Settles { at: [f64; 2], steps: usize },
    /// It comes to rest at the saddle, which only a start on the line leading there does.
    Saddle { steps: usize },
    /// It ends hopping between two points for ever, neither of them a minimum.
    Hops { a: [f64; 2], b: [f64; 2] },
    /// It was still moving, and not in a hop between two points, after the steps allowed.
    Wanders { at: [f64; 2] },
    /// It is thrown off: the weights grow without bound.
    Escapes { steps: usize },
}

impl Pair {
    /// The problem with slope `target` and mean square of the inputs `scale`.
    pub fn new(target: f64, scale: f64) -> Pair {
        Pair { target, scale }
    }

    /// r = w₁w₂ − a: how far the product is from the slope.
    pub fn residual(&self, w: [f64; 2]) -> f64 {
        w[0] * w[1] - self.target
    }

    /// L = ½ c r².
    pub fn loss(&self, w: [f64; 2]) -> f64 {
        let r = self.residual(w);
        0.5 * self.scale * r * r
    }

    /// ∇L = c r (w₂, w₁).
    pub fn gradient(&self, w: [f64; 2]) -> [f64; 2] {
        let g = self.scale * self.residual(w);
        [g * w[1], g * w[0]]
    }

    /// The second derivatives (∂²L/∂w₁², ∂²L/∂w₁∂w₂, ∂²L/∂w₂²) = c (w₂², 2w₁w₂ − a, w₁²).
    pub fn hessian(&self, w: [f64; 2]) -> [f64; 3] {
        let c = self.scale;
        [c * w[1] * w[1], c * (2.0 * w[0] * w[1] - self.target), c * w[0] * w[0]]
    }

    /// The two curvatures (the Hessian's eigenvalues), the larger first. On the floor
    /// they are c(w₁² + w₂²) and 0; at the origin, c|a| and −c|a|.
    pub fn curvatures(&self, w: [f64; 2]) -> (f64, f64) {
        let [a, b, d] = self.hessian(w);
        let (mid, half) = (0.5 * (a + d), (0.25 * (a - d) * (a - d) + b * b).sqrt());
        (mid + half, mid - half)
    }

    /// The sharpness: the larger curvature.
    pub fn sharpness(&self, w: [f64; 2]) -> f64 {
        self.curvatures(w).0
    }

    /// The unit direction in which the loss curves most (the eigenvector of the larger
    /// curvature; either sign).
    pub fn sharpest_direction(&self, w: [f64; 2]) -> [f64; 2] {
        let [a, b, d] = self.hessian(w);
        let top = self.curvatures(w).0;
        // (the two rows of H − λI are each at right angles to the eigenvector: take the
        // longer, so that neither a zero row nor rounding spoils it)
        let (r1, r2) = ([a - top, b], [b, d - top]);
        let r = if r1[0] * r1[0] + r1[1] * r1[1] >= r2[0] * r2[0] + r2[1] * r2[1] { r1 } else { r2 };
        let len = (r[0] * r[0] + r[1] * r[1]).sqrt();
        if len > 0.0 {
            [-r[1] / len, r[0] / len]
        } else {
            [1.0, 0.0]
        }
    }

    /// The sharpness of the floor at its point of imbalance δ: c √(δ² + 4a²). It is least,
    /// 2c|a|, at the balanced points |w₁| = |w₂|, and grows without bound along the arms.
    pub fn floor_sharpness(&self, imbalance: f64) -> f64 {
        self.scale * (imbalance * imbalance + 4.0 * self.target * self.target).sqrt()
    }

    /// One step of gradient descent of length η: w − η∇L. In the coordinates u = w₁ + w₂,
    /// v = w₁ − w₂ it is u ← (1 − ηcr)u, v ← (1 + ηcr)v, so that w₁² − w₂² = uv is
    /// multiplied by 1 − η²c²r².
    pub fn step(&self, w: [f64; 2], eta: f64) -> [f64; 2] {
        let g = self.gradient(w);
        [w[0] - eta * g[0], w[1] - eta * g[1]]
    }

    /// Gradient flow from `w` for a time t ≥ 0, exactly: the solution of ẇ = −∇L.
    ///
    /// In u = w₁ + w₂, v = w₁ − w₂ the flow is u̇ = −cru, v̇ = crv, so uv = δ stays fixed
    /// and q = u² obeys q̇ = −(c/2)(q − q₊)(q − q₋) with q± = 2a ± Ω, Ω = √(4a² + δ²):
    /// (q − q₊)/(q − q₋) decays as e^{−cΩt}. The rate cΩ is the sharpness of the floor
    /// where the path lands. A negative t is taken as 0.
    pub fn flow(&self, w: [f64; 2], t: f64) -> [f64; 2] {
        if !(w[0].is_finite() && w[1].is_finite() && t.is_finite() && self.target.is_finite() && self.scale.is_finite()) {
            return [f64::NAN, f64::NAN];
        }
        let t = t.max(0.0);
        if t == 0.0 {
            return w;
        }
        if self.target < 0.0 {
            // (turning w₂ round turns the slope round: L(w₁, w₂; a) = L(w₁, −w₂; −a))
            let m = Pair { target: -self.target, scale: self.scale }.flow([w[0], -w[1]], t);
            return [m[0], -m[1]];
        }
        let (a, c) = (self.target, self.scale);
        let (u, v) = (w[0] + w[1], w[0] - w[1]);
        let delta = u * v;
        let omega = (4.0 * a * a + delta * delta).sqrt();
        let (ut, vt);
        if omega == 0.0 {
            // no slope to fit and one of u, v is 0: the other shrinks like 1/√t
            ut = u / (1.0 + 0.5 * c * u * u * t).sqrt();
            vt = v / (1.0 + 0.5 * c * v * v * t).sqrt();
        } else if delta == 0.0 && a > 0.0 {
            // balanced: one of u, v is 0 and stays 0
            let e = (-2.0 * c * a * t).exp();
            // u² grows (or shrinks) to 4a along a logistic curve; v² dies away
            let q = u * u;
            ut = if q > 0.0 { u.signum() * (4.0 * a * q / (q + (4.0 * a - q) * e)).sqrt() } else { 0.0 };
            let p = v * v;
            vt = if p > 0.0 { v.signum() * (4.0 * a * p * e / (4.0 * a + p * (1.0 - e))).sqrt() } else { 0.0 };
        } else {
            let (qp, qm) = (2.0 * a + omega, 2.0 * a - omega);
            let q0 = u * u;
            let k = (q0 - qp) / (q0 - qm);
            let e = k * (-c * omega * t).exp();
            let q = ((qp - qm * e) / (1.0 - e)).max(0.0);
            ut = u.signum() * q.sqrt();
            vt = if ut != 0.0 { delta / ut } else { v };
        }
        [0.5 * (ut + vt), 0.5 * (ut - vt)]
    }

    /// Where gradient flow from `w` ends as time goes on: the point of the floor with the
    /// start's w₁² − w₂² on the start's side, or the saddle at the origin from the one
    /// line that leads to it (w₁ = −w₂ for a > 0, w₁ = w₂ for a < 0).
    pub fn flow_end(&self, w: [f64; 2]) -> [f64; 2] {
        if !(w[0].is_finite() && w[1].is_finite()) {
            return [f64::NAN, f64::NAN];
        }
        if self.target < 0.0 {
            let m = Pair { target: -self.target, scale: self.scale }.flow_end([w[0], -w[1]]);
            return [m[0], -m[1]];
        }
        let a = self.target;
        let (u, v) = (w[0] + w[1], w[0] - w[1]);
        let delta = u * v;
        let omega = (4.0 * a * a + delta * delta).sqrt();
        if u == 0.0 || omega == 0.0 {
            // on the line into the saddle (or with nothing to fit and nothing to keep)
            return [0.0, 0.0];
        }
        let ut = u.signum() * (2.0 * a + omega).sqrt();
        let vt = delta / ut;
        [0.5 * (ut + vt), 0.5 * (ut - vt)]
    }

    /// How long gradient flow from `w` takes for the product w₁w₂ to reach `product`.
    /// The product moves steadily from its start towards the slope a (or towards 0, from
    /// the line into the saddle) without ever arriving: `None` if `product` is not
    /// strictly between where it starts and where it ends (the start itself gives 0).
    pub fn time_to(&self, w: [f64; 2], product: f64) -> Option<f64> {
        let p0 = w[0] * w[1];
        let end = self.flow_end(w);
        let p1 = end[0] * end[1];
        if !(p0.is_finite() && p1.is_finite() && product.is_finite()) {
            return None;
        }
        if product == p0 {
            return Some(0.0);
        }
        let inside = if p1 > p0 { product > p0 && product < p1 } else { product < p0 && product > p1 };
        if !inside || self.scale <= 0.0 {
            return None;
        }
        // (the product is monotone in time: bracket, then halve)
        let passed = |t: f64| {
            let x = self.flow(w, t);
            let p = x[0] * x[1];
            if p1 > p0 {
                p >= product
            } else {
                p <= product
            }
        };
        let mut hi = 1.0 / self.scale;
        let mut lo = 0.0;
        for _ in 0..200 {
            if passed(hi) {
                break;
            }
            lo = hi;
            hi *= 2.0;
        }
        if !passed(hi) {
            return None;
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if passed(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Some(0.5 * (lo + hi))
    }

    /// Where gradient descent with step η ends from `w`, followed for at most `most`
    /// steps.
    pub fn fate(&self, w: [f64; 2], eta: f64, most: usize) -> Fate {
        let mut x = w;
        let mut before = w;
        let size = |x: [f64; 2]| (x[0] * x[0] + x[1] * x[1]).sqrt();
        for k in 0..most {
            if !(x[0].is_finite() && x[1].is_finite()) || size(x) > 1e8 * (1.0 + size(w) + self.target.abs().sqrt()) {
                return Fate::Escapes { steps: k };
            }
            let next = self.step(x, eta);
            let moved = size([next[0] - x[0], next[1] - x[1]]);
            if moved <= 1e-12 * (1.0 + size(x)) {
                return if size(x) < 1e-6 && self.target != 0.0 { Fate::Saddle { steps: k } } else { Fate::Settles { at: x, steps: k } };
            }
            before = x;
            x = next;
        }
        if !(x[0].is_finite() && x[1].is_finite()) {
            return Fate::Escapes { steps: most };
        }
        // a hop between two points: two steps on it is back where it was
        let two = self.step(self.step(x, eta), eta);
        let back = size([two[0] - x[0], two[1] - x[1]]);
        let apart = size([x[0] - before[0], x[1] - before[1]]);
        if back <= 1e-9 * (1.0 + size(x)) && apart > 1e-6 * (1.0 + size(x)) {
            Fate::Hops { a: before, b: x }
        } else {
            Fate::Wanders { at: x }
        }
    }
}

// ----- matrices -----------------------------------------------------------------------------

/// A matrix of numbers, `rows` by `cols`, kept row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    /// The entries, row by row: entry (i, j) is `at[i * cols + j]`.
    pub at: Vec<f64>,
}

/// A singular value decomposition A = U diag(s) Vᵀ: `u` is rows × r and `v` is cols × r
/// with orthonormal columns, r the smaller of the two sizes, `s` largest first. Column k
/// of U and of V with s[k] are the k-th mode of A.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    pub u: Mat,
    pub s: Vec<f64>,
    pub v: Mat,
}

impl Mat {
    /// All zeros.
    pub fn zeros(rows: usize, cols: usize) -> Mat {
        Mat { rows, cols, at: vec![0.0; rows * cols] }
    }

    /// The n × n identity.
    pub fn identity(n: usize) -> Mat {
        Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 })
    }

    /// Entry (i, j) is `f(i, j)`.
    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Mat {
        let mut at = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                at.push(f(i, j));
            }
        }
        Mat { rows, cols, at }
    }

    /// From its rows (every row as long as the first; shorter ones are filled with 0).
    pub fn from_rows(rows: &[&[f64]]) -> Mat {
        let cols = rows.first().map_or(0, |r| r.len());
        Mat::from_fn(rows.len(), cols, |i, j| rows[i].get(j).copied().unwrap_or(0.0))
    }

    /// Independent normal entries of standard deviation `spread`, from a seeded generator.
    pub fn random(rows: usize, cols: usize, spread: f64, rng: &mut Rng) -> Mat {
        Mat::from_fn(rows, cols, |_, _| spread * normal(rng))
    }

    /// Entry (i, j); NaN outside the matrix.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i < self.rows && j < self.cols {
            self.at[i * self.cols + j]
        } else {
            f64::NAN
        }
    }

    /// Sets entry (i, j) (nothing happens outside the matrix).
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        if i < self.rows && j < self.cols {
            self.at[i * self.cols + j] = value;
        }
    }

    /// The transpose.
    pub fn t(&self) -> Mat {
        Mat::from_fn(self.cols, self.rows, |i, j| self.at[j * self.cols + i])
    }

    /// The product `self · other` (a matrix of NaN if the sizes do not match).
    pub fn times(&self, other: &Mat) -> Mat {
        if self.cols != other.rows {
            return Mat { rows: self.rows, cols: other.cols, at: vec![f64::NAN; self.rows * other.cols] };
        }
        let mut out = Mat::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.at[i * self.cols + k];
                if a != 0.0 {
                    for j in 0..other.cols {
                        out.at[i * other.cols + j] += a * other.at[k * other.cols + j];
                    }
                }
            }
        }
        out
    }

    /// `self + k · other` (a matrix of NaN if the sizes do not match).
    pub fn plus(&self, other: &Mat, k: f64) -> Mat {
        if self.rows != other.rows || self.cols != other.cols {
            return Mat { rows: self.rows, cols: self.cols, at: vec![f64::NAN; self.rows * self.cols] };
        }
        Mat { rows: self.rows, cols: self.cols, at: self.at.iter().zip(&other.at).map(|(a, b)| a + k * b).collect() }
    }

    /// `k · self`.
    pub fn scaled(&self, k: f64) -> Mat {
        Mat { rows: self.rows, cols: self.cols, at: self.at.iter().map(|a| k * a).collect() }
    }

    /// The sum of the products of matching entries (NaN if the sizes do not match).
    pub fn dot(&self, other: &Mat) -> f64 {
        if self.rows != other.rows || self.cols != other.cols {
            return f64::NAN;
        }
        self.at.iter().zip(&other.at).map(|(a, b)| a * b).sum()
    }

    /// The sum of the squares of the entries: the squared Frobenius norm.
    pub fn square(&self) -> f64 {
        self.at.iter().map(|a| a * a).sum()
    }

    /// Whether every entry is a finite number.
    pub fn finite(&self) -> bool {
        self.at.iter().all(|a| a.is_finite())
    }

    /// Column j as a vector (empty outside the matrix).
    pub fn column(&self, j: usize) -> Vec<f64> {
        if j < self.cols {
            (0..self.rows).map(|i| self.at[i * self.cols + j]).collect()
        } else {
            Vec::new()
        }
    }

    /// The singular value decomposition, values largest first (one-sided Jacobi: exact to
    /// rounding for the small matrices here). An empty matrix has none.
    pub fn svd(&self) -> Svd {
        let r = self.rows.min(self.cols);
        if r == 0 || !self.finite() {
            return Svd { u: Mat::zeros(self.rows, r), s: vec![if r == 0 { 0.0 } else { f64::NAN }; r], v: Mat::zeros(self.cols, r) };
        }
        let (u, s, v) = linalg::svd(&self.at, self.rows, self.cols);
        Svd { u: Mat { rows: self.rows, cols: r, at: u }, s, v: Mat { rows: self.cols, cols: r, at: v } }
    }

    /// The singular values, largest first.
    pub fn singular_values(&self) -> Vec<f64> {
        self.svd().s
    }
}

impl Svd {
    /// The matrix put together again from its first `k` modes (all of them if k is larger):
    /// by Eckart and Young's theorem the matrix of rank at most k nearest to the original.
    pub fn truncated(&self, k: usize) -> Mat {
        let k = k.min(self.s.len());
        Mat::from_fn(self.u.rows, self.v.rows, |i, j| (0..k).map(|m| self.u.get(i, m) * self.s[m] * self.v.get(j, m)).sum())
    }
}

/// How strongly the map `p` holds each mode of `modes`: uₖᵀ P vₖ, which is sₖ for the
/// decomposed matrix itself and 0 for a map that has none of that mode.
pub fn strengths(p: &Mat, modes: &Svd) -> Vec<f64> {
    (0..modes.s.len())
        .map(|k| {
            let mut sum = 0.0;
            for i in 0..p.rows.min(modes.u.rows) {
                for j in 0..p.cols.min(modes.v.rows) {
                    sum += modes.u.get(i, k) * p.get(i, j) * modes.v.get(j, k);
                }
            }
            sum
        })
        .collect()
}

/// A start lined up with the modes of a target: W₁ = U diag(a) Rᵀ and W₂ = R diag(b) Vᵀ,
/// with R the first columns of the h × h identity, so that mode k passes through hidden
/// unit k alone with strength aₖ on the way out and bₖ on the way in. As many modes as
/// `a`, `b`, the hidden width and the target's rank allow. From such a start the modes
/// never mix, under gradient flow and under gradient descent alike, and (for inputs of
/// unit covariance) each pair (aₖ, bₖ) moves as a [`Pair`] with slope sₖ and scale 1.
pub fn aligned(modes: &Svd, a: &[f64], b: &[f64], hidden: usize) -> (Mat, Mat) {
    let k = a.len().min(b.len()).min(hidden).min(modes.s.len());
    let w1 = Mat::from_fn(modes.u.rows, hidden, |i, j| if j < k { modes.u.get(i, j) * a[j] } else { 0.0 });
    let w2 = Mat::from_fn(hidden, modes.v.rows, |i, j| if i < k { b[i] * modes.v.get(j, i) } else { 0.0 });
    (w1, w2)
}

/// W₁ᵀW₁ − W₂W₂ᵀ (h × h): what gradient flow keeps fixed, entry by entry. Gradient descent
/// changes it at every step by η²(W₂GᵀGW₂ᵀ − W₁ᵀGGᵀW₁), G the slope of the loss in the
/// product ([`Task::slope`]).
pub fn imbalance(w1: &Mat, w2: &Mat) -> Mat {
    w1.t().times(w1).plus(&w2.times(&w2.t()), -1.0)
}

/// The losses at which learning can pause, for inputs of unit covariance and a target
/// with singular values `s` (largest first), with a hidden width `hidden`: entry k is the
/// loss ½ Σ_{j ≥ k} sⱼ² of the map that holds the target's first k modes exactly and none
/// of the rest, for k = 0 up to the smaller of the hidden width and the number of modes.
/// Each of these maps is a point where the gradient is 0: the last is the least loss the
/// width allows, the others are saddles.
pub fn plateaus(s: &[f64], hidden: usize) -> Vec<f64> {
    (0..=hidden.min(s.len())).map(|k| 0.5 * s[k..].iter().map(|x| x * x).sum::<f64>()).collect()
}

/// A least-squares problem for the product P = W₁W₂: half the mean of |Px − y|² over data
/// whose inputs have second moments Σ = E[xxᵀ] (n × n) and whose outputs go with them as
/// C = E[yxᵀ] (m × n). The loss is ½ tr(PΣPᵀ) − tr(PCᵀ) + `level`, with `level` = ½E|y|².
///
/// With Σ the identity ("whitened" inputs) and no noise, C is the target map A itself and
/// the loss is ½‖P − A‖², the squared distance entry by entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    /// Σ = E[xxᵀ], n × n, symmetric.
    pub cov: Mat,
    /// C = E[yxᵀ], m × n.
    pub cross: Mat,
    /// ½E|y|²: what the loss is for the map that sends everything to 0.
    pub level: f64,
}

/// A curvature of the loss with the direction it belongs to (a pair of matrices shaped
/// like W₁ and W₂, of length 1 together).
#[derive(Clone, Debug, PartialEq)]
pub struct Curvature {
    pub value: f64,
    pub d1: Mat,
    pub d2: Mat,
}

impl Task {
    /// Inputs of unit covariance and outputs y = Ax exactly: the loss is ½‖P − A‖².
    pub fn whitened(target: &Mat) -> Task {
        Task { cov: Mat::identity(target.cols), cross: target.clone(), level: 0.5 * target.square() }
    }

    /// From samples: row i of `xs` (N × n) is an input and row i of `ys` (N × m) its
    /// output. The loss is then half the mean squared error over these N pairs.
    pub fn from_samples(xs: &Mat, ys: &Mat) -> Task {
        let n = xs.rows.max(1) as f64;
        Task { cov: xs.t().times(xs).scaled(1.0 / n), cross: ys.t().times(xs).scaled(1.0 / n), level: 0.5 * ys.square() / n }
    }

    /// The number of inputs n.
    pub fn inputs(&self) -> usize {
        self.cross.cols
    }

    /// The number of outputs m.
    pub fn outputs(&self) -> usize {
        self.cross.rows
    }

    /// The loss of the map `p` (m × n).
    pub fn loss_of(&self, p: &Mat) -> f64 {
        0.5 * p.times(&self.cov).dot(p) - p.dot(&self.cross) + self.level
    }

    /// The loss of the two layers: that of their product.
    pub fn loss(&self, w1: &Mat, w2: &Mat) -> f64 {
        self.loss_of(&w1.times(w2))
    }

    /// G = PΣ − C: the slope of the loss in the map itself. For whitened inputs it is
    /// P − A, how far the map is from the target.
    pub fn slope(&self, p: &Mat) -> Mat {
        p.times(&self.cov).plus(&self.cross, -1.0)
    }

    /// The gradients (∂L/∂W₁, ∂L/∂W₂) = (GW₂ᵀ, W₁ᵀG).
    pub fn gradients(&self, w1: &Mat, w2: &Mat) -> (Mat, Mat) {
        let g = self.slope(&w1.times(w2));
        (g.times(&w2.t()), w1.t().times(&g))
    }

    /// One step of gradient descent of length η.
    pub fn step(&self, w1: &Mat, w2: &Mat, eta: f64) -> (Mat, Mat) {
        let (g1, g2) = self.gradients(w1, w2);
        (w1.plus(&g1, -eta), w2.plus(&g2, -eta))
    }

    /// One Runge–Kutta step (fourth order) of gradient flow, of length `dt`. Its error is
    /// about (dt·S)⁵ of the weights' size, S the sharpness: keep dt·S well below 1 (the
    /// method [`Task::flow`] chooses dt itself).
    pub fn flow_step(&self, w1: &Mat, w2: &Mat, dt: f64) -> (Mat, Mat) {
        let down = |a: &Mat, b: &Mat| {
            let (g1, g2) = self.gradients(a, b);
            (g1.scaled(-1.0), g2.scaled(-1.0))
        };
        let k1 = down(w1, w2);
        let k2 = down(&w1.plus(&k1.0, 0.5 * dt), &w2.plus(&k1.1, 0.5 * dt));
        let k3 = down(&w1.plus(&k2.0, 0.5 * dt), &w2.plus(&k2.1, 0.5 * dt));
        let k4 = down(&w1.plus(&k3.0, dt), &w2.plus(&k3.1, dt));
        let mix = |w: &Mat, a: &Mat, b: &Mat, c: &Mat, d: &Mat| w.plus(a, dt / 6.0).plus(b, dt / 3.0).plus(c, dt / 3.0).plus(d, dt / 6.0);
        (mix(w1, &k1.0, &k2.0, &k3.0, &k4.0), mix(w2, &k1.1, &k2.1, &k3.1, &k4.1))
    }

    /// A bound on every curvature of the loss at these weights, cheap to work out:
    /// ‖Σ‖(‖W₁‖ + ‖W₂‖)² + ‖G‖, with Frobenius norms. The sharpness is never above it.
    pub fn curvature_bound(&self, w1: &Mat, w2: &Mat) -> f64 {
        let g = self.slope(&w1.times(w2));
        let both = w1.square().sqrt() + w2.square().sqrt();
        self.cov.square().sqrt() * both * both + g.square().sqrt()
    }

    /// Gradient flow for a time t ≥ 0, in Runge–Kutta steps short enough for the curvature
    /// met on the way: each is 0.02 over the bound on the curvature there
    /// ([`Task::curvature_bound`]), so the work is about 50 · t · (that bound) steps of
    /// four gradients each. Accurate to about 1e-9 of the weights' size per unit of time
    /// at ordinary sizes. A scene advances it a frame's worth of time at a go; a call
    /// that would need more than 200 000 steps stops there (see [`Task::flow_for`], which
    /// says how far it got).
    pub fn flow(&self, w1: &Mat, w2: &Mat, t: f64) -> (Mat, Mat) {
        let (a, b, _) = self.flow_for(w1, w2, t, 200_000);
        (a, b)
    }

    /// Gradient flow for a time t ≥ 0 in at most `most` Runge–Kutta steps: the weights
    /// reached, and the time covered (t itself unless the steps ran out or the weights
    /// stopped being finite numbers).
    pub fn flow_for(&self, w1: &Mat, w2: &Mat, t: f64, most: usize) -> (Mat, Mat, f64) {
        let (mut a, mut b) = (w1.clone(), w2.clone());
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let mut done = 0.0;
        let mut steps = 0;
        while done < t && steps < most && a.finite() && b.finite() {
            let bound = self.curvature_bound(&a, &b).max(1e-12);
            let dt = (0.02 / bound).min(t - done);
            let next = self.flow_step(&a, &b, dt);
            a = next.0;
            b = next.1;
            // (the last step lands on t exactly)
            done = if dt >= t - done { t } else { done + dt };
            steps += 1;
        }
        (a, b, done)
    }

    /// The Hessian times a direction (v₁, v₂) shaped like (W₁, W₂): with dP = v₁W₂ + W₁v₂,
    /// (dP·Σ·W₂ᵀ + G·v₂ᵀ, v₁ᵀ·G + W₁ᵀ·dP·Σ). The second derivative of the loss along the
    /// direction is its dot product with the direction.
    pub fn hessian_times(&self, w1: &Mat, w2: &Mat, v1: &Mat, v2: &Mat) -> (Mat, Mat) {
        let g = self.slope(&w1.times(w2));
        let dp = v1.times(w2).plus(&w1.times(v2), 1.0).times(&self.cov);
        (dp.times(&w2.t()).plus(&g.times(&v2.t()), 1.0), v1.t().times(&g).plus(&w1.t().times(&dp), 1.0))
    }

    /// The whole Hessian, as a symmetric matrix of side m·h + h·n (the entries of W₁ row
    /// by row, then those of W₂): for small sizes only, since it takes that many products
    /// with a direction.
    pub fn hessian(&self, w1: &Mat, w2: &Mat) -> Mat {
        let (n1, n2) = (w1.at.len(), w2.at.len());
        let n = n1 + n2;
        let mut h = Mat::zeros(n, n);
        for k in 0..n {
            let mut v1 = Mat::zeros(w1.rows, w1.cols);
            let mut v2 = Mat::zeros(w2.rows, w2.cols);
            if k < n1 {
                v1.at[k] = 1.0;
            } else {
                v2.at[k - n1] = 1.0;
            }
            let (h1, h2) = self.hessian_times(w1, w2, &v1, &v2);
            for (i, x) in h1.at.iter().chain(&h2.at).enumerate() {
                h.at[i * n + k] = *x;
            }
        }
        h
    }

    /// Every curvature (the Hessian's eigenvalues), largest first: by the whole Hessian,
    /// so for small sizes only (a side of m·h + h·n up to a hundred or so).
    pub fn curvatures(&self, w1: &Mat, w2: &Mat) -> Vec<f64> {
        let h = self.hessian(w1, w2);
        if h.rows == 0 || !h.finite() {
            return vec![f64::NAN; h.rows];
        }
        linalg::eig_sym(&h.at, h.rows).0
    }

    /// The sharpness (the largest curvature) and its direction, by repeated products with
    /// the Hessian, started from `start` if given (the direction found a moment ago, which
    /// makes the next search short) and otherwise from a fixed direction. Right to about
    /// 1e-9 of the bound on the curvature if `most` products are enough: the count needed
    /// grows as the two largest curvatures come close to each other (a few tens with a
    /// good start, some thousands from a cold one when they nearly tie).
    ///
    /// At a point of zero loss with whitened inputs it is σ₁(W₁)² + σ₁(W₂)², the squares
    /// of the two layers' largest singular values added.
    pub fn sharpness(&self, w1: &Mat, w2: &Mat, start: Option<(&Mat, &Mat)>, most: usize) -> Curvature {
        let bad = Curvature { value: f64::NAN, d1: Mat::zeros(w1.rows, w1.cols), d2: Mat::zeros(w2.rows, w2.cols) };
        if !(w1.finite() && w2.finite()) || w1.at.len() + w2.at.len() == 0 {
            return bad;
        }
        // (the Hessian is a part that is never negative, from the product's change, plus
        // a part from the slope G that is no larger than ‖G‖ either way: shifted up by
        // ‖G‖ it has no negative eigenvalue, so that its largest eigenvalue, not its
        // largest in size, is the one the products bring out)
        let shift = self.slope(&w1.times(w2)).square().sqrt();
        let scale = self.curvature_bound(w1, w2);
        let unit = |a: &mut Mat, b: &mut Mat| {
            let len = (a.square() + b.square()).sqrt();
            if len > 0.0 && len.is_finite() {
                *a = a.scaled(1.0 / len);
                *b = b.scaled(1.0 / len);
                true
            } else {
                false
            }
        };
        let fresh = || {
            // (a fixed direction with a part along every entry)
            let mut k = 0.0f64;
            let mut next = || {
                k += 1.0;
                (k * 0.618_033_988_749_895).fract() + 0.25
            };
            (Mat::from_fn(w1.rows, w1.cols, |_, _| next()), Mat::from_fn(w2.rows, w2.cols, |_, _| next()))
        };
        let (mut v1, mut v2) = match start {
            Some((a, b)) if a.rows == w1.rows && a.cols == w1.cols && b.rows == w2.rows && b.cols == w2.cols && a.finite() && b.finite() => {
                (a.clone(), b.clone())
            }
            _ => fresh(),
        };
        if !unit(&mut v1, &mut v2) {
            let f = fresh();
            v1 = f.0;
            v2 = f.1;
            unit(&mut v1, &mut v2);
        }
        let mut value = f64::NAN;
        for _ in 0..most.max(1) {
            let (h1, h2) = self.hessian_times(w1, w2, &v1, &v2);
            let now = h1.dot(&v1) + h2.dot(&v2);
            let mut n1 = h1.plus(&v1, shift);
            let mut n2 = h2.plus(&v2, shift);
            if !unit(&mut n1, &mut n2) {
                break;
            }
            let moved = n1.plus(&v1, -1.0).square() + n2.plus(&v2, -1.0).square();
            v1 = n1;
            v2 = n2;
            let settled = (now - value).abs() <= 1e-10 * scale.max(1e-300) && moved <= 1e-12;
            value = now;
            if settled {
                break;
            }
        }
        Curvature { value, d1: v1, d2: v2 }
    }

    /// The map of least loss among all maps (not only products): CΣ⁻¹, the least-squares
    /// fit (with the pseudo-inverse where Σ is singular). For whitened inputs, the target.
    pub fn best(&self) -> Mat {
        let n = self.cov.rows;
        if n == 0 || !self.cov.finite() {
            return Mat::zeros(self.cross.rows, self.cross.cols);
        }
        let (values, vectors) = linalg::eig_sym(&self.cov.at, n);
        let top = values.first().copied().unwrap_or(0.0).abs();
        let mut inv = Mat::zeros(n, n);
        for (k, lambda) in values.iter().enumerate() {
            if *lambda > 1e-12 * top.max(1e-300) {
                for i in 0..n {
                    for j in 0..n {
                        inv.at[i * n + j] += vectors[k * n + i] * vectors[k * n + j] / lambda;
                    }
                }
            }
        }
        self.cross.times(&inv)
    }

    /// The least loss any map can reach: that of [`Task::best`].
    pub fn floor(&self) -> f64 {
        self.loss_of(&self.best())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn near(a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
        close(a[0], b[0], tol) && close(a[1], b[1], tol)
    }

    /// Gradient flow of a pair by Runge–Kutta steps, to check the closed form against.
    fn pair_flow_by_steps(p: &Pair, w: [f64; 2], t: f64) -> [f64; 2] {
        let n = (t * 4000.0).ceil().max(1.0) as usize;
        let dt = t / n as f64;
        let f = |x: [f64; 2]| {
            let g = p.gradient(x);
            [-g[0], -g[1]]
        };
        let mut x = w;
        for _ in 0..n {
            let k1 = f(x);
            let k2 = f([x[0] + 0.5 * dt * k1[0], x[1] + 0.5 * dt * k1[1]]);
            let k3 = f([x[0] + 0.5 * dt * k2[0], x[1] + 0.5 * dt * k2[1]]);
            let k4 = f([x[0] + dt * k3[0], x[1] + dt * k3[1]]);
            x = [x[0] + dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]), x[1] + dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])];
        }
        x
    }

    const STARTS: [[f64; 2]; 12] =
        [[0.1, 0.1], [0.05, 0.3], [2.0, 0.2], [-0.4, -0.1], [1.5, -0.2], [-0.3, 0.9], [0.7, -0.7], [0.6, 0.6], [0.0, 0.5], [1.2, 0.0], [3.0, 2.5], [0.0, 0.0]];

    #[test]
    fn the_flow_in_closed_form_is_the_flow() {
        for &(a, c) in &[(1.5, 1.0), (-0.7, 1.0), (1.0, 0.4), (0.0, 1.0), (2.5, 2.0)] {
            let p = Pair::new(a, c);
            for &w in &STARTS {
                for &t in &[0.0, 0.05, 0.3, 1.0, 3.0] {
                    let (exact, stepped) = (p.flow(w, t), pair_flow_by_steps(&p, w, t));
                    assert!(near(exact, stepped, 1e-8), "a = {a}, c = {c}, from {w:?} for {t}: {exact:?} against {stepped:?}");
                    // the flow keeps w₁² − w₂², and the loss never rises
                    assert!(close(imbalance2(exact), imbalance2(w), 1e-10 * (1.0 + imbalance2(w).abs())), "{a} {w:?} {t}");
                    assert!(p.loss(exact) <= p.loss(w) + 1e-12);
                }
                // a long time on, it is where it ends, and the end is on the floor or the saddle
                // (with no slope to fit, a start that keeps nothing or little creeps in
                // for ever: left out)
                let end = p.flow_end(w);
                if a != 0.0 || imbalance2(w).abs() > 0.05 {
                    assert!(near(p.flow(w, 400.0 / c), end, 1e-6), "a = {a}, c = {c}, from {w:?}: {:?} against {end:?}", p.flow(w, 400.0 / c));
                }
                let at_saddle = end == [0.0, 0.0];
                assert!(at_saddle || close(end[0] * end[1], a, 1e-12), "{a} {w:?}: {end:?}");
                if !at_saddle {
                    assert!(close(imbalance2(end), imbalance2(w), 1e-10 * (1.0 + imbalance2(w).abs())));
                    // the floor's sharpness there, by both formulas
                    assert!(close(p.sharpness(end), p.floor_sharpness(imbalance2(w)), 1e-10 * (1.0 + p.sharpness(end))));
                }
            }
        }
        // only the one line leads to the saddle
        let p = Pair::new(1.0, 1.0);
        assert_eq!(p.flow_end([0.7, -0.7]), [0.0, 0.0]);
        assert!(p.flow_end([0.7, -0.699]) != [0.0, 0.0]);
        assert_eq!(Pair::new(-1.0, 1.0).flow_end([0.7, 0.7]), [0.0, 0.0]);
        // nonsense in, nonsense out, and nothing panics
        assert!(p.flow([f64::NAN, 1.0], 1.0)[0].is_nan() && p.flow([1.0, 1.0], f64::INFINITY)[0].is_nan());
        assert_eq!(p.flow([0.3, 0.4], -5.0), [0.3, 0.4]);
    }

    #[test]
    fn a_balanced_start_follows_a_logistic_curve() {
        // w₁ = w₂: the product goes as a / (1 + (a/p₀ − 1) e^{−2cat}), an S-shaped curve
        for &(a, c, w0) in &[(1.0, 1.0, 0.01), (2.0, 0.5, 0.1), (0.5, 3.0, 1e-4), (1.0, 1.0, 1.7)] {
            let p = Pair::new(a, c);
            let p0 = w0 * w0;
            for &t in &[0.0, 0.5, 2.0, 6.0, 20.0] {
                let x = p.flow([w0, w0], t);
                let want = a / (1.0 + (a / p0 - 1.0) * (-2.0 * c * a * t).exp());
                assert!(close(x[0] * x[1], want, 1e-12 * (1.0 + want)) && x[0] == x[1], "{a} {c} {w0} at {t}: {} for {want}", x[0] * x[1]);
            }
            // half-way at t = ln(a/p₀ − 1) / (2ca), for a start below half-way
            if p0 < 0.5 * a {
                let half = p.time_to([w0, w0], 0.5 * a).unwrap();
                assert!(close(half, (a / p0 - 1.0).ln() / (2.0 * c * a), 1e-9 * (1.0 + half)), "{half}");
            }
        }
        // a start a thousand times smaller takes ln(1000)/(ca) longer, not a thousand times
        let p = Pair::new(1.0, 1.0);
        let (t1, t2) = (p.time_to([1e-2, 1e-2], 0.5).unwrap(), p.time_to([1e-5, 1e-5], 0.5).unwrap());
        assert!(close(t2 - t1, 1000f64.ln(), 1e-3), "{t1} {t2}");
        // what cannot be reached has no time
        assert!(p.time_to([0.5, 0.5], 1.0).is_none() && p.time_to([0.5, 0.5], 0.2).is_none() && p.time_to([0.5, -0.5], 0.3).is_none());
        assert_eq!(p.time_to([0.5, 0.5], 0.25), Some(0.0));
        // from the line into the saddle the product climbs to 0 and never passes it
        assert!(p.time_to([0.5, -0.5], -0.1).unwrap() > 0.0);
    }

    #[test]
    fn the_slopes_and_curvatures_are_the_derivatives() {
        let p = Pair::new(1.3, 0.7);
        let h = 1e-5;
        for &w in &STARTS {
            let g = p.gradient(w);
            let num = [(p.loss([w[0] + h, w[1]]) - p.loss([w[0] - h, w[1]])) / (2.0 * h), (p.loss([w[0], w[1] + h]) - p.loss([w[0], w[1] - h])) / (2.0 * h)];
            assert!(near(g, num, 1e-8), "{w:?}: {g:?} for {num:?}");
            let hess = p.hessian(w);
            let (gp, gm) = (p.gradient([w[0] + h, w[1]]), p.gradient([w[0] - h, w[1]]));
            let (hp, hm) = (p.gradient([w[0], w[1] + h]), p.gradient([w[0], w[1] - h]));
            assert!(
                close(hess[0], (gp[0] - gm[0]) / (2.0 * h), 1e-7)
                    && close(hess[1], (gp[1] - gm[1]) / (2.0 * h), 1e-7)
                    && close(hess[2], (hp[1] - hm[1]) / (2.0 * h), 1e-7)
            );
            // the sharpest direction is an eigenvector of the larger curvature
            let d = p.sharpest_direction(w);
            let hd = [hess[0] * d[0] + hess[1] * d[1], hess[1] * d[0] + hess[2] * d[1]];
            let top = p.sharpness(w);
            assert!(close(d[0] * d[0] + d[1] * d[1], 1.0, 1e-12) && near(hd, [top * d[0], top * d[1]], 1e-9 * (1.0 + top.abs())), "{w:?}");
        }
        // on the floor: c(w₁² + w₂²) and 0; at the origin: c|a| and −c|a|
        let w = [2.6, 0.5];
        let (hi, lo) = p.curvatures(w);
        assert!(close(hi, 0.7 * (2.6 * 2.6 + 0.25), 1e-12) && close(lo, 0.0, 1e-12));
        let (hi, lo) = p.curvatures([0.0, 0.0]);
        assert!(close(hi, 0.7 * 1.3, 1e-15) && close(lo, -0.7 * 1.3, 1e-15));
        // the flattest minimum is the balanced one, of sharpness 2c|a|
        assert!(close(p.floor_sharpness(0.0), 2.0 * 0.7 * 1.3, 1e-15) && p.floor_sharpness(1.0) > p.floor_sharpness(0.0));
    }

    #[test]
    fn a_step_shrinks_the_imbalance_and_a_small_one_follows_the_flow() {
        let p = Pair::new(1.0, 1.0);
        for &w in &STARTS {
            for &eta in &[0.01, 0.2, 0.9] {
                let (r, x) = (p.residual(w), p.step(w, eta));
                // w₁² − w₂² is multiplied by 1 − η²c²r²
                assert!(close(imbalance2(x), (1.0 - eta * eta * r * r) * imbalance2(w), 1e-12 * (1.0 + imbalance2(w).abs())), "{w:?} {eta}");
                // the residual by 1 − ηc(w₁² + w₂²) + η²c²r·w₁w₂
                let s = w[0] * w[0] + w[1] * w[1];
                assert!(close(p.residual(x), r * (1.0 - eta * s + eta * eta * r * w[0] * w[1]), 1e-12 * (1.0 + r.abs() * (1.0 + s))), "{w:?} {eta}");
            }
            // many small steps are the flow: the gap shrinks in proportion to the step
            let gap = |eta: f64| {
                let n = (1.0 / eta).round() as usize;
                let mut x = w;
                for _ in 0..n {
                    x = p.step(x, eta);
                }
                let f = p.flow(w, 1.0);
                ((x[0] - f[0]).powi(2) + (x[1] - f[1]).powi(2)).sqrt()
            };
            let (g1, g2) = (gap(0.01), gap(0.001));
            assert!(g2 <= 0.12 * g1 + 1e-12 && g1 < 0.05, "{w:?}: {g1} {g2}");
        }
    }

    #[test]
    fn where_gradient_descent_ends() {
        let p = Pair::new(1.0, 1.0);
        // a short step settles where the flow ends, to within the step's size
        let w = [0.3, 0.2];
        match p.fate(w, 0.01, 200_000) {
            Fate::Settles { at, .. } => assert!(near(at, p.flow_end(w), 5e-3) && close(at[0] * at[1], 1.0, 1e-9), "{at:?}"),
            other => panic!("{other:?}"),
        }
        // on the floor a minimum of sharpness S holds it only if ηS < 2: started beside a
        // sharp one, a step too long for it carries it to a flatter one
        let sharp = [3.0, 1.0 / 3.0 + 1e-3];
        let s = p.sharpness([3.0, 1.0 / 3.0]);
        match p.fate(sharp, 1.9 / s, 200_000) {
            Fate::Settles { at, .. } => assert!(near(at, p.flow_end(sharp), 2e-2), "{at:?}"),
            other => panic!("{other:?}"),
        }
        match p.fate(sharp, 2.2 / s, 200_000) {
            Fate::Settles { at, .. } => assert!(p.sharpness(at) < s / 1.1 && close(at[0] * at[1], 1.0, 1e-9), "{at:?}: {}", p.sharpness(at)),
            other => panic!("{other:?}"),
        }
        // no minimum is flatter than 2c|a| = 2: a step over 1 can settle on none of them
        for &w in &[[0.3, 0.2], [1.0, 1.01], [3.0, 0.4], [0.9, 1.3]] {
            assert!(!matches!(p.fate(w, 1.05, 100_000), Fate::Settles { .. }), "{w:?}");
        }
        // the line into the saddle stays on it; a huge step throws everything off
        assert!(matches!(p.fate([0.5, -0.5], 0.1, 100_000), Fate::Saddle { .. }));
        assert!(matches!(p.fate([3.0, 2.0], 5.0, 1000), Fate::Escapes { .. }));
        // nothing panics on nonsense
        assert!(matches!(p.fate([f64::NAN, 1.0], 0.1, 10), Fate::Escapes { steps: 0 }));
        let _ = (p.fate([1.0, 1.0], f64::NAN, 10), p.fate([1.0, 1.0], 0.1, 0), Pair::new(f64::NAN, 1.0).fate([1.0, 1.0], 0.1, 10));
    }

    fn example(seed: u64, m: usize, h: usize, n: usize, spread: f64) -> (Task, Mat, Mat) {
        let mut rng = Rng::new(seed);
        let target = Mat::random(m, n, 1.0, &mut rng);
        (Task::whitened(&target), Mat::random(m, h, spread, &mut rng), Mat::random(h, n, spread, &mut rng))
    }

    #[test]
    fn matrices_multiply_and_decompose() {
        let a = Mat::from_rows(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]);
        let b = Mat::from_rows(&[&[1.0, 0.0], &[0.0, 1.0], &[2.0, -1.0]]);
        assert_eq!(a.times(&b), Mat::from_rows(&[&[7.0, -1.0], &[16.0, -1.0]]));
        assert_eq!(a.t().t(), a);
        assert_eq!((a.get(1, 2), a.column(1)), (6.0, vec![2.0, 5.0]));
        assert!(a.get(2, 0).is_nan() && a.times(&a).at.iter().all(|x| x.is_nan()) && a.plus(&b, 1.0).at.iter().all(|x| x.is_nan()) && a.dot(&b).is_nan());
        assert_eq!(a.square(), 91.0);
        let svd = a.svd();
        assert_eq!((svd.u.rows, svd.u.cols, svd.v.rows, svd.v.cols, svd.s.len()), (2, 2, 3, 2, 2));
        assert!(svd.truncated(2).plus(&a, -1.0).square() < 1e-24 && svd.s[0] >= svd.s[1]);
        // the nearest matrix of rank 1 is the first mode, and what is left is the second value
        assert!(close(svd.truncated(1).plus(&a, -1.0).square(), svd.s[1] * svd.s[1], 1e-12));
        // the strengths of a matrix in its own modes are its singular values
        let s = strengths(&a, &svd);
        assert!(close(s[0], svd.s[0], 1e-12) && close(s[1], svd.s[1], 1e-12));
        // empty and broken matrices do not panic
        let _ = (Mat::zeros(0, 3).svd(), Mat::zeros(3, 0).times(&Mat::zeros(0, 2)), Mat::from_rows(&[]), Mat::from_rows(&[&[f64::NAN]]).svd());
        assert_eq!(plateaus(&[3.0, 2.0, 1.0], 2), vec![7.0, 2.5, 0.5]);
        assert_eq!(plateaus(&[3.0, 2.0, 1.0], 9), vec![7.0, 2.5, 0.5, 0.0]);
    }

    #[test]
    fn the_gradients_and_the_hessian_are_the_derivatives() {
        for &(seed, m, h, n) in &[(1u64, 2usize, 2usize, 2usize), (2, 3, 2, 4), (3, 4, 5, 3), (4, 1, 1, 1), (5, 2, 1, 3)] {
            let (mut task, w1, w2) = example(seed, m, h, n, 0.8);
            // (with inputs that are not whitened, too)
            let mut rng = Rng::new(seed + 100);
            let root = Mat::random(n, n, 0.7, &mut rng);
            task.cov = root.times(&root.t()).plus(&Mat::identity(n), 0.3);
            let (g1, g2) = task.gradients(&w1, &w2);
            let e = 1e-6;
            let bump = |w: &Mat, k: usize, by: f64| {
                let mut x = w.clone();
                x.at[k] += by;
                x
            };
            for k in 0..w1.at.len() {
                let num = (task.loss(&bump(&w1, k, e), &w2) - task.loss(&bump(&w1, k, -e), &w2)) / (2.0 * e);
                assert!(close(g1.at[k], num, 1e-6), "{seed}: W₁ entry {k}: {} for {num}", g1.at[k]);
            }
            for k in 0..w2.at.len() {
                let num = (task.loss(&w1, &bump(&w2, k, e)) - task.loss(&w1, &bump(&w2, k, -e))) / (2.0 * e);
                assert!(close(g2.at[k], num, 1e-6), "{seed}: W₂ entry {k}");
            }
            // the Hessian times a direction is the change of the gradient along it
            let (v1, v2) = (Mat::random(m, h, 1.0, &mut rng), Mat::random(h, n, 1.0, &mut rng));
            let (h1, h2) = task.hessian_times(&w1, &w2, &v1, &v2);
            let (gp, gm) = (task.gradients(&w1.plus(&v1, e), &w2.plus(&v2, e)), task.gradients(&w1.plus(&v1, -e), &w2.plus(&v2, -e)));
            let (n1, n2) = (gp.0.plus(&gm.0, -1.0).scaled(0.5 / e), gp.1.plus(&gm.1, -1.0).scaled(0.5 / e));
            assert!(h1.plus(&n1, -1.0).square() + h2.plus(&n2, -1.0).square() < 1e-10, "{seed}");
            // the whole Hessian is symmetric, and its largest eigenvalue is the sharpness
            let hess = task.hessian(&w1, &w2);
            assert!(hess.plus(&hess.t(), -1.0).square() < 1e-20);
            let all = task.curvatures(&w1, &w2);
            let top = task.sharpness(&w1, &w2, None, 20_000);
            assert!(close(top.value, all[0], 1e-6 * (1.0 + all[0].abs())), "{seed}: {} for {}", top.value, all[0]);
            assert!(close(top.d1.square() + top.d2.square(), 1.0, 1e-9) && top.value <= task.curvature_bound(&w1, &w2));
            // started from its own answer it stays there at once
            let again = task.sharpness(&w1, &w2, Some((&top.d1, &top.d2)), 3);
            assert!(close(again.value, top.value, 1e-8 * (1.0 + top.value.abs())));
        }
    }

    #[test]
    fn the_flow_keeps_the_imbalance_and_a_step_changes_it_by_its_square() {
        for &(seed, m, h, n) in &[(11u64, 2usize, 2usize, 2usize), (12, 3, 4, 3), (13, 4, 2, 5)] {
            let (task, w1, w2) = example(seed, m, h, n, 0.5);
            let d0 = imbalance(&w1, &w2);
            let (f1, f2) = task.flow(&w1, &w2, 2.0);
            assert!(imbalance(&f1, &f2).plus(&d0, -1.0).square().sqrt() < 1e-8, "{seed}: {}", imbalance(&f1, &f2).plus(&d0, -1.0).square().sqrt());
            assert!(task.loss(&f1, &f2) < task.loss(&w1, &w2));
            // one step: D′ − D = η²(W₂GᵀGW₂ᵀ − W₁ᵀGGᵀW₁), exactly
            let eta = 0.07;
            let g = task.slope(&w1.times(&w2));
            let (s1, s2) = task.step(&w1, &w2, eta);
            let change = w2.times(&g.t()).times(&g).times(&w2.t()).plus(&w1.t().times(&g).times(&g.t()).times(&w1), -1.0).scaled(eta * eta);
            assert!(imbalance(&s1, &s2).plus(&d0, -1.0).plus(&change, -1.0).square().sqrt() < 1e-12, "{seed}");
            // many short steps are the flow
            let (mut a, mut b) = (w1.clone(), w2.clone());
            for _ in 0..2000 {
                let next = task.step(&a, &b, 1e-3);
                a = next.0;
                b = next.1;
            }
            assert!(a.plus(&f1, -1.0).square().sqrt() + b.plus(&f2, -1.0).square().sqrt() < 2e-2, "{seed}");
        }
    }

    #[test]
    fn lined_up_with_the_target_every_mode_is_a_pair_of_its_own() {
        let mut rng = Rng::new(21);
        let target = Mat::random(3, 4, 1.0, &mut rng);
        let (task, modes) = (Task::whitened(&target), target.svd());
        let (a, b) = ([0.3, 0.05, 0.6], [0.1, 0.4, -0.2]);
        let (w1, w2) = aligned(&modes, &a, &b, 5);
        assert_eq!((w1.rows, w1.cols, w2.rows, w2.cols), (3, 5, 5, 4));
        // the product holds mode k with strength aₖbₖ
        let s = strengths(&w1.times(&w2), &modes);
        for k in 0..3 {
            assert!(close(s[k], a[k] * b[k], 1e-12), "{k}");
        }
        // under the flow each (aₖ, bₖ) follows the pair with slope sₖ
        let t = 1.3;
        let (f1, f2) = task.flow(&w1, &w2, t);
        let now = strengths(&f1.times(&f2), &modes);
        for k in 0..3 {
            let pair = Pair::new(modes.s[k], 1.0).flow([a[k], b[k]], t);
            assert!(close(now[k], pair[0] * pair[1], 1e-7), "mode {k}: {} for {}", now[k], pair[0] * pair[1]);
        }
        // and under gradient descent, step for step, exactly
        let eta = 0.1;
        let (mut g1, mut g2) = (w1.clone(), w2.clone());
        let mut pairs: Vec<[f64; 2]> = (0..3).map(|k| [a[k], b[k]]).collect();
        for _ in 0..50 {
            let next = task.step(&g1, &g2, eta);
            g1 = next.0;
            g2 = next.1;
            for (k, p) in pairs.iter_mut().enumerate() {
                *p = Pair::new(modes.s[k], 1.0).step(*p, eta);
            }
        }
        let now = strengths(&g1.times(&g2), &modes);
        for k in 0..3 {
            assert!(close(now[k], pairs[k][0] * pairs[k][1], 1e-10), "mode {k}");
        }
        // nothing off the modes appears: the product is the modes' sum
        let rebuilt = Mat::from_fn(3, 4, |i, j| (0..3).map(|k| modes.u.get(i, k) * now[k] * modes.v.get(j, k)).sum());
        assert!(g1.times(&g2).plus(&rebuilt, -1.0).square().sqrt() < 1e-10);
    }

    #[test]
    fn where_learning_can_pause_and_how_sharp_a_minimum_is() {
        let mut rng = Rng::new(31);
        let target = Mat::random(4, 3, 1.0, &mut rng);
        let (task, modes) = (Task::whitened(&target), target.svd());
        // the map that holds some of the modes exactly and none of the rest: the gradient
        // is 0 there, and the loss is half the squares of the modes left out
        for held in [vec![true, true, true], vec![true, false, false], vec![false, true, false], vec![true, true, false], vec![false, false, false]] {
            let a: Vec<f64> = (0..3).map(|k| if held[k] { modes.s[k].sqrt() } else { 0.0 }).collect();
            let (w1, w2) = aligned(&modes, &a, &a, 3);
            let (g1, g2) = task.gradients(&w1, &w2);
            assert!(g1.square() + g2.square() < 1e-20, "{held:?}");
            let want: f64 = 0.5 * (0..3).filter(|k| !held[*k]).map(|k| modes.s[k] * modes.s[k]).sum::<f64>();
            assert!(close(task.loss(&w1, &w2), want, 1e-12), "{held:?}");
            // a saddle unless every mode is held: some curvature is negative
            let lowest = *task.curvatures(&w1, &w2).last().unwrap();
            assert_eq!(lowest < -1e-9, held.iter().any(|h| !h), "{held:?}: {lowest}");
        }
        assert!(close(
            plateaus(&modes.s, 3)[1],
            task.loss(&aligned(&modes, &[modes.s[0].sqrt()], &[modes.s[0].sqrt()], 3).0, &aligned(&modes, &[modes.s[0].sqrt()], &[modes.s[0].sqrt()], 3).1),
            1e-12
        ));
        // at any point of zero loss the sharpness is σ₁(W₁)² + σ₁(W₂)²: least when the two
        // layers share each mode evenly, larger the more one-sided the split
        for split in [1.0, 2.0, 0.3] {
            let a: Vec<f64> = (0..3).map(|k| modes.s[k].sqrt() * split).collect();
            let b: Vec<f64> = (0..3).map(|k| modes.s[k].sqrt() / split).collect();
            let (w1, w2) = aligned(&modes, &a, &b, 4);
            // (mixed by an invertible matrix in the middle, which leaves the product alone)
            let mix = Mat::random(4, 4, 1.0, &mut rng).plus(&Mat::identity(4), 2.0);
            let mut inv = mix.at.clone();
            let mut cols = Vec::new();
            for j in 0..4 {
                let mut e = vec![0.0; 4];
                e[j] = 1.0;
                let mut m = inv.clone();
                cols.push(linalg::solve(&mut m, &mut e, 4).unwrap());
            }
            inv = (0..16).map(|k| cols[k % 4][k / 4]).collect();
            let (m1, m2) = (w1.times(&mix), Mat { rows: 4, cols: 4, at: inv }.times(&w2));
            assert!(task.loss(&m1, &m2) < 1e-20, "{split}");
            let want = m1.singular_values()[0].powi(2) + m2.singular_values()[0].powi(2);
            let all = task.curvatures(&m1, &m2);
            assert!(close(all[0], want, 1e-8 * want) && *all.last().unwrap() > -1e-8, "{split}: {} for {want}", all[0]);
            assert!(close(task.sharpness(&m1, &m2, None, 50_000).value, want, 1e-6 * want));
        }
        let even: Vec<f64> = (0..3).map(|k| modes.s[k].sqrt()).collect();
        let (e1, e2) = aligned(&modes, &even, &even, 3);
        assert!(close(task.curvatures(&e1, &e2)[0], 2.0 * modes.s[0], 1e-9));
    }

    #[test]
    fn a_small_start_learns_the_modes_in_turn_and_a_narrow_middle_keeps_the_largest() {
        let modes = Svd { u: Mat::identity(3), s: vec![3.0, 1.5, 0.5], v: Mat::identity(3) };
        let target = modes.truncated(3);
        let task = Task::whitened(&target);
        let mut rng = Rng::new(41);
        let (mut w1, mut w2) = (Mat::random(3, 3, 1e-3, &mut rng), Mat::random(3, 3, 1e-3, &mut rng));
        // when each mode is half learned, along the flow
        let mut half = [f64::NAN; 3];
        let (mut t, dt) = (0.0, 0.02);
        while t < 40.0 {
            let next = task.flow(&w1, &w2, dt);
            w1 = next.0;
            w2 = next.1;
            t += dt;
            let s = strengths(&w1.times(&w2), &modes);
            for k in 0..3 {
                if half[k].is_nan() && s[k] >= 0.5 * modes.s[k] {
                    half[k] = t;
                }
            }
        }
        assert!(half[0] < half[1] && half[1] < half[2], "{half:?}");
        // the wait for a mode of size s is about ln(s/start)/(2s), as for a balanced pair
        // whose product starts near the square of the entries' size: twice as long for
        // half the singular value, and only a little longer for a much smaller start
        for k in 0..3 {
            let pair = (modes.s[k] / 1e-6).ln() / (2.0 * modes.s[k]);
            assert!(close(half[k], pair, 0.35 * pair), "mode {k}: {} for about {pair}", half[k]);
        }
        assert!(task.loss(&w1, &w2) < 1e-6);
        // with a hidden width of 1 only the largest mode fits: the flow ends at the best
        // map of rank 1, with the loss ½(1.5² + 0.5²)
        let (n1, n2) = (Mat::random(3, 1, 1e-2, &mut rng), Mat::random(1, 3, 1e-2, &mut rng));
        let (f1, f2) = task.flow(&n1, &n2, 60.0);
        assert!(f1.times(&f2).plus(&modes.truncated(1), -1.0).square().sqrt() < 1e-6);
        assert!(close(task.loss(&f1, &f2), plateaus(&modes.s, 1)[1], 1e-9) && close(plateaus(&modes.s, 1)[1], 0.5 * (2.25 + 0.25), 1e-15));
    }

    #[test]
    fn a_task_from_samples_is_the_mean_squared_error() {
        let mut rng = Rng::new(51);
        let (xs, truth) = (Mat::random(40, 3, 1.0, &mut rng), Mat::random(2, 3, 1.0, &mut rng));
        let ys = xs.times(&truth.t()).plus(&Mat::random(40, 2, 0.3, &mut rng), 1.0);
        let task = Task::from_samples(&xs, &ys);
        assert_eq!((task.inputs(), task.outputs()), (3, 2));
        let p = Mat::random(2, 3, 1.0, &mut rng);
        let direct = 0.5 * xs.times(&p.t()).plus(&ys, -1.0).square() / 40.0;
        assert!(close(task.loss_of(&p), direct, 1e-12), "{} for {direct}", task.loss_of(&p));
        // the least-squares map has zero slope, and no map does better
        let best = task.best();
        assert!(task.slope(&best).square() < 1e-20 && task.floor() <= task.loss_of(&p) && task.floor() <= task.loss_of(&truth));
        assert!(close(task.floor(), task.loss_of(&best), 0.0));
        // whitened and noise-free: the best map is the target and the floor is 0
        let w = Task::whitened(&truth);
        assert!(w.best().plus(&truth, -1.0).square() < 1e-24 && w.floor().abs() < 1e-12 && close(w.loss_of(&Mat::zeros(2, 3)), 0.5 * truth.square(), 1e-12));
        // nothing panics on empty or broken tasks
        let empty = Task::from_samples(&Mat::zeros(0, 3), &Mat::zeros(0, 2));
        let _ = (empty.best(), empty.floor(), empty.loss_of(&Mat::zeros(2, 3)), Task::whitened(&Mat::zeros(0, 0)).best());
        let (w1, w2) = (Mat::zeros(2, 0), Mat::zeros(0, 3));
        let _ = (w.gradients(&w1, &w2), w.flow(&w1, &w2, 1.0), w.sharpness(&w1, &w2, None, 10), w.curvatures(&w1, &w2), imbalance(&w1, &w2));
        // the flow says how far it got when its steps run out
        let (a, b) = (Mat::random(2, 2, 0.5, &mut rng), Mat::random(2, 3, 0.5, &mut rng));
        let (_, _, done) = w.flow_for(&a, &b, 5.0, 3);
        assert!(done > 0.0 && done < 5.0 && w.flow_for(&a, &b, 0.25, 100_000).2 == 0.25 && w.flow_for(&a, &b, f64::NAN, 10).2 == 0.0);
    }
}
