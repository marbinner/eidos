//! A row of L linear layers, y = W₁W₂⋯W_L x, fitted by least squares: the arithmetic of
//! the scene `prodl`, which is that of `product.rs` with more than two factors.
//!
//! Notation, the scenes' own: the last-numbered layer acts first, so W_L meets the input
//! and W₁ gives the output. (Many texts number the layers the other way.)
//!
//! - [`Chain`]: L numbers w₁ … w_L and the loss ½c(w₁⋯w_L − a)²: the gradient, the
//!   Hessian and the sharpness (with no division, so that a weight equal to 0 is no
//!   trouble), one step of gradient descent, gradient flow by Runge–Kutta, where the
//!   flow ends, how long it takes, and where a run of descent ends. With L = 2 it is
//!   `product::Pair` exactly (a test holds the two together).
//! - Balanced starts (every |wᵢ| equal, the product on the slope's side): the product
//!   alone then obeys ṗ = L·c·|p|^{2−2/L}·(a − p), and [`balanced_time`] integrates it by
//!   quadrature: the wait, the rise, how both change with the depth and the start.
//! - The slice w₁ = u, w₂ = … = w_L = v, a plane that both rules stay in, which the
//!   scene draws ([`slice_start`], [`slice_floor`], [`slice_stretch`]).
//! - Rows of matrices ([`Row`]): the loss ½‖W₁⋯W_L − A‖² for inputs of unit covariance,
//!   gradients, a step, the flow, what the flow keeps, and starts lined up with the
//!   target's modes, from which every mode moves as a [`Chain`] of its own.
//!
//! Everything is f64. Nothing panics on any size or number a control can produce: an
//! empty row of weights is a product of 1, and a non-finite input gives non-finite output.

use super::linalg;
use super::product::{Mat, Svd};

// ----- a row of numbers ------------------------------------------------------------------

/// The product of the weights (1 for none).
pub fn product(w: &[f64]) -> f64 {
    w.iter().product()
}

/// gᵢ = ∏_{j≠i} wⱼ for each i, the product of all the other weights: by running products
/// from the left and from the right, so that a weight equal to 0 is no division by 0.
/// Where every wᵢ ≠ 0 it is p/wᵢ.
pub fn others(w: &[f64]) -> Vec<f64> {
    let n = w.len();
    let mut out = vec![1.0; n];
    let mut left = 1.0;
    for i in 0..n {
        out[i] = left;
        left *= w[i];
    }
    let mut right = 1.0;
    for i in (0..n).rev() {
        out[i] *= right;
        right *= w[i];
    }
    out
}

/// [`others`] written into `out` (as long as `w`), allocating nothing.
pub fn others_into(w: &[f64], out: &mut [f64]) {
    let n = w.len().min(out.len());
    let mut left = 1.0;
    for i in 0..n {
        out[i] = left;
        left *= w[i];
    }
    let mut right = 1.0;
    for i in (0..n).rev() {
        out[i] *= right;
        right *= w[i];
    }
}

/// ∏_{k≠i,j} w_k: the product of all the weights but two (i ≠ j).
pub fn all_but_two(w: &[f64], i: usize, j: usize) -> f64 {
    w.iter().enumerate().filter(|(k, _)| *k != i && *k != j).map(|(_, v)| *v).product()
}

/// wᵢ² − wᵢ₊₁² for each pair of neighbours (L − 1 numbers): what gradient flow keeps.
/// Every other difference wᵢ² − wⱼ² is a sum of these.
pub fn differences(w: &[f64]) -> Vec<f64> {
    w.windows(2).map(|p| p[0] * p[0] - p[1] * p[1]).collect()
}

/// A balanced start of size `size` for L layers and the slope a: every |wᵢ| = size, with
/// w₁ negative when a < 0, so that the product, ±size^L, is on the slope's side (for
/// a ≥ 0 every weight is positive).
pub fn balanced_start(layers: usize, a: f64, size: f64) -> Vec<f64> {
    (0..layers).map(|i| if i == 0 && a < 0.0 { -size } else { size }).collect()
}

/// L weights in a row fitted to one slope: ℓ(w) = ½c(w₁w₂⋯w_L − a)².
///
/// For data (xᵢ, yᵢ) and the model y = w₁⋯w_L x, half the mean squared error is this plus
/// a part the weights cannot change, with c the mean of x² and a the least-squares slope,
/// as for two weights (`product::Pair`). Its minima are every point where the product is
/// a (the floor: for a ≠ 0 a surface of dimension L − 1). Gradient flow keeps every
/// difference wᵢ² − wⱼ²; one step of descent multiplies wᵢ² − wⱼ² by
/// 1 − η²c²r²·∏_{k≠i,j} w_k², r = p − a.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain {
    /// a: the slope to fit.
    pub target: f64,
    /// c > 0: the mean of x², which scales the loss and with it every rate.
    pub scale: f64,
}

/// Where a run of gradient descent ends.
#[derive(Clone, Debug, PartialEq)]
pub enum Fate {
    /// It comes to rest on the floor (its steps have shrunk below a millionth of a
    /// millionth of its size, with the product within a hundred-millionth of the slope's
    /// size of it): where, and after how many steps.
    Settles { at: Vec<f64>, steps: usize },
    /// It stops off the floor: a step leaves the weights exactly as they were, where
    /// the gradient is 0 (at the origin, or with two or more weights 0) or, near such a
    /// place, so small that rounding loses the step: where, and after how many steps.
    Stuck { at: Vec<f64>, steps: usize },
    /// It ends hopping between two points for ever, neither of them a minimum.
    Hops { a: Vec<f64>, b: Vec<f64> },
    /// It was still moving, and not in a hop between two points, after the steps allowed.
    Wanders { at: Vec<f64> },
    /// It is thrown off: the weights grow without bound.
    Escapes { steps: usize },
}

/// The length of a row of numbers.
fn length(w: &[f64]) -> f64 {
    w.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn finite(w: &[f64]) -> bool {
    w.iter().all(|x| x.is_finite())
}

impl Chain {
    /// The problem with slope `target` and mean square of the inputs `scale`.
    pub fn new(target: f64, scale: f64) -> Chain {
        Chain { target, scale }
    }

    /// r = w₁⋯w_L − a: how far the product is from the slope.
    pub fn residual(&self, w: &[f64]) -> f64 {
        product(w) - self.target
    }

    /// ℓ = ½ c r².
    pub fn loss(&self, w: &[f64]) -> f64 {
        let r = self.residual(w);
        0.5 * self.scale * r * r
    }

    /// ∇ℓ = c·r·g, gᵢ = ∏_{j≠i} wⱼ ([`others`]).
    pub fn gradient(&self, w: &[f64]) -> Vec<f64> {
        let k = self.scale * self.residual(w);
        others(w).into_iter().map(|g| k * g).collect()
    }

    /// The Hessian, L × L row by row: c(gᵢgⱼ + r·Hᵢⱼ), with Hᵢⱼ = ∏_{k≠i,j} w_k off the
    /// diagonal and 0 on it (the product is linear in each weight).
    pub fn hessian(&self, w: &[f64]) -> Vec<f64> {
        let n = w.len();
        let g = others(w);
        let (c, r) = (self.scale, self.residual(w));
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mixed = if i == j { 0.0 } else { all_but_two(w, i, j) };
                h[i * n + j] = c * (g[i] * g[j] + r * mixed);
            }
        }
        h
    }

    /// Every curvature (the Hessian's eigenvalues), largest first.
    pub fn curvatures(&self, w: &[f64]) -> Vec<f64> {
        let n = w.len();
        if n == 0 {
            return Vec::new();
        }
        let h = self.hessian(w);
        if !finite(&h) {
            return vec![f64::NAN; n];
        }
        linalg::eig_sym(&h, n).0
    }

    /// The sharpness S: the largest curvature.
    pub fn sharpness(&self, w: &[f64]) -> f64 {
        self.curvatures(w).first().copied().unwrap_or(f64::NAN)
    }

    /// c·Σgᵢ²: the sharpness of the floor at a point of it (r = 0, where the Hessian is
    /// c·g·gᵀ, of rank one). For a ≠ 0 it is c·a²·Σ 1/wᵢ².
    pub fn floor_sharpness(&self, w: &[f64]) -> f64 {
        self.scale * others(w).iter().map(|g| g * g).sum::<f64>()
    }

    /// L·c·|a|^{2−2/L}: the least sharpness of any point of the floor, at its balanced
    /// points |wᵢ| = |a|^{1/L} (one layer: c, everywhere). So 2 over it is the longest
    /// step for which any point of the floor can hold descent.
    pub fn flattest(&self, layers: usize) -> f64 {
        let l = layers.max(1) as f64;
        l * self.scale * self.target.abs().powf(2.0 - 2.0 / l)
    }

    /// One step of gradient descent of length η: w − η∇ℓ.
    pub fn step(&self, w: &[f64], eta: f64) -> Vec<f64> {
        let mut out = vec![0.0; w.len()];
        self.step_into(w, eta, &mut out);
        out
    }

    /// [`Chain::step`] written into `out` (as long as `w`): the same numbers, allocating
    /// nothing for rows of up to 16 weights.
    pub fn step_into(&self, w: &[f64], eta: f64, out: &mut [f64]) {
        let n = w.len().min(out.len());
        let mut buf = [0.0f64; 16];
        let mut long = Vec::new();
        let g: &mut [f64] = if n <= 16 {
            &mut buf[..n]
        } else {
            long.resize(n, 0.0);
            &mut long[..]
        };
        others_into(&w[..n], g);
        let k = self.scale * (product(&w[..n]) - self.target);
        for i in 0..n {
            out[i] = w[i] - eta * (k * g[i]);
        }
    }

    /// A bound on the size of every curvature, cheap to work out: c(Σgᵢ² + |r|·‖H‖), the
    /// norm of H over its entries.
    pub fn curvature_bound(&self, w: &[f64]) -> f64 {
        let n = w.len();
        let g = others(w);
        let mut mixed = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let m = all_but_two(w, i, j);
                    mixed += m * m;
                }
            }
        }
        self.scale * (g.iter().map(|x| x * x).sum::<f64>() + self.residual(w).abs() * mixed.sqrt())
    }

    /// One Runge–Kutta step (fourth order) of gradient flow, of length `dt`.
    pub fn flow_step(&self, w: &[f64], dt: f64) -> Vec<f64> {
        let down = |x: &[f64]| -> Vec<f64> { self.gradient(x).into_iter().map(|g| -g).collect() };
        let along = |x: &[f64], k: &[f64], h: f64| -> Vec<f64> { x.iter().zip(k).map(|(a, b)| a + h * b).collect() };
        let k1 = down(w);
        let k2 = down(&along(w, &k1, 0.5 * dt));
        let k3 = down(&along(w, &k2, 0.5 * dt));
        let k4 = down(&along(w, &k3, dt));
        (0..w.len()).map(|i| w[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])).collect()
    }

    /// The length of the next Runge–Kutta step at `w`: 0.02 over the bound on the
    /// curvature there, so that each step's error is about (0.02)⁵ of the move.
    fn flow_dt(&self, w: &[f64]) -> f64 {
        0.02 / self.curvature_bound(w).max(1e-300)
    }

    /// Gradient flow for a time t ≥ 0 in at most `most` Runge–Kutta steps: the weights
    /// reached, and the time covered (t itself unless the steps ran out or the weights
    /// stopped being finite numbers). Once a step leaves the weights exactly as they were,
    /// they are where the flow ends to rounding, and the rest of the time is covered at
    /// once. Accurate to about 1e-10 of the weights' size per unit of time at the sizes
    /// the scene uses (a test holds it against the closed forms).
    pub fn flow_for(&self, w: &[f64], t: f64, most: usize) -> (Vec<f64>, f64) {
        let mut x = w.to_vec();
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let mut done = 0.0;
        let mut steps = 0;
        while done < t && steps < most && finite(&x) {
            let dt = self.flow_dt(&x).min(t - done);
            let next = self.flow_step(&x, dt);
            if next == x {
                done = t;
                break;
            }
            x = next;
            done = if dt >= t - done { t } else { done + dt };
            steps += 1;
        }
        (x, done)
    }

    /// Gradient flow for a time t ≥ 0 (stopping after 2 000 000 steps).
    pub fn flow(&self, w: &[f64], t: f64) -> Vec<f64> {
        self.flow_for(w, t, 2_000_000).0
    }

    /// Where gradient flow from `w` ends as time goes on (a limit it approaches and never
    /// reaches). The flow keeps every wᵢ² − wⱼ², so all the squares move together:
    /// wᵢ² = x + δᵢ, δᵢ = wᵢ² − (the least of them), and the end is the point with the
    /// one x ≥ 0 at which the product is a (found by bisection), each weight with its
    /// sign at the start, except that from a start whose product is not on the slope's
    /// side the one smallest weight changes sign on the way (it passes through 0 while
    /// every other weight is not 0). Where two or more weights share the least size and
    /// the product is not on the slope's side, they reach 0 together and the flow ends
    /// there, off the floor where L ≥ 3 (for L = 2, the saddle at the origin). For a = 0
    /// the end is x = 0: the smallest weight goes to 0. One layer: w₁ goes to a.
    pub fn flow_end(&self, w: &[f64]) -> Vec<f64> {
        let n = w.len();
        if !finite(w) || !self.target.is_finite() || n == 0 {
            return vec![f64::NAN; n];
        }
        let a = self.target;
        if n == 1 {
            return vec![a];
        }
        let squares: Vec<f64> = w.iter().map(|x| x * x).collect();
        let least = squares.iter().copied().fold(f64::INFINITY, f64::min);
        let delta: Vec<f64> = squares.iter().map(|s| s - least).collect();
        let smallest: Vec<usize> = (0..n).filter(|&i| delta[i] == 0.0).collect();
        let mut signs: Vec<f64> = w.iter().map(|x| if *x < 0.0 { -1.0 } else { 1.0 }).collect();
        let p = product(w);
        if a == 0.0 {
            return (0..n).map(|i| signs[i] * delta[i].sqrt()).collect();
        }
        if p * a <= 0.0 || (p * a).is_nan() {
            if smallest.len() >= 2 {
                return (0..n).map(|i| signs[i] * delta[i].sqrt()).collect();
            }
            // the one smallest weight goes through 0 to the side that makes the product a's
            let k = smallest[0];
            let rest: f64 = (0..n).filter(|&i| i != k).map(|i| signs[i]).product();
            signs[k] = if rest * a > 0.0 { 1.0 } else { -1.0 };
        }
        // ∏√(x + δᵢ) = |a|, increasing in x from 0 (at x = 0 the smallest is 0)
        let size = |x: f64| -> f64 { delta.iter().map(|d| (x + d).sqrt()).product() };
        let goal = a.abs();
        let (mut lo, mut hi) = (0.0, goal.powf(2.0 / n as f64).max(1e-300));
        let mut grow = 0;
        while size(hi) < goal && grow < 2000 {
            lo = hi;
            hi *= 2.0;
            grow += 1;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if size(mid) < goal {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x = 0.5 * (lo + hi);
        (0..n).map(|i| signs[i] * (x + delta[i]).sqrt()).collect()
    }

    /// How long gradient flow from `w` takes for the product to reach `value`. Along the
    /// flow the product moves steadily from its start towards where it ends (ṗ = −c·r·Σgᵢ²
    /// has the sign of a − p), without ever arriving: `None` if `value` is not strictly
    /// between the two (the start itself gives 0), or if it is not reached within
    /// `longest`. Found by the flow's own steps and, in the step that passes it, by
    /// halving that step's length.
    pub fn time_to(&self, w: &[f64], value: f64, longest: f64) -> Option<f64> {
        let p0 = product(w);
        let end = product(&self.flow_end(w));
        if !(p0.is_finite() && end.is_finite() && value.is_finite()) || self.scale <= 0.0 {
            return None;
        }
        if value == p0 {
            return Some(0.0);
        }
        let up = end > p0;
        let inside = if up { value > p0 && value < end } else { value < p0 && value > end };
        if !inside {
            return None;
        }
        let passed = |x: &[f64]| if up { product(x) >= value } else { product(x) <= value };
        let mut x = w.to_vec();
        let mut done = 0.0;
        for _ in 0..4_000_000 {
            if done >= longest || !finite(&x) {
                return None;
            }
            let dt = self.flow_dt(&x).min(longest - done).max(1e-300);
            let next = self.flow_step(&x, dt);
            if passed(&next) {
                // (a Runge–Kutta step of part of the length, from the same point)
                let (mut lo, mut hi) = (0.0, dt);
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    if passed(&self.flow_step(&x, mid)) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(done + 0.5 * (lo + hi));
            }
            if next == x {
                return None;
            }
            x = next;
            done += dt;
        }
        None
    }

    /// Where gradient descent with step η ends from `w`, followed for at most `most`
    /// steps.
    pub fn fate(&self, w: &[f64], eta: f64, most: usize) -> Fate {
        let n = w.len();
        let mut x = w.to_vec();
        let mut next = vec![0.0; n];
        let mut before = w.to_vec();
        let far = 1e8 * (1.0 + length(w) + self.target.abs());
        let small = 1e-8 * (1.0 + self.target.abs());
        let apart = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
        for k in 0..most {
            if !finite(&x) || length(&x) > far {
                return Fate::Escapes { steps: k };
            }
            self.step_into(&x, eta, &mut next);
            let r = self.residual(&x).abs();
            if next == x {
                return if r <= small { Fate::Settles { at: x, steps: k } } else { Fate::Stuck { at: x, steps: k } };
            }
            if apart(&next, &x) <= 1e-12 * (1.0 + length(&x)) && r <= small {
                return Fate::Settles { at: x, steps: k };
            }
            std::mem::swap(&mut before, &mut x);
            std::mem::swap(&mut x, &mut next);
        }
        if !finite(&x) {
            return Fate::Escapes { steps: most };
        }
        // a hop between two points: two steps on, it is back where it was
        let two = self.step(&self.step(&x, eta), eta);
        let (back, gap) = (apart(&two, &x), apart(&x, &before));
        if back <= 1e-9 * (1.0 + length(&x)) && gap > 1e-6 * (1.0 + length(&x)) {
            Fate::Hops { a: before, b: x }
        } else {
            Fate::Wanders { at: x }
        }
    }

    /// The sharpness by repeated products with the Hessian (shifted up by a bound on its
    /// part from r, so that its largest eigenvalue is the one brought out), started from
    /// `start` (the direction found a step before, which makes the search short) or from
    /// a fixed direction: the value and its direction. Right to about 1e-12 of the
    /// curvatures' size once `most` products are enough (a few where the largest
    /// curvature stands apart, as on and near the floor; more where two nearly tie).
    pub fn sharpness_near(&self, w: &[f64], start: Option<&[f64]>, most: usize) -> (f64, Vec<f64>) {
        let n = w.len();
        if n == 0 || !finite(w) {
            return (f64::NAN, vec![0.0; n]);
        }
        let h = self.hessian(w);
        let shift = self.scale
            * self.residual(w).abs()
            * (0..n).flat_map(|i| (0..n).filter(move |j| *j != i).map(move |j| (i, j))).map(|(i, j)| all_but_two(w, i, j).powi(2)).sum::<f64>().sqrt();
        let mut v: Vec<f64> = match start {
            Some(s) if s.len() == n && finite(s) && length(s) > 0.0 => s.to_vec(),
            _ => (0..n).map(|i| 1.0 + 0.1 * i as f64).collect(),
        };
        let unit = |v: &mut Vec<f64>| {
            let len = length(v);
            if len > 0.0 && len.is_finite() {
                v.iter_mut().for_each(|x| *x /= len);
                true
            } else {
                false
            }
        };
        if !unit(&mut v) {
            return (f64::NAN, v);
        }
        let mut value = f64::NAN;
        for _ in 0..most.max(1) {
            let hv: Vec<f64> = (0..n).map(|i| (0..n).map(|j| h[i * n + j] * v[j]).sum::<f64>()).collect();
            let now: f64 = hv.iter().zip(&v).map(|(a, b)| a * b).sum();
            let mut next: Vec<f64> = hv.iter().zip(&v).map(|(a, b)| a + shift * b).collect();
            if !unit(&mut next) {
                // (the Hessian is 0 here: every curvature is 0)
                return (now, v);
            }
            let moved = apart_sq(&next, &v);
            v = next;
            let settled = (now - value).abs() <= 1e-12 * (now.abs() + shift).max(1e-300) && moved <= 1e-20;
            value = now;
            if settled {
                break;
            }
        }
        (value, v)
    }
}

fn apart_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Where descent ends from the balanced start of size w₀ (as [`balanced_start`]), in
/// a word. From there every step multiplies every weight by the same factor
/// 1 − ηc·σ·r·s^{L−2} (s the signed size, σ the sign of a, r = σs^L − a), so the run
/// stays balanced and is one number s: the same verdicts as [`Chain::fate`] on the
/// whole row (a test holds them together), at a few operations a step.
pub fn balanced_fate(layers: usize, a: f64, c: f64, size: f64, eta: f64, most: usize) -> Verdict {
    if layers == 0 || !(a.is_finite() && c.is_finite() && size.is_finite() && eta.is_finite()) {
        return Verdict::Escapes;
    }
    let l = layers as i32;
    let root = (layers as f64).sqrt();
    let sigma = if a < 0.0 { -1.0 } else { 1.0 };
    let far = 1e8 * (1.0 + size.abs() * root + a.abs());
    let small = 1e-8 * (1.0 + a.abs());
    // (one layer: w − ηcr itself, with no division by s)
    let next = |s: f64| if l == 1 { s - eta * c * sigma * (sigma * s - a) } else { s * (1.0 - eta * c * sigma * (sigma * s.powi(l) - a) * s.powi(l - 2)) };
    let mut s = size;
    let mut before = s;
    for _ in 0..most {
        if !s.is_finite() || s.abs() * root > far {
            return Verdict::Escapes;
        }
        let t = next(s);
        let r = (sigma * s.powi(l) - a).abs();
        if t == s {
            return if r <= small { Verdict::Settles } else { Verdict::Stuck };
        }
        if (t - s).abs() * root <= 1e-12 * (1.0 + s.abs() * root) && r <= small {
            return Verdict::Settles;
        }
        before = s;
        s = t;
    }
    if !s.is_finite() {
        return Verdict::Escapes;
    }
    let two = next(next(s));
    if (two - s).abs() * root <= 1e-9 * (1.0 + s.abs() * root) && (s - before).abs() * root > 1e-6 * (1.0 + s.abs() * root) {
        Verdict::Hops
    } else {
        Verdict::Wanders
    }
}

/// Where a run of descent ends, in a word (see [`Fate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Settles,
    Stuck,
    Hops,
    Wanders,
    Escapes,
}

impl Fate {
    /// The verdict without the places.
    pub fn verdict(&self) -> Verdict {
        match self {
            Fate::Settles { .. } => Verdict::Settles,
            Fate::Stuck { .. } => Verdict::Stuck,
            Fate::Hops { .. } => Verdict::Hops,
            Fate::Wanders { .. } => Verdict::Wanders,
            Fate::Escapes { .. } => Verdict::Escapes,
        }
    }
}

// ----- balanced starts: the product's own law --------------------------------------------

/// Gauss–Legendre nodes and weights on [−1, 1], `n` of them (by Newton's method on the
/// Legendre polynomial).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            // P_n(x) and its derivative by the three-term recurrence
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

/// The nodes used by [`balanced_time`], worked out once.
fn nodes() -> &'static [(f64, f64)] {
    static NODES: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
    NODES.get_or_init(|| gauss_legendre(24))
}

/// ∫ f from x0 to x1 (either order) by Gauss–Legendre over `panels` equal pieces.
fn integral(f: impl Fn(f64) -> f64, x0: f64, x1: f64, panels: usize) -> f64 {
    let panels = panels.max(1);
    let width = (x1 - x0) / panels as f64;
    let mut sum = 0.0;
    for k in 0..panels {
        let (a, b) = (x0 + k as f64 * width, x0 + (k + 1) as f64 * width);
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
        sum += half * nodes().iter().map(|(x, w)| w * f(mid + half * x)).sum::<f64>();
    }
    sum
}

/// How long gradient flow from a balanced start takes for the product to go from `p0`
/// to `p1`, for L layers, slope a and scale c: both on the slope's side of 0 and of a
/// (strictly between 0 and a, or both beyond a), p1 no further from a than p0's side
/// allows. `None` otherwise, and for a = 0.
///
/// From a balanced start the flow stays balanced (the differences it keeps are 0), every
/// |wᵢ| is s = |p|^{1/L}, and ṡ = c·s^{L−1}·(|a| − s^L): so the product obeys
/// ṗ = L·c·|p|^{2−2/L}·(a − p), and the time is ∫ ds / (c·s^{L−1}·(|a| − s^L)). That is
/// split as 1/(s^{L−1}(|a| − s^L)) = 1/(|a|·s^{L−1}) + s/(|a|·(|a| − s^L)): the first part
/// in closed form (where all of the wait of a small start is), the second by
/// Gauss–Legendre after taking out its logarithm at s^L = |a|, which leaves it smooth.
pub fn balanced_time(layers: usize, a: f64, c: f64, p0: f64, p1: f64) -> Option<f64> {
    if layers == 0 || !(a.is_finite() && c.is_finite() && c > 0.0 && p0.is_finite() && p1.is_finite()) || a == 0.0 {
        return None;
    }
    // (turning one weight round turns the slope round)
    let (a, p0, p1) = if a < 0.0 { (-a, -p0, -p1) } else { (a, p0, p1) };
    let below = p0 > 0.0 && p0 < a && p1 >= p0 && p1 < a;
    let above = p0 > a && p1 > a && p1 <= p0;
    // (one layer can start at 0 or beyond it: its law is the line's)
    let one = layers == 1 && p0 < a && p1 >= p0 && p1 < a;
    if !(below || above || one) {
        return None;
    }
    if p1 == p0 {
        return Some(0.0);
    }
    let l = layers as f64;
    if layers == 1 {
        return Some(((a - p0) / (a - p1)).ln() / c);
    }
    let (s0, s1) = (p0.powf(1.0 / l), p1.powf(1.0 / l));
    let sa = a.powf(1.0 / l);
    // the first part: ∫ ds / (a s^{L−1})
    let first = if layers == 2 { (s1 / s0).ln() / a } else { (s0.powf(2.0 - l) - s1.powf(2.0 - l)) / ((l - 2.0) * a) };
    // the second: ∫ s ds / (a (a − s^L)), its logarithm at sa taken out
    let k = 1.0 / (l * sa.powf(l - 2.0));
    let log_part = -k * ((sa - s1).abs().ln() - (sa - s0).abs().ln());
    let smooth = |s: f64| s / (a - s.powf(l)) - k / (sa - s);
    let panels = (((s1 - s0).abs() / (0.25 * sa)).ceil() as usize).clamp(1, 64);
    let second = (log_part + integral(smooth, s0, s1, panels)) / a;
    let t = (first + second) / c;
    (t.is_finite() && t >= 0.0).then_some(t)
}

/// When gradient flow from a balanced start of size w₀ (every |wᵢ| = w₀, product on the
/// slope's side) is half-way: the product at a/2. `None` for a start at or past it.
pub fn balanced_half(layers: usize, a: f64, c: f64, size: f64) -> Option<f64> {
    let p0 = a.signum() * size.abs().powi(layers as i32);
    balanced_time(layers, a, c, p0, 0.5 * a)
}

/// How long the balanced flow takes to rise from a/10 to 9a/10: the same for every
/// balanced start below a/10 (the law has no memory of where it started), and equal to
/// R_L / (L·c·|a|^{2−2/L}) with R_L = ∫ from 0.1 to 0.9 of du / (u^{2−2/L}·(1 − u)): ln 9
/// over c for one layer and ln 81 over 2c|a| for two.
pub fn balanced_rise(layers: usize, a: f64, c: f64) -> Option<f64> {
    balanced_time(layers, a, c, 0.1 * a, 0.9 * a)
}

/// For L ≥ 3 and a small balanced start of size w₀: w₀^{−(L−2)} / ((L − 2)·c·|a|), the
/// part of the half-way time that grows as the start shrinks (the rest tends to a
/// constant). `None` for fewer than three layers (for two the wait grows like ln(1/w₀),
/// for one there is none).
pub fn wait_law(layers: usize, a: f64, c: f64, size: f64) -> Option<f64> {
    if layers < 3 || a == 0.0 || size.is_nan() || size <= 0.0 {
        return None;
    }
    let l = layers as f64;
    Some(size.powf(2.0 - l) / ((l - 2.0) * c * a.abs()))
}

/// The balanced flow's product after time t from p0 (on the slope's side, below or
/// above a): the inverse of [`balanced_time`], by halving. p0 itself where the time is
/// not positive; NaN where there is no such flow.
pub fn balanced_product(layers: usize, a: f64, c: f64, p0: f64, t: f64) -> f64 {
    if t.is_nan() || t <= 0.0 {
        return p0;
    }
    if balanced_time(layers, a, c, p0, p0).is_none() {
        return f64::NAN;
    }
    let (mut lo, mut hi) = (p0, a);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        match balanced_time(layers, a, c, p0, mid) {
            Some(tm) if tm <= t => lo = mid,
            _ => hi = mid,
        }
    }
    0.5 * (lo + hi)
}

// ----- the slice w₁ = u, w₂ = … = w_L = v ---------------------------------------------------

/// The weights of the point (u, v) of the slice: w₁ = u and every other weight v.
pub fn slice_start(layers: usize, u: f64, v: f64) -> Vec<f64> {
    (0..layers).map(|i| if i == 0 { u } else { v }).collect()
}

/// The points of the floor in the slice, u·v^{L−1} = a, on the side where v has the sign
/// `side`: `n` of them, by |v| evenly in its logarithm from where |u| = `reach` to
/// |v| = `reach` (two layers: prod1's hyperbola w₁w₂ = a). Each side has one such curve:
/// u = a/v^{L−1}, of a's sign on both sides where L is odd, of opposite signs where L is
/// even. For a = 0 the points run along the two half-axes of that side.
pub fn slice_floor(layers: usize, a: f64, side: f64, reach: f64, n: usize) -> Vec<[f64; 2]> {
    slice_level(layers, a, side, reach, n)
}

/// The points of the slice where the product is q: u·v^{L−1} = q, as [`slice_floor`].
pub fn slice_level(layers: usize, q: f64, side: f64, reach: f64, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(2);
    let m = layers.max(2) as i32 - 1;
    let sign = if side < 0.0 { -1.0 } else { 1.0 };
    if q == 0.0 {
        // the two half-axes on this side: from far along u through the corner to far up v
        return (0..n)
            .map(|i| {
                let s = i as f64 / (n - 1) as f64;
                if s < 0.5 {
                    [reach * (1.0 - 2.0 * s), 0.0]
                } else {
                    [0.0, sign * reach * (2.0 * s - 1.0)]
                }
            })
            .collect();
    }
    // |v| from (|q| / reach)^{1/(L−1)} (where |u| = reach) to reach
    let lo = (q.abs() / reach).powf(1.0 / m as f64).max(1e-9);
    let (l0, l1) = (lo.ln(), reach.max(lo * 1.0001).ln());
    (0..n)
        .map(|i| {
            let s = i as f64 / (n - 1) as f64;
            let v = sign * (l0 + (l1 - l0) * s).exp();
            [q / v.powi(m), v]
        })
        .collect()
}

/// The sharpness of the floor at the point (u, v) of the slice that is on it:
/// c(v^{2(L−1)} + (L − 1)·u²·v^{2(L−2)}), which is c·a²·(1/u² + (L − 1)/v²) there.
pub fn slice_floor_sharpness(layers: usize, c: f64, u: f64, v: f64) -> f64 {
    Chain::new(0.0, c).floor_sharpness(&slice_start(layers, u, v))
}

/// The points of the floor in the slice where its sharpness is S (u·v^{L−1} = a and
/// c·a²·(1/u² + (L − 1)/v²) = S): the ends of the stretch of floor where S ≤ 2/η, as
/// values of v (two on each side of v = 0, none where every point is sharper). Along a branch the sharpness falls to its least, L·c·|a|^{2−2/L}, at
/// |v| = |a|^{1/L} and grows without bound either way.
pub fn slice_stretch(layers: usize, a: f64, c: f64, s: f64) -> Vec<f64> {
    if layers < 2 || a == 0.0 || !(s.is_finite() && c > 0.0) {
        return Vec::new();
    }
    let l = layers as f64;
    let m = layers as i32 - 1;
    // S along the branch as a function of |v|: c(v^{2(L−1)} + (L − 1)a²/v²)
    let sharp = |v: f64| c * (v.powi(2 * m) + (l - 1.0) * a * a / (v * v));
    let mid = a.abs().powf(1.0 / l);
    if sharp(mid) > s {
        return Vec::new();
    }
    let find = |mut lo: f64, mut hi: f64, rising: bool| {
        for _ in 0..200 {
            let x = 0.5 * (lo + hi);
            if (sharp(x) < s) == rising {
                lo = x;
            } else {
                hi = x;
            }
        }
        0.5 * (lo + hi)
    };
    // (out along v, S rises; in towards 0, it rises too)
    let mut far = mid;
    while sharp(far) < s && far < 1e6 {
        far *= 2.0;
    }
    let mut near = mid;
    while sharp(near) < s && near > 1e-12 {
        near *= 0.5;
    }
    let (outer, inner) = (find(mid, far, true), find(near, mid, false));
    // (the floor has a curve on each side of v = 0, and the sharpness depends on v²)
    vec![inner, outer, -inner, -outer]
}

// ----- rows of matrices ----------------------------------------------------------------------

/// A row of L matrices, P = W₁W₂⋯W_L (W_L acts first), fitted to a target map A with
/// inputs of unit covariance: the loss ½‖P − A‖², entry by entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub target: Mat,
}

/// The product of a row of matrices, W₁W₂⋯W_L (a 0 × 0 matrix for none).
pub fn row_product(ws: &[Mat]) -> Mat {
    let mut it = ws.iter();
    let Some(first) = it.next() else { return Mat::zeros(0, 0) };
    it.fold(first.clone(), |p, w| p.times(w))
}

/// WᵢᵀWᵢ − Wᵢ₊₁Wᵢ₊₁ᵀ for each pair of neighbours: what gradient flow keeps, L − 1
/// matrices (for two layers, `product::imbalance`).
pub fn row_kept(ws: &[Mat]) -> Vec<Mat> {
    ws.windows(2).map(|p| p[0].t().times(&p[0]).plus(&p[1].times(&p[1].t()), -1.0)).collect()
}

/// A start lined up with the modes of a target: Wᵢ = Rᵢ₋₁·diag(numbers[i])·Rᵢᵀ, with
/// R₀ = U, R_L = V and the Rᵢ between the first columns of the h × h identity, so that
/// mode k passes through hidden unit k of every layer with strength numbers[i][k] in
/// layer i. As many modes as every row of `numbers`, the hidden width and the target's
/// rank allow. From such a start the modes never mix, under the flow and under descent
/// alike, and each row of numbers (numbers[0][k], …, numbers[L−1][k]) moves as a
/// [`Chain`] with slope sₖ and scale 1 (for inputs of unit covariance).
pub fn row_aligned(modes: &Svd, numbers: &[Vec<f64>], hidden: usize) -> Vec<Mat> {
    let layers = numbers.len();
    let k = numbers.iter().map(|r| r.len()).min().unwrap_or(0).min(hidden).min(modes.s.len());
    (0..layers)
        .map(|i| {
            let rows = if i == 0 { modes.u.rows } else { hidden };
            let cols = if i + 1 == layers { modes.v.rows } else { hidden };
            Mat::from_fn(rows, cols, |r, c| {
                // (Rᵢ₋₁ on the left: U for the first layer, the identity after; Rᵢ on the
                // right: V for the last layer, the identity before)
                (0..k)
                    .map(|m| {
                        let left = if i == 0 {
                            modes.u.get(r, m)
                        } else if r == m {
                            1.0
                        } else {
                            0.0
                        };
                        let right = if i + 1 == layers {
                            modes.v.get(c, m)
                        } else if c == m {
                            1.0
                        } else {
                            0.0
                        };
                        left * numbers[i][m] * right
                    })
                    .sum()
            })
        })
        .collect()
}

impl Row {
    pub fn new(target: Mat) -> Row {
        Row { target }
    }

    /// ½‖W₁⋯W_L − A‖².
    pub fn loss(&self, ws: &[Mat]) -> f64 {
        0.5 * row_product(ws).plus(&self.target, -1.0).square()
    }

    /// The gradients: for layer i, (W₁⋯Wᵢ₋₁)ᵀ·G·(Wᵢ₊₁⋯W_L)ᵀ, G = P − A.
    pub fn gradients(&self, ws: &[Mat]) -> Vec<Mat> {
        let n = ws.len();
        if n == 0 {
            return Vec::new();
        }
        // the products before and after each layer
        let mut before: Vec<Option<Mat>> = vec![None; n];
        for i in 1..n {
            before[i] = Some(match &before[i - 1] {
                Some(b) => b.times(&ws[i - 1]),
                None => ws[i - 1].clone(),
            });
        }
        let mut after: Vec<Option<Mat>> = vec![None; n];
        for i in (0..n - 1).rev() {
            after[i] = Some(match &after[i + 1] {
                Some(a) => ws[i + 1].times(a),
                None => ws[i + 1].clone(),
            });
        }
        let p = match &before[n - 1] {
            Some(b) => b.times(&ws[n - 1]),
            None => ws[n - 1].clone(),
        };
        let g = p.plus(&self.target, -1.0);
        (0..n)
            .map(|i| {
                let left = match &before[i] {
                    Some(b) => b.t().times(&g),
                    None => g.clone(),
                };
                match &after[i] {
                    Some(a) => left.times(&a.t()),
                    None => left,
                }
            })
            .collect()
    }

    /// One step of gradient descent of length η.
    pub fn step(&self, ws: &[Mat], eta: f64) -> Vec<Mat> {
        self.gradients(ws).iter().zip(ws).map(|(g, w)| w.plus(g, -eta)).collect()
    }

    /// One Runge–Kutta step (fourth order) of gradient flow, of length `dt`.
    pub fn flow_step(&self, ws: &[Mat], dt: f64) -> Vec<Mat> {
        let along = |x: &[Mat], k: &[Mat], h: f64| -> Vec<Mat> { x.iter().zip(k).map(|(a, b)| a.plus(b, -h)).collect() };
        let k1 = self.gradients(ws);
        let k2 = self.gradients(&along(ws, &k1, 0.5 * dt));
        let k3 = self.gradients(&along(ws, &k2, 0.5 * dt));
        let k4 = self.gradients(&along(ws, &k3, dt));
        (0..ws.len()).map(|i| ws[i].plus(&k1[i], -dt / 6.0).plus(&k2[i], -dt / 3.0).plus(&k3[i], -dt / 3.0).plus(&k4[i], -dt / 6.0)).collect()
    }

    /// A bound on every curvature of the loss at these weights, cheap to work out, with
    /// nᵢ = √(‖Wᵢ‖₁‖Wᵢ‖_∞) (the largest column sum times the largest row sum of sizes,
    /// which is at least the largest singular value): Σᵢ ∏_{j≠i} nⱼ² for the part from the
    /// product's change, and ‖G‖·(Σ_{i≠j} (∏_{k≠i,j} n_k)²)^{1/2} for the part from the
    /// second change (‖G‖ over its entries).
    pub fn curvature_bound(&self, ws: &[Mat]) -> f64 {
        let norms: Vec<f64> = ws.iter().map(spectral_bound).collect();
        let g = row_product(ws).plus(&self.target, -1.0).square().sqrt();
        let first: f64 = others(&norms).iter().map(|x| x * x).sum();
        let n = norms.len();
        let mut second = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let m = all_but_two(&norms, i, j);
                    second += m * m;
                }
            }
        }
        first + g * second.sqrt()
    }

    /// Gradient flow for a time t ≥ 0 in at most `most` Runge–Kutta steps, each 0.02 over
    /// the bound on the curvature where it starts: the weights reached, and the time
    /// covered (t itself unless the steps ran out).
    pub fn flow_for(&self, ws: &[Mat], t: f64, most: usize) -> (Vec<Mat>, f64) {
        let mut x = ws.to_vec();
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let mut done = 0.0;
        let mut steps = 0;
        while done < t && steps < most && x.iter().all(|m| m.finite()) {
            let dt = (0.02 / self.curvature_bound(&x).max(1e-300)).min(t - done);
            x = self.flow_step(&x, dt);
            done = if dt >= t - done { t } else { done + dt };
            steps += 1;
        }
        (x, done)
    }
}

/// A 3 × 3 matrix, row by row.
pub type M3 = [[f64; 3]; 3];

fn mul3(a: &M3, b: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn trans3(a: &M3) -> M3 {
    [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]
}

const EYE3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The product of a row of 3 × 3 matrices (the identity for none).
pub fn row3_product(ws: &[M3]) -> M3 {
    ws.iter().fold(EYE3, |p, w| mul3(&p, w))
}

/// [`Row`] for rows of at most 8 matrices 3 × 3, kept in fixed arrays: the same gradients
/// and the same flow (a test holds the two together), allocating nothing in a step, for
/// the scene's random start of matrices, which it follows for thousands of steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row3 {
    pub target: M3,
}

impl Row3 {
    /// The most layers.
    pub const MOST: usize = 8;

    /// The gradients, as [`Row::gradients`], into `out` (rows longer than 8 are left alone).
    pub fn gradients(&self, ws: &[M3], out: &mut [M3]) {
        let n = ws.len();
        if n == 0 || n > Self::MOST || out.len() < n {
            return;
        }
        let mut before = [EYE3; 9];
        for i in 0..n {
            before[i + 1] = mul3(&before[i], &ws[i]);
        }
        let mut after = [EYE3; 9];
        for i in (0..n).rev() {
            after[i] = mul3(&ws[i], &after[i + 1]);
        }
        let mut g = before[n];
        for i in 0..3 {
            for j in 0..3 {
                g[i][j] -= self.target[i][j];
            }
        }
        for i in 0..n {
            out[i] = mul3(&mul3(&trans3(&before[i]), &g), &trans3(&after[i + 1]));
        }
    }

    /// The loss ½‖W₁⋯W_L − A‖².
    pub fn loss(&self, ws: &[M3]) -> f64 {
        let p = row3_product(ws);
        0.5 * (0..9).map(|k| (p[k / 3][k % 3] - self.target[k / 3][k % 3]).powi(2)).sum::<f64>()
    }

    /// The bound on the curvatures of [`Row::curvature_bound`], with each layer's largest
    /// singular value itself for nᵢ (worked out in closed form; a little above it, so that
    /// rounding cannot take it below), allocating nothing.
    pub fn curvature_bound(&self, ws: &[M3]) -> f64 {
        let n = ws.len().min(Self::MOST);
        let mut norms = [0.0f64; 8];
        for (k, w) in ws.iter().take(n).enumerate() {
            norms[k] = (largest_eigen3(&mul3(&trans3(w), w)) * (1.0 + 1e-9)).max(0.0).sqrt();
        }
        let p = row3_product(&ws[..n]);
        let g = (0..9).map(|k| (p[k / 3][k % 3] - self.target[k / 3][k % 3]).powi(2)).sum::<f64>().sqrt();
        let mut others = [0.0f64; 8];
        others_into(&norms[..n], &mut others[..n]);
        let first: f64 = others[..n].iter().map(|x| x * x).sum();
        let mut second = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    second += all_but_two(&norms[..n], i, j).powi(2);
                }
            }
        }
        first + g * second.sqrt()
    }

    /// One Runge–Kutta step (fourth order) of the flow, of length `dt`, in place.
    pub fn flow_step(&self, ws: &mut [M3], dt: f64) {
        let n = ws.len();
        if n == 0 || n > Self::MOST {
            return;
        }
        let zero = [[0.0; 3]; 3];
        let (mut k1, mut k2, mut k3, mut k4) = ([zero; 8], [zero; 8], [zero; 8], [zero; 8]);
        let along = |x: &[M3], k: &[M3], h: f64| -> [M3; 8] {
            let mut out = [zero; 8];
            for l in 0..n {
                for i in 0..3 {
                    for j in 0..3 {
                        out[l][i][j] = x[l][i][j] - h * k[l][i][j];
                    }
                }
            }
            out
        };
        self.gradients(ws, &mut k1[..n]);
        let x2 = along(ws, &k1, 0.5 * dt);
        self.gradients(&x2[..n], &mut k2[..n]);
        let x3 = along(ws, &k2, 0.5 * dt);
        self.gradients(&x3[..n], &mut k3[..n]);
        let x4 = along(ws, &k3, dt);
        self.gradients(&x4[..n], &mut k4[..n]);
        for l in 0..n {
            for i in 0..3 {
                for j in 0..3 {
                    ws[l][i][j] -= dt / 6.0 * (k1[l][i][j] + 2.0 * k2[l][i][j] + 2.0 * k3[l][i][j] + k4[l][i][j]);
                }
            }
        }
    }

    /// The flow for a time t ≥ 0 in at most `most` steps, each `h` over the bound on the
    /// curvature where it starts (0.02 is [`Row::flow_for`]'s), in place: the time covered
    /// (t unless the steps ran out or the weights stopped being finite numbers), and the
    /// steps taken.
    pub fn flow_for(&self, ws: &mut [M3], t: f64, most: usize, h: f64) -> (f64, usize) {
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let mut done = 0.0;
        let mut steps = 0;
        while done < t && steps < most && ws.iter().flatten().flatten().all(|v| v.is_finite()) {
            let dt = (h / self.curvature_bound(ws).max(1e-300)).min(t - done);
            self.flow_step(ws, dt);
            done = if dt >= t - done { t } else { done + dt };
            steps += 1;
        }
        (done, steps)
    }
}

/// The largest eigenvalue of a symmetric 3 × 3 matrix, in closed form (by the cosine of
/// a third of an angle).
pub fn largest_eigen3(a: &M3) -> f64 {
    let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    if off == 0.0 {
        return a[0][0].max(a[1][1]).max(a[2][2]);
    }
    let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * off;
    let p = (p2 / 6.0).sqrt();
    if p.is_nan() || p <= 0.0 {
        return q;
    }
    let mut b = *a;
    for (i, row) in b.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (*x - if i == j { q } else { 0.0 }) / p;
        }
    }
    let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let phi = (0.5 * det).clamp(-1.0, 1.0).acos() / 3.0;
    q + 2.0 * p * phi.cos()
}

/// A `Mat` of size 3 × 3 as an [`M3`] (entries outside it are 0, NaN where it is smaller).
pub fn to_m3(m: &Mat) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = m.get(i, j);
        }
    }
    out
}

/// √(‖W‖₁‖W‖_∞): at least W's largest singular value.
fn spectral_bound(w: &Mat) -> f64 {
    let rows = (0..w.rows).map(|i| (0..w.cols).map(|j| w.get(i, j).abs()).sum::<f64>()).fold(0.0, f64::max);
    let cols = (0..w.cols).map(|j| (0..w.rows).map(|i| w.get(i, j).abs()).sum::<f64>()).fold(0.0, f64::max);
    (rows * cols).sqrt()
}

// ----- the longest step that settles -------------------------------------------------------

/// Whether descent with step η from the balanced start of size w₀ comes to rest on the
/// floor within `most` steps ([`balanced_fate`]).
pub fn balanced_settles(layers: usize, a: f64, c: f64, size: f64, eta: f64, most: usize) -> bool {
    balanced_fate(layers, a, c, size, eta, most) == Verdict::Settles
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::product::{imbalance2, Pair, Task};
    use crate::math::rng::Rng;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Gradient flow of a chain by many short Runge–Kutta steps of a fixed length: the
    /// check the library's own flow is held against.
    fn flow_by_steps(ch: &Chain, w: &[f64], t: f64, per_unit: f64) -> Vec<f64> {
        let n = (t * per_unit).ceil().max(1.0) as usize;
        let dt = t / n as f64;
        let mut x = w.to_vec();
        for _ in 0..n {
            x = ch.flow_step(&x, dt);
        }
        x
    }

    #[test]
    fn two_layers_are_the_pair_of_product_rs() {
        for &(a, c) in &[(1.0, 1.0), (-0.7, 2.0), (0.0, 0.5), (1.6, 0.3)] {
            let (ch, pair) = (Chain::new(a, c), Pair::new(a, c));
            for w in [[0.3, 0.2], [2.5, 0.004], [-0.4, 0.9], [0.8, -0.79], [0.0, 1.2], [1.0, 1.0]] {
                assert!(close(ch.loss(&w), pair.loss(w), 1e-15));
                let (g, gp) = (ch.gradient(&w), pair.gradient(w));
                assert!(close(g[0], gp[0], 1e-15) && close(g[1], gp[1], 1e-15));
                let (s, sp) = (ch.step(&w, 0.13), pair.step(w, 0.13));
                assert!(s[0] == sp[0] && s[1] == sp[1]);
                assert!(close(ch.sharpness(&w), pair.sharpness(w), 1e-12 * (1.0 + pair.sharpness(w))));
                let (f, fp) = (ch.flow(&w, 1.7), pair.flow(w, 1.7));
                assert!(close(f[0], fp[0], 1e-9) && close(f[1], fp[1], 1e-9), "{a} {w:?}: {f:?} against {fp:?}");
                if a != 0.0 {
                    let (e, ep) = (ch.flow_end(&w), pair.flow_end(w));
                    assert!(close(e[0], ep[0], 1e-12) && close(e[1], ep[1], 1e-12), "{a} {w:?}: {e:?} against {ep:?}");
                    if let (Some(t), Some(tp)) = (ch.time_to(&w, 0.5 * a, 1e4), pair.time_to(w, 0.5 * a)) {
                        assert!(close(t, tp, 1e-8 * (1.0 + tp)), "{a} {w:?}: {t} against {tp}");
                    }
                }
                // on the floor, c·Σgᵢ² is prod1's c(w₁² + w₂²)
                assert!(close(ch.floor_sharpness(&w), c * (w[0] * w[0] + w[1] * w[1]), 1e-14));
            }
            assert!(close(ch.flattest(2), pair.floor_sharpness(0.0), 1e-14));
        }
        // and the wait of a balanced start is prod1's logistic: ln(a/p₀ − 1)/(2ca)
        for &(a, c, w0) in &[(1.0, 1.0, 0.1), (2.0, 0.5, 0.03), (-1.3, 1.7, 0.2)] {
            let half = balanced_half(2, a, c, w0).unwrap_or(f64::NAN);
            let want = (a.abs() / (w0 * w0) - 1.0).ln() / (2.0 * c * a.abs());
            assert!(close(half, want, 1e-12 * want), "{a} {c} {w0}: {half} for {want}");
        }
        assert!(close(balanced_rise(2, 1.5, 0.7).unwrap_or(0.0), 81f64.ln() / (2.0 * 0.7 * 1.5), 1e-12));
    }

    #[test]
    fn the_gradient_and_the_hessian_are_the_derivatives() {
        let ch = Chain::new(0.8, 1.3);
        let e = 1e-6;
        for w in [vec![0.4], vec![0.3, -0.7, 1.1], vec![0.9, 0.8, 1.2, -0.6, 1.05], vec![1.1; 8], vec![0.0, 0.5, 0.0, 0.7], vec![0.6, 0.0, 1.3]] {
            let n = w.len();
            let g = ch.gradient(&w);
            let h = ch.hessian(&w);
            for i in 0..n {
                let bump = |by: f64| {
                    let mut x = w.clone();
                    x[i] += by;
                    x
                };
                let num = (ch.loss(&bump(e)) - ch.loss(&bump(-e))) / (2.0 * e);
                assert!(close(g[i], num, 1e-7), "{w:?} {i}: {} for {num}", g[i]);
                let (gp, gm) = (ch.gradient(&bump(e)), ch.gradient(&bump(-e)));
                for j in 0..n {
                    assert!(close(h[j * n + i], (gp[j] - gm[j]) / (2.0 * e), 1e-6), "{w:?} {i} {j}");
                }
            }
            // gᵢ = p/wᵢ where no weight is 0
            if w.iter().all(|x| *x != 0.0) {
                let p = product(&w);
                assert!(others(&w).iter().zip(&w).all(|(g, x)| close(*g, p / x, 1e-14)));
            }
            // the sharpness is the largest curvature, under the bound
            let s = ch.sharpness(&w);
            assert!(s <= ch.curvature_bound(&w) + 1e-12 && close(s, ch.curvatures(&w)[0], 0.0));
        }
    }

    #[test]
    fn the_flow_keeps_every_difference_and_a_step_multiplies_each() {
        let mut rng = Rng::new(7);
        for layers in 1..=8 {
            for &(a, c) in &[(1.0, 1.0), (-0.6, 2.0), (1.8, 0.4)] {
                let ch = Chain::new(a, c);
                let w: Vec<f64> = (0..layers).map(|_| 0.9 * (1.0 + 0.3 * rng.normal() as f64)).collect();
                // the flow: by the library's own steps and by fixed short ones
                let f = ch.flow(&w, 2.0);
                let g = flow_by_steps(&ch, &w, 2.0, 20_000.0);
                assert!(f.iter().zip(&g).all(|(x, y)| close(*x, *y, 1e-9)), "{layers} {a}: {f:?} {g:?}");
                let (d0, d1) = (differences(&w), differences(&f));
                assert!(d0.iter().zip(&d1).all(|(x, y)| close(*x, *y, 1e-9)), "{layers} {a}");
                assert!(ch.loss(&f) <= ch.loss(&w));
                // one step: wᵢ² − wⱼ² times 1 − η²c²r²∏_{k≠i,j} w_k², for every pair, exactly
                for eta in [0.01, 0.2, 0.7] {
                    let r = ch.residual(&w);
                    let x = ch.step(&w, eta);
                    for i in 0..layers {
                        for j in 0..layers {
                            if i == j {
                                continue;
                            }
                            let m = all_but_two(&w, i, j);
                            let factor = 1.0 - eta * eta * c * c * r * r * m * m;
                            let (before, after) = (w[i] * w[i] - w[j] * w[j], x[i] * x[i] - x[j] * x[j]);
                            assert!(close(after, factor * before, 1e-12 * (1.0 + before.abs())), "{layers} {i} {j} {eta}");
                        }
                    }
                }
            }
        }
        // two layers: the factor is prod1's 1 − η²c²r² (the product over nothing is 1)
        let ch = Chain::new(1.0, 1.0);
        let w = [2.5, 0.004];
        let r = ch.residual(&w);
        let x = ch.step(&w, 0.3);
        assert!(close(imbalance2([x[0], x[1]]), (1.0 - 0.09 * r * r) * imbalance2(w), 1e-13));
    }

    #[test]
    fn a_balanced_start_follows_its_own_law() {
        for layers in 1..=8 {
            for &(a, c, w0) in &[(1.0, 1.0, 0.3), (1.0, 1.0, 0.6), (2.0, 0.5, 0.5), (-1.4, 1.5, 0.4), (0.5, 2.0, 1.3)] {
                let ch = Chain::new(a, c);
                let w = balanced_start(layers, a, w0);
                let p0 = product(&w);
                // ṗ = L c |p|^{2−2/L} (a − p), at the start and along the flow
                let g = ch.gradient(&w);
                let pdot: f64 = -others(&w).iter().zip(&g).map(|(o, gi)| o * gi).sum::<f64>();
                let l = layers as f64;
                let law = l * c * p0.abs().powf(2.0 - 2.0 / l) * (a - p0);
                assert!(close(pdot, law, 1e-12 * (1.0 + law.abs())), "{layers} {a} {w0}: {pdot} {law}");
                // the time to half-way (or, from above, to half-way back down to a), by
                // the quadrature, against the flow integrated step by step
                let goal = if p0.abs() < 0.5 * a.abs() { 0.5 * a } else { 0.5 * (p0 + a) };
                let t = balanced_time(layers, a, c, p0, goal);
                let stepped = ch.time_to(&w, goal, 1e5);
                match (t, stepped) {
                    (Some(t), Some(s)) => assert!(close(t, s, 1e-8 * (1.0 + t)), "{layers} {a} {w0}: {t} against {s}"),
                    _ => panic!("{layers} {a} {w0}: {t:?} {stepped:?}"),
                }
                // and the product at a time is the inverse of the time to a product
                if let Some(t) = t {
                    let p = balanced_product(layers, a, c, p0, t);
                    assert!(close(p, goal, 1e-9 * (1.0 + goal.abs())), "{layers}: {p} for {goal}");
                    // (the flow's own error over a long wait: about 1e-10 of the time, times ṗ)
                    let f = ch.flow(&w, t);
                    assert!(close(product(&f), goal, 1e-7), "{layers} {a} {w0}: {} for {goal}", product(&f));
                    // still balanced
                    assert!(f.iter().all(|x| close(x.abs(), f[0].abs(), 1e-9)));
                }
            }
        }
        // one layer: an exponential approach, no wait at all: half-way at ln(2(1 − p₀/a))/c ≤ ln 2/c
        for w0 in [1e-6, 0.01, 0.3] {
            let t = balanced_half(1, 1.0, 1.0, w0).unwrap_or(0.0);
            assert!(close(t, (2.0 * (1.0 - w0)).ln(), 1e-12) && t < 2f64.ln());
        }
        // nonsense and what cannot be reached have no time, and nothing panics
        assert!(
            balanced_time(3, 1.0, 1.0, 0.5, 1.0).is_none() && balanced_time(3, 1.0, 1.0, -0.1, 0.5).is_none() && balanced_time(3, 0.0, 1.0, 0.1, 0.2).is_none()
        );
        assert!(
            balanced_time(0, 1.0, 1.0, 0.1, 0.2).is_none() && balanced_time(3, f64::NAN, 1.0, 0.1, 0.2).is_none() && balanced_half(4, 1.0, 1.0, 0.95).is_none()
        );
        assert_eq!(balanced_time(5, 1.0, 1.0, 0.2, 0.2), Some(0.0));
    }

    /// The wait grows like a power of 1/w₀ for three layers and more: the half-way time
    /// less w₀^{−(L−2)}/((L−2)ca) settles to a constant as w₀ shrinks, so the ratio of the
    /// two goes to 1, and each tenfold smaller start waits about 10^{L−2} times as long.
    #[test]
    fn the_wait_grows_like_a_power_of_the_start() {
        for layers in 3..=8 {
            for &(a, c) in &[(1.0f64, 1.0f64), (2.0, 0.5), (0.4, 3.0)] {
                let mut rest = Vec::new();
                for k in 0..6 {
                    // starts whose product goes from 10⁻² down by tenfold steps of w₀^L
                    let w0 = 10f64.powf(-(2.0 + k as f64) / layers as f64) * a.powf(1.0 / layers as f64);
                    let t = balanced_half(layers, a, c, w0).unwrap_or(f64::NAN);
                    let law = wait_law(layers, a, c, w0).unwrap_or(f64::NAN);
                    rest.push(t - law);
                }
                // the remainders agree to a part in a hundred at the smallest starts
                let (x, y) = (rest[4], rest[5]);
                assert!(close(x, y, 0.01 * (1.0 + y.abs())), "{layers} {a} {c}: {rest:?}");
            }
        }
        // for two layers, a tenfold smaller w₀ adds ln(100)/(2ca), approached as w₀ shrinks
        let t: Vec<f64> = [1e-2, 1e-3, 1e-4].iter().map(|w| balanced_half(2, 1.0, 1.0, *w).unwrap_or(0.0)).collect();
        assert!(close(t[2] - t[1], 100f64.ln() / 2.0, 1e-6) && close(t[1] - t[0], 100f64.ln() / 2.0, 1e-4));
        assert!(wait_law(2, 1.0, 1.0, 0.1).is_none() && wait_law(3, 0.0, 1.0, 0.1).is_none());
    }

    #[test]
    fn the_rise_has_no_memory_of_the_start() {
        for layers in 1..=8 {
            for &(a, c) in &[(1.0, 1.0), (2.5, 0.4), (-0.7, 1.9)] {
                let rise = balanced_rise(layers, a, c).unwrap_or(f64::NAN);
                for w0 in [0.05f64, 0.2] {
                    let p0 = a.signum() * w0.powi(layers as i32);
                    if p0.abs() >= 0.1 * a.abs() {
                        continue;
                    }
                    let (t1, t9) = (balanced_time(layers, a, c, p0, 0.1 * a), balanced_time(layers, a, c, p0, 0.9 * a));
                    if let (Some(t1), Some(t9)) = (t1, t9) {
                        assert!(close(t9 - t1, rise, 1e-9 * rise), "{layers} {a} {w0}");
                    }
                }
                // R_L / (L c |a|^{2−2/L}), R_L by a plain quadrature in u
                let l = layers as f64;
                let r = integral(|u| 1.0 / (u.powf(2.0 - 2.0 / l) * (1.0 - u)), 0.1, 0.9, 16);
                assert!(close(rise, r / (l * c * a.abs().powf(2.0 - 2.0 / l)), 1e-10 * rise), "{layers} {a}");
            }
        }
        // one layer: ln 9 / c
        assert!(close(balanced_rise(1, 0.6, 2.0).unwrap_or(0.0), 9f64.ln() / 2.0, 1e-12));
    }

    #[test]
    fn the_origin_and_the_points_with_two_zeros() {
        for &a in &[1.0, -0.8] {
            let ch = Chain::new(a, 1.5);
            // two layers: a saddle, curvatures ±c|a|
            let k = ch.curvatures(&[0.0, 0.0]);
            assert!(close(k[0], 1.5 * a.abs(), 1e-14) && close(k[1], -1.5 * a.abs(), 1e-14));
            for layers in 3..=8 {
                // three or more: every first and second derivative is 0 at the origin
                let o = vec![0.0; layers];
                assert!(ch.gradient(&o).iter().all(|g| *g == 0.0) && ch.hessian(&o).iter().all(|h| *h == 0.0));
                // and every point with two weights 0 has gradient 0
                for i in 0..layers {
                    for j in i + 1..layers {
                        let w: Vec<f64> = (0..layers).map(|k| if k == i || k == j { 0.0 } else { 0.7 + 0.1 * k as f64 }).collect();
                        assert!(ch.gradient(&w).iter().all(|g| *g == 0.0), "{layers} {i} {j}");
                        assert!(matches!(ch.fate(&w, 0.1, 100), Fate::Stuck { steps: 0, .. }));
                    }
                }
                // with one weight 0 it is not 0
                let mut w = vec![0.8; layers];
                w[1] = 0.0;
                assert!(ch.gradient(&w).iter().any(|g| *g != 0.0));
            }
            // for two layers only the origin
            assert!(ch.gradient(&[0.0, 0.6]).iter().any(|g| *g != 0.0));
        }
    }

    #[test]
    fn the_floor_has_one_curvature_least_where_balanced() {
        let mut rng = Rng::new(3);
        for layers in 1..=8 {
            for &(a, c) in &[(1.0, 1.0), (-2.0, 0.5), (0.3, 2.0)] {
                let ch = Chain::new(a, c);
                let least = ch.flattest(layers);
                // the balanced point of the floor has sharpness L c |a|^{2−2/L}
                let b = balanced_start(layers, a, a.abs().powf(1.0 / layers as f64));
                assert!(close(ch.residual(&b), 0.0, 1e-12) && close(ch.sharpness(&b), least, 1e-9 * least), "{layers} {a}");
                for _ in 0..40 {
                    // a point of the floor: random sizes, the last fixed by the product
                    let mut w: Vec<f64> = (0..layers).map(|_| (0.8 * rng.normal() as f64).exp() * if rng.normal() < 0.0 { -1.0 } else { 1.0 }).collect();
                    let rest: f64 = w[..layers - 1].iter().product();
                    w[layers - 1] = a / rest;
                    assert!(close(ch.residual(&w), 0.0, 1e-12));
                    let k = ch.curvatures(&w);
                    let s = ch.floor_sharpness(&w);
                    // one curvature c·a²Σ1/wᵢ², the rest 0
                    assert!(close(k[0], s, 1e-9 * s) && k[1..].iter().all(|x| x.abs() < 1e-9 * s), "{layers}: {k:?}");
                    assert!(close(s, c * a * a * w.iter().map(|x| 1.0 / (x * x)).sum::<f64>(), 1e-10 * s));
                    assert!(s >= least * (1.0 - 1e-12), "{layers}: {s} < {least}");
                }
            }
        }
        // how the least sharpness changes with depth depends on |a|: for |a| ≥ 1/2 it
        // grows with every layer added, from one layer up to eight; for |a| = 0.1 it falls
        // from one layer to five and then grows
        for a in [0.5, 1.0, 2.0] {
            let s: Vec<f64> = (1..=8).map(|l| Chain::new(a, 1.0).flattest(l)).collect();
            assert!(s.windows(2).all(|p| p[1] > p[0] - 1e-12), "{a}: {s:?}");
        }
        let s: Vec<f64> = (1..=8).map(|l| Chain::new(0.1, 1.0).flattest(l)).collect();
        assert!(s.windows(2).take(4).all(|p| p[1] < p[0]) && s.windows(2).skip(4).all(|p| p[1] > p[0]), "{s:?}");
        // (from L to L + 1 it grows exactly when |a| > (L/(L + 1))^{L(L+1)/2})
        for layers in 1..8usize {
            let l = layers as f64;
            let edge = (l / (l + 1.0)).powf(l * (l + 1.0) / 2.0);
            for a in [0.98 * edge, 1.02 * edge] {
                let ch = Chain::new(a, 1.0);
                assert_eq!(ch.flattest(layers + 1) > ch.flattest(layers), a > edge, "{layers} {a}");
            }
        }
    }

    #[test]
    fn where_the_flow_ends() {
        let mut rng = Rng::new(11);
        for layers in 2..=6 {
            for &a in &[1.0, -0.7, 0.0] {
                let ch = Chain::new(a, 1.0);
                for _ in 0..12 {
                    let w: Vec<f64> = (0..layers).map(|_| 0.9 * rng.normal() as f64).collect();
                    let end = ch.flow_end(&w);
                    let long = ch.flow(&w, 400.0);
                    // (a start whose two smallest weights nearly tie creeps for a long time)
                    let mut sq: Vec<f64> = w.iter().map(|x| x * x).collect();
                    sq.sort_by(|x, y| x.total_cmp(y));
                    if sq[1] - sq[0] < 0.05 || a == 0.0 {
                        continue;
                    }
                    assert!(end.iter().zip(&long).all(|(x, y)| close(*x, *y, 1e-6)), "{layers} {a} {w:?}: {end:?} against {long:?}");
                    assert!(close(product(&end), a, 1e-12));
                    let (d0, d1) = (differences(&w), differences(&end));
                    assert!(d0.iter().zip(&d1).all(|(x, y)| close(*x, *y, 1e-9)));
                }
            }
        }
        // three layers from the wrong side: the smallest weight passes through 0
        let ch = Chain::new(1.0, 1.0);
        let w = [0.9, -0.2, 1.1];
        let end = ch.flow_end(&w);
        assert!(end[1] > 0.0 && end[0] > 0.0 && close(product(&end), 1.0, 1e-12));
        assert!(end.iter().zip(&ch.flow(&w, 300.0)).all(|(x, y)| close(*x, *y, 1e-6)));
        // two smallest tied on the wrong side: they go to 0 together, off the floor
        let w = [0.4, -0.4, 1.0];
        let end = ch.flow_end(&w);
        assert!(end[0] == 0.0 && end[1] == 0.0 && close(end[2], (1.0f64 - 0.16).sqrt(), 1e-12));
        let late = ch.flow(&w, 200.0);
        assert!(late[0].abs() < 0.01 && late[1].abs() < 0.01 && ch.loss(&late) > 0.49);
        // one layer: the slope; nonsense in, nonsense out
        assert_eq!(ch.flow_end(&[0.2]), vec![1.0]);
        assert!(ch.flow_end(&[f64::NAN, 1.0])[0].is_nan() && ch.flow_end(&[]).is_empty());
    }

    #[test]
    fn the_slice_is_kept_by_both_rules() {
        for layers in 2..=8 {
            for &(a, u, v) in &[(1.0, 0.3, 0.6), (1.0, 2.0, 0.2), (-0.8, 0.5, 0.5), (1.5, -0.4, 0.9)] {
                let ch = Chain::new(a, 1.0);
                let w = slice_start(layers, u, v);
                let f = ch.flow(&w, 3.0);
                assert!(f[1..].iter().all(|x| close(*x, f[1], 1e-12 * (1.0 + f[1].abs()))), "{layers}: {f:?}");
                let mut x = w.clone();
                for _ in 0..300 {
                    x = ch.step(&x, 0.05);
                }
                assert!(x[1..].iter().all(|y| close(*y, x[1], 1e-12 * (1.0 + x[1].abs()))), "{layers}: {x:?}");
                // the flow keeps u² − v²
                assert!(close(f[0] * f[0] - f[1] * f[1], u * u - v * v, 1e-9));
            }
            // the floor in the slice has product a and the sharpness formula
            for side in [1.0, -1.0] {
                for (u, v) in slice_floor(layers, 1.3, side, 3.0, 40).into_iter().map(|p| (p[0], p[1])) {
                    let w = slice_start(layers, u, v);
                    assert!(close(product(&w), 1.3, 1e-9 * (1.0 + u.abs())));
                    let want = 1.3 * 1.3 * (1.0 / (u * u) + (layers - 1) as f64 / (v * v));
                    assert!(close(slice_floor_sharpness(layers, 1.0, u, v), want, 1e-9 * want));
                }
            }
            // the stretch's ends have sharpness S
            for s in [5.0, 20.0] {
                for v in slice_stretch(layers, 1.3, 1.0, s) {
                    let u = 1.3 / v.powi(layers as i32 - 1);
                    assert!(close(slice_floor_sharpness(layers, 1.0, u, v), s, 1e-8 * s), "{layers} {s} {v}");
                }
            }
            assert!(slice_stretch(layers, 1.3, 1.0, 0.99 * Chain::new(1.3, 1.0).flattest(layers)).is_empty());
        }
    }

    #[test]
    fn a_row_of_matrices_learns_mode_by_mode_from_a_lined_up_start() {
        let mut rng = Rng::new(21);
        let target = Mat::random(3, 3, 1.0, &mut rng);
        let modes = target.svd();
        let row = Row::new(target.clone());
        for layers in [2usize, 3, 4] {
            // the gradients are the derivatives
            let ws: Vec<Mat> = (0..layers).map(|_| Mat::random(3, 3, 0.6, &mut rng)).collect();
            let g = row.gradients(&ws);
            let e = 1e-6;
            for i in 0..layers {
                for k in 0..9 {
                    let mut up = ws.clone();
                    up[i].at[k] += e;
                    let mut down = ws.clone();
                    down[i].at[k] -= e;
                    let num = (row.loss(&up) - row.loss(&down)) / (2.0 * e);
                    assert!(close(g[i].at[k], num, 1e-6), "{layers} {i} {k}");
                }
            }
            // the flow keeps WᵢᵀWᵢ − Wᵢ₊₁Wᵢ₊₁ᵀ
            let (f, done) = row.flow_for(&ws, 1.0, 1_000_000);
            assert!(done == 1.0);
            for (k0, k1) in row_kept(&ws).iter().zip(row_kept(&f)) {
                assert!(k0.plus(&k1, -1.0).square().sqrt() < 1e-8, "{layers}");
            }
            // a lined-up start: each mode a chain of its own with slope sₖ, scale 1
            let numbers: Vec<Vec<f64>> = (0..layers).map(|i| vec![0.3 + 0.05 * i as f64, 0.2, 0.4 - 0.03 * i as f64]).collect();
            let ws = row_aligned(&modes, &numbers, 3);
            let (f, _) = row.flow_for(&ws, 1.5, 1_000_000);
            let now = crate::math::product::strengths(&row_product(&f), &modes);
            for k in 0..3 {
                let start: Vec<f64> = numbers.iter().map(|r| r[k]).collect();
                let want = product(&Chain::new(modes.s[k], 1.0).flow(&start, 1.5));
                assert!(close(now[k], want, 1e-8), "{layers} mode {k}: {} for {want}", now[k]);
            }
            // and under descent, step for step
            let mut x = ws.clone();
            let mut chains: Vec<Vec<f64>> = (0..3).map(|k| numbers.iter().map(|r| r[k]).collect()).collect();
            for _ in 0..40 {
                x = row.step(&x, 0.1);
                for (k, ch) in chains.iter_mut().enumerate() {
                    *ch = Chain::new(modes.s[k], 1.0).step(ch, 0.1);
                }
            }
            let now = crate::math::product::strengths(&row_product(&x), &modes);
            for k in 0..3 {
                assert!(close(now[k], product(&chains[k]), 1e-10), "{layers} mode {k}");
            }
        }
        // the bounds are above the sharpness (two layers: product.rs's own, by its Hessian)
        for _ in 0..5 {
            let ws: Vec<Mat> = (0..2).map(|_| Mat::random(3, 3, 0.9, &mut rng)).collect();
            let task = Task::whitened(&target);
            let top = task.curvatures(&ws[0], &ws[1])[0];
            let w3: Vec<M3> = ws.iter().map(to_m3).collect();
            let fast = Row3 { target: to_m3(&target) }.curvature_bound(&w3);
            assert!(top <= fast * (1.0 + 1e-12) && fast <= row.curvature_bound(&ws) * (1.0 + 1e-9), "{top} {fast} {}", row.curvature_bound(&ws));
            assert!(spectral_bound(&ws[0]) >= ws[0].singular_values()[0] * (1.0 - 1e-12));
        }
        // the fixed-size row of 3 × 3 matrices is the same arithmetic
        for layers in 1..=8usize {
            let ws: Vec<Mat> = (0..layers).map(|_| Mat::random(3, 3, 0.45, &mut rng)).collect();
            let fast = Row3 { target: to_m3(&target) };
            let mut w3: Vec<M3> = ws.iter().map(to_m3).collect();
            let mut g3 = vec![[[0.0; 3]; 3]; layers];
            fast.gradients(&w3, &mut g3);
            for (a, b) in row.gradients(&ws).iter().zip(&g3) {
                assert!(a.plus(&Mat::from_fn(3, 3, |i, j| b[i][j]), -1.0).square() < 1e-24, "{layers}");
            }
            // (its bound takes each layer's largest singular value itself: no larger)
            assert!(close(fast.loss(&w3), row.loss(&ws), 1e-12) && fast.curvature_bound(&w3) <= row.curvature_bound(&ws) * (1.0 + 1e-9));
            for (w, m) in w3.iter().zip(&ws) {
                let sq = largest_eigen3(&mul3(&trans3(w), w));
                assert!(close(sq.sqrt(), m.singular_values()[0], 1e-10), "{layers}");
            }
            let (slow, _) = row.flow_for(&ws, 0.2, 1_000_000);
            fast.flow_for(&mut w3, 0.2, 1_000_000, 0.02);
            for (a, b) in slow.iter().zip(&w3) {
                assert!(a.plus(&Mat::from_fn(3, 3, |i, j| b[i][j]), -1.0).square().sqrt() < 1e-9, "{layers}");
            }
        }
        // two layers: product.rs's Task, whitened
        let ws: Vec<Mat> = (0..2).map(|_| Mat::random(3, 3, 0.5, &mut rng)).collect();
        let task = Task::whitened(&target);
        let (g1, g2) = task.gradients(&ws[0], &ws[1]);
        let g = row.gradients(&ws);
        assert!(g[0].plus(&g1, -1.0).square() < 1e-24 && g[1].plus(&g2, -1.0).square() < 1e-24);
        assert!(close(row.loss(&ws), task.loss(&ws[0], &ws[1]), 1e-12));
        // nothing panics on an empty row
        assert!(row.gradients(&[]).is_empty() && row_product(&[]).rows == 0 && row_kept(&[]).is_empty());
    }

    #[test]
    fn descent_from_a_balanced_start_can_settle_only_where_the_step_allows() {
        // a balanced start stays balanced under descent, and from a small one descent
        // settles on the balanced point for a step a little under 2/S and never over it
        for layers in 2..=8 {
            let ch = Chain::new(1.0, 1.0);
            let bound = 2.0 / ch.flattest(layers);
            assert!(balanced_settles(layers, 1.0, 1.0, 0.5, 0.9 * bound, 200_000), "{layers}");
            assert!(!balanced_settles(layers, 1.0, 1.0, 0.5, 1.02 * bound, 200_000), "{layers}");
            let mut x = balanced_start(layers, 1.0, 0.5);
            for _ in 0..50 {
                x = ch.step(&x, 0.5 * bound);
                assert!(x.iter().all(|y| close(*y, x[0], 1e-12)));
            }
        }
        // one layer: a line, which settles for every η < 2/c and no longer one
        assert!(balanced_settles(1, 1.0, 1.0, 0.3, 1.99, 200_000) && !balanced_settles(1, 1.0, 1.0, 0.3, 2.01, 200_000));
        // the one-number run gives the whole row's verdict, except where the run is
        // chaotic and rounding decides, after thousands of steps, between "still moving"
        // and "thrown off" (only with steps far beyond 2/S)
        let mut seen = [0usize; 5];
        let (mut tried, mut differ) = (0, 0);
        for layers in 1..=8 {
            for &(a, c) in &[(1.0, 1.0), (-0.8, 2.0), (2.0, 0.5), (0.0, 1.0)] {
                for size in [0.05, 0.3, 0.9, 1.4, 2.0] {
                    for k in 0..14 {
                        let eta = 0.01 * 1.6f64.powi(k);
                        let whole = Chain::new(a, c).fate(&balanced_start(layers, a, size), eta, 20_000).verdict();
                        let one = balanced_fate(layers, a, c, size, eta, 20_000);
                        tried += 1;
                        if whole != one {
                            differ += 1;
                            let bound = 2.0 / Chain::new(a, c).flattest(layers);
                            assert!(eta > 2.0 * bound && [whole, one].contains(&Verdict::Wanders), "{layers} {a} {c} {size} {eta}: {whole:?} {one:?}");
                        }
                        seen[one as usize] += 1;
                    }
                }
            }
        }
        assert!(differ * 100 <= tried, "{differ} of {tried}");
        // (every verdict but one comes up)
        assert!(seen.iter().filter(|n| **n > 0).count() >= 4, "{seen:?}");
    }

    #[test]
    fn the_fast_sharpness_is_the_largest_curvature() {
        let mut rng = Rng::new(5);
        for layers in 1..=8 {
            for &(a, c) in &[(1.0, 1.0), (-1.5, 0.7)] {
                let ch = Chain::new(a, c);
                let mut last: Option<Vec<f64>> = None;
                for k in 0..30 {
                    let w: Vec<f64> = (0..layers).map(|_| (0.1 + 0.04 * k as f64) * (1.0 + 0.5 * rng.normal() as f64)).collect();
                    let exact = ch.sharpness(&w);
                    let (fast, dir) = ch.sharpness_near(&w, last.as_deref(), 2000);
                    assert!(close(fast, exact, 1e-9 * (1.0 + exact.abs())), "{layers} {a} {k}: {fast} for {exact}");
                    last = Some(dir);
                }
                // at the origin (every curvature 0 for three layers and more) and on the floor
                let (zero, _) = ch.sharpness_near(&vec![0.0; layers], None, 50);
                assert!(close(zero, ch.sharpness(&vec![0.0; layers]), 1e-12));
            }
        }
    }
}
