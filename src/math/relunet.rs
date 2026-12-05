//! Two layers with a (leaky) ReLU between them, y = Σⱼ w₁ⱼ σ(w₂ⱼ · x), for inputs x in
//! the plane and one output, fitted by least squares: for the scene `prodrelu`.
//!
//! Notation, the section's own: W₂ acts first. Hidden unit j has inner weights w₂ⱼ, a
//! point of the plane (row j of W₂), and an outer weight w₁ⱼ (entry j of W₁). Between
//! the two layers each unit applies σ(z) = z for z > 0 and ρz for z ≤ 0: ρ = 0 is the
//! ReLU, 0 < ρ < 1 a leaky ReLU, and ρ = 1 no nonlinearity at all, which is exactly the
//! two linear layers of [`crate::math::product`] with two inputs and one output.
//!
//! The weights of h units are one list of 3h numbers, unit j at places 3j, 3j + 1,
//! 3j + 2: (w₁ⱼ, the first and the second entry of w₂ⱼ).
//!
//! What is here: the loss and its gradient, one step of gradient descent, gradient
//! flow (Dormand and Prince's pair of Runge–Kutta methods with a step that adapts, so
//! that it shortens where an input crosses from one side of a unit to the other and the
//! right-hand side jumps), what each unit keeps ([`kept`]), the pull of the residual on
//! a unit pointing in each direction ([`Net::pull`], the G(θ) of the scene), the Hessian
//! with every unit's on/off pattern held and its largest eigenvalue, and the best fit
//! by units whose directions are held ([`Net::best_with`]).
//!
//! Everything is f64. Nothing panics on any number a control can produce: weights whose
//! length is not a multiple of three have their last unit ignored, an empty data set has
//! loss 0, and what is not a number gives what is not a number.

use super::linalg;
use super::product::{Mat, Task};
use super::rng::Rng;
use super::stats::normal;

/// σ(z): z on the on side (z > 0), ρz on the off side.
pub fn act(z: f64, leak: f64) -> f64 {
    if z > 0.0 {
        z
    } else {
        leak * z
    }
}

/// σ′(z): 1 on the on side, ρ on the off side (and at z = 0, where σ has a corner, ρ:
/// σ′(0)·0 = σ(0) = 0 whatever is taken there, which is all the arithmetic below needs).
pub fn act_slope(z: f64, leak: f64) -> f64 {
    if z > 0.0 {
        1.0
    } else {
        leak
    }
}

/// `n` inputs evenly round an arc of the unit circle `arc` radians long whose middle is
/// at the angle `centre`: at the angles centre − arc/2 + arc·(k + ½)/n, k = 0 … n − 1.
/// Round a whole circle (arc = 2π) they are evenly spaced, 2π/n apart, and for n ≥ 3
/// the mean of xxᵀ is ½I.
pub fn circle(n: usize, arc: f64, centre: f64) -> Vec<[f64; 2]> {
    (0..n)
        .map(|k| {
            let a = centre - 0.5 * arc + arc * (k as f64 + 0.5) / n as f64;
            [a.cos(), a.sin()]
        })
        .collect()
}

/// A random start for `units` units: each entry of every w₂ⱼ normal with standard
/// deviation `size`, from a seeded generator; w₁ⱼ normal with the same spread, or, if
/// `balanced`, of the size of w₂ⱼ (|w₁ⱼ| = |w₂ⱼ|) with the sign it was drawn with.
pub fn start(units: usize, size: f64, balanced: bool, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut w = Vec::with_capacity(3 * units);
    for _ in 0..units {
        let (a, b) = (size * normal(&mut rng), size * normal(&mut rng));
        let out = size * normal(&mut rng);
        let out = if balanced {
            if out < 0.0 {
                -a.hypot(b)
            } else {
                a.hypot(b)
            }
        } else {
            out
        };
        w.extend_from_slice(&[out, a, b]);
    }
    w
}

/// The number of whole units in a list of weights.
pub fn units(w: &[f64]) -> usize {
    w.len() / 3
}

/// Unit j's weights: (w₁ⱼ, w₂ⱼ). Zeros beyond the list.
pub fn unit(w: &[f64], j: usize) -> (f64, [f64; 2]) {
    match w.get(3 * j..3 * j + 3) {
        Some(u) => (u[0], [u[1], u[2]]),
        None => (0.0, [0.0, 0.0]),
    }
}

/// w₁ⱼ² − |w₂ⱼ|² for each unit: what gradient flow keeps, unit by unit, for every ρ.
/// (Because σ(z) = σ′(z)·z, the flow moves w₁ⱼ² and |w₂ⱼ|² at the same rate.) One step
/// of gradient descent changes it by η²(g₁ⱼ² − |g₂ⱼ|²), g₁ⱼ and g₂ⱼ the unit's two
/// gradients.
pub fn kept(w: &[f64]) -> Vec<f64> {
    (0..units(w))
        .map(|j| {
            let (o, i) = unit(w, j);
            o * o - i[0] * i[0] - i[1] * i[1]
        })
        .collect()
}

/// The angle of unit j's inner weights w₂ⱼ, from −π to π (0 when w₂ⱼ = 0, where it has
/// no direction).
pub fn direction(w: &[f64], j: usize) -> f64 {
    let (_, i) = unit(w, j);
    if i[0] == 0.0 && i[1] == 0.0 {
        0.0
    } else {
        i[1].atan2(i[0])
    }
}

/// Unit j's size |w₁ⱼ|·|w₂ⱼ|: how strongly it can answer (its half-cosine round the
/// circle has this height).
pub fn size(w: &[f64], j: usize) -> f64 {
    let (o, i) = unit(w, j);
    o.abs() * i[0].hypot(i[1])
}

/// The unit vector at angle θ.
pub fn heading(theta: f64) -> [f64; 2] {
    [theta.cos(), theta.sin()]
}

/// The data, and the slope on the off side: the problem.
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    /// The inputs (points of the plane).
    pub xs: Vec<[f64; 2]>,
    /// Their targets.
    pub ys: Vec<f64>,
    /// ρ, the slope on the off side: 0 for the ReLU, 1 for no nonlinearity.
    pub leak: f64,
}

impl Net {
    pub fn new(xs: Vec<[f64; 2]>, ys: Vec<f64>, leak: f64) -> Net {
        Net { xs, ys, leak }
    }

    /// The number of data points used: inputs that have a target.
    fn count(&self) -> usize {
        self.xs.len().min(self.ys.len())
    }

    /// The network's output at x: Σⱼ w₁ⱼ σ(w₂ⱼ · x). It is the same along every ray
    /// from the origin: f(λx) = λ f(x) for λ > 0, so its values round the unit circle
    /// are all there is to it.
    pub fn output(&self, w: &[f64], x: [f64; 2]) -> f64 {
        w.chunks_exact(3).map(|u| u[0] * act(u[1] * x[0] + u[2] * x[1], self.leak)).sum()
    }

    /// Unit j's own part of the output at x: w₁ⱼ σ(w₂ⱼ · x).
    pub fn part(&self, w: &[f64], j: usize, x: [f64; 2]) -> f64 {
        let (o, i) = unit(w, j);
        o * act(i[0] * x[0] + i[1] * x[1], self.leak)
    }

    /// The residuals rᵢ = f(xᵢ) − yᵢ.
    pub fn residuals(&self, w: &[f64]) -> Vec<f64> {
        (0..self.count()).map(|i| self.output(w, self.xs[i]) - self.ys[i]).collect()
    }

    /// L = ½ · mean (f(xᵢ) − yᵢ)².
    pub fn loss(&self, w: &[f64]) -> f64 {
        let n = self.count();
        if n == 0 {
            return 0.0;
        }
        0.5 * self.residuals(w).iter().map(|r| r * r).sum::<f64>() / n as f64
    }

    /// The gradient of the loss, written into `out` (as long as `w`): for unit j,
    /// ∂L/∂w₁ⱼ = mean rᵢ σ(w₂ⱼ · xᵢ) and ∂L/∂w₂ⱼ = w₁ⱼ · mean rᵢ σ′(w₂ⱼ · xᵢ) xᵢ.
    pub fn gradient_into(&self, w: &[f64], out: &mut [f64]) {
        for g in out.iter_mut() {
            *g = 0.0;
        }
        let n = self.count();
        if n == 0 {
            return;
        }
        let per = 1.0 / n as f64;
        let rho = self.leak;
        for i in 0..n {
            let [x0, x1] = self.xs[i];
            let r = (self.output(w, [x0, x1]) - self.ys[i]) * per;
            for (u, g) in w.chunks_exact(3).zip(out.chunks_exact_mut(3)) {
                let z = u[1] * x0 + u[2] * x1;
                g[0] += r * act(z, rho);
                let s = r * u[0] * act_slope(z, rho);
                g[1] += s * x0;
                g[2] += s * x1;
            }
        }
    }

    /// What gradient flow follows: the gradient, written into `out`, except where a
    /// unit's edge lies on an input (|w₂ⱼ · xₖ| ≤ [`EDGE`]·|w₂ⱼ||xₖ|) and the flow on each
    /// side of the edge carries w₂ⱼ towards it. There the loss has a crease along the
    /// edge, and the flow slides along it (the steepest way down that stays in the
    /// crease): the part of ∂L/∂w₂ⱼ across the edge is left out. In the plane every
    /// input on a unit's edge lies along the one line e at right angles to w₂ⱼ (an
    /// input and its opposite together, where the data have both), and the two sides
    /// are w₂ⱼ · e > 0, where the inputs along +e are on and those along −e off, and
    /// w₂ⱼ · e < 0, the other way round. The two sides' gradients differ only along e,
    /// by the sum over those inputs of ±(1 − ρ) w₁ⱼ rₖ (xₖ · e) / N, so what is left
    /// is the same from either side; w₁ⱼ's gradient does not jump at an edge; and w₂ⱼ
    /// stays at right angles to e, so the slide moves |w₂ⱼ| no differently and keeps
    /// w₁ⱼ² − |w₂ⱼ|² as the rest of the flow does. With ρ = 1 there is no edge and this
    /// is the gradient.
    pub fn flow_gradient_into(&self, w: &[f64], out: &mut [f64]) {
        self.gradient_into(w, out);
        let n = self.count();
        if n == 0 || self.leak == 1.0 {
            return;
        }
        let per = 1.0 / n as f64;
        for (j, u) in w.chunks_exact(3).enumerate() {
            let len = u[1].hypot(u[2]);
            if len == 0.0 || u[0] == 0.0 {
                continue;
            }
            // the line the edge's inputs lie along, and the gradient across the edge as
            // each side has it: what was computed (an input with z ≤ 0 counting as
            // off), with each input of the edge put on or off as that side has it
            let e = [-u[2] / len, u[1] / len];
            let g = &mut out[3 * j..3 * j + 3];
            let computed = g[1] * e[0] + g[2] * e[1];
            let (mut plus, mut minus, mut any) = (computed, computed, false);
            for k in 0..n {
                let x = self.xs[k];
                let xl = x[0].hypot(x[1]);
                let z = u[1] * x[0] + u[2] * x[1];
                if xl == 0.0 || z.abs() > EDGE * len * xl {
                    continue;
                }
                any = true;
                let along = x[0] * e[0] + x[1] * e[1];
                let weight = per * (self.output(w, x) - self.ys[k]) * u[0] * along;
                let slope = |on: bool| if on { 1.0 } else { self.leak };
                plus += weight * (slope(along > 0.0) - act_slope(z, self.leak));
                minus += weight * (slope(along < 0.0) - act_slope(z, self.leak));
            }
            // (the flow is −g: on the side w₂ⱼ · e > 0 it moves w₂ⱼ · e by −plus, on the
            // other by −minus; both towards the edge when plus ≥ 0 ≥ minus)
            if any && plus >= 0.0 && minus <= 0.0 {
                g[1] -= computed * e[0];
                g[2] -= computed * e[1];
            }
        }
    }

    /// The gradient of the loss.
    pub fn gradient(&self, w: &[f64]) -> Vec<f64> {
        let mut g = vec![0.0; w.len()];
        self.gradient_into(w, &mut g);
        g
    }

    /// One step of gradient descent of length η: w − η∇L.
    pub fn step(&self, w: &[f64], eta: f64) -> Vec<f64> {
        let g = self.gradient(w);
        w.iter().zip(&g).map(|(a, b)| a - eta * b).collect()
    }

    /// The pull of the residual on a unit pointing at angle θ:
    /// G(θ) = −mean rᵢ σ(x̂(θ) · xᵢ), with the residuals of the weights `w`.
    ///
    /// Under gradient flow, at every moment and for every unit (away from the instants
    /// when an input crosses its edge), with θⱼ its direction:
    /// dw₁ⱼ/dt = |w₂ⱼ| G(θⱼ), d|w₂ⱼ|/dt = w₁ⱼ G(θⱼ) and dθⱼ/dt = (w₁ⱼ/|w₂ⱼ|) G′(θⱼ).
    /// So a balanced unit (|w₁ⱼ| = |w₂ⱼ|) turns uphill on G if w₁ⱼ > 0 and downhill if
    /// w₁ⱼ < 0, at the speed |G′(θⱼ)|, and its size grows at the rate ±G(θⱼ) (+ for
    /// w₁ⱼ > 0). While all the weights are tiny the residual is about −y and G is
    /// [`Net::pull_at_start`].
    pub fn pull(&self, w: &[f64], theta: f64) -> f64 {
        let n = self.count();
        if n == 0 {
            return 0.0;
        }
        let u = heading(theta);
        let mut sum = 0.0;
        for i in 0..n {
            let x = self.xs[i];
            let r = self.output(w, x) - self.ys[i];
            sum -= r * act(u[0] * x[0] + u[1] * x[1], self.leak);
        }
        sum / n as f64
    }

    /// The same for many angles at once (the residuals worked out once).
    pub fn pulls(&self, w: &[f64], thetas: &[f64]) -> Vec<f64> {
        let n = self.count();
        if n == 0 {
            return vec![0.0; thetas.len()];
        }
        let r = self.residuals(w);
        thetas
            .iter()
            .map(|t| {
                let u = heading(*t);
                -(0..n).map(|i| r[i] * act(u[0] * self.xs[i][0] + u[1] * self.xs[i][1], self.leak)).sum::<f64>() / n as f64
            })
            .collect()
    }

    /// G(θ) = mean yᵢ σ(x̂(θ) · xᵢ): the pull while every weight is still tiny (the
    /// residual −y of the network that answers 0 everywhere). With ρ = 1 it is
    /// x̂(θ) · mean yᵢxᵢ, a cosine with one top and one bottom. With the inputs in opposite
    /// pairs (x and −x both inputs), σ(z) − σ(−z) = (1 + ρ)z makes it (1 + ρ)/2 times that
    /// cosine for a target with y(−x) = −y(x), and (1 − ρ) times the ReLU's pull for one
    /// with y(−x) = y(x) (whose cosine is 0).
    pub fn pull_at_start(&self, theta: f64) -> f64 {
        self.pull(&[], theta)
    }

    /// d/dθ of [`Net::pull`]: −mean rᵢ σ′(x̂ · xᵢ) (x̂′ · xᵢ), x̂′ the unit vector a
    /// quarter turn on from x̂(θ).
    pub fn pull_slope(&self, w: &[f64], theta: f64) -> f64 {
        let n = self.count();
        if n == 0 {
            return 0.0;
        }
        let (u, v) = (heading(theta), [-theta.sin(), theta.cos()]);
        let mut sum = 0.0;
        for i in 0..n {
            let x = self.xs[i];
            let r = self.output(w, x) - self.ys[i];
            sum -= r * act_slope(u[0] * x[0] + u[1] * x[1], self.leak) * (v[0] * x[0] + v[1] * x[1]);
        }
        sum / n as f64
    }

    /// Whether unit j is dark: with ρ = 0, no input lies on its on side (w₂ⱼ · xᵢ > 0),
    /// so both its gradients are 0 and gradient flow and descent leave it where it is
    /// for ever. With ρ > 0 no unit is dark (only a unit with w₁ⱼ = 0 and w₂ⱼ = 0, which
    /// is not a unit at all, has no gradient whatever the residual).
    pub fn dark(&self, w: &[f64], j: usize) -> bool {
        let (_, i) = unit(w, j);
        self.leak == 0.0 && (0..self.count()).all(|k| i[0] * self.xs[k][0] + i[1] * self.xs[k][1] <= 0.0)
    }

    /// The Hessian of the loss with every unit's on/off pattern held (σ″ = 0: the
    /// curvature of the piece of the loss the weights are on), a symmetric 3h × 3h
    /// matrix row by row: mean over the data of ∇f ∇fᵀ + r·∇²f, where ∇²f couples only
    /// w₁ⱼ with w₂ⱼ, through σ′(w₂ⱼ · x) x.
    pub fn hessian(&self, w: &[f64]) -> Vec<f64> {
        let m = 3 * units(w);
        let mut h = vec![0.0; m * m];
        let n = self.count();
        if n == 0 || m == 0 {
            return h;
        }
        let per = 1.0 / n as f64;
        let rho = self.leak;
        let mut g = vec![0.0; m];
        for i in 0..n {
            let x = self.xs[i];
            let r = self.output(w, x) - self.ys[i];
            for (j, u) in w.chunks_exact(3).enumerate() {
                let z = u[1] * x[0] + u[2] * x[1];
                let s = act_slope(z, rho);
                g[3 * j] = act(z, rho);
                g[3 * j + 1] = u[0] * s * x[0];
                g[3 * j + 2] = u[0] * s * x[1];
                // r ∂²f/∂w₁ⱼ∂w₂ⱼ
                for d in 0..2 {
                    let v = per * r * s * x[d];
                    h[(3 * j) * m + 3 * j + 1 + d] += v;
                    h[(3 * j + 1 + d) * m + 3 * j] += v;
                }
            }
            for a in 0..m {
                if g[a] != 0.0 {
                    let ga = per * g[a];
                    for b in 0..m {
                        h[a * m + b] += ga * g[b];
                    }
                }
            }
        }
        h
    }

    /// The sharpness: the largest eigenvalue of [`Net::hessian`] (the on/off pattern
    /// held), by repeated products with it shifted up by mean |rᵢ| |xᵢ| (no eigenvalue
    /// of the shifted matrix is negative, so the largest is the one brought out),
    /// started from `from` if given (the direction found a moment ago, which makes the
    /// search short) and otherwise from a fixed direction. At most `most` products;
    /// right to about 1e-10 of the scale when they are enough. Gives the value and its
    /// direction.
    pub fn sharpness(&self, w: &[f64], from: Option<&[f64]>, most: usize) -> (f64, Vec<f64>) {
        let m = 3 * units(w);
        if m == 0 || !w.iter().all(|v| v.is_finite()) {
            return (f64::NAN, vec![0.0; m]);
        }
        let h = self.hessian(w);
        let n = self.count().max(1);
        let shift = (0..self.count()).map(|i| (self.output(w, self.xs[i]) - self.ys[i]).abs() * self.xs[i][0].hypot(self.xs[i][1])).sum::<f64>() / n as f64;
        let scale = h.iter().map(|v| v.abs()).fold(0.0, f64::max).max(shift).max(1e-300);
        let fresh = || (0..m).map(|k| ((k as f64 + 1.0) * 0.618_033_988_749_895).fract() + 0.25).collect::<Vec<f64>>();
        let mut v: Vec<f64> = match from {
            Some(f) if f.len() == m && f.iter().all(|x| x.is_finite()) && f.iter().any(|x| *x != 0.0) => f.to_vec(),
            _ => fresh(),
        };
        let unit_len = |v: &mut Vec<f64>| {
            let len = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if len > 0.0 && len.is_finite() {
                v.iter_mut().for_each(|x| *x /= len);
                true
            } else {
                false
            }
        };
        if !unit_len(&mut v) {
            v = fresh();
            unit_len(&mut v);
        }
        let mut value = f64::NAN;
        let mut hv = vec![0.0; m];
        for _ in 0..most.max(1) {
            for a in 0..m {
                hv[a] = (0..m).map(|b| h[a * m + b] * v[b]).sum();
            }
            let now: f64 = hv.iter().zip(&v).map(|(a, b)| a * b).sum();
            let mut next: Vec<f64> = hv.iter().zip(&v).map(|(a, b)| a + shift * b).collect();
            if !unit_len(&mut next) {
                // (the Hessian is 0 along v and the shift is 0: every curvature is 0)
                value = now;
                break;
            }
            let moved: f64 = next.iter().zip(&v).map(|(a, b)| (a - b) * (a - b)).sum();
            v = next;
            let settled = (now - value).abs() <= 1e-10 * scale && moved <= 1e-14;
            value = now;
            if settled {
                break;
            }
        }
        (value, v)
    }

    /// Every curvature (the eigenvalues of [`Net::hessian`]), largest first: by the whole
    /// matrix, for checking.
    pub fn curvatures(&self, w: &[f64]) -> Vec<f64> {
        let m = 3 * units(w);
        if m == 0 {
            return Vec::new();
        }
        linalg::eig_sym(&self.hessian(w), m).0
    }

    /// The same data as a problem for two linear layers ([`Task::from_samples`]): with
    /// ρ = 1 the network is exactly those layers, W₁ the row of the w₁ⱼ and W₂ the rows
    /// w₂ⱼ, and its loss, gradients and steps are theirs.
    pub fn task(&self) -> Task {
        let n = self.count();
        let xs = Mat::from_fn(n, 2, |i, k| self.xs[i][k]);
        let ys = Mat::from_fn(n, 1, |i, _| self.ys[i]);
        Task::from_samples(&xs, &ys)
    }

    /// The best fit by units whose directions are held at the angles `dirs`, their outer
    /// weights free (each unit's w₂ⱼ of length 1: a longer one is the same unit with a
    /// larger w₁ⱼ): least squares on the features σ(x̂(θⱼ) · x). Gives the outer weights
    /// and the least loss. (Directions that give the same feature on the data share its
    /// weight evenly: a hair of ridge, 1e-12 of the scale, picks that fit.)
    pub fn best_with(&self, dirs: &[f64]) -> (Vec<f64>, f64) {
        let (n, k) = (self.count(), dirs.len());
        if n == 0 || k == 0 {
            let w: Vec<f64> = Vec::new();
            return (vec![0.0; k], self.loss(&w));
        }
        let feats: Vec<Vec<f64>> = dirs
            .iter()
            .map(|t| {
                let u = heading(*t);
                (0..n).map(|i| act(u[0] * self.xs[i][0] + u[1] * self.xs[i][1], self.leak)).collect()
            })
            .collect();
        let mut gram = vec![0.0; k * k];
        let mut rhs = vec![0.0; k];
        for a in 0..k {
            for b in 0..k {
                gram[a * k + b] = (0..n).map(|i| feats[a][i] * feats[b][i]).sum::<f64>() / n as f64;
            }
            rhs[a] = (0..n).map(|i| feats[a][i] * self.ys[i]).sum::<f64>() / n as f64;
        }
        let top = (0..k).map(|a| gram[a * k + a]).fold(0.0, f64::max).max(1e-300);
        for a in 0..k {
            gram[a * k + a] += 1e-12 * top;
        }
        let c = linalg::solve(&mut gram.clone(), &mut rhs.clone(), k).unwrap_or_else(|| vec![0.0; k]);
        let w: Vec<f64> = dirs.iter().zip(&c).flat_map(|(t, c)| [*c, t.cos(), t.sin()]).collect();
        let loss = self.loss(&w);
        (c, loss)
    }
}

// ----- gradient flow ----------------------------------------------------------------------

/// Dormand and Prince's coefficients: a fifth-order Runge–Kutta step with a fourth-order
/// one inside it, whose difference estimates the error.
const DP_A: [[f64; 6]; 6] = [
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0],
    [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0],
    [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
];
const DP_B5: [f64; 7] = [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0];
const DP_B4: [f64; 7] = [5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0, -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0];

/// How near an input a unit's edge must be for the flow to slide along it: this share
/// of |w₂ⱼ||xₖ| (see [`Net::flow_gradient_into`]).
pub const EDGE: f64 = 1e-7;

/// How much error a step of the flow may make: this share of the largest weight. And the
/// longest step it may take.
pub const FLOW_TOL: f64 = 1e-9;
pub const FLOW_LONGEST: f64 = 0.5;

/// Gradient flow, ẇ = −∇L, followed from a start in steps whose length adapts to keep
/// each step's error below [`FLOW_TOL`] of the largest weight: short where an input
/// crosses a unit's edge (the right-hand side jumps there, since σ′ does), long where
/// little happens. `advance` goes on to a given time and can be called again to go
/// further, so a scene can work it out a slice at a time.
#[derive(Clone, Debug)]
pub struct Flow {
    /// The weights now, and the time they are at.
    pub w: Vec<f64>,
    pub t: f64,
    /// The steps taken (accepted and refused), for the cost.
    pub steps: usize,
    tol: f64,
    next: f64,
    k: Vec<Vec<f64>>,
    have_first: bool,
}

impl Flow {
    pub fn new(w: Vec<f64>) -> Flow {
        Flow::with_tolerance(w, FLOW_TOL)
    }

    /// The same with another tolerance (for checking that the one used is enough).
    pub fn with_tolerance(w: Vec<f64>, tol: f64) -> Flow {
        let m = w.len();
        Flow { w, t: 0.0, steps: 0, tol, next: 0.01, k: vec![vec![0.0; m]; 7], have_first: false }
    }

    /// On to time `to` (the last step lands on it exactly), in at most `most` steps.
    /// Says whether it got there. Weights that stop being finite numbers stay where
    /// they were last finite, and the flow goes no further.
    pub fn advance(&mut self, net: &Net, to: f64, most: usize) -> bool {
        let m = self.w.len();
        let mut stage = vec![0.0; m];
        let mut taken = 0;
        if !to.is_finite() {
            return false;
        }
        while self.t < to {
            if taken >= most {
                return false;
            }
            taken += 1;
            self.steps += 1;
            if !self.have_first {
                net.flow_gradient_into(&self.w, &mut self.k[0]);
                self.have_first = true;
            }
            let want = self.next.min(FLOW_LONGEST);
            let dt = want.min(to - self.t);
            // the six stages after the first (the derivative is −∇L)
            for s in 1..7 {
                for c in 0..m {
                    let mut v = self.w[c];
                    for (r, a) in DP_A[s - 1].iter().enumerate().take(s) {
                        if *a != 0.0 {
                            v -= dt * a * self.k[r][c];
                        }
                    }
                    stage[c] = v;
                }
                let (_, rest) = self.k.split_at_mut(s);
                net.flow_gradient_into(&stage, &mut rest[0]);
            }
            // (the fifth-order result is the last stage's point)
            let mut err = 0.0f64;
            let mut big = 0.0f64;
            for c in 0..m {
                let e: f64 = (0..7).map(|r| (DP_B5[r] - DP_B4[r]) * self.k[r][c]).sum::<f64>() * dt;
                err = err.max(e.abs());
                big = big.max(self.w[c].abs()).max(stage[c].abs());
            }
            if !(stage.iter().all(|v| v.is_finite()) && err.is_finite()) {
                return false;
            }
            let ratio = if big > 0.0 { err / (self.tol * big) } else { 0.0 };
            if ratio <= 1.0 {
                self.t = if dt >= to - self.t { to } else { self.t + dt };
                self.w.copy_from_slice(&stage);
                // (the last stage's derivative is the next step's first)
                let last = std::mem::take(&mut self.k[6]);
                self.k[6] = std::mem::replace(&mut self.k[0], last);
                let grow = if ratio > 0.0 { (0.9 * ratio.powf(-0.2)).min(5.0) } else { 5.0 };
                // (a step cut short to land on `to` does not shorten the next)
                self.next = (dt * grow).max(if dt < want { want } else { 0.0 }).min(FLOW_LONGEST).max(1e-12);
            } else {
                self.next = (dt * (0.9 * ratio.powf(-0.25)).max(0.1)).max(1e-14);
            }
        }
        true
    }
}

/// Gradient flow from `w` for a time t (at most a million steps).
pub fn flow(net: &Net, w: &[f64], t: f64) -> Vec<f64> {
    let mut f = Flow::new(w.to_vec());
    f.advance(net, t.max(0.0), 1_000_000);
    f.w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flow_holds_an_edge_on_an_input_exactly_when_both_sides_carry_it_back() {
        // A unit is put with its edge on an input of a whole circle of an even number of
        // inputs (so the opposite input is on the edge too), among other units drawn at
        // random. The gradient on each side of the edge is found by turning the unit a
        // little either way: the flow should leave out the part across the edge exactly
        // when both sides' flows turn the unit back towards it, and be the gradient
        // otherwise. Both happen among the cases.
        let mut rng = Rng::new(11);
        let (mut held, mut free) = (0, 0);
        for case in 0..400 {
            let n = [8, 12, 24][case % 3];
            let xs = circle(n, std::f64::consts::TAU, 0.3);
            let ys: Vec<f64> = (0..n).map(|_| rng.normal() as f64).collect();
            let net = Net { xs: xs.clone(), ys, leak: [0.0, 0.3][case % 2] };
            let h = 4;
            let mut w: Vec<f64> = (0..3 * h).map(|_| rng.normal() as f64).collect();
            // unit 0: its inner weights at right angles to input 1, of length 0.7
            let x = xs[1];
            (w[1], w[2]) = (-0.7 * x[1], 0.7 * x[0]);
            let turned = |by: f64| {
                let mut v = w.clone();
                (v[1], v[2]) = (w[1] * by.cos() - w[2] * by.sin(), w[1] * by.sin() + w[2] * by.cos());
                net.gradient(&v)
            };
            // e, the line of the edge's inputs, is w₂ turned by a quarter; turning w₂ by
            // +δ moves it towards +e
            let e = [-w[2] / 0.7, w[1] / 0.7];
            let across = |g: &[f64]| g[1] * e[0] + g[2] * e[1];
            let (plus, minus) = (across(&turned(1e-6)), across(&turned(-1e-6)));
            if plus.abs() < 1e-4 || minus.abs() < 1e-4 {
                continue;
            }
            let mut flow = vec![0.0; w.len()];
            net.flow_gradient_into(&w, &mut flow);
            let plain = net.gradient(&w);
            if plus > 0.0 && minus < 0.0 {
                held += 1;
                assert!(across(&flow).abs() < 1e-12, "{case}: {}", across(&flow));
                // (and nothing else of the gradient is touched)
                assert!((flow[0] - plain[0]).abs() < 1e-12 && ((flow[1] - plain[1]) * w[1] + (flow[2] - plain[2]) * w[2]).abs() < 1e-12);
            } else {
                free += 1;
                assert!((0..3).all(|q| (flow[q] - plain[q]).abs() < 1e-12), "{case}: {plus} {minus}");
            }
            assert!((3..3 * h).all(|q| (flow[q] - plain[q]).abs() < 1e-12));
        }
        assert!(held > 20 && free > 100, "{held} {free}");
    }
    use crate::math::product::{aligned, Pair};
    use std::f64::consts::PI;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The three targets of the scene on inputs round a circle.
    fn data(n: usize, which: usize, leak: f64) -> Net {
        let xs = circle(n, 2.0 * PI, 0.5 * PI);
        let ys = xs
            .iter()
            .map(|x| match which {
                0 => x[0],
                1 => x[0].abs(),
                _ => act(x[0], 0.0) - 0.5 * act(-0.5 * x[0] + 0.75f64.sqrt() * x[1], 0.0),
            })
            .collect();
        Net::new(xs, ys, leak)
    }

    /// How near the nearest input is to any unit's edge, |w₂ⱼ · xᵢ| / |w₂ⱼ|.
    fn margin(net: &Net, w: &[f64]) -> f64 {
        let mut least = f64::INFINITY;
        for j in 0..units(w) {
            let (_, i) = unit(w, j);
            let len = i[0].hypot(i[1]);
            for x in &net.xs {
                least = least.min((i[0] * x[0] + i[1] * x[1]).abs() / len);
            }
        }
        least
    }

    #[test]
    fn the_gradient_is_the_derivative() {
        for (k, leak) in [0.0, 0.3, 1.0].into_iter().enumerate() {
            for which in 0..3 {
                let net = data(24, which, leak);
                for seed in 1..6u64 {
                    let w = start(5, 0.7, seed % 2 == 0, seed + 10 * k as u64);
                    assert!(margin(&net, &w) > 1e-4);
                    let g = net.gradient(&w);
                    let e = 1e-7;
                    for c in 0..w.len() {
                        let (mut a, mut b) = (w.clone(), w.clone());
                        a[c] += e;
                        b[c] -= e;
                        let num = (net.loss(&a) - net.loss(&b)) / (2.0 * e);
                        assert!(close(g[c], num, 1e-7), "ρ = {leak}, target {which}, seed {seed}, entry {c}: {} for {num}", g[c]);
                    }
                    // the output at a point is the sum of the units' parts
                    let x = [0.3, -0.8];
                    assert!(close(net.output(&w, x), (0..5).map(|j| net.part(&w, j, x)).sum::<f64>(), 1e-14));
                    // and it is the same along every ray from the origin
                    assert!(close(net.output(&w, [0.9, -2.4]), 3.0 * net.output(&w, x), 1e-12));
                }
            }
        }
    }

    #[test]
    fn with_no_nonlinearity_it_is_two_linear_layers() {
        for which in 0..3 {
            let net = data(24, which, 1.0);
            let task = net.task();
            // round a whole circle the inputs' second moments are ½I
            assert!(task.cov.plus(&Mat::identity(2).scaled(0.5), -1.0).square() < 1e-28);
            for seed in 1..5u64 {
                let w = start(4, 0.6, false, seed);
                let w1 = Mat::from_fn(1, 4, |_, j| w[3 * j]);
                let w2 = Mat::from_fn(4, 2, |j, d| w[3 * j + 1 + d]);
                assert!(close(net.loss(&w), task.loss(&w1, &w2), 1e-14));
                let (g1, g2) = task.gradients(&w1, &w2);
                let g = net.gradient(&w);
                for j in 0..4 {
                    assert!(close(g[3 * j], g1.get(0, j), 1e-14) && close(g[3 * j + 1], g2.get(j, 0), 1e-14) && close(g[3 * j + 2], g2.get(j, 1), 1e-14));
                }
                let (s1, s2) = task.step(&w1, &w2, 0.3);
                let s = net.step(&w, 0.3);
                assert!((0..4).all(|j| close(s[3 * j], s1.get(0, j), 1e-14) && close(s[3 * j + 1], s2.get(j, 0), 1e-14)));
            }
        }
        // the one mode: the best line is A = 2·mean(y x), its slope s = |A|, and from a
        // start lined up with it the strength moves as the pair with slope s and scale
        // ½ (the mean of (v·x)² round the circle), under the flow and under descent
        for which in [0, 2] {
            let net = data(24, which, 1.0);
            let task = net.task();
            let best = task.best();
            let a: Vec<f64> = (0..2).map(|d| 2.0 * net.xs.iter().zip(&net.ys).map(|(x, y)| y * x[d]).sum::<f64>() / 24.0).collect();
            assert!(close(best.get(0, 0), a[0], 1e-12) && close(best.get(0, 1), a[1], 1e-12));
            let modes = best.svd();
            let s = modes.s[0];
            assert!(close(s, a[0].hypot(a[1]), 1e-12));
            let (w1, w2) = aligned(&modes, &[0.05], &[0.02], 3);
            let w: Vec<f64> = (0..3).flat_map(|j| [w1.get(0, j), w2.get(j, 0), w2.get(j, 1)]).collect();
            let strength = |w: &[f64]| {
                let v = [modes.v.get(0, 0) * modes.u.get(0, 0), modes.v.get(1, 0) * modes.u.get(0, 0)];
                (0..3).map(|j| w[3 * j] * (w[3 * j + 1] * v[0] + w[3 * j + 2] * v[1])).sum::<f64>()
            };
            let pair = Pair::new(s, 0.5);
            for t in [0.5, 3.0, 9.0] {
                let p = pair.flow([0.05, 0.02], t);
                assert!(close(strength(&flow(&net, &w, t)), p[0] * p[1], 1e-8), "{which} {t}");
            }
            let (mut d, mut p) = (w.clone(), [0.05, 0.02]);
            for _ in 0..40 {
                d = net.step(&d, 0.4);
                p = pair.step(p, 0.4);
            }
            assert!(close(strength(&d), p[0] * p[1], 1e-12));
        }
        // for y = x₁: A = (1, 0), s = 1; a balanced pair's product grows as e^{st}
        let net = data(24, 0, 1.0);
        assert!(net.task().best().plus(&Mat::from_rows(&[&[1.0, 0.0]]), -1.0).square() < 1e-28);
    }

    #[test]
    fn the_flow_keeps_what_each_unit_keeps_and_a_step_changes_it_by_its_gradients() {
        for leak in [0.0, 0.1, 0.5, 1.0] {
            for which in 0..3 {
                let net = data(16, which, leak);
                let w = start(6, 0.5, false, 7 + which as u64);
                let before = kept(&w);
                let after = kept(&flow(&net, &w, 6.0));
                for j in 0..6 {
                    assert!(close(before[j], after[j], 1e-7 * (1.0 + before[j].abs())), "ρ = {leak}, {which}, unit {j}: {} to {}", before[j], after[j]);
                }
                // a step: η²(g₁ⱼ² − |g₂ⱼ|²), exactly
                for eta in [0.05, 0.8] {
                    let g = net.gradient(&w);
                    let s = kept(&net.step(&w, eta));
                    for j in 0..6 {
                        let change = eta * eta * (g[3 * j] * g[3 * j] - g[3 * j + 1] * g[3 * j + 1] - g[3 * j + 2] * g[3 * j + 2]);
                        assert!(close(s[j] - before[j], change, 1e-14), "{leak} {which} {eta} {j}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_unit_moves_by_the_pull_of_the_residual() {
        // at any weights, exactly: −∂L/∂w₁ⱼ = |w₂ⱼ| G(θⱼ), and −∂L/∂w₂ⱼ is w₁ⱼ G(θⱼ)
        // along w₂ⱼ and w₁ⱼ G′(θⱼ) across it
        for leak in [0.0, 0.2, 1.0] {
            for which in 0..3 {
                let net = data(24, which, leak);
                let w = start(5, 0.8, false, 3);
                let g = net.gradient(&w);
                for j in 0..5 {
                    let (o, i) = unit(&w, j);
                    let len = i[0].hypot(i[1]);
                    let th = direction(&w, j);
                    let (u, v) = (heading(th), [-th.sin(), th.cos()]);
                    let (pull, slope) = (net.pull(&w, th), net.pull_slope(&w, th));
                    assert!(close(-g[3 * j], len * pull, 1e-14));
                    assert!(close(-(g[3 * j + 1] * u[0] + g[3 * j + 2] * u[1]), o * pull, 1e-14));
                    assert!(close(-(g[3 * j + 1] * v[0] + g[3 * j + 2] * v[1]), o * slope, 1e-14));
                    // the slope is the derivative of the pull (away from a kink)
                    let e = 1e-7;
                    if margin(&net, &[1.0, u[0], u[1]]) > 1e-5 {
                        assert!(close(slope, (net.pull(&w, th + e) - net.pull(&w, th - e)) / (2.0 * e), 1e-7));
                    }
                }
                let pulls = net.pulls(&w, &[0.1, 2.0, -1.0]);
                assert!(close(pulls[1], net.pull(&w, 2.0), 1e-15));
            }
        }
    }

    #[test]
    fn without_the_relu_the_pull_is_one_cosine_and_with_it_need_not_be() {
        for which in 0..3 {
            let net = data(24, which, 1.0);
            let c = [0, 1].map(|d| net.xs.iter().zip(&net.ys).map(|(x, y)| y * x[d]).sum::<f64>() / 24.0);
            for k in 0..36 {
                let th = k as f64 * PI / 18.0;
                assert!(close(net.pull_at_start(th), c[0] * th.cos() + c[1] * th.sin(), 1e-14));
            }
        }
        // y = |x₁|: no line fits better than 0, and without the ReLU nothing pulls
        let flat = data(24, 1, 1.0);
        assert!((0..36).all(|k| net_zero(flat.pull_at_start(k as f64 * 0.17))));
        // with the ReLU, for y = x₁ the pull is ¼ cos θ (exactly, for inputs in opposite
        // pairs: see below), and for y = |x₁| it is highest at 0° and 180°,
        // ¼, the same at opposite angles, and nowhere below about 1/(2π), its value at
        // ±90° on the whole circle (24 inputs leave small corners there)
        let line = data(24, 0, 0.0);
        let abs = data(24, 1, 0.0);
        for k in 0..360 {
            let th = (k as f64 - 180.0).to_radians();
            assert!(close(line.pull_at_start(th), 0.25 * th.cos(), 1e-14), "{k}");
            assert!(abs.pull_at_start(th) <= abs.pull_at_start(0.0) + 1e-12 && close(abs.pull_at_start(th), abs.pull_at_start(th + PI), 1e-12));
            assert!(abs.pull_at_start(th) >= 1.0 / (2.0 * PI) - 0.004);
        }
        assert!(close(abs.pull_at_start(0.0), 0.25, 1e-12) && close(abs.pull_at_start(PI), 0.25, 1e-12));
        assert!(close(abs.pull_at_start(0.5 * PI), 1.0 / (2.0 * PI), 0.004) && close(abs.pull_at_start(-0.5 * PI), abs.pull_at_start(0.5 * PI), 1e-12));
    }

    fn net_zero(v: f64) -> bool {
        v.abs() < 1e-15
    }

    #[test]
    fn the_hessian_is_the_derivative_of_the_gradient() {
        for leak in [0.0, 0.25, 1.0] {
            for which in 0..3 {
                let net = data(24, which, leak);
                let w = start(4, 0.9, false, 11 + which as u64);
                assert!(margin(&net, &w) > 1e-4);
                let h = net.hessian(&w);
                let m = w.len();
                let e = 1e-7;
                for c in 0..m {
                    let (mut a, mut b) = (w.clone(), w.clone());
                    a[c] += e;
                    b[c] -= e;
                    let (ga, gb) = (net.gradient(&a), net.gradient(&b));
                    for r in 0..m {
                        assert!(close(h[r * m + c], (ga[r] - gb[r]) / (2.0 * e), 1e-6), "{leak} {which} ({r}, {c})");
                    }
                }
                let all = net.curvatures(&w);
                let (top, v) = net.sharpness(&w, None, 20_000);
                assert!(close(top, all[0], 1e-7 * (1.0 + all[0].abs())), "{leak} {which}: {top} for {}", all[0]);
                assert!(close(net.sharpness(&w, Some(&v), 5).0, top, 1e-8 * (1.0 + top.abs())));
            }
        }
        // at ρ = 1 they are the curvatures of the two linear layers
        let net = data(24, 2, 1.0);
        let w = start(3, 0.6, false, 2);
        let task = net.task();
        let w1 = Mat::from_fn(1, 3, |_, j| w[3 * j]);
        let w2 = Mat::from_fn(3, 2, |j, d| w[3 * j + 1 + d]);
        let (mine, theirs) = (net.curvatures(&w), task.curvatures(&w1, &w2));
        // (their order: W₁'s entries, then W₂'s row by row; the eigenvalues do not care)
        assert!(mine.iter().zip(&theirs).all(|(a, b)| close(*a, *b, 1e-10)), "{mine:?} {theirs:?}");
    }

    #[test]
    fn the_flow_is_followed_closely_enough() {
        // halving the tolerance moves nothing by more than a ten-thousandth, across the
        // kinks, the turning and the growth, from a small start to the end of the fit
        for (which, leak, seed) in [(1usize, 0.0, 16u64), (0, 0.0, 1), (2, 0.0, 4), (1, 0.05, 2)] {
            let net = data(24, which, leak);
            let w = start(8, 0.01, true, seed);
            let (mut a, mut b) = (Flow::new(w.clone()), Flow::with_tolerance(w.clone(), 0.5 * FLOW_TOL));
            for k in 1..=20 {
                let t = 4.0 * k as f64;
                assert!(a.advance(&net, t, 1_000_000) && b.advance(&net, t, 1_000_000));
                let off = a.w.iter().zip(&b.w).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                assert!(off < 1e-4, "{which} {leak} {seed} at {t}: {off}");
            }
            // and many short steps of descent come near it (their gap shrinks with the step)
            let mut d = w.clone();
            for _ in 0..4000 {
                d = net.step(&d, 0.005);
            }
            let f = flow(&net, &w, 20.0);
            assert!(d.iter().zip(&f).all(|(x, y)| (x - y).abs() < 0.02), "{which} {seed}");
        }
        // slices are the same as one go
        let net = data(24, 1, 0.0);
        let w = start(8, 0.01, true, 3);
        let mut a = Flow::new(w.clone());
        for k in 1..=30 {
            a.advance(&net, k as f64, 1_000_000);
        }
        let b = flow(&net, &w, 30.0);
        assert!(a.w.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6));
        // it stops when the steps allowed run out, and says so
        let mut c = Flow::new(w.clone());
        assert!(!c.advance(&net, 50.0, 3) && c.t < 50.0 && c.t > 0.0);
    }

    #[test]
    fn a_dark_unit_never_moves_and_a_leak_moves_it() {
        // inputs on the upper half of the circle; a unit pointing down sees none of them
        let xs = circle(16, PI, 0.5 * PI);
        let ys: Vec<f64> = xs.iter().map(|x| x[0]).collect();
        let mut net = Net::new(xs, ys, 0.0);
        let w = vec![0.3, 0.0, -0.3, 0.2, 0.2, 0.1];
        assert!(net.dark(&w, 0) && !net.dark(&w, 1));
        let g = net.gradient(&w);
        assert!(g[0..3].iter().all(|v| *v == 0.0));
        let f = flow(&net, &w, 10.0);
        assert!(f[0..3] == w[0..3]);
        net.leak = 0.1;
        assert!(!net.dark(&w, 0) && net.gradient(&w)[0..3].iter().any(|v| *v != 0.0));
        // round a whole circle no unit is dark
        let round = data(16, 0, 0.0);
        assert!((0..360).all(|k| !round.dark(&[1.0, (k as f64).to_radians().cos(), (k as f64).to_radians().sin()], 0)));
    }

    #[test]
    fn the_best_fit_with_directions_held_is_least_squares() {
        let net = data(24, 1, 0.0);
        // one unit at 0°: c = 1 and the loss ⅛ (what is left is relu(−x₁))
        let (c, loss) = net.best_with(&[0.0]);
        assert!(close(c[0], 1.0, 1e-9) && close(loss, 0.125, 1e-12));
        // two at 0° and 180°: exact
        let (c, loss) = net.best_with(&[0.0, PI]);
        assert!(close(c[0], 1.0, 1e-9) && close(c[1], 1.0, 1e-9) && loss < 1e-18);
        // in general: the gradient on the outer weights is 0 there, and no change lowers it
        let dirs = [0.3, -1.2, 2.5];
        let (c, loss) = net.best_with(&dirs);
        let w: Vec<f64> = dirs.iter().zip(&c).flat_map(|(t, c)| [*c, t.cos(), t.sin()]).collect();
        let g = net.gradient(&w);
        assert!((0..3).all(|j| g[3 * j].abs() < 1e-12) && close(loss, net.loss(&w), 1e-15));
        for k in 0..3 {
            let mut v = w.clone();
            v[3 * k] += 0.01;
            assert!(net.loss(&v) > loss);
        }
    }

    #[test]
    fn nothing_breaks_on_odd_input() {
        let empty = Net::new(Vec::new(), Vec::new(), 0.0);
        let w = start(3, 0.1, true, 1);
        assert_eq!(empty.loss(&w), 0.0);
        assert!(empty.gradient(&w).iter().all(|v| *v == 0.0) && empty.pull(&w, 1.0) == 0.0);
        let net = data(8, 0, 0.0);
        let none: Vec<f64> = Vec::new();
        assert!(close(net.loss(&none), 0.25, 1e-12) && net.gradient(&none).is_empty() && net.sharpness(&none, None, 10).0.is_nan());
        let _ = (net.curvatures(&none), net.best_with(&[]), flow(&net, &none, 3.0), kept(&none), direction(&none, 4), size(&none, 2));
        // a stray weight past the last whole unit is ignored
        assert!(close(net.loss(&[0.5, 1.0, 0.0, 9.0]), net.loss(&[0.5, 1.0, 0.0]), 1e-15));
        // not a number in, not a number out, and the flow stops
        let bad = vec![f64::NAN, 1.0, 0.0];
        assert!(net.loss(&bad).is_nan());
        let mut f = Flow::new(bad);
        assert!(!f.advance(&net, 1.0, 100));
        assert!(!Flow::new(w).advance(&net, f64::NAN, 10));
    }

    #[test]
    fn with_inputs_in_opposite_pairs_the_relu_is_a_fraction_of_a_line() {
        // an even number of inputs round the whole circle: x and −x both inputs
        for n in [8usize, 24, 30] {
            for leak in [0.0, 0.3, 0.8] {
                // a target that changes sign with x: the pull is (1 + ρ)/2 of the line's
                let odd = data(n, 0, leak);
                let line = data(n, 0, 1.0);
                // one that does not: (1 − ρ) of the ReLU's (the line's is 0)
                let even = data(n, 1, leak);
                let relu = data(n, 1, 0.0);
                for k in 0..72 {
                    let th = k as f64 * PI / 36.0;
                    assert!(close(odd.pull_at_start(th), 0.5 * (1.0 + leak) * line.pull_at_start(th), 1e-14), "{n} {leak} {k}");
                    assert!(close(even.pull_at_start(th), (1.0 - leak) * relu.pull_at_start(th), 1e-14), "{n} {leak} {k}");
                }
            }
        }
        // an odd number of inputs has no pairs, and the first is not exact
        let (odd, line) = (data(9, 0, 0.0), data(9, 0, 1.0));
        assert!((0..72).any(|k| (odd.pull_at_start(k as f64 * 0.0873) - 0.5 * line.pull_at_start(k as f64 * 0.0873)).abs() > 1e-6));
    }

    #[test]
    fn a_tiny_balanced_start_turns_by_the_pull_at_the_start() {
        // while every weight is tiny, each unit's direction follows dθ/dt = ±G′(θ) and its
        // size d ln|w₂ⱼ|/dt = ±G(θ), with G the pull at the start (+ for w₁ⱼ > 0)
        for (which, leak) in [(1usize, 0.0), (0, 0.0), (2, 0.0), (1, 0.4)] {
            let net = data(24, which, leak);
            let w = start(6, 1e-6, true, 5);
            let t = 8.0;
            let f = flow(&net, &w, t);
            for j in 0..6 {
                let (o, _) = unit(&w, j);
                let s = o.signum();
                // the one-number flow of the direction, and the size beside it
                let (mut th, mut grow) = (direction(&w, j), 0.0);
                let dt = 1e-3;
                for _ in 0..(t / dt) as usize {
                    let d = |a: f64| s * net.pull_slope(&[], a);
                    let (k1, g1) = (d(th), s * net.pull_at_start(th));
                    let (k2, g2) = (d(th + 0.5 * dt * k1), s * net.pull_at_start(th + 0.5 * dt * k1));
                    let (k3, g3) = (d(th + 0.5 * dt * k2), s * net.pull_at_start(th + 0.5 * dt * k2));
                    let (k4, g4) = (d(th + dt * k3), s * net.pull_at_start(th + dt * k3));
                    th += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                    grow += dt / 6.0 * (g1 + 2.0 * g2 + 2.0 * g3 + g4);
                }
                let off = (direction(&f, j) - th + PI).rem_euclid(2.0 * PI) - PI;
                let len = |w: &[f64]| unit(w, j).1[0].hypot(unit(w, j).1[1]);
                assert!(off.abs() < 1e-3, "{which} {leak} unit {j}: {} against {}", direction(&f, j), th);
                assert!(close((len(&f) / len(&w)).ln(), grow, 1e-3), "{which} {leak} unit {j}");
            }
        }
    }

    #[test]
    fn a_balanced_units_outer_weight_keeps_its_sign_under_the_flow() {
        for which in 0..3 {
            let net = data(24, which, 0.0);
            let w = start(8, 0.01, true, 21 + which as u64);
            let mut f = Flow::new(w.clone());
            for k in 1..=60 {
                f.advance(&net, k as f64, 1_000_000);
                assert!((0..8).all(|j| f.w[3 * j].signum() == w[3 * j].signum() && close(f.w[3 * j].abs(), unit(&f.w, j).1[0].hypot(unit(&f.w, j).1[1]), 1e-7)));
            }
        }
    }
}
