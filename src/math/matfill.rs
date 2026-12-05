//! Two linear layers fitted to some of a matrix's entries: for the scene `prodfill`.
//!
//! An m × n matrix A of which only some entries are seen, and the product P = W₁W₂ of two
//! layers (W₂ is h × n and acts first, W₁ is m × h) fitted to those entries alone, with
//! the loss ½ Σ over the seen entries of (Pᵢⱼ − Aᵢⱼ)² ([`Masked`]). The entries not seen,
//! the gaps, are not in the loss: whatever the training rule puts there is its own doing.
//! Beside the runs, three other ways of filling the gaps, to set what the runs do against:
//!
//! - zeros in the gaps ([`zeros_fill`]): of all the fills, the one of least sum of
//!   squared entries;
//! - the fill whose singular values add up to the least ([`LeastSum`], by
//!   Douglas–Rachford splitting with singular-value shrinking, which carries a bound that
//!   proves how near it is to the least);
//! - the fill of lowest rank: for a target of rank 1, [`rank_one_fill`] finds the only
//!   fill of rank 1 when the seen entries tie every row and column together; for a 2 × 2
//!   with one gap, [`lowest_rank_2x2`] and [`least_sum_2x2`] are both in closed form.
//!
//! [`determined_near`] says whether the seen entries pin down a matrix of rank r near a
//! given one, [`free_numbers`] how many numbers a matrix of rank r has.
//!
//! The arithmetic of the layers is `product`'s with the loss restricted to the seen
//! entries (with every entry seen it is `product::Task::whitened`'s, which a test holds).
//! Everything is f64; nothing panics on any size or number a control can produce.

use super::product::{Curvature, Mat};
use super::rng::Rng;

// ----- the loss on the seen entries --------------------------------------------------------

/// A target matrix and which of its entries are seen: the loss of a map P is
/// ½ Σ over the seen (i, j) of (Pᵢⱼ − Aᵢⱼ)².
#[derive(Clone, Debug, PartialEq)]
pub struct Masked {
    pub target: Mat,
    /// Entry (i, j) is seen if `seen[i * cols + j]`.
    pub seen: Vec<bool>,
}

/// The largest absolute row sum: a bound on the largest eigenvalue of a symmetric matrix.
fn row_sum_bound(a: &Mat) -> f64 {
    (0..a.rows).map(|i| (0..a.cols).map(|j| a.get(i, j).abs()).sum::<f64>()).fold(0.0, f64::max)
}

impl Masked {
    /// The target and the pattern of what is seen (a pattern too short is taken as unseen
    /// where it ends).
    pub fn new(target: Mat, seen: &[bool]) -> Masked {
        let seen = (0..target.rows * target.cols).map(|k| seen.get(k).copied().unwrap_or(false)).collect();
        Masked { target, seen }
    }

    pub fn rows(&self) -> usize {
        self.target.rows
    }

    pub fn cols(&self) -> usize {
        self.target.cols
    }

    /// Whether entry (i, j) is seen (nothing outside the matrix is).
    pub fn is_seen(&self, i: usize, j: usize) -> bool {
        i < self.rows() && j < self.cols() && self.seen[i * self.cols() + j]
    }

    /// How many entries are seen.
    pub fn count(&self) -> usize {
        self.seen.iter().filter(|s| **s).count()
    }

    /// G = M ⊙ (P − A): how far the map is from the target on the seen entries, and 0 in
    /// the gaps. It is the slope of the loss in the map itself.
    pub fn residual(&self, p: &Mat) -> Mat {
        if p.rows != self.rows() || p.cols != self.cols() {
            return Mat { rows: self.rows(), cols: self.cols(), at: vec![f64::NAN; self.seen.len()] };
        }
        Mat { rows: p.rows, cols: p.cols, at: p.at.iter().zip(&self.target.at).zip(&self.seen).map(|((x, a), s)| if *s { x - a } else { 0.0 }).collect() }
    }

    /// The loss of the map `p`: half the sum of the squared misses on the seen entries.
    pub fn loss_of(&self, p: &Mat) -> f64 {
        0.5 * self.residual(p).square()
    }

    /// The loss of the two layers: that of their product.
    pub fn loss(&self, w1: &Mat, w2: &Mat) -> f64 {
        self.loss_of(&w1.times(w2))
    }

    /// The gradients (∂L/∂W₁, ∂L/∂W₂) = (G W₂ᵀ, W₁ᵀ G), G the residual on the seen entries.
    pub fn gradients(&self, w1: &Mat, w2: &Mat) -> (Mat, Mat) {
        let g = self.residual(&w1.times(w2));
        (g.times(&w2.t()), w1.t().times(&g))
    }

    /// One step of gradient descent of length η.
    pub fn step(&self, w1: &Mat, w2: &Mat, eta: f64) -> (Mat, Mat) {
        let (g1, g2) = self.gradients(w1, w2);
        (w1.plus(&g1, -eta), w2.plus(&g2, -eta))
    }

    /// One Runge–Kutta step (fourth order) of gradient flow, of length `dt`; keep dt times
    /// the curvature well below 1 ([`Masked::flow_for`] chooses dt itself).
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

    /// A bound on the size of every curvature of the loss at these weights. Along a
    /// direction (V₁, V₂) of length 1 the second derivative is ‖M ⊙ dP‖² + 2⟨V₁V₂, G⟩
    /// with dP = V₁W₂ + W₁V₂: the first is at most ‖dP‖² ≤ ‖W₁‖² + ‖W₂‖² (operator norms),
    /// the second at most ‖G‖ in size; an operator norm squared, the largest eigenvalue of
    /// WᵀW, is at most its largest absolute row sum, and ‖G‖ at most its Frobenius norm.
    pub fn curvature_bound(&self, w1: &Mat, w2: &Mat) -> f64 {
        let g = self.residual(&w1.times(w2));
        row_sum_bound(&w1.t().times(w1)) + row_sum_bound(&w2.times(&w2.t())) + g.square().sqrt()
    }

    /// Gradient flow for a time t ≥ 0 in at most `most` Runge–Kutta steps, each of 0.02
    /// over the bound on the curvature where it starts ([`Masked::curvature_bound`]): the
    /// weights reached, the time covered (t itself unless the steps ran out or the weights
    /// stopped being finite numbers) and the steps taken.
    pub fn flow_for(&self, w1: &Mat, w2: &Mat, t: f64, most: usize) -> (Mat, Mat, f64, usize) {
        let (mut a, mut b) = (w1.clone(), w2.clone());
        let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
        let (mut done, mut steps) = (0.0, 0);
        while done < t && steps < most && a.finite() && b.finite() {
            let dt = (0.02 / self.curvature_bound(&a, &b).max(1e-12)).min(t - done);
            let next = self.flow_step(&a, &b, dt);
            a = next.0;
            b = next.1;
            // (the last step lands on t exactly)
            done = if dt >= t - done { t } else { done + dt };
            steps += 1;
        }
        (a, b, done, steps)
    }

    /// The Hessian times a direction (V₁, V₂) shaped like (W₁, W₂): with
    /// dP = V₁W₂ + W₁V₂ and G′ = M ⊙ dP, it is (G′W₂ᵀ + G V₂ᵀ, V₁ᵀG + W₁ᵀG′). The second
    /// derivative of the loss along the direction is its dot product with the direction.
    pub fn hessian_times(&self, w1: &Mat, w2: &Mat, v1: &Mat, v2: &Mat) -> (Mat, Mat) {
        let g = self.residual(&w1.times(w2));
        let dp = v1.times(w2).plus(&w1.times(v2), 1.0);
        let dp = Mat { rows: dp.rows, cols: dp.cols, at: dp.at.iter().zip(&self.seen).map(|(x, s)| if *s { *x } else { 0.0 }).collect() };
        (dp.times(&w2.t()).plus(&g.times(&v2.t()), 1.0), v1.t().times(&g).plus(&w1.t().times(&dp), 1.0))
    }

    /// The whole Hessian, as a symmetric matrix of side m·h + h·n (the entries of W₁ row
    /// by row, then those of W₂): for small sizes and for tests.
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

    /// Every curvature (the Hessian's eigenvalues), largest first: for small sizes.
    pub fn curvatures(&self, w1: &Mat, w2: &Mat) -> Vec<f64> {
        let h = self.hessian(w1, w2);
        if h.rows == 0 || !h.finite() {
            return vec![f64::NAN; h.rows];
        }
        super::linalg::eig_sym(&h.at, h.rows).0
    }

    /// The sharpness (the largest curvature) and its direction, by repeated products with
    /// the Hessian shifted up by ‖G‖ (so that none of its eigenvalues is negative and the
    /// largest is the one brought out), started from `start` if given (the direction
    /// found a moment ago) and otherwise from a fixed direction, for at most `most`
    /// products: as `product::Task::sharpness` finds it.
    pub fn sharpness(&self, w1: &Mat, w2: &Mat, start: Option<(&Mat, &Mat)>, most: usize) -> Curvature {
        let bad = Curvature { value: f64::NAN, d1: Mat::zeros(w1.rows, w1.cols), d2: Mat::zeros(w2.rows, w2.cols) };
        if !(w1.finite() && w2.finite()) || w1.at.len() + w2.at.len() == 0 {
            return bad;
        }
        let shift = self.residual(&w1.times(w2)).square().sqrt();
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
                value = now;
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

    /// How far the map `p` is from `truth` in the gaps: the root of the mean squared
    /// difference over the entries not seen, and the largest difference there (0 and 0
    /// when nothing is unseen).
    pub fn gap_error(&self, p: &Mat, truth: &Mat) -> (f64, f64) {
        let mut sum = 0.0;
        let mut most = 0.0f64;
        let mut n = 0;
        for k in 0..self.seen.len() {
            if !self.seen[k] {
                let d = p.at.get(k).copied().unwrap_or(f64::NAN) - truth.at.get(k).copied().unwrap_or(f64::NAN);
                sum += d * d;
                most = if d.is_nan() { f64::NAN } else { most.max(d.abs()) };
                n += 1;
            }
        }
        if n == 0 {
            (0.0, 0.0)
        } else {
            ((sum / n as f64).sqrt(), most)
        }
    }
}

/// W₁ᵀW₁ − W₂W₂ᵀ: the flow keeps it here too, entry by entry (its rate of change is
/// −W₂Gᵀ W₁ − W₁ᵀG W₂ᵀ from both parts, which cancel), and a step of descent changes it by
/// η²(W₂GᵀGW₂ᵀ − W₁ᵀGGᵀW₁), G the residual on the seen entries ([`Masked::residual`]).
pub fn imbalance(w1: &Mat, w2: &Mat) -> Mat {
    super::product::imbalance(w1, w2)
}

// ----- starts -----------------------------------------------------------------------------

/// An m × h matrix with orthonormal columns (if h ≤ m) or orthonormal rows (if h ≥ m),
/// from a seeded generator: the top-left corner of a random orthogonal matrix.
pub fn orthonormal(m: usize, h: usize, rng: &mut Rng) -> Mat {
    let s = m.max(h);
    if s == 0 {
        return Mat::zeros(m, h);
    }
    let q = Mat::random(s, s, 1.0, rng).svd().u;
    Mat::from_fn(m, h, |i, j| q.get(i, j))
}

/// The start with a product of 0: W₂ = 0 and W₁ = α·Q, Q with orthonormal columns or rows
/// ([`orthonormal`]). With h ≥ m, W₁W₁ᵀ = α²I, and the map then starts to move as
/// Ṗ = −α²G: in no gap at all.
pub fn product_zero_start(m: usize, h: usize, n: usize, alpha: f64, rng: &mut Rng) -> (Mat, Mat) {
    (orthonormal(m, h, rng).scaled(alpha), Mat::zeros(h, n))
}

/// A matrix of rank r (at most): X Yᵀ/√r with X (m × r) and Y (n × r) of independent
/// standard normal entries, from a seeded generator.
pub fn low_rank(m: usize, n: usize, r: usize, rng: &mut Rng) -> Mat {
    let x = Mat::random(m, r, 1.0, rng);
    let y = Mat::random(n, r, 1.0, rng);
    x.times(&y.t()).scaled(1.0 / (r.max(1) as f64).sqrt())
}

// ----- other fills ------------------------------------------------------------------------

/// The target with zeros in its gaps: of all the matrices that agree with the seen
/// entries, the one whose entries have the least sum of squares.
pub fn zeros_fill(m: &Masked) -> Mat {
    Mat { rows: m.rows(), cols: m.cols(), at: m.target.at.iter().zip(&m.seen).map(|(a, s)| if *s { *a } else { 0.0 }).collect() }
}

/// The sum of the singular values (the nuclear norm).
pub fn singular_sum(p: &Mat) -> f64 {
    p.singular_values().iter().sum()
}

/// How many of the singular values `s` (largest first) are above `share` of the largest:
/// the rank of a computed matrix, at that threshold (0 for a matrix of zeros).
pub fn numerical_rank(s: &[f64], share: f64) -> usize {
    let top = s.first().copied().unwrap_or(0.0);
    if top.is_nan() || top <= 0.0 {
        return 0;
    }
    s.iter().filter(|x| **x > share * top).count()
}

/// The number of free numbers in an m × n matrix of rank r: r(m + n − r). Fewer seen
/// entries than this cannot pin one down.
pub fn free_numbers(m: usize, n: usize, r: usize) -> usize {
    let r = r.min(m).min(n);
    r * (m + n - r)
}

/// The fill of least sum of singular values, worked out by Douglas–Rachford splitting:
/// from Z, X is Z with the seen entries put back to the target's, Y the singular values of
/// 2X − Z each shrunk by γ (to 0 at least), and Z moves on by Y − X. X tends to a fill of
/// least sum. The iteration also gives a proof of how near it is: D = (X − Z)/γ is 0 in
/// every gap, so for every fill F, ⟨D, F⟩ = ⟨D, A⟩, and ⟨D, F⟩ is at most ‖D‖ (the
/// largest singular value) times F's sum of singular values: no fill has a sum below
/// ⟨D, A⟩/‖D‖ ([`LeastSum::bound`]). Where the fill of least sum is not the only one, this
/// returns the one the iteration reaches from zeros in the gaps.
#[derive(Clone, Debug, PartialEq)]
pub struct LeastSum {
    pub problem: Masked,
    /// γ: how far each singular value is shrunk in one round.
    pub gamma: f64,
    /// The iteration's own variable, the fill, its sum of singular values, the bound
    /// below which no fill's sum can be, the rounds so far, and how far the last round
    /// moved Z.
    pub z: Mat,
    pub fill: Mat,
    pub sum: f64,
    pub bound: f64,
    pub rounds: usize,
    pub moved: f64,
}

impl LeastSum {
    /// Start from zeros in the gaps, with γ a tenth of the seen part's largest singular
    /// value (any γ > 0 leads to the least; this one keeps the rounds few at every scale).
    pub fn new(problem: &Masked) -> LeastSum {
        let z = zeros_fill(problem);
        let top = z.singular_values().first().copied().unwrap_or(0.0);
        let gamma = if top.is_finite() && top > 0.0 { 0.1 * top } else { 1.0 };
        let sum = singular_sum(&z);
        LeastSum { problem: problem.clone(), gamma, fill: z.clone(), z, sum, bound: 0.0, rounds: 0, moved: f64::INFINITY }
    }

    /// The target put back on the seen entries of `z`.
    fn put_back(&self, z: &Mat) -> Mat {
        Mat {
            rows: z.rows,
            cols: z.cols,
            at: z.at.iter().zip(&self.problem.target.at).zip(&self.problem.seen).map(|((x, a), s)| if *s { *a } else { *x }).collect(),
        }
    }

    /// `rounds` more rounds of the iteration (fewer if it is done: see [`LeastSum::done`]).
    pub fn iterate(&mut self, rounds: usize) {
        for _ in 0..rounds {
            if self.done() || !self.z.finite() {
                break;
            }
            let x = self.put_back(&self.z);
            let svd = x.scaled(2.0).plus(&self.z, -1.0).svd();
            let shrunk: Vec<f64> = svd.s.iter().map(|s| (s - self.gamma).max(0.0)).collect();
            let y = Mat::from_fn(svd.u.rows, svd.v.rows, |i, j| (0..shrunk.len()).map(|k| svd.u.get(i, k) * shrunk[k] * svd.v.get(j, k)).sum());
            let step = y.plus(&x, -1.0);
            self.moved = step.square().sqrt();
            self.z = self.z.plus(&step, 1.0);
            self.rounds += 1;
            // (the bound every so often: it costs a decomposition)
            if self.rounds.is_multiple_of(16) {
                self.measure();
            }
        }
        self.measure();
    }

    /// The fill, its sum and the bound, from where the iteration is.
    fn measure(&mut self) {
        self.fill = self.put_back(&self.z);
        self.sum = singular_sum(&self.fill);
        let d = self.fill.plus(&self.z, -1.0).scaled(1.0 / self.gamma);
        let top = d.singular_values().first().copied().unwrap_or(0.0);
        let along = d.dot(&self.problem.target);
        self.bound = if top > 0.0 && top.is_finite() && along > 0.0 { along / top } else { 0.0 };
    }

    /// Done: the fill's sum is within a billionth (of 1 plus itself) of the bound below
    /// which no fill's sum can be, so that it is the least to that accuracy, and a round
    /// moves Z by less than a billionth of the fill's size (so that the fill has settled
    /// too where the sum is flat round its least). A problem with nothing seen but zeros
    /// is done at once.
    pub fn done(&self) -> bool {
        let scale = 1.0 + self.fill.square().sqrt();
        (self.sum - self.bound <= 1e-9 * (1.0 + self.sum) && self.moved <= 1e-9 * scale) || zeros_fill(&self.problem).square() == 0.0
    }
}

/// For a 2 × 2 with seen entries a (top left), b (top right), c (bottom left) and the
/// bottom right not seen: the fill of least sum of singular values. With d in the gap,
/// the sum is √(a² + b² + c² + d² + 2|ad − bc|) (for a 2 × 2, (σ₁ + σ₂)² is the sum of
/// the squared entries plus twice |det|), least at d = bc/a when |bc| ≤ a² (the fill of
/// rank 1) and otherwise at d = ±|a| with the sign of bc/a: in short, bc/a brought into
/// [−|a|, |a|]. For a = 0 it is d = 0. (By symmetry the same holds for any one gap of a
/// 2 × 2, with a the entry opposite it.)
pub fn least_sum_2x2(a: f64, b: f64, c: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    (b * c / a).max(-a.abs()).min(a.abs())
}

/// For the same 2 × 2: the fill of rank 1, bc/a, the only one when a ≠ 0 (for a = 0 a fill
/// of rank 1 exists only if b or c is 0, and then every d gives one: none is singled out).
pub fn lowest_rank_2x2(a: f64, b: f64, c: f64) -> Option<f64> {
    (a != 0.0 && a.is_finite()).then(|| b * c / a)
}

/// The fill of rank 1, when the seen entries single one out: every row and every column
/// has a seen entry, every seen entry is nonzero, the seen entries tie every row and
/// column together (a seen entry joins its row and its column; all must be joined), and
/// some matrix u vᵀ agrees with all of them. It is then the only fill of rank 1, since
/// along each seen entry the ratio of two of u's or v's numbers is forced. None otherwise.
pub fn rank_one_fill(m: &Masked) -> Option<Mat> {
    let (rows, cols) = (m.rows(), m.cols());
    if rows == 0 || cols == 0 {
        return None;
    }
    let scale = m.target.at.iter().zip(&m.seen).filter(|(_, s)| **s).fold(0.0f64, |a, (x, _)| a.max(x.abs()));
    for i in 0..rows {
        for j in 0..cols {
            if m.is_seen(i, j) && (m.target.get(i, j).is_nan() || m.target.get(i, j).abs() <= 1e-12 * scale) {
                return None;
            }
        }
    }
    let mut u = vec![f64::NAN; rows];
    let mut v = vec![f64::NAN; cols];
    u[0] = 1.0;
    // (spread out from the first row along the seen entries, until nothing changes)
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..rows {
            for j in 0..cols {
                if !m.is_seen(i, j) {
                    continue;
                }
                let a = m.target.get(i, j);
                if u[i].is_finite() && !v[j].is_finite() {
                    v[j] = a / u[i];
                    changed = true;
                } else if v[j].is_finite() && !u[i].is_finite() {
                    u[i] = a / v[j];
                    changed = true;
                }
            }
        }
    }
    if !(u.iter().all(|x| x.is_finite()) && v.iter().all(|x| x.is_finite())) {
        return None;
    }
    let fill = Mat::from_fn(rows, cols, |i, j| u[i] * v[j]);
    let agrees = (0..rows).all(|i| (0..cols).all(|j| !m.is_seen(i, j) || (fill.get(i, j) - m.target.get(i, j)).abs() <= 1e-9 * scale.max(1e-300)));
    agrees.then_some(fill)
}

/// Whether the seen entries pin down the matrices of rank r near `truth` (a matrix of
/// rank r): no other matrix of rank r close to it agrees with it on every seen entry.
/// The matrices of rank r form a smooth surface of r(m + n − r) dimensions; near the
/// truth it is pinned down exactly when no direction along it (U Xᵀ + Y Vᵀ, with U and V
/// the truth's first r singular directions) is 0 on every seen entry, that is when the
/// seen entries of those directions span r(m + n − r) dimensions. False when the truth's
/// r-th singular value is 0 (it is then not of rank r).
pub fn determined_near(m: &Masked, r: usize) -> bool {
    let (rows, cols) = (m.rows(), m.cols());
    let r = r.min(rows).min(cols);
    if r == 0 {
        return true;
    }
    let svd = m.target.svd();
    let top = svd.s.first().copied().unwrap_or(0.0);
    let last = svd.s.get(r - 1).copied().unwrap_or(0.0);
    if last.is_nan() || last <= 1e-9 * top {
        return false;
    }
    let need = free_numbers(rows, cols, r);
    let seen: Vec<(usize, usize)> = (0..rows).flat_map(|i| (0..cols).map(move |j| (i, j))).filter(|&(i, j)| m.is_seen(i, j)).collect();
    if seen.len() < need {
        return false;
    }
    // the directions u_k e_jᵀ and e_i v_kᵀ, each as its entries on the seen places
    let mut span: Vec<Vec<f64>> = Vec::with_capacity(r * (rows + cols));
    for k in 0..r {
        for j0 in 0..cols {
            span.push(seen.iter().map(|&(i, j)| if j == j0 { svd.u.get(i, k) } else { 0.0 }).collect());
        }
        for i0 in 0..rows {
            span.push(seen.iter().map(|&(i, j)| if i == i0 { svd.v.get(j, k) } else { 0.0 }).collect());
        }
    }
    let a = Mat { rows: span.len(), cols: seen.len(), at: span.concat() };
    let s = a.singular_values();
    let most = s.first().copied().unwrap_or(0.0);
    s.iter().filter(|x| **x > 1e-9 * most).count() >= need
}

#[cfg(test)]
mod tests {
    use super::super::product::Task;
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// A random pattern with `k` of the m·n entries seen.
    fn pattern(m: usize, n: usize, k: usize, rng: &mut Rng) -> Vec<bool> {
        let mut order: Vec<usize> = (0..m * n).collect();
        rng.shuffle(&mut order);
        let mut seen = vec![false; m * n];
        for &i in order.iter().take(k) {
            seen[i] = true;
        }
        seen
    }

    fn example(seed: u64, m: usize, h: usize, n: usize, k: usize, spread: f64) -> (Masked, Mat, Mat) {
        let mut rng = Rng::new(seed);
        let target = Mat::random(m, n, 1.0, &mut rng);
        let seen = pattern(m, n, k, &mut rng);
        (Masked::new(target, &seen), Mat::random(m, h, spread, &mut rng), Mat::random(h, n, spread, &mut rng))
    }

    #[test]
    fn the_gradients_and_the_hessian_are_the_derivatives() {
        for &(seed, m, h, n, k) in
            &[(1u64, 2usize, 2usize, 2usize, 3usize), (2, 3, 2, 4, 7), (3, 4, 5, 3, 9), (4, 1, 1, 1, 1), (5, 5, 3, 6, 20), (6, 3, 3, 3, 0)]
        {
            let (task, w1, w2) = example(seed, m, h, n, k, 0.8);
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
            let mut rng = Rng::new(seed + 50);
            let (v1, v2) = (Mat::random(m, h, 1.0, &mut rng), Mat::random(h, n, 1.0, &mut rng));
            let (h1, h2) = task.hessian_times(&w1, &w2, &v1, &v2);
            let (gp, gm) = (task.gradients(&w1.plus(&v1, e), &w2.plus(&v2, e)), task.gradients(&w1.plus(&v1, -e), &w2.plus(&v2, -e)));
            let (n1, n2) = (gp.0.plus(&gm.0, -1.0).scaled(0.5 / e), gp.1.plus(&gm.1, -1.0).scaled(0.5 / e));
            assert!(h1.plus(&n1, -1.0).square() + h2.plus(&n2, -1.0).square() < 1e-10, "{seed}");
            // symmetric; the bound holds every curvature; the sharpness is the largest
            let hess = task.hessian(&w1, &w2);
            assert!(hess.plus(&hess.t(), -1.0).square() < 1e-20);
            let all = task.curvatures(&w1, &w2);
            let most = all.iter().fold(0.0f64, |a, c| a.max(c.abs()));
            assert!(most <= task.curvature_bound(&w1, &w2) * (1.0 + 1e-12), "{seed}");
            let top = task.sharpness(&w1, &w2, None, 50_000);
            assert!(close(top.value, all[0], 1e-6 * (1.0 + all[0].abs())), "{seed}: {} for {}", top.value, all[0]);
            let again = task.sharpness(&w1, &w2, Some((&top.d1, &top.d2)), 3);
            assert!(close(again.value, top.value, 1e-8 * (1.0 + top.value.abs())));
        }
    }

    #[test]
    fn with_every_entry_seen_it_is_the_whitened_task() {
        let mut rng = Rng::new(9);
        let target = Mat::random(3, 4, 1.0, &mut rng);
        let all = Masked::new(target.clone(), &[true; 12]);
        let task = Task::whitened(&target);
        let (w1, w2) = (Mat::random(3, 2, 0.7, &mut rng), Mat::random(2, 4, 0.7, &mut rng));
        assert!(close(all.loss(&w1, &w2), task.loss(&w1, &w2), 1e-12));
        let (a, b) = (all.gradients(&w1, &w2), task.gradients(&w1, &w2));
        assert!(a.0.plus(&b.0, -1.0).square() + a.1.plus(&b.1, -1.0).square() < 1e-24);
        let (v1, v2) = (Mat::random(3, 2, 1.0, &mut rng), Mat::random(2, 4, 1.0, &mut rng));
        let (a, b) = (all.hessian_times(&w1, &w2, &v1, &v2), task.hessian_times(&w1, &w2, &v1, &v2));
        assert!(a.0.plus(&b.0, -1.0).square() + a.1.plus(&b.1, -1.0).square() < 1e-24);
        let (f1, f2) = task.flow(&w1, &w2, 0.8);
        let (g1, g2, done, _) = all.flow_for(&w1, &w2, 0.8, 1_000_000);
        assert!(done == 0.8 && f1.plus(&g1, -1.0).square().sqrt() + f2.plus(&g2, -1.0).square().sqrt() < 1e-8);
        // and a gap leaves its entry out of the loss
        let mut seen = [true; 12];
        seen[5] = false;
        let some = Masked::new(target.clone(), &seen);
        let mut moved = target.clone();
        moved.at[5] += 3.0;
        assert!(some.loss_of(&moved) == 0.0 && all.loss_of(&moved) == 4.5);
    }

    #[test]
    fn the_flow_keeps_the_imbalance_and_a_step_changes_it_by_its_square() {
        for &(seed, m, h, n, k) in &[(11u64, 2usize, 2usize, 2usize, 3usize), (12, 3, 4, 3, 6), (13, 4, 2, 5, 12)] {
            let (task, w1, w2) = example(seed, m, h, n, k, 0.6);
            let d0 = imbalance(&w1, &w2);
            let (f1, f2, _, _) = task.flow_for(&w1, &w2, 2.0, 1_000_000);
            assert!(imbalance(&f1, &f2).plus(&d0, -1.0).square().sqrt() < 1e-8, "{seed}");
            assert!(task.loss(&f1, &f2) < task.loss(&w1, &w2));
            // one step: D′ − D = η²(W₂GᵀGW₂ᵀ − W₁ᵀGGᵀW₁), exactly
            let eta = 0.07;
            let g = task.residual(&w1.times(&w2));
            let (s1, s2) = task.step(&w1, &w2, eta);
            let change = w2.times(&g.t()).times(&g).times(&w2.t()).plus(&w1.t().times(&g).times(&g.t()).times(&w1), -1.0).scaled(eta * eta);
            assert!(imbalance(&s1, &s2).plus(&d0, -1.0).plus(&change, -1.0).square().sqrt() < 1e-12, "{seed}");
            // many short steps are the flow: the gap shrinks in proportion to the step
            let gap = |eta: f64| {
                let (mut a, mut b) = (w1.clone(), w2.clone());
                for _ in 0..(2.0 / eta).round() as usize {
                    (a, b) = task.step(&a, &b, eta);
                }
                a.plus(&f1, -1.0).square().sqrt() + b.plus(&f2, -1.0).square().sqrt()
            };
            let (big, small) = (gap(2e-3), gap(2e-4));
            assert!(small < 0.12 * big && big < 2e-2, "{seed}: {big} {small}");
            // halving the flow's own steps changes nothing that shows
            let (mut a, mut b) = (w1.clone(), w2.clone());
            let mut t = 0.0;
            while t < 2.0 {
                let dt = (0.01 / task.curvature_bound(&a, &b)).min(2.0 - t);
                (a, b) = task.flow_step(&a, &b, dt);
                t += dt;
            }
            assert!(a.plus(&f1, -1.0).square().sqrt() + b.plus(&f2, -1.0).square().sqrt() < 1e-9, "{seed}");
        }
    }

    #[test]
    fn a_start_with_product_zero_moves_no_gap_at_first() {
        let mut rng = Rng::new(21);
        for &(m, h, n) in &[(2usize, 2usize, 2usize), (3, 5, 4), (4, 4, 4), (5, 2, 3), (1, 3, 6)] {
            let q = orthonormal(m, h, &mut rng);
            let qq = if h >= m { q.times(&q.t()) } else { q.t().times(&q) };
            assert!(qq.plus(&Mat::identity(m.min(h)), -1.0).square() < 1e-24, "{m} {h}");
            let alpha = 2.5;
            let (w1, w2) = product_zero_start(m, h, n, alpha, &mut rng);
            assert!(w2.square() == 0.0 && w1.times(&w2).square() == 0.0);
            let target = Mat::random(m, n, 1.0, &mut rng);
            let seen = pattern(m, n, (m * n).div_ceil(2), &mut rng);
            let task = Masked::new(target, &seen);
            // Ṗ = −(∇₁ W₂ + W₁ ∇₂) = −W₁W₁ᵀG at the start: −α²G when h ≥ m, 0 in every gap
            let (g1, g2) = task.gradients(&w1, &w2);
            let velocity = g1.times(&w2).plus(&w1.times(&g2), 1.0).scaled(-1.0);
            let g = task.residual(&w1.times(&w2));
            if h >= m {
                assert!(velocity.plus(&g, alpha * alpha).square() < 1e-20, "{m} {h} {n}");
                for i in 0..m {
                    for j in 0..n {
                        assert!(task.is_seen(i, j) || velocity.get(i, j).abs() < 1e-14);
                    }
                }
            }
            // the start is lopsided by exactly α² in every hidden direction it uses
            let d = imbalance(&w1, &w2);
            assert!(close(d.square(), alpha.powi(4) * m.min(h) as f64, 1e-9));
        }
    }

    #[test]
    fn the_least_sum_is_the_least_and_proves_it() {
        let mut rng = Rng::new(31);
        for &(m, n, r, k) in &[(4usize, 4usize, 1usize, 10usize), (5, 5, 1, 12), (3, 4, 2, 9), (6, 6, 2, 26), (2, 3, 1, 4), (4, 4, 2, 14)] {
            let truth = low_rank(m, n, r, &mut rng);
            let seen = pattern(m, n, k, &mut rng);
            let problem = Masked::new(truth.clone(), &seen);
            let mut ls = LeastSum::new(&problem);
            ls.iterate(200_000);
            assert!(ls.done(), "{m} {n} {r} {k}: {} rounds, {} against {}", ls.rounds, ls.sum, ls.bound);
            // it fits every seen entry, and no fill has a smaller sum than the bound
            assert!(problem.loss_of(&ls.fill) < 1e-24);
            // (the sum is the least to within the billionth `done` asks for)
            let within = 1e-9 * (1.0 + ls.sum);
            assert!(ls.bound <= ls.sum && ls.sum <= singular_sum(&truth) + within && ls.sum <= singular_sum(&zeros_fill(&problem)) + within, "{m} {n} {r} {k}");
            // and no change of the gaps tried lowers its sum (beyond the proven accuracy)
            let gaps: Vec<usize> = (0..m * n).filter(|&i| !seen[i]).collect();
            for size in [1e-3, 1e-1, 1.0] {
                for _ in 0..100 {
                    let mut other = ls.fill.clone();
                    for &i in &gaps {
                        other.at[i] += size * rng.normal() as f64;
                    }
                    assert!(singular_sum(&other) >= ls.bound - 1e-12, "{m} {n}: {size}");
                }
            }
        }
        // with every entry seen there is nothing to fill
        let a = Mat::random(3, 3, 1.0, &mut rng);
        let mut full = LeastSum::new(&Masked::new(a.clone(), &[true; 9]));
        full.iterate(10_000);
        assert!(full.done() && full.fill == a);
        // nothing seen (or nothing but zeros): the least is the matrix of zeros
        let mut none = LeastSum::new(&Masked::new(a, &[false; 9]));
        none.iterate(100);
        assert!(none.done() && none.fill.square() == 0.0);
    }

    #[test]
    fn a_2x2_with_one_gap_in_closed_form() {
        let sum = |a: f64, b: f64, c: f64, d: f64| singular_sum(&Mat::from_rows(&[&[a, b], &[c, d]]));
        for &(a, b, c) in
            &[(1.0, 2.0, 2.0), (2.0, 1.0, 1.5), (1.0, 2.0, -1.0), (-1.5, 0.5, 2.0), (0.5, 1.0, 1.0), (0.0, 1.0, 2.0), (3.0, -1.0, 1.0), (1.0, 1.0, 1.0)]
        {
            let best = least_sum_2x2(a, b, c);
            // against a search over d
            let (mut at, mut least) = (f64::NAN, f64::INFINITY);
            for i in 0..=200_000 {
                let d = -10.0 + 20.0 * i as f64 / 200_000.0;
                let s = sum(a, b, c, d);
                if s < least {
                    (at, least) = (d, s);
                }
            }
            assert!(close(best, at, 2e-4) && sum(a, b, c, best) <= least + 1e-12, "{a} {b} {c}: {best} against {at}");
            // the formula for the sum of a 2 × 2's singular values
            assert!(close(sum(a, b, c, 0.7), (a * a + b * b + c * c + 0.49 + 2.0 * (a * 0.7 - b * c).abs()).sqrt(), 1e-12));
            // and by the iteration
            let problem = Masked::new(Mat::from_rows(&[&[a, b], &[c, 0.0]]), &[true, true, true, false]);
            let mut ls = LeastSum::new(&problem);
            ls.iterate(100_000);
            assert!(ls.done() && close(ls.fill.get(1, 1), best, 1e-4), "{a} {b} {c}: {}", ls.fill.get(1, 1));
            match lowest_rank_2x2(a, b, c) {
                Some(d) => {
                    assert!(Mat::from_rows(&[&[a, b], &[c, d]]).singular_values()[1] < 1e-12);
                    // the two agree exactly when |bc| ≤ a²
                    assert_eq!(close(d, best, 1e-12), (b * c).abs() <= a * a, "{a} {b} {c}");
                    let found = rank_one_fill(&problem).unwrap();
                    assert!(close(found.get(1, 1), d, 1e-12));
                }
                None => assert!(a == 0.0 && rank_one_fill(&problem).is_none()),
            }
        }
    }

    #[test]
    fn a_fill_of_rank_one_when_the_seen_entries_tie_everything_together() {
        let mut rng = Rng::new(41);
        let truth = low_rank(4, 5, 1, &mut rng);
        // a row and a column, crossing: every other entry follows
        let mut seen = vec![false; 20];
        for j in 0..5 {
            seen[2 * 5 + j] = true;
        }
        for i in 0..4 {
            seen[i * 5 + 3] = true;
        }
        let fill = rank_one_fill(&Masked::new(truth.clone(), &seen)).unwrap();
        assert!(fill.plus(&truth, -1.0).square() < 1e-20);
        assert_eq!(seen.iter().filter(|s| **s).count(), free_numbers(4, 5, 1));
        // a whole row unseen: nothing ties it to the rest
        let mut row = vec![true; 20];
        for j in 0..5 {
            row[5 + j] = false;
        }
        assert!(rank_one_fill(&Masked::new(truth.clone(), &row)).is_none());
        // seen entries that no matrix of rank 1 agrees with
        let mut wrong = truth.clone();
        wrong.at[0] += 1.0;
        assert!(rank_one_fill(&Masked::new(wrong, &[true; 20])).is_none());
    }

    #[test]
    fn what_the_seen_entries_pin_down() {
        let mut rng = Rng::new(51);
        assert_eq!((free_numbers(4, 4, 1), free_numbers(6, 6, 2), free_numbers(5, 3, 2), free_numbers(2, 2, 3)), (7, 20, 12, 4));
        for &(m, n, r) in &[(4usize, 4usize, 1usize), (5, 5, 2), (6, 6, 2), (3, 5, 2)] {
            let truth = low_rank(m, n, r, &mut rng);
            // everything seen pins it down; fewer than the free numbers never do
            assert!(determined_near(&Masked::new(truth.clone(), &vec![true; m * n]), r));
            for k in 0..free_numbers(m, n, r) {
                assert!(!determined_near(&Masked::new(truth.clone(), &pattern(m, n, k, &mut rng)), r));
            }
            // a whole row unseen: never
            let mut seen = vec![true; m * n];
            for j in 0..n {
                seen[j] = false;
            }
            assert!(!determined_near(&Masked::new(truth.clone(), &seen), r), "{m} {n} {r}");
            // and the count is checked against what it says: where it is pinned down, a
            // direction along the surface that is 0 on the seen entries does not exist
            let seen = pattern(m, n, free_numbers(m, n, r) + 3, &mut rng);
            let problem = Masked::new(truth.clone(), &seen);
            if determined_near(&problem, r) {
                let svd = truth.svd();
                let u = Mat::from_fn(m, r, |i, k| svd.u.get(i, k));
                let v = Mat::from_fn(n, r, |j, k| svd.v.get(j, k));
                for _ in 0..50 {
                    let along = u.times(&Mat::random(r, n, 1.0, &mut rng)).plus(&Mat::random(m, r, 1.0, &mut rng).times(&v.t()), 1.0);
                    assert!(problem.residual(&along.plus(&problem.target, 1.0)).square() > 1e-12 * along.square());
                }
            }
        }
        // by hand: a 2 × 2 of rank 1 with a 0 where two seen entries meet leaves its gap free
        let free = Masked::new(Mat::from_rows(&[&[0.0, 0.0], &[1.0, 2.0]]), &[true, true, true, false]);
        let tied = Masked::new(Mat::from_rows(&[&[1.0, 0.5], &[2.0, 1.0]]), &[true, true, true, false]);
        assert!(!determined_near(&free, 1) && determined_near(&tied, 1));
        // the rank of a computed matrix at a threshold
        assert_eq!((numerical_rank(&[3.0, 0.02, 1e-9], 0.01), numerical_rank(&[3.0, 0.02, 1e-9], 0.001), numerical_rank(&[0.0, 0.0], 0.01)), (1, 2, 0));
        assert_eq!(numerical_rank(&low_rank(5, 5, 2, &mut rng).singular_values(), 1e-9), 2);
    }

    #[test]
    fn the_gaps_error_and_nonsense() {
        let truth = Mat::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]);
        let p = Mat::from_rows(&[&[9.0, 2.5], &[3.0, 1.0]]);
        let task = Masked::new(truth.clone(), &[true, false, true, false]);
        let (rms, most) = task.gap_error(&p, &truth);
        assert!(close(rms, ((0.25 + 9.0) / 2.0f64).sqrt(), 1e-12) && most == 3.0);
        assert_eq!(Masked::new(truth.clone(), &[true; 4]).gap_error(&p, &truth), (0.0, 0.0));
        // nothing panics on empty or broken input
        let empty = Masked::new(Mat::zeros(0, 3), &[]);
        let _ = (empty.loss_of(&Mat::zeros(0, 3)), zeros_fill(&empty), rank_one_fill(&empty), determined_near(&empty, 1), LeastSum::new(&empty));
        let broken = Masked::new(Mat::from_rows(&[&[f64::NAN, 1.0], &[1.0, 1.0]]), &[true, true, true, false]);
        let mut ls = LeastSum::new(&broken);
        ls.iterate(10);
        let (w1, w2) = (Mat::zeros(2, 0), Mat::zeros(0, 2));
        let _ = (
            broken.gradients(&w1, &w2),
            broken.flow_for(&w1, &w2, 1.0, 10),
            broken.sharpness(&w1, &w2, None, 10),
            product_zero_start(0, 0, 0, 1.0, &mut Rng::new(1)),
        );
        assert!(least_sum_2x2(0.0, 1.0, 1.0) == 0.0 && lowest_rank_2x2(0.0, 1.0, 1.0).is_none());
    }
}
