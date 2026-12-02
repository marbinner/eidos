//! What a linear map of the plane is and does, read off its matrix: its eigenvalues
//! and eigenvectors, its singular values and vectors, what it keeps (lengths, angles,
//! areas), which of the named kinds of map it is (a rotation, a shear, a projection,
//! ...), and for each kind how far it is from the nearest map of that kind, and which
//! map that is. In double precision.
//!
//! Everything rests on one way of writing a 2 × 2 matrix ([`Parts2`]):
//!
//! ```text
//!     A = t I + r J + p K + q L      I = [1 0; 0 1]   J = [0 -1; 1 0]
//!                                    K = [1 0; 0 -1]  L = [0 1; 1 0]
//! ```
//!
//! `t I + r J` is a turn with a scaling (by κ = √(t² + r²), through the angle of
//! (t, r)); `p K + q L` is a mirror with a scaling (by ρ = √(p² + q²), in the line at
//! half the angle of (p, q)). The four matrices are at right angles to one another
//! and of one size, so the distance between two matrices (the root of the summed
//! squares of the differences of their entries) is √2 times the ordinary distance
//! between their (t, r, p, q). In these numbers
//!
//! ```text
//!     det A = κ² − ρ²        eigenvalues  t ± √(ρ² − r²)        singular values  κ ± ρ
//! ```
//!
//! and every kind of map below is a simple set, which is what makes the nearest map
//! of each kind a matter of a line or two.

use glam::{DMat2, DVec2};

/// How far from a kind (as a share of the matrix's size, or of 1 if it is smaller) a
/// matrix may be and still count as of it: less than shows in three decimals.
pub const TOL: f64 = 1e-4;

/// The quarter turn, anticlockwise.
pub const J: DMat2 = DMat2::from_cols(DVec2::new(0.0, 1.0), DVec2::new(-1.0, 0.0));

/// The unit vector at angle `a`.
pub fn unit(a: f64) -> DVec2 {
    DVec2::new(a.cos(), a.sin())
}

/// The turn by angle `a`, anticlockwise.
pub fn turn(a: f64) -> DMat2 {
    DMat2::from_cols(unit(a), J * unit(a))
}

/// The mirror in the line through 0 at angle `a`.
pub fn mirror(a: f64) -> DMat2 {
    let (s, c) = (2.0 * a).sin_cos();
    DMat2::from_cols(DVec2::new(c, s), DVec2::new(s, -c))
}

/// A matrix from its rows, [[a, b], [c, d]], the way matrices are written.
pub fn rows(a: f64, b: f64, c: f64, d: f64) -> DMat2 {
    DMat2::from_cols(DVec2::new(a, c), DVec2::new(b, d))
}

/// The root of the summed squares of the entries (the Frobenius norm).
pub fn size(m: DMat2) -> f64 {
    (m.x_axis.length_squared() + m.y_axis.length_squared()).sqrt()
}

/// The distance between two matrices: the size of their difference.
pub fn apart(a: DMat2, b: DMat2) -> f64 {
    size(a - b)
}

/// A 2 × 2 matrix as `t I + r J + p K + q L` (see the top of this file).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parts2 {
    pub t: f64,
    pub r: f64,
    pub p: f64,
    pub q: f64,
}

impl Parts2 {
    pub fn of(m: DMat2) -> Parts2 {
        let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
        Parts2 { t: (a + d) * 0.5, r: (c - b) * 0.5, p: (a - d) * 0.5, q: (b + c) * 0.5 }
    }

    pub fn matrix(self) -> DMat2 {
        rows(self.t + self.p, self.q - self.r, self.q + self.r, self.t - self.p)
    }

    /// κ: the scale of the turning part, `t I + r J`.
    pub fn kappa(self) -> f64 {
        self.t.hypot(self.r)
    }

    /// ρ: the scale of the mirroring part, `p K + q L`.
    pub fn rho(self) -> f64 {
        self.p.hypot(self.q)
    }

    /// The angle the turning part turns by (0 if there is no such part).
    pub fn theta(self) -> f64 {
        self.r.atan2(self.t)
    }

    /// Twice the angle of the line the mirroring part mirrors in (0 if there is none).
    pub fn phi(self) -> f64 {
        self.q.atan2(self.p)
    }

    /// The same matrix with the scales of its two parts changed to `kappa` and `rho`,
    /// their angles kept (a part that was not there comes in with angle 0).
    fn scaled(self, kappa: f64, rho: f64) -> Parts2 {
        let (th, ph) = (self.theta(), self.phi());
        Parts2 { t: kappa * th.cos(), r: kappa * th.sin(), p: rho * ph.cos(), q: rho * ph.sin() }
    }

    /// With the mirroring part's scale and the turn's rate `r` changed, the rest kept.
    fn with_rho_r(self, rho: f64, r: f64) -> Parts2 {
        let ph = self.phi();
        Parts2 { r, p: rho * ph.cos(), q: rho * ph.sin(), ..self }
    }
}

/// The point of the curve x² − y² = k (k > 0, the branch with x > 0) nearest to
/// (x0, y0), where x0 is not negative.
fn onto_hyperbola(x0: f64, y0: f64, k: f64) -> (f64, f64) {
    let root = k.sqrt();
    let at = |s: f64| (root * s.cosh(), root * s.sinh());
    let far = |s: f64| {
        let (x, y) = at(s);
        (x - x0).powi(2) + (y - y0).powi(2)
    };
    // The nearest point is no further than the curve's tip (√k, 0) is, which bounds
    // its y, and with it the range of the parameter to look in.
    let reach = ((2.0 * y0.abs() + x0 + 2.0 * root) / root).asinh() + 0.1;
    const STEPS: usize = 240;
    let mut best = (f64::MAX, 0.0);
    for i in 0..=STEPS {
        let s = -reach + 2.0 * reach * i as f64 / STEPS as f64;
        let d = far(s);
        if d < best.0 {
            best = (d, s);
        }
    }
    // (then the lowest point between the neighbours of the best sample: golden section)
    let h = 2.0 * reach / STEPS as f64;
    let (mut lo, mut hi) = (best.1 - h, best.1 + h);
    let g = 0.5 * (5.0f64.sqrt() - 1.0);
    let (mut a, mut b) = (hi - g * (hi - lo), lo + g * (hi - lo));
    let (mut fa, mut fb) = (far(a), far(b));
    for _ in 0..70 {
        if fa < fb {
            (hi, b, fb) = (b, a, fa);
            a = hi - g * (hi - lo);
            fa = far(a);
        } else {
            (lo, a, fa) = (a, b, fb);
            b = lo + g * (hi - lo);
            fb = far(b);
        }
    }
    at(0.5 * (lo + hi))
}

/// The matrix with this trace and this determinant that is nearest to `m` (by the
/// distance [`apart`]). There are many matrices with a given trace and determinant
/// (a whole surface of them): this is the one that changes `m` least.
pub fn nearest_with(m: DMat2, trace: f64, det: f64) -> DMat2 {
    let a = Parts2::of(m);
    // The trace settles t. The determinant is t² + r² − ρ², so r² − ρ² is settled
    // too: a curve in the half-plane of (r, ρ), and the nearest point of it is wanted
    // (the angle of the mirroring part is best left as it is).
    let t = 0.5 * trace;
    let c = det - t * t;
    let rho = a.rho();
    let side = if a.r < 0.0 { -1.0 } else { 1.0 };
    let (r, rho) = if c.abs() < 1e-12 {
        let level = 0.5 * (rho + a.r.abs());
        (side * level, level)
    } else if c > 0.0 {
        let (x, y) = onto_hyperbola(a.r.abs(), rho, c);
        (side * x, y.max(0.0))
    } else {
        let (x, y) = onto_hyperbola(rho, a.r, -c);
        (y, x)
    };
    Parts2 { t, ..a }.with_rho_r(rho, r).matrix()
}

/// The exponential of a matrix, I + M + M²/2 + M³/6 + ...: halved until it is small,
/// summed, and squared back up as many times.
pub fn exp(m: DMat2) -> DMat2 {
    let halvings = (size(m).max(1e-300).log2().ceil().max(0.0) as i32 + 2).min(60);
    let small = m * 0.5f64.powi(halvings);
    let (mut sum, mut term) = (DMat2::IDENTITY, DMat2::IDENTITY);
    for k in 1..=18 {
        term = term * small * (1.0 / k as f64);
        sum += term;
    }
    (0..halvings).fold(sum, |e, _| e * e)
}

/// The power `t` of a matrix, for any real `t`: the real matrices `X(t)` with
/// `X(0) = I`, `X(1) = M` and `X(s) X(t) = X(s + t)`, taken the short way round (a
/// complex pair of eigenvalues turns by its own angle, under a half turn, and not by
/// that and whole turns more). Along `t` every point moves on a path of a flow: the
/// powers are `exp(t L)` for a real `L` with `exp(L) = M`. There is none, and nothing
/// is given, for a matrix that squashes the plane or turns it over, or has a negative
/// eigenvalue: but for a negative multiple of the identity, a half turn scaled,
/// whose powers are the part turns scaled.
pub fn power(m: DMat2, t: f64) -> Option<DMat2> {
    let (trace, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
    let scale = size(m).max(1e-300);
    if !m.is_finite() || !t.is_finite() || det <= 1e-12 * scale * scale {
        return None;
    }
    let id = DMat2::IDENTITY;
    let disc = trace * trace - 4.0 * det;
    let tol = 1e-10 * scale * scale;
    if disc < -tol {
        // a complex pair ρ e^{±iθ}: M = ρ (cos θ I + sin θ N) with N² = −I
        let (re, im) = (0.5 * trace, 0.5 * (-disc).sqrt());
        let (rho, theta) = (det.sqrt(), im.atan2(re));
        let n = (m - id * re) * (1.0 / im);
        Some((id * (t * theta).cos() + n * (t * theta).sin()) * rho.powf(t))
    } else if disc > tol {
        // two real eigenvalues, both to be positive: each eigenvector line scaled by
        // its eigenvalue's power
        let root = disc.sqrt();
        let (hi, lo) = (0.5 * (trace + root), 0.5 * (trace - root));
        (lo > 0.0).then(|| ((m - id * lo) * hi.powf(t) - (m - id * hi) * lo.powf(t)) * (1.0 / (hi - lo)))
    } else {
        // one eigenvalue twice: λ (I + N) with N² = 0, whose power is λᵗ (I + t N)
        let l = 0.5 * trace;
        if l > 0.0 {
            Some((id + (m - id * l) * (t / l)) * l.powf(t))
        } else if apart(m, id * l) <= 1e-9 * scale {
            Some(turn(std::f64::consts::PI * t) * (-l).powf(t))
        } else {
            None
        }
    }
}

/// What the flow `x' = M x` does, where every point `x` moves with the velocity `M x`:
/// read off the trace and the determinant, as the eigenvalues' kinds are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// `det < 0`: in along one eigenvector line, out along the other.
    Saddle,
    /// Real eigenvalues of one sign: every path runs into 0 (`tr < 0`), or out of it.
    Sink,
    Source,
    /// A complex pair: the paths wind into 0 (`tr < 0`), out of it, or close up round it.
    SpiralSink,
    SpiralSource,
    Centre,
    /// `det = 0`: an eigenvalue is 0, and a whole line of points is at rest (every
    /// point, for the zero matrix).
    Resting,
}

impl Flow {
    pub fn of(m: DMat2) -> Flow {
        let (trace, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
        let scale = size(m).max(1e-300);
        let (tol, near) = (1e-9 * scale * scale, 1e-9 * scale);
        if det.abs() <= tol {
            Flow::Resting
        } else if det < 0.0 {
            Flow::Saddle
        } else if trace * trace - 4.0 * det < -tol {
            if trace.abs() <= near {
                Flow::Centre
            } else if trace < 0.0 {
                Flow::SpiralSink
            } else {
                Flow::SpiralSource
            }
        } else if trace < 0.0 {
            Flow::Sink
        } else {
            Flow::Source
        }
    }
}

// ----- the kinds of map ----------------------------------------------------------------

/// A kind of map that takes an equation to be: a thin set among all matrices, so that
/// a matrix dragged about is near one or far from one, and has a nearest map of the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind2 {
    // what it keeps
    Lengths,
    Angles,
    Areas,
    // named maps
    Identity,
    Scaling,
    Rotation,
    Reflection,
    Shear,
    Projection,
    OrthProjection,
    // by the shape of the matrix
    Symmetric,
    Skew,
    Diagonal,
    Triangular,
    // by what doing it again does
    Involution,
    Nilpotent,
    // by what it loses
    Singular,
    Defective,
}

/// Every kind: first the three things a map can keep, then the named kinds.
pub const KINDS2: [Kind2; 18] = [
    Kind2::Lengths,
    Kind2::Angles,
    Kind2::Areas,
    Kind2::Identity,
    Kind2::Scaling,
    Kind2::Rotation,
    Kind2::Reflection,
    Kind2::Shear,
    Kind2::Projection,
    Kind2::OrthProjection,
    Kind2::Symmetric,
    Kind2::Skew,
    Kind2::Diagonal,
    Kind2::Triangular,
    Kind2::Involution,
    Kind2::Nilpotent,
    Kind2::Singular,
    Kind2::Defective,
];

impl Kind2 {
    /// Its place in [`KINDS2`].
    pub fn index(self) -> usize {
        KINDS2.iter().position(|k| *k == self).unwrap_or(0)
    }

    /// The map of this kind nearest to `m` (by the distance [`apart`]). Where several
    /// are equally near (the nearest rotation to the zero matrix), one of them.
    ///
    /// A kind that leaves out a point its equation allows (a shear is not the identity,
    /// and a multiple of the identity has more than one eigenvector line) can give that
    /// point when `m` is as near to it as to anything of the kind: [`Kind2::is`] says no
    /// to it.
    pub fn nearest(self, m: DMat2) -> DMat2 {
        // The equations A² = A and A² = I have lone answers besides their curves of
        // them: 0 and I for the first (the drop onto the point 0, and onto the whole
        // plane), I and −I for the second.
        let lone: &[DMat2] = match self {
            Kind2::Projection | Kind2::OrthProjection => &[DMat2::ZERO, DMat2::IDENTITY],
            Kind2::Involution => &[DMat2::IDENTITY, DMat2::from_cols(DVec2::NEG_X, DVec2::NEG_Y)],
            _ => &[],
        };
        let curved = self.nearest_curved(m);
        lone.iter().copied().fold(curved, |best, b| if apart(m, b) < apart(m, best) { b } else { best })
    }

    fn nearest_curved(self, m: DMat2) -> DMat2 {
        let a = Parts2::of(m);
        let (kappa, rho) = (a.kappa(), a.rho());
        let zero = Parts2 { t: 0.0, r: 0.0, p: 0.0, q: 0.0 };
        // the mirroring part and the turn's rate brought to ρ = |r|: one eigenvalue, twice
        let twice = |a: Parts2| {
            let level = 0.5 * (rho + a.r.abs());
            a.with_rho_r(level, if a.r < 0.0 { -level } else { level })
        };
        let parts = match self {
            Kind2::Identity => Parts2 { t: 1.0, ..zero },
            Kind2::Scaling => Parts2 { t: a.t, ..zero },
            Kind2::Rotation => a.scaled(1.0, 0.0),
            Kind2::Reflection => a.scaled(0.0, 1.0),
            Kind2::Lengths => {
                if kappa >= rho {
                    a.scaled(1.0, 0.0)
                } else {
                    a.scaled(0.0, 1.0)
                }
            }
            Kind2::Angles => {
                if kappa >= rho {
                    a.scaled(kappa, 0.0)
                } else {
                    a.scaled(0.0, rho)
                }
            }
            Kind2::Areas => {
                if kappa >= rho {
                    let (x, y) = onto_hyperbola(kappa, rho, 1.0);
                    a.scaled(x, y.max(0.0))
                } else {
                    let (x, y) = onto_hyperbola(rho, kappa, 1.0);
                    a.scaled(y.max(0.0), x)
                }
            }
            Kind2::Symmetric => Parts2 { r: 0.0, ..a },
            Kind2::Skew => Parts2 { r: a.r, ..zero },
            Kind2::Diagonal => Parts2 { r: 0.0, q: 0.0, ..a },
            Kind2::Triangular => {
                // the entry above the diagonal is q − r, the one below is q + r: the
                // smaller of the two is the one to lose
                if (a.q - a.r).abs() <= (a.q + a.r).abs() {
                    let h = 0.5 * (a.q + a.r);
                    Parts2 { q: h, r: h, ..a }
                } else {
                    let h = 0.5 * (a.q - a.r);
                    Parts2 { q: h, r: -h, ..a }
                }
            }
            Kind2::Singular => a.scaled(0.5 * (kappa + rho), 0.5 * (kappa + rho)),
            Kind2::Defective => twice(a),
            Kind2::Shear => twice(Parts2 { t: 1.0, ..a }),
            Kind2::Nilpotent => twice(Parts2 { t: 0.0, ..a }),
            Kind2::Projection => {
                let (x, y) = onto_hyperbola(rho, a.r, 0.25);
                Parts2 { t: 0.5, ..a }.with_rho_r(x, y)
            }
            Kind2::OrthProjection => Parts2 { t: 0.5, ..a }.with_rho_r(0.5, 0.0),
            Kind2::Involution => {
                let (x, y) = onto_hyperbola(rho, a.r, 1.0);
                Parts2 { t: 0.0, ..a }.with_rho_r(x, y)
            }
        };
        parts.matrix()
    }

    /// How far `m` is from the nearest map of this kind.
    pub fn off(self, m: DMat2) -> f64 {
        apart(m, self.nearest(m))
    }

    /// Is `m` of this kind, to [`TOL`]?
    pub fn is(self, m: DMat2) -> bool {
        let scale = size(m).max(1.0);
        let near = self.off(m) <= TOL * scale;
        let a = Parts2::of(m);
        near && match self {
            // (a map that keeps angles moves the plane: not everything onto 0)
            Kind2::Angles => a.kappa().max(a.rho()) > TOL,
            // (a multiple of the identity has every line as an eigenvector line, and
            // the identity is no shear)
            Kind2::Defective | Kind2::Shear => a.rho() + a.r.abs() > 2.0 * TOL * scale,
            _ => true,
        }
    }
}

/// The kinds `m` is of, as a mask over [`KINDS2`].
pub fn kinds2(m: DMat2) -> [bool; 18] {
    KINDS2.map(|k| k.is(m))
}

// ----- the facts of one map --------------------------------------------------------------

/// The eigenvalues and eigenvector lines of a 2 × 2 matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Eigen2 {
    /// Two different real eigenvalues, the larger first, each with a unit eigenvector.
    Two { l: [f64; 2], v: [DVec2; 2] },
    /// One eigenvalue, twice, and only one eigenvector line.
    One { l: f64, v: DVec2 },
    /// A multiple of the identity: every direction is an eigenvector.
    Every { l: f64 },
    /// A complex pair `re ± i im`, with `im` above 0: no real eigenvector.
    Pair { re: f64, im: f64 },
}

/// A unit vector `v` with `m v = l v`, for an eigenvalue `l` of `m` (not a multiple of
/// the identity): at right angles to the longer row of `m − l I`.
fn eigenvector(m: DMat2, l: f64) -> DVec2 {
    let n = m - DMat2::from_diagonal(DVec2::splat(l));
    let (r1, r2) = (DVec2::new(n.x_axis.x, n.y_axis.x), DVec2::new(n.x_axis.y, n.y_axis.y));
    let r = if r1.length_squared() >= r2.length_squared() { r1 } else { r2 };
    let v = DVec2::new(-r.y, r.x).normalize_or_zero();
    // (pointing right, or straight up: the same arrow whichever way the numbers fell)
    if v == DVec2::ZERO {
        DVec2::X
    } else if v.x < -1e-12 || (v.x.abs() <= 1e-12 && v.y < 0.0) {
        -v
    } else {
        v
    }
}

/// A unit eigenvector of `m` for a real eigenvalue, found to full precision: of the
/// two there are, the one nearer the x axis, pointing right. ([`Facts2`] takes two
/// eigenvalues within its tolerance of each other for one, which is right for saying
/// what a map looks like and too coarse for a factorisation.) For a matrix with a
/// complex pair of eigenvalues there is none: what comes back then belongs to the
/// pair's real part, and is no eigenvector.
pub fn real_eigenvector(m: DMat2) -> DVec2 {
    let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
    let (half, root) = (0.5 * (a + d), (0.25 * (a - d) * (a - d) + b * c).max(0.0).sqrt());
    let (first, second) = (eigenvector(m, half + root), eigenvector(m, half - root));
    if second.x > first.x {
        second
    } else {
        first
    }
}

/// Everything about one map, worked out once.
#[derive(Clone, Copy, Debug)]
pub struct Facts2 {
    pub m: DMat2,
    pub parts: Parts2,
    pub det: f64,
    pub trace: f64,
    /// trace² − 4 det: positive for two real eigenvalues, negative for a complex pair.
    pub disc: f64,
    pub eigen: Eigen2,
    /// The singular values, the larger first.
    pub sigma: [f64; 2],
    /// The angles of the first right and the first left singular vector: `m` sends the
    /// unit vector at `beta` to `sigma[0]` times the one at `alpha`, and the one a
    /// quarter turn on from `beta` to `flip * sigma[1]` times the one a quarter turn on
    /// from `alpha`. So `m = turn(alpha) · diag(sigma[0], flip · sigma[1]) · turn(−beta)`.
    pub alpha: f64,
    pub beta: f64,
    /// 1, or −1 if the map turns the plane over.
    pub flip: f64,
    /// How many dimensions the plane keeps.
    pub rank: usize,
    pub kinds: [bool; 18],
}

impl Facts2 {
    pub fn of(m: DMat2) -> Facts2 {
        let parts = Parts2::of(m);
        let (kappa, rho) = (parts.kappa(), parts.rho());
        let scale = size(m).max(1.0);
        let (det, trace) = (kappa * kappa - rho * rho, 2.0 * parts.t);
        // eigenvalues t ± √(ρ² − r²): real when the mirroring part is at least the turn's rate
        let gap = rho - parts.r.abs();
        let eigen = if gap.abs() <= TOL * scale {
            if rho + parts.r.abs() <= 2.0 * TOL * scale {
                Eigen2::Every { l: parts.t }
            } else {
                Eigen2::One { l: parts.t, v: eigenvector(Kind2::Defective.nearest(m), parts.t) }
            }
        } else if gap > 0.0 {
            let s = (rho * rho - parts.r * parts.r).sqrt();
            let l = [parts.t + s, parts.t - s];
            Eigen2::Two { l, v: l.map(|l| eigenvector(m, l)) }
        } else {
            Eigen2::Pair { re: parts.t, im: (parts.r * parts.r - rho * rho).sqrt() }
        };
        let sigma = [kappa + rho, (kappa - rho).abs()];
        let (theta, phi) = (parts.theta(), parts.phi());
        let rank = if sigma[0] <= TOL {
            0
        } else if sigma[1] <= TOL * scale {
            1
        } else {
            2
        };
        Facts2 {
            m,
            parts,
            det,
            trace,
            disc: 4.0 * (rho * rho - parts.r * parts.r),
            eigen,
            sigma,
            alpha: 0.5 * (phi + theta),
            beta: 0.5 * (phi - theta),
            flip: if kappa >= rho { 1.0 } else { -1.0 },
            rank,
            kinds: kinds2(m),
        }
    }

    pub fn is(&self, kind: Kind2) -> bool {
        self.kinds[kind.index()]
    }

    /// The right singular vectors: the two unit input directions at right angles that
    /// land at right angles, the most stretched first.
    pub fn v(&self) -> [DVec2; 2] {
        [unit(self.beta), J * unit(self.beta)]
    }

    /// The left singular vectors: the unit directions the right ones land along (the
    /// second with the sign it lands with: `m v[k] = sigma[k] u[k]`).
    pub fn u(&self) -> [DVec2; 2] {
        [unit(self.alpha), J * unit(self.alpha) * self.flip]
    }

    pub fn inverse(&self) -> Option<DMat2> {
        (self.rank == 2).then(|| self.m.inverse())
    }

    /// σ₁ / σ₂: how much more the most stretched direction is stretched than the least.
    pub fn condition(&self) -> f64 {
        self.sigma[0] / self.sigma[1]
    }

    /// The largest size of an eigenvalue.
    pub fn spectral_radius(&self) -> f64 {
        match self.eigen {
            Eigen2::Two { l, .. } => l[0].abs().max(l[1].abs()),
            Eigen2::One { l, .. } | Eigen2::Every { l } => l.abs(),
            Eigen2::Pair { re, im } => re.hypot(im),
        }
    }

    /// The symmetric part, (A + Aᵀ)/2, and the skew-symmetric part, (A − Aᵀ)/2.
    pub fn sym_skew(&self) -> (DMat2, DMat2) {
        let a = self.parts;
        (Parts2 { r: 0.0, ..a }.matrix(), Parts2 { t: 0.0, p: 0.0, q: 0.0, r: a.r }.matrix())
    }

    /// The map as a stretch followed by a turn or a mirror: `m = q · s`, with `s`
    /// symmetric, stretching by `sigma` along `v()` with no turning, and `q` keeping
    /// lengths (a turn by `theta` when the map keeps the plane's side up; a mirror
    /// when it turns it over).
    pub fn polar(&self) -> (DMat2, DMat2) {
        let q = if self.flip > 0.0 { turn(self.alpha - self.beta) } else { mirror(0.5 * (self.alpha + self.beta)) };
        (q, q.transpose() * self.m)
    }

    /// How much the unit vector at angle `a` is stretched.
    pub fn stretch(&self, a: f64) -> f64 {
        (self.m * unit(a)).length()
    }

    /// How far the direction at angle `a` is turned, anticlockwise, between −π and π
    /// (not a number where the vector lands on 0).
    pub fn turned(&self, a: f64) -> f64 {
        let (from, to) = (unit(a), self.m * unit(a));
        if to.length_squared() <= 1e-24 {
            f64::NAN
        } else {
            from.perp_dot(to).atan2(from.dot(to))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The powers of a matrix: none of a matrix that squashes the plane, turns it
    /// over or has a negative eigenvalue (but of a negative multiple of the identity);
    /// otherwise the power 0 is the identity, the power 1 the matrix, powers multiply
    /// as they should (so the power ½ is a square root), they are `exp(t L)` for the
    /// `L` that the power's slope at 0 is, and a complex pair turns the short way.
    #[test]
    fn the_powers_of_a_matrix_lead_from_the_identity_to_it() {
        let mut rng = crate::math::rng::Rng::new(41);
        let mut normal = || rng.normal() as f64;
        let (mut had, mut none) = (0, 0);
        let mut samples: Vec<DMat2> = (0..600).map(|_| rows(normal(), normal(), normal(), normal()) * 1.3).collect();
        // (and the edges: one eigenvalue twice, with one eigenvector line and with
        // every line; turns; a negative multiple of the identity)
        samples.extend([
            rows(1.5, 1.0, 0.0, 1.5),
            rows(0.7, 0.0, 0.0, 0.7),
            turn(1.0),
            turn(3.0) * 2.0,
            rows(-2.0, 0.0, 0.0, -2.0),
            rows(1.2, 0.8, 0.3, 1.4),
            DMat2::IDENTITY,
        ]);
        for m in samples {
            let (trace, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
            let disc = trace * trace - 4.0 * det;
            let real_and_not_positive = disc >= 0.0 && 0.5 * (trace - disc.sqrt()) <= 0.0;
            let scalar = apart(m, DMat2::IDENTITY * (0.5 * trace)) < 1e-12;
            let Some(half) = power(m, 0.5) else {
                assert!(det <= 1e-9 || (real_and_not_positive && !scalar), "{m}");
                none += 1;
                continue;
            };
            assert!(det > 0.0 && (!real_and_not_positive || scalar), "{m}");
            had += 1;
            let tol = 1e-8 * size(m).max(1.0) * (1.0 + size(m.inverse()));
            assert!(apart(power(m, 0.0).unwrap(), DMat2::IDENTITY) < tol && apart(power(m, 1.0).unwrap(), m) < tol, "{m}");
            assert!(apart(half * half, m) < tol, "{m}");
            let (s, t) = (0.3, 0.45);
            assert!(apart(power(m, s).unwrap() * power(m, t).unwrap(), power(m, s + t).unwrap()) < tol, "{m}");
            // the slope at 0 is a logarithm: its exponential is the matrix
            let h = 1e-5;
            let log = (power(m, h).unwrap() - power(m, -h).unwrap()) * (0.5 / h);
            assert!(apart(exp(log), m) < 1e-5 * size(m).max(1.0) * (1.0 + size(m.inverse())), "{m}");
            assert!(apart(exp(log * 0.37), power(m, 0.37).unwrap()) < 1e-5 * (1.0 + size(m) + size(m.inverse())), "{m}");
        }
        assert!(had > 150 && none > 150, "{had} {none}");
        // the short way round: a turn by 3 radians reaches its half by 1.5, not by 1.5 − π
        assert!(apart(power(turn(3.0), 0.5).unwrap(), turn(1.5)) < 1e-12 && apart(power(turn(-3.0), 0.5).unwrap(), turn(-1.5)) < 1e-12);
        assert!(apart(power(rows(-2.0, 0.0, 0.0, -2.0), 0.5).unwrap(), turn(std::f64::consts::FRAC_PI_2) * 2.0f64.sqrt()) < 1e-12);
        for m in [
            rows(1.0, 2.0, 2.0, 4.0),
            rows(0.0, 1.0, 1.0, 0.0),
            rows(-1.0, 0.0, 0.0, -2.0),
            rows(-1.0, 1.0, 0.0, -1.0),
            DMat2::ZERO,
            rows(f64::NAN, 0.0, 0.0, 1.0),
        ] {
            assert!(power(m, 0.5).is_none(), "{m}");
        }
    }

    /// What a flow does is what the real parts of the eigenvalues say: all negative,
    /// every path runs in; all positive, out; one of each, a saddle; and a complex
    /// pair winds. (Away from the borders between the kinds.)
    #[test]
    fn a_flow_is_named_by_its_eigenvalues() {
        let mut rng = crate::math::rng::Rng::new(43);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..2000 {
            let m = rows(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64, rng.normal() as f64);
            let (trace, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
            let disc = trace * trace - 4.0 * det;
            if det.abs() < 1e-3 || disc.abs() < 1e-3 || trace.abs() < 1e-3 {
                continue;
            }
            let flow = Flow::of(m);
            seen.insert(format!("{flow:?}"));
            let want = if disc < 0.0 {
                if trace < 0.0 {
                    Flow::SpiralSink
                } else {
                    Flow::SpiralSource
                }
            } else {
                let (hi, lo) = (0.5 * (trace + disc.sqrt()), 0.5 * (trace - disc.sqrt()));
                if lo > 0.0 {
                    Flow::Source
                } else if hi < 0.0 {
                    Flow::Sink
                } else {
                    Flow::Saddle
                }
            };
            assert_eq!(flow, want, "{m}");
            // and a point on a path goes where it says, in the end (long enough for the
            // slower of the two rates to tell): into 0 for a sink, out of 0 for a source
            let rate = if disc < 0.0 { 0.5 * trace.abs() } else { (0.5 * (trace.abs() - disc.sqrt())).abs() };
            let x = DVec2::new(0.7, -0.4);
            let long = 30.0 / rate.max(1e-3);
            match flow {
                Flow::Sink | Flow::SpiralSink => assert!((exp(m * long) * x).length() < 1e-6, "{m}"),
                // (a source: where the point was long ago is as near 0)
                Flow::Source | Flow::SpiralSource => assert!((exp(m * -long) * x).length() < 1e-6, "{m}"),
                _ => {}
            }
        }
        assert_eq!(seen.len(), 5, "{seen:?}");
        assert_eq!(Flow::of(J * 2.0), Flow::Centre);
        assert_eq!(Flow::of(rows(1.0, 2.0, 2.0, 4.0)), Flow::Resting);
        assert_eq!(Flow::of(DMat2::ZERO), Flow::Resting);
    }
    use crate::math::rng::Rng;

    fn random(rng: &mut Rng, spread: f64) -> DMat2 {
        rows(rng.normal() as f64 * spread, rng.normal() as f64 * spread, rng.normal() as f64 * spread, rng.normal() as f64 * spread)
    }

    /// How far `m` is from satisfying the equation that defines the kind (0 for a map
    /// of the kind), worked out from the entries with no help from the parts.
    fn defect(kind: Kind2, m: DMat2) -> f64 {
        let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
        let id = DMat2::IDENTITY;
        let t = m.transpose();
        let det = a * d - b * c;
        match kind {
            Kind2::Identity => size(m - id),
            Kind2::Scaling => b.abs() + c.abs() + (a - d).abs(),
            Kind2::Rotation => size(t * m - id) + (det - 1.0).abs(),
            Kind2::Reflection => size(t * m - id) + (det + 1.0).abs(),
            Kind2::Lengths => size(t * m - id),
            // AᵀA is a multiple of the identity
            Kind2::Angles => {
                let g = t * m;
                (g.x_axis.x - g.y_axis.y).abs() + g.x_axis.y.abs()
            }
            Kind2::Areas => (det.abs() - 1.0).abs(),
            Kind2::Symmetric => (b - c).abs(),
            Kind2::Skew => a.abs() + d.abs() + (b + c).abs(),
            Kind2::Diagonal => b.abs() + c.abs(),
            Kind2::Triangular => b.abs().min(c.abs()),
            Kind2::Singular => det.abs(),
            // the discriminant of the characteristic polynomial
            Kind2::Defective => ((a + d).powi(2) - 4.0 * det).abs(),
            Kind2::Shear => size((m - id) * (m - id)),
            Kind2::Nilpotent => size(m * m),
            Kind2::Projection => size(m * m - m),
            Kind2::OrthProjection => size(m * m - m) + (b - c).abs(),
            Kind2::Involution => size(m * m - id),
        }
    }

    #[test]
    fn the_parts_give_back_the_matrix_and_its_numbers() {
        let mut rng = Rng::new(3);
        for _ in 0..500 {
            let m = random(&mut rng, 1.5);
            let a = Parts2::of(m);
            assert!(apart(a.matrix(), m) < 1e-12);
            // the turning part is a scaled turn, the mirroring part a scaled mirror
            assert!(apart(a.scaled(a.kappa(), 0.0).matrix(), turn(a.theta()) * a.kappa()) < 1e-12);
            assert!(apart(a.scaled(0.0, a.rho()).matrix(), mirror(0.5 * a.phi()) * a.rho()) < 1e-12);
            // the size is √2 times the length of (t, r, p, q)
            assert!((size(m) - (2.0 * (a.t * a.t + a.r * a.r + a.p * a.p + a.q * a.q)).sqrt()).abs() < 1e-12);
            let f = Facts2::of(m);
            assert!((f.det - m.determinant()).abs() < 1e-12 && (f.trace - (m.x_axis.x + m.y_axis.y)).abs() < 1e-12);
            assert!((f.disc - (f.trace * f.trace - 4.0 * f.det)).abs() < 1e-11);
        }
    }

    #[test]
    fn the_singular_values_and_vectors_are_what_they_say() {
        let mut rng = Rng::new(4);
        let mut flipped = 0;
        for i in 0..600 {
            // (every so often a matrix that squashes the plane, or keeps angles)
            let m = match i % 6 {
                0 => Kind2::Singular.nearest(random(&mut rng, 1.5)),
                1 => Kind2::Angles.nearest(random(&mut rng, 1.5)),
                _ => random(&mut rng, 1.5),
            };
            let f = Facts2::of(m);
            let (u, v) = (f.u(), f.v());
            assert!(f.sigma[0] >= f.sigma[1] && f.sigma[1] >= 0.0);
            for k in 0..2 {
                assert!((u[k].length() - 1.0).abs() < 1e-12 && (v[k].length() - 1.0).abs() < 1e-12);
                assert!((m * v[k] - u[k] * f.sigma[k]).length() < 1e-11, "{m}: {k}");
            }
            assert!(u[0].dot(u[1]).abs() < 1e-12 && v[0].dot(v[1]).abs() < 1e-12);
            // nothing is stretched more than σ₁ or less than σ₂
            for d in 0..180 {
                let s = f.stretch((d as f64).to_radians());
                assert!(s <= f.sigma[0] + 1e-11 && s >= f.sigma[1] - 1e-11);
            }
            assert!((f.sigma[0] * f.sigma[1] - f.det.abs()).abs() < 1e-11);
            let built = turn(f.alpha) * DMat2::from_diagonal(DVec2::new(f.sigma[0], f.flip * f.sigma[1])) * turn(-f.beta);
            assert!(apart(built, m) < 1e-11, "{m}");
            // a stretch with no turning, then a turn or a mirror
            let (q, s) = f.polar();
            assert!(apart(q * s, m) < 1e-11 && apart(q.transpose() * q, DMat2::IDENTITY) < 1e-11 && (s.x_axis.y - s.y_axis.x).abs() < 1e-11);
            assert!((q.determinant() - f.flip).abs() < 1e-11);
            for k in 0..2 {
                assert!((s * v[k] - v[k] * f.sigma[k]).length() < 1e-11);
            }
            flipped += (f.flip < 0.0) as usize;
        }
        assert!(flipped > 150, "{flipped}");
    }

    #[test]
    fn the_eigenvalues_and_eigenvectors_are_what_they_say() {
        let mut rng = Rng::new(5);
        let mut seen = [0; 4];
        for i in 0..800 {
            let m = match i % 8 {
                0 => Kind2::Defective.nearest(random(&mut rng, 1.5)),
                1 => Kind2::Scaling.nearest(random(&mut rng, 1.5)),
                _ => random(&mut rng, 1.5),
            };
            let f = Facts2::of(m);
            match f.eigen {
                Eigen2::Two { l, v } => {
                    seen[0] += 1;
                    assert!(l[0] > l[1]);
                    for k in 0..2 {
                        assert!((v[k].length() - 1.0).abs() < 1e-12 && (m * v[k] - v[k] * l[k]).length() < 1e-9, "{m}");
                    }
                    assert!((l[0] + l[1] - f.trace).abs() < 1e-11 && (l[0] * l[1] - f.det).abs() < 1e-11);
                }
                Eigen2::One { l, v } => {
                    seen[1] += 1;
                    assert!((m * v - v * l).length() < 1e-9 && (2.0 * l - f.trace).abs() < 1e-11, "{m}");
                    // no other line stays on itself
                    assert!((1..180)
                        .filter(|d| unit((*d as f64).to_radians()).perp_dot(v).abs() > 0.02)
                        .all(|d| f.turned((d as f64).to_radians()).abs() > 1e-9));
                    assert!(f.is(Kind2::Defective));
                }
                Eigen2::Every { l } => {
                    seen[2] += 1;
                    assert!(apart(m, DMat2::IDENTITY * l) < 1e-9 && f.is(Kind2::Scaling) && !f.is(Kind2::Defective));
                }
                Eigen2::Pair { re, im } => {
                    seen[3] += 1;
                    assert!(im > 0.0 && (2.0 * re - f.trace).abs() < 1e-11 && (re * re + im * im - f.det).abs() < 1e-11);
                    // every direction is turned the same way round
                    let turns: Vec<f64> = (0..180).map(|d| f.turned((d as f64).to_radians())).collect();
                    assert!(turns.iter().all(|t| *t > 0.0) || turns.iter().all(|t| *t < 0.0), "{m}");
                }
            }
            let radius = f.spectral_radius();
            assert!(radius <= f.sigma[0] + 1e-9);
        }
        assert!(seen.iter().all(|n| *n >= 90), "{seen:?}");
    }

    /// The nearest map of each kind is of the kind, and nothing of the kind is nearer.
    #[test]
    fn the_nearest_of_each_kind_is_of_the_kind_and_the_nearest() {
        let mut rng = Rng::new(6);
        for kind in KINDS2 {
            for trial in 0..60 {
                let m = random(&mut rng, if trial % 2 == 0 { 0.8 } else { 2.0 });
                let near = kind.nearest(m);
                let off = kind.off(m);
                let scale = size(near).max(1.0);
                assert!(defect(kind, near) < 1e-8 * scale * scale, "{kind:?}: {near} is not one (off by {})", defect(kind, near));
                // matrices of the kind all round: the nearest of the kind to a matrix
                // near `near`, or to any matrix at all
                for other in 0..400 {
                    let seed = if other % 4 == 0 { random(&mut rng, 2.0) } else { near + random(&mut rng, 0.02 + 0.3 * (other % 5) as f64) };
                    let b = kind.nearest(seed);
                    assert!(defect(kind, b) < 1e-8 * size(b).max(1.0).powi(2), "{kind:?}: {b}");
                    assert!(apart(m, b) >= off - 1e-7, "{kind:?}: {b} is {} from {m}, nearer than {near} at {off}", apart(m, b));
                }
                // and a second time it stays where it is
                assert!(apart(kind.nearest(near), near) < 1e-7, "{kind:?}: {near} moves to {}", kind.nearest(near));
            }
        }
    }

    /// Matrices everyone knows, and the kinds they are of: exactly these and no others.
    #[test]
    fn well_known_matrices_are_of_the_kinds_they_should_be() {
        use Kind2::*;
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let cases: [(&str, DMat2, &[Kind2]); 14] = [
            (
                "the identity",
                rows(1.0, 0.0, 0.0, 1.0),
                &[Lengths, Angles, Areas, Identity, Scaling, Rotation, Projection, OrthProjection, Symmetric, Diagonal, Triangular, Involution],
            ),
            ("twice everything", rows(2.0, 0.0, 0.0, 2.0), &[Angles, Scaling, Symmetric, Diagonal, Triangular]),
            ("a turn by 45°", rows(h, -h, h, h), &[Lengths, Angles, Areas, Rotation]),
            ("a quarter turn", rows(0.0, -1.0, 1.0, 0.0), &[Lengths, Angles, Areas, Rotation, Skew]),
            ("a half turn", rows(-1.0, 0.0, 0.0, -1.0), &[Lengths, Angles, Areas, Scaling, Rotation, Symmetric, Diagonal, Triangular, Involution]),
            ("the swap of x and y", rows(0.0, 1.0, 1.0, 0.0), &[Lengths, Angles, Areas, Reflection, Symmetric, Involution]),
            ("the mirror in the x axis", rows(1.0, 0.0, 0.0, -1.0), &[Lengths, Angles, Areas, Reflection, Symmetric, Diagonal, Triangular, Involution]),
            ("a shear", rows(1.0, 1.0, 0.0, 1.0), &[Areas, Shear, Triangular, Defective]),
            ("a drop onto the x axis", rows(1.0, 0.0, 0.0, 0.0), &[Projection, OrthProjection, Symmetric, Diagonal, Triangular, Singular]),
            ("a slanted drop onto the x axis", rows(1.0, 1.0, 0.0, 0.0), &[Projection, Triangular, Singular]),
            ("a stretch along the axes", rows(2.0, 0.0, 0.0, 0.5), &[Areas, Symmetric, Diagonal, Triangular]),
            ("a nilpotent", rows(0.0, 1.0, 0.0, 0.0), &[Triangular, Nilpotent, Singular, Defective]),
            ("an involution that is no mirror", rows(1.0, 1.0, 0.0, -1.0), &[Areas, Triangular, Involution]),
            ("the zero matrix", rows(0.0, 0.0, 0.0, 0.0), &[Scaling, Projection, OrthProjection, Symmetric, Skew, Diagonal, Triangular, Nilpotent, Singular]),
        ];
        for (name, m, want) in cases {
            let got: Vec<Kind2> = KINDS2.into_iter().filter(|k| k.is(m)).collect();
            let mut want = want.to_vec();
            want.sort_by_key(|k| k.index());
            assert_eq!(got, want, "{name}");
            assert_eq!(Facts2::of(m).kinds, kinds2(m));
        }
        // a matrix typed to two decimals is not a rotation, and says how far off it is
        let nearly = rows(0.71, -0.71, 0.71, 0.71);
        assert!(!Kind2::Rotation.is(nearly) && (Kind2::Rotation.off(nearly) - 2.0 * (0.71 * 2.0f64.sqrt() - 1.0).abs() / 2.0f64.sqrt()).abs() < 1e-9);
    }

    /// The nearest matrix with a given trace and determinant has them, and no matrix
    /// with them that the test can find is nearer.
    #[test]
    fn the_nearest_matrix_with_a_trace_and_a_determinant() {
        let mut rng = Rng::new(8);
        for _ in 0..300 {
            let m = random(&mut rng, 1.3);
            let (trace, det) = (rng.normal() as f64 * 2.0, rng.normal() as f64 * 2.0);
            let near = nearest_with(m, trace, det);
            let scale = size(near).max(1.0);
            assert!(
                (near.x_axis.x + near.y_axis.y - trace).abs() < 1e-9 * scale && (near.determinant() - det).abs() < 1e-8 * scale * scale,
                "{m} to {trace}, {det}: {near}"
            );
            // others with that trace and determinant: the nearest such to matrices round about
            for other in 0..200 {
                let seed = if other % 4 == 0 { random(&mut rng, 2.0) } else { near + random(&mut rng, 0.02 + 0.3 * (other % 5) as f64) };
                let b = nearest_with(seed, trace, det);
                assert!((b.determinant() - det).abs() < 1e-7 * size(b).max(1.0).powi(2));
                assert!(apart(m, b) >= apart(m, near) - 1e-7, "{b} is nearer to {m} than {near}");
            }
            // a matrix that has them already stays where it is
            assert!(apart(nearest_with(near, trace, det), near) < 1e-7);
        }
        // the trace and determinant a matrix has leave it alone
        let m = rows(1.5, -0.5, 0.5, 1.2);
        assert!(apart(nearest_with(m, 2.7, 2.05), m) < 1e-9);
    }

    /// The exponential: of a quarter turn's multiple it is a turn, of a diagonal
    /// matrix the exponentials of its entries, and of a sum of two that commute the
    /// product of theirs; its determinant is e to the trace.
    #[test]
    fn the_exponential_is_what_it_should_be() {
        let mut rng = Rng::new(9);
        for _ in 0..100 {
            let (a, b) = (rng.normal() as f64 * 2.0, rng.normal() as f64 * 2.0);
            assert!(apart(exp(J * a), turn(a)) < 1e-10);
            assert!(apart(exp(rows(a, 0.0, 0.0, b)), rows(a.exp(), 0.0, 0.0, b.exp())) < 1e-9 * (1.0 + a.exp() + b.exp()));
            let m = random(&mut rng, 1.5);
            let e = exp(m);
            assert!((e.determinant() - (m.x_axis.x + m.y_axis.y).exp()).abs() < 1e-8 * (1.0 + e.determinant().abs()), "{m}");
            assert!(apart(exp(m * 0.5) * exp(m * 0.5), e) < 1e-8 * (1.0 + size(e)) && apart(exp(m) * exp(m * -1.0), DMat2::IDENTITY) < 1e-7 * (1.0 + size(e)));
        }
        assert!(apart(exp(DMat2::ZERO), DMat2::IDENTITY) < 1e-15);
    }

    /// The eigenvector found to full precision is one, also where the two eigenvalues
    /// are a hair apart.
    #[test]
    fn the_precise_eigenvector_is_an_eigenvector() {
        let mut rng = Rng::new(21);
        let mut close = 0;
        for round in 0..400 {
            // two eigenvalues, far apart or (every other round) a hair apart, on two lines
            let (l1, gap) = (rng.normal() as f64, if round % 2 == 0 { rng.normal() as f64 } else { 1e-5 * rng.normal() as f64 });
            let x = random(&mut rng, 1.0);
            if x.determinant().abs() < 0.2 {
                continue;
            }
            let m = x * rows(l1, 0.0, 0.0, l1 + gap) * x.inverse();
            let v = real_eigenvector(m);
            let l = v.dot(m * v);
            assert!((v.length() - 1.0).abs() < 1e-12 && v.x >= 0.0);
            assert!((m * v - v * l).length() < 1e-9 * size(m).max(1.0) / x.determinant().abs(), "{m}: {v}");
            close += (round % 2 == 1) as usize;
        }
        // (the case it is for did come up: eigenvalues a hair apart)
        assert!(close > 50, "{close}");
        assert_eq!(real_eigenvector(DMat2::IDENTITY * 2.0), DVec2::X);
        assert_eq!(real_eigenvector(rows(1.0, 1.0, 0.0, 1.0)), DVec2::X);
    }

    #[test]
    fn rank_and_inverse_follow_the_singular_values() {
        assert_eq!(Facts2::of(rows(0.0, 0.0, 0.0, 0.0)).rank, 0);
        assert_eq!(Facts2::of(rows(1.0, 2.0, 0.5, 1.0)).rank, 1);
        assert!(Facts2::of(rows(1.0, 2.0, 0.5, 1.0)).inverse().is_none());
        let f = Facts2::of(rows(1.5, -0.5, 0.5, 1.2));
        assert_eq!(f.rank, 2);
        assert!(apart(f.inverse().unwrap() * f.m, DMat2::IDENTITY) < 1e-12 && (f.condition() - f.sigma[0] / f.sigma[1]).abs() < 1e-12);
        let (s, k) = f.sym_skew();
        assert!(apart(s + k, f.m) < 1e-12 && apart(s, s.transpose()) < 1e-12 && apart(k, -k.transpose()) < 1e-12);
    }
}
