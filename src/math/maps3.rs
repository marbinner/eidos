//! What a linear map of space is and does, read off its 3 × 3 matrix: the twin of
//! [`super::maps`] one dimension up. Its singular values and vectors, its eigenvalues
//! and the lines and planes it keeps, what it keeps (lengths, angles, volumes), which
//! of the named kinds of map it is, and for each kind how far it is from the nearest
//! map of that kind, and which map that is. In double precision.
//!
//! There is no four-number trick here as there is in the plane. The nearest map of a
//! kind comes instead from one of three places: a kind that is a flat set of matrices
//! (symmetric, diagonal, a multiple of the identity) has it by setting entries; a kind
//! made by lengths (a rotation, an orthogonal matrix, one that keeps volumes) has it
//! through the singular value decomposition, changing the singular values and leaving
//! the singular vectors be; and the kinds made by a line and a plane (a projection, a
//! shear, an involution) have it by a search over the directions of the sphere.

use super::linalg;
use super::maps::TOL;
use glam::{DMat3, DVec3};

/// The root of the summed squares of the entries.
pub fn size(m: DMat3) -> f64 {
    (m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared()).sqrt()
}

/// The distance between two matrices: the size of their difference.
pub fn apart(a: DMat3, b: DMat3) -> f64 {
    size(a - b)
}

/// A matrix from its rows, the way matrices are written.
pub fn rows(r: [[f64; 3]; 3]) -> DMat3 {
    DMat3::from_cols(DVec3::new(r[0][0], r[1][0], r[2][0]), DVec3::new(r[0][1], r[1][1], r[2][1]), DVec3::new(r[0][2], r[1][2], r[2][2]))
}

/// The matrix `u vᵀ`: it sends x to u times (v·x).
pub fn outer(u: DVec3, v: DVec3) -> DMat3 {
    DMat3::from_cols(u * v.x, u * v.y, u * v.z)
}

/// The turn by `angle` about the unit vector `axis` (anticlockwise seen from its tip).
pub fn turn(axis: DVec3, angle: f64) -> DMat3 {
    DMat3::from_axis_angle(axis, angle)
}

/// The mirror in the plane through 0 at right angles to the unit vector `n`.
pub fn mirror(n: DVec3) -> DMat3 {
    DMat3::IDENTITY - outer(n, n) * 2.0
}

fn row_major(m: DMat3) -> [f64; 9] {
    let c = m.to_cols_array_2d();
    std::array::from_fn(|k| c[k % 3][k / 3])
}

/// The arrow along the same line whose largest number (the first of them, if two are
/// as large) is positive: one arrow for a line, whichever way round it was found.
pub fn forward(v: DVec3) -> DVec3 {
    let a = v.abs();
    let lead = if a.x >= a.y && a.x >= a.z {
        v.x
    } else if a.y >= a.z {
        v.y
    } else {
        v.z
    };
    if lead < 0.0 {
        -v
    } else {
        v
    }
}

/// Two unit arrows at right angles that span the plane of `a` and `b`, the same two
/// however that plane was found: the first is the shadow in the plane of the axis that
/// lies nearest to it, the second a quarter turn on from it.
pub fn plane_frame(a: DVec3, b: DVec3) -> [DVec3; 2] {
    let normal = forward(a.cross(b).normalize_or_zero());
    if normal == DVec3::ZERO {
        return [a, b];
    }
    let n = normal.abs();
    let axis = if n.x <= n.y && n.x <= n.z {
        DVec3::X
    } else if n.y <= n.z {
        DVec3::Y
    } else {
        DVec3::Z
    };
    let first = (axis - normal * axis.dot(normal)).normalize();
    [first, normal.cross(first)]
}

/// The singular value decomposition `m = u · diag(s) · vᵀ`: `u` and `v` orthogonal
/// whatever the rank, the singular values largest first. Each column of `v` is the
/// arrow along its line that points [`forward`] (and the column of `u` goes with it):
/// the same arrows from one moment to the next as a matrix changes.
pub fn svd(m: DMat3) -> (DMat3, [f64; 3], DMat3) {
    let (u, s, v) = linalg::svd(&row_major(m), 3, 3);
    let matrix = |q: &[f64]| DMat3::from_cols(DVec3::new(q[0], q[3], q[6]), DVec3::new(q[1], q[4], q[7]), DVec3::new(q[2], q[5], q[8]));
    let (mut u, mut v) = (matrix(&u), matrix(&v));
    for k in 0..3 {
        if forward(v.col(k)) != v.col(k) {
            *v.col_mut(k) = -v.col(k);
            *u.col_mut(k) = -u.col(k);
        }
    }
    (u, [s[0], s[1], s[2]], v)
}

/// The eigenvalues (largest first) and unit eigenvectors of a symmetric matrix.
pub fn eig_sym(m: DMat3) -> ([f64; 3], [DVec3; 3]) {
    let (l, v) = linalg::eig_sym(&row_major(m), 3);
    ([l[0], l[1], l[2]], std::array::from_fn(|k| DVec3::new(v[3 * k], v[3 * k + 1], v[3 * k + 2])))
}

/// The directions (an orthonormal set) that `m` sends to 0, counting as 0 what is
/// below `tol`: none, a line's, a plane's or all three.
fn null_space(m: DMat3, tol: f64) -> Vec<DVec3> {
    let (_, s, v) = svd(m);
    (0..3).filter(|&k| s[k] <= tol).map(|k| v.col(k)).collect()
}

/// A unit vector `v` and a vector `u` with `v·u = c` whose matrix `u vᵀ` is nearest to
/// `m`: the nearest matrix that squashes space onto a line and has trace `c`. (With
/// c = 1 it is a projection onto a line; with c = 0 its square is 0.)
fn nearest_onto_line(m: DMat3, c: f64) -> DMat3 {
    // For a given unit v the best u is M v − (v·M v − c) v, and what is left over is
    // |M|² − |M v|² + (v·M v − c)²: a function on the sphere, the same at v and −v.
    let left = |v: DVec3| {
        let mv = m * v;
        -mv.length_squared() + (v.dot(mv) - c).powi(2)
    };
    // (every direction of half the sphere, evenly, then downhill from the best few)
    const N: usize = 200;
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let mut starts: Vec<(f64, DVec3)> = (0..N)
        .map(|i| {
            let z = (i as f64 + 0.5) / N as f64;
            let r = (1.0 - z * z).sqrt();
            let v = DVec3::new(r * (golden * i as f64).cos(), r * (golden * i as f64).sin(), z);
            (left(v), v)
        })
        .collect();
    starts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mt, mtm) = (m.transpose(), m.transpose() * m);
    let mut best = starts[0];
    for &(mut value, mut v) in starts.iter().take(3) {
        let mut step = 0.3;
        for _ in 0..80 {
            // the slope of what is left over, less its part along v (which would only
            // lengthen v): the way downhill along the sphere
            let slope = mtm * v * -2.0 + (m * v + mt * v) * (2.0 * (v.dot(m * v) - c));
            let along = slope - v * slope.dot(v);
            let steep = along.length();
            if steep < 1e-13 {
                break;
            }
            let mut moved = false;
            while step > 1e-14 {
                let next = (v - along * (step / steep)).normalize();
                let there = left(next);
                if there < value {
                    (value, v, moved) = (there, next, true);
                    step *= 1.6;
                    break;
                }
                step *= 0.5;
            }
            if !moved {
                break;
            }
        }
        if value < best.0 {
            best = (value, v);
        }
    }
    let v = best.1;
    let mv = m * v;
    outer(mv - v * (v.dot(mv) - c), v)
}

/// Three positive numbers whose product is 1, nearest to `s` (which are not negative).
fn onto_unit_volume(s: [f64; 3]) -> [f64; 3] {
    // As e^t with the three t adding up to 0: a function of two numbers, taken
    // downhill by Newton's steps from the numbers scaled to have the product 1.
    let floor = |x: f64| x.max(1e-6);
    let mean = (floor(s[0]) * floor(s[1]) * floor(s[2])).cbrt();
    let mut t = [(floor(s[0]) / mean).ln(), (floor(s[1]) / mean).ln()];
    let far = |t: [f64; 2]| {
        let e = [t[0].exp(), t[1].exp(), (-t[0] - t[1]).exp()];
        (0..3).map(|k| (e[k] - s[k]).powi(2)).sum::<f64>()
    };
    let mut value = far(t);
    for _ in 0..200 {
        let e = [t[0].exp(), t[1].exp(), (-t[0] - t[1]).exp()];
        // slopes and curvatures of Σ (e_k − s_k)², the third e depending on both t
        let d = [e[0] * (e[0] - s[0]), e[1] * (e[1] - s[1]), e[2] * (e[2] - s[2])];
        let dd = [e[0] * (2.0 * e[0] - s[0]), e[1] * (2.0 * e[1] - s[1]), e[2] * (2.0 * e[2] - s[2])];
        let g = [2.0 * (d[0] - d[2]), 2.0 * (d[1] - d[2])];
        let h = [[2.0 * (dd[0] + dd[2]), 2.0 * dd[2]], [2.0 * dd[2], 2.0 * (dd[1] + dd[2])]];
        let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
        // Newton's step where the curvature is that of a bowl, straight downhill otherwise
        let mut step =
            if det > 1e-12 && h[0][0] > 0.0 { [-(h[1][1] * g[0] - h[0][1] * g[1]) / det, -(h[0][0] * g[1] - h[1][0] * g[0]) / det] } else { [-g[0], -g[1]] };
        let mut moved = false;
        for _ in 0..40 {
            let next = [t[0] + step[0], t[1] + step[1]];
            let there = far(next);
            if there < value {
                (t, value, moved) = (next, there, true);
                break;
            }
            step = [step[0] * 0.5, step[1] * 0.5];
        }
        if !moved || (g[0].abs() + g[1].abs()) < 1e-14 {
            break;
        }
    }
    [t[0].exp(), t[1].exp(), (-t[0] - t[1]).exp()]
}

/// The exponential of a matrix, I + M + M²/2 + M³/6 + ...: halved until it is small,
/// summed, and squared back up as many times.
pub fn exp(m: DMat3) -> DMat3 {
    let halvings = (size(m).max(1e-300).log2().ceil().max(0.0) as i32 + 2).min(60);
    let small = m * 0.5f64.powi(halvings);
    let (mut sum, mut term) = (DMat3::IDENTITY, DMat3::IDENTITY);
    for k in 1..=18 {
        term = term * small * (1.0 / k as f64);
        sum += term;
    }
    (0..halvings).fold(sum, |e, _| e * e)
}

/// The three numbers the characteristic polynomial is made of: the trace, the sum of
/// the three 2 × 2 determinants along the diagonal, and the determinant.
fn invariants(m: DMat3) -> (f64, f64, f64) {
    let trace = m.x_axis.x + m.y_axis.y + m.z_axis.z;
    let minors = m.x_axis.x * m.y_axis.y - m.y_axis.x * m.x_axis.y + m.x_axis.x * m.z_axis.z - m.z_axis.x * m.x_axis.z + m.y_axis.y * m.z_axis.z
        - m.z_axis.y * m.y_axis.z;
    (trace, minors, m.determinant())
}

/// The real logarithm of a matrix: the `L` with `exp(L) = M` whose eigenvalues have
/// imaginary parts under π (so that a turn's logarithm turns the short way round).
/// There is one for a matrix with no eigenvalue that is 0 or negative, and nothing
/// is given for any other. Found by taking square roots until the matrix is near the
/// identity (Denman and Beavers' iteration), summing the series of log(I + X) there,
/// and doubling back as many times.
pub fn log(m: DMat3) -> Option<DMat3> {
    let scale = size(m).max(1e-300);
    let (trace, minors, det) = invariants(m);
    if !m.is_finite() || det <= 1e-12 * scale * scale * scale {
        return None;
    }
    let (roots, _) = cubic(trace, minors, det);
    if roots.iter().any(|l| *l <= 1e-9 * scale) {
        return None;
    }
    let id = DMat3::IDENTITY;
    let (mut near, mut halvings) = (m, 0);
    while apart(near, id) > 0.25 && halvings < 60 {
        // the square root of `near`: Y and Z go to it and to its inverse together
        let (mut y, mut z) = (near, id);
        for _ in 0..60 {
            let (next_y, next_z) = ((y + z.inverse()) * 0.5, (z + y.inverse()) * 0.5);
            let moved = apart(next_y, y);
            (y, z) = (next_y, next_z);
            if moved <= 1e-15 * size(y).max(1.0) {
                break;
            }
        }
        if !y.is_finite() {
            return None;
        }
        (near, halvings) = (y, halvings + 1);
    }
    // log(I + X) = X − X²/2 + X³/3 − ...
    let x = near - id;
    let (mut sum, mut term) = (DMat3::ZERO, id);
    for n in 1..=44 {
        term *= x;
        sum += term * (if n % 2 == 1 { 1.0 } else { -1.0 } / n as f64);
    }
    let log = sum * 2.0f64.powi(halvings);
    log.is_finite().then_some(log)
}

/// The power `t` of a matrix, for any real `t`: `exp(t L)` for its real logarithm `L`
/// ([`log`]), so that the power 0 is the identity, the power 1 the matrix, and powers
/// multiply as they should. Along `t` every point moves on a path of the flow
/// `x' = L x`. Nothing, for a matrix with an eigenvalue that is 0 or negative.
pub fn power(m: DMat3, t: f64) -> Option<DMat3> {
    if !t.is_finite() {
        return None;
    }
    log(m).map(|l| exp(l * t))
}

/// What the flow `x' = M x` does, where every point `x` moves with the velocity `M x`:
/// read off the real parts of the eigenvalues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// All negative: every path runs into 0. All positive: out of it.
    Sink,
    Source,
    /// Some negative and some positive: in along some directions, out along others.
    Saddle,
    /// An eigenvalue is 0: a whole line of points (or more) is at rest.
    Resting,
    /// A complex pair with real part 0 (and the third eigenvalue not 0): the paths
    /// circle a line for ever, moving along it.
    Circling,
}

impl Flow {
    /// The kind, and whether the paths wind (the matrix has a complex pair).
    pub fn of(m: DMat3) -> (Flow, bool) {
        let scale = size(m).max(1e-300);
        let (trace, minors, det) = invariants(m);
        let (roots, pair) = cubic(trace, minors, det);
        let pair = pair.filter(|(_, im)| *im > 1e-9 * scale);
        let near = 1e-9 * scale;
        let mut parts: Vec<f64> = roots.clone();
        if let Some((re, _)) = pair {
            parts.push(re);
        }
        let kind = if det.abs() <= 1e-9 * scale * scale * scale || roots.iter().any(|l| l.abs() <= near) {
            Flow::Resting
        } else if parts.iter().any(|re| re.abs() <= near) {
            Flow::Circling
        } else if parts.iter().all(|re| *re < 0.0) {
            Flow::Sink
        } else if parts.iter().all(|re| *re > 0.0) {
            Flow::Source
        } else {
            Flow::Saddle
        };
        (kind, pair.is_some())
    }
}

// ----- the kinds of map ----------------------------------------------------------------

/// A kind of map of space that takes an equation to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind3 {
    // what it keeps
    Lengths,
    Angles,
    Volumes,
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
    // by what doing it again does, and by what it loses
    Involution,
    Singular,
}

/// Every kind: first the three things a map can keep, then the named kinds.
pub const KINDS3: [Kind3; 16] = [
    Kind3::Lengths,
    Kind3::Angles,
    Kind3::Volumes,
    Kind3::Identity,
    Kind3::Scaling,
    Kind3::Rotation,
    Kind3::Reflection,
    Kind3::Shear,
    Kind3::Projection,
    Kind3::OrthProjection,
    Kind3::Symmetric,
    Kind3::Skew,
    Kind3::Diagonal,
    Kind3::Triangular,
    Kind3::Involution,
    Kind3::Singular,
];

impl Kind3 {
    /// Its place in [`KINDS3`].
    pub fn index(self) -> usize {
        KINDS3.iter().position(|k| *k == self).unwrap_or(0)
    }

    /// The map of this kind nearest to `m` (by the distance [`apart`]); where several
    /// are equally near, one of them. For the kinds found by a search (a projection
    /// that is not at right angles, a shear, an involution) it is the nearest the
    /// search finds: near such a map it is the nearest there is, and far from all of
    /// them it can be one of several about as near.
    ///
    /// A kind that leaves out a point its equation allows (a shear is not the
    /// identity) can give that point when `m` is as near to it as to anything of the
    /// kind: [`Kind3::is`] says no to it.
    pub fn nearest(self, m: DMat3) -> DMat3 {
        let id = DMat3::IDENTITY;
        let t = m.transpose();
        let nearer = |a: DMat3, b: DMat3| if apart(m, a) <= apart(m, b) { a } else { b };
        let diagonal = |d: [f64; 3]| DMat3::from_diagonal(DVec3::from_array(d));
        match self {
            Kind3::Identity => id,
            Kind3::Scaling => id * ((m.x_axis.x + m.y_axis.y + m.z_axis.z) / 3.0),
            Kind3::Symmetric => (m + t) * 0.5,
            Kind3::Skew => (m - t) * 0.5,
            Kind3::Diagonal => diagonal([m.x_axis.x, m.y_axis.y, m.z_axis.z]),
            Kind3::Triangular => {
                // the entries below the diagonal set to 0, or those above it: whichever are smaller
                let upper = DMat3::from_cols(DVec3::new(m.x_axis.x, 0.0, 0.0), DVec3::new(m.y_axis.x, m.y_axis.y, 0.0), m.z_axis);
                let lower = DMat3::from_cols(m.x_axis, DVec3::new(0.0, m.y_axis.y, m.y_axis.z), DVec3::new(0.0, 0.0, m.z_axis.z));
                nearer(upper, lower)
            }
            Kind3::Lengths | Kind3::Angles | Kind3::Rotation | Kind3::Volumes | Kind3::Singular => {
                let (u, s, v) = svd(m);
                // (which side out the pair of frames u, v puts space)
                let side = (u * v.transpose()).determinant().signum();
                let s = match self {
                    Kind3::Lengths => [1.0; 3],
                    Kind3::Angles => [(s[0] + s[1] + s[2]) / 3.0; 3],
                    // a turn: where the frames turn space inside out, the least stretched direction is turned back
                    Kind3::Rotation => [1.0, 1.0, side],
                    Kind3::Volumes => onto_unit_volume(s),
                    _ => [s[0], s[1], 0.0],
                };
                u * diagonal(s) * v.transpose()
            }
            Kind3::Reflection => {
                // the mirror I − 2 n nᵀ with n·M n as small as can be: the direction the
                // symmetric part scales by least
                let (_, e) = eig_sym((m + t) * 0.5);
                mirror(e[2])
            }
            Kind3::OrthProjection => {
                // of the symmetric part, each scaling brought to 0 or 1, whichever is nearer
                let (l, e) = eig_sym((m + t) * 0.5);
                (0..3).filter(|&k| l[k] >= 0.5).fold(DMat3::ZERO, |p, k| p + outer(e[k], e[k]))
            }
            Kind3::Projection => {
                // onto nothing, a line, a plane or everything
                let line = nearest_onto_line(m, 1.0);
                let plane = id - nearest_onto_line(id - m, 1.0);
                nearer(nearer(DMat3::ZERO, id), nearer(line, plane))
            }
            // A² = I exactly when (A + I)/2 is a projection
            Kind3::Involution => Kind3::Projection.nearest((m + id) * 0.5) * 2.0 - id,
            // (A − I)² = 0: the identity and a map onto a line whose square is 0
            Kind3::Shear => id + nearest_onto_line(m - id, 0.0),
        }
    }

    /// How far `m` is from the nearest map of this kind.
    pub fn off(self, m: DMat3) -> f64 {
        apart(m, self.nearest(m))
    }

    /// Is `m` of this kind, to [`TOL`]?
    pub fn is(self, m: DMat3) -> bool {
        let scale = size(m).max(1.0);
        self.off(m) <= TOL * scale
            && match self {
                // (a map that keeps angles moves space: not everything onto 0)
                Kind3::Angles => size(m) > TOL,
                // (the identity is no shear)
                Kind3::Shear => apart(m, DMat3::IDENTITY) > TOL * scale,
                _ => true,
            }
    }
}

/// The kinds `m` is of, as a mask over [`KINDS3`].
pub fn kinds3(m: DMat3) -> [bool; 16] {
    KINDS3.map(|k| k.is(m))
}

// ----- the facts of one map --------------------------------------------------------------

/// A real eigenvalue: how many times it is a root of the characteristic polynomial,
/// and the directions of its eigenvectors (an orthonormal set: one for a line of them,
/// two for a plane, three when every direction is one).
#[derive(Clone, Debug, PartialEq)]
pub struct Real3 {
    pub l: f64,
    pub times: usize,
    pub along: Vec<DVec3>,
}

/// A complex pair of eigenvalues `re ± i im` (`im` above 0), and two unit vectors at
/// right angles that span the plane the map keeps and turns within.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair3 {
    pub re: f64,
    pub im: f64,
    pub plane: [DVec3; 2],
}

/// The eigenvalues of a 3 × 3 matrix and what they keep: its real eigenvalues, the
/// largest first (one at least), and the complex pair if it has one.
#[derive(Clone, Debug, PartialEq)]
pub struct Eigen3 {
    pub real: Vec<Real3>,
    pub pair: Option<Pair3>,
}

/// The roots of λ³ − a λ² + b λ − c: three real ones (largest first), or one real one
/// and the real and imaginary parts of a complex pair.
fn cubic(a: f64, b: f64, c: f64) -> (Vec<f64>, Option<(f64, f64)>) {
    // λ = t + a/3 gives t³ + p t + q
    let p = b - a * a / 3.0;
    let q = -2.0 * a * a * a / 27.0 + a * b / 3.0 - c;
    let disc = q * q / 4.0 + p * p * p / 27.0;
    let poly = |l: f64| ((l - a) * l + b) * l - c;
    let slope = |l: f64| (3.0 * l - 2.0 * a) * l + b;
    // one real root at least: found, then made exact by Newton's steps
    let mut first = if disc > 0.0 {
        let s = disc.sqrt();
        (-q / 2.0 + s).cbrt() + (-q / 2.0 - s).cbrt() + a / 3.0
    } else {
        // (the largest of three)
        let r = (-p / 3.0).max(0.0).sqrt();
        let arg = if r > 0.0 { (3.0 * q / (2.0 * p * r)).max(-1.0).min(1.0) } else { 0.0 };
        2.0 * r * (arg.acos() / 3.0).cos() + a / 3.0
    };
    for _ in 0..40 {
        let d = slope(first);
        if d.abs() < 1e-300 {
            break;
        }
        let step = poly(first) / d;
        first -= step;
        if step.abs() <= 1e-16 * first.abs().max(1.0) {
            break;
        }
    }
    // the other two are the roots of λ² + (first − a) λ + (first² − a first + b)
    let (m, n) = (first - a, first * first - a * first + b);
    let inner = m * m / 4.0 - n;
    if inner >= 0.0 {
        let s = inner.sqrt();
        let mut all = vec![first, -m / 2.0 + s, -m / 2.0 - s];
        all.sort_by(|x, y| y.total_cmp(x));
        (all, None)
    } else {
        (vec![first], Some((-m / 2.0, (-inner).sqrt())))
    }
}

/// Everything about one map of space, worked out once.
#[derive(Clone, Debug)]
pub struct Facts3 {
    pub m: DMat3,
    pub det: f64,
    pub trace: f64,
    /// `m = u · diag(sigma) · vᵀ`: the singular values, largest first, the directions
    /// `v` (columns) at right angles that land at right angles, and the directions
    /// `u` (columns) they land along.
    pub sigma: [f64; 3],
    pub u: DMat3,
    pub v: DMat3,
    /// 1, or −1 if the map turns space inside out.
    pub flip: f64,
    /// How many dimensions space keeps.
    pub rank: usize,
    pub eigen: Eigen3,
    pub kinds: [bool; 16],
}

impl Facts3 {
    pub fn of(m: DMat3) -> Facts3 {
        let scale = size(m).max(1.0);
        let (u, sigma, v) = svd(m);
        let rank = if sigma[0] <= TOL { 0 } else { (0..3).filter(|&k| sigma[k] > TOL * scale).count() };
        let det = m.determinant();
        let trace = m.x_axis.x + m.y_axis.y + m.z_axis.z;
        // the sum of the three 2 × 2 determinants along the diagonal
        let minors = m.x_axis.x * m.y_axis.y - m.y_axis.x * m.x_axis.y + m.x_axis.x * m.z_axis.z - m.z_axis.x * m.x_axis.z + m.y_axis.y * m.z_axis.z
            - m.z_axis.y * m.y_axis.z;
        let (roots, pair) = cubic(trace, minors, det);
        // A pair whose imaginary part is within the tolerance of 0 is a real root, twice.
        let (roots, pair) = match pair {
            Some((re, im)) if im <= TOL * scale => (vec![roots[0], re, re], None),
            other => (roots, other),
        };
        // real roots within the tolerance of one another are one eigenvalue, that many times
        let mut real: Vec<Real3> = Vec::new();
        let mut sorted = roots.clone();
        sorted.sort_by(|x, y| y.total_cmp(x));
        for l in sorted {
            match real.last_mut() {
                Some(last) if (last.l - l).abs() <= 3.0 * TOL * scale => {
                    last.l = (last.l * last.times as f64 + l) / (last.times + 1) as f64;
                    last.times += 1;
                }
                _ => real.push(Real3 { l, times: 1, along: Vec::new() }),
            }
        }
        let id = DMat3::IDENTITY;
        for r in &mut real {
            // its eigenvectors: what m − λ I sends to 0 (to a looser tolerance where the
            // root is repeated: rounding moves a repeated root by its square root)
            let tol = if r.times > 1 { 30.0 * TOL * scale } else { TOL * scale };
            r.along = null_space(m - id * r.l, tol);
            if r.along.is_empty() {
                // (an eigenvalue has an eigenvector: the direction least stretched by m − λ I)
                let (_, _, v) = svd(m - id * r.l);
                r.along = vec![v.col(2)];
            }
            r.along.truncate(r.times);
            // (the same arrows whichever way they were found: see `forward`)
            match r.along.as_mut_slice() {
                [e] => *e = forward(*e),
                [a, b] => [*a, *b] = plane_frame(*a, *b),
                _ => {}
            }
        }
        let pair = pair.map(|(re, im)| {
            // the plane that m² − 2 re m + |λ|² I sends to 0
            let (_, _, v) = svd(m * m - m * (2.0 * re) + id * (re * re + im * im));
            Pair3 { re, im, plane: plane_frame(v.col(1), v.col(2)) }
        });
        Facts3 { m, det, trace, sigma, u, v, flip: if det < 0.0 { -1.0 } else { 1.0 }, rank, eigen: Eigen3 { real, pair }, kinds: kinds3(m) }
    }

    pub fn is(&self, kind: Kind3) -> bool {
        self.kinds[kind.index()]
    }

    pub fn inverse(&self) -> Option<DMat3> {
        (self.rank == 3).then(|| self.m.inverse())
    }

    /// σ₁ / σ₃: how much more the most stretched direction is stretched than the least.
    pub fn condition(&self) -> f64 {
        self.sigma[0] / self.sigma[2]
    }

    /// The map as a stretch followed by a map that keeps lengths: `m = q · s`, with
    /// `s` symmetric, stretching by `sigma` along the columns of `v` with no turning,
    /// and `q` a turn (when the map keeps space the right way out) or a turn and a
    /// mirror.
    pub fn polar(&self) -> (DMat3, DMat3) {
        let q = self.u * self.v.transpose();
        (q, self.v * DMat3::from_diagonal(DVec3::from_array(self.sigma)) * self.v.transpose())
    }

    /// The symmetric part, (A + Aᵀ)/2, and the skew-symmetric part, (A − Aᵀ)/2.
    pub fn sym_skew(&self) -> (DMat3, DMat3) {
        let t = self.m.transpose();
        ((self.m + t) * 0.5, (self.m - t) * 0.5)
    }

    /// The largest size of an eigenvalue.
    pub fn spectral_radius(&self) -> f64 {
        let real = self.eigen.real.iter().map(|r| r.l.abs()).fold(0.0, f64::max);
        self.eigen.pair.map_or(real, |p| real.max(p.re.hypot(p.im)))
    }
}

/// A turn as an axis (a unit vector) and an angle from 0 to π about it, anticlockwise
/// seen from the axis's tip. (For no turn at all the axis is the z axis.)
pub fn axis_angle(q: DMat3) -> (DVec3, f64) {
    let angle = ((q.x_axis.x + q.y_axis.y + q.z_axis.z - 1.0) * 0.5).max(-1.0).min(1.0).acos();
    // the skew part is sin(angle) times the axis; near half a turn it fades, and the
    // axis is the direction the turn leaves alone
    let skew = DVec3::new(q.y_axis.z - q.z_axis.y, q.z_axis.x - q.x_axis.z, q.x_axis.y - q.y_axis.x);
    if skew.length() > 1e-6 {
        (skew.normalize(), angle)
    } else if angle < 1.0 {
        (DVec3::Z, 0.0)
    } else {
        let (_, e) = eig_sym((q + q.transpose()) * 0.5);
        (e[0], std::f64::consts::PI)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The logarithm and the powers of a matrix: none of a matrix with an eigenvalue
    /// that is 0 or negative; otherwise the exponential of the logarithm is the
    /// matrix, the power 0 is the identity, the power 1 the matrix, powers multiply
    /// as they should (so the power ½ is a square root), and a turn turns the short
    /// way round.
    #[test]
    fn the_powers_of_a_matrix_lead_from_the_identity_to_it() {
        let mut rng = crate::math::rng::Rng::new(47);
        let mut normal = || rng.normal() as f64;
        let (mut had, mut none) = (0, 0);
        let mut samples: Vec<DMat3> =
            (0..500).map(|_| rows([[normal(), normal(), normal()], [normal(), normal(), normal()], [normal(), normal(), normal()]])).collect();
        // (well inside what has powers: the identity and something added; and the edges)
        samples.extend(
            (0..300).map(|_| DMat3::IDENTITY + rows([[normal(), normal(), normal()], [normal(), normal(), normal()], [normal(), normal(), normal()]]) * 0.35),
        );
        samples.extend([
            rows([[1.2, 0.4, 0.2], [0.3, 1.0, 0.2], [0.0, 0.3, 1.4]]),
            rows([[1.5, 1.0, 0.0], [0.0, 1.5, 1.0], [0.0, 0.0, 1.5]]),
            rows([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]]),
            turn(DVec3::new(1.0, 2.0, 0.5).normalize(), 2.9),
            DMat3::IDENTITY,
        ]);
        for m in samples {
            let facts = Facts3::of(m);
            let not_positive = facts.eigen.real.iter().any(|r| r.l <= 0.0);
            let Some(l) = log(m) else {
                assert!(facts.det <= 1e-6 || facts.eigen.real.iter().any(|r| r.l <= 1e-6), "{m}");
                none += 1;
                continue;
            };
            assert!(facts.det > 0.0 && !not_positive, "{m}");
            had += 1;
            let tol = 1e-7 * size(m).max(1.0) * (1.0 + size(m.inverse()));
            assert!(apart(exp(l), m) < tol, "{m}: {}", apart(exp(l), m));
            assert!(apart(power(m, 0.0).unwrap(), DMat3::IDENTITY) < tol && apart(power(m, 1.0).unwrap(), m) < tol, "{m}");
            let half = power(m, 0.5).unwrap();
            assert!(apart(half * half, m) < tol, "{m}");
            assert!(apart(power(m, 0.3).unwrap() * power(m, 0.45).unwrap(), power(m, 0.75).unwrap()) < tol, "{m}");
        }
        assert!(had > 250 && none > 150, "{had} {none}");
        let axis = DVec3::new(1.0, 2.0, 0.5).normalize();
        assert!(apart(power(turn(axis, 2.9), 0.5).unwrap(), turn(axis, 1.45)) < 1e-9);
        for m in [
            rows([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
            rows([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]]),
            DMat3::ZERO,
            DMat3::IDENTITY * -1.0,
        ] {
            assert!(log(m).is_none() && power(m, 0.5).is_none(), "{m}");
        }
    }

    /// What a flow does is what the real parts of the eigenvalues say; and a point on
    /// a path of a sink ends in 0, as one on a path of a source began there.
    #[test]
    fn a_flow_is_named_by_its_eigenvalues() {
        let mut rng = crate::math::rng::Rng::new(53);
        let mut seen = std::collections::HashSet::new();
        for round in 0..3000 {
            let mut m = rows([
                [rng.normal() as f64, rng.normal() as f64, rng.normal() as f64],
                [rng.normal() as f64, rng.normal() as f64, rng.normal() as f64],
                [rng.normal() as f64, rng.normal() as f64, rng.normal() as f64],
            ]);
            // (a third of them pushed to one side, where sinks and sources are common)
            m += DMat3::IDENTITY * [0.0, 2.0, -2.0][round % 3];
            let facts = Facts3::of(m);
            let mut parts: Vec<f64> = facts.eigen.real.iter().map(|r| r.l).collect();
            parts.extend(facts.eigen.pair.map(|p| p.re));
            if parts.iter().any(|re| re.abs() < 1e-3) || facts.eigen.pair.is_some_and(|p| p.im < 1e-3) {
                continue;
            }
            let (flow, winds) = Flow::of(m);
            seen.insert(format!("{flow:?} {winds}"));
            let want = if parts.iter().all(|re| *re < 0.0) {
                Flow::Sink
            } else if parts.iter().all(|re| *re > 0.0) {
                Flow::Source
            } else {
                Flow::Saddle
            };
            assert!(flow == want && winds == facts.eigen.pair.is_some(), "{m}");
            let rate = parts.iter().fold(f64::MAX, |least, re| least.min(re.abs()));
            let (x, long) = (DVec3::new(0.7, -0.4, 0.5), 30.0 / rate.max(1e-3));
            match flow {
                Flow::Sink => assert!((exp(m * long) * x).length() < 1e-6, "{m}"),
                Flow::Source => assert!((exp(m * -long) * x).length() < 1e-6, "{m}"),
                _ => {}
            }
        }
        assert_eq!(seen.len(), 6, "{seen:?}");
        assert_eq!(Flow::of(rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])), (Flow::Resting, true));
        assert_eq!(Flow::of(rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -0.5]])), (Flow::Circling, true));
        assert_eq!(Flow::of(DMat3::ZERO), (Flow::Resting, false));
    }
    use crate::math::rng::Rng;

    fn random(rng: &mut Rng, spread: f64) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * spread))
    }

    fn unit(rng: &mut Rng) -> DVec3 {
        DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64).normalize()
    }

    /// How far `m` is from satisfying the equation that defines the kind (0 for a map
    /// of the kind), worked out from the matrix with no help from `nearest`.
    fn defect(kind: Kind3, m: DMat3) -> f64 {
        let id = DMat3::IDENTITY;
        let t = m.transpose();
        let det = m.determinant();
        let c = m.to_cols_array_2d();
        // (c[j][i] is the entry in row i, column j)
        let below = c[0][1].abs() + c[0][2].abs() + c[1][2].abs();
        let above = c[1][0].abs() + c[2][0].abs() + c[2][1].abs();
        match kind {
            Kind3::Identity => size(m - id),
            Kind3::Scaling => below + above + (c[0][0] - c[1][1]).abs() + (c[1][1] - c[2][2]).abs(),
            Kind3::Lengths => size(t * m - id),
            Kind3::Rotation => size(t * m - id) + (det - 1.0).abs(),
            Kind3::Reflection => size(t * m - id) + size(m - t) + (c[0][0] + c[1][1] + c[2][2] - 1.0).abs(),
            Kind3::Angles => {
                let g = t * m;
                size(g - id * ((g.x_axis.x + g.y_axis.y + g.z_axis.z) / 3.0))
            }
            Kind3::Volumes => (det.abs() - 1.0).abs(),
            Kind3::Symmetric => size(m - t),
            Kind3::Skew => size(m + t),
            Kind3::Diagonal => below + above,
            Kind3::Triangular => below.min(above),
            Kind3::Singular => det.abs(),
            Kind3::Projection => size(m * m - m),
            Kind3::OrthProjection => size(m * m - m) + size(m - t),
            Kind3::Involution => size(m * m - id),
            Kind3::Shear => size((m - id) * (m - id)),
        }
    }

    #[test]
    fn the_singular_values_and_the_parts_are_what_they_say() {
        let mut rng = Rng::new(51);
        for i in 0..300 {
            let m = match i % 5 {
                0 => Kind3::Singular.nearest(random(&mut rng, 1.2)),
                1 => Kind3::Rotation.nearest(random(&mut rng, 1.2)),
                _ => random(&mut rng, 1.2),
            };
            let f = Facts3::of(m);
            let id = DMat3::IDENTITY;
            assert!(f.sigma[0] >= f.sigma[1] && f.sigma[1] >= f.sigma[2] && f.sigma[2] >= 0.0);
            assert!(apart(f.u.transpose() * f.u, id) < 1e-9 && apart(f.v.transpose() * f.v, id) < 1e-9);
            assert!(apart(f.u * DMat3::from_diagonal(DVec3::from_array(f.sigma)) * f.v.transpose(), m) < 1e-9, "{m}");
            assert!((f.sigma[0] * f.sigma[1] * f.sigma[2] - f.det.abs()).abs() < 1e-9);
            // no unit vector is stretched more than σ₁ or less than σ₃
            for _ in 0..50 {
                let l = (m * unit(&mut rng)).length();
                assert!(l <= f.sigma[0] + 1e-9 && l >= f.sigma[2] - 1e-9);
            }
            let (q, s) = f.polar();
            assert!(apart(q * s, m) < 1e-9 && apart(q.transpose() * q, id) < 1e-9 && apart(s, s.transpose()) < 1e-9);
            let (sym, skew) = f.sym_skew();
            assert!(apart(sym + skew, m) < 1e-12 && apart(sym, sym.transpose()) < 1e-12 && apart(skew, -skew.transpose()) < 1e-12);
            if f.rank == 3 {
                assert!(apart(f.inverse().unwrap() * m, id) < 1e-6 * f.condition().max(1.0));
            } else {
                assert!(f.inverse().is_none());
            }
        }
        // one arrow for a line and one frame for a plane, however they are come by
        for _ in 0..200 {
            let (a, b) = (unit(&mut rng), unit(&mut rng));
            assert!(forward(a) == forward(-a) && (forward(a) == a || forward(a) == -a));
            let frame = plane_frame(a, b);
            let normal = a.cross(b).normalize();
            assert!(frame[0].dot(frame[1]).abs() < 1e-12 && frame[0].dot(normal).abs() < 1e-12 && frame[1].dot(normal).abs() < 1e-12);
            assert!((frame[0].length() - 1.0).abs() < 1e-12 && (frame[1].length() - 1.0).abs() < 1e-12);
            // any other two arrows of the same plane give the same frame
            let other = plane_frame(a * 0.3 - b * 1.1, b * 2.0 + a * 0.7);
            assert!((other[0] - frame[0]).length() < 1e-9 && (other[1] - frame[1]).length() < 1e-9);
        }
        assert_eq!(Facts3::of(DMat3::ZERO).rank, 0);
        assert_eq!(Facts3::of(outer(DVec3::X, DVec3::Y)).rank, 1);
        assert_eq!(Facts3::of(DMat3::from_diagonal(DVec3::new(2.0, 1.0, 0.0))).rank, 2);
    }

    #[test]
    fn the_eigenvalues_and_what_they_keep_are_what_they_say() {
        let mut rng = Rng::new(52);
        let (mut three, mut pairs) = (0, 0);
        for _ in 0..400 {
            let m = random(&mut rng, 1.2);
            let f = Facts3::of(m);
            let scale = size(m).max(1.0);
            let mut count = 0;
            let (mut sum, mut product) = (0.0, 1.0);
            for r in &f.eigen.real {
                count += r.times;
                sum += r.l * r.times as f64;
                product *= r.l.powi(r.times as i32);
                assert!(!r.along.is_empty() && r.along.len() <= r.times);
                for e in &r.along {
                    assert!((e.length() - 1.0).abs() < 1e-9 && (m * *e - *e * r.l).length() < 1e-6 * scale, "{m}: {} along {e}", r.l);
                }
            }
            if let Some(p) = f.eigen.pair {
                pairs += 1;
                count += 2;
                sum += 2.0 * p.re;
                product *= p.re * p.re + p.im * p.im;
                assert!(p.im > 0.0 && p.plane[0].dot(p.plane[1]).abs() < 1e-9);
                // the plane is kept: what is in it lands in it
                let normal = p.plane[0].cross(p.plane[1]);
                for e in p.plane {
                    assert!((m * e).dot(normal).abs() < 1e-6 * scale, "{m}");
                }
                // and within it nothing stays on its own line
                let turned = |a: f64| {
                    let e = p.plane[0] * a.cos() + p.plane[1] * a.sin();
                    e.cross(m * e).dot(normal)
                };
                let turns: Vec<f64> = (0..36).map(|k| turned(k as f64 * 0.1745)).collect();
                assert!(turns.iter().all(|t| *t > 0.0) || turns.iter().all(|t| *t < 0.0), "{m}");
            } else {
                three += 1;
            }
            assert_eq!(count, 3, "{m}");
            assert!((sum - f.trace).abs() < 1e-8 * scale && (product - f.det).abs() < 1e-7 * scale.powi(3), "{m}");
            assert!(f.spectral_radius() <= f.sigma[0] + 1e-9);
        }
        assert!(three > 50 && pairs > 50, "{three} with three real, {pairs} with a pair");
        // repeated eigenvalues: every direction, a plane and a line, one line only
        let all = Facts3::of(DMat3::IDENTITY * 2.0).eigen;
        assert!(all.real.len() == 1 && all.real[0].times == 3 && all.real[0].along.len() == 3 && all.pair.is_none());
        let plane = Facts3::of(DMat3::from_diagonal(DVec3::new(2.0, 2.0, 5.0))).eigen;
        assert!(plane.real.len() == 2 && plane.real[0].l == 5.0 && plane.real[1].times == 2 && plane.real[1].along.len() == 2);
        let shear = Facts3::of(rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])).eigen;
        assert!(shear.real.len() == 1 && shear.real[0].times == 3 && shear.real[0].along.len() == 2, "{shear:?}");
        let block = Facts3::of(rows([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])).eigen;
        assert!(block.real.len() == 1 && block.real[0].times == 3 && block.real[0].along.len() == 1, "{block:?}");
        // a turn about the z axis: the axis stays, the floor is turned within itself
        let turned = Facts3::of(turn(DVec3::Z, 0.7)).eigen;
        let p = turned.pair.unwrap();
        assert!(turned.real.len() == 1 && (turned.real[0].l - 1.0).abs() < 1e-9 && turned.real[0].along[0].cross(DVec3::Z).length() < 1e-9);
        assert!((p.re - 0.7f64.cos()).abs() < 1e-9 && (p.im - 0.7f64.sin()).abs() < 1e-9 && p.plane[0].z.abs() < 1e-9 && p.plane[1].z.abs() < 1e-9);
    }

    /// The nearest map of each kind is of the kind, a second time it stays where it
    /// is, and nothing of the kind that the test can find is nearer.
    #[test]
    fn the_nearest_of_each_kind_is_of_the_kind_and_the_nearest() {
        let mut rng = Rng::new(53);
        for kind in KINDS3 {
            // (the kinds found by a search over the sphere are slower: fewer trials)
            let searched = matches!(kind, Kind3::Projection | Kind3::Involution | Kind3::Shear);
            for trial in 0..(if searched { 12 } else { 40 }) {
                let m = random(&mut rng, if trial % 2 == 0 { 0.5 } else { 1.2 });
                let near = kind.nearest(m);
                let off = kind.off(m);
                let scale = size(near).max(1.0);
                assert!(defect(kind, near) < 1e-6 * scale * scale, "{kind:?}: {near} is not one (off by {})", defect(kind, near));
                assert!(apart(kind.nearest(near), near) < 1e-5 * scale, "{kind:?}: {near} moves to {}", kind.nearest(near));
                for other in 0..(if searched { 60 } else { 200 }) {
                    let seed = if other % 4 == 0 { random(&mut rng, 1.2) } else { near + random(&mut rng, 0.02 + 0.2 * (other % 5) as f64) };
                    let b = kind.nearest(seed);
                    // (a searched kind's nearest is the nearest found: allow it a hair)
                    let slack = if searched { 1e-4 * (1.0 + off) } else { 1e-7 };
                    assert!(apart(m, b) >= off - slack, "{kind:?}: {b} is {} from {m}, nearer than {near} at {off}", apart(m, b));
                }
            }
        }
    }

    /// Matrices everyone knows, and the kinds they are of: exactly these and no others.
    #[test]
    fn well_known_matrices_are_of_the_kinds_they_should_be() {
        use Kind3::*;
        let d = |a: f64, b: f64, c: f64| DMat3::from_diagonal(DVec3::new(a, b, c));
        let cases: Vec<(&str, DMat3, Vec<Kind3>)> = vec![
            (
                "the identity",
                DMat3::IDENTITY,
                vec![Lengths, Angles, Volumes, Identity, Scaling, Rotation, Projection, OrthProjection, Symmetric, Diagonal, Triangular, Involution],
            ),
            ("twice everything", d(2.0, 2.0, 2.0), vec![Angles, Scaling, Symmetric, Diagonal, Triangular]),
            ("a turn about (1, 1, 1)", turn(DVec3::ONE.normalize(), 1.1), vec![Lengths, Angles, Volumes, Rotation]),
            ("a quarter turn about z", turn(DVec3::Z, std::f64::consts::FRAC_PI_2), vec![Lengths, Angles, Volumes, Rotation]),
            ("half a turn about z", d(-1.0, -1.0, 1.0), vec![Lengths, Angles, Volumes, Rotation, Symmetric, Diagonal, Triangular, Involution]),
            ("the mirror in the floor", d(1.0, 1.0, -1.0), vec![Lengths, Angles, Volumes, Reflection, Symmetric, Diagonal, Triangular, Involution]),
            ("every point to its opposite", d(-1.0, -1.0, -1.0), vec![Lengths, Angles, Volumes, Scaling, Symmetric, Diagonal, Triangular, Involution]),
            ("a shear", rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), vec![Volumes, Shear, Triangular]),
            ("a drop onto the floor", d(1.0, 1.0, 0.0), vec![Projection, OrthProjection, Symmetric, Diagonal, Triangular, Singular]),
            ("a drop onto the x axis", d(1.0, 0.0, 0.0), vec![Projection, OrthProjection, Symmetric, Diagonal, Triangular, Singular]),
            ("a slanted drop onto the floor", rows([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), vec![Projection, Triangular, Singular]),
            ("a stretch along the axes", d(2.0, 1.0, 0.5), vec![Volumes, Symmetric, Diagonal, Triangular]),
            ("a quarter turn of the floor, the height lost", rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), vec![Skew, Singular]),
            ("the zero matrix", DMat3::ZERO, vec![Scaling, Projection, OrthProjection, Symmetric, Skew, Diagonal, Triangular, Singular]),
        ];
        for (name, m, mut want) in cases {
            let got: Vec<Kind3> = KINDS3.into_iter().filter(|k| k.is(m)).collect();
            want.sort_by_key(|k| k.index());
            assert_eq!(got, want, "{name}");
            assert_eq!(Facts3::of(m).kinds, kinds3(m));
        }
    }

    /// How long the facts of a matrix take to work out (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn timings() {
        let mut rng = Rng::new(55);
        let matrices: Vec<DMat3> = (0..2000).map(|_| random(&mut rng, 1.2)).collect();
        let start = std::time::Instant::now();
        let mut sum = 0.0;
        for m in &matrices {
            sum += Facts3::of(*m).sigma[0];
        }
        eprintln!("facts: {:.1} microseconds each (checksum {sum:.3})", start.elapsed().as_secs_f64() * 1e6 / matrices.len() as f64);
        for kind in KINDS3 {
            let start = std::time::Instant::now();
            for m in &matrices {
                sum += kind.off(*m);
            }
            eprintln!("{kind:?}: {:.1} microseconds", start.elapsed().as_secs_f64() * 1e6 / matrices.len() as f64);
        }
        eprintln!("(checksum {sum:.3})");
    }

    /// The exponential: of the cross product with an arrow it is the turn about that
    /// arrow by its length; its determinant is e to the trace; and it undoes that of
    /// minus the matrix.
    #[test]
    fn the_exponential_is_what_it_should_be() {
        let mut rng = Rng::new(56);
        for _ in 0..100 {
            let (axis, angle) = (unit(&mut rng), rng.f32() as f64 * 3.0);
            let w = axis * angle;
            let cross = rows([[0.0, -w.z, w.y], [w.z, 0.0, -w.x], [-w.y, w.x, 0.0]]);
            assert!(apart(exp(cross), turn(axis, angle)) < 1e-9);
            let m = random(&mut rng, 1.0);
            let e = exp(m);
            assert!((e.determinant() - (m.x_axis.x + m.y_axis.y + m.z_axis.z).exp()).abs() < 1e-8 * (1.0 + e.determinant().abs()), "{m}");
            assert!(apart(e * exp(m * -1.0), DMat3::IDENTITY) < 1e-7 * (1.0 + size(e)));
        }
        assert!(apart(exp(DMat3::ZERO), DMat3::IDENTITY) < 1e-15);
    }

    #[test]
    fn a_turn_gives_back_its_axis_and_its_angle() {
        let mut rng = Rng::new(54);
        for _ in 0..200 {
            let (axis, angle) = (unit(&mut rng), rng.f32() as f64 * 3.1);
            let (a, t) = axis_angle(turn(axis, angle));
            assert!((t - angle).abs() < 1e-7 && (a - axis).length() < 1e-5 / angle.sin().abs().max(1e-3), "{axis} {angle}: {a} {t}");
        }
        assert_eq!(axis_angle(DMat3::IDENTITY), (DVec3::Z, 0.0));
        let (a, t) = axis_angle(turn(DVec3::X, std::f64::consts::PI));
        assert!((t - std::f64::consts::PI).abs() < 1e-9 && a.cross(DVec3::X).length() < 1e-6);
        // three numbers of product 1 nearest to three given: of product 1, and no nearer triple to be found
        for _ in 0..100 {
            let s = [rng.f32() as f64 * 2.5, rng.f32() as f64 * 2.5, rng.f32() as f64 * 2.5];
            let near = onto_unit_volume(s);
            let far = |p: [f64; 3]| (0..3).map(|k| (p[k] - s[k]).powi(2)).sum::<f64>();
            assert!((near[0] * near[1] * near[2] - 1.0).abs() < 1e-9 && near.iter().all(|x| *x > 0.0));
            for _ in 0..300 {
                let (a, b) = (near[0] * (0.3 * rng.normal() as f64).exp(), near[1] * (0.3 * rng.normal() as f64).exp());
                assert!(far([a, b, 1.0 / (a * b)]) >= far(near) - 1e-9, "{s:?}: {near:?}");
            }
        }
    }
}
