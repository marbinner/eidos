//! The map taken apart into simpler maps, and put together again one at a time: the
//! routes the picture can take from the plane as it was to the plane after the map.
//!
//! A route is a factorisation, `A = F₀ F₁ ⋯`: the animation applies the last factor
//! first, then the one before it, and so on, each growing out of the identity in the
//! way that suits it (a turn turns; a triangle or a stretch goes straight; any other map
//! that keeps the plane's side up has its stretch grow while its turn turns, and is
//! never flat on the way). The factors come from `crate::math::factor` (the triangles,
//! and columns times rows) and from `Facts2` (the turns and stretches, the eigenvectors).
//!
//! Not every matrix has every factorisation: where it has not, [`steps`] says why, the
//! picture goes straight there, and [`remedy`] names a matrix close by that has one.

use super::*;
use crate::math::factor::{self, No, Sq};
use crate::math::maps::Parts2;

/// How the picture gets from the plane as it was to the plane after the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Every point straight to where it lands.
    Straight,
    /// Every point along a path of a flow: the picture part of the way is a power of
    /// the map.
    Powers,
    /// A stretch with no turning, then a turn (or a mirror): the polar factors.
    StretchTurn,
    /// The same the other way round: the turn first.
    TurnStretch,
    /// A turn, a stretch along the axes, a turn: the singular value decomposition.
    TurnStretchTurn,
    Lu,
    Ldu,
    Qr,
    Cholesky,
    Ldlt,
    Eigen,
    Schur,
    Cr,
}

/// The routes, in the groups the list shows them in.
pub const GROUPS: &[(&str, &[Route])] = &[
    ("in one go", &[Route::Straight, Route::Powers]),
    ("turns and stretches", &[Route::StretchTurn, Route::TurnStretch, Route::TurnStretchTurn]),
    ("triangles", &[Route::Lu, Route::Ldu, Route::Qr, Route::Cholesky, Route::Ldlt]),
    ("eigenvectors", &[Route::Eigen, Route::Schur]),
    ("columns and rows", &[Route::Cr]),
];

/// Every route, in the order of the list.
pub fn routes() -> impl Iterator<Item = Route> {
    GROUPS.iter().flat_map(|g| g.1.iter().copied())
}

impl Route {
    /// What the list calls it.
    pub fn name(self) -> &'static str {
        match self {
            Route::Straight => "straight there",
            Route::Powers => "through its powers, $A^t$",
            Route::StretchTurn => "polar: stretch, then turn",
            Route::TurnStretch => "polar: turn, then stretch",
            Route::TurnStretchTurn => "singular values: turn, stretch, turn",
            Route::Lu => "$LU$: elimination",
            Route::Ldu => "$LDU$: shear, scale, shear",
            Route::Qr => "$QR$: a triangle, then a turn",
            Route::Cholesky => r"Cholesky: $LL^\top$",
            Route::Ldlt => r"$LDL^\top$",
            Route::Eigen => r"eigenvectors: $X \Lambda X^{-1}$",
            Route::Schur => r"Schur: $QTQ^\top$",
            Route::Cr => "$CR$: columns times rows",
        }
    }

    /// The factorisation as a formula (nothing for the straight route).
    pub fn formula(self) -> &'static str {
        match self {
            Route::Straight => "",
            Route::Powers => r"A^t = e^{tL} \quad \text{with} \quad e^L = A",
            Route::StretchTurn => "A = QS",
            Route::TurnStretch => r"A = \hat{S} Q",
            Route::TurnStretchTurn => r"A = U \Sigma V^\top",
            Route::Lu => "A = LU",
            Route::Ldu => "A = LDU",
            Route::Qr => "A = QR",
            Route::Cholesky => r"A = LL^\top",
            Route::Ldlt => r"A = LDL^\top",
            Route::Eigen => r"A = X \Lambda X^{-1}",
            Route::Schur => r"A = QTQ^\top",
            Route::Cr => "A = CR",
        }
    }

    /// What it shows and which matrices have it: for whoever hovers over the list or
    /// reads the foot of the panel.
    pub fn note(self) -> &'static str {
        match self {
            Route::Straight => "Every point goes straight to where it lands.",
            Route::Powers => r"The map done a little at a time: the picture part of the way there is a power $A^t$ of the map, $t$ going from 0 to 1, so that the picture half way, done twice, is the map. Every point slides along a curve of its own (dashed, for the arrows' tips): a path of the flow that gives each point $x$ the velocity $Lx$, where $e^L = A$. For a map whose eigenvalues are positive or a complex pair; a map that squashes the plane, or has a negative eigenvalue, has no such powers.",
            Route::StretchTurn => r"Any map is a stretch along two lines at right angles, with no turning, followed by a turn (or by a mirror, if the map turns the plane over): $A = QS$, with $S$ symmetric.",
            Route::TurnStretch => r"The same two the other way round: the turn (or mirror) first, then a stretch along two lines at right angles, which are now the lines the first stretch's lines were turned to: $A = \hat{S} Q$ with $\hat{S} = Q S Q^\top$.",
            Route::TurnStretchTurn => r"Any map is a turn, then a stretch along the two axes, then another turn: $A = U \Sigma V^\top$, the singular value decomposition.",
            Route::Lu => r"Elimination written as a product: $U$ is what elimination leaves, upper triangular, and $L$ holds the multipliers it used, lower triangular with ones on its diagonal. Every matrix has one, once its rows are exchanged where a pivot is 0: then $A = P^\top LU$.",
            Route::Ldu => "The same with the pivots taken out into a diagonal matrix, which leaves three plain moves: a shear along $x$, a scaling along the two axes, a shear along $y$. For every matrix with no pivot 0.",
            Route::Qr => r"$R$ is upper triangular (it keeps the $x$ axis on itself) and $Q$ keeps lengths: a turn, or a mirror if the map turns the plane over. It is what making the columns perpendicular one after the other gives (Gram and Schmidt's way). Every matrix has one.",
            Route::Cholesky => r"For a symmetric matrix that is positive definite (a stretch along two lines at right angles, by positive factors), and for no other: $L$ is lower triangular, and the second factor is its transpose.",
            Route::Ldlt => r"For a symmetric matrix whose first pivot is not 0: the shear, the scaling and the shear of $LDU$, the second shear being the transpose of the first.",
            Route::Eigen => r"$X$ has the eigenvectors as its columns and $\Lambda$ the eigenvalues on its diagonal. Read from the right: the eigenvector lines are taken to the axes, the axes are scaled, and the lines are put back. It needs two eigenvector lines; for a complex pair of eigenvalues the middle factor is a turn with a scaling instead.",
            Route::Schur => r"$Q$ is a turn that carries the $x$ axis to an eigenvector line, and $T$ is upper triangular with the eigenvalues on its diagonal. Every matrix with real eigenvalues has one, also a matrix with only one eigenvector line.",
            Route::Cr => r"$C$ keeps the columns of $A$ that are not combinations of the columns before them, and $R$ says how every column of $A$ is made from those. For a map that squashes the plane onto a line: first every point goes to its coordinate on the $x$ axis, then that axis is laid along the line. A map of full rank has $C = A$ and $R = I$.",
        }
    }
}

/// Why a map has no powers between the identity and itself.
pub const NO_POWERS: &str = "This map has no powers $A^t$ between $A^0 = I$ and $A^1 = A$: it squashes the plane, or has a negative eigenvalue (as every map that turns the plane over has).";

/// Why a map with powers is not shown going through them.
pub const WILD_POWERS: &str = "This map's powers $A^t$ swing far out on their way from $I$ to $A$ (its eigenvalues are close to one negative number, twice): the picture would be flung about.";

/// How far out the powers of `m` swing on their way from the identity to it: the
/// largest of them, as a multiple of the larger of the two ends. Nothing, for a map
/// with no powers.
pub fn swing(m: DMat2) -> Option<f64> {
    let most = (1..12).map(|k| maps::power(m, k as f64 / 12.0).map(maps::size)).try_fold(0.0f64, |most, s| s.map(|s| most.max(s)))?;
    let ends = maps::size(DMat2::IDENTITY).max(maps::size(m));
    most.is_finite().then_some(most / ends)
}

/// The most the powers may swing out for the picture to go through them.
const SWING_MOST: f64 = 2.5;

/// One factor of a route.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The letter the formula calls it by, in TeX.
    pub name: &'static str,
    pub m: DMat2,
    /// What it is, in a few words.
    pub what: &'static str,
    /// The matrix as it is written (the factors of columns times rows have fewer
    /// columns, or rows, than they have as maps of the plane).
    pub tex: String,
    /// It is the identity: nothing happens, and the animation passes it over.
    pub idle: bool,
}

fn rows_of(m: DMat2) -> Sq<2> {
    [[m.x_axis.x, m.y_axis.x], [m.x_axis.y, m.y_axis.y]]
}

fn of_rows(m: &Sq<2>) -> DMat2 {
    maps::rows(m[0][0], m[0][1], m[1][0], m[1][1])
}

fn step(name: &'static str, m: DMat2, what: &'static str) -> Step {
    Step { name, m, what, tex: bmatrix(&rows_of(m), 2), idle: m == DMat2::IDENTITY }
}

/// What a factor that keeps lengths is: a turn, or a mirror.
fn turn_or_mirror(m: DMat2) -> &'static str {
    if m.determinant() >= 0.0 {
        "a turn"
    } else {
        "a mirror"
    }
}

/// A factor from the library as a step, with what it is in the plane.
fn of_factor(f: &factor::Factor<2>) -> Step {
    let m = of_rows(&f.m);
    let what = match f.what {
        factor::What::Exchange => "the two coordinates exchanged: a mirror in the line $y = x$",
        factor::What::UnitLower => "a shear along $y$",
        factor::What::UnitUpper => "a shear along $x$",
        factor::What::Lower => "lower triangular: the $y$ axis stays on itself",
        factor::What::Upper => "upper triangular: the $x$ axis stays on itself",
        factor::What::Diagonal => "a scaling along the two axes",
        factor::What::Orthogonal => turn_or_mirror(m),
        factor::What::Rows => "onto the $x$ axis: every point to its coordinate",
        factor::What::Columns => "the $x$ axis laid along the line the map reaches",
    };
    step(f.name, m, what)
}

/// Why there is no such factorisation, in words.
fn why_not(no: No) -> String {
    match no {
        No::NotSymmetric => "$A$ is not symmetric, and this factorisation is of symmetric matrices only.",
        No::NotPositive => "$A$ is symmetric but not positive definite: one of its pivots is not positive.",
        No::ZeroPivot => "A pivot is 0, and the factorisation would have to divide by it.",
        No::Zero => "This is the zero map: it has no columns to keep.",
    }
    .to_string()
}

/// More of what a factor is, with its numbers: by how much a turn turns, in which line
/// a mirror mirrors, by how much a scaling scales. Nothing for a factor with nothing
/// of the sort to say.
pub fn detail(m: DMat2) -> String {
    let p = Parts2::of(m);
    if m == DMat2::IDENTITY {
        "the identity: nothing happens".to_string()
    } else if Kind2::Rotation.is(m) {
        let degrees = short_way(p.theta()).to_degrees();
        format!("by {}° {}", num(degrees.abs(), 1), if degrees < 0.0 { "clockwise" } else { "anticlockwise" })
    } else if Kind2::Reflection.is(m) {
        format!("in the line at {}°", num((0.5 * p.phi()).to_degrees().rem_euclid(180.0), 1))
    } else if m.x_axis.y == 0.0 && m.y_axis.x == 0.0 {
        format!("by ${}$ along $x$ and ${}$ along $y$", num(m.x_axis.x, 2), num(m.y_axis.y, 2))
    } else {
        String::new()
    }
}

/// The eigenvector matrix nearest the identity among those that do: the columns in
/// either order, each either way round, and the plane's side kept up. Returns it with
/// the order its columns were taken in.
fn nearest_frame(v: [DVec2; 2]) -> (DMat2, [usize; 2]) {
    let mut best = (DMat2::from_cols(v[0], v[1]), [0, 1], f64::MIN);
    for order in [[0, 1], [1, 0]] {
        for (s0, s1) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let x = DMat2::from_cols(v[order[0]] * s0, v[order[1]] * s1);
            let trace = x.x_axis.x + x.y_axis.y;
            if x.determinant() > 0.0 && trace > best.2 {
                best = (x, order, trace);
            }
        }
    }
    (best.0, best.1)
}

/// For a map with the complex pair `re ± i im`: a frame in which it is a turn with a
/// scaling. Its two columns are at right angles, it keeps areas and the plane's side
/// up, and of the frames that do it is the one nearest the identity.
pub fn turning_frame(m: DMat2, re: f64, im: f64) -> DMat2 {
    // the real and the imaginary part of an eigenvector: any a, and the b that goes with it
    let a0 = DVec2::X;
    let b0 = (a0 * re - m * a0) / im;
    // the eigenvector times a complex number of size 1 is as good: the one that sets
    // the two parts at right angles
    let phase = 0.5 * (-2.0 * a0.dot(b0)).atan2(a0.length_squared() - b0.length_squared());
    let (s, c) = phase.sin_cos();
    let (a, b) = (a0 * c - b0 * s, a0 * s + b0 * c);
    let scale = a.perp_dot(b).abs().sqrt().max(1e-150);
    let (a, b) = (a / scale, b / scale);
    // (four quarter turns of the phase, and the two parts in either order)
    let frames = [(a, b), (-b, a), (-a, -b), (b, -a), (b, a), (a, -b), (-b, -a), (-a, b)];
    frames
        .into_iter()
        .map(|(p, q)| DMat2::from_cols(p, q))
        .filter(|x| x.determinant() > 0.0)
        .max_by(|x, y| (x.x_axis.x + x.y_axis.y).total_cmp(&(y.x_axis.x + y.y_axis.y)))
        .unwrap_or(DMat2::IDENTITY)
}

/// The factors of a route for the map `m`, in the order they are written (the last is
/// applied first); or why this map has no such factorisation.
pub fn steps(route: Route, m: DMat2) -> Result<Vec<Step>, String> {
    let f = Facts2::of(m);
    let sq = rows_of(m);
    let from = |factors: Vec<factor::Factor<2>>| factors.iter().map(of_factor).collect::<Vec<Step>>();
    Ok(match route {
        Route::Straight => vec![step("A", m, "the map itself")],
        Route::Powers => {
            match swing(m) {
                None => return Err(NO_POWERS.to_string()),
                Some(far) if far > SWING_MOST => return Err(WILD_POWERS.to_string()),
                Some(_) => {}
            }
            vec![step("A", m, "the map itself, a little at a time: its powers $A^t$")]
        }
        Route::StretchTurn | Route::TurnStretch => {
            let (q, s) = f.polar();
            if route == Route::StretchTurn {
                vec![step("Q", q, turn_or_mirror(q)), step("S", s, "a stretch along two lines at right angles, with no turning")]
            } else {
                vec![step(r"\hat{S}", q * s * q.transpose(), "a stretch along two lines at right angles, with no turning"), step("Q", q, turn_or_mirror(q))]
            }
        }
        Route::TurnStretchTurn => {
            // The singular vectors are settled only up to turning both half round: taken
            // so that the first turn is the short way.
            let beta = (f.beta + std::f64::consts::FRAC_PI_2).rem_euclid(std::f64::consts::PI) - std::f64::consts::FRAC_PI_2;
            let alpha = short_way(f.alpha + (beta - f.beta));
            let stretch = DMat2::from_diagonal(DVec2::new(f.sigma[0], f.flip * f.sigma[1]));
            let what = if f.flip < 0.0 { "a stretch along the two axes, the second reversed" } else { "a stretch along the two axes" };
            vec![step("U", maps::turn(alpha), "a turn"), step(r"\Sigma", stretch, what), step(r"V^\top", maps::turn(-beta), "a turn")]
        }
        Route::Lu => from(factor::lu(&sq)),
        Route::Ldu => from(factor::ldu(&sq).map_err(why_not)?),
        Route::Qr => from(factor::qr(&sq)),
        Route::Cholesky => from(factor::cholesky(&sq).map_err(why_not)?),
        Route::Ldlt => from(factor::ldlt(&sq).map_err(why_not)?),
        Route::Eigen => match f.eigen {
            Eigen2::Two { l, v } => {
                let (x, order) = nearest_frame(v);
                let scaling = DMat2::from_diagonal(DVec2::new(l[order[0]], l[order[1]]));
                if Kind2::Rotation.is(x) {
                    // (a symmetric map: its eigenvector lines are at right angles, and the frame is a turn)
                    vec![step("Q", x, "a turn: the axes go to the eigenvector lines"), step(r"\Lambda", scaling, "a scaling along the two axes, by the eigenvalues"), step(r"Q^\top", x.transpose(), "the turn back: the eigenvector lines go to the axes")]
                } else {
                    vec![step("X", x, "the axes go to the eigenvector lines"), step(r"\Lambda", scaling, "a scaling along the two axes, by the eigenvalues"), step("X^{-1}", x.inverse(), "the eigenvector lines go to the axes")]
                }
            }
            Eigen2::Every { .. } => vec![step("X", DMat2::IDENTITY, "nothing: every line is an eigenvector line"), step(r"\Lambda", m, "a scaling along the two axes, by the eigenvalue"), step("X^{-1}", DMat2::IDENTITY, "nothing")],
            Eigen2::One { .. } => return Err("$A$ has only one eigenvector line, and cannot be made diagonal. (Its Schur form still exists.)".to_string()),
            Eigen2::Pair { re, im } => {
                let x = turning_frame(m, re, im);
                let turning = x.inverse() * m * x;
                vec![step("X", x, "a frame in which the map is a turn with a scaling"), step("B", turning, "a turn with a scaling"), step("X^{-1}", x.inverse(), "that frame is taken to the axes")]
            }
        },
        Route::Schur => {
            if matches!(f.eigen, Eigen2::Pair { .. }) {
                return Err("$A$ has a complex pair of eigenvalues: no turn makes it triangular.".to_string());
            }
            // (the eigenvector line that is the smaller turn away from the x axis)
            let v = maps::real_eigenvector(m);
            let v = if v.x < 0.0 { -v } else { v };
            let q = DMat2::from_cols(v, DVec2::new(-v.y, v.x));
            // (its first column is the eigenvalue and nothing under it, but for rounding)
            let mut t = q.transpose() * m * q;
            t.x_axis.y = 0.0;
            vec![step("Q", q, "a turn: the $x$ axis goes to an eigenvector line"), step("T", t, "upper triangular, the eigenvalues on its diagonal"), step(r"Q^\top", q.transpose(), "the turn back: that line goes to the $x$ axis")]
        }
        Route::Cr => match f.rank {
            0 => return Err(why_not(No::Zero)),
            2 => vec![step("C", m, "the map itself: both columns are kept"), step("R", DMat2::IDENTITY, "nothing")],
            _ => {
                // (the map as squashed as the bench takes it to be: exactly of rank 1)
                let flat = Kind2::Singular.nearest(m);
                let (factors, rank) = factor::cr(&rows_of(flat)).map_err(why_not)?;
                let mut steps = from(factors);
                if rank == 1 {
                    let (c, r) = (steps[0].m, steps[1].m);
                    steps[0].tex = format!(r"\begin{{bmatrix}} {} \\ {} \end{{bmatrix}}", num(c.x_axis.x, 2), num(c.x_axis.y, 2));
                    steps[1].tex = format!(r"\begin{{bmatrix}} {} & {} \end{{bmatrix}}", num(r.x_axis.x, 2), num(r.y_axis.x, 2));
                }
                steps
            }
        },
    })
}

/// A matrix near `m` that has the factorisation of `route`, where `m` has not, and
/// what the button that goes there says: the symmetric part of `m`, with as much
/// added as it takes (for Cholesky, its two factors raised to at least a fifth of the
/// larger, and to a fifth; for `L D Lᵀ`, a first pivot that is not 0).
pub fn remedy(route: Route, m: DMat2) -> Option<(&'static str, DMat2)> {
    if steps(route, m).is_ok() {
        return None;
    }
    let sym = (m + m.transpose()) * 0.5;
    let to = match route {
        Route::Cholesky | Route::Ldlt | Route::Powers if steps(route, sym).is_ok() => sym,
        Route::Cholesky => {
            // the symmetric part, with each of its two factors at least a fifth of the
            // larger (and that at least 1/5): positive definite
            let p = Parts2::of(sym);
            let (hi, lo) = (p.t + p.rho(), p.t - p.rho());
            let floor = (0.2 * hi).max(0.2);
            let (hi, lo) = (hi.max(floor), lo.max(floor));
            let scaled = Parts2 { t: 0.5 * (hi + lo), r: 0.0, ..p };
            let rho = 0.5 * (hi - lo);
            let angle = p.phi();
            Parts2 { p: rho * angle.cos(), q: rho * angle.sin(), ..scaled }.matrix()
        }
        Route::Ldlt => {
            let mut to = sym;
            if to.x_axis.x.abs() < 0.2 {
                to.x_axis.x = if to.x_axis.x < 0.0 { -0.5 } else { 0.5 };
            }
            to
        }
        // (its stretch: the symmetric factor of the polar pair, whose eigenvalues are
        // the singular values)
        Route::Powers => {
            let (_, s) = Facts2::of(m).polar();
            s
        }
        _ => return None,
    };
    let label = match route {
        Route::Cholesky => "go to a positive definite matrix near it",
        Route::Powers => "go to its stretch, which has powers",
        _ => "go to a symmetric matrix near it",
    };
    steps(route, to).is_ok().then_some((label, to))
}

/// The map `m` at the share `s` (0 to 1) of its way out of the identity, by the way
/// that suits it: a turn turns; a triangle, a symmetric map and any map that turns the
/// plane over go straight (a mirror is flat half way: no turning reaches it); any
/// other has its stretch grow as its turn turns.
pub fn part_way(m: DMat2, s: f64) -> DMat2 {
    let id = DMat2::IDENTITY;
    if Kind2::Rotation.is(m) {
        // (a turn to within the bench's tolerance: what it lacks of one comes in evenly)
        let angle = short_way(Parts2::of(m).theta());
        return maps::turn(angle * s) + (m - maps::turn(angle)) * s;
    }
    let plain = m.x_axis.y == 0.0 || m.y_axis.x == 0.0 || m.x_axis.y == m.y_axis.x;
    if plain || m.determinant() <= 0.0 {
        return id + (m - id) * s;
    }
    let (q, stretch) = Facts2::of(m).polar();
    maps::turn(short_way(Parts2::of(q).theta()) * s) * (id + (stretch - id) * s)
}

/// The steps the animation makes: the factors that are not the identity (or the map
/// itself, where there is no factorisation).
pub fn moving(route: Route, m: DMat2) -> Vec<Step> {
    let all = steps(route, m).unwrap_or_else(|_| vec![step("A", m, "the map itself")]);
    let moving: Vec<Step> = all.iter().filter(|s| !s.idle).cloned().collect();
    if moving.is_empty() {
        all.into_iter().take(1).collect()
    } else {
        moving
    }
}

/// The map at `t` of the way (0 to 1) along a route from the identity to `m`, and
/// which of the route's moving steps that is in (from 0: the factor written last).
pub fn on_the_way(route: Route, m: Mat2, t: f32) -> (Mat2, usize) {
    let steps = moving(route, m.as_dmat2());
    let n = steps.len();
    if t >= 1.0 {
        return (m, n - 1);
    }
    let t = t.max(0.0) as f64;
    // (which step, and how far through it, eased at both ends)
    let stage = ((t * n as f64).floor() as usize).min(n - 1);
    let within = smoothstep((t * n as f64 - stage as f64) as f32) as f64;
    let now = &steps[n - 1 - stage];
    let straight = route == Route::Straight || (n == 1 && now.name == "A");
    // (through its powers, where it has them and they do not swing far out; a route
    // with no factorisation goes straight)
    let tame = route == Route::Powers && swing(now.m).is_some_and(|far| far <= SWING_MOST);
    let power = if tame { maps::power(now.m, within) } else { None };
    let part = match power {
        Some(power) => power,
        None if straight => DMat2::IDENTITY + (now.m - DMat2::IDENTITY) * within,
        None => part_way(now.m, within),
    };
    let done = steps[n - stage..].iter().fold(DMat2::IDENTITY, |p, s| p * s.m);
    ((part * done).as_mat2(), stage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::{apart, rows, size};

    fn random(rng: &mut Rng) -> DMat2 {
        DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 1.3))
    }

    /// Maps of every sort the routes have to deal with.
    fn samples() -> Vec<DMat2> {
        let mut rng = Rng::new(77);
        let mut out: Vec<DMat2> = (0..300).map(|_| random(&mut rng)).collect();
        for _ in 0..100 {
            let m = random(&mut rng);
            out.push((m + m.transpose()) * 0.5);
            out.push(m.transpose() * m + DMat2::IDENTITY * 0.3);
            out.push(Kind2::Singular.nearest(m));
            out.push(Kind2::Rotation.nearest(m));
            out.push(Kind2::Reflection.nearest(m));
            out.push(Kind2::Defective.nearest(m));
        }
        out.extend([DMat2::IDENTITY, DMat2::ZERO, rows(2.0, 0.0, 0.0, 2.0), rows(0.0, 1.0, 1.0, 0.0), rows(0.0, 1.0, 0.0, 0.0), rows(0.0, -1.0, 1.0, 0.0), rows(1.0, 1.0, 0.0, 1.0), rows(0.0, 2.0, 3.0, 1.0), rows(-1.0, 0.0, 0.0, -1.0)]);
        out
    }

    /// Whatever factors a route gives multiply back to the map; each is what it is
    /// called; and the routes that every map has are had by every map.
    #[test]
    fn the_factors_of_every_route_multiply_back_to_the_map() {
        let mut had = std::collections::HashMap::new();
        for m in samples() {
            let facts = Facts2::of(m);
            for route in routes() {
                let Ok(steps) = steps(route, m) else {
                    assert!(!matches!(route, Route::Straight | Route::StretchTurn | Route::TurnStretch | Route::TurnStretchTurn | Route::Lu | Route::Qr), "{route:?} of {m}");
                    continue;
                };
                *had.entry(route.name()).or_insert(0) += 1;
                let product = steps.iter().fold(DMat2::IDENTITY, |p, s| p * s.m);
                let scale = steps.iter().map(|s| size(s.m).max(1.0)).product::<f64>();
                // (columns times rows is of the map made exactly flat)
                let target = if route == Route::Cr && facts.rank == 1 { Kind2::Singular.nearest(m) } else { m };
                assert!(apart(product, target) <= 1e-7 * scale, "{route:?} of {m}: {product}");
                for s in &steps {
                    assert_eq!(s.idle, s.m == DMat2::IDENTITY);
                    assert!(s.m.is_finite() && crate::typeset::inspect(&format!("${}$", s.tex)).error.is_none());
                    let is = |k: Kind2| k.is(s.m);
                    let true_of = match s.what {
                        "a turn" => is(Kind2::Rotation),
                        "a mirror" => is(Kind2::Reflection),
                        w if w.starts_with("a turn") && s.name != "B" => is(Kind2::Rotation),
                        w if w.starts_with("the turn back") => is(Kind2::Rotation),
                        w if w.starts_with("a stretch along two lines") => is(Kind2::Symmetric) && Parts2::of(s.m).t - Parts2::of(s.m).rho() >= -1e-9,
                        w if w.starts_with("a stretch along the two axes") => is(Kind2::Diagonal) && s.m.x_axis.x >= 0.0 && (s.m.y_axis.y < 0.0) == w.ends_with("reversed") || s.m.y_axis.y == 0.0,
                        w if w.starts_with("a scaling along the two axes") => is(Kind2::Diagonal),
                        "a shear along $y$" => s.m.y_axis.x == 0.0 && s.m.x_axis.x == 1.0 && s.m.y_axis.y == 1.0,
                        "a shear along $x$" => s.m.x_axis.y == 0.0 && s.m.x_axis.x == 1.0 && s.m.y_axis.y == 1.0,
                        w if w.starts_with("lower triangular") => s.m.y_axis.x == 0.0,
                        w if w.starts_with("upper triangular") => s.m.x_axis.y == 0.0,
                        w if w.starts_with("the two coordinates exchanged") => s.m == rows(0.0, 1.0, 1.0, 0.0),
                        "a turn with a scaling" => is(Kind2::Angles) && s.m.determinant() > 0.0,
                        w if w.starts_with("onto the $x$ axis") => s.m.x_axis.y == 0.0 && s.m.y_axis.y == 0.0,
                        _ => true,
                    };
                    assert!(true_of, "{route:?} of {m}: {} is not {}: {}", s.name, s.what, s.m);
                }
                match route {
                    // the eigenvectors: the columns of the first factor are eigenvectors,
                    // each scaled by the entry of the middle one under it
                    Route::Eigen if !matches!(facts.eigen, Eigen2::Pair { .. }) => {
                        let (x, l) = (steps[0].m, steps[1].m);
                        assert!((m * x.x_axis - x.x_axis * l.x_axis.x).length() < 1e-7 * size(m).max(1.0) && (m * x.y_axis - x.y_axis * l.y_axis.y).length() < 1e-7 * size(m).max(1.0));
                        assert!(x.determinant() > 0.0 || steps[0].idle);
                    }
                    // a complex pair: a frame with its columns at right angles that keeps areas
                    Route::Eigen => {
                        let x = steps[0].m;
                        assert!(x.x_axis.dot(x.y_axis).abs() < 1e-9 * size(x).powi(2) && (x.determinant() - 1.0).abs() < 1e-9, "{x}");
                    }
                    Route::Schur => assert!(steps[2].m == steps[0].m.transpose() && (facts.trace - steps[1].m.x_axis.x - steps[1].m.y_axis.y).abs() < 1e-9 * size(m).max(1.0)),
                    Route::TurnStretch => assert!(apart(steps[0].m * steps[1].m, steps[1].m * Facts2::of(m).polar().1) < 1e-9 * size(m).max(1.0)),
                    Route::Cr if facts.rank == 1 => {
                        // the column kept is a column of the flat map, and the row says how much of it each column is
                        let (c, r) = (steps[0].m.x_axis, DVec2::new(steps[1].m.x_axis.x, steps[1].m.y_axis.x));
                        let flat = Kind2::Singular.nearest(m);
                        assert!((flat.x_axis - c * r.x).length() < 1e-9 * size(m).max(1.0) && (flat.y_axis - c * r.y).length() < 1e-9 * size(m).max(1.0));
                        assert!(c == flat.x_axis || c == flat.y_axis);
                    }
                    _ => {}
                }
            }
        }
        // (every route was met with, many times over)
        for route in routes() {
            assert!(had.get(route.name()).copied().unwrap_or(0) >= 100, "{}: {:?}", route.name(), had.get(route.name()));
        }
    }

    /// Which matrices have which: Cholesky for the positive definite ones alone, and
    /// so on; and where there is none, the matrix the button goes to has one.
    #[test]
    fn a_factorisation_is_refused_where_there_is_none() {
        let mut refused = 0;
        for m in samples() {
            let f = Facts2::of(m);
            let symmetric = apart(m, m.transpose()) <= factor::SYMMETRIC * size(m).max(1.0);
            let p = Parts2::of(m);
            let positive = symmetric && p.t - p.rho() > 1e-3 * size(m).max(1.0);
            let cholesky = steps(Route::Cholesky, m);
            assert!(cholesky.is_ok() || !positive, "{m}");
            assert!(cholesky.is_err() || (symmetric && p.t - p.rho() > 0.0), "{m}");
            assert!(steps(Route::Ldlt, m).is_err() || symmetric);
            assert_eq!(steps(Route::Eigen, m).is_ok(), !matches!(f.eigen, Eigen2::One { .. }), "{m}");
            assert_eq!(steps(Route::Schur, m).is_ok(), !matches!(f.eigen, Eigen2::Pair { .. }), "{m}");
            assert_eq!(steps(Route::Cr, m).is_ok(), f.rank > 0);
            // through its powers: for a map that has them, unless they swing far out
            let powers = steps(Route::Powers, m);
            assert_eq!(powers.is_ok(), swing(m).is_some_and(|far| far <= SWING_MOST), "{m}");
            assert!(powers.is_ok() || maps::power(m, 0.5).is_none() == (powers.as_ref().unwrap_err() == NO_POWERS), "{m}");
            assert!(maps::power(m, 0.5).is_some() || m.determinant() <= 1e-9 || !matches!(f.eigen, Eigen2::Pair { .. }), "{m}");
            for route in routes() {
                if let Err(why) = steps(route, m) {
                    refused += 1;
                    assert!(crate::typeset::inspect(&why).error.is_none() && crate::headless::mathlint::lint("linmap2", &why).is_empty(), "{why}");
                    if let Some((_, to)) = remedy(route, m) {
                        assert!(steps(route, to).is_ok() && to.is_finite() && apart(to, to.transpose()) < 1e-12);
                        // (near it: the symmetric part itself, where that has one)
                        let sym = (m + m.transpose()) * 0.5;
                        assert!(steps(route, sym).is_err() || to == sym, "{m} to {to}");
                    }
                    // (through its powers: a map that squashes nothing has a stretch to go to)
                    match route {
                        Route::Powers => assert!(remedy(route, m).is_some() || f.rank != 2, "{m}"),
                        _ => assert!(remedy(route, m).is_some() == matches!(route, Route::Cholesky | Route::Ldlt), "{route:?} {m}"),
                    }
                } else {
                    assert!(remedy(route, m).is_none());
                }
            }
        }
        assert!(refused > 500, "{refused}");
    }

    /// Every route starts at the identity, ends at the map, and makes no jump on the
    /// way; and a factor on its way out of the identity ends as itself.
    #[test]
    fn every_route_runs_from_the_identity_to_the_map_without_a_jump() {
        for m in samples().into_iter().step_by(7) {
            let m32 = m.as_mat2();
            for route in routes() {
                let n = moving(route, m32.as_dmat2()).len();
                assert_eq!(on_the_way(route, m32, 1.0), (m32, n - 1));
                let (start, stage) = on_the_way(route, m32, 0.0);
                assert!(stage == 0 && (start - Mat2::IDENTITY).to_cols_array().iter().all(|e| e.abs() < 1e-6), "{route:?} of {m}: starts at {start}");
                let fine = 120 * n;
                let scale = moving(route, m32.as_dmat2()).iter().map(|s| size(s.m).max(1.0)).product::<f64>() as f32;
                let mut p = on_the_way(route, m32, 0.0).0;
                for i in 0..fine {
                    let q = on_the_way(route, m32, (i + 1) as f32 / fine as f32).0;
                    assert!(q.is_finite() && (q - p).to_cols_array().iter().all(|e| e.abs() < 0.1 * scale), "{route:?} of {m} jumps at {i} of {fine}: {p} to {q}");
                    p = q;
                }
                for s in moving(route, m32.as_dmat2()) {
                    assert!(apart(part_way(s.m, 1.0), s.m) < 1e-9 * size(s.m).max(1.0) && part_way(s.m, 0.0) == DMat2::IDENTITY, "{route:?} of {m}: {}", s.name);
                    // a factor that keeps the side of the plane up is never flat on its way
                    if s.m.determinant() > 1e-6 && !(s.m.x_axis.y == 0.0 || s.m.y_axis.x == 0.0 || s.m.x_axis.y == s.m.y_axis.x) {
                        assert!((1..20).all(|k| part_way(s.m, k as f64 / 20.0).determinant() > 0.0), "{}", s.m);
                    }
                }
            }
        }
    }

    /// What is said of a factor with its numbers is so: the turn turns by that much
    /// that way round, the mirror mirrors in that line, the scaling scales by those.
    #[test]
    fn a_factors_numbers_are_its_own() {
        assert_eq!(detail(maps::turn(0.5)), format!("by {}° anticlockwise", num(0.5f64.to_degrees(), 1)));
        assert_eq!(detail(maps::turn(-2.0)), format!("by {}° clockwise", num(2.0f64.to_degrees(), 1)));
        assert_eq!(detail(maps::mirror(30f64.to_radians())), "in the line at 30.0°");
        assert_eq!(detail(maps::mirror(170f64.to_radians())), "in the line at 170.0°");
        assert_eq!(detail(rows(2.0, 0.0, 0.0, -0.5)), "by $2.00$ along $x$ and $−0.50$ along $y$");
        assert_eq!(detail(rows(1.0, 2.0, 0.0, 1.0)), "");
        // a mirror "in the line at" an angle leaves the points of that line where they are
        let mut rng = Rng::new(8);
        for _ in 0..50 {
            let angle = rng.f32() as f64 * 3.0;
            let (m, d) = (maps::mirror(angle), maps::unit(angle));
            assert!((m * d - d).length() < 1e-12 && detail(m) == format!("in the line at {}°", num(angle.to_degrees().rem_euclid(180.0), 1)));
        }
        for m in samples().into_iter().take(60) {
            for route in routes() {
                for s in steps(route, m).unwrap_or_default() {
                    assert!(crate::headless::mathlint::lint("linmap2", &detail(s.m)).is_empty(), "{}", detail(s.m));
                }
            }
        }
    }

    /// The words of the list are set as they should be.
    #[test]
    fn the_list_is_fit_to_show() {
        for route in routes() {
            let formula = if route == Route::Straight { String::new() } else { format!("${}$", route.formula()) };
            for text in [route.name(), route.note(), formula.as_str()] {
                assert!(crate::typeset::inspect(text).error.is_none(), "{text}");
            }
            for text in [route.name(), route.note()] {
                assert!(crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
            }
        }
        for m in samples().into_iter().take(40) {
            for route in routes() {
                for s in steps(route, m).unwrap_or_default() {
                    assert!(crate::headless::mathlint::lint("linmap2", s.what).is_empty() && crate::typeset::inspect(s.what).error.is_none(), "{}", s.what);
                }
            }
        }
        assert_eq!(routes().count(), 13);
    }
}
