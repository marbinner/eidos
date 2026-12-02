//! The map taken apart into simpler maps, and put together again one at a time: the
//! routes the picture can take from space as it was to space after the map.
//!
//! A route is a factorisation, `A = F₀ F₁ ⋯`: the animation applies the last factor
//! first, then the one before it, and so on, each growing out of the identity in the
//! way that suits it (a turn turns; a triangle or a stretch goes straight; any other map
//! that keeps space the right way out has its stretch grow while its turn turns, and is
//! never flat on the way). The factors come from `crate::math::factor` (the triangles,
//! and columns times rows) and from `Facts3` (the turns and stretches, the eigenvectors).
//!
//! Not every matrix has every factorisation: where it has not, [`steps`] says why, the
//! picture goes straight there, and [`remedy`] names a matrix near it that has one.

use super::*;
use crate::math::factor::{self, No, Sq};
use crate::math::maps;
use glam::{DMat2, DVec2};

/// How the picture gets from space as it was to space after the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Every point straight to where it lands.
    Straight,
    /// Every point along a path of a flow: the picture part of the way is a power of
    /// the map.
    Powers,
    /// A stretch with no turning, then a map that keeps lengths: the polar factors.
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
            Route::Ldu => "$LDU$: shears, a scaling, shears",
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

    /// What it shows and which matrices have it: for whoever reads the foot of the panel.
    pub fn note(self) -> &'static str {
        match self {
            Route::Straight => "Every point goes straight to where it lands.",
            Route::Powers => r"The map done a little at a time: the picture part of the way there is a power $A^t$ of the map, $t$ going from 0 to 1, so that the picture half way, done twice, is the map. Every point slides along a curve of its own (dashed, for the arrows' tips): a path of the flow that gives each point $x$ the velocity $Lx$, where $e^L = A$. For a map whose eigenvalues are positive or a complex pair; a map that squashes space, or has a negative eigenvalue, has no such powers.",
            Route::StretchTurn => r"Any map is a stretch along three lines at right angles, with no turning, followed by a map that keeps lengths (a turn; with a mirror, if the map turns space inside out): $A = QS$, with $S$ symmetric.",
            Route::TurnStretch => r"The same two the other way round: the turn first, then a stretch along three lines at right angles, which are now the lines the first stretch's lines were turned to: $A = \hat{S} Q$ with $\hat{S} = Q S Q^\top$.",
            Route::TurnStretchTurn => r"Any map is a turn, then a stretch along the three axes, then another turn: $A = U \Sigma V^\top$, the singular value decomposition.",
            Route::Lu => r"Elimination written as a product: $U$ is what elimination leaves, upper triangular, and $L$ holds the multipliers it used, lower triangular with ones on its diagonal. Every matrix has one, once its rows are exchanged where a pivot is 0: then $A = P^\top LU$.",
            Route::Ldu => "The same with the pivots taken out into a diagonal matrix, which leaves three plain moves: shears, a scaling along the three axes, and shears again. For every matrix with no pivot 0.",
            Route::Qr => r"$R$ is upper triangular (it keeps the $x$ axis on itself, and the floor) and $Q$ keeps lengths: a turn, with a mirror if the map turns space inside out. It is what making the columns perpendicular one after the other gives (Gram and Schmidt's way). Every matrix has one.",
            Route::Cholesky => r"For a symmetric matrix that is positive definite (a stretch along three lines at right angles, by positive factors), and for no other: $L$ is lower triangular, and the second factor is its transpose.",
            Route::Ldlt => r"For a symmetric matrix whose first two pivots are not 0: the shears, the scaling and the shears of $LDU$, the second shears being the transpose of the first.",
            Route::Eigen => r"$X$ has eigenvectors as its columns and $\Lambda$ the eigenvalues on its diagonal. Read from the right: the eigenvector lines are taken to the axes, the axes are scaled, and the lines are put back. It needs three eigenvector lines that are not in one plane; with a complex pair of eigenvalues the middle factor scales along one axis and is a turn with a scaling across it.",
            Route::Schur => r"$Q$ is a turn that carries the $x$ axis to an eigenvector line, and $T$ is upper triangular with the eigenvalues on its diagonal. Every matrix has one, also a matrix with too few eigenvector lines; where two eigenvalues are a complex pair, $T$ keeps a block of two for them.",
            Route::Cr => r"$C$ keeps the columns of $A$ that are not combinations of the columns before them, and $R$ says how every column of $A$ is made from those. For a map that squashes space onto a plane: first every point goes to its two coordinates on the floor, then the floor is laid on that plane. A map of full rank has $C = A$ and $R = I$.",
        }
    }
}

/// Why a map has no powers between the identity and itself.
pub const NO_POWERS: &str = "This map has no powers $A^t$ between $A^0 = I$ and $A^1 = A$: it squashes space, or has a negative eigenvalue (as every map that turns space inside out has).";

/// Why a map with powers is not shown going through them.
pub const WILD_POWERS: &str = "This map's powers $A^t$ swing far out on their way from $I$ to $A$ (its eigenvalues are close to one negative number, twice): the picture would be flung about.";

/// How far out the powers of `m` swing on their way from the identity to it: the
/// largest of them, as a multiple of the larger of the two ends. Nothing, for a map
/// with no powers.
pub fn swing(m: DMat3) -> Option<f64> {
    let log = maps3::log(m)?;
    let most = (1..12).map(|k| maps3::size(maps3::exp(log * (k as f64 / 12.0)))).fold(0.0f64, f64::max);
    let ends = maps3::size(DMat3::IDENTITY).max(maps3::size(m));
    most.is_finite().then_some(most / ends)
}

/// The most the powers may swing out for the picture to go through them.
const SWING_MOST: f64 = 2.5;

/// One factor of a route.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The letter the formula calls it by, in TeX.
    pub name: &'static str,
    pub m: DMat3,
    /// What it is, in a few words.
    pub what: &'static str,
    /// The matrix as it is written (the factors of columns times rows have fewer
    /// columns, or rows, than they have as maps of space).
    pub tex: String,
    /// It is the identity: nothing happens, and the animation passes it over.
    pub idle: bool,
}

fn rows_of(m: DMat3) -> Sq<3> {
    std::array::from_fn(|i| m.row(i).to_array())
}

fn step(name: &'static str, m: DMat3, what: &'static str) -> Step {
    Step { name, m, what, tex: bmatrix(&rows_of(m), 2), idle: m == DMat3::IDENTITY }
}

/// What a factor that keeps lengths is: a turn, or a turn with a mirror.
fn turn_or_mirror(m: DMat3) -> &'static str {
    if m.determinant() >= 0.0 {
        "a turn"
    } else {
        "a turn with a mirror"
    }
}

const STRETCH: &str = "a stretch along three lines at right angles, with no turning";

/// A factor from the library as a step, with what it is in space (`rank`: of the map,
/// for the two factors of columns times rows).
fn of_factor(f: &factor::Factor<3>, rank: usize) -> Step {
    let m = maps3::rows(f.m);
    let what = match (f.what, rank) {
        (factor::What::Exchange, _) => {
            if m.determinant() > 0.0 {
                "the three coordinates moved round in turn: a third of a turn about the diagonal"
            } else {
                "two coordinates exchanged: a mirror"
            }
        }
        (factor::What::UnitLower, _) => "shears: lower triangular, with ones on its diagonal",
        (factor::What::UnitUpper, _) => "shears: upper triangular, with ones on its diagonal",
        (factor::What::Lower, _) => "lower triangular: the $z$ axis stays on itself",
        (factor::What::Upper, _) => "upper triangular: the $x$ axis stays on itself, and the floor",
        (factor::What::Diagonal, _) => "a scaling along the three axes",
        (factor::What::Orthogonal, _) => turn_or_mirror(m),
        (factor::What::Rows, 1) => "onto the $x$ axis: every point to its coordinate",
        (factor::What::Rows, _) => "onto the floor: every point to its two coordinates",
        (factor::What::Columns, 1) => "the $x$ axis laid along the line the map reaches",
        (factor::What::Columns, _) => "the floor laid on the plane the map reaches",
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

/// More of what a factor is, with its numbers: by how much a turn turns and about
/// what, in which plane a mirror mirrors, by how much a scaling scales. Nothing for a
/// factor with nothing of the sort to say.
pub fn detail(m: DMat3) -> String {
    if m == DMat3::IDENTITY {
        "the identity: nothing happens".to_string()
    } else if Kind3::Rotation.is(m) {
        let (axis, angle) = maps3::axis_angle(m);
        format!("by {}° about the line along ${}$", num(angle.to_degrees(), 1), tuple(&axis.to_array(), 2))
    } else if Kind3::Reflection.is(m) {
        // (a mirror is I − 2 n nᵀ: the longest column of I − M lies along n)
        let across = DMat3::IDENTITY - m;
        let n = [across.x_axis, across.y_axis, across.z_axis].into_iter().max_by(|a, b| a.length().total_cmp(&b.length())).unwrap_or(DVec3::X);
        format!("in the plane at right angles to ${}$", tuple(&maps3::forward(n.normalize_or_zero()).to_array(), 2))
    } else if m.x_axis.y == 0.0 && m.x_axis.z == 0.0 && m.y_axis.x == 0.0 && m.y_axis.z == 0.0 && m.z_axis.x == 0.0 && m.z_axis.y == 0.0 {
        format!("by ${}$ along $x$, ${}$ along $y$ and ${}$ along $z$", num(m.x_axis.x, 2), num(m.y_axis.y, 2), num(m.z_axis.z, 2))
    } else {
        String::new()
    }
}

/// The six orders of three things.
const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

/// Of some frames, the one nearest the identity that does not turn space inside out.
fn nearest(frames: impl Iterator<Item = (DMat3, [usize; 3])>) -> (DMat3, [usize; 3]) {
    let trace = |x: &DMat3| x.x_axis.x + x.y_axis.y + x.z_axis.z;
    frames.filter(|(x, _)| x.determinant() > 0.0).max_by(|a, b| trace(&a.0).total_cmp(&trace(&b.0))).unwrap_or((DMat3::IDENTITY, [0, 1, 2]))
}

/// The eigenvector matrix nearest the identity: the three in any order, each either
/// way round. Returns it with the order its columns were taken in.
fn nearest_frame(v: [DVec3; 3]) -> (DMat3, [usize; 3]) {
    let signs = [1.0, -1.0];
    nearest(ORDERS.into_iter().flat_map(|o| signs.into_iter().flat_map(move |a| signs.into_iter().flat_map(move |b| signs.into_iter().map(move |c| (DMat3::from_cols(v[o[0]] * a, v[o[1]] * b, v[o[2]] * c), o))))))
}

/// The map `m` as it acts within a plane it keeps, in the plane's frame `[p, q]`.
fn within(m: DMat3, [p, q]: [DVec3; 2]) -> DMat2 {
    let (mp, mq) = (m * p, m * q);
    DMat2::from_cols(DVec2::new(p.dot(mp), q.dot(mp)), DVec2::new(p.dot(mq), q.dot(mq)))
}

/// For a map with the real eigenvector `e` and the complex pair `re ± i im`, which it
/// turns within `plane`: a frame in which it is a scaling along one axis and a turn
/// with a scaling across it. Two of its columns span the plane, at right angles and
/// such that the frame keeps volumes when `e` is at right angles to the plane; of the
/// frames that do, the one nearest the identity.
fn turning_frame(m: DMat3, e: DVec3, re: f64, im: f64, plane: [DVec3; 2]) -> DMat3 {
    // the real and the imaginary part of an eigenvector: a in the plane, and the b that goes with it
    let a0 = plane[0];
    let b0 = (a0 * re - m * a0) / im;
    // the eigenvector times a complex number of size 1 is as good: the one that sets
    // the two parts at right angles
    let phase = 0.5 * (-2.0 * a0.dot(b0)).atan2(a0.length_squared() - b0.length_squared());
    let (s, c) = phase.sin_cos();
    let (a, b) = (a0 * c - b0 * s, a0 * s + b0 * c);
    let scale = a.cross(b).length().sqrt().max(1e-150);
    let (a, b) = (a / scale, b / scale);
    let pairs = [(a, b), (-b, a), (-a, -b), (b, -a), (b, a), (a, -b), (-b, -a), (-a, b)];
    let frames = pairs.into_iter().flat_map(|(p, q)| [e, -e].into_iter().flat_map(move |e| [DMat3::from_cols(e, p, q), DMat3::from_cols(p, e, q), DMat3::from_cols(p, q, e)])).map(|x| (x, [0, 1, 2]));
    nearest(frames).0
}

/// The map of the bench's rank exactly: its smallest stretches, which the bench takes
/// for nothing, left out.
fn flat(f: &Facts3) -> DMat3 {
    (0..f.rank).fold(DMat3::ZERO, |sum, k| sum + maps3::outer(f.u.col(k), f.v.col(k)) * f.sigma[k])
}

/// The factors of a route for the map `m`, in the order they are written (the last is
/// applied first); or why this map has no such factorisation.
pub fn steps(route: Route, m: DMat3) -> Result<Vec<Step>, String> {
    let f = Facts3::of(m);
    let sq = rows_of(m);
    let from = |factors: Vec<factor::Factor<3>>| factors.iter().map(|x| of_factor(x, 3)).collect::<Vec<Step>>();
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
                vec![step("Q", q, turn_or_mirror(q)), step("S", s, STRETCH)]
            } else {
                vec![step(r"\hat{S}", q * s * q.transpose(), STRETCH), step("Q", q, turn_or_mirror(q))]
            }
        }
        Route::TurnStretchTurn => {
            // m = u Σ vᵀ with u and v made turns (a frame that turns space inside out
            // has its third arrow reversed, and the third stretch takes the sign)
            let (du, dv) = (f.u.determinant().signum(), f.v.determinant().signum());
            let last = |d: f64| DMat3::from_diagonal(DVec3::new(1.0, 1.0, d));
            let (u, v) = (f.u * last(du), f.v * last(dv));
            let stretch = DMat3::from_diagonal(DVec3::new(f.sigma[0], f.sigma[1], f.sigma[2] * du * dv));
            let what = if du * dv < 0.0 { "a stretch along the three axes, the third reversed" } else { "a stretch along the three axes" };
            vec![step("U", u, "a turn"), step(r"\Sigma", stretch, what), step(r"V^\top", v.transpose(), "a turn")]
        }
        Route::Lu => from(factor::lu(&sq)),
        Route::Ldu => from(factor::ldu(&sq).map_err(why_not)?),
        Route::Qr => from(factor::qr(&sq)),
        Route::Cholesky => from(factor::cholesky(&sq).map_err(why_not)?),
        Route::Ldlt => from(factor::ldlt(&sq).map_err(why_not)?),
        Route::Eigen => {
            let lines: Vec<(f64, DVec3)> = f.eigen.real.iter().flat_map(|r| r.along.iter().map(move |d| (r.l, *d))).collect();
            if let (Some(pair), Some((_, e))) = (f.eigen.pair, lines.first()) {
                let x = turning_frame(m, *e, pair.re, pair.im, pair.plane);
                let block = x.inverse() * m * x;
                vec![
                    step("X", x, "a frame in which the map scales along one axis and turns, with a scaling, across it"),
                    step("B", block, "a scaling along one axis, and a turn with a scaling across it"),
                    step("X^{-1}", x.inverse(), "that frame is taken to the axes"),
                ]
            } else if lines.len() == 3 {
                let (x, order) = nearest_frame([lines[0].1, lines[1].1, lines[2].1]);
                let scaling = DMat3::from_diagonal(DVec3::new(lines[order[0]].0, lines[order[1]].0, lines[order[2]].0));
                if x == DMat3::IDENTITY {
                    vec![step("X", x, "nothing: the axes are eigenvector lines already"), step(r"\Lambda", scaling, "a scaling along the three axes, by the eigenvalues"), step("X^{-1}", x, "nothing")]
                } else if Kind3::Rotation.is(x) {
                    // (a symmetric map: its eigenvector lines are at right angles, and the frame is a turn)
                    vec![step("Q", x, "a turn: the axes go to the eigenvector lines"), step(r"\Lambda", scaling, "a scaling along the three axes, by the eigenvalues"), step(r"Q^\top", x.transpose(), "the turn back: the eigenvector lines go to the axes")]
                } else {
                    vec![step("X", x, "the axes go to the eigenvector lines"), step(r"\Lambda", scaling, "a scaling along the three axes, by the eigenvalues"), step("X^{-1}", x.inverse(), "the eigenvector lines go to the axes")]
                }
            } else {
                return Err("$A$ has too few eigenvector lines to span space, and cannot be made diagonal. (Its Schur form still exists.)".to_string());
            }
        }
        Route::Schur => {
            // an eigenvector line: the one that is the smallest turn away from the x axis
            let lines = f.eigen.real.iter().flat_map(|r| r.along.iter().map(move |d| (r.l, *d)));
            let Some((_, e)) = lines.max_by(|a, b| a.1.x.abs().total_cmp(&b.1.x.abs())) else { return Err("No eigenvector line was found.".to_string()) };
            let e = if e.x < 0.0 { -e } else { e };
            // a frame of the plane at right angles to it, turned so that the map is
            // upper triangular in it where it can be
            let any = e.any_orthonormal_vector();
            let [mut p, mut q] = maps3::plane_frame(any, e.cross(any));
            if e.dot(p.cross(q)) < 0.0 {
                q = -q;
            }
            // (within that plane the map is triangular once an eigenvector of its own
            // there comes first: unless its two eigenvalues there are a complex pair)
            let lower = f.eigen.pair.is_none().then(|| maps::real_eigenvector(within(m, [p, q])));
            if let Some(g) = lower {
                (p, q) = (p * g.x + q * g.y, q * g.x - p * g.y);
            }
            let turn = DMat3::from_cols(e, p, q);
            // (its first column is the eigenvalue and nothing under it, but for rounding)
            let mut t = turn.transpose() * m * turn;
            (t.x_axis.y, t.x_axis.z) = (0.0, 0.0);
            let what = if lower.is_some() {
                t.y_axis.z = 0.0;
                "upper triangular, the eigenvalues on its diagonal"
            } else {
                "upper triangular but for a block of two, which holds the complex pair"
            };
            vec![step("Q", turn, "a turn: the $x$ axis goes to an eigenvector line"), step("T", t, what), step(r"Q^\top", turn.transpose(), "the turn back: that line goes to the $x$ axis")]
        }
        Route::Cr => match f.rank {
            0 => return Err(why_not(No::Zero)),
            3 => vec![step("C", m, "the map itself: all three columns are kept"), step("R", DMat3::IDENTITY, "nothing")],
            _ => {
                let (factors, rank) = factor::cr(&rows_of(flat(&f))).map_err(why_not)?;
                let mut steps: Vec<Step> = factors.iter().map(|x| of_factor(x, rank)).collect();
                if rank < 3 {
                    let (c, r) = (rows_of(steps[0].m), rows_of(steps[1].m));
                    let kept: Vec<Vec<f64>> = c.iter().map(|row| row[..rank].to_vec()).collect();
                    steps[0].tex = bmatrix(&kept, 2);
                    steps[1].tex = bmatrix(&r[..rank], 2);
                }
                steps
            }
        },
    })
}

/// A matrix near `m` that has the factorisation of `route`, where `m` has not, and
/// what the button that goes there says: the symmetric part of `m`, with as much
/// added as it takes (for Cholesky, its factors raised to at least a fifth of the
/// largest, and to a fifth; for `L D Lᵀ`, a multiple of the identity).
pub fn remedy(route: Route, m: DMat3) -> Option<(&'static str, DMat3)> {
    if steps(route, m).is_ok() {
        return None;
    }
    let sym = (m + m.transpose()) * 0.5;
    let to = match route {
        Route::Cholesky | Route::Ldlt | Route::Powers if steps(route, sym).is_ok() => sym,
        Route::Cholesky => {
            let (l, v) = maps3::eig_sym(sym);
            let floor = (0.2 * l[0]).max(0.2);
            let raised = (0..3).fold(DMat3::ZERO, |sum, k| sum + maps3::outer(v[k], v[k]) * l[k].max(floor));
            (raised + raised.transpose()) * 0.5
        }
        Route::Ldlt => [0.5, -0.5, 1.0, -1.0, 2.0].into_iter().map(|c| sym + DMat3::IDENTITY * c).find(|to| steps(route, *to).is_ok())?,
        // (its stretch: the symmetric factor of the polar pair, whose eigenvalues are
        // the singular values)
        Route::Powers => {
            let (_, s) = Facts3::of(m).polar();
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
/// that suits it: a turn turns; a turn with a mirror turns, and is flat half way (no
/// turning reaches a mirror); a triangle, a symmetric map and any other map that turns
/// space inside out go straight; any other has its stretch grow as its turn turns.
pub fn part_way(m: DMat3, s: f64) -> DMat3 {
    let id = DMat3::IDENTITY;
    if Kind3::Rotation.is(m) {
        // (a turn to within the bench's tolerance: what it lacks of one comes in evenly)
        let (axis, angle) = maps3::axis_angle(m);
        return maps3::turn(axis, angle * s) + (m - maps3::turn(axis, angle)) * s;
    }
    if Kind3::Lengths.is(m) {
        let (axis, more) = maps3::axis_angle(m * -1.0);
        let turned = more - std::f64::consts::PI;
        let mirror = |s: f64| id - maps3::outer(axis, axis) * (2.0 * s);
        return maps3::turn(axis, turned * s) * mirror(s) + (m - maps3::turn(axis, turned) * mirror(1.0)) * s;
    }
    let upper = m.x_axis.y == 0.0 && m.x_axis.z == 0.0 && m.y_axis.z == 0.0;
    let lower = m.y_axis.x == 0.0 && m.z_axis.x == 0.0 && m.z_axis.y == 0.0;
    if upper || lower || m == m.transpose() || m.determinant() <= 0.0 {
        return id + (m - id) * s;
    }
    let (q, stretch) = Facts3::of(m).polar();
    let (axis, angle) = maps3::axis_angle(q);
    maps3::turn(axis, angle * s) * (id + (stretch - id) * s)
}

/// The steps the animation makes: the factors that are not the identity (or the map
/// itself, where there is no factorisation).
pub fn moving(route: Route, m: DMat3) -> Vec<Step> {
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
pub fn on_the_way(route: Route, m: Mat3, t: f32) -> (Mat3, usize) {
    let steps = moving(route, m.as_dmat3());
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
    let power = if tame { maps3::power(now.m, within) } else { None };
    let part = match power {
        Some(power) => power,
        None if straight => DMat3::IDENTITY + (now.m - DMat3::IDENTITY) * within,
        None => part_way(now.m, within),
    };
    let done = steps[n - stage..].iter().fold(DMat3::IDENTITY, |p, s| p * s.m);
    ((part * done).as_mat3(), stage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::{apart, rows, size};

    fn random(rng: &mut Rng) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 1.2))
    }

    /// Maps of every sort the routes have to deal with.
    fn samples() -> Vec<DMat3> {
        let mut rng = Rng::new(78);
        let mut out: Vec<DMat3> = (0..200).map(|_| random(&mut rng)).collect();
        for _ in 0..60 {
            let m = random(&mut rng);
            let f = Facts3::of(m);
            out.push((m + m.transpose()) * 0.5);
            out.push(m.transpose() * m + DMat3::IDENTITY * 0.3);
            out.push(maps3::outer(f.u.col(0), f.v.col(0)) * f.sigma[0] + maps3::outer(f.u.col(1), f.v.col(1)) * f.sigma[1]);
            out.push(maps3::outer(f.u.col(0), f.v.col(0)) * f.sigma[0]);
            out.push(Kind3::Rotation.nearest(m));
            out.push(Kind3::Reflection.nearest(m));
            out.push(Kind3::Rotation.nearest(m) * -1.0);
        }
        out.extend([
            DMat3::IDENTITY,
            DMat3::ZERO,
            DMat3::from_diagonal(DVec3::new(2.0, 2.0, 2.0)),
            DMat3::from_diagonal(DVec3::new(2.0, -1.0, 0.5)),
            rows([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            rows([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            rows([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
            rows([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
            rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]),
            rows([[0.0, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
            rows([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]),
            DMat3::IDENTITY * -1.0,
        ]);
        out
    }

    /// Whether a map has three eigenvector lines that span space, or a complex pair.
    fn has_eigen_frame(f: &Facts3) -> bool {
        f.eigen.pair.is_some() || f.eigen.real.iter().map(|r| r.along.len()).sum::<usize>() == 3
    }

    /// Whatever factors a route gives multiply back to the map; each is what it is
    /// called; and the routes that every map has are had by every map.
    #[test]
    fn the_factors_of_every_route_multiply_back_to_the_map() {
        let mut had = std::collections::HashMap::new();
        for m in samples() {
            let facts = Facts3::of(m);
            for route in routes() {
                let Ok(steps) = steps(route, m) else {
                    assert!(!matches!(route, Route::Straight | Route::StretchTurn | Route::TurnStretch | Route::TurnStretchTurn | Route::Lu | Route::Qr | Route::Schur), "{route:?} of {m}");
                    continue;
                };
                *had.entry(route.name()).or_insert(0) += 1;
                let product = steps.iter().fold(DMat3::IDENTITY, |p, s| p * s.m);
                let scale = steps.iter().map(|s| size(s.m).max(1.0)).product::<f64>();
                // (columns times rows is of the map made exactly as flat as the bench takes it to be)
                let target = if route == Route::Cr && facts.rank < 3 { flat(&facts) } else { m };
                assert!(apart(product, target) <= 1e-6 * scale, "{route:?} of {m}: {product}");
                for s in &steps {
                    assert_eq!(s.idle, s.m == DMat3::IDENTITY);
                    assert!(s.m.is_finite() && crate::typeset::inspect(&format!("${}$", s.tex)).error.is_none());
                    let is = |k: Kind3| k.is(s.m);
                    let (upper, lower) = (s.m.x_axis.y == 0.0 && s.m.x_axis.z == 0.0 && s.m.y_axis.z == 0.0, s.m.y_axis.x == 0.0 && s.m.z_axis.x == 0.0 && s.m.z_axis.y == 0.0);
                    let ones = s.m.x_axis.x == 1.0 && s.m.y_axis.y == 1.0 && s.m.z_axis.z == 1.0;
                    let true_of = match s.what {
                        "a turn" => is(Kind3::Rotation),
                        "a turn with a mirror" => is(Kind3::Lengths) && s.m.determinant() < 0.0,
                        w if w.starts_with("a turn:") || w.starts_with("the turn back") => is(Kind3::Rotation),
                        w if w == STRETCH => is(Kind3::Symmetric) && maps3::eig_sym(s.m).0[2] >= -1e-9 * size(s.m).max(1.0),
                        w if w.starts_with("a stretch along the three axes") => is(Kind3::Diagonal) && s.m.x_axis.x >= 0.0 && s.m.y_axis.y >= 0.0 && (s.m.z_axis.z < 0.0) == w.ends_with("reversed") || s.m.z_axis.z == 0.0,
                        w if w.starts_with("a scaling along the three axes") => is(Kind3::Diagonal),
                        w if w.starts_with("shears: lower") => lower && ones,
                        w if w.starts_with("shears: upper") => upper && ones,
                        w if w.starts_with("lower triangular") => lower,
                        "upper triangular, the eigenvalues on its diagonal" => upper,
                        w if w.starts_with("upper triangular but for a block") => s.m.x_axis.y == 0.0 && s.m.x_axis.z == 0.0 && facts.eigen.pair.is_some(),
                        w if w.starts_with("upper triangular") => upper,
                        w if w.starts_with("the three coordinates moved round") => is(Kind3::Rotation) && s.m.to_cols_array().iter().all(|e| *e == 0.0 || *e == 1.0),
                        w if w.starts_with("two coordinates exchanged") => is(Kind3::Reflection) && s.m.to_cols_array().iter().all(|e| *e == 0.0 || *e == 1.0),
                        w if w.starts_with("onto the floor") => s.m.row(2) == DVec3::ZERO && facts.rank == 2,
                        w if w.starts_with("onto the $x$ axis") => s.m.row(1) == DVec3::ZERO && s.m.row(2) == DVec3::ZERO && facts.rank == 1,
                        _ => true,
                    };
                    assert!(true_of, "{route:?} of {m}: {} is not {}: {}", s.name, s.what, s.m);
                }
                let big = size(m).max(1.0);
                match route {
                    // the eigenvectors: each column of the first factor is an eigenvector,
                    // scaled by the entry of the middle one under it
                    Route::Eigen if facts.eigen.pair.is_none() => {
                        let (x, l) = (steps[0].m, steps[1].m);
                        for (column, value) in [(x.x_axis, l.x_axis.x), (x.y_axis, l.y_axis.y), (x.z_axis, l.z_axis.z)] {
                            assert!((m * column - column * value).length() < 1e-6 * big, "{m}");
                        }
                        assert!(x.determinant() > 0.0);
                    }
                    // a complex pair: one column an eigenvector, the other two at right
                    // angles in the plane the map turns within
                    Route::Eigen => {
                        let (x, b) = (steps[0].m, steps[1].m);
                        let pair = facts.eigen.pair.unwrap();
                        let normal = pair.plane[0].cross(pair.plane[1]);
                        let columns = [x.x_axis, x.y_axis, x.z_axis];
                        let in_plane: Vec<DVec3> = columns.into_iter().filter(|c| c.dot(normal).abs() < 1e-6 * c.length()).collect();
                        assert!(in_plane.len() >= 2 && x.determinant() > 0.0, "{x}");
                        assert!(in_plane.iter().take(2).fold(1.0, |d, c| d * c.length()) > 0.0 && (in_plane[0].dot(in_plane[1])).abs() < 1e-6 * in_plane[0].length() * in_plane[1].length());
                        // and the middle factor's eigenvalues are the map's
                        assert!((b.determinant() - facts.det).abs() < 1e-6 * big.powi(3) && (b.x_axis.x + b.y_axis.y + b.z_axis.z - facts.trace).abs() < 1e-6 * big);
                    }
                    Route::Schur => {
                        let t = steps[1].m;
                        assert!(steps[2].m == steps[0].m.transpose() && (facts.trace - t.x_axis.x - t.y_axis.y - t.z_axis.z).abs() < 1e-8 * big);
                        // the first column of Q is an eigenvector, for the first entry of T
                        assert!((m * steps[0].m.x_axis - steps[0].m.x_axis * t.x_axis.x).length() < 1e-6 * big);
                    }
                    Route::TurnStretch => assert!(apart(steps[0].m * steps[1].m, steps[1].m * facts.polar().1) < 1e-8 * big),
                    Route::Cr if facts.rank < 3 => {
                        // the columns kept are columns of the flat map, and the rows say how much of each every column is
                        let (c, r, flat) = (steps[0].m, steps[1].m, flat(&facts));
                        for k in 0..facts.rank {
                            assert!([flat.x_axis, flat.y_axis, flat.z_axis].contains(&c.col(k)), "{c} {flat}");
                        }
                        for j in 0..3 {
                            let made = (0..facts.rank).fold(DVec3::ZERO, |sum, k| sum + c.col(k) * r.col(j)[k]);
                            assert!((made - flat.col(j)).length() < 1e-8 * big);
                        }
                    }
                    _ => {}
                }
            }
        }
        // (every route was met with, many times over)
        for route in routes() {
            assert!(had.get(route.name()).copied().unwrap_or(0) >= 60, "{}: {:?}", route.name(), had.get(route.name()));
        }
    }

    /// Which matrices have which: Cholesky for the positive definite ones alone, and
    /// so on; and where there is none, the matrix the button goes to has one.
    #[test]
    fn a_factorisation_is_refused_where_there_is_none() {
        let mut refused = 0;
        for m in samples() {
            let f = Facts3::of(m);
            let big = size(m).max(1.0);
            let symmetric = apart(m, m.transpose()) <= factor::SYMMETRIC * big;
            let least = maps3::eig_sym((m + m.transpose()) * 0.5).0[2];
            let cholesky = steps(Route::Cholesky, m);
            assert!(cholesky.is_ok() || !(symmetric && least > 1e-2 * big), "{m}");
            assert!(cholesky.is_err() || (symmetric && least > 0.0), "{m}");
            assert!(steps(Route::Ldlt, m).is_err() || symmetric);
            assert_eq!(steps(Route::Eigen, m).is_ok(), has_eigen_frame(&f), "{m}");
            assert_eq!(steps(Route::Cr, m).is_ok(), f.rank > 0);
            // through its powers: for a map that has them, unless they swing far out
            let powers = steps(Route::Powers, m);
            assert_eq!(powers.is_ok(), swing(m).is_some_and(|far| far <= SWING_MOST), "{m}");
            assert!(powers.is_ok() || maps3::power(m, 0.5).is_none() == (powers.as_ref().unwrap_err() == NO_POWERS), "{m}");
            for route in routes() {
                if let Err(why) = steps(route, m) {
                    refused += 1;
                    assert!(crate::typeset::inspect(&why).error.is_none() && crate::headless::mathlint::lint("linmap3", &why).is_empty(), "{why}");
                    if let Some((_, to)) = remedy(route, m) {
                        assert!(steps(route, to).is_ok() && to.is_finite() && apart(to, to.transpose()) < 1e-12);
                        // (near it: the symmetric part itself, where that has one)
                        let sym = (m + m.transpose()) * 0.5;
                        assert!(steps(route, sym).is_err() || to == sym, "{m} to {to}");
                    }
                    // (through its powers: a map that squashes nothing has a stretch to go to)
                    match route {
                        Route::Powers => assert!(remedy(route, m).is_some() || f.rank != 3, "{m}"),
                        _ => assert!(remedy(route, m).is_some() == matches!(route, Route::Cholesky | Route::Ldlt), "{route:?} {m}"),
                    }
                } else {
                    assert!(remedy(route, m).is_none());
                }
            }
        }
        assert!(refused > 300, "{refused}");
    }

    /// Every route starts at the identity, ends at the map, and makes no jump on the
    /// way; and a factor on its way out of the identity ends as itself.
    #[test]
    fn every_route_runs_from_the_identity_to_the_map_without_a_jump() {
        for m in samples().into_iter().step_by(9) {
            let m32 = m.as_mat3();
            for route in routes() {
                let steps = moving(route, m32.as_dmat3());
                let n = steps.len();
                assert_eq!(on_the_way(route, m32, 1.0), (m32, n - 1));
                let (start, stage) = on_the_way(route, m32, 0.0);
                assert!(stage == 0 && (start - Mat3::IDENTITY).to_cols_array().iter().all(|e| e.abs() < 1e-6), "{route:?} of {m}: starts at {start}");
                let fine = 100 * n;
                let scale = steps.iter().map(|s| size(s.m).max(1.0)).product::<f64>() as f32;
                let mut p = start;
                for i in 0..fine {
                    let q = on_the_way(route, m32, (i + 1) as f32 / fine as f32).0;
                    assert!(q.is_finite() && (q - p).to_cols_array().iter().all(|e| e.abs() < 0.12 * scale), "{route:?} of {m} jumps at {i} of {fine}: {p} to {q}");
                    p = q;
                }
                for s in &steps {
                    assert!(apart(part_way(s.m, 1.0), s.m) < 1e-9 * size(s.m).max(1.0) && apart(part_way(s.m, 0.0), DMat3::IDENTITY) < 1e-12, "{route:?} of {m}: {}", s.name);
                    // a factor that keeps space the right way out, and is no triangle
                    // and not symmetric, is never flat on its way
                    let plain = (s.m.x_axis.y == 0.0 && s.m.x_axis.z == 0.0 && s.m.y_axis.z == 0.0) || (s.m.y_axis.x == 0.0 && s.m.z_axis.x == 0.0 && s.m.z_axis.y == 0.0) || s.m == s.m.transpose();
                    if s.m.determinant() > 1e-6 && !plain {
                        assert!((1..20).all(|k| part_way(s.m, k as f64 / 20.0).determinant() > 0.0), "{}", s.m);
                    }
                }
            }
        }
    }

    /// What is said of a factor with its numbers is so.
    #[test]
    fn a_factors_numbers_are_its_own() {
        let axis = DVec3::new(1.0, 2.0, 2.0) / 3.0;
        assert_eq!(detail(maps3::turn(axis, 0.5)), format!("by {}° about the line along ${}$", num(0.5f64.to_degrees(), 1), tuple(&axis.to_array(), 2)));
        // a mirror "in the plane at right angles to" an arrow reverses that arrow and leaves the plane alone
        let mirror = maps3::mirror(axis);
        assert!((mirror * axis + axis).length() < 1e-12 && (mirror * axis.any_orthonormal_vector() - axis.any_orthonormal_vector()).length() < 1e-12);
        assert_eq!(detail(mirror), format!("in the plane at right angles to ${}$", tuple(&maps3::forward(axis).to_array(), 2)));
        assert_eq!(detail(DMat3::from_diagonal(DVec3::new(2.0, -0.5, 1.0))), "by $2.00$ along $x$, $−0.50$ along $y$ and $1.00$ along $z$");
        assert_eq!(detail(rows([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])), "");
        for m in samples().into_iter().take(40) {
            for route in routes() {
                for s in steps(route, m).unwrap_or_default() {
                    assert!(crate::headless::mathlint::lint("linmap3", &detail(s.m)).is_empty(), "{}", detail(s.m));
                    assert!(crate::headless::mathlint::lint("linmap3", s.what).is_empty() && crate::typeset::inspect(s.what).error.is_none(), "{}", s.what);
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
                assert!(crate::headless::mathlint::lint("linmap3", text).is_empty(), "{text}");
            }
        }
        assert_eq!(routes().count(), 13);
    }
}
