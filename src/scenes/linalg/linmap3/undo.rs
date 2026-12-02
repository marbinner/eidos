//! The undo layer: what lands where, what is lost, and how the map is undone.
//!
//! While the map can be undone: the three arrows that land on e₁, e₂ and e₃ (the
//! columns of the inverse), a target b with the one input x that lands on it, and, as
//! the map comes near to squashing space, the inputs that land within a small ball
//! round b: a long thin stretched ball round x, which shows how much the inverse
//! magnifies an error. When it cannot: the line (or the plane) of inputs that all
//! land on 0; the plane (or the line) everything lands on; lines (or planes) beside the
//! first, each landing on one point; the plane (or the line) across them in which the
//! part of an input that counts lies; and for a target the nearest point that is
//! landed on, with the inputs that land there. Squashed onto a point: everything lands
//! on 0.
//!
//! As an option, the rows of the matrix as measurements: each coordinate of A v is its
//! row's dot product with v, so the inputs that land with, say, first coordinate 1 are
//! a plane at right angles to the first row, 1/|row| from 0.

use super::eigen::{dashed_loop, fan, hold, own_path};
use super::stretch::{glass, outline};
use super::*;

pub struct State {
    /// The point to be landed on.
    b: Vec3,
    /// Show the target and what lands on it.
    target: bool,
    /// The inputs that land within a small ball round the target.
    error: bool,
    /// The rows of the matrix as arrows, and the plane of inputs one of them measures
    /// as 1.
    rows: bool,
    /// Which row's plane.
    row: usize,
    /// The input v as last drawn, for the numbers.
    v: Vec3,
    /// The singular directions as last drawn, v₁, v₂, v₃ and u₁, u₂, u₃, each pointing
    /// the way it did (see [`steady`]).
    drawn: Option<([DVec3; 3], [DVec3; 3])>,
}

impl Default for State {
    fn default() -> Self {
        State { b: Vec3::new(1.5, -1.0, 1.2), target: true, error: true, rows: false, row: 0, v: Vec3::new(1.0, 1.4, 0.8), drawn: None }
    }
}

/// The handle of the target.
const HANDLE: u32 = 30;
/// The batches of this layer's own (see `eigen::own`): the outlines of the two balls
/// of error; for space squashed onto a plane, the circle of the part that counts and
/// the rim of the plane everything lands on; onto a line, the rims of the planes
/// beside the one that lands on 0, and the rim of the plane that lands on b.
const OWN: u8 = 8;
const BATCHES: u8 = 5;
/// The radius of the ball of error round b.
const ERROR: f32 = 0.25;
/// The condition numbers over which the error is faded in: below the first the
/// inverse magnifies little and there is nothing to see; it is all there by the second.
const NEARLY: [f64; 2] = [1.5, 2.5];
/// How near (logical pixels, on the picture) a dragged target must come to the nearest
/// point the map reaches to be put on it.
const SNAP: f32 = 8.0;
/// How far along a line of inputs it is drawn either way.
const REACH: f32 = 6.0;
/// The rows not chosen, lighter.
const OTHER_ROW: Color = Color::hex(0xA6E6FA);

/// How much of the error picture is shown, for a map of this condition number.
fn error_shown(condition: f64) -> f32 {
    if condition.is_nan() {
        return 1.0;
    }
    ((condition - NEARLY[0]) / (NEARLY[1] - NEARLY[0])).max(0.0).min(1.0) as f32
}

const ROWS: [&str; 3] = ["$r_1$", "$r_2$", "$r_3$"];

/// The layer's own options: what each says, and what it does.
const OPT_TARGET: bench::Control = ("a target $b$, and what lands on it", "A point $b$ of space after the map, to drag, and the input $x$ that lands on it: the answer to $Ax = b$.");
const OPT_ERROR: bench::Control = (
    "how far an error in $b$ moves $x$",
    r"A small ball round $b$, and the inputs that land inside it: how far a small error in $b$ can move $x$. Drawn as the map comes near to squashing space: it fades in as $\sigma_1 / \sigma_3$ goes from 1.5 to 2.5.",
);
const OPT_ROWS: bench::Control = (
    "the rows as measurements",
    "The three rows of $A$ as arrows. Each coordinate of $Av$ is its row's dot product with $v$, so the inputs that land with that coordinate 1 are a plane at right angles to the row: drawn for the row chosen.",
);

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("undo", |ui| {
        bench::option(ui, &mut state.target, OPT_TARGET);
        if state.target {
            bench::option(ui, &mut state.error, OPT_ERROR);
        }
        bench::option(ui, &mut state.rows, OPT_ROWS);
        if state.rows {
            ui::choice(ui, &["row 1", "row 2", "row 3"], &mut state.row);
        }
    });
}

/// What the layer's options do, written out (for the foot of the panel).
pub fn about(ui: &mut egui::Ui) {
    bench::about(ui, &[OPT_TARGET, OPT_ERROR, OPT_ROWS]);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (UNDO, "cyan arrows: the inputs that land on $e_1$, $e_2$ and $e_3$, the columns of $A^{-1}$".to_string()),
        (
            UNDO,
            "cyan, when space is squashed: dashed (or the sheet with the dashed rim), the inputs that all land on $0$; solid (or the sheet), what everything lands on; faint, lines (or planes) beside the first, each landing on one point (the dots); thin, the plane (or line) across them, in which lies the part of an input that counts".to_string(),
        ),
    ];
    if state.target {
        key.push((UNDO, "the cyan dot $b$ (drag it), and $x$, the input that lands on it: the answer to $Ax = b$. Where nothing lands on $b$, the dashed line from it to the nearest point that is landed on runs at right angles to everything landed on".to_string()));
        if state.error {
            key.push((UNDO, r"when the map nearly squashes space: the small cyan ball round $b$, and the long ball round $x$ of the inputs that land in it, reaching $1/\sigma_3$ times the small ball's radius from $x$: the most the inverse magnifies an error".to_string()));
        }
    }
    if state.rows {
        key.push((
            UNDO,
            r"the rows of $A$ as arrows, $r_1$, $r_2$, $r_3$: the first coordinate of $Av$ is $r_1 \cdot v$, and so on. The sheet: the inputs that land with the chosen coordinate $1$, a plane at right angles to that row, $1/|r|$ from $0$ (the dashed line)".to_string(),
        ));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Inverse:", r"the map $A^{-1}$ that takes every point back to where it came from: $A^{-1}A = I$. There is one exactly when $\det A \ne 0$.");
    ui::term(ui, "Null space:", "the inputs that land on $0$: only $0$ itself, unless the map squashes space, and then a line, a plane or everything.");
    ui::term(ui, "Column space:", "everything the map can reach: all of space, or the plane or the line it is squashed onto. Its dimension is the rank, and the null space's dimension is 3 less the rank.");
    ui::term(ui, "Row space:", "what the rows reach: the inputs at right angles to the null space. Only the part of an input in it decides where the input lands.");
    ui::term(ui, "Left null space:", r"the directions at right angles to everything the map reaches (the null space of $A^\top$). Where nothing lands on $b$, $b$ less the nearest point that is landed on lies in it.");
}

/// A direction, written.
fn direction(d: DVec3) -> String {
    format!("${}$", tuple(&[d.x, d.y, d.z], 2))
}

/// What the numbers say of an error, for a map that can be undone.
const CONDITION: &str = r"Measured against their sizes, an error in $b$ can grow in $x$ by as much as $\sigma_1 / \sigma_3$ times, the condition number, and no more.";

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts3) {
    let b = state.b.as_dvec3();
    match (facts.inverse(), facts.rank) {
        (Some(i), _) => {
            ui::equation(ui, &format!(r"A^{{-1}} = {}", bmatrix(&[[i.x_axis.x, i.y_axis.x, i.z_axis.x], [i.x_axis.y, i.y_axis.y, i.z_axis.y], [i.x_axis.z, i.y_axis.z, i.z_axis.z]], 2)));
            ui::readout(ui, r"$\det A^{-1} = 1 / \det A$", format!("${}$", num(1.0 / facts.det, 3)));
            ui::readout(ui, r"the most $A^{-1}$ stretches: $1 / \sigma_3$", format!("${}$", num(1.0 / facts.sigma[2], 3)));
            ui::note(ui, r"The inverse stretches most along $Av_3$, where the map's least stretched direction lands, and sends it back $1/\sigma_3$ times as long. As the map comes close to squashing space flat, undoing it magnifies without end.");
            if state.target {
                let x = i * b;
                ui::readout(ui, r"$b$, $x = A^{-1}b$", format!("${}, {}$", tuple(&[b.x, b.y, b.z], 2), tuple(&[x.x, x.y, x.z], 2)));
                if state.error {
                    ui::readout(ui, &format!(r"an error of ${}$ in $b$ moves $x$ up to", num(ERROR as f64, 2)), format!("${}$", num(ERROR as f64 / facts.sigma[2], 3)));
                    ui::note(ui, CONDITION);
                }
            }
        }
        (None, rank @ (1 | 2)) => {
            if rank == 2 {
                ui::readout_colored(ui, "no inverse: space lands on the plane at right angles to", direction(facts.u.col(2)), UNDO);
                ui::readout_colored(ui, "the inputs that land on $0$: the line along", direction(facts.v.col(2)), UNDO);
                ui::readout(ui, "the row space, the part that counts: the plane at right angles to", direction(facts.v.col(2)));
                ui::readout(ui, "the left null space: the line along", direction(facts.u.col(2)));
            } else {
                ui::readout_colored(ui, "no inverse: space lands on the line along", direction(facts.u.col(0)), UNDO);
                ui::readout_colored(ui, "the inputs that land on $0$: the plane at right angles to", direction(facts.v.col(0)), UNDO);
                ui::readout(ui, "the row space, the part that counts: the line along", direction(facts.v.col(0)));
                ui::readout(ui, "the left null space: the plane at right angles to", direction(facts.u.col(0)));
            }
            ui::note(ui, lost_note(rank));
            if state.target {
                let (reach, x) = nearest_answer(facts, b);
                if (reach - b).length() <= 1e-4 * b.length().max(1.0) {
                    let all = if rank == 2 { "line" } else { "plane" };
                    ui::note(ui, &format!(r"$b$ is landed on: a whole {all} of inputs lands on it, the shortest being ${}$.", tuple(&[x.x, x.y, x.z], 2)));
                } else {
                    ui::note(ui, &format!(r"Nothing lands on $b$: the nearest point that is landed on is ${}$, ${}$ from it.", tuple(&[reach.x, reach.y, reach.z], 2), num((reach - b).length(), 3)));
                }
            }
        }
        _ => ui::note(ui, "No inverse: every input lands on $0$."),
    }
    if state.rows {
        let m = facts.m;
        let v = state.v.as_dvec3();
        let dots: Vec<f64> = (0..3).map(|k| row_of(m, k).dot(v)).collect();
        ui::readout(ui, r"$r_1 \cdot v$, $r_2 \cdot v$, $r_3 \cdot v$", format!("${}$", tuple(&dots, 2)));
        ui::note(ui, r"The rows measure $v$: these three numbers are the coordinates of $Av$.");
    }
}

/// What the numbers say of a map that squashes space onto a plane (rank 2) or a line.
fn lost_note(rank: usize) -> &'static str {
    if rank == 2 {
        r"All the points of any line parallel to the dashed one land on a single point, and nothing can tell them apart afterwards. One dimension lost (the dashed line), two kept (the plane everything lands on): $\dim \ker A + \rank A = 3$."
    } else {
        r"All the points of any plane parallel to the sheet land on a single point, and nothing can tell them apart afterwards. Two dimensions lost (the sheet), one kept (the line everything lands on): $\dim \ker A + \rank A = 3$."
    }
}

/// Row `k` of `m`.
fn row_of(m: DMat3, k: usize) -> DVec3 {
    m.row(k)
}

/// For a map that squashes space: the point it reaches nearest to `b` (`b` itself, if it
/// reaches `b`), and the input nearest to 0 that lands there. Every other input that
/// lands there is that one plus something from the null space.
fn nearest_answer(facts: &Facts3, b: DVec3) -> (DVec3, DVec3) {
    let mut reach = DVec3::ZERO;
    let mut x = DVec3::ZERO;
    for k in 0..facts.rank {
        let along = facts.u.col(k).dot(b);
        reach += facts.u.col(k) * along;
        x += facts.v.col(k) * (along / facts.sigma[k]);
    }
    (reach, x)
}

/// How far apart the lines (or planes) beside the null space are drawn along a
/// direction the map stretches by `sigma`: so that the points they land on are a unit
/// apart, but no closer together than 0.35 and no further than 1.
fn beside_step(sigma: f32) -> f32 {
    if sigma.is_finite() && sigma > 0.0 {
        (1.0 / sigma).max(0.35).min(1.0)
    } else {
        1.0
    }
}

/// The singular directions `v` and `u` (columns) made to point the way those drawn
/// `before` did, so that nothing drawn along them flips to the other side of 0 from one
/// frame to the next (an SVD settles each only up to its sign, and `maps3::forward`
/// turns one round where two of its numbers pass each other in size). Each uₖ is
/// turned with its vₖ while the map stretches vₖ (Avₖ = σₖuₖ), and on its own after.
fn steady(before: Option<([DVec3; 3], [DVec3; 3])>, v: DMat3, u: DMat3, rank: usize) -> ([DVec3; 3], [DVec3; 3]) {
    let (mut v, mut u) = ([v.col(0), v.col(1), v.col(2)], [u.col(0), u.col(1), u.col(2)]);
    if let Some((was_v, was_u)) = before {
        for k in 0..3 {
            if v[k].dot(was_v[k]) < 0.0 {
                v[k] = -v[k];
                if k < rank {
                    u[k] = -u[k];
                }
            }
            if k >= rank && u[k].dot(was_u[k]) < 0.0 {
                u[k] = -u[k];
            }
        }
    }
    (v, u)
}

/// Two arrows of length 1 at right angles spanning the plane of `p` and `q`, the same
/// whichever two of its arrows those are (see `maps3::plane_frame`).
fn frame_of(p: DVec3, q: DVec3) -> (Vec3, Vec3) {
    let [a, b] = maps3::plane_frame(p, q);
    (a.as_vec3(), b.as_vec3())
}

/// The circle of radius `r` round `centre` in the plane of the unit arrows `p` and `q`.
fn circle(centre: Vec3, p: Vec3, q: Vec3, r: f32) -> Vec<Vec3> {
    ring(p, q).into_iter().map(|x| centre + x * r).collect()
}

/// A piece of a plane as a faint disc of radius `r` round `centre` in the plane of the
/// unit arrows `p` and `q`, with its rim solid or (`dashed`) dashed: fewer lines than a
/// sheet with a grid on it, where much else is drawn.
#[allow(clippy::too_many_arguments)]
fn disc(f: &mut Frame, k: u8, space: Space, centre: Vec3, p: Vec3, q: Vec3, r: f32, dashed: bool, color: Color) {
    let rim = circle(centre, p, q, r);
    fan(f, space, &rim, color.a(0.035));
    if dashed {
        // (dashed evenly on the picture: as many dashes as its length there takes)
        space.dashed_path(f, rim, 1.4, color);
    } else {
        own_path(f, k, space, &rim, 1.4, color.a(0.8));
    }
}

/// The point of the rim of a disc of radius `r` round 0 at right angles to `n` that is
/// highest on the picture: where its name goes.
fn top_of(f: &Frame, n: Vec3, r: f32) -> Vec3 {
    let up = f.cam.up - n * f.cam.up.dot(n);
    up.try_normalize().unwrap_or_else(|| n.any_orthonormal_vector()) * r
}

/// Is the point `p` of a space in sight on the picture? (A name is not written for a
/// point that has gone out of sight: as the map comes close to squashing space, what
/// the inverse gives races away.)
fn in_sight(f: &Frame, space: Space, p: Vec3) -> bool {
    let view = f.view_size();
    on_screen(f, space.at(p)).is_some_and(|s| s.x >= 0.0 && s.y >= 0.0 && s.x <= view.x && s.y <= view.y)
}

/// A point a few pixels from 0 on the picture of a space, down and to the right: where
/// to say something of what has landed on 0.
fn off_zero(f: &Frame, pixels: f32) -> Vec3 {
    let wpp = f.cam.world_per_px(f.cam.target()) * f.px;
    (f.cam.right - f.cam.up).normalize_or_zero() * pixels * wpp
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    hold(f, OWN..OWN + BATCHES);
    state.v = cx.v;
    let (facts, a, was, now) = (cx.facts.clone(), cx.a, cx.was, cx.now);
    let inverse = facts.inverse().map(|m| m.as_mat3()).filter(|m| m.is_finite());
    let (dv, du) = steady(state.drawn, facts.v, facts.u, facts.rank);
    state.drawn = Some((dv, du));
    let (v, u) = (dv.map(|d| d.as_vec3()), du.map(|d| d.as_vec3()));
    let sigma = facts.sigma.map(|s| s as f32);

    if state.rows {
        draw_rows(state, f, cx);
    }

    match (inverse, facts.rank) {
        (Some(back), _) => {
            for k in 0..3 {
                let p = back.col(k);
                cx.arrow(f, was, p, 1.8, UNDO);
                if in_sight(f, was, p) {
                    cx.name(("inverse", k), was, p, format!("$A^{{-1}}e_{}$", k + 1), 13.0, UNDO);
                }
            }
        }
        (None, 2) => {
            // a line lands on 0; everything lands on a plane; each line beside the first
            // lands on one point; the part of an input that counts lies in the plane
            // at right angles to that line
            let kernel = v[2];
            was.dashed(f, -kernel * REACH, kernel * REACH, 2.0, UNDO);
            cx.busy(f, was, -kernel * 2.5, kernel * 2.5);
            let (p, q) = frame_of(du[0], du[1]);
            disc(f, OWN + 3, now, Vec3::ZERO, p, q, 2.4, false, UNDO);
            let mut feet = Vec::new();
            for (k, c) in [(0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0)] {
                let foot = v[k] * (c * beside_step(sigma[k]));
                was.dashed(f, foot - kernel * REACH, foot + kernel * REACH, 1.0, UNDO.a(0.4));
                now.dot(f, a * foot, 6.0, UNDO.a(0.8));
                feet.push(foot);
            }
            let radius = 1.6;
            let (p, q) = frame_of(dv[0], dv[1]);
            own_path(f, OWN + 2, was, &circle(Vec3::ZERO, p, q, radius), 1.0, UNDO.a(0.5));
            cx.name("kernel", was, kernel * 1.8, "these all land on $0$", 12.5, UNDO);
            cx.name("image", now, top_of(f, u[2], 2.0), "everything lands on this plane", 12.5, UNDO);
            cx.name("beside", was, feet[1] + kernel * 2.2, "each line beside it lands on one dot", 12.5, UNDO.a(0.85));
            cx.name("counts", was, -top_of(f, kernel, radius), "only the part in this plane counts", 12.5, UNDO.a(0.85));
        }
        (None, 1) => {
            // a plane lands on 0; everything lands on a line; each plane beside the first
            // lands on one point; the part of an input that counts lies along the line
            // at right angles to that plane
            let (counts, image) = (v[0], u[0]);
            let (p, q) = frame_of(dv[1], dv[2]);
            disc(f, OWN + 2, was, Vec3::ZERO, p, q, 2.2, true, UNDO);
            now.line(f, -image * REACH, image * REACH, 1.8, UNDO);
            was.line(f, -counts * REACH, counts * REACH, 1.0, UNDO.a(0.5));
            cx.busy(f, now, -image * 2.5, image * 2.5);
            cx.busy(f, was, -counts * 2.5, counts * 2.5);
            let step = beside_step(sigma[0]);
            for c in [-2.0, -1.0, 1.0, 2.0] {
                let foot = counts * (c * step);
                dashed_loop(f, OWN + 3, was, &circle(foot, p, q, 1.2), 32, 1.0, UNDO.a(0.4));
                now.dot(f, a * foot, 6.0, UNDO.a(0.8));
            }
            cx.name("kernel", was, top_of(f, counts, 1.9), "these all land on $0$", 12.5, UNDO);
            cx.name("image", now, -image * 2.6, "everything lands on this line", 12.5, UNDO);
            cx.name("beside", was, counts * (2.0 * step) + top_of(f, counts, 1.2), "each plane beside it lands on one dot", 12.5, UNDO.a(0.85));
            cx.name("counts", was, counts * 2.8, "only the part along this line counts", 12.5, UNDO.a(0.85));
        }
        _ => {
            // (said a little way off 0, where the names of everything that lands there are)
            cx.name("nothing", now, off_zero(f, 110.0), "every input lands on $0$: nothing can be undone", 12.5, UNDO);
        }
    }

    if state.target {
        let mut b = state.b;
        if now.drag(f, HANDLE, &mut b, UNDO) {
            // A target dragged to within a few pixels of the nearest point the map reaches,
            // as the picture shows them, is put on it (so that the inputs landing on it
            // can be shown): then the target moves only towards or away from the eye, or
            // by those few pixels. (Space squashed onto a plane, looked at face on, is
            // all reached.)
            let reach = match (inverse, facts.rank) {
                (Some(_), _) => b.as_dvec3(),
                (None, 0) => DVec3::ZERO,
                _ => nearest_answer(&facts, b.as_dvec3()).0,
            }
            .as_vec3();
            let apart = match (on_screen(f, now.at(b)), on_screen(f, now.at(reach))) {
                (Some(p), Some(q)) => (p - q).length(),
                _ => f32::MAX,
            };
            state.b = if apart <= SNAP { reach } else { b };
        }
        let b = state.b;
        cx.name("target", now, b, "$b$", 15.0, UNDO);
        match (inverse, facts.rank) {
            (Some(back), _) => {
                let x = back * b;
                was.dashed(f, Vec3::ZERO, x, 1.4, UNDO.a(0.8));
                was.dot(f, x, 8.0, UNDO);
                if in_sight(f, was, x) {
                    cx.name("answer", was, x, "$x = A^{-1}b$", 13.5, UNDO);
                }
                let shown = if state.error { error_shown(facts.condition()) } else { 0.0 };
                draw_error(f, cx, &facts, dv, back, b, shown);
            }
            (None, 1 | 2) => {
                let (reach, x) = nearest_answer(&facts, b.as_dvec3());
                let (reach, x) = (reach.as_vec3(), x.as_vec3());
                if (reach - b).length() <= 1e-4 * b.length().max(1.0) {
                    // b is landed on: by a whole line of inputs (or a whole plane of them)
                    if facts.rank == 2 {
                        was.line(f, x - v[2] * REACH, x + v[2] * REACH, 1.6, UNDO);
                    } else {
                        let (p, q) = frame_of(dv[1], dv[2]);
                        disc(f, OWN + 4, was, x, p, q, 1.6, false, UNDO);
                    }
                    was.dot(f, x, 7.0, UNDO);
                    cx.name("answer", was, x, "all of these land on $b$", 12.5, UNDO);
                } else {
                    now.dashed(f, b, reach, 1.2, UNDO.a(0.8));
                    now.dot(f, reach, 6.0, UNDO.a(0.8));
                    cx.name("nearest", now, reach, "nothing lands on $b$: this is as near as it gets", 12.5, UNDO);
                }
            }
            _ => {
                if b.length() <= 1e-4 {
                    cx.name("answer", was, -off_zero(f, 60.0), "every input lands on $b = 0$", 12.5, UNDO);
                } else {
                    now.dashed(f, b, Vec3::ZERO, 1.2, UNDO.a(0.8));
                    cx.name("nearest", now, b * 0.5, "nothing lands on $b$", 12.5, UNDO);
                }
            }
        }
    }
}

/// The ball of error round b, and the inputs that land in it: the stretched ball round
/// x that the inverse takes it to, reaching 1/σ₃ times the radius from x, along v₃ (as
/// see-through solids with their outlines). `shown` is how much of it is drawn (none
/// at 0); `frame` is v₁, v₂, v₃ as drawn.
#[allow(clippy::too_many_arguments)]
fn draw_error(f: &mut Frame, cx: &mut Cx, facts: &Facts3, frame: [DVec3; 3], back: Mat3, b: Vec3, shown: f32) {
    let x = back * b;
    let (round, long) = (Space { shift: cx.now.shift + b, ..cx.now }, Space { shift: cx.was.shift + x, ..cx.was });
    let (small, inputs) = (Mat3::IDENTITY * ERROR, back * ERROR);
    // (the outlines in every frame, unseen when the error is not shown, so that the
    // batches keep their points)
    let ink = |alpha: f32| UNDO.a(alpha * shown);
    own_path(f, OWN, round, &outline(f, round, small).unwrap_or_default(), 1.2, ink(0.8));
    own_path(f, OWN + 1, long, &outline(f, long, inputs).unwrap_or_default(), 1.5, ink(1.0));
    if shown <= 0.0 {
        return;
    }
    glass(f, round, small.as_dmat3(), frame, ink(0.12));
    glass(f, long, inputs.as_dmat3(), frame, ink(0.14));
    // the long ball's farthest reach from x, along v₃, named at one end
    let reach = frame[2].as_vec3() * (ERROR / facts.sigma[2] as f32);
    cx.busy(f, cx.was, x - reach, x + reach);
    let far = x + reach;
    if shown >= 0.5 && in_sight(f, cx.was, far) {
        let text = format!(r"these land within ${}$ of $b$: up to ${}$ from $x$", num(ERROR as f64, 2), num(ERROR as f64 / facts.sigma[2], 2));
        cx.name("error", cx.was, far, text, 12.5, UNDO.a(shown));
    }
}

/// The rows as arrows before the map, and the plane of inputs that the chosen row
/// measures as 1: at right angles to it, 1/|row| from 0.
fn draw_rows(state: &State, f: &mut Frame, cx: &mut Cx) {
    let (m, was) = (cx.facts.m, cx.was);
    for k in 0..3 {
        let r = row_of(m, k).as_vec3();
        let color = if k == state.row { UNDO } else { OTHER_ROW.a(0.7) };
        if r.length_squared() > 1e-12 && r.is_finite() {
            cx.arrow(f, was, r, if k == state.row { 2.0 } else { 1.4 }, color);
            cx.name(("row", k), was, r, ROWS[k], 14.0, color);
        }
    }
    let k = state.row.min(2);
    match measured_plane(row_of(m, k)) {
        Some((foot, p, q)) => {
            let (foot, p, q) = (foot.as_vec3(), p.as_vec3(), q.as_vec3());
            let n = foot.normalize_or_zero();
            was.plane(f, foot, p, q, 1.4, UNDO);
            was.dashed(f, Vec3::ZERO, foot, 1.2, UNDO.a(0.8));
            cx.name("measured", was, foot + top_of(f, n, 1.4), format!("these land with $(Ax)_{} = 1$", k + 1), 12.5, UNDO);
        }
        None => cx.name("measured", was, off_zero(f, 90.0), format!(r"row ${}$ is $0$: every input lands with $(Ax)_{} = 0$", k + 1, k + 1), 12.5, UNDO),
    }
}

/// The plane of inputs x with r · x = 1: the point of it nearest to 0 (r / |r|², 1/|r|
/// from 0 along r), and two arrows of length 1 at right angles along it. None for a row
/// that is 0 (or all but), which measures every input as 0.
fn measured_plane(r: DVec3) -> Option<(DVec3, DVec3, DVec3)> {
    let length = r.length();
    if !(length.is_finite() && length > 1e-6) {
        return None;
    }
    let n = r / length;
    let a = n.any_orthonormal_vector();
    let [p, q] = maps3::plane_frame(a, n.cross(a));
    Some((r / (length * length), p, q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::{apart, size};

    fn random(rng: &mut Rng, spread: f64) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * spread))
    }

    fn arrow(rng: &mut Rng) -> DVec3 {
        DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64)
    }

    /// A squashed space: the nearest point reached is reached, at right angles from b
    /// (b less it lies in the left null space); the input given lands on it, as does
    /// that input plus anything from the null space, and it is the shortest such input.
    /// The lines (or planes) beside the null space each land on one dot, and only the
    /// part of an input in the row space counts. The dimensions add up to 3.
    #[test]
    fn a_squashed_space_reaches_the_nearest_point_from_many_inputs() {
        let mut rng = Rng::new(83);
        for trial in 0..200 {
            let any = random(&mut rng, 1.0);
            let flat = Kind3::Singular.nearest(any);
            // (every other one squashed further, onto a line)
            let m = if trial % 2 == 0 { flat } else { maps3::outer(flat.col(0), any.col(1)) };
            let facts = Facts3::of(m);
            let rank = facts.rank;
            assert_eq!(rank, if trial % 2 == 0 { 2 } else { 1 }, "{m}");
            let b = arrow(&mut rng) * 2.0;
            let (reach, x) = nearest_answer(&facts, b);
            assert!((m * x - reach).length() < 1e-8, "{m}");
            // b − reach is at right angles to everything the map reaches: the columns
            for k in 0..3 {
                assert!((b - reach).dot(m.col(k)).abs() < 1e-8);
            }
            // and nothing nearer is reached
            for _ in 0..20 {
                assert!((m * arrow(&mut rng) - b).length() >= (reach - b).length() - 1e-9);
            }
            // what lands on 0, added to x, still lands on reach, and is no shorter
            for k in rank..3 {
                let null = facts.v.col(k);
                assert!((m * null).length() < 1e-8 && (m * (x + null * 1.7) - reach).length() < 1e-8 && (x + null * 1.7).length() >= x.length());
            }
            let on = m * DVec3::new(0.3, -0.8, 0.5);
            assert!((nearest_answer(&facts, on).0 - on).length() < 1e-8);
            // each line (or plane) beside the null space lands on its dot: a foot in the
            // row space plus anything from the null space lands where the foot does
            for k in 0..rank {
                for c in [-2.0, -1.0, 1.0, 2.0] {
                    let foot = facts.v.col(k) * (c * beside_step(facts.sigma[k] as f32) as f64);
                    for _ in 0..5 {
                        let along = (rank..3).fold(DVec3::ZERO, |s, j| s + facts.v.col(j) * rng.normal() as f64 * 3.0);
                        assert!((m * (foot + along) - m * foot).length() < 1e-8);
                    }
                    // (the dots about a unit apart, where that keeps the feet in sight)
                    let step = beside_step(facts.sigma[k] as f32) as f64;
                    assert!((0.35 - 1e-6..=1.0 + 1e-6).contains(&step) && ((m * facts.v.col(k)).length() * step - (facts.sigma[k] * step)).abs() < 1e-9);
                }
            }
            // only the part of an input in the row space counts
            let p = arrow(&mut rng);
            let part = (0..rank).fold(DVec3::ZERO, |s, k| s + facts.v.col(k) * facts.v.col(k).dot(p));
            assert!((m * p - m * part).length() < 1e-8);
            // what the readouts say: space lands on the plane at right angles to u₃ (or on
            // the line along u₁), and nothing lands along the left null space; the inputs
            // at right angles to v₁ (or along v₃) land on 0
            let x = arrow(&mut rng);
            if rank == 2 {
                let (n, k) = (facts.u.col(2), facts.v.col(2));
                assert!((m * x).dot(n).abs() < 1e-9 * x.length() && (m.transpose() * n).length() < 1e-9 && (m * k).length() < 1e-9, "{m}");
            } else {
                let (onto, across) = (facts.u.col(0), facts.v.col(0));
                assert!((m * x).cross(onto).length() < 1e-9 * x.length() * size(m) && (m * (x - across * across.dot(x))).length() < 1e-9 * x.length(), "{m}");
                for k in 1..3 {
                    assert!((m.transpose() * facts.u.col(k)).length() < 1e-9 && facts.u.col(k).dot(onto).abs() < 1e-9);
                }
            }
            // the dimensions: null space and rank add up to 3
            assert_eq!((0..3).filter(|k| facts.sigma[*k] <= 1e-9 * size(m).max(1.0)).count() + rank, 3, "{m}");
            assert!(crate::typeset::inspect(lost_note(rank)).error.is_none());
        }
        // everything onto a point: rank 0, no inverse
        let zero = Facts3::of(DMat3::ZERO);
        assert!(zero.rank == 0 && zero.inverse().is_none() && nearest_answer(&zero, DVec3::ONE) == (DVec3::ZERO, DVec3::ZERO));
    }

    /// The directions drawn keep their sides from one frame to the next, uₖ turned with
    /// vₖ while the map stretches vₖ (so that A vₖ = σₖ uₖ still), and on its own after.
    #[test]
    fn the_directions_drawn_keep_their_sides() {
        let mut rng = Rng::new(86);
        for i in 0..200 {
            let m = if i % 2 == 0 { Kind3::Singular.nearest(random(&mut rng, 1.0)) } else { random(&mut rng, 1.0) };
            let facts = Facts3::of(m);
            let flips = [rng.below(2), rng.below(2), rng.below(2)].map(|b| if b == 0 { 1.0 } else { -1.0 });
            let before = ([0, 1, 2].map(|k| facts.v.col(k) * flips[k]), [0, 1, 2].map(|k| facts.u.col(k) * -flips[k]));
            let (v, u) = steady(Some(before), facts.v, facts.u, facts.rank);
            for k in 0..3 {
                assert!(v[k].dot(before.0[k]) > 0.0);
                assert!((m * v[k] - u[k] * facts.sigma[k]).length() < 1e-9, "{m}");
                if k >= facts.rank {
                    assert!(u[k].dot(before.1[k]) > 0.0);
                }
            }
        }
        assert_eq!(steady(None, DMat3::IDENTITY, DMat3::IDENTITY, 3), ([DVec3::X, DVec3::Y, DVec3::Z], [DVec3::X, DVec3::Y, DVec3::Z]));
    }

    /// The ball of error: every point of the long ball lands within the small ball round
    /// b; its farthest reach from x is the radius over σ₃, along v₃, and no point of
    /// it is farther; and what the note says of the condition number: an error in b,
    /// against b, grows in x, against x, by at most σ₁/σ₃ times, and by that much for
    /// some b and some error. The inverse's most is 1/σ₃, along A v₃.
    #[test]
    fn an_error_in_b_grows_in_x_by_up_to_one_over_sigma_three() {
        let mut rng = Rng::new(84);
        let mut done = 0;
        for _ in 0..300 {
            let m = random(&mut rng, 1.3);
            let facts = Facts3::of(m);
            let Some(back) = facts.inverse() else { continue };
            if facts.condition() > 300.0 {
                continue;
            }
            done += 1;
            let e = ERROR as f64;
            let reach = |d: DVec3| (back * (d.normalize() * e)).length();
            let most = e / facts.sigma[2];
            assert!((reach(facts.u.col(2)) - most).abs() < 1e-9 * most.max(1.0), "{m}");
            assert!((back * facts.u.col(2) * e - facts.v.col(2) * most).length() < 1e-9 * most.max(1.0) || (back * facts.u.col(2) * e + facts.v.col(2) * most).length() < 1e-9 * most.max(1.0));
            for _ in 0..200 {
                let d = arrow(&mut rng);
                assert!(reach(d) <= most * (1.0 + 1e-9) && reach(d) >= e / facts.sigma[0] * (1.0 - 1e-9));
                // the long ball's point back * (e d) lands on the small ball's point e d
                assert!((m * (back * (d.normalize() * e)) - d.normalize() * e).length() < 1e-9);
            }
            assert!(((back * facts.u.col(2)).length() - 1.0 / facts.sigma[2]).abs() < 1e-9 * (1.0 / facts.sigma[2]).max(1.0));
            let kappa = facts.condition();
            for _ in 0..20 {
                let (b, err) = (arrow(&mut rng), arrow(&mut rng) * 1e-3);
                let grows = ((back * err).length() / (back * b).length()) / (err.length() / b.length());
                assert!(grows <= kappa * (1.0 + 1e-9), "{m}: {grows} > {kappa}");
            }
            let (b, err) = (facts.u.col(0), facts.u.col(2) * 1e-3);
            let grows = ((back * err).length() / (back * b).length()) / (err.length() / b.length());
            assert!((grows - kappa).abs() < 1e-6 * kappa, "{m}");
            let shown = error_shown(kappa);
            assert!((0.0..=1.0).contains(&shown) && (kappa > NEARLY[0] || shown == 0.0) && (kappa < NEARLY[1] || shown == 1.0));
        }
        assert!(done > 250);
        assert!(crate::typeset::inspect(CONDITION).error.is_none());
    }

    /// The rows as measurements: the plane drawn for a row is the inputs that land with
    /// that coordinate 1, at right angles to the row and 1/|row| from 0; and the rows
    /// measure v, their dot products with it being the coordinates of A v.
    #[test]
    fn the_rows_measure_the_inputs() {
        let mut rng = Rng::new(85);
        for i in 0..200 {
            let m = random(&mut rng, if i % 4 == 0 { 40.0 } else { 1.3 });
            for k in 0..3 {
                let r = row_of(m, k);
                assert!((r - DVec3::new(m.x_axis[k], m.y_axis[k], m.z_axis[k])).length() == 0.0);
                let (foot, p, q) = measured_plane(r).unwrap();
                assert!((foot.length() - 1.0 / r.length()).abs() < 1e-9 && foot.cross(r).length() < 1e-9 * r.length());
                assert!(p.dot(r).abs() < 1e-9 * r.length() && q.dot(r).abs() < 1e-9 * r.length() && p.dot(q).abs() < 1e-12);
                for (s, t) in [(0.0, 0.0), (1.3, -0.4), (-2.0, 2.0)] {
                    assert!(((m * (foot + p * s + q * t))[k] - 1.0).abs() < 1e-9 * size(m).max(1.0));
                }
                let v = arrow(&mut rng);
                assert!((r.dot(v) - (m * v)[k]).abs() < 1e-9 * size(m).max(1.0) * v.length().max(1.0));
            }
        }
        assert!(measured_plane(DVec3::ZERO).is_none());
        // the same plane from one frame to the next however the row is scaled
        let (r, s) = (DVec3::new(0.3, -1.2, 0.7), DVec3::new(0.3, -1.2, 0.7) * 2.5);
        let ((_, p1, q1), (_, p2, q2)) = (measured_plane(r).unwrap(), measured_plane(s).unwrap());
        assert!(apart(DMat3::from_cols(p1, q1, DVec3::ZERO), DMat3::from_cols(p2, q2, DVec3::ZERO)) < 1e-12);
        for (_, text) in key(&State { rows: true, ..Default::default() }) {
            assert!(crate::typeset::inspect(&text).error.is_none(), "{text}");
        }
    }
}
