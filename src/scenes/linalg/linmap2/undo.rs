//! The undo layer: what lands where, what is lost, and how the map is undone.
//!
//! While the map can be undone: the two arrows that land on î and ĵ (the columns of
//! the inverse), and a target b on the plane after the map with the one input x that
//! lands on it, and the inputs that land within a small circle round b, which show
//! how much the inverse magnifies an error. When it cannot (the plane is squashed
//! onto a line): the line of inputs that all land on 0, the line everything lands on,
//! the lines beside the first, each landing on one point, the line across them along
//! which the part of an input that counts lies, and for a target on the line
//! everything lands on the whole line of inputs that land on it. Squashed onto a
//! point: everything lands on 0.
//!
//! As an option, the rows of the matrix as measurements: the first coordinate of A v
//! is (row 1)·v, so the inputs that land on each upright grid line of the plane after
//! the map lie on a line at right angles to row 1, and the lines for the grid lines
//! 1 apart are 1/|row 1| apart.

use super::eigen::{hold, own, path_in};
use super::*;

pub struct State {
    /// The point to be landed on.
    b: Vec2,
    /// Show the target and what lands on it.
    target: bool,
    /// The inputs that land within a small circle round the target.
    error: bool,
    /// The rows of the matrix as measurements: the lines of inputs that land on the
    /// grid lines of the plane after the map.
    rows: bool,
    /// The input v as last drawn, for the numbers.
    v: Vec2,
}

impl Default for State {
    fn default() -> Self {
        State { b: Vec2::new(-1.5, -1.0), target: true, error: true, rows: false, v: Vec2::new(1.0, 1.5) }
    }
}

/// The handle of the target (50); the batches of this layer's own (see `eigen::own`):
/// the two families of lines, the ellipse and the circle of the error, and the lines
/// of a squashed plane that each land on one point.
const HANDLE: u32 = 50;
const OWN: u8 = 8;
/// The radius of the circle of error round b (in the plane's units).
const ERROR: f32 = 0.25;
/// The condition numbers over which the error is faded in: below the first the
/// inverse magnifies little and there is nothing to see; it is all there by the second.
const NEARLY: [f64; 2] = [1.5, 2.5];

/// How much of the error picture is shown, for a map of this condition number.
fn error_shown(condition: f64) -> f32 {
    if condition.is_nan() {
        return 1.0;
    }
    ((condition - NEARLY[0]) / (NEARLY[1] - NEARLY[0])).max(0.0).min(1.0) as f32
}
/// The second family of lines, and the lines of a squashed plane, are dashed.
const DASH: LineStyle = LineStyle { width_scale: 1.0, intensity: 1.0, depth_bias: 2e-4, fade_power: 0.0, dash: 9.0, duty: 0.55, taper: 0.0, tint: [1.0; 4] };
/// The two families of lines and their rows: the first in the layer's cyan, the
/// second lighter.
const FIRST_ROW: Color = UNDO;
const SECOND_ROW: Color = Color::hex(0xA6E6FA);

/// The layer's own options: what each says, and what it does.
const OPT_TARGET: bench::Control = ("a target $b$, and what lands on it", "A point $b$ of the plane after the map, to drag, and the input $x$ that lands on it: the answer to $Ax = b$.");
const OPT_ERROR: bench::Control = (
    "how far an error in $b$ moves $x$",
    r"A small circle round $b$, and the inputs that land inside it: how far a small error in $b$ can move $x$. Drawn as the map comes near to squashing the plane: it fades in as $\sigma_1 / \sigma_2$ goes from 1.5 to 2.5.",
);
const OPT_ROWS: bench::Control = (
    "the rows as measurements",
    "The two rows of $A$ as arrows, and the lines of inputs that land on each grid line of the plane after the map. The first coordinate of $Av$ is the first row's dot product with $v$, the second coordinate the second row's.",
);

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("undo", |ui| {
        bench::option(ui, &mut state.target, OPT_TARGET);
        if state.target {
            bench::option(ui, &mut state.error, OPT_ERROR);
        }
        bench::option(ui, &mut state.rows, OPT_ROWS);
    });
}

/// What the layer's options do, written out (for the foot of the panel).
pub fn about(ui: &mut egui::Ui) {
    bench::about(ui, &[OPT_TARGET, OPT_ERROR, OPT_ROWS]);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (UNDO, r"cyan arrows: the inputs that land on $\hat\imath$ and on $\hat\jmath$, the columns of $A^{-1}$".to_string()),
        (UNDO, "cyan lines, when the plane is squashed onto a line: dashed, the inputs that all land on $0$; solid, the line everything lands on; faint and dashed, lines beside the first, each landing on one point (the dots); thin, the line across them, along which lies the part of an input that counts".to_string()),
    ];
    if state.target {
        key.push((UNDO, "the cyan dot $b$ (drag it), and $x$, the input that lands on it: the answer to $Ax = b$".to_string()));
        if state.error {
            key.push((UNDO, r"when the map nearly squashes the plane: the small cyan circle round $b$, and the ellipse round $x$ of the inputs that land in it, reaching $1/\sigma_2$ times the circle's radius from $x$: the most the inverse magnifies an error".to_string()));
        }
    }
    if state.rows {
        key.push((
            FIRST_ROW,
            r"the rows of $A$ as arrows, $r_1$ and $r_2$: the first coordinate of $Av$ is $r_1 \cdot v$, the second $r_2 \cdot v$. Solid, the inputs that land on each upright grid line (at right angles to $r_1$, $1/|r_1|$ apart)".to_string(),
        ));
        key.push((SECOND_ROW, r"dashed and lighter, the inputs that land on each level grid line (at right angles to $r_2$, $1/|r_2|$ apart); the line of each family through $0$ is the stronger".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Inverse:", r"the map $A^{-1}$ that takes every point back to where it came from: $A^{-1}A = I$. There is one exactly when $\det A \ne 0$.");
    ui::term(ui, "Null space:", "the inputs that land on $0$: only $0$ itself, unless the map squashes the plane, and then a whole line (or everything).");
    ui::term(ui, "Column space:", "everything the map can reach: all the plane, or the line it is squashed onto (the line along the columns).");
    ui::term(ui, "Row space:", "what the rows reach: all the plane, or, when the map squashes the plane onto a line, the line along the rows, at right angles to the null space. Only the part of an input along it decides where the input lands.");
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts2) {
    let degrees = |a: f64| format!("{:.1}°", a.to_degrees().rem_euclid(180.0));
    let b = state.b.as_dvec2();
    match facts.inverse() {
        Some(inverse) => {
            ui::equation(ui, &format!(r"A^{{-1}} = {}", bmatrix(&[[inverse.x_axis.x, inverse.y_axis.x], [inverse.x_axis.y, inverse.y_axis.y]], 2)));
            ui::readout(ui, r"$\det A^{-1} = 1 / \det A$", format!("${}$", num(1.0 / facts.det, 3)));
            ui::readout(ui, r"the most $A^{-1}$ stretches: $1 / \sigma_2$", format!("${}$", num(1.0 / facts.sigma[1], 3)));
            ui::note(ui, r"The inverse stretches most along $Av_2$, where the map's least stretched direction lands, and sends it back $1/\sigma_2$ times as long. As the map comes close to squashing the plane, undoing it magnifies without end.");
            if state.target {
                let x = inverse * b;
                ui::readout(ui, r"$b$, $x = A^{-1}b$", format!("${}, {}$", tuple(&[b.x, b.y], 2), tuple(&[x.x, x.y], 2)));
                if state.error {
                    ui::readout(ui, &format!(r"an error of ${}$ in $b$ moves $x$ up to", num(ERROR as f64, 2)), format!("${}$", num(ERROR as f64 / facts.sigma[1], 3)));
                    ui::note(ui, r"Measured against their sizes, an error in $b$ can grow in $x$ by as much as $\sigma_1 / \sigma_2$ times, the condition number, and no more.");
                }
            }
        }
        None if facts.rank == 1 => {
            ui::readout_colored(ui, "no inverse: the plane lands on the line at", degrees(facts.alpha), UNDO);
            ui::readout_colored(ui, "the inputs that land on $0$: the line at", degrees(facts.beta + std::f64::consts::FRAC_PI_2), UNDO);
            ui::readout(ui, "the part that counts lies along the line at", degrees(facts.beta));
            ui::note(ui, r"All the points of any line parallel to the dashed one land on a single point, and nothing can tell them apart afterwards. One dimension lost (the dashed line), one kept (the line everything lands on): $\dim \ker A + \rank A = 2$.");
            if state.target {
                let (reach, x) = nearest_answer(facts, b);
                if (reach - b).length() <= 1e-3 * b.length().max(1.0) {
                    ui::note(ui, &format!(r"$b$ is on the line everything lands on: a whole line of inputs lands on it, the shortest being ${}$.", tuple(&[x.x, x.y], 2)));
                } else {
                    ui::note(ui, &format!(r"Nothing lands on $b$: the nearest point that is landed on is ${}$, ${}$ from it.", tuple(&[reach.x, reach.y], 2), num((reach - b).length(), 3)));
                }
            }
        }
        None => ui::note(ui, "No inverse: every input lands on $0$."),
    }
    if state.rows {
        let (r1, r2) = (DVec2::new(facts.m.x_axis.x, facts.m.y_axis.x), DVec2::new(facts.m.x_axis.y, facts.m.y_axis.y));
        let v = state.v.as_dvec2();
        ui::readout(ui, r"$r_1 \cdot v$, $r_2 \cdot v$", format!("${}$", tuple(&[r1.dot(v), r2.dot(v)], 2)));
        ui::note(ui, r"The rows measure $v$: these two numbers are the coordinates of $Av$.");
    }
}

/// The answers to A x = b when the map squashes the plane onto a line: the point of
/// that line nearest to b (b itself, if b is on the line), and the one input nearest
/// to 0 that lands on that point. Every other answer is that input plus something
/// from the null space.
fn nearest_answer(facts: &Facts2, b: DVec2) -> (DVec2, DVec2) {
    let (u, v) = (facts.u()[0], facts.v()[0]);
    let reach = u * u.dot(b);
    (reach, v * (u.dot(b) / facts.sigma[0]))
}

/// The lines of the family of a row `r`: the inputs x with r·x = c, for the whole
/// numbers c that are a multiple of `stride` (the line through c r/|r|², along the
/// row turned a quarter), as their two ends `reach` either way, for `each` lines either
/// side of the one through 0. The stride is the least of 1, 2, 5, 10, ... for which
/// the lines are at least `apart` (plane units) apart, and their spread reaches
/// `reach`.
fn family(r: Vec2, each: i32, apart: f32, reach: f32) -> (i32, Vec<(i32, Vec2, Vec2)>) {
    let length = r.length();
    if !(length.is_finite() && length > 1e-6) {
        return (1, Vec::new());
    }
    let spacing = 1.0 / length;
    let mut stride = 1;
    for k in 0..12 {
        let s = [1, 2, 5][k % 3] * 10i32.pow(k as u32 / 3);
        stride = s;
        if s as f32 * spacing >= apart && (s * each) as f32 * spacing >= reach {
            break;
        }
    }
    let along = Vec2::new(-r.y, r.x) / length * reach;
    let lines = (-each..=each).map(|j| {
        let c = j * stride;
        let foot = r * (c as f32 / (length * length));
        (c, foot - along, foot + along)
    });
    (stride, lines.collect())
}

/// How far apart (along the line across them) the lines beside the null space are
/// drawn, for a map that stretches across them by `sigma`: so that the points they
/// land on are a unit apart, but the lines no closer than 0.35 and no further than 1.
fn beside_step(sigma: f32) -> f32 {
    if sigma.is_finite() && sigma > 0.0 {
        (1.0 / sigma).max(0.35).min(1.0)
    } else {
        1.0
    }
}

/// A straight line of a plane in batch `k` of this scene's own, as two points in every
/// frame (unseen, at the corner, when it is out of sight): `eidos motion` follows each.
#[allow(clippy::too_many_arguments)]
fn line_in(f: &mut Frame, pane: &Pane, k: u8, dashed: bool, split: bool, a: Vec2, b: Vec2, width: f32, color: Color) {
    let (from, to, color) = match (split, pane.cut(a, b)) {
        (false, _) if a.is_finite() && b.is_finite() => (pane.at(a), pane.at(b), color),
        (true, Some((p, q))) => (pane.at(p), pane.at(q), color),
        _ => (pane.at(pane.min), pane.at(pane.min), Color::CLEAR),
    };
    let batch = if dashed { f.dl.lines_with(LineKind::Blend, LineStyle { fade_power: 200.0 + k as f32, ..DASH }) } else { own(f, k) };
    batch.segment(from, to, width, color);
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, a, facts, wpp, split) = (cx.lay.inp, cx.lay.out, cx.a, cx.facts, cx.lay.wpp, cx.lay.split);
    state.v = cx.v;
    // (each batch of its own made in every frame, solid and dashed)
    hold(f, OWN..OWN + 1);
    hold(f, OWN + 2..OWN + 4);
    let corner = f.hud(Vec2::ZERO);
    for k in [OWN + 1, OWN + 4] {
        f.dl.lines_with(LineKind::Blend, LineStyle { fade_power: 200.0 + k as f32, ..DASH }).segment(corner, corner, 1.0, Color::CLEAR);
    }
    let inverse = facts.inverse().map(|m| m.as_mat2()).filter(|m| m.is_finite());
    // (far enough along a line to cross the plane in sight)
    let across = (inp.max - inp.min).length();

    if state.rows {
        // the rows as arrows, and the lines of inputs at right angles to each that land
        // on the grid lines: 1/|row| apart, or every so many of them where they would
        // crowd (40 either side of 0, reaching across what is in sight)
        let rows = [(Vec2::new(a.x_axis.x, a.y_axis.x), FIRST_ROW, "$r_1$"), (Vec2::new(a.x_axis.y, a.y_axis.y), SECOND_ROW, "$r_2$")];
        for (i, (r, color, name)) in rows.into_iter().enumerate() {
            let (_, lines) = family(r, 40, 7.0 * wpp, across);
            for (c, from, to) in lines {
                let (width, alpha) = if c == 0 { (1.4, 0.75) } else { (1.0, 0.3) };
                line_in(f, &inp, OWN + i as u8, i == 1, split, from, to, width, color.a(alpha));
            }
            if r.length_squared() > 1e-12 {
                cx.arrow(f, Plane::In, r, 2.0, color);
                cx.name(Plane::In, ("row", i), r, name, 14.0, color, r);
            }
        }
    }

    match (inverse, facts.rank) {
        (Some(back), _) => {
            // the inputs that land on î and on ĵ
            for (k, (e, name)) in [(Vec2::X, r"$A^{-1}\hat\imath$"), (Vec2::Y, r"$A^{-1}\hat\jmath$")].into_iter().enumerate() {
                let p = back * e;
                cx.arrow(f, Plane::In, p, 1.8, UNDO);
                cx.name(Plane::In, ("inverse", k), p, name, 13.0, UNDO, p);
            }
        }
        (None, 1) => {
            let (kernel, image, counts) = (facts.v()[1].as_vec2(), facts.u()[0].as_vec2(), facts.v()[0].as_vec2());
            inp.through(f, Vec2::ZERO, kernel, 2.0, UNDO, true);
            out.through(f, Vec2::ZERO, image, 1.6, UNDO.a(0.8), false);
            inp.through(f, Vec2::ZERO, counts, 1.0, UNDO.a(0.5), false);
            cx.busy(f, Plane::In, -kernel * across, kernel * across);
            cx.busy(f, Plane::In, -counts * across, counts * across);
            cx.busy(f, Plane::Out, -image * across, image * across);
            // the lines beside the dashed one, each landing on one point: spaced so that
            // their points are about a unit apart, where that keeps them in sight
            let step = beside_step(facts.sigma[0] as f32);
            let lands = (facts.u()[0] * facts.sigma[0]).as_vec2() * step;
            for c in [-2.0f32, -1.0, 1.0, 2.0] {
                let foot = counts * (c * step);
                line_in(f, &inp, OWN + 4, true, split, foot - kernel * across, foot + kernel * across, 1.0, UNDO.a(0.4));
                out.dot(f, lands * c, 6.0, UNDO.a(0.8));
            }
            // (named well along each line, clear of the middle, on whichever side of it
            // reaches less far towards the edge of its plane)
            let along = 200.0 * wpp;
            let inward = |pane: &Pane, p: Vec2, d: Vec2| {
                let middle = (pane.min + pane.max) * 0.5;
                if (p + d - middle).length() <= (p - d - middle).length() {
                    p + d
                } else {
                    p - d
                }
            };
            let side = |d: Vec2| Vec2::new(-d.y, d.x);
            cx.name(Plane::In, "kernel", inward(&inp, Vec2::ZERO, kernel * along), "these all land on $0$", 12.5, UNDO, side(kernel));
            // (the line everything lands on is named on the side of 0 away from the
            // columns and A v, which all lie along it, if that side is in sight)
            let crowd = (a.x_axis + a.y_axis + a * cx.v).dot(image);
            let empty = if crowd > 0.0 { -image * along } else { image * along };
            let named = if out.sees(empty) { empty } else { -empty };
            cx.name(Plane::Out, "image", named, "everything lands on this line", 12.5, UNDO, -side(image));
            cx.name(Plane::In, "beside", inward(&inp, counts * (2.0 * step), kernel * along), "each line beside it lands on one dot", 12.5, UNDO.a(0.85), counts);
            cx.name(Plane::In, "counts", inward(&inp, Vec2::ZERO, counts * along * 1.3), "only the part along this line counts", 12.5, UNDO.a(0.85), side(counts));
        }
        _ => {
            // (said a little way off 0, where the names of everything that lands there are)
            cx.name(Plane::Out, "nothing", Vec2::new(1.0, -1.0) * (110.0 * wpp), "every input lands on $0$: nothing can be undone", 12.5, UNDO, Vec2::new(1.0, -1.0));
        }
    }

    if state.target {
        let mut b = state.b;
        if out.drag(f, HANDLE, &mut b, UNDO) {
            state.b = b;
        }
        let b = state.b;
        cx.name(Plane::Out, "target", b, "$b$", 15.0, UNDO, b);
        match (inverse, facts.rank) {
            (Some(back), _) => {
                let x = back * b;
                inp.dashed(f, Vec2::ZERO, x, 1.4, UNDO.a(0.8));
                inp.dot(f, x, 8.0, UNDO);
                cx.name(Plane::In, "answer", x, "$x = A^{-1}b$", 13.5, UNDO, x);
                let shown = if state.error { error_shown(facts.condition()) } else { 0.0 };
                if shown > 0.0 {
                    // a circle round b, and the inputs that land in it: round x, as far
                    // out as 1/σ₂ times the circle's radius
                    let (circle, ellipse) = error_shapes(back, b);
                    path_in(f, &out, OWN + 2, split, &circle, 1.2, UNDO.a(0.8 * shown));
                    path_in(f, &inp, OWN + 3, split, &ellipse, 1.6, UNDO.a(shown));
                    for pair in ellipse.iter().step_by(4).collect::<Vec<_>>().windows(2) {
                        cx.busy(f, Plane::In, *pair[0], *pair[1]);
                    }
                    // (named at whichever end of it is in sight, the nearer to 0 first)
                    let reach = facts.v()[1].as_vec2() * (ERROR / facts.sigma[1] as f32);
                    let mut ends = [x + reach, x - reach];
                    ends.sort_by(|p, q| p.length().total_cmp(&q.length()));
                    let far = ends.into_iter().find(|p| inp.sees(*p)).unwrap_or(x);
                    if shown >= 0.5 {
                        let text = format!(r"these land within ${}$ of $b$: up to ${}$ from $x$", num(ERROR as f64, 2), num(ERROR as f64 / facts.sigma[1], 2));
                        cx.name(Plane::In, "error", far, text, 12.5, UNDO.a(shown), if far == x { reach } else { far - x });
                    }
                }
            }
            (None, 1) => {
                let (reach, x) = nearest_answer(&facts, b.as_dvec2());
                let (reach, x, kernel) = (reach.as_vec2(), x.as_vec2(), facts.v()[1].as_vec2());
                if (reach - b).length() <= 4.0 * wpp {
                    // b is on the line everything lands on: a whole line of inputs lands on it
                    inp.through(f, x, kernel, 1.6, UNDO, false);
                    inp.dot(f, x, 7.0, UNDO);
                    cx.name(Plane::In, "answer", x, "all of these land on $b$", 12.5, UNDO, x);
                } else {
                    // b is off it: nothing lands on b; the nearest point that is landed on
                    out.dashed(f, b, reach, 1.2, UNDO.a(0.8));
                    out.dot(f, reach, 6.0, UNDO.a(0.8));
                    cx.name(Plane::Out, "nearest", reach, "nothing lands on $b$: this is as near as it gets", 12.5, UNDO, reach - b);
                }
            }
            _ => {
                if b.length() <= 4.0 * wpp {
                    cx.name(Plane::In, "answer", Vec2::new(0.0, -60.0 * wpp), "every input lands on $b = 0$", 12.5, UNDO, Vec2::new(0.0, -1.0));
                } else {
                    out.dashed(f, b, Vec2::ZERO, 1.2, UNDO.a(0.8));
                    cx.name(Plane::Out, "nearest", b * 0.5, "nothing lands on $b$", 12.5, UNDO, Vec2::new(-b.y, b.x));
                }
            }
        }
    }
}

/// The circle of error round b and the ellipse of the inputs that land in it (the
/// inverse taking each point of the circle back), as closed curves.
fn error_shapes(back: Mat2, b: Vec2) -> (Vec<Vec2>, Vec<Vec2>) {
    const ROUND: usize = 72;
    let circle: Vec<Vec2> = (0..=ROUND).map(|i| b + Vec2::from_angle(i as f32 / ROUND as f32 * TAU) * ERROR).collect();
    let ellipse = circle.iter().map(|p| back * *p).collect();
    (circle, ellipse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::rows;

    fn random(rng: &mut Rng, spread: f64) -> DMat2 {
        rows(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64, rng.normal() as f64) * spread
    }

    /// A squashed plane: the nearest point reached is on the line everything lands
    /// on, at right angles from b; the input given lands on it, and so does that
    /// input plus anything from the null space; and it is the shortest such input.
    /// The lines beside the dashed one each land on one dot, σ₁ apart, and only the
    /// part of an input along the thin line counts. The dimensions add up to 2.
    #[test]
    fn a_squashed_plane_reaches_the_nearest_point_from_a_whole_line_of_inputs() {
        let mut rng = Rng::new(43);
        let mut squashed = 0;
        for _ in 0..200 {
            let m = Kind2::Singular.nearest(random(&mut rng, 1.0));
            let facts = Facts2::of(m);
            if facts.rank != 1 {
                continue;
            }
            squashed += 1;
            let b = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0;
            let (reach, x) = nearest_answer(&facts, b);
            let (image, kernel, counts) = (facts.u()[0], facts.v()[1], facts.v()[0]);
            assert!(reach.perp_dot(image).abs() < 1e-9 && (b - reach).dot(image).abs() < 1e-9);
            assert!((m * x - reach).length() < 1e-9 && (m * kernel).length() < 1e-9, "{m}");
            for s in [-2.0, 0.7, 3.0] {
                assert!((m * (x + kernel * s) - reach).length() < 1e-9 && (x + kernel * s).length() >= x.length() - 1e-12);
            }
            // a target on the line: it is reached itself
            let on = image * 1.7;
            assert!((nearest_answer(&facts, on).0 - on).length() < 1e-9);
            // each line beside the dashed one lands on its dot, the dots σ₁ apart
            for c in [-2.0, -1.0, 1.0, 2.0] {
                for s in [-3.0, 0.0, 2.5] {
                    assert!((m * (counts * c + kernel * s) - image * (facts.sigma[0] * c)).length() < 1e-9);
                }
            }
            // drawn a step apart, their dots σ₁ times as far apart
            let step = beside_step(facts.sigma[0] as f32) as f64;
            assert!((0.35 - 1e-6..=1.0 + 1e-6).contains(&step) && ((m * (counts * step)).length() - facts.sigma[0] * step).abs() < 1e-9);
            // only the part along the thin line counts
            let p = DVec2::new(rng.normal() as f64, rng.normal() as f64);
            assert!((m * p - m * (counts * counts.dot(p))).length() < 1e-9);
            // a null space of one dimension and a rank of one: 2
            assert!(kernel.length() > 0.5 && facts.rank + 1 == 2);
        }
        assert!(squashed > 100);
        // everything onto a point: rank 0, and every input in the null space
        let zero = Facts2::of(DMat2::ZERO);
        assert!(zero.rank == 0 && zero.inverse().is_none());
        // with the plane kept: rank 2, the null space only 0, and 0 + 2 is 2 again
        let kept = Facts2::of(rows(1.5, -0.5, 0.5, 1.2));
        assert!(kept.rank == 2 && kept.inverse().is_some());
    }

    /// The families of "rows as measurements" are what the key says: their lines land
    /// on the grid lines of the plane after the map, they lie at right angles to their
    /// row, 1/|row| apart (or a whole number of times that, where they would crowd),
    /// and the rows measure v: r₁·v and r₂·v are the coordinates of Av.
    #[test]
    fn the_rows_count_across_the_lines_that_land_on_the_grid() {
        let mut rng = Rng::new(51);
        for i in 0..200 {
            let m = (random(&mut rng, if i % 4 == 0 { 40.0 } else { 1.3 })).as_mat2();
            let rows = [Vec2::new(m.x_axis.x, m.y_axis.x), Vec2::new(m.x_axis.y, m.y_axis.y)];
            for (k, r) in rows.into_iter().enumerate() {
                let (stride, lines) = family(r, 40, 0.06, 8.0);
                assert_eq!(lines.len(), 81);
                let scale = r.length().max(1.0) * 10.0;
                for (c, from, to) in &lines {
                    for t in [0.0, 0.3, 1.0] {
                        let p = from.lerp(*to, t);
                        // it lands on the grid line x = c (or y = c)
                        assert!(((m * p)[k] - *c as f32).abs() < 1e-3 * scale, "{m} row {k}: {} for {c}", (m * p)[k]);
                    }
                    assert!((to - from).dot(r).abs() < 1e-3 * (to - from).length() * r.length());
                }
                // neighbours are stride / |r| apart, far enough apart and reaching far enough
                let gap = (lines[41].1 - lines[40].1).dot(r) / r.length();
                assert!((gap - stride as f32 / r.length()).abs() < 1e-4 * gap.max(1.0) && gap >= 0.06 - 1e-6 && gap * 40.0 >= 8.0 - 1e-3, "{gap}");
                // r·v is that coordinate of Av
                let v = Vec2::new(rng.normal(), rng.normal());
                assert!((r.dot(v) - (m * v)[k]).abs() < 1e-4 * scale);
            }
        }
        // the scene's own matrix: one line a unit apart along each grid line
        let (stride, lines) = family(Vec2::new(1.5, -0.5), 40, 0.06, 8.0);
        assert!(stride == 1 && (lines[41].1 - lines[40].1).length() > 0.0);
        assert!(family(Vec2::ZERO, 40, 0.06, 8.0).1.is_empty());
    }

    /// The error shapes: every point of the ellipse lands on the circle round b, and
    /// the ellipse reaches out from x as far as the circle's radius over σ₂, and no
    /// further; the farthest point is along v₂. And what the note says of the
    /// condition number: an error in b, measured against b, grows in x, measured
    /// against x, by at most σ₁/σ₂ times, and by that much for some b and some error.
    #[test]
    fn an_error_in_b_grows_in_x_by_up_to_one_over_sigma_two() {
        let mut rng = Rng::new(52);
        for _ in 0..200 {
            let m = random(&mut rng, 1.3);
            let facts = Facts2::of(m);
            let Some(back) = facts.inverse() else { continue };
            if facts.condition() > 200.0 {
                continue;
            }
            let b = Vec2::new(rng.normal(), rng.normal());
            let (circle, ellipse) = error_shapes(back.as_mat2(), b);
            let x = back.as_mat2() * b;
            // (the extremes of the ellipse itself, finely sampled: the drawn polygon's
            // corners may fall either side of them)
            let reach: Vec<f32> = (0..3600).map(|i| (back.as_mat2() * (Vec2::from_angle(i as f32 * 0.1_f32.to_radians()) * ERROR)).length()).collect();
            let far = reach.iter().copied().fold(0.0f32, f32::max);
            let near = reach.iter().copied().fold(f32::MAX, f32::min);
            assert!(ellipse.iter().all(|p| (*p - x).length() <= far * 1.0001 + 1e-5));
            let (most, least) = (ERROR / facts.sigma[1] as f32, ERROR / facts.sigma[0] as f32);
            // no point of it further than ε/σ₂ or nearer than ε/σ₁, and those two reached
            // by the points of the circle along u₂ and u₁
            assert!(far <= most * 1.0001 + 1e-4 && near >= least * 0.9999 - 1e-4, "{m}: {far} {most}, {near} {least}");
            let at = |u: DVec2| (back * (u * ERROR as f64)).length() as f32;
            assert!((at(facts.u()[1]) - most).abs() < 1e-4 * most.max(1.0) && (at(facts.u()[0]) - least).abs() < 1e-5, "{m}");
            for (p, q) in circle.iter().zip(&ellipse) {
                assert!(((m.as_mat2() * *q) - *p).length() < 1e-3 && ((*p - b).length() - ERROR).abs() < 1e-5);
            }
            // shown as the map comes near to squashing the plane, from nothing to all
            let shown = error_shown(facts.condition());
            assert!((0.0..=1.0).contains(&shown) && (facts.condition() > NEARLY[0] || shown == 0.0) && (facts.condition() < NEARLY[1] || shown == 1.0));
            // the inverse's most is 1/σ₂, along A v₂ (= σ₂ u₂)
            let u2 = facts.u()[1];
            assert!(((back * u2).length() - 1.0 / facts.sigma[1]).abs() < 1e-9 * (1.0 / facts.sigma[1]).max(1.0));
            // the condition number bounds how an error grows, measured against the sizes
            let kappa = facts.condition();
            for _ in 0..20 {
                let (b, e) = (DVec2::new(rng.normal() as f64, rng.normal() as f64), DVec2::new(rng.normal() as f64, rng.normal() as f64) * 1e-3);
                let grows = ((back * e).length() / (back * b).length()) / (e.length() / b.length());
                assert!(grows <= kappa * (1.0 + 1e-9), "{m}: {grows} > {kappa}");
            }
            let (b, e) = (facts.u()[0], facts.u()[1] * 1e-3);
            let grows = ((back * e).length() / (back * b).length()) / (e.length() / b.length());
            assert!((grows - kappa).abs() < 1e-6 * kappa, "{m}");
        }
    }
}
