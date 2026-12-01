//! The eigenvector layer: the lines through 0 that the map sends onto themselves.
//!
//! Each such line is drawn dashed, with the unit arrow along it before the map and the
//! arrow it lands as, λ times as long (and turned round if λ is negative). A map may
//! have two such lines, one, every line, or none. With none, the eigenvalues are a
//! complex pair re ± i·im, and the map is a turn with a scaling as seen in a slanted
//! frame: it sends a family of ellipses round 0 onto one another, each onto |λ| times
//! itself, sliding every point the same share of the way round. One of them is drawn
//! (the one through v) with where it lands.
//!
//! While there are two lines, the tip of each landed arrow can be dragged: the matrix
//! is then built from the lines and the eigenvalues, the visitor's way round. A chart
//! in the corner places the matrix by its trace and determinant, which settle which of
//! these cases it is.

use super::*;

pub struct State {
    /// The input v split into its parts along the two lines.
    split_v: bool,
    /// The chart of trace and determinant.
    chart: bool,
    /// The tips of the landed arrows can be dragged.
    handles: bool,
    /// The two lines as last drawn, in the order of their handles and pointing the way
    /// they were drawn: so that a handle stays with its line when the eigenvalues pass
    /// each other, and an arrow does not flip to the other side of 0 when the line
    /// passes upright (the eigenvectors are only settled up to their sign).
    slots: Option<[DVec2; 2]>,
    /// A tip being dragged.
    held: Option<Held>,
    /// The chart's dot is being dragged: the map as it was when it was taken hold of.
    dot_held: Option<Mat2>,
}

impl Default for State {
    fn default() -> Self {
        State { split_v: false, chart: true, handles: true, slots: None, held: None, dot_held: None }
    }
}

/// The tip of a landed arrow, while it is dragged.
#[derive(Clone, Copy, Debug)]
struct Held {
    /// Whose handle it is.
    slot: usize,
    /// The other line and its eigenvalue, as they were when the drag began: they stay.
    other: (DVec2, f64),
    /// The dragged line as last set (which way round it points).
    line: DVec2,
    /// Where the tip was last put.
    at: Vec2,
}

/// Handles of this layer: 40 and 41, one for each line.
const HANDLE: u32 = 40;
/// How far (logical pixels) a tip must be from the scene's own handles to be offered:
/// where one lands on a column's tip (as it does for a diagonal matrix), the column's
/// handle is the one to have.
const CLEAR: f32 = 14.0;
/// The least angle a dragged line may come to the other one (degrees).
const APART: f64 = 3.0;
/// Below this angle between the two lines (degrees), the numbers say they are closing up.
const CLOSING: f64 = 20.0;

/// The layer's own options: what each says, and what it does.
const OPT_HANDLES: bench::Control = (
    "drag the eigenvectors themselves",
    r"Drag the tip of a landed orange arrow: its direction turns that line, its length sets that $\lambda$. The other line and its $\lambda$ stay, and the matrix follows.",
);
const OPT_CHART: bench::Control =
    ("chart: by trace and determinant", "Where this matrix is by its trace (across) and its determinant (up). Above the curve its eigenvalues are a complex pair; below it they are two real numbers; on it, one number twice. The dot can be dragged: many matrices have a given trace and determinant, and the map goes to the one of them nearest to what it was when you took hold of the dot.");
const OPT_SPLIT: bench::Control = (
    "split $v$ along the eigenvector lines",
    r"$v$ as a part along each eigenvector line, and $Av$ as each part times its $\lambda$: along its eigenvector lines the map is only a scaling. (When there are two such lines.)",
);

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("eigen", |ui| {
        bench::option(ui, &mut state.handles, OPT_HANDLES);
        bench::option(ui, &mut state.chart, OPT_CHART);
        bench::option(ui, &mut state.split_v, OPT_SPLIT);
    });
}

/// What the layer's options do, written out (for the foot of the panel).
pub fn about(ui: &mut egui::Ui) {
    bench::about(ui, &[OPT_HANDLES, OPT_CHART, OPT_SPLIT]);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![(EIGEN, r"orange, dashed: the eigenvector lines; on each, the arrow of length 1 (thin) and where it lands, $\lambda$ times as long".to_string())];
    if state.handles {
        key.push((EIGEN, r"the orange dot at the tip of a landed arrow: drag it to turn that line and change its $\lambda$; the other line and its $\lambda$ stay".to_string()));
    }
    key.push((
        EIGEN,
        r"orange ellipses, when there is no eigenvector line (a complex pair): dashed, the ellipse through $v$ (or, with $v$ near $0$, through the dot further out along its line); solid, where it lands, $|\lambda|$ times as large. The curved arrow, from $|\lambda|$ times the point followed (the small dot: $v$ itself, unless $v$ is near $0$) to where that point lands, is how far round the map slides every point: the same share of the way round for all of them".to_string(),
    ));
    if state.chart {
        key.push((
            EIGEN,
            r"the chart: every matrix by its trace (across) and determinant (up), the dot being $A$. Above the parabola $\det A = (\tr A)^2/4$ a complex pair, on it one eigenvalue twice, below it two real eigenvalues: of one sign above $\det A = 0$, of opposite signs below".to_string(),
        ));
    }
    if state.split_v {
        key.push((EIGEN, r"orange, thin: $v$ as a part along each line, and $Av$ as each part times its $\lambda$".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Eigenvector:", r"an arrow $e$, not $0$, that the map keeps on its own line: $Ae = \lambda e$. The factor $\lambda$ is its eigenvalue (negative: the arrow is turned round; $0$: it lands on $0$).");
    ui::term(ui, "Characteristic polynomial:", r"$\lambda^2 - (\tr A)\lambda + \det A$. Its two roots are the eigenvalues: two real numbers, one number twice, or a complex pair.");
    ui::term(ui, "Complex pair:", r"eigenvalues $a \pm bi$ with $b \ne 0$. No line through $0$ stays on itself; in a slanted frame, in which a family of ellipses round $0$ are circles, the map is a turn by $\arg\lambda$ and a scaling by $|\lambda|$.");
    ui::term(ui, "Defective:", "a matrix with one eigenvalue twice and only one line of eigenvectors. Its two lines have closed up into one: there are not two lines for the map to scale along.");
}

/// An angle of a line through 0, in degrees from 0 up to 180.
fn line_degrees(d: DVec2) -> String {
    format!("{:.1}°", d.y.atan2(d.x).to_degrees().rem_euclid(180.0))
}

/// The angle between two lines through 0 along `a` and `b`, in degrees (0 to 90).
fn between(a: DVec2, b: DVec2) -> f64 {
    a.perp_dot(b).abs().atan2(a.dot(b).abs()).to_degrees()
}

/// An eigenvector pointing the way its arrow is drawn (the picture keeps each arrow on
/// its side from frame to frame, and an eigenvector is settled only up to its sign).
fn as_drawn(state: &State, e: DVec2) -> DVec2 {
    match state.slots {
        Some(was) => {
            let like = if e.dot(was[0]).abs() >= e.dot(was[1]).abs() { was[0] } else { was[1] };
            if e.dot(like) < 0.0 {
                -e
            } else {
                e
            }
        }
        None => e,
    }
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts2, v: DVec2) {
    match facts.eigen {
        Eigen2::Two { l, v: e } => {
            let e = e.map(|e| as_drawn(state, e));
            ui::readout_colored(ui, r"eigenvalues $\lambda_1$, $\lambda_2$", format!("${}, {}$", num(l[0], 3), num(l[1], 3)), EIGEN);
            ui::readout(ui, "eigenvectors $e_1$, $e_2$", format!("${}, {}$", tuple(&[e[0].x, e[0].y], 2), tuple(&[e[1].x, e[1].y], 2)));
            ui::readout(ui, "their lines are at", format!("{}, {}", line_degrees(e[0]), line_degrees(e[1])));
            let apart = between(e[0], e[1]);
            ui::readout(ui, "angle between the lines", format!("{apart:.1}°"));
            if apart < CLOSING {
                ui::note(
                    ui,
                    &format!(
                        "The lines are closing up. Where they meet, the map has one eigenvalue twice and a single eigenvector line: it is defective. The nearest such matrix is ${}$ away.",
                        num(Kind2::Defective.off(facts.m), 3)
                    ),
                );
            }
            // v as so much of each eigenvector
            let basis = DMat2::from_cols(e[0], e[1]);
            if basis.determinant().abs() > 1e-9 {
                let c = basis.inverse() * v;
                ui::readout(ui, "$v = c_1 e_1 + c_2 e_2$ with $c_1$, $c_2$", format!("${}, {}$", num(c.x, 3), num(c.y, 3)));
                ui::note(ui, r"So $Av = \lambda_1 c_1 e_1 + \lambda_2 c_2 e_2$: along its eigenvector lines the map does nothing but scale.");
            }
        }
        Eigen2::One { l, v: e } => {
            let e = as_drawn(state, e);
            ui::readout_colored(ui, r"eigenvalue $\lambda$ (twice)", format!("${}$", num(l, 3)), EIGEN);
            ui::readout(ui, "eigenvector $e$", format!("${}$", tuple(&[e.x, e.y], 3)));
            ui::readout(ui, "its one line is at", line_degrees(e));
            ui::note(ui, "One eigenvalue twice, and a single eigenvector line: the matrix is defective. Moved a little, it has two lines close together, or none (a complex pair).");
        }
        Eigen2::Every { l } => {
            ui::readout_colored(ui, r"eigenvalue $\lambda$ (twice)", format!("${}$", num(l, 3)), EIGEN);
            ui::note(ui, "Every line through $0$ stays on itself: every arrow is an eigenvector.");
        }
        Eigen2::Pair { re, im } => {
            ui::readout_colored(ui, r"eigenvalues $\lambda$", format!(r"${} \pm {}i$", num(re, 3), num(im, 3)), EIGEN);
            ui::readout(ui, r"$|\lambda|$, $\arg\lambda$", format!("${}$, {:.1}°", num(re.hypot(im), 3), im.atan2(re).to_degrees()));
            let way = if facts.parts.r > 0.0 { "anticlockwise" } else { "clockwise" };
            ui::note(
                ui,
                &format!(
                    r"A complex pair: no line through $0$ stays on itself. In the slanted frame of the orange ellipses the map is a turn by {:.1}° and a scaling by ${}$: each ellipse lands on ${}$ times itself, every point moved {way} ${}$ of the way round (by the area it sweeps). $|\lambda|^2 = \det A$.",
                    im.atan2(re).to_degrees(),
                    num(re.hypot(im), 3),
                    num(re.hypot(im), 3),
                    num(share_round(re, im), 3)
                ),
            );
        }
    }
    ui::readout(ui, "characteristic polynomial", format!(r"$\lambda^2 {} {}\lambda {} {}$", if facts.trace > 0.0 { "-" } else { "+" }, num(facts.trace.abs(), 3), if facts.det < 0.0 { "-" } else { "+" }, num(facts.det.abs(), 3)));
    ui::readout(ui, r"$(\tr A)^2 - 4 \det A$", format!("${}$", num(facts.disc, 3)));
    ui::note(ui, "That last number decides the case: positive, two eigenvector lines; zero, one (or every line); negative, none.");
}

// ----- the lines and their handles --------------------------------------------------------

/// Two lines (unit arrows `now`) in the order and with the signs that carry on from the
/// lines `before`: for each place in the order, which of `now` it is and the arrow
/// along it pointing the way the one before it did.
pub(super) fn follow(before: Option<[DVec2; 2]>, now: [DVec2; 2]) -> ([usize; 2], [DVec2; 2]) {
    let Some(was) = before else { return ([0, 1], now) };
    let order = if now[0].dot(was[0]).abs() + now[1].dot(was[1]).abs() >= now[0].dot(was[1]).abs() + now[1].dot(was[0]).abs() { [0, 1] } else { [1, 0] };
    let signed = |k: usize, j: usize| if now[k].dot(was[j]) < 0.0 { -now[k] } else { now[k] };
    (order, [signed(order[0], 0), signed(order[1], 1)])
}

/// The matrix with eigenvector lines along `e` and eigenvalues `l`, if the lines are at
/// least [`APART`] apart.
fn with_eigen(e: [DVec2; 2], l: [f64; 2]) -> Option<DMat2> {
    let basis = DMat2::from_cols(e[0].normalize_or_zero(), e[1].normalize_or_zero());
    // (refused also where the lines are not numbers)
    if basis.determinant().abs().partial_cmp(&APART.to_radians().sin()) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let m = basis * DMat2::from_diagonal(DVec2::new(l[0], l[1])) * basis.inverse();
    m.is_finite().then_some(m)
}

/// The matrix a dragged tip asks for: the dragged line through `p`, with the eigenvalue
/// that puts its landed arrow's tip at `p` (pointing on from the line as it was), the
/// other line and eigenvalue as they were. None if the lines would come too close, or
/// the matrix is not one the scene can hold.
fn dragged(held: &Held, p: DVec2) -> Option<(DMat2, DVec2)> {
    let line = match p.try_normalize() {
        Some(d) if d.dot(held.line) < 0.0 => -d,
        Some(d) => d,
        None => held.line,
    };
    let m = with_eigen([line, held.other.0], [p.dot(line), held.other.1])?;
    m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX as f64).then_some((m, line))
}

/// Is a tip at `p` (on the plane after the map) clear of the scene's own handles: the
/// columns' tips, and the inputs and where they land?
pub(super) fn clear_of_handles(cx: &Cx, p: Vec2) -> bool {
    let a = cx.a;
    let mut others = vec![a.x_axis, a.y_axis, a * cx.v];
    if let Some(w) = cx.w {
        others.push(a * w);
    }
    // (on top of each other, the planes share their handles too)
    if !cx.lay.split {
        others.push(cx.v);
        others.extend(cx.w);
    }
    let wpp = cx.lay.wpp.max(1e-9);
    others.iter().all(|q| (p - *q).length() / wpp >= CLEAR)
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, facts, split) = (cx.lay.inp, cx.lay.out, cx.facts, cx.lay.split);
    hold(f, OWN..OWN + 4);
    if !f.ptr.down || !cx.settled || !state.handles {
        state.held = None;
    }
    // the lines, each with its slot (its handle), the arrow along it and its eigenvalue
    let lines: Vec<(usize, DVec2, f64, String)> = match facts.eigen {
        Eigen2::Two { l, v } => {
            let (order, dirs) = follow(state.slots, v);
            state.slots = Some(dirs);
            (0..2).map(|j| (j, dirs[j], l[order[j]], format!(r"$\lambda_{} = {}$", order[j] + 1, num(l[order[j]], 2)))).collect()
        }
        Eigen2::One { l, v } => {
            let e = as_drawn(state, v);
            vec![(0, e, l, format!(r"$\lambda = {}$ (twice)", num(l, 2)))]
        }
        Eigen2::Every { .. } | Eigen2::Pair { .. } => {
            state.slots = None;
            Vec::new()
        }
    };
    // (far enough along a line to cross the whole plane)
    let across = (out.max - out.min).length();
    for (slot, e, l, name) in &lines {
        let e = e.as_vec2();
        let landed = e * *l as f32;
        out.through(f, Vec2::ZERO, e, 1.6, EIGEN.a(0.85), true);
        cx.busy(f, Plane::Out, -e * across, e * across);
        if split {
            inp.through(f, Vec2::ZERO, e, 1.3, EIGEN.a(0.6), true);
        }
        // the arrow of length 1 along the line, and where it lands
        inp.arrow(f, Vec2::ZERO, e, 1.4, EIGEN.a(0.75));
        cx.arrow(f, Plane::Out, landed, 2.5, EIGEN);
        cx.name(Plane::Out, ("eigen", *slot), landed, name.as_str(), 13.0, EIGEN, if landed.length_squared() > 1e-6 { landed } else { e });
    }
    if let Eigen2::Every { l } = facts.eigen {
        // every line stays on itself: a few of them, faint
        for k in 0..4 {
            let d = Vec2::from_angle(k as f32 * PI / 4.0 + PI / 8.0);
            out.through(f, Vec2::ZERO, d, 1.1, EIGEN.a(0.4), true);
            cx.busy(f, Plane::Out, -d * across, d * across);
        }
        // (named up and to the left, where a multiple of the identity puts nothing else)
        let d = Vec2::from_angle(PI * 5.0 / 8.0);
        let text = if facts.rank == 0 { r"every arrow lands on $0$: each is an eigenvector, with $\lambda = 0$".to_string() } else { format!(r"every line through $0$ stays on itself: $\lambda = {}$", num(l, 2)) };
        cx.name(Plane::Out, "every", d * 150.0 * cx.lay.wpp, text, 12.5, EIGEN, Vec2::new(-d.y, d.x));
    }

    // the handles: the tips of the landed arrows, while there are two lines
    if state.handles && cx.settled {
        if let Eigen2::Two { .. } = facts.eigen {
            let others: Vec<(DVec2, f64)> = lines.iter().map(|(_, e, l, _)| (*e, *l)).collect();
            for (slot, e, l, _) in &lines {
                let tip = (*e * *l).as_vec2();
                let held_here = state.held.is_some_and(|h| h.slot == *slot);
                if !held_here && (state.held.is_some() || !clear_of_handles(cx, tip)) {
                    continue;
                }
                let mut p = if let (true, Some(h)) = (held_here, state.held) { h.at } else { tip };
                if out.drag(f, HANDLE + *slot as u32, &mut p, EIGEN) {
                    let held = state.held.get_or_insert(Held { slot: *slot, other: others[1 - *slot], line: *e, at: tip });
                    if let Some((m, line)) = dragged(held, p.as_dvec2()) {
                        cx.wish = Some(m.as_mat2());
                        (held.line, held.at) = (line, p);
                    }
                }
            }
        }
        // (a drag that has brought the two eigenvalues together leaves every line an
        // eigenvector line, and no arrow to hang the handle on: it is kept where it was)
        if let (Some(h), false) = (state.held, matches!(facts.eigen, Eigen2::Two { .. })) {
            let mut p = h.at;
            if out.drag(f, HANDLE + h.slot as u32, &mut p, EIGEN) {
                if let Some((m, line)) = dragged(&h, p.as_dvec2()) {
                    cx.wish = Some(m.as_mat2());
                    state.held = Some(Held { line, at: p, ..h });
                }
            }
        }
    }

    if let Eigen2::Pair { re, im } = facts.eigen {
        draw_turning(f, cx, re, im);
    }

    if state.split_v {
        if let Eigen2::Two { l, v: e } = facts.eigen {
            // v = c₁ e₁ + c₂ e₂, and A v = λ₁ c₁ e₁ + λ₂ c₂ e₂: a parallelogram on each plane
            let basis = DMat2::from_cols(e[0], e[1]);
            if basis.determinant().abs() > 1e-6 {
                let c = basis.inverse() * cx.v.as_dvec2();
                let parts = [(e[0] * c.x).as_vec2(), (e[1] * c.y).as_vec2()];
                let landed = [(e[0] * (c.x * l[0])).as_vec2(), (e[1] * (c.y * l[1])).as_vec2()];
                for k in 0..2 {
                    inp.line(f, Vec2::ZERO, parts[k], 2.0, EIGEN.a(0.6));
                    inp.dashed(f, parts[k], parts[0] + parts[1], 1.1, EIGEN.a(0.6));
                    out.line(f, Vec2::ZERO, landed[k], 2.2, EIGEN.a(0.8));
                    out.dashed(f, landed[k], landed[0] + landed[1], 1.2, EIGEN.a(0.8));
                    inp.dot(f, parts[k], 5.0, EIGEN.a(0.7));
                    out.dot(f, landed[k], 6.0, EIGEN);
                }
            }
        }
    }

    if state.chart {
        draw_chart(state, f, cx);
    }
}

// ----- a complex pair: the ellipses the map turns round --------------------------------------

/// For a map `m` with eigenvalues re ± i·im (im > 0): the frame P = [p, q] in which it is
/// a turn by θ = arg λ scaled by |λ|, A P = |λ| P R(θ). So the map sends the point
/// P (cos t, sin t) of the ellipse P(unit circle) to |λ| times the point at t + θ, and
/// every ellipse r P(unit circle) onto |λ| times itself.
///
/// If p + i q' is an eigenvector for re + i·im, then A p = re p − im q' and
/// A q' = im p + re q': with q = −q' that is the turn above.
fn turning_frame(m: DMat2, re: f64, im: f64) -> DMat2 {
    let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
    // an eigenvector from whichever row of A − λI is the longer (for a complex pair
    // b and c are both other than 0, of opposite signs)
    let (p, q) = if b.abs() >= c.abs() { (DVec2::new(b, re - a), DVec2::new(0.0, im)) } else { (DVec2::new(re - d, c), DVec2::new(im, 0.0)) };
    DMat2::from_cols(p, -q)
}

/// How far round its ellipse the map moves every point, as a share of the whole way:
/// arg λ over a full turn (the share of the ellipse's area it sweeps on the way).
fn share_round(re: f64, im: f64) -> f64 {
    im.atan2(re) / std::f64::consts::TAU
}

/// The least size of the ellipse shown, against the one of the family whose area is π.
const SMALLEST: f64 = 0.8;

/// The ellipse the picture shows for a complex pair: the frame scaled so that the
/// ellipse passes through `v`, and the angle in the frame at which the point it follows
/// round starts (at `v`). With `v` too near 0 for an ellipse through it to be seen, the
/// ellipse is [`SMALLEST`] times the one of area π, through the point further out
/// along `v`'s line (and with `v` at 0, from the end of its longest axis).
fn shown_ellipse(m: DMat2, re: f64, im: f64, v: DVec2) -> (DMat2, f64) {
    let frame = turning_frame(m, re, im);
    let unit = frame / frame.determinant().abs().sqrt();
    let c = unit.inverse() * v;
    if !(c.is_finite() && c.length() > 1e-9) {
        return (unit * SMALLEST, Facts2::of(unit).beta);
    }
    (unit * c.length().max(SMALLEST), c.y.atan2(c.x))
}

/// The ellipse through v, where it lands, and how far round the map moves v.
fn draw_turning(f: &mut Frame, cx: &mut Cx, re: f64, im: f64) {
    let (inp, out, split, wpp) = (cx.lay.inp, cx.lay.out, cx.lay.split, cx.lay.wpp);
    let m = cx.facts.m;
    let (frame, start) = shown_ellipse(m, re, im, cx.v.as_dvec2());
    let (size, turn) = (re.hypot(im), im.atan2(re));
    let point = |t: f64, s: f64| (frame * maps::unit(t) * s).as_vec2();
    const ROUND: usize = 120;
    let ring = |s: f64| -> Vec<Vec2> { (0..=ROUND).map(|i| point(start + std::f64::consts::TAU * i as f64 / ROUND as f64, s)).collect() };
    let (before, after) = (ring(1.0), ring(size));
    dashed_in(f, &inp, OWN, split, &before, 1.4, EIGEN.a(0.75));
    if split {
        dashed_in(f, &out, OWN + 1, split, &before, 1.1, EIGEN.a(0.4));
    }
    path_in(f, &out, OWN + 2, split, &after, 1.6, EIGEN.a(0.85));
    // (the ellipses are left free for names, as the stretch layer's is: they sweep
    // across the picture as the matrix changes, and a name kept off them would be
    // forever moving out of their way)
    // the follow-round: v scaled by |λ| (out along its ray), then slid round the
    // ellipse it has landed on, to where A v is
    let from = point(start, 1.0);
    let scaled = from * size as f32;
    out.dashed(f, from, scaled, 1.2, EIGEN.a(0.7));
    // Its head stops a little short of A v, whose own arrow ends there: its tip 6
    // pixels back along the arc, its base 16 pixels before that (where the arc is long
    // enough for a head), both found along the arc, which is drawn up to the base.
    let back = |t_end: f64, pixels: f32| -> Option<f64> {
        let end = point(t_end, size);
        if (point(start, size) - end).length() < pixels * wpp {
            return None;
        }
        let (mut lo, mut hi) = (start, t_end);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if (point(mid, size) - end).length() >= pixels * wpp {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    };
    const ARC: usize = 48;
    let arc = |upto: f64| -> Vec<Vec2> { (0..=ARC).map(|i| point(start + (upto - start) * i as f64 / ARC as f64, size)).collect() };
    match back(start + turn, 6.0).and_then(|tip| back(tip, 16.0).map(|base| (base, tip))) {
        Some((base, tip)) => {
            path_in(f, &out, OWN + 3, split, &arc(base), 2.6, EIGEN);
            out.arrow(f, point(base, size), point(tip, size), 2.6, EIGEN);
        }
        None => path_in(f, &out, OWN + 3, split, &arc(start + turn), 2.6, EIGEN),
    }
    out.dot(f, scaled, 7.0, EIGEN);
    // (and the point followed, which is v itself unless v is too near 0)
    inp.dot(f, from, 6.0, EIGEN);
    for pair in arc(start + turn).windows(2) {
        cx.busy(f, Plane::Out, pair[0], pair[1]);
    }
    cx.busy(f, Plane::Out, from, scaled);
    // The turn named at the dot the arc starts from, on its side away from A v (whose
    // own name goes beyond the arc's other end, outside the ellipse), and the ellipse
    // on its far side.
    let away = (scaled - point(start + turn, size)).normalize_or(scaled);
    cx.name(Plane::Out, "round", scaled, format!("${}$ of the way round", num(share_round(re, im), 2)), 12.5, EIGEN, away);
    let far = point(start + 0.5 * turn + std::f64::consts::PI, size);
    cx.name(Plane::Out, "ellipse", far, format!(r"the dashed ellipse, $\times {}$", num(size, 2)), 12.5, EIGEN, far);
}

// ----- the chart of trace and determinant ---------------------------------------------------

/// Which part of the chart a matrix is in: what its eigenvalues are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    /// Above the parabola: a complex pair.
    Pair,
    /// On it: one eigenvalue, twice.
    Twice,
    /// Below it, and above the line det = 0: two real eigenvalues, both positive or
    /// both negative.
    Positive,
    Negative,
    /// On the line det = 0: two real eigenvalues, one of them 0.
    Zero,
    /// Below the line det = 0: two real eigenvalues of opposite signs.
    Opposite,
}

impl Region {
    fn of(facts: &Facts2) -> Region {
        match facts.eigen {
            Eigen2::Pair { .. } => Region::Pair,
            Eigen2::One { .. } | Eigen2::Every { .. } => Region::Twice,
            Eigen2::Two { l, .. } => {
                if facts.rank < 2 {
                    Region::Zero
                } else if l[1] > 0.0 {
                    Region::Positive
                } else if l[0] < 0.0 {
                    Region::Negative
                } else {
                    Region::Opposite
                }
            }
        }
    }

    /// What its eigenvalues are, in a few words.
    fn says(self) -> &'static str {
        match self {
            Region::Pair => "a complex pair",
            Region::Twice => "one eigenvalue, twice",
            Region::Positive => "two real, both positive",
            Region::Negative => "two real, both negative",
            Region::Zero => "two real, one of them $0$",
            Region::Opposite => "two real, of opposite signs",
        }
    }

    /// Its name inside the chart (the regions that are areas).
    fn name(self) -> &'static str {
        match self {
            Region::Pair => "complex pair",
            Region::Positive => r"$\lambda_{1,2} > 0$",
            Region::Negative => r"$\lambda_{1,2} < 0$",
            Region::Opposite => r"$\lambda_1 > 0 > \lambda_2$",
            Region::Twice | Region::Zero => "",
        }
    }
}

/// The regions that are areas, as their names are written in them.
const AREAS: [Region; 4] = [Region::Pair, Region::Positive, Region::Negative, Region::Opposite];

/// The chart's half-width along the trace, for a matrix of this trace and determinant.
/// The determinant's range goes as its square, so the parabola is always drawn the same
/// and only the numbers along the axes change: which region a matrix is in does not
/// change as it is scaled. It is 4 for every matrix of ordinary size and grows
/// smoothly with a larger one, keeping the dot inside.
fn chart_scale(trace: f64, det: f64) -> f64 {
    let s = (0.5 * trace.abs()).max(det.abs().sqrt());
    if s.is_finite() {
        (2.5 * s).max(4.0)
    } else {
        4.0
    }
}

/// The share of the scale squared the determinant's range reaches below 0 and above.
const BELOW: f64 = 0.18;
const ABOVE: f64 = 0.25;

/// The ranges of trace and determinant the chart shows.
fn chart_ranges(trace: f64, det: f64) -> ([f64; 2], [f64; 2]) {
    let t = chart_scale(trace, det);
    ([-t, t], [-BELOW * t * t, ABOVE * t * t])
}

/// Where each area's name goes on a chart (the middle of its box, in pixels), for names
/// of these sizes (in pixels): a name that does not fit inside its area is left out.
fn name_places(chart: &plot::Plot, sizes: &[Vec2; 4]) -> Vec<(Region, Vec2)> {
    let (min, max) = chart.rect;
    let zero = chart.px_y(0.0);
    let inside_parabola = |p: Vec2| {
        let (x, y) = (chart.x_at(p.x), chart.y_at(p.y));
        y > 0.25 * x * x
    };
    let mut places = Vec::new();
    for (region, size) in AREAS.into_iter().zip(sizes) {
        let half = *size * 0.5 + Vec2::splat(2.0);
        let centre = match region {
            Region::Pair => Vec2::new((min.x + max.x) * 0.5, min.y + 6.0 + half.y),
            Region::Positive => Vec2::new(max.x - 5.0 - half.x, zero - 5.0 - half.y),
            Region::Negative => Vec2::new(min.x + 5.0 + half.x, zero - 5.0 - half.y),
            _ => Vec2::new((min.x + max.x) * 0.5, (zero + max.y) * 0.5),
        };
        let corners = [centre - half, centre + half, Vec2::new(centre.x - half.x, centre.y + half.y), Vec2::new(centre.x + half.x, centre.y - half.y)];
        let fits = corners.iter().all(|c| plot::within(*c, chart.rect, 0.0))
            && match region {
                Region::Pair => corners.iter().all(|c| inside_parabola(*c)),
                Region::Positive | Region::Negative => corners.iter().all(|c| !inside_parabola(*c) && c.y < zero),
                _ => corners.iter().all(|c| c.y > zero),
            };
        if fits {
            places.push((region, centre));
        }
    }
    places
}

/// The first of `texts` that is no wider than `room` at `size` (the last if none is).
pub(super) fn fitting<'t>(f: &Frame, texts: &[&'t str], size: f32, room: f32) -> &'t str {
    texts.iter().find(|t| f.text_size(t, size).x <= room).or(texts.last()).copied().unwrap_or("")
}

/// Room for a chart of up to `want` (logical pixels), narrower on a narrow picture. On
/// one too narrow for charts beside the planes (a phone) a chart lies over the plane:
/// there is room for one, and none when the planes are one above the other, each
/// half the height. With the planes side by side, charts keep to the lower half.
pub(super) fn chart_room(f: &Frame, cx: &mut Cx, want: Vec2) -> Option<plot::Rect> {
    let view = f.view_size();
    if view.x < 700.0 && (cx.charts > 0.0 || cx.lay.split) {
        return None;
    }
    // (`Cx::chart` keeps a chart to the right 55% of the picture, 16 pixels in)
    let width = want.x.min(view.x * 0.55 - 17.0);
    if width < 170.0 {
        return None;
    }
    // (and on a narrow picture the caption along the bottom reaches under it: the
    // chart stands on a strip kept free above it)
    let strip = if view.x < 700.0 { 20.0 } else { 0.0 };
    // Side by side, the plane after the map is half the picture and the charts lie
    // over it: they keep to the lower half of the picture (two of them, on a desktop).
    if cx.lay.split && view.y - 16.0 - cx.charts - want.y - strip < view.y * 0.5 {
        return None;
    }
    cx.chart(f, Vec2::new(width, want.y + strip)).map(|(min, max)| (min, max - Vec2::new(0.0, strip)))
}

/// The chart: trace across, determinant up, the parabola and the line det = 0, the
/// areas named, and A on it.
fn draw_chart(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let facts = cx.facts;
    if !f.ptr.down {
        state.dot_held = None;
    }
    // (shorter on a phone, where it lies over the plane)
    let height = if f.view_size().x < 700.0 { 214.0 } else { 246.0 };
    let Some((min, max)) = chart_room(f, cx, Vec2::new(300.0, height)) else { return };
    hud_panel(f, min, max);
    // (while the dot is held the chart keeps the ranges it had: one that grew as the
    // dot was dragged outwards would run away from under the pointer)
    let (x, y) = match state.dot_held {
        Some(start) => chart_ranges((start.x_axis.x + start.y_axis.y) as f64, start.determinant() as f64),
        None => chart_ranges(facts.trace, facts.det),
    };
    let chart = plot::Plot::new((min + Vec2::new(40.0, 62.0), max - Vec2::new(14.0, 34.0)), x, y);
    let here = Region::of(&facts);
    let room = max.x - min.x - 20.0;
    let title = fitting(f, &[r"where $A$ is, by $\tr A$ and $\det A$", r"$A$ by $\tr A$ and $\det A$"], 12.0, room);
    f.text_px(min + Vec2::new(10.0, 8.0), title, 12.0, pal::TEXT, Align2::LEFT_TOP);
    let says = [format!("$A$, the dot (drag it): {}", here.says()), format!("$A$, the dot: {}", here.says()), here.says().to_string()];
    f.text_px(min + Vec2::new(10.0, 25.0), fitting(f, &[&says[0], &says[1], &says[2]], 11.0, room), 11.0, EIGEN.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.y_grid(f);
    chart.x_axis(f, r"$\tr A$", 11.0);
    chart.y_axis(f, r"$\det A$", 11.0);
    // the area A is in, shaded
    let shade = EIGEN.a(0.07);
    let (lo, hi) = (chart.x[0], chart.x[1]);
    let parabola = |t: f64| 0.25 * t * t;
    match here {
        Region::Pair => chart.band(f, lo, hi, 80, shade, parabola, |_| f64::MAX),
        Region::Positive => chart.band(f, 0.0, hi, 40, shade, |_| 0.0, parabola),
        Region::Negative => chart.band(f, lo, 0.0, 40, shade, |_| 0.0, parabola),
        Region::Opposite => chart.band(f, lo, hi, 2, shade, |_| -f64::MAX, |_| 0.0),
        Region::Twice | Region::Zero => {}
    }
    chart.vline(f, plot::MARKS, 0.0, 1.0, pal::DIM.a(0.35), false);
    let on_zero = here == Region::Zero;
    chart.hline(f, plot::MARKS, 0.0, if on_zero { 2.4 } else { 1.2 }, if on_zero { EIGEN } else { pal::DIM }, false);
    chart.curve(f, plot::CURVES, 121, if here == Region::Twice { 2.8 } else { 1.6 }, EIGEN.a(if here == Region::Twice { 1.0 } else { 0.8 }), parabola);
    // (the curve's name over its right end, clear of the name of the axis up the left)
    let curve = fitting(f, &["on the curve: one eigenvalue twice", r"curve: $\lambda_1 = \lambda_2$"], 10.5, chart.width() - 30.0);
    f.text_px(Vec2::new(chart.rect.1.x, chart.rect.0.y - 5.0), curve, 10.5, EIGEN.mix(pal::DIM, 0.4), Align2::RIGHT_BOTTOM);
    // the areas' names, each fading as the dot comes over it
    let dot = chart.at(facts.trace, facts.det);
    let size = 10.5;
    let sizes = AREAS.map(|r| f.text_size(r.name(), size));
    for (region, centre) in name_places(&chart, &sizes) {
        let half = f.text_size(region.name(), size) * 0.5 + Vec2::splat(3.0);
        let near = seg_box_dist(dot, dot, centre - half, centre + half);
        let seen = ((near - 5.0) / 16.0).max(0.0).min(1.0);
        let color = if region == here { EIGEN.mix(pal::TEXT, 0.6) } else { pal::DIM };
        f.text_px(centre, region.name(), size, color.a(seen), Align2::CENTER_CENTER);
    }
    if cx.settled {
        // The dot can be dragged: of all the matrices with the trace and the
        // determinant it is dragged to, the map goes to the one nearest to what it
        // was when the dot was taken hold of.
        if let Some((trace, det)) = chart.handle(f, 42, facts.trace, facts.det, EIGEN.mix(pal::WHITE, 0.45)) {
            let start = *state.dot_held.get_or_insert(cx.a);
            let to = maps::nearest_with(start.as_dmat2(), trace, det).as_mat2();
            if to.is_finite() {
                cx.wish = Some(to);
            }
        }
    } else {
        plot::disc(f, dot, 13.0, Color::hex(0x0D111B));
        plot::disc(f, dot, 9.0, EIGEN.mix(pal::WHITE, 0.45));
    }
}

// ----- curves in batches of their own -------------------------------------------------------

/// This layer's batches of its own (see [`own`]).
const OWN: u8 = 0;

/// A batch of lines for a curve whose number of points changes from frame to frame: one
/// cut off at the plane's edge, or dashed (its dashes are counted along it as it lies on
/// the screen). In the batch everything else is drawn in, such a curve would put every
/// point drawn after it out of its place, which `eidos motion` sees as a jump. Drawn as
/// the scene's other lines are. Kinds 0 to 3 are this layer's, 4 and 5 the stretch
/// layer's, 8 to 12 the undo layer's.
pub(super) fn own<'b>(f: &'b mut Frame<'_>, k: u8) -> &'b mut crate::gfx::draw::LineBatch {
    f.dl.lines_with(LineKind::Blend, LineStyle { fade_power: 200.0 + k as f32, ..Default::default() })
}

/// Make the batches `ks` in this frame, whether anything is drawn in them or not: a batch
/// left empty for a frame is let go, and when it comes back it comes after all the
/// others, which to `eidos motion` seems to make every batch it passed jump. (One
/// invisible point each, at the corner of the view: `plot::hold`, for the planes.)
pub(super) fn hold(f: &mut Frame, ks: std::ops::Range<u8>) {
    let corner = f.hud(Vec2::ZERO);
    for k in ks {
        own(f, k).segment(corner, corner, 1.0, Color::CLEAR);
    }
}

/// A curve on a plane (an open one; repeat the first point to close it), in batch `k`,
/// as the same number of points in every frame however much of it is in sight, so
/// that `eidos motion` can follow each one. With the planes on top of each other it is
/// drawn whole and the edge of the picture cuts it. Side by side, a point beyond the
/// plane's edge is pressed against it and unseen, and the curve fades out over the
/// stretch to the first such point (`Pane::path` cuts a curve exactly at the edge, but
/// with as many points as that takes).
pub(super) fn path_in(f: &mut Frame, pane: &Pane, k: u8, split: bool, points: &[Vec2], width: f32, color: Color) {
    let batch = own(f, k);
    batch.brk();
    for p in points {
        if !split || pane.sees(*p) {
            batch.push(pane.at(*p), width, color);
        } else if p.is_finite() {
            batch.push(pane.at(p.max(pane.min).min(pane.max)), width, Color::CLEAR);
        } else {
            batch.brk();
        }
    }
    batch.brk();
}

/// A dashed curve on a plane, in batch `k`, as `path_in` draws a solid one: its dashes
/// spread evenly along the whole of it (in sight or not), about as long as the scene's
/// other dashes, and as many in every frame but when the curve's length passes a step
/// (every eight dashes): so each dash slides along as the curve changes, and `eidos
/// motion` can follow it. (`Pane::dashed_path` dashes only what is in sight, with as
/// many dashes as that takes.)
pub(super) fn dashed_in(f: &mut Frame, pane: &Pane, k: u8, split: bool, points: &[Vec2], width: f32, color: Color) {
    let screen: Option<Vec<Vec2>> = points.iter().map(|p| f.cam.project(pane.at(*p))).collect();
    let Some(screen) = screen.filter(|s| s.len() >= 2 && points.iter().all(|p| p.is_finite())) else { return };
    // the length along the curve to each point, on the screen
    let mut along = vec![0.0f32; screen.len()];
    for i in 1..screen.len() {
        along[i] = along[i - 1] + (screen[i] - screen[i - 1]).length();
    }
    let total = along[along.len() - 1];
    let period = 9.0 * f.px;
    if total.is_nan() || total <= period {
        return;
    }
    let dashes = ((total / period / 8.0).round() * 8.0).max(8.0).min(400.0) as usize;
    let step = total / dashes as f32;
    // the point of the plane at a length along the curve
    let at = |l: f32| -> Vec2 {
        let i = along.partition_point(|a| *a <= l).max(1).min(along.len() - 1);
        let piece = (along[i] - along[i - 1]).max(1e-9);
        points[i - 1].lerp(points[i], ((l - along[i - 1]) / piece).max(0.0).min(1.0))
    };
    let batch = own(f, k);
    for j in 0..dashes {
        batch.brk();
        for part in [0.0, 0.275, 0.55] {
            let p = at((j as f32 + part) * step);
            if !split || pane.sees(p) {
                batch.push(pane.at(p), width, color);
            } else {
                batch.push(pane.at(p.max(pane.min).min(pane.max)), width, Color::CLEAR);
            }
        }
    }
    batch.brk();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::{apart, rows};

    fn random(rng: &mut Rng, spread: f64) -> DMat2 {
        rows(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64, rng.normal() as f64) * spread
    }

    /// The parallelograms of "split v": the parts add up to v, each lies on its line,
    /// and each times its λ is the part of Av on that line.
    #[test]
    fn v_splits_into_parts_the_map_only_scales() {
        let mut rng = Rng::new(42);
        let mut real = 0;
        for _ in 0..300 {
            let m = random(&mut rng, 1.0);
            let v = DVec2::new(rng.normal() as f64, rng.normal() as f64);
            if let Eigen2::Two { l, v: e } = Facts2::of(m).eigen {
                let basis = DMat2::from_cols(e[0], e[1]);
                if basis.determinant().abs() < 0.05 {
                    continue;
                }
                real += 1;
                let c = basis.inverse() * v;
                assert!((e[0] * c.x + e[1] * c.y - v).length() < 1e-9);
                assert!((e[0] * (c.x * l[0]) + e[1] * (c.y * l[1]) - m * v).length() < 1e-8, "{m}");
            }
        }
        assert!(real > 100);
        assert_eq!(line_degrees(DVec2::new(-1.0, -1.0)), "45.0°");
        assert!((between(DVec2::X, DVec2::new(-1.0, 1.0)) - 45.0).abs() < 1e-9 && (between(DVec2::X, DVec2::NEG_X)).abs() < 1e-9);
    }

    /// What the key and the numbers say of a complex pair: in the frame, the map is a
    /// turn by arg λ scaled by |λ|; so the ellipse through v lands on |λ| times itself,
    /// v going to the point arg λ further round, and every point of every ellipse of
    /// the family likewise; the share of the way round is the share of the area swept;
    /// and the turn is the way the note says.
    #[test]
    fn a_complex_pair_turns_a_family_of_ellipses_round() {
        let mut rng = Rng::new(44);
        let mut pairs = 0;
        for i in 0..600 {
            let m = random(&mut rng, if i % 3 == 0 { 30.0 } else { 1.3 });
            let facts = Facts2::of(m);
            let Eigen2::Pair { re, im } = facts.eigen else { continue };
            pairs += 1;
            let (size, turn) = (re.hypot(im), im.atan2(re));
            let frame = turning_frame(m, re, im);
            let scale = maps::size(m).max(1.0);
            assert!(apart(frame.inverse() * m * frame, maps::turn(turn) * size) < 1e-9 * scale, "{m}");
            let v = DVec2::new(rng.normal() as f64, rng.normal() as f64);
            let (shown, start) = shown_ellipse(m, re, im, v);
            // through the point followed, on v's line: v itself unless v is too near 0
            // for that ellipse to be seen; and that point goes to |λ| times the point
            // arg λ further round
            let followed = shown * maps::unit(start);
            let unit = frame / frame.determinant().abs().sqrt();
            let far_enough = (unit.inverse() * v).length() >= SMALLEST;
            assert!(followed.perp_dot(v).abs() < 1e-9 * (1.0 + v.length()) * scale && followed.dot(v) > 0.0);
            assert!(!far_enough || (followed - v).length() < 1e-9 * (1.0 + v.length()), "{m}");
            assert!(far_enough || (followed.length() >= v.length() && (unit.inverse() * followed).length() - SMALLEST < 1e-9));
            assert!((m * followed - shown * maps::unit(start + turn) * size).length() < 1e-8 * scale * (1.0 + v.length()), "{m}");
            // every point of the ellipse lands on |λ| times the ellipse
            let back = shown.inverse();
            for k in 0..12 {
                let landed = back * (m * (shown * maps::unit(k as f64 * 0.5)));
                assert!((landed.length() - size).abs() < 1e-7 * size.max(1.0) * scale, "{m}: {}", landed.length());
            }
            // the share of the way round is the share of the ellipse's area swept
            let sweep: Vec<DVec2> = std::iter::once(DVec2::ZERO).chain((0..=400).map(|k| shown * maps::unit(start + turn * k as f64 / 400.0))).collect();
            let area = |p: &[DVec2]| (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>().abs() * 0.5;
            let whole: Vec<DVec2> = (0..2000).map(|k| shown * maps::unit(std::f64::consts::TAU * k as f64 / 2000.0)).collect();
            assert!((area(&sweep) / area(&whole) - share_round(re, im)).abs() < 1e-4, "{m}");
            assert!(share_round(re, im) > 0.0 && share_round(re, im) < 0.5);
            // "anticlockwise" when the turning part turns that way: every direction does
            let way = facts.parts.r.signum();
            assert!((0..36).all(|d| facts.turned((d as f64 * 5.0).to_radians()) * way > 0.0), "{m}");
            // with v at 0 or near it: an ellipse of the family all the same, of area
            // SMALLEST² π, through a point along v's line
            let (zero, at) = shown_ellipse(m, re, im, DVec2::ZERO);
            let area = std::f64::consts::PI * zero.determinant().abs();
            assert!((area - std::f64::consts::PI * SMALLEST * SMALLEST).abs() < 1e-9 && apart(zero.inverse() * m * zero, maps::turn(turn) * size) < 1e-9 * scale && at.is_finite());
            let (near, at) = shown_ellipse(m, re, im, v * 1e-3);
            assert!((near.determinant().abs() - zero.determinant().abs()).abs() < 1e-9 && (near * maps::unit(at)).perp_dot(v).abs() < 1e-9 * v.length() * scale);
        }
        assert!(pairs > 100, "{pairs}");
        // the default matrix of the scene is one
        let m = rows(1.5, -0.5, 0.5, 1.2);
        assert!(matches!(Facts2::of(m).eigen, Eigen2::Pair { .. }));
    }

    /// Dragging the tip of a landed arrow: the dragged line goes through the tip, its
    /// arrow lands where the tip was put, the other line and eigenvalue stay; lines
    /// brought too close are refused; and the eigenvalues may pass each other, the
    /// matrix moving on without a jump.
    #[test]
    fn a_dragged_eigenvector_sets_its_line_and_its_eigenvalue() {
        let mut rng = Rng::new(45);
        let mut done = 0;
        for _ in 0..400 {
            let m = random(&mut rng, 1.3);
            let Eigen2::Two { l, v: e } = Facts2::of(m).eigen else { continue };
            if between(e[0], e[1]) < 2.0 * APART {
                continue;
            }
            let held = Held { slot: 0, other: (e[1], l[1]), line: e[0], at: (e[0] * l[0]).as_vec2() };
            // to where it is now: the same matrix
            let (same, _) = dragged(&held, e[0] * l[0]).unwrap();
            assert!(apart(same, m) < 1e-9 * maps::size(m).max(1.0), "{m}: {same}");
            let p = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 1.5;
            match dragged(&held, p) {
                Some((n, line)) => {
                    done += 1;
                    assert!((n * line - p).length() < 1e-9 * maps::size(n).max(1.0) && line.perp_dot(p).abs() < 1e-12 * p.length().max(1.0));
                    assert!((n * e[1] - e[1] * l[1]).length() < 1e-9 * maps::size(n).max(1.0), "{n}");
                    assert!(between(line, e[1]) >= APART - 1e-9 && n.to_cols_array().iter().all(|x| x.abs() <= ENTRY_MAX as f64));
                }
                None => assert!(between(p, e[1]) < APART + 1e-9 || p.length() > 50.0, "{m} to {p} refused"),
            }
        }
        assert!(done > 150, "{done}");
        // onto the other line: refused
        let held = Held { slot: 0, other: (DVec2::Y, 0.5), line: DVec2::X, at: Vec2::X * 2.0 };
        assert!(dragged(&held, DVec2::new(0.02, 1.5)).is_none() && dragged(&held, DVec2::new(1.0, 1.0)).is_some());
        // the dragged eigenvalue passes the other: the matrix moves on evenly, and
        // the tip through 0 turns the eigenvalue negative without the line flipping
        let mut last: Option<DMat2> = None;
        for k in 0..=200 {
            let p = DVec2::new(3.0 - 4.0 * k as f64 / 200.0, 0.0);
            let (n, line) = dragged(&held, p).unwrap();
            assert!((line - DVec2::X).length() < 1e-12 && (n * DVec2::X - p).length() < 1e-9, "{n} at {p}");
            if let Some(was) = last {
                assert!(apart(n, was) < 0.03);
            }
            last = Some(n);
        }
        // the handles follow their lines when the eigenvalues pass each other, and an
        // arrow keeps its side as its line passes upright
        let (order, dirs) = follow(Some([DVec2::X, DVec2::Y]), [DVec2::new(0.01, -1.0).normalize(), DVec2::X]);
        assert!(order == [1, 0] && dirs[0] == DVec2::X && dirs[1].y > 0.0);
        assert_eq!(follow(None, [DVec2::Y, DVec2::X]), ([0, 1], [DVec2::Y, DVec2::X]));
    }

    /// What the notes say of the lines closing up: the distance to the nearest matrix
    /// with one eigenvector line is the size of the mirroring part times (1 − cos) of
    /// the angle between the lines, so lines a small angle apart are a matrix near one
    /// that is defective (and that nearest matrix is). And a defective matrix moved a
    /// little has two lines close together, or none.
    #[test]
    fn lines_closing_up_are_a_matrix_near_a_defective_one() {
        let mut rng = Rng::new(47);
        let mut close = 0;
        for i in 0..600 {
            let m = random(&mut rng, 1.3);
            let facts = Facts2::of(m);
            if let Eigen2::Two { v: e, .. } = facts.eigen {
                let apart_deg = between(e[0], e[1]);
                let rho = facts.parts.rho();
                let off = Kind2::Defective.off(m);
                assert!((off - rho * (1.0 - apart_deg.to_radians().cos())).abs() < 1e-9 * rho.max(1.0), "{m}: {off}");
                assert!(Kind2::Defective.is(Kind2::Defective.nearest(m)));
                close += (apart_deg < CLOSING) as usize;
            }
            // a defective matrix, moved a little
            let d = Kind2::Defective.nearest(m);
            if Facts2::of(d).parts.rho() < 0.3 {
                continue;
            }
            let moved = d + random(&mut rng, 3e-4 * (1 + i % 3) as f64);
            match Facts2::of(moved).eigen {
                Eigen2::Two { v: e, .. } => assert!(between(e[0], e[1]) < 10.0, "{moved}"),
                Eigen2::Pair { .. } | Eigen2::One { .. } => {}
                Eigen2::Every { .. } => panic!("{moved}"),
            }
        }
        assert!(close > 10, "{close}");
        // the numbers give each eigenvector the way its arrow is drawn
        let state = State { slots: Some([DVec2::NEG_X, DVec2::Y]), ..Default::default() };
        assert_eq!(as_drawn(&state, DVec2::new(1.0, 0.0)), DVec2::NEG_X);
        assert_eq!(as_drawn(&state, DVec2::new(0.0, -1.0)), DVec2::Y);
        assert_eq!(as_drawn(&State::default(), DVec2::X), DVec2::X);
    }

    /// The chart: the dot is always inside it, whatever the matrix; the region it is
    /// said to be in is what the eigenvalues are, worked out afresh from the trace and
    /// the determinant; and the names stand inside the regions they name.
    #[test]
    fn the_chart_places_a_matrix_by_its_eigenvalues() {
        let mut rng = Rng::new(46);
        let mut seen = std::collections::BTreeSet::new();
        let mut matrices: Vec<DMat2> = (0..3000).map(|i| random(&mut rng, [0.3, 1.3, 8.0, 50.0][i % 4])).collect();
        matrices.extend([DMat2::ZERO, DMat2::IDENTITY, rows(100.0, 100.0, -100.0, 100.0), rows(100.0, 0.0, 0.0, -100.0), rows(-100.0, 0.0, 0.0, -100.0), rows(1.0, 2.0, 0.5, 1.0)]);
        for kind in [Kind2::Defective, Kind2::Singular, Kind2::Scaling, Kind2::Shear, Kind2::Rotation] {
            matrices.extend((0..20).map(|_| kind.nearest(random(&mut rng, 1.5))));
        }
        for m in matrices {
            let facts = Facts2::of(m);
            let (x, y) = chart_ranges(facts.trace, facts.det);
            assert!(facts.trace > x[0] * 0.85 && facts.trace < x[1] * 0.85 && facts.det > y[0] && facts.det < y[1] * 0.7, "{m}");
            // the roots of λ² − τλ + Δ, from scratch
            let (tau, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
            let disc = tau * tau - 4.0 * det;
            let scale = maps::size(m).max(1.0);
            let region = Region::of(&facts);
            seen.insert(format!("{region:?}"));
            let near = 1e-3 * scale * scale;
            match region {
                Region::Pair => assert!(disc < 0.0 && det > 0.0),
                Region::Twice => assert!(disc.abs() < near, "{m}"),
                _ => {
                    assert!(disc > 0.0);
                    let (l1, l2) = (0.5 * (tau + disc.sqrt()), 0.5 * (tau - disc.sqrt()));
                    match region {
                        Region::Positive => assert!(l1 > 0.0 && l2 > 0.0 && det > 0.0 && det < 0.25 * tau * tau),
                        Region::Negative => assert!(l1 < 0.0 && l2 < 0.0 && det > 0.0),
                        Region::Opposite => assert!(l1 > 0.0 && l2 < 0.0 && det < 0.0),
                        _ => assert!(det.abs() < near && l1.abs().min(l2.abs()) < 1e-3 * scale, "{m}"),
                    }
                }
            }
            assert!(crate::typeset::inspect(region.says()).error.is_none() && crate::typeset::inspect(region.name()).error.is_none());
        }
        assert_eq!(seen.len(), 6, "{seen:?}");
        // the scale grows smoothly with the matrix: no jump anywhere
        for k in 0..2000 {
            let (a, b) = (k as f64 * 0.01, (k + 1) as f64 * 0.01);
            assert!((chart_scale(a, a * a * 0.2) - chart_scale(b, b * b * 0.2)).abs() < 0.03);
        }
        // the names, on a desktop's chart and a phone's: each where it fits, inside its
        // area, and none on a phone's left out but the narrow ones
        for (width, height) in [(300.0f32, 246.0f32), (197.0, 214.0)] {
            let chart = plot::Plot::new((Vec2::new(40.0, 62.0), Vec2::new(width - 14.0, height - 34.0)), [-4.0, 4.0], [-BELOW * 16.0, ABOVE * 16.0]);
            let sizes = AREAS.map(|r| Vec2::new(text_width(r.name(), 10.5) + 6.0, 16.0));
            let places = name_places(&chart, &sizes);
            for (region, centre) in &places {
                let (t, d) = (chart.x_at(centre.x), chart.y_at(centre.y));
                let parabola = 0.25 * t * t;
                let inside = match region {
                    Region::Pair => d > parabola,
                    Region::Positive => d > 0.0 && d < parabola && t > 0.0,
                    Region::Negative => d > 0.0 && d < parabola && t < 0.0,
                    _ => d < 0.0,
                };
                assert!(inside, "{region:?} at {t}, {d}");
            }
            assert!(places.len() >= if width > 250.0 { 4 } else { 2 }, "{width}: {places:?}");
        }
    }
}
