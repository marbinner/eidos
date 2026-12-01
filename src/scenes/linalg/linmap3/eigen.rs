//! The eigenvector layer: the lines and planes through 0 that the map sends onto
//! themselves.
//!
//! A real eigenvalue has a line of eigenvectors (drawn dashed, with the arrow of
//! length 1 along it and the arrow it lands as, λ times as long), a whole plane of
//! them (drawn as a sheet), or every direction. A complex pair of eigenvalues
//! re ± i·im has no eigenvector, but a plane the map keeps: in a slanted frame of that
//! plane the map is a turn by arg λ with a scaling by |λ|, so it sends a family of
//! ellipses in the plane onto one another, each onto |λ| times itself, sliding every
//! point the same share of the way round. One of them is drawn, with where it lands
//! and how far round one of its points is slid.
//!
//! The tip of the landed arrow of an eigenvalue that is not repeated can be dragged:
//! the matrix is then built from that line and that eigenvalue and what the map does
//! in the plane it keeps beside them, which stays. A chart in the corner places the
//! three eigenvalues in the complex plane, against the circle |λ| = 1.

use super::*;
use crate::math::maps3::{Eigen3, Pair3};
use crate::scenes::stats::plot;
use glam::{DMat2, DVec2};

pub struct State {
    /// The chart of the eigenvalues in the complex plane.
    chart: bool,
    /// The tips of the landed arrows can be dragged.
    handles: bool,
    /// The eigenvector lines as last drawn, in the order of their handles and pointing
    /// the way they were drawn: so that an arrow does not flip to the other side of 0
    /// (an eigenvector is settled only up to its sign, and [`maps3::forward`] turns it
    /// round where two of its numbers pass each other in size), and a handle stays
    /// with its line when the eigenvalues pass each other.
    slots: Vec<DVec3>,
    /// A tip being dragged.
    held: Option<Held>,
}

impl Default for State {
    fn default() -> Self {
        State { chart: true, handles: true, slots: Vec::new(), held: None }
    }
}

/// The tip of a landed arrow, while it is dragged.
#[derive(Clone, Copy, Debug)]
struct Held {
    /// Whose handle it is.
    slot: usize,
    /// The map as the drag began: what it does off the dragged line stays.
    from: DMat3,
    /// The arrow of length 1 at right angles to the plane the map keeps beside the
    /// dragged line (the plane of the other eigenvectors, or of the complex pair).
    normal: DVec3,
    /// The dragged line as last set (which way round it points).
    line: DVec3,
    /// Where the tip was last put.
    at: Vec3,
}

/// Handles of this layer: 50, 51 and 52, one for each line.
const HANDLE: u32 = 50;
/// How far (logical pixels) a tip must be from the scene's own handles to be offered:
/// where one lands on a column's tip (as it does for a diagonal matrix), the column's
/// handle is the one to have.
const CLEAR: f32 = 14.0;
/// The least angle a dragged line may come to the plane the map keeps beside it
/// (degrees): any nearer and it would all but lie in the span of the others.
const APART: f64 = 3.0;
/// How far along an eigenvector line its dashes go either way.
const REACH: f32 = 6.0;

/// The batches of lines of this layer's own (see [`own`]).
const OWN: u8 = 0;
/// The chart's dots: their dark rims and the dots themselves (`plot::dot_batch`).
const RIMS: u8 = 24;
const DOTS: u8 = 25;

/// The layer's own options: what each says, and what it does.
const OPT_HANDLES: bench::Control = (
    "drag the eigenvectors themselves",
    r"Drag the tip of a landed orange arrow: its direction turns that line, its length sets that $\lambda$, and the matrix follows. The other eigenvectors and eigenvalues stay as they are, and so does what the map does in the plane of a complex pair. (An eigenvalue that is repeated has no such tip.)",
);
const OPT_CHART: bench::Control = (
    "chart: the eigenvalues in the complex plane",
    r"The three eigenvalues as dots: a real one on the line across, a complex pair above and below it. Inside the circle $|\lambda| = 1$ an eigenvalue shrinks what it scales, outside it stretches it.",
);

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("eigen", |ui| {
        bench::option(ui, &mut state.handles, OPT_HANDLES);
        bench::option(ui, &mut state.chart, OPT_CHART);
    });
}

/// What the layer's options do, written out (for the foot of the panel).
pub fn about(ui: &mut egui::Ui) {
    bench::about(ui, &[OPT_HANDLES, OPT_CHART]);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![(EIGEN, r"orange, dashed: the eigenvector lines; on each, the arrow of length 1 (thin) and where it lands, $\lambda$ times as long".to_string())];
    if state.handles {
        key.push((EIGEN, r"the orange dot at the tip of a landed arrow: drag it to turn that line and set its $\lambda$; the rest of what the map does stays".to_string()));
    }
    key.push((EIGEN, r"orange sheet: a plane of eigenvectors, every arrow in it multiplied by the same $\lambda$. Faint orange lines through $0$ in every direction: every arrow is an eigenvector".to_string()));
    key.push((
        EIGEN,
        r"orange ellipses, for a complex pair: dashed, an ellipse in the plane the map keeps; solid, where it lands, $|\lambda|$ times as large. The curved arrow from the dot is how far round the map slides each point: the same share of the way round for all of them".to_string(),
    ));
    if state.chart {
        key.push((
            EIGEN,
            r"the chart: the three eigenvalues as points of the complex plane, the real part across and the imaginary part up. A real one lies on the line across, a complex pair above and below it. Inside the circle $|\lambda| = 1$ an eigenvalue shrinks what it belongs to (its line, or the pair's ellipses), outside it stretches it".to_string(),
        ));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Eigenvector:", r"an arrow $e$, not $0$, that the map keeps on its own line: $Ae = \lambda e$. The factor $\lambda$ is its eigenvalue (negative: the arrow is turned round; $0$: it lands on $0$).");
    ui::term(ui, "Characteristic polynomial:", r"$\det(A - \lambda I)$, a polynomial of degree 3 in $\lambda$ whose roots are the eigenvalues. A polynomial of odd degree has a real root, so a map of space always has an eigenvector line; the other two roots are real too, or a complex pair.");
    ui::term(ui, "Complex pair:", r"eigenvalues $a \pm bi$ with $b \ne 0$. They have no eigenvector line, but a plane the map sends onto itself; in a slanted frame of that plane, in which a family of ellipses are circles, the map is a turn by $\arg\lambda$ and a scaling by $|\lambda|$.");
    ui::term(ui, "Defective:", "a map with a root of its characteristic polynomial repeated more times than it has directions of eigenvectors for it. Moved a little, it has eigenvector lines close together instead, or a complex pair.");
}

/// "(twice)" and so on, for a root repeated.
fn times(n: usize) -> &'static str {
    match n {
        1 => "",
        2 => " (twice)",
        _ => " (three times)",
    }
}

/// What the numbers say of a root repeated more times than it has directions of
/// eigenvectors.
const DEFECTIVE: &str = "It is repeated more times than it has directions of eigenvectors: the map is defective. Moved a little, the map has eigenvector lines close together instead, or a complex pair.";

/// What the numbers say of a complex pair, with its size, angle and share of the way
/// round written in.
fn pair_note(re: f64, im: f64) -> String {
    let size = re.hypot(im);
    format!(
        r"A complex pair has no eigenvector line. It has a plane instead, which the map sends onto itself, turning every direction in it the same way round. In a slanted frame of that plane (the orange ellipses) the map is a turn by {:.1}° and a scaling by ${}$: each ellipse lands on ${}$ times itself, every point moved ${}$ of the way round (by the area it sweeps).",
        im.atan2(re).to_degrees(),
        num(size, 3),
        num(size, 3),
        num(share_round(re, im), 3)
    )
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts3) {
    for (k, r) in facts.eigen.real.iter().enumerate() {
        ui::readout_colored(ui, &format!(r"eigenvalue $\lambda_{}${}", k + 1, times(r.times)), format!("${}$", num(r.l, 3)), EIGEN);
        let along: Vec<String> = r.along.iter().map(|e| as_drawn(state, *e)).map(|e| tuple(&[e.x, e.y, e.z], 2)).collect();
        match along.as_slice() {
            [e] => ui::readout(ui, "its eigenvectors: the line along", format!("${e}$")),
            [a, b] => ui::readout(ui, "its eigenvectors: the plane through", format!("${a}, {b}$")),
            _ if r.l.abs() < 5e-4 => ui::note(ui, r"Every arrow is an eigenvector, with $\lambda = 0$: everything lands on $0$."),
            _ => ui::note(ui, "Every arrow is an eigenvector: the map multiplies every arrow by the same number."),
        }
        if r.along.len() < r.times {
            ui::note(ui, DEFECTIVE);
        }
    }
    if let Some(p) = facts.eigen.pair {
        ui::readout_colored(ui, r"and a complex pair $\lambda$", format!(r"${} \pm {}i$", num(p.re, 3), num(p.im, 3)), EIGEN);
        ui::readout(ui, r"$|\lambda|$, $\arg\lambda$", format!("${}$, {:.1}°", num(p.re.hypot(p.im), 3), p.im.atan2(p.re).to_degrees()));
        ui::note(ui, &pair_note(p.re, p.im));
    }
    // λ³ − (tr A) λ² + c λ − det A, with c the sum of the three 2 × 2 determinants along the diagonal
    let c = minors(facts.m);
    let term = |v: f64, sign: f64| format!("{} {}", if v * sign < 0.0 { "-" } else { "+" }, num(v.abs(), 3));
    ui::readout(ui, "characteristic polynomial", format!(r"$\lambda^3 {}\lambda^2 {}\lambda {}$", term(facts.trace, -1.0), term(c, 1.0), term(facts.det, -1.0)));
}

/// The sum of the three 2 × 2 determinants along the diagonal: the middle number of the
/// characteristic polynomial.
fn minors(m: DMat3) -> f64 {
    m.x_axis.x * m.y_axis.y - m.y_axis.x * m.x_axis.y + m.x_axis.x * m.z_axis.z - m.z_axis.x * m.x_axis.z + m.y_axis.y * m.z_axis.z - m.z_axis.y * m.y_axis.z
}

// ----- the lines and their handles --------------------------------------------------------

/// The orders in which up to three things can be put.
const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

/// Lines (unit arrows `now`) in the order and with the signs that carry on from the
/// lines `before`: for each place in the order, which of `now` it is and the arrow along
/// it pointing the way the one before it did. With as many lines as before, the order
/// is the one that keeps each line nearest to the one in its place; with more or fewer,
/// the order is as found, each arrow pointing the way of the line before it that it is
/// nearest to.
fn follow(before: &[DVec3], now: &[DVec3]) -> Vec<(usize, DVec3)> {
    let near = |a: DVec3, b: DVec3| a.dot(b).abs();
    let signed = |e: DVec3, like: DVec3| if e.dot(like) < 0.0 { -e } else { e };
    let n = now.len();
    if n > 0 && n == before.len() && n <= 3 {
        let fits = |o: &[usize; 3]| (0..n).map(|j| near(now[o[j]], before[j])).sum::<f64>();
        let order = ORDERS.iter().filter(|o| o.iter().take(n).all(|k| *k < n)).max_by(|a, b| fits(a).total_cmp(&fits(b))).copied().unwrap_or([0, 1, 2]);
        return (0..n).map(|j| (order[j], signed(now[order[j]], before[j]))).collect();
    }
    now.iter()
        .enumerate()
        .map(|(k, e)| {
            let like = before.iter().copied().max_by(|a, b| near(*e, *a).total_cmp(&near(*e, *b)));
            (k, like.map_or(*e, |like| signed(*e, like)))
        })
        .collect()
}

/// An eigenvector pointing the way its arrow was last drawn.
fn as_drawn(state: &State, e: DVec3) -> DVec3 {
    match state.slots.iter().copied().max_by(|a, b| e.dot(*a).abs().total_cmp(&e.dot(*b).abs())) {
        Some(like) if e.dot(like) < 0.0 => -e,
        _ => e,
    }
}

/// For an eigenvalue `l` of `m` that is not repeated: the arrow of length 1 at right
/// angles to the plane the map keeps beside its line (the sum of the other eigenvalues'
/// lines and planes). It is the left eigenvector, which `m − l I` turned over sends to 0.
fn kept_normal(m: DMat3, l: f64) -> Option<DVec3> {
    let (_, s, v) = maps3::svd(m.transpose() - DMat3::IDENTITY * l);
    let n = v.col(2);
    // (a simple root: one direction sent to 0, the other two not)
    (s[1] > 1e-9 * s[0].max(1.0) && n.is_finite()).then(|| n.normalize())
}

/// The matrix with the eigenvector line along `line` and the eigenvalue `l`, doing what
/// `from` does in the plane at right angles to `normal` (which `from` keeps): for x =
/// c·line + (a part in that plane), A x = c·l·line + from·(that part). None if the line
/// comes within [`APART`] of the plane, or the matrix is not one the scene can hold.
fn with_line(from: DMat3, normal: DVec3, line: DVec3, l: f64) -> Option<DMat3> {
    let across = normal.dot(line);
    // (refused also where the numbers are not numbers)
    if across.abs().partial_cmp(&APART.to_radians().sin()) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let m = from + maps3::outer(line * l - from * line, normal) * (1.0 / across);
    (m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX as f64)).then_some(m)
}

/// The matrix a dragged tip asks for: the dragged line through `p`, with the eigenvalue
/// that puts its landed arrow's tip at `p` (pointing on from the line as it was), the
/// rest as it was. None if refused (see [`with_line`]).
fn dragged(held: &Held, p: DVec3) -> Option<(DMat3, DVec3)> {
    let line = match p.try_normalize() {
        Some(d) if d.dot(held.line) < 0.0 => -d,
        Some(d) => d,
        None => held.line,
    };
    with_line(held.from, held.normal, line, p.dot(line)).map(|m| (m, line))
}

/// Is a tip at `tip` (in space after the map) clear of the scene's own handles: the
/// columns' tips, and the inputs and where they land?
fn clear_of_handles(f: &Frame, cx: &Cx, tip: Vec3) -> bool {
    let Some(at) = on_screen(f, cx.now.at(tip)) else { return false };
    let mut others: Vec<Vec3> = columns(cx.a).iter().map(|c| cx.now.at(*c)).collect();
    others.extend([cx.was.at(cx.v), cx.now.at(cx.a * cx.v)]);
    if let Some(w) = cx.w {
        others.extend([cx.was.at(w), cx.now.at(cx.a * w)]);
    }
    others.iter().filter_map(|p| on_screen(f, *p)).all(|p| (p - at).length() >= CLEAR)
}

/// An eigenvector line as it is drawn.
struct Line {
    /// Its place in the order of the handles.
    slot: usize,
    /// Its place among the real eigenvalues (as the numbers count them).
    real: usize,
    e: DVec3,
    l: f64,
    times: usize,
}

/// The name written at a line's landed arrow.
fn line_name(line: &Line) -> String {
    let value = format!(r"$\lambda_{} = {}$", line.real + 1, num(line.l, 2));
    match line.times {
        1 => value,
        2 => format!("{value} (twice; this line only)"),
        _ => format!("{value} (three times; this line only)"),
    }
}

/// The name written on a plane of eigenvectors.
fn plane_name(real: usize, l: f64, times: usize) -> String {
    let value = format!(r"$\lambda_{} = {}$", real + 1, num(l, 2));
    if times == 2 {
        format!("{value} for every arrow in this plane")
    } else {
        format!("{value} (three times): every arrow in this plane, and no other")
    }
}

/// The name written when every arrow is an eigenvector.
fn every_name(l: f64) -> String {
    if l.abs() < 5e-4 {
        r"every arrow lands on $0$: each is an eigenvector, with $\lambda = 0$".to_string()
    } else {
        format!(r"every line through $0$ stays on itself: $\lambda = {}$", num(l, 2))
    }
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    hold(f, OWN..OWN + 4);
    if !f.ptr.down || !cx.settled || !state.handles {
        state.held = None;
    }
    let (was, now, split) = (cx.was, cx.now, cx.split);
    let facts = cx.facts.clone();
    let eigen = &facts.eigen;
    // (a line or a plane the map keeps is the same in space before the map and after
    // it: side by side, it is drawn in both)
    let both: Vec<Space> = if split { vec![was, now] } else { vec![now] };

    // the lines, each in its slot
    let found: Vec<(usize, DVec3)> = eigen.real.iter().enumerate().filter_map(|(k, r)| if let [e] = r.along.as_slice() { Some((k, *e)) } else { None }).collect();
    let placed = follow(&state.slots, &found.iter().map(|(_, e)| *e).collect::<Vec<_>>());
    state.slots = placed.iter().map(|(_, e)| *e).collect();
    let lines: Vec<Line> = placed
        .iter()
        .enumerate()
        .map(|(slot, (i, e))| {
            let r = &eigen.real[found[*i].0];
            Line { slot, real: found[*i].0, e: *e, l: r.l, times: r.times }
        })
        .collect();
    for line in &lines {
        let e = line.e.as_vec3();
        let landed = e * line.l as f32;
        for space in &both {
            space.dashed(f, -e * REACH, e * REACH, 1.5, EIGEN.a(0.8));
        }
        cx.busy(f, now, -e * 2.5, e * 2.5);
        was.arrow(f, Vec3::ZERO, e, 1.3, EIGEN.a(0.7));
        cx.arrow(f, now, landed, 2.4, EIGEN);
        cx.name(("eigen", line.slot), now, if landed.length() > 0.05 { landed } else { e }, line_name(line), 13.0, EIGEN);
    }

    for (k, r) in eigen.real.iter().enumerate() {
        match r.along.as_slice() {
            [e0, e1] => {
                // a plane of eigenvectors: all of it is multiplied alike
                let (e0, e1) = (e0.as_vec3(), e1.as_vec3());
                for space in &both {
                    space.plane(f, Vec3::ZERO, e0, e1, 1.8, EIGEN);
                }
                cx.name(("eigenplane", k), now, (e0 + e1) * 1.4, plane_name(k, r.l, r.times), 13.0, EIGEN);
            }
            [_, _, _] => {
                // every line through 0 stays on itself: a few of them, faint
                for d in [Vec3::new(1.0, 1.0, 1.0), Vec3::new(-1.0, 1.0, 1.0), Vec3::new(1.0, -1.0, 1.0), Vec3::new(1.0, 1.0, -1.0)] {
                    let d = d.normalize() * 2.6;
                    for space in &both {
                        space.dashed(f, -d, d, 1.1, EIGEN.a(0.45));
                    }
                    cx.busy(f, now, -d, d);
                }
                cx.name("every", now, Vec3::new(-1.0, 1.0, 1.0).normalize() * 2.6, every_name(r.l), 12.5, EIGEN);
            }
            _ => {}
        }
    }

    // the handles: the tips of the landed arrows of the roots that are not repeated
    if state.handles && cx.settled {
        match state.held {
            // (while one is held it alone is offered, where it was last put: it may have
            // no arrow to hang on this frame, its eigenvalue having met another's)
            Some(h) => {
                let mut p = h.at;
                if now.drag(f, HANDLE + h.slot as u32, &mut p, EIGEN) {
                    if let Some((m, line)) = dragged(&h, p.as_dvec3()) {
                        cx.wish = Some(m.as_mat3());
                        state.held = Some(Held { line, at: p, ..h });
                    }
                }
            }
            None => {
                for line in lines.iter().filter(|l| l.times == 1) {
                    let tip = (line.e * line.l).as_vec3();
                    if !clear_of_handles(f, cx, tip) {
                        continue;
                    }
                    let mut p = tip;
                    if now.drag(f, HANDLE + line.slot as u32, &mut p, EIGEN) {
                        if let Some(normal) = kept_normal(facts.m, line.l) {
                            let held = Held { slot: line.slot, from: facts.m, normal, line: line.e, at: tip };
                            state.held = Some(match dragged(&held, p.as_dvec3()) {
                                Some((m, line)) => {
                                    cx.wish = Some(m.as_mat3());
                                    Held { line, at: p, ..held }
                                }
                                None => held,
                            });
                        }
                    }
                }
            }
        }
    }

    if let Some(pair) = eigen.pair {
        let axis = lines.first().map(|l| l.e);
        draw_turning(f, cx, pair, axis);
    }
    if state.chart {
        draw_chart(f, cx);
    }
}

// ----- a complex pair: the ellipses the map turns round --------------------------------------

/// The map within a plane it keeps: its 2 × 2 matrix in the plane's frame (two unit
/// arrows at right angles).
fn within(m: DMat3, plane: [DVec3; 2]) -> DMat2 {
    let [p, q] = plane;
    let (mp, mq) = (m * p, m * q);
    DMat2::from_cols(DVec2::new(p.dot(mp), q.dot(mp)), DVec2::new(p.dot(mq), q.dot(mq)))
}

/// For a 2 × 2 map `m` with eigenvalues re ± i·im (im > 0): the frame F = [f₁, f₂] in
/// which it is a turn by θ = arg λ scaled by |λ|, m F = |λ| F R(θ).
///
/// If p + i q' is an eigenvector for re + i·im, then m p = re p − im q' and
/// m q' = im p + re q': with q = −q' that is the turn above.
fn turning_frame(m: DMat2, re: f64, im: f64) -> DMat2 {
    let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
    // an eigenvector from whichever row of m − λI is the longer (for a complex pair
    // b and c are both other than 0, of opposite signs)
    let (p, q) = if b.abs() >= c.abs() { (DVec2::new(b, re - a), DVec2::new(0.0, im)) } else { (DVec2::new(re - d, c), DVec2::new(im, 0.0)) };
    DMat2::from_cols(p, -q)
}

/// How far round its ellipse the map moves every point, as a share of the whole way:
/// arg λ over a full turn (the share of the ellipse's area it sweeps on the way).
fn share_round(re: f64, im: f64) -> f64 {
    im.atan2(re) / std::f64::consts::TAU
}

/// The longest half-axis the drawn ellipse may have (where the slanted frame is very
/// slanted, as it is near a root repeated, the ellipse of the area of the unit circle
/// is long and thin).
const LONGEST: f64 = 3.0;

/// The ellipse drawn for a complex pair: its points are `axes[0] cos t + axes[1] sin t`,
/// and the map sends the point at t to `size` times the point at t + `turn`.
#[derive(Clone, Copy, Debug)]
struct Turning {
    axes: [DVec3; 2],
    size: f64,
    turn: f64,
}

impl Turning {
    /// For the complex pair of `m` whose plane is `plane` (two unit arrows at right
    /// angles): the ellipse of the family with the area of the unit circle, or a smaller
    /// one if that is longer than [`LONGEST`].
    fn of(m: DMat3, plane: [DVec3; 2]) -> Option<Turning> {
        let inner = within(m, plane);
        // (the pair as the map within the plane has it, so that the frame fits it exactly)
        let re = 0.5 * (inner.x_axis.x + inner.y_axis.y);
        let im = (inner.determinant() - re * re).max(0.0).sqrt();
        if im.is_nan() || im <= 0.0 {
            return None;
        }
        let frame = turning_frame(inner, re, im);
        let area = frame.determinant().abs();
        // the longest half-axis of the ellipse F(unit circle): the root of the larger
        // eigenvalue of F Fᵀ
        let g = frame * frame.transpose();
        let half = 0.5 * (g.x_axis.x + g.y_axis.y);
        let longest = (half + (0.25 * (g.x_axis.x - g.y_axis.y).powi(2) + g.y_axis.x.powi(2)).sqrt()).sqrt();
        let scale = (1.0 / area.sqrt()).min(LONGEST / longest);
        let frame = frame * scale;
        let axes = [plane[0] * frame.x_axis.x + plane[1] * frame.x_axis.y, plane[0] * frame.y_axis.x + plane[1] * frame.y_axis.y];
        let t = Turning { axes, size: re.hypot(im), turn: im.atan2(re) };
        (t.axes.iter().all(|a| a.is_finite()) && scale.is_finite()).then_some(t)
    }

    fn point(&self, t: f64) -> DVec3 {
        self.axes[0] * t.cos() + self.axes[1] * t.sin()
    }

    /// Where on the ellipse the arrow `toward` points (it is taken into the plane): the
    /// value of t there.
    fn at(&self, toward: DVec3) -> f64 {
        let (p, q) = (self.axes[0], self.axes[1]);
        // toward ≈ a p + b q, by least squares (exact for an arrow in the plane)
        let (pp, pq, qq) = (p.dot(p), p.dot(q), q.dot(q));
        let det = pp * qq - pq * pq;
        let (tp, tq) = (toward.dot(p), toward.dot(q));
        let (a, b) = ((qq * tp - pq * tq) / det, (pp * tq - pq * tp) / det);
        let t = b.atan2(a);
        if t.is_finite() {
            t
        } else {
            0.0
        }
    }
}

/// Where the slide round starts: the part in the plane of the input v, taken along the
/// real eigenvector line (the part of v the map turns); with a little of the plane's
/// first arrow, so that it is a direction even when v lies on that line.
fn slide_from(plane: [DVec3; 2], axis: Option<DVec3>, v: DVec3) -> DVec3 {
    let normal = plane[0].cross(plane[1]);
    let part = match axis {
        Some(e) if normal.dot(e).abs() > 1e-6 => v - e * (normal.dot(v) / normal.dot(e)),
        _ => v - normal * normal.dot(v),
    };
    let toward = part + plane[0] * 0.02;
    if toward.is_finite() {
        toward
    } else {
        plane[0]
    }
}

/// The ellipse in the plane of a complex pair, where it lands, and how far round the
/// map moves one of its points.
fn draw_turning(f: &mut Frame, cx: &mut Cx, pair: Pair3, axis: Option<DVec3>) {
    let (was, now, split) = (cx.was, cx.now, cx.split);
    let Some(t) = Turning::of(cx.facts.m, pair.plane) else { return };
    let start = t.at(slide_from(pair.plane, axis, cx.v.as_dvec3()));
    let point = |at: f64, s: f64| (t.point(at) * s).as_vec3();
    const ROUND: usize = 96;
    let ring = |s: f64| -> Vec<Vec3> { (0..=ROUND).map(|i| point(start + std::f64::consts::TAU * i as f64 / ROUND as f64, s)).collect() };
    let (before, after) = (ring(1.0), ring(t.size));
    // the plane, as the ellipse filled faintly (in each space, the one drawn solid there)
    fan(f, was, &before, EIGEN.a(0.012));
    if split {
        fan(f, now, &after, EIGEN.a(0.012));
    }
    dashed_loop(f, OWN, was, &before, 48, 1.4, EIGEN.a(0.75));
    if split {
        dashed_loop(f, OWN + 1, now, &before, 48, 1.1, EIGEN.a(0.4));
    }
    own_path(f, OWN + 2, now, &after, 1.8, EIGEN.a(0.9));
    for ring in [&before, &after] {
        for pair in ring.iter().step_by(4).collect::<Vec<_>>().windows(2) {
            cx.busy(f, now, *pair[0], *pair[1]);
        }
    }
    // the slide round: a point scaled by |λ| (out along its ray), then slid round the
    // ellipse it has landed on, to where the map sends it
    let (from, scaled) = (point(start, 1.0), point(start, t.size));
    now.dashed(f, from, scaled, 1.2, EIGEN.a(0.7));
    // The arrow's head about 16 pixels long on the screen (less on an arc too short for
    // that, so that the head grows with it and nothing jumps), found along the arc,
    // which is drawn up to where the head begins.
    let end = start + t.turn;
    let screen = |at: f64| on_screen(f, now.at(point(at, t.size)));
    let base = match (screen(start), screen(end)) {
        (Some(a), Some(b)) => {
            let head = (0.5 * (a - b).length()).min(16.0);
            let (mut lo, mut hi) = (start, end);
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                if screen(mid).is_some_and(|p| (p - b).length() >= head) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        }
        _ => start + 0.8 * t.turn,
    };
    const ARC: usize = 40;
    let arc = |upto: f64| -> Vec<Vec3> { (0..=ARC).map(|i| point(start + (upto - start) * i as f64 / ARC as f64, t.size)).collect() };
    own_path(f, OWN + 3, now, &arc(base), 2.6, EIGEN);
    now.arrow(f, point(base, t.size), point(end, t.size), 2.6, EIGEN);
    now.dot(f, scaled, 7.0, EIGEN);
    was.dot(f, from, 5.0, EIGEN.a(0.8));
    for pair in arc(end).windows(2) {
        cx.busy(f, now, pair[0], pair[1]);
    }
    cx.busy(f, now, from, scaled);
    // its one line of words, on the far side of the landed ellipse from the slide
    let far = point(start + 0.5 * t.turn + std::f64::consts::PI, t.size);
    let long = turning_name(pair.re, pair.im, false);
    let name = if f.text_size(&long, 12.5).x > 0.4 * f.view_size().x { turning_name(pair.re, pair.im, true) } else { long };
    cx.name("ellipse", now, far, name, 12.5, EIGEN);
}

/// The words on the picture for a complex pair (`short`, for a narrow picture).
fn turning_name(re: f64, im: f64, short: bool) -> String {
    let (size, round) = (num(re.hypot(im), 2), num(share_round(re, im), 2));
    if short {
        format!(r"$\times {size}$, ${round}$ of the way round")
    } else {
        format!(r"the ellipse lands on ${size}$ times itself, ${round}$ of the way round")
    }
}

// ----- the chart of the eigenvalues ------------------------------------------------------------

/// The three roots of the characteristic polynomial as points of the complex plane
/// (each real one as many times as it is repeated), each with the name of what it is.
fn roots(eigen: &Eigen3) -> Vec<(DVec2, String)> {
    let mut out = Vec::with_capacity(3);
    for (k, r) in eigen.real.iter().enumerate() {
        for n in 0..r.times {
            // (a repeated root is named once, the others lie under its dot)
            let name = if n > 0 { String::new() } else { format!(r"$\lambda_{}${}", k + 1, times(r.times)) };
            out.push((DVec2::new(r.l, 0.0), name));
        }
    }
    if let Some(p) = eigen.pair {
        out.push((DVec2::new(p.re, p.im), r"$\lambda$".to_string()));
        out.push((DVec2::new(p.re, -p.im), r"$\bar\lambda$".to_string()));
    }
    out.truncate(3);
    out
}

/// The ranges of the real part (across) and the imaginary part (up) the chart shows on
/// a rectangle `width` by `height` pixels: the same scale both ways, so that the circle
/// is round, reaching at least 1.3 and a fifth beyond the largest eigenvalue's size
/// along the shorter side. A function of the matrix alone, and with no jump in it.
fn chart_ranges(radius: f64, width: f32, height: f32) -> ([f64; 2], [f64; 2]) {
    let r = if radius.is_finite() { (1.2 * radius).max(1.3) } else { 1.3 };
    let (w, h) = (width.max(1.0) as f64, height.max(1.0) as f64);
    let (x, y) = if w >= h { (r * w / h, r) } else { (r, r * h / w) };
    ([-x, x], [-y, y])
}

/// The first of `texts` that is no wider than `room` at `size` (the last if none is).
fn fitting<'t>(f: &Frame, texts: &[&'t str], size: f32, room: f32) -> &'t str {
    texts.iter().find(|t| f.text_size(t, size).x <= room).or(texts.last()).copied().unwrap_or("")
}

/// Room for a chart of up to `want` (logical pixels), narrower on a narrow picture: and
/// on one too narrow for charts side by side with the picture (a phone), only if no
/// other chart has been placed.
pub(super) fn chart_room(f: &Frame, cx: &mut Cx, want: Vec2) -> Option<plot::Rect> {
    let view = f.view_size();
    if view.x < 700.0 && cx.charts > 0.0 {
        return None;
    }
    // (`Cx::chart` keeps a chart to the right 55% of the picture, 16 pixels in)
    let width = want.x.min(view.x * 0.55 - 17.0);
    if width < 170.0 {
        return None;
    }
    cx.chart(f, Vec2::new(width, want.y))
}

const CHART_TITLE: [&str; 2] = [r"the eigenvalues $\lambda$, in the complex plane", r"the eigenvalues $\lambda$"];
const CHART_CIRCLE: [&str; 2] = [r"inside $|\lambda| = 1$: shrinks; outside: stretches", r"inside $|\lambda| = 1$: shrinks"];

/// The chart: the complex plane, the circle |λ| = 1, and the three eigenvalues on it.
fn draw_chart(f: &mut Frame, cx: &mut Cx) {
    let facts = cx.facts.clone();
    let narrow = f.view_size().x < 700.0;
    // (on a narrow picture with the two spaces one above the other, space after the map
    // fills the lower half, and the chart would hide the half of it it lies over)
    if narrow && cx.split {
        return;
    }
    let Some((min, max)) = chart_room(f, cx, Vec2::new(250.0, if narrow { 206.0 } else { 240.0 })) else { return };
    hud_panel(f, min, max);
    let rect = (min + Vec2::new(34.0, 50.0), max - Vec2::new(14.0, 40.0));
    let (x, y) = chart_ranges(facts.spectral_radius(), rect.1.x - rect.0.x, rect.1.y - rect.0.y);
    let chart = plot::Plot::new(rect, x, y);
    let room = max.x - min.x - 20.0;
    f.text_px(min + Vec2::new(10.0, 8.0), fitting(f, &CHART_TITLE, 12.0, room), 12.0, pal::TEXT, Align2::LEFT_TOP);
    f.text_px(min + Vec2::new(10.0, 25.0), fitting(f, &CHART_CIRCLE, 11.0, room), 11.0, EIGEN.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.x_axis(f, "real part", 10.5);
    chart.y_axis(f, "", 10.5);
    // inside the circle, faintly; the circle; the two axes through 0
    let half = |x: f64| (1.0 - x * x).max(0.0).sqrt();
    chart.band(f, -1.0, 1.0, 48, EIGEN.a(0.025), |x| -half(x), half);
    const ROUND: usize = 96;
    chart.path(f, plot::CURVES, (0..=ROUND).map(|i| (i as f64 / ROUND as f64 * std::f64::consts::TAU).sin_cos()).map(|(s, c)| (c, s)), 1.2, pal::DIM);
    chart.hline(f, plot::MARKS, 0.0, 1.0, pal::DIM.a(0.6), false);
    chart.vline(f, plot::MARKS, 0.0, 1.0, pal::DIM.a(0.6), false);
    chart.text(f, 0.0, chart.y[1], Vec2::new(4.0, 2.0), "imaginary part", 10.0, pal::DIM, Align2::LEFT_TOP);
    // the three roots: dots of a fixed number, each named beside it
    let roots = roots(&facts.eigen);
    let mut named: Vec<Vec2> = Vec::new();
    for (z, name) in &roots {
        let at = chart.at(z.x, z.y);
        if !at.is_finite() {
            continue;
        }
        let p = f.hud(at);
        plot::dot_batch(f, RIMS).push(p, 13.0, Color::hex(0x0D111B));
        plot::dot_batch(f, DOTS).push(p, 9.0, EIGEN.mix(pal::WHITE, 0.45));
        if name.is_empty() {
            continue;
        }
        // above a dot on the line across or of the upper one of a pair, below the lower;
        // below, too, a real one whose name above would run into one named before it
        let size = f.text_size(name, 11.0);
        let up = z.y > 0.0 || (z.y == 0.0 && !named.iter().any(|q| (q.y < at.y) && (q.x - at.x).abs() < size.x + 4.0));
        let place = if up { at + Vec2::new(0.0, -8.0) } else { at + Vec2::new(0.0, 8.0) };
        f.text_px(place, name.as_str(), 11.0, EIGEN.mix(pal::TEXT, 0.6), if up { Align2::CENTER_BOTTOM } else { Align2::CENTER_TOP });
        named.push(if up { at - Vec2::new(0.0, 1.0) } else { at + Vec2::new(0.0, 1.0) });
    }
}

// ----- curves in batches of their own -------------------------------------------------------

/// A batch of lines for a curve that comes and goes with the map (an ellipse that is
/// there only for a complex pair), or whose dashes are counted along it: in the batch
/// everything else is drawn in, such a curve would put every point drawn after it out of
/// its place, which `eidos motion` sees as a jump. Drawn as the scene's other lines are.
/// Kinds 0 to 3 are this layer's, 4 to 7 the stretch layer's, 8 to 12 the undo layer's.
pub(super) fn own<'b>(f: &'b mut Frame<'_>, k: u8) -> &'b mut crate::gfx::draw::LineBatch {
    f.dl.lines_with(LineKind::Blend, LineStyle { fade_power: 300.0 + k as f32, ..Default::default() })
}

/// Make the batches `ks` in this frame, whether anything is drawn in them or not: a batch
/// left empty for a frame is let go, and when it comes back it comes after all the
/// others, which to `eidos motion` seems to make every batch it passed jump. (One
/// invisible point each, at the corner of the view.)
pub(super) fn hold(f: &mut Frame, ks: std::ops::Range<u8>) {
    let corner = f.hud(Vec2::ZERO);
    for k in ks {
        own(f, k).segment(corner, corner, 1.0, Color::CLEAR);
    }
}

/// A curve of a space, in batch `k`.
pub(super) fn own_path(f: &mut Frame, k: u8, space: Space, points: &[Vec3], width: f32, color: Color) {
    let batch = own(f, k);
    batch.brk();
    for p in points {
        batch.push(space.at(*p), width, color);
    }
    batch.brk();
}

/// A closed curve of a space (its last point the same as its first), dashed, in batch
/// `k`: `dashes` dashes spread evenly along its length in space, so that their number
/// is the same in every frame and each slides along as the curve changes.
pub(super) fn dashed_loop(f: &mut Frame, k: u8, space: Space, points: &[Vec3], dashes: usize, width: f32, color: Color) {
    if points.len() < 2 || dashes == 0 {
        return;
    }
    let mut along = vec![0.0f32; points.len()];
    for i in 1..points.len() {
        along[i] = along[i - 1] + (points[i] - points[i - 1]).length();
    }
    let total = along[along.len() - 1];
    let step = total / dashes as f32;
    // the point of the curve at a length along it
    let at = |l: f32| -> Vec3 {
        let i = along.partition_point(|a| *a <= l).max(1).min(along.len() - 1);
        let piece = (along[i] - along[i - 1]).max(1e-9);
        points[i - 1].lerp(points[i], ((l - along[i - 1]) / piece).max(0.0).min(1.0))
    };
    let batch = own(f, k);
    for j in 0..dashes {
        batch.brk();
        for part in [0.0, 0.275, 0.55] {
            batch.push(space.at(at((j as f32 + part) * step)), width, color);
        }
    }
    batch.brk();
}

/// A flat closed curve of a space (its last point the same as its first) filled, as a
/// fan of triangles from its middle. Not one thinner than a pixel, whose slivers of
/// triangles the picture does not show and the renderer can make a blot of.
pub(super) fn fan(f: &mut Frame, space: Space, points: &[Vec3], color: Color) {
    let n = points.len().saturating_sub(1);
    if n < 3 {
        return;
    }
    let middle = points[..n].iter().copied().sum::<Vec3>() / n as f32;
    // (as thick as twice the area over the length round it: a strip of that width)
    let area: f32 = points.windows(2).map(|p| (p[0] - middle).cross(p[1] - middle).length() * 0.5).sum();
    let round: f32 = points.windows(2).map(|p| (p[1] - p[0]).length()).sum();
    let pixel = f.cam.world_per_px(space.at(middle)) * f.px;
    if !(middle.is_finite() && 2.0 * area >= pixel * round) {
        return;
    }
    for pair in points.windows(2) {
        f.dl.tris_alpha.tri(space.at(middle), space.at(pair[0]), space.at(pair[1]), color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::{apart, rows, size};

    fn random(rng: &mut Rng, spread: f64) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * spread))
    }

    fn arrow(rng: &mut Rng) -> DVec3 {
        DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64)
    }

    /// What the picture, the key and the numbers say of a complex pair: the ellipse
    /// drawn lies in the plane the map keeps, and the map sends each of its points to
    /// |λ| times the point arg λ further round, so that the ellipse lands on |λ| times
    /// itself; in the frame of its two arrows the map is a turn by arg λ scaled by
    /// |λ|; the share of the way round is the share of the area swept; the ellipse has
    /// the area of the unit circle unless it would be too long; and the slide starts
    /// where the part of v that the map turns points.
    #[test]
    fn a_complex_pair_turns_an_ellipse_onto_a_multiple_of_itself() {
        let mut rng = Rng::new(84);
        let mut pairs = 0;
        let mut long = 0;
        let mut matrices: Vec<DMat3> = (0..600).map(|i| random(&mut rng, if i % 4 == 0 { 30.0 } else { 1.2 })).collect();
        // the scene's opening matrix, a turn, a turn and a mirror, a skew-symmetric map
        matrices.extend([LinearMap3::create().m.as_dmat3(), maps3::turn(DVec3::new(1.0, 2.0, 0.5).normalize(), 0.7), maps3::turn(DVec3::Z, 2.5) * maps3::mirror(DVec3::Z), rows([[0.0, -1.0, 2.0], [1.0, 0.0, -0.5], [-2.0, 0.5, 0.0]])]);
        for m in matrices {
            let facts = Facts3::of(m);
            let Some(p) = facts.eigen.pair else { continue };
            pairs += 1;
            let t = Turning::of(m, p.plane).unwrap_or_else(|| panic!("{m}"));
            let scale = size(m).max(1.0);
            let normal = p.plane[0].cross(p.plane[1]);
            assert!((t.size - p.re.hypot(p.im)).abs() < 1e-6 * scale && (t.turn - p.im.atan2(p.re)).abs() < 1e-6, "{m}");
            for a in t.axes {
                assert!(a.dot(normal).abs() < 1e-9 * a.length().max(1.0), "{m}");
            }
            // the frame: m [a₁ a₂] = |λ| [a₁ a₂] R(θ)
            let (c, s) = (t.turn.cos(), t.turn.sin());
            assert!((m * t.axes[0] - (t.axes[0] * c + t.axes[1] * s) * t.size).length() < 1e-8 * scale * t.axes[0].length().max(1.0), "{m}");
            assert!((m * t.axes[1] - (t.axes[1] * c - t.axes[0] * s) * t.size).length() < 1e-8 * scale * t.axes[1].length().max(1.0), "{m}");
            for k in 0..24 {
                let at = k as f64 * 0.27;
                assert!((m * t.point(at) - t.point(at + t.turn) * t.size).length() < 1e-8 * scale * LONGEST, "{m}");
            }
            // its area, π |a₁ × a₂|, is the unit circle's, or its longest half-axis is the most allowed
            let area = t.axes[0].cross(t.axes[1]).length();
            let longest = (0..720).map(|k| t.point(k as f64 * std::f64::consts::TAU / 720.0).length()).fold(0.0, f64::max);
            assert!(longest <= LONGEST + 1e-9, "{m}");
            if (area - 1.0).abs() > 1e-9 {
                assert!(area < 1.0 && (longest - LONGEST).abs() < 1e-3, "{m}: {area} {longest}");
                long += 1;
            }
            // the share of the way round is the share of the ellipse's area swept
            let sweep: Vec<DVec3> = std::iter::once(DVec3::ZERO).chain((0..=400).map(|k| t.point(t.turn * k as f64 / 400.0))).collect();
            let swept = (0..sweep.len()).map(|i| sweep[i].cross(sweep[(i + 1) % sweep.len()])).sum::<DVec3>().length() * 0.5;
            assert!((swept / (std::f64::consts::PI * area) - share_round(p.re, p.im)).abs() < 1e-4, "{m}");
            assert!(share_round(p.re, p.im) > 0.0 && share_round(p.re, p.im) < 0.5);
            // the slide starts where the turned part of v points: v less its part along
            // the real eigenvector line lies in the plane, and the point is on its ray
            let e = facts.eigen.real[0].along[0];
            let v = arrow(&mut rng);
            let toward = slide_from(p.plane, Some(e), v);
            let part = toward - p.plane[0] * 0.02;
            assert!(part.dot(normal).abs() < 1e-9 * v.length().max(1.0) && (v - part).cross(e).length() < 1e-9 * v.length().max(1.0) * (1.0 + 1.0 / normal.dot(e).abs()), "{m}");
            let start = t.point(t.at(toward));
            assert!(start.cross(toward).length() < 1e-7 * toward.length() * start.length().max(1.0) && start.dot(toward) > 0.0, "{m}");
            // and with v on the line, or at 0, it is still a direction
            assert!(t.at(slide_from(p.plane, Some(e), e * 2.0)).is_finite() && t.at(slide_from(p.plane, Some(e), DVec3::ZERO)).is_finite());
            for short in [false, true] {
                assert!(crate::typeset::inspect(&turning_name(p.re, p.im, short)).error.is_none());
            }
            assert!(crate::typeset::inspect(&pair_note(p.re, p.im)).error.is_none());
        }
        assert!(pairs > 150 && long > 0, "{pairs} pairs, {long} long");
    }

    /// Dragging the tip of a landed arrow: the dragged line goes through the tip and its
    /// arrow lands where the tip was put; the other eigenvectors keep their eigenvalues,
    /// and a complex pair its plane and what the map does in it; lines brought within
    /// the least angle of the plane the map keeps beside them are refused; and the
    /// eigenvalue may pass the others, the matrix moving on without a jump.
    #[test]
    fn a_dragged_eigenvector_sets_its_line_and_its_eigenvalue() {
        let mut rng = Rng::new(85);
        let (mut done, mut refused, mut with_pair) = (0, 0, 0);
        for i in 0..600 {
            let m = random(&mut rng, 1.3);
            let facts = Facts3::of(m);
            let scale = size(m).max(1.0);
            let Some((k, r)) = facts.eigen.real.iter().enumerate().find(|(_, r)| r.times == 1 && r.along.len() == 1) else { continue };
            let (e, l) = (r.along[0], r.l);
            let normal = kept_normal(m, l).unwrap_or_else(|| panic!("{m}"));
            // (the plane kept beside the line is the other eigenvectors', and the pair's)
            let held = Held { slot: 0, from: m, normal, line: e, at: (e * l).as_vec3() };
            // to where it is now: the same matrix (if the line is not refused already)
            if let Some((same, _)) = dragged(&held, e * l) {
                assert!(apart(same, m) < 1e-7 * scale, "{m}: {same}");
            }
            let p = arrow(&mut rng) * 1.5;
            match dragged(&held, p) {
                Some((n, line)) => {
                    done += 1;
                    assert!((n * line - p).length() < 1e-8 * size(n).max(1.0) && line.cross(p).length() < 1e-12 * p.length().max(1.0) && line.dot(e) >= 0.0, "{m}");
                    for (_, other) in facts.eigen.real.iter().enumerate().filter(|(j, _)| *j != k) {
                        for d in &other.along {
                            assert!((n * *d - *d * other.l).length() < 1e-7 * size(n).max(1.0), "{m}: {n}");
                        }
                    }
                    if let Some(pair) = facts.eigen.pair {
                        with_pair += 1;
                        for q in pair.plane {
                            assert!((n * q - m * q).length() < 1e-8 * size(n).max(1.0), "{m}: {n}");
                        }
                    }
                    assert!(n.to_cols_array().iter().all(|x| x.abs() <= ENTRY_MAX as f64));
                    // the angle between the line and the kept plane is at least the least allowed
                    assert!(line.dot(normal).abs() >= APART.to_radians().sin() - 1e-12);
                }
                None => {
                    refused += 1;
                    let d = p.normalize();
                    assert!(d.dot(normal).abs() <= APART.to_radians().sin() + 1e-12 || p.length() > 30.0, "{m} to {p} refused");
                }
            }
            if i % 50 == 0 {
                // a line pushed into the kept plane is refused
                let inside = (p - normal * normal.dot(p)).normalize() * 1.2;
                assert!(dragged(&held, inside).is_none());
            }
        }
        assert!(done > 250 && with_pair > 50, "{done} {with_pair} {refused}");
        // the dragged eigenvalue passes the others: the matrix moves on evenly, and the
        // tip through 0 turns the eigenvalue negative without the line flipping
        let m = DMat3::from_diagonal(DVec3::new(2.0, 1.0, 0.5));
        let held = Held { slot: 0, from: m, normal: DVec3::X, line: DVec3::X, at: Vec3::X * 2.0 };
        let mut last: Option<DMat3> = None;
        for k in 0..=300 {
            let p = DVec3::new(3.0 - 4.0 * k as f64 / 300.0, 0.0, 0.0);
            let (n, line) = dragged(&held, p).unwrap();
            assert!((line - DVec3::X).length() < 1e-12 && (n * DVec3::X - p).length() < 1e-9, "{n} at {p}");
            if let Some(was) = last {
                assert!(apart(n, was) < 0.03);
            }
            last = Some(n);
        }
        // a repeated root has no handle: there is no one plane beside its line
        assert!(kept_normal(DMat3::from_diagonal(DVec3::new(2.0, 2.0, 5.0)), 2.0).is_none());
        assert!(kept_normal(DMat3::from_diagonal(DVec3::new(2.0, 2.0, 5.0)), 5.0).is_some_and(|n| n.cross(DVec3::Z).length() < 1e-9));
    }

    /// The lines keep their places and their sides from one frame to the next: an
    /// arrow found pointing the other way is turned back, and lines found in another
    /// order go back to their places.
    #[test]
    fn the_lines_keep_their_places_and_their_sides() {
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        let tilted = DVec3::new(0.05, -1.0, 0.02).normalize();
        assert_eq!(follow(&[x, y, z], &[z, -x, tilted]), vec![(1, x), (2, -tilted), (0, z)]);
        assert_eq!(follow(&[], &[y, -x]), vec![(0, y), (1, -x)]);
        // as many lines as before or not, each arrow points the way the nearest one did
        assert_eq!(follow(&[x, y], &[-x]), vec![(0, x)]);
        assert_eq!(follow(&[-x], &[x, y]), vec![(0, -x), (1, y)]);
        let state = State { slots: vec![-x, y], ..Default::default() };
        assert_eq!(as_drawn(&state, x), -x);
        assert_eq!(as_drawn(&state, -y), y);
        assert_eq!(as_drawn(&State::default(), x), x);
    }

    /// What the numbers say of a defective root: moved a little, the map has two
    /// eigenvector lines close together, or a complex pair. And what they say of a
    /// plane of eigenvectors, and of every direction, is what the facts are.
    #[test]
    fn repeated_roots_are_told_as_they_are() {
        let mut rng = Rng::new(86);
        let defective = [
            rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]]),
            rows([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]]),
            rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            rows([[-0.5, 2.0, 0.3], [0.0, -0.5, 0.7], [0.0, 0.0, 1.5]]),
        ];
        for d in defective {
            // (seen through a slanted frame too, so that the lines are not the axes)
            let frame = maps3::turn(DVec3::new(0.3, -0.7, 0.4).normalize(), 0.9) * DMat3::from_diagonal(DVec3::new(1.0, 1.3, 0.8));
            for m in [d, frame * d * frame.inverse()] {
                let facts = Facts3::of(m);
                assert!(facts.eigen.real.iter().any(|r| r.along.len() < r.times), "{m}: {:?}", facts.eigen);
                for _ in 0..40 {
                    let moved = m + random(&mut rng, 1e-4);
                    let f = Facts3::of(moved);
                    let lines: Vec<DVec3> = f.eigen.real.iter().flat_map(|r| r.along.iter().copied()).collect();
                    let close = (0..lines.len()).any(|i| (0..i).any(|j| lines[i].dot(lines[j]).abs() > 15f64.to_radians().cos()));
                    assert!(close || f.eigen.pair.is_some() || f.eigen.real.iter().any(|r| r.along.len() < r.times), "{moved}: {:?}", f.eigen);
                }
            }
        }
        // a plane of eigenvectors, and every direction: what the picture's names say
        let plane = Facts3::of(DMat3::from_diagonal(DVec3::new(2.0, 2.0, 5.0)));
        let r = &plane.eigen.real[1];
        assert!(r.along.len() == 2 && r.along.iter().all(|e| (plane.m * *e - *e * r.l).length() < 1e-9));
        assert_eq!(plane_name(1, r.l, r.times), r"$\lambda_2 = 2.00$ for every arrow in this plane");
        let shear = Facts3::of(rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
        let r = &shear.eigen.real[0];
        assert!(r.times == 3 && r.along.len() == 2 && plane_name(0, r.l, r.times).contains("no other"));
        for c in [2.0, -0.5, 0.0] {
            let all = Facts3::of(DMat3::IDENTITY * c);
            let r = &all.eigen.real[0];
            assert!(r.along.len() == 3 && (r.l - c).abs() < 1e-9 && all.eigen.real.len() == 1);
        }
        assert_eq!(every_name(0.0), r"every arrow lands on $0$: each is an eigenvector, with $\lambda = 0$");
        assert_eq!(every_name(2.0), r"every line through $0$ stays on itself: $\lambda = 2.00$");
        let line = Line { slot: 0, real: 1, e: DVec3::X, l: 1.0, times: 2 };
        assert_eq!(line_name(&line), r"$\lambda_2 = 1.00$ (twice; this line only)");
        for text in [DEFECTIVE.to_string(), plane_name(0, 1.0, 3), every_name(1.0), line_name(&line)] {
            assert!(crate::typeset::inspect(&text).error.is_none(), "{text}");
        }
    }

    /// The chart: three dots always, each a root of the characteristic polynomial
    /// (worked out afresh from the trace, the minors and the determinant), always
    /// inside the chart and on the same scale both ways; the ranges change with the
    /// matrix without a jump.
    #[test]
    fn the_chart_holds_the_three_eigenvalues() {
        let mut rng = Rng::new(87);
        let mut matrices: Vec<DMat3> = (0..1500).map(|i| random(&mut rng, [0.3, 1.3, 8.0, 50.0][i % 4])).collect();
        matrices.extend([DMat3::ZERO, DMat3::IDENTITY, DMat3::IDENTITY * -100.0, DMat3::from_cols_array(&[100.0; 9]), rows([[100.0, -100.0, 0.0], [100.0, 100.0, 0.0], [0.0, 0.0, -100.0]])]);
        for kind in [Kind3::Singular, Kind3::Rotation, Kind3::Shear, Kind3::Scaling, Kind3::Symmetric, Kind3::Skew] {
            matrices.extend((0..10).map(|_| kind.nearest(random(&mut rng, 1.5))));
        }
        for m in matrices {
            let facts = Facts3::of(m);
            let roots = roots(&facts.eigen);
            assert_eq!(roots.len(), 3, "{m}");
            let scale = size(m).max(1.0);
            let (t, c, d) = (facts.trace, minors(m), m.determinant());
            for (z, name) in &roots {
                // z³ − t z² + c z − d = 0, in complex numbers
                let (re, im) = (z.x, z.y);
                let (r2, i2) = (re * re - im * im, 2.0 * re * im);
                let (r3, i3) = (r2 * re - i2 * im, r2 * im + i2 * re);
                let (pr, pi) = (r3 - t * r2 + c * re - d, i3 - t * i2 + c * im);
                assert!(pr.hypot(pi) < 1e-5 * scale.powi(3), "{m}: {z} gives {pr} + {pi}i");
                assert!(crate::typeset::inspect(name).error.is_none());
                for (w, h) in [(202.0f32, 154.0f32), (154.0, 120.0), (120.0, 200.0)] {
                    let (x, y) = chart_ranges(facts.spectral_radius(), w, h);
                    assert!(re > x[0] && re < x[1] && im > y[0] && im < y[1] && ((x[1] - x[0]) / w as f64 - (y[1] - y[0]) / h as f64).abs() < 1e-9, "{m}");
                    assert!(x[0] < -1.0 && y[1] > 1.0);
                }
            }
            // roots named once each: as many names as there are distinct eigenvalues
            let names = roots.iter().filter(|(_, n)| !n.is_empty()).count();
            assert_eq!(names, facts.eigen.real.len() + 2 * facts.eigen.pair.is_some() as usize, "{m}");
        }
        for k in 0..3000 {
            let (a, b) = (k as f64 * 0.01, (k + 1) as f64 * 0.01);
            assert!((chart_ranges(a, 200.0, 150.0).0[1] - chart_ranges(b, 200.0, 150.0).0[1]).abs() < 0.02);
        }
        for text in CHART_TITLE.iter().chain(&CHART_CIRCLE) {
            assert!(crate::typeset::inspect(text).error.is_none(), "{text}");
        }
        for (_, text) in key(&State::default()) {
            assert!(crate::typeset::inspect(&text).error.is_none(), "{text}");
        }
    }
}
