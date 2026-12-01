//! The stretch layer: how much the map lengthens each direction, and how far it turns it.
//!
//! On the plane before the map: the unit circle (every arrow of length 1) and the two
//! directions at right angles, v₁ and v₂, that are stretched most and least. On the
//! plane after it: the ellipse the circle lands on, with A v₁ and A v₂ as its longest
//! and shortest half-axes, of lengths σ₁ and σ₂ (the singular values) and at right
//! angles again. The tips of the half-axes can be dragged: the matrix is then built
//! from its stretches, the visitor's way round. In the corner, charts of the stretch
//! and of the turn for every direction.

use super::eigen::{chart_room, clear_of_handles, fitting, follow, hold, path_in};
use super::*;

pub struct State {
    /// The chart of how much each direction is stretched.
    chart: bool,
    /// The chart of how far each direction is turned.
    turn: bool,
    /// The tips of the half-axes can be dragged.
    handles: bool,
    /// v₁ and v₂ as last drawn, in the order of their handles and pointing the way they
    /// were drawn: so that a handle stays with its half-axis when the singular values
    /// pass each other, and an arrow does not flip to the other side of 0 (the singular
    /// vectors are only settled up to their signs).
    slots: Option<[DVec2; 2]>,
    /// A tip being dragged.
    held: Option<Held>,
}

impl Default for State {
    fn default() -> Self {
        State { chart: true, turn: false, handles: true, slots: None, held: None }
    }
}

/// The tip of a half-axis, while it is dragged.
#[derive(Clone, Copy, Debug)]
struct Held {
    /// Whose handle it is.
    slot: usize,
    /// The direction (before the map) whose half-axis it is: it stays.
    input: DVec2,
    /// The other direction and how much it is stretched: they stay; and the direction
    /// it lands along as last set, which turns with the dragged one.
    other: DVec2,
    other_sigma: f64,
    other_lands: DVec2,
    /// Where the tip was last put.
    at: Vec2,
}

/// Handles of this layer: 30 and 31, one for each half-axis.
const HANDLE: u32 = 30;
/// This layer's batches of its own (see `eigen::own`).
const OWN: u8 = 4;
/// How many points the circle, and each curve of a chart, is drawn with.
const POINTS: usize = 120;

/// The layer's own options: what each says, and what it does.
const OPT_HANDLES: bench::Control = (
    "drag the half-axes of the ellipse",
    r"Drag the tip of a half-axis: its length sets that $\sigma$, its direction turns both half-axes together, still at right angles. $v_1$ and $v_2$ stay, and the matrix follows.",
);
const OPT_CHART: bench::Control = ("chart: the stretch of every direction", r"For the arrow of length 1 at each angle, how long it lands. The curve's highest point is $\sigma_1$ and its lowest $\sigma_2$.");
const OPT_TURN: bench::Control = (
    "chart: the turn of every direction",
    "For the arrow of length 1 at each angle, how far round the map turns it. Where the curve is at 0 the arrow stays on its own line: an eigenvector (and where it is at 180°, an eigenvector turned round). On a narrow screen there is room for one chart: the first.",
);

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("stretch", |ui| {
        bench::option(ui, &mut state.handles, OPT_HANDLES);
        bench::option(ui, &mut state.chart, OPT_CHART);
        bench::option(ui, &mut state.turn, OPT_TURN);
    });
}

/// What the layer's options do, written out (for the foot of the panel).
pub fn about(ui: &mut egui::Ui) {
    bench::about(ui, &[OPT_HANDLES, OPT_CHART, OPT_TURN]);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (STRETCH, "purple circle and ellipse: the arrows of length 1 (thin), and where they land".to_string()),
        (STRETCH, r"$v_1$, $v_2$: the two directions at right angles that land at right angles; $Av_1$ and $Av_2$ are the ellipse's longest and shortest half-axes, $\sigma_1$ and $\sigma_2$ long".to_string()),
    ];
    if state.handles {
        key.push((STRETCH, r"the purple dot at the tip of a half-axis: drag it to set that $\sigma$ and turn the two half-axes together; $v_1$ and $v_2$ stay".to_string()));
    }
    if state.chart {
        key.push((STRETCH, r"the stretch chart: how long the arrow of length 1 at each angle lands; the dots are the most and the least, $\sigma_1$ and $\sigma_2$, and the dashed line is 1, length kept".to_string()));
    }
    if state.turn {
        key.push((STRETCH, r"the turn chart: how far round the arrow at each angle is turned. Orange marks the eigenvector directions, turned not at all ($\lambda > 0$) or half round ($\lambda < 0$)".to_string()));
    }
    if state.chart || state.turn {
        key.push((INPUT, "in the charts, the white line marks the direction of $v$ (grey, of $w$)".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Singular values:", r"the most and the least the map stretches any arrow: $\sigma_1 \ge \sigma_2 \ge 0$, the half-axes of the ellipse the unit circle lands on. Their product is $|\det A|$.");
    ui::term(ui, "Singular vectors:", r"the directions $v_1$, $v_2$ that are stretched most and least. They are at right angles, and so are the directions they land along.");
    ui::term(ui, "Condition number:", r"$\sigma_1 / \sigma_2$: how much more the map stretches its most stretched direction than its least. 1 for a map that keeps shapes; without end as the map comes to squash the plane flat.");
    ui::term(ui, "Norm of a matrix:", "a single number for how large a matrix is. Numbers gives three often used, each worked out from the singular values.");
}

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts2) {
    let degrees = |a: f64| format!("{:.1}°", a.to_degrees().rem_euclid(180.0));
    ui::readout_colored(ui, r"singular values $\sigma_1$, $\sigma_2$", format!("${}, {}$", num(facts.sigma[0], 3), num(facts.sigma[1], 3)), STRETCH);
    if facts.sigma[0] - facts.sigma[1] > maps::TOL * facts.sigma[0].max(1.0) {
        ui::readout(ui, "most stretched: the line at", degrees(facts.beta));
        ui::readout(ui, "it lands along the line at", degrees(facts.alpha));
    } else {
        ui::note(ui, "Every direction is stretched alike: the circle lands on a circle.");
    }
    ui::readout(ui, r"$\sigma_1 / \sigma_2$ (condition number)", if facts.rank == 2 { format!("${}$", num(facts.condition(), 3)) } else { r"$\infty$".to_string() });
    ui::readout(ui, r"$\sigma_1 \sigma_2 = |\det A|$", format!("${}$", num(facts.sigma[0] * facts.sigma[1], 3)));
    ui::note(ui, "Three sizes of the matrix, from its singular values:");
    let [spectral, frobenius, nuclear] = sizes(facts);
    ui::readout(ui, r"$\sigma_1$", format!("${}$", num(spectral, 3)));
    ui::note(ui, r"the most it stretches anything: $|Av| \le \sigma_1 |v|$ for every $v$ (the spectral norm).");
    ui::readout(ui, r"$\sqrt{\sigma_1^2 + \sigma_2^2}$", format!("${}$", num(frobenius, 3)));
    ui::note(ui, "the root of the summed squares of its four entries (the Frobenius norm): the size the tags' \"away\" is measured in.");
    ui::readout(ui, r"$\sigma_1 + \sigma_2$", format!("${}$", num(nuclear, 3)));
    ui::note(ui, r"the two half-axes of the ellipse added (the nuclear norm): the most $\tr(QA)$ can be, for $Q$ a turn or a mirror.");
    let (c0, c1) = (facts.m.x_axis, facts.m.y_axis);
    ui::readout(ui, r"lengths of $A\hat\imath$, $A\hat\jmath$", format!("${}, {}$", num(c0.length(), 3), num(c1.length(), 3)));
    if c0.length() * c1.length() > 1e-12 {
        ui::readout(ui, r"angle from $A\hat\imath$ to $A\hat\jmath$", format!("{:.1}°", c0.perp_dot(c1).atan2(c0.dot(c1)).to_degrees()));
    }
    let g = facts.m.transpose() * facts.m;
    ui::note(ui, r"The lengths of the columns and the angle between them are what $A^\top A$ holds: its entries are the dot products of the columns.");
    ui::equation(ui, &format!(r"A^\top A = {}", bmatrix(&[[g.x_axis.x, g.y_axis.x], [g.x_axis.y, g.y_axis.y]], 2)));
}

/// The three sizes of a matrix the numbers give: σ₁, √(σ₁² + σ₂²) and σ₁ + σ₂.
fn sizes(facts: &Facts2) -> [f64; 3] {
    let [a, b] = facts.sigma;
    [a, a.hypot(b), a + b]
}

/// The angle of an arrow as a direction of a line: from 0° up to 180°.
fn line_angle(p: Vec2) -> Option<f64> {
    (p.length_squared() > 1e-12).then(|| (p.y as f64).atan2(p.x as f64).to_degrees().rem_euclid(180.0))
}

/// The direction (a unit arrow) in the middle of the widest gap between these arrows,
/// going round 0: where a name keeps clear of them. (Arrows of no length are passed
/// over; with none left, down and to the right.)
fn quiet_side(arrows: &[Vec2]) -> Vec2 {
    let mut angles: Vec<f32> = arrows.iter().filter(|p| p.length_squared() > 1e-12).map(|p| p.y.atan2(p.x)).collect();
    angles.sort_by(f32::total_cmp);
    let Some(first) = angles.first().copied() else { return Vec2::from_angle(-PI / 4.0) };
    angles.push(first + TAU);
    let (gap, from) = angles.windows(2).map(|w| (w[1] - w[0], w[0])).fold((-1.0, 0.0), |best, g| if g.0 > best.0 { g } else { best });
    Vec2::from_angle(from + 0.5 * gap)
}

/// Does the map stretch every direction alike (to the precision the kinds are told by)?
fn round(facts: &Facts2) -> bool {
    facts.sigma[0] - facts.sigma[1] <= maps::TOL * facts.sigma[0].max(1.0)
}

/// The matrix a dragged tip asks for: the dragged half-axis's input direction landing
/// on `p` (its length the new σ), the other input direction stretched as before and
/// landing at right angles to `p`, turned with it the least way (so that a tip dragged
/// through 0 turns the plane over rather than throwing the other half-axis round).
/// None if the matrix is not one the scene can hold. Also the direction the other
/// lands along.
fn dragged(held: &Held, p: DVec2) -> Option<(DMat2, DVec2)> {
    let lands = match p.try_normalize() {
        Some(d) => {
            let across = held.other_lands - d * held.other_lands.dot(d);
            across.try_normalize().unwrap_or_else(|| maps::J * d)
        }
        None => held.other_lands,
    };
    let outer = |a: DVec2, b: DVec2| DMat2::from_cols(a * b.x, a * b.y);
    let m = outer(p, held.input) + outer(lands * held.other_sigma, held.other);
    (m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX as f64)).then_some((m, lands))
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, a, facts, split) = (cx.lay.inp, cx.lay.out, cx.a, cx.facts, cx.lay.split);
    hold(f, OWN..OWN + 2);
    if !f.ptr.down || !cx.settled || !state.handles {
        state.held = None;
    }
    // the arrows of length 1, and where they land
    let circle: Vec<Vec2> = (0..=POINTS).map(|i| Vec2::from_angle(i as f32 / POINTS as f32 * TAU)).collect();
    let landed: Vec<Vec2> = circle.iter().map(|p| a * *p).collect();
    path_in(f, &inp, OWN, split, &circle, 1.2, STRETCH.a(0.55));
    // (the ellipse is left free for names: the columns' tips are on it, and theirs
    // would find no room beside them)
    path_in(f, &out, OWN + 1, split, &landed, 2.3, STRETCH);
    if round(&facts) {
        state.slots = None;
        // every direction alike: said on the circle where nothing else is
        let side = quiet_side(&[a.x_axis, a.y_axis, a.x_axis + a.y_axis, a * cx.v]);
        if facts.rank == 0 {
            cx.name(Plane::In, "round", side, "every arrow of this circle lands on $0$", 12.5, STRETCH, side);
        } else {
            cx.name(Plane::Out, "round", side * facts.sigma[0] as f32, format!(r"every direction stretched by ${}$", num(facts.sigma[0], 2)), 12.5, STRETCH, side);
        }
    } else {
        // the two directions stretched most and least, each with its slot (its handle)
        let (v, u) = (facts.v(), facts.u());
        let (order, dirs) = follow(state.slots, v);
        state.slots = Some(dirs);
        let mut tips = [Vec2::ZERO; 2];
        for slot in 0..2 {
            let k = order[slot];
            // (the half-axis is where the input direction lands, whichever way it points)
            let sign = if dirs[slot].dot(v[k]) < 0.0 { -1.0 } else { 1.0 };
            let (from, to) = (dirs[slot].as_vec2(), (u[k] * (facts.sigma[k] * sign)).as_vec2());
            tips[slot] = to;
            inp.line(f, -from, from, 1.0, STRETCH.a(0.5));
            cx.arrow(f, Plane::In, from, 1.8, STRETCH.a(0.9));
            out.line(f, -to, to, 1.2, STRETCH.a(0.6));
            cx.arrow(f, Plane::Out, to, 2.3, STRETCH);
            cx.busy(f, Plane::Out, -to, to);
            cx.name(Plane::In, ("singular", slot), from, format!("$v_{}$", k + 1), 13.0, STRETCH, from);
            cx.name(Plane::Out, ("sigma", slot), to, format!(r"$\sigma_{} = {}$", k + 1, num(facts.sigma[k], 2)), 13.0, STRETCH, to);
        }
        // the handles: the tips of the half-axes
        if state.handles && cx.settled {
            for slot in 0..2 {
                let held_here = state.held.is_some_and(|h| h.slot == slot);
                if !held_here && (state.held.is_some() || !clear_of_handles(cx, tips[slot])) {
                    continue;
                }
                let mut p = if let (true, Some(h)) = (held_here, state.held) { h.at } else { tips[slot] };
                if out.drag(f, HANDLE + slot as u32, &mut p, STRETCH) {
                    let k = order[1 - slot];
                    let other_lands = u[k] * if dirs[1 - slot].dot(v[k]) < 0.0 { -1.0 } else { 1.0 };
                    let held = state.held.get_or_insert(Held { slot, input: dirs[slot], other: dirs[1 - slot], other_sigma: facts.sigma[k], other_lands, at: tips[slot] });
                    if let Some((m, lands)) = dragged(held, p.as_dvec2()) {
                        cx.wish = Some(m.as_mat2());
                        (held.other_lands, held.at) = (lands, p);
                    }
                }
            }
        }
    }
    // (a drag that has made the two σ alike leaves no half-axes to hang the handle on:
    // it is kept where it was)
    if let (Some(h), true) = (state.held, round(&facts)) {
        let mut p = h.at;
        if out.drag(f, HANDLE + h.slot as u32, &mut p, STRETCH) {
            if let Some((m, lands)) = dragged(&h, p.as_dvec2()) {
                cx.wish = Some(m.as_mat2());
                state.held = Some(Held { other_lands: lands, at: p, ..h });
            }
        }
    }

    let marks = [(cx.v, INPUT, "$v$"), (cx.w.unwrap_or(Vec2::ZERO), OTHER, "$w$")];
    if state.chart {
        stretch_chart(f, cx, &marks);
    }
    if state.turn {
        turn_chart(f, cx, &marks);
    }
}

// ----- the charts -----------------------------------------------------------------------

/// The size of a chart, and where its curves go inside it: room above for a title, a
/// line under it and the names of the marks, to the left for the numbers up the side,
/// to the right for the names of the levels, below for the numbers and name across.
const CHART: Vec2 = Vec2::new(300.0, 214.0);
const INSIDE: (Vec2, Vec2) = (Vec2::new(40.0, 58.0), Vec2::new(30.0, 34.0));

/// The axis across a chart, named as fits under it.
fn x_name(f: &mut Frame, chart: &plot::Plot) {
    chart.x_axis(f, "", 11.0);
    let name = fitting(f, &["direction of the arrow (degrees)", "direction (degrees)"], 11.0, chart.width());
    f.text_px(Vec2::new(0.5 * (chart.rect.0.x + chart.rect.1.x), chart.rect.1.y + 19.0), name, 11.0, pal::DIM, Align2::CENTER_TOP);
}

/// Where the names of the marks (v, w) go along the top of a chart: over their lines,
/// the second moved along if the two would touch (or left out if it is the same line).
fn mark_names(chart: &plot::Plot, f: &Frame, marks: &[(Vec2, Color, &str); 2]) -> Vec<(Vec2, Color, String)> {
    let mut names: Vec<(Vec2, Color, String)> = Vec::new();
    for (p, color, name) in marks {
        let Some(at) = line_angle(*p) else { continue };
        let mut x = chart.px_x(at);
        if let Some((first, _, text)) = names.first() {
            let gap = 0.5 * (f.text_size(text, 11.0).x + f.text_size(name, 11.0).x) + 4.0;
            if (x - first.x).abs() < 1.0 {
                continue;
            }
            if (x - first.x).abs() < gap {
                x = if x >= first.x { first.x + gap } else { first.x - gap };
            }
        }
        names.push((Vec2::new(x, chart.rect.0.y - 4.0), *color, name.to_string()));
    }
    names
}

/// The marks of v and w on a chart: a line up it at their directions, named above it.
fn draw_marks(f: &mut Frame, chart: &plot::Plot, marks: &[(Vec2, Color, &str); 2]) {
    for (p, color, _) in marks {
        if let Some(at) = line_angle(*p) {
            chart.vline(f, plot::MARKS, at, 1.2, color.a(0.8), false);
        }
    }
    for (at, color, name) in mark_names(chart, f, marks) {
        f.text_px(at, name, 11.0, color, Align2::CENTER_BOTTOM);
    }
}

/// Two names down the right side of a chart at these heights (pixels), moved apart
/// evenly if they would touch: the heights to write them at.
fn apart(y: [f32; 2], least: f32) -> [f32; 2] {
    let gap = (y[1] - y[0]).abs();
    if gap.is_nan() || gap >= least {
        return y;
    }
    let (mid, half) = (0.5 * (y[0] + y[1]), 0.5 * least);
    if y[0] <= y[1] {
        [mid - half, mid + half]
    } else {
        [mid + half, mid - half]
    }
}

/// How much each direction is stretched: the curve of |A u(θ)| for θ from 0° to 180°,
/// σ₁ and σ₂ marked on it and named down the right side.
fn stretch_chart(f: &mut Frame, cx: &mut Cx, marks: &[(Vec2, Color, &str); 2]) {
    let facts = cx.facts;
    let Some((min, max)) = chart_room(f, cx, CHART) else { return };
    hud_panel(f, min, max);
    let top = facts.sigma[0].max(1.0) * 1.3;
    let chart = plot::Plot::new((min + INSIDE.0, max - INSIDE.1), [0.0, 180.0], [0.0, top]);
    let room = max.x - min.x - 20.0;
    f.text_px(min + Vec2::new(10.0, 8.0), fitting(f, &["how much each direction is stretched", "how much each is stretched"], 12.0, room), 12.0, pal::TEXT, Align2::LEFT_TOP);
    let under = if round(&facts) { "every direction alike: the curve is flat" } else { r"dots: the most, $\sigma_1$, and the least, $\sigma_2$" };
    f.text_px(min + Vec2::new(10.0, 25.0), fitting(f, &[under, ""], 11.0, room), 11.0, STRETCH.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.y_grid(f);
    x_name(f, &chart);
    chart.y_axis(f, "", 11.0);
    chart.hline(f, plot::MARKS, 1.0, 1.0, pal::DIM, true);
    draw_marks(f, &chart, marks);
    chart.curve(f, plot::CURVES, POINTS, 2.0, STRETCH, |x| facts.stretch(x.to_radians()));
    // σ₁ and σ₂: dots on the curve, named in the margin at their heights (and 1, the
    // dashed line's level, in the margin too unless a σ is named there)
    let right = chart.rect.1.x + 5.0;
    if round(&facts) {
        f.text_px(Vec2::new(right, chart.px_y(facts.sigma[0])), r"$\sigma_1 = \sigma_2$", 11.0, STRETCH, Align2::LEFT_CENTER);
    } else {
        let at = [0, 1].map(|k| (facts.beta.to_degrees() + 90.0 * k as f64).rem_euclid(180.0));
        let y = apart([chart.px_y(facts.sigma[0]), chart.px_y(facts.sigma[1])], 13.0);
        for k in 0..2 {
            chart.dot(f, at[k], facts.sigma[k], 7.0, STRETCH);
            plot::line_of(f, plot::MARKS, chart.at(180.0, facts.sigma[k]), Vec2::new(right - 2.0, y[k]), 1.0, STRETCH.a(0.35));
            f.text_px(Vec2::new(right, y[k]), format!(r"$\sigma_{}$", k + 1), 11.0, STRETCH, Align2::LEFT_CENTER);
        }
    }
}

/// How far each direction is turned: the angle from u(θ) to A u(θ), for θ from 0° to
/// 180°, broken where it passes half round; the eigenvector directions marked, where
/// it is 0 or half round.
fn turn_chart(f: &mut Frame, cx: &mut Cx, marks: &[(Vec2, Color, &str); 2]) {
    let facts = cx.facts;
    let Some((min, max)) = chart_room(f, cx, CHART) else { return };
    hud_panel(f, min, max);
    let chart = plot::Plot::new((min + INSIDE.0, max - INSIDE.1), [0.0, 180.0], [-180.0, 180.0]);
    let room = max.x - min.x - 20.0;
    f.text_px(min + Vec2::new(10.0, 8.0), fitting(f, &["how far each direction is turned (degrees)", "how far each is turned (degrees)"], 12.0, room), 12.0, pal::TEXT, Align2::LEFT_TOP);
    let (under, under_short) = turn_words(&facts);
    f.text_px(min + Vec2::new(10.0, 25.0), fitting(f, &[under, under_short], 11.0, room), 11.0, STRETCH.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    // the axis up the side at every quarter turn (the ticks the charts choose for
    // themselves would not fall on them)
    let (lo, hi) = chart.rect;
    plot::line_of(f, plot::AXES, lo, Vec2::new(lo.x, hi.y), 1.0, pal::DIM.a(0.8));
    for k in -2..=2 {
        let y = chart.px_y(90.0 * k as f64);
        plot::line_of(f, plot::AXES, Vec2::new(lo.x - 4.0, y), Vec2::new(lo.x, y), 1.0, pal::DIM.a(0.8));
        plot::line_of(f, plot::AXES, Vec2::new(lo.x, y), Vec2::new(hi.x, y), 1.0, pal::DIM.a(0.14));
        f.text_px(Vec2::new(lo.x - 6.0, y), num(90.0 * k as f64, 0), 11.0, pal::DIM, Align2::RIGHT_CENTER);
    }
    x_name(f, &chart);
    chart.hline(f, plot::MARKS, 0.0, 1.0, pal::DIM, true);
    draw_marks(f, &chart, marks);
    // the eigenvector directions: turned 0 (λ > 0) or half round (λ < 0), or landing
    // on 0 (λ = 0, where the turn has no value)
    for (at, l) in eigen_directions(&facts) {
        chart.vline(f, plot::MARKS, at, 1.2, EIGEN.a(0.75), true);
        if l.abs() > maps::TOL * maps::size(facts.m).max(1.0) {
            for y in if l > 0.0 { vec![0.0] } else { vec![-180.0, 180.0] } {
                chart.dot(f, at, y, 7.0, EIGEN);
            }
        }
    }
    // (broken where the turn passes half round, from 180° to −180°)
    let mut points: Vec<(f64, f64)> = Vec::with_capacity(POINTS + 8);
    let mut last = f64::NAN;
    for i in 0..=POINTS {
        let x = 180.0 * i as f64 / POINTS as f64;
        let y = facts.turned(x.to_radians()).to_degrees();
        // (and where a direction lands on 0 and the turn goes over half round at once:
        // between two directions this close nothing else turns by a quarter)
        if (y - last).abs() > 90.0 {
            points.push((x, f64::NAN));
        }
        points.push((x, y));
        last = y;
    }
    chart.path(f, plot::OWN, points, 2.0, STRETCH);
}

/// The eigenvector directions (degrees, 0 to 180) and their eigenvalues, as the turn
/// chart marks them.
fn eigen_directions(facts: &Facts2) -> Vec<(f64, f64)> {
    let angle = |e: DVec2| e.y.atan2(e.x).to_degrees().rem_euclid(180.0);
    match facts.eigen {
        Eigen2::Two { l, v } => vec![(angle(v[0]), l[0]), (angle(v[1]), l[1])],
        Eigen2::One { l, v } => vec![(angle(v), l)],
        Eigen2::Every { .. } | Eigen2::Pair { .. } => Vec::new(),
    }
}

/// What the turn chart says under its title, and a shorter way of saying it.
fn turn_words(facts: &Facts2) -> (&'static str, &'static str) {
    match facts.eigen {
        Eigen2::Two { .. } | Eigen2::One { .. } => ("orange: the eigenvectors, turned 0° or half round", "orange: the eigenvectors"),
        Eigen2::Pair { .. } => ("never 0° or half round: no eigenvector", "no eigenvector"),
        Eigen2::Every { l } if facts.rank == 0 || l.abs() <= maps::TOL => ("every arrow lands on 0: no turn to draw", "every arrow lands on 0"),
        Eigen2::Every { l } if l > 0.0 => ("every direction turned 0°: all eigenvectors", "all turned 0°"),
        Eigen2::Every { .. } => ("every direction turned half round", "all turned half round"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::{apart as distance, rows};

    fn random(rng: &mut Rng, spread: f64) -> DMat2 {
        rows(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64, rng.normal() as f64) * spread
    }

    /// What the key and the words say of the ellipse: its half-axes are where v₁ and
    /// v₂ land, at right angles, and no arrow of length 1 lands longer or shorter.
    #[test]
    fn the_half_axes_are_where_the_two_directions_land() {
        let mut rng = Rng::new(41);
        for _ in 0..200 {
            let m = random(&mut rng, 1.0);
            let facts = Facts2::of(m);
            let (v, u) = (facts.v(), facts.u());
            assert!(v[0].dot(v[1]).abs() < 1e-12 && (m * v[0]).dot(m * v[1]).abs() < 1e-9);
            for k in 0..2 {
                assert!((m * v[k] - u[k] * facts.sigma[k]).length() < 1e-9);
            }
            let lengths: Vec<f64> = (0..POINTS).map(|i| facts.stretch(std::f64::consts::TAU * i as f64 / POINTS as f64)).collect();
            assert!(lengths.iter().all(|l| *l <= facts.sigma[0] + 1e-9 && *l >= facts.sigma[1] - 1e-9));
            // the chart's dots stand at the top and the bottom of its curve
            assert!((facts.stretch(facts.beta) - facts.sigma[0]).abs() < 1e-9 && (facts.stretch(facts.beta + std::f64::consts::FRAC_PI_2) - facts.sigma[1]).abs() < 1e-9);
        }
        assert_eq!(line_angle(Vec2::new(-1.0, -1.0)).map(|a| a.round()), Some(45.0));
        assert!(line_angle(Vec2::ZERO).is_none());
    }

    /// The three sizes, held to what the notes say each is: the most anything is
    /// stretched; the root of the summed squares of the entries; and the half-axes
    /// added, the most the trace of Q A is for Q a turn or a mirror.
    #[test]
    fn the_three_sizes_are_what_the_notes_say() {
        let mut rng = Rng::new(48);
        for i in 0..200 {
            let m = match i % 4 {
                0 => Kind2::Singular.nearest(random(&mut rng, 1.5)),
                _ => random(&mut rng, if i % 4 == 1 { 30.0 } else { 1.3 }),
            };
            let facts = Facts2::of(m);
            let [spectral, frobenius, nuclear] = sizes(&facts);
            let scale = maps::size(m).max(1.0);
            let most = (0..3600).map(|d| (m * maps::unit((d as f64 * 0.05).to_radians())).length()).fold(0.0, f64::max);
            assert!(most <= spectral + 1e-9 * scale && most > spectral * (1.0 - 1e-5), "{m}");
            let entries = m.to_cols_array().iter().map(|e| e * e).sum::<f64>().sqrt();
            assert!((entries - frobenius).abs() < 1e-9 * scale && (maps::size(m) - frobenius).abs() < 1e-9 * scale);
            let traces = (0..3600).flat_map(|d| {
                let a = (d as f64 * 0.1).to_radians();
                [maps::turn(a), maps::mirror(a)]
            });
            let best = traces.map(|q| { let qa = q * m; qa.x_axis.x + qa.y_axis.y }).fold(f64::MIN, f64::max);
            assert!(best <= nuclear + 1e-9 * scale && best > nuclear - 1e-4 * scale, "{m}: {best} {nuclear}");
            let half_axes = (m * facts.v()[0]).length() + (m * facts.v()[1]).length();
            assert!((half_axes - nuclear).abs() < 1e-9 * scale);
            // "what AᵀA holds": the dot products of the columns
            let g = m.transpose() * m;
            assert!((g.x_axis.x - m.x_axis.length_squared()).abs() < 1e-9 * scale * scale && (g.y_axis.x - m.x_axis.dot(m.y_axis)).abs() < 1e-9 * scale * scale);
        }
    }

    /// Dragging the tip of a half-axis: the dragged direction lands on the tip, the
    /// other direction is stretched as before and lands at right angles to it, so the
    /// singular values become the tip's length and the other's, with v₁ and v₂ as they
    /// were; the two may pass each other, and the tip may pass through 0, without the
    /// matrix jumping.
    #[test]
    fn a_dragged_half_axis_sets_its_singular_value_and_turns_the_pair() {
        let mut rng = Rng::new(49);
        for _ in 0..300 {
            let m = random(&mut rng, 1.3);
            let facts = Facts2::of(m);
            if round(&facts) {
                continue;
            }
            let (v, u) = (facts.v(), facts.u());
            let slot = rng.below(2);
            let held = Held { slot, input: v[slot], other: v[1 - slot], other_sigma: facts.sigma[1 - slot], other_lands: u[1 - slot], at: (u[slot] * facts.sigma[slot]).as_vec2() };
            // to where it is now: the same matrix
            let (same, _) = dragged(&held, u[slot] * facts.sigma[slot]).unwrap();
            assert!(distance(same, m) < 1e-9 * maps::size(m).max(1.0), "{m}");
            let p = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 1.5;
            let (n, lands) = dragged(&held, p).unwrap();
            assert!((n * v[slot] - p).length() < 1e-9 && (n * v[1 - slot] - lands * facts.sigma[1 - slot]).length() < 1e-9);
            assert!(lands.dot(p).abs() < 1e-9 * p.length() && (lands.length() - 1.0).abs() < 1e-12);
            // its singular values are |p| and the other's, and v₁, v₂ are still its
            // singular vectors (AᵀA keeps them on their lines)
            let after = Facts2::of(n);
            let want = [p.length().max(facts.sigma[1 - slot]), p.length().min(facts.sigma[1 - slot])];
            assert!((after.sigma[0] - want[0]).abs() < 1e-9 && (after.sigma[1] - want[1]).abs() < 1e-9, "{n}");
            let g = n.transpose() * n;
            for d in v {
                assert!((g * d).perp_dot(d).abs() < 1e-9);
            }
        }
        // a tip dragged along a line through 0, past the other σ and through 0: the
        // matrix moves on evenly, and the plane is turned over on the far side
        let held = Held { slot: 0, input: DVec2::X, other: DVec2::Y, other_sigma: 1.0, other_lands: DVec2::Y, at: Vec2::new(2.0, 0.0) };
        let mut was: Option<DMat2> = None;
        let mut current = held;
        for k in 0..=400 {
            let p = DVec2::new(2.0 - 4.0 * k as f64 / 400.0, 0.3 - 0.6 * k as f64 / 400.0);
            let (n, lands) = dragged(&current, p).unwrap();
            current.other_lands = lands;
            if let Some(w) = was {
                assert!(distance(n, w) < 0.05, "{w} to {n} at {p}");
            }
            was = Some(n);
        }
        assert!(was.unwrap().determinant() < 0.0);
    }

    /// The turn chart: where it marks an eigenvector direction, the curve is 0 (λ > 0)
    /// or half round (λ < 0); and where it says there is none, the curve is never 0
    /// or half round.
    #[test]
    fn the_turn_chart_marks_the_eigenvectors() {
        let mut rng = Rng::new(50);
        let mut seen = [0; 3];
        for i in 0..400 {
            let m = if i % 5 == 0 { Kind2::Defective.nearest(random(&mut rng, 1.3)) } else { random(&mut rng, 1.3) };
            let facts = Facts2::of(m);
            for (at, l) in eigen_directions(&facts) {
                let turned = facts.turned(at.to_radians()).to_degrees();
                if l > 1e-6 {
                    seen[0] += 1;
                    assert!(turned.abs() < 1e-4, "{m}: {turned}");
                } else if l < -1e-6 {
                    seen[1] += 1;
                    assert!(180.0 - turned.abs() < 1e-4, "{m}: {turned}");
                }
            }
            if let Eigen2::Pair { .. } = facts.eigen {
                seen[2] += 1;
                assert!((0..=1800).all(|d| {
                    let t = facts.turned((d as f64 * 0.1).to_radians()).to_degrees();
                    t.abs() > 1e-3 && 180.0 - t.abs() > 1e-3
                }));
                assert_eq!(turn_words(&facts).0, "never 0° or half round: no eigenvector");
            }
        }
        assert!(seen.iter().all(|n| *n > 30), "{seen:?}");
        // a multiple of the identity
        assert_eq!(turn_words(&Facts2::of(DMat2::IDENTITY * -2.0)).1, "all turned half round");
        assert!(Facts2::of(DMat2::IDENTITY * -2.0).turned(1.0).abs() > 3.0);
        assert_eq!(turn_words(&Facts2::of(DMat2::ZERO)).1, "every arrow lands on 0");
        // the widest gap between arrows, at its middle
        let side = quiet_side(&[Vec2::X, Vec2::Y, Vec2::ONE]);
        assert!((side - Vec2::from_angle(PI * 5.0 / 4.0)).length() < 1e-5, "{side}");
        assert!((quiet_side(&[Vec2::X, Vec2::ZERO]) - Vec2::NEG_X).length() < 1e-5 && quiet_side(&[]).is_finite());
        // names down the side, moved apart only when they would touch
        assert_eq!(apart([10.0, 50.0], 13.0), [10.0, 50.0]);
        assert_eq!(apart([20.0, 25.0], 13.0), [16.0, 29.0]);
        assert_eq!(apart([25.0, 20.0], 13.0), [29.0, 16.0]);
    }
}
