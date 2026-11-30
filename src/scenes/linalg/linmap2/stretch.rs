//! The stretch layer: how much the map lengthens each direction, and how far it turns it.
//!
//! On the plane before the map: the unit circle (every arrow of length 1) and the two
//! directions at right angles, v₁ and v₂, that are stretched most and least. On the
//! plane after it: the ellipse the circle lands on, with A v₁ and A v₂ as its longest
//! and shortest half-axes, of lengths σ₁ and σ₂ (the singular values) and at right
//! angles again. In the corner, charts of the stretch and of the turn for every direction.

use super::*;

pub struct State {
    /// The chart of how much each direction is stretched.
    chart: bool,
    /// The chart of how far each direction is turned.
    turn: bool,
}

impl Default for State {
    fn default() -> Self {
        State { chart: true, turn: false }
    }
}

/// How many points the circle, and each curve of a chart, is drawn with.
const POINTS: usize = 120;

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("stretch", |ui| {
        ui::checkbox(ui, &mut state.chart, "chart: the stretch of every direction");
        ui::checkbox(ui, &mut state.turn, "chart: the turn of every direction");
    });
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (STRETCH, "purple circle and ellipse: the arrows of length 1 (thin), and where they land".to_string()),
        (STRETCH, r"$v_1$, $v_2$: the two directions at right angles that land at right angles; $Av_1$ and $Av_2$ are the ellipse's longest and shortest half-axes, $\sigma_1$ and $\sigma_2$ long".to_string()),
    ];
    if state.chart || state.turn {
        key.push((INPUT, "in the charts, the white line marks the direction of $v$".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Singular values:", r"the most and the least the map stretches any arrow: $\sigma_1 \ge \sigma_2 \ge 0$, the half-axes of the ellipse the unit circle lands on. Their product is $|\det A|$.");
    ui::term(ui, "Singular vectors:", r"the directions $v_1$, $v_2$ that are stretched most and least. They are at right angles, and so are the directions they land along.");
    ui::term(ui, "Condition number:", r"$\sigma_1 / \sigma_2$: how much more the map stretches its most stretched direction than its least. 1 for a map that keeps shapes; without end as the map comes to squash the plane flat.");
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
    let (c0, c1) = (facts.m.x_axis, facts.m.y_axis);
    ui::readout(ui, r"lengths of $A\hat\imath$, $A\hat\jmath$", format!("${}, {}$", num(c0.length(), 3), num(c1.length(), 3)));
    if c0.length() * c1.length() > 1e-12 {
        ui::readout(ui, r"angle from $A\hat\imath$ to $A\hat\jmath$", format!("{:.1}°", c0.perp_dot(c1).atan2(c0.dot(c1)).to_degrees()));
    }
    let g = facts.m.transpose() * facts.m;
    ui::note(ui, r"The lengths of the columns and the angle between them are what $A^\top A$ holds: its entries are the dot products of the columns.");
    ui::equation(ui, &format!(r"A^\top A = {}", bmatrix(&[[g.x_axis.x, g.y_axis.x], [g.x_axis.y, g.y_axis.y]], 2)));
}

/// The angle of an arrow as a direction of a line: from 0° up to 180°.
fn line_angle(p: Vec2) -> Option<f64> {
    (p.length_squared() > 1e-12).then(|| (p.y as f64).atan2(p.x as f64).to_degrees().rem_euclid(180.0))
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, a, facts) = (cx.lay.inp, cx.lay.out, cx.a, cx.facts);
    // the arrows of length 1, and where they land
    let circle: Vec<Vec2> = (0..POINTS).map(|i| Vec2::from_angle(i as f32 / POINTS as f32 * TAU)).collect();
    let landed: Vec<Vec2> = circle.iter().map(|p| a * *p).collect();
    inp.path(f, &circle, 1.2, STRETCH.a(0.55), true);
    out.path(f, &landed, 2.3, STRETCH, true);
    // the two directions that are stretched most and least (none, if all are alike)
    let round = facts.sigma[0] - facts.sigma[1] <= maps::TOL * facts.sigma[0].max(1.0);
    if !round {
        let (v, u) = (facts.v(), facts.u());
        for k in 0..2 {
            let (from, to) = (v[k].as_vec2(), (u[k] * facts.sigma[k]).as_vec2());
            inp.line(f, -from, from, 1.0, STRETCH.a(0.5));
            cx.arrow(f, Plane::In, from, 1.8, STRETCH.a(0.9));
            out.line(f, -to, to, 1.2, STRETCH.a(0.6));
            cx.arrow(f, Plane::Out, to, 2.3, STRETCH);
            cx.name(Plane::In, ("singular", k), from, format!("$v_{}$", k + 1), 13.0, STRETCH, from);
            cx.name(Plane::Out, ("sigma", k), to, format!(r"$\sigma_{} = {}$", k + 1, num(facts.sigma[k], 2)), 13.0, STRETCH, to);
        }
    }

    // the charts: for the unit arrow at each angle, how long it lands and how far round
    let size = Vec2::new(288.0, 196.0);
    let marks = [(cx.v, INPUT), (cx.w.unwrap_or(Vec2::ZERO), OTHER)];
    if state.chart {
        if let Some((min, max)) = cx.chart(f, size) {
            let top = facts.sigma[0].max(1.0) * 1.3;
            let chart = plot::Plot::new((min + Vec2::new(40.0, 46.0), max - Vec2::new(12.0, 36.0)), [0.0, 180.0], [0.0, top]);
            hud_panel(f, min, max);
            chart.y_grid(f);
            chart.x_axis(f, "direction of the arrow (degrees)", 11.0);
            chart.y_axis(f, "", 11.0);
            chart.title(f, "how much each direction is stretched", 12.0);
            chart.hline(f, plot::MARKS, 1.0, 1.0, pal::DIM, true);
            chart.text(f, 0.0, 1.0, Vec2::new(4.0, 3.0), "1: length kept", 10.5, pal::DIM, Align2::LEFT_TOP);
            for (p, color) in marks {
                if let Some(at) = line_angle(p) {
                    chart.vline(f, plot::MARKS, at, 1.2, color.a(0.8), false);
                }
            }
            chart.curve(f, plot::CURVES, POINTS, 2.0, STRETCH, |x| facts.stretch(x.to_radians()));
            if !round {
                for k in 0..2 {
                    let at = (facts.beta.to_degrees() + 90.0 * k as f64).rem_euclid(180.0);
                    chart.dot(f, at, facts.sigma[k], 7.0, STRETCH);
                    let (offset, align) = if k == 0 { (Vec2::new(0.0, -7.0), Align2::CENTER_BOTTOM) } else { (Vec2::new(0.0, 7.0), Align2::CENTER_TOP) };
                    chart.text(f, at, facts.sigma[k], offset, &format!(r"$\sigma_{}$", k + 1), 11.5, STRETCH, align);
                }
            }
        }
    }
    if state.turn {
        if let Some((min, max)) = cx.chart(f, size) {
            let chart = plot::Plot::new((min + Vec2::new(40.0, 46.0), max - Vec2::new(12.0, 36.0)), [0.0, 180.0], [-180.0, 180.0]);
            hud_panel(f, min, max);
            chart.y_grid(f);
            chart.x_axis(f, "direction of the arrow (degrees)", 11.0);
            chart.y_axis(f, "", 11.0);
            chart.title(f, "how far each direction is turned (degrees)", 12.0);
            chart.hline(f, plot::MARKS, 0.0, 1.0, pal::DIM, true);
            chart.text(f, 0.0, 0.0, Vec2::new(4.0, 3.0), "0: not turned (an eigenvector)", 10.5, pal::DIM, Align2::LEFT_TOP);
            for (p, color) in marks {
                if let Some(at) = line_angle(p) {
                    chart.vline(f, plot::MARKS, at, 1.2, color.a(0.8), false);
                }
            }
            // (broken where the turn passes half round, from 180° to −180°)
            let mut points: Vec<(f64, f64)> = Vec::with_capacity(POINTS + 8);
            let mut last = f64::NAN;
            for i in 0..=POINTS {
                let x = 180.0 * i as f64 / POINTS as f64;
                let y = facts.turned(x.to_radians()).to_degrees();
                if (y - last).abs() > 180.0 {
                    points.push((x, f64::NAN));
                }
                points.push((x, y));
                last = y;
            }
            chart.path(f, plot::OWN, points, 2.0, STRETCH);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the key and the words say of the ellipse: its half-axes are where v₁ and
    /// v₂ land, at right angles, and no arrow of length 1 lands longer or shorter.
    #[test]
    fn the_half_axes_are_where_the_two_directions_land() {
        let mut rng = Rng::new(41);
        for _ in 0..200 {
            let m = DMat2::from_cols(DVec2::new(rng.normal() as f64, rng.normal() as f64), DVec2::new(rng.normal() as f64, rng.normal() as f64));
            let facts = Facts2::of(m);
            let (v, u) = (facts.v(), facts.u());
            assert!(v[0].dot(v[1]).abs() < 1e-12 && (m * v[0]).dot(m * v[1]).abs() < 1e-9);
            for k in 0..2 {
                assert!((m * v[k] - u[k] * facts.sigma[k]).length() < 1e-9);
            }
            let lengths: Vec<f64> = (0..POINTS).map(|i| facts.stretch(std::f64::consts::TAU * i as f64 / POINTS as f64)).collect();
            assert!(lengths.iter().all(|l| *l <= facts.sigma[0] + 1e-9 && *l >= facts.sigma[1] - 1e-9));
            // the chart's marks stand at the top and the bottom of its curve
            assert!((facts.stretch(facts.beta) - facts.sigma[0]).abs() < 1e-9 && (facts.stretch(facts.beta + std::f64::consts::FRAC_PI_2) - facts.sigma[1]).abs() < 1e-9);
            // "not turned: an eigenvector": where the turn is 0, the arrow lands on its own line
            if let Eigen2::Two { v: e, l } = facts.eigen {
                for k in 0..2 {
                    let turned = facts.turned(e[k].y.atan2(e[k].x));
                    assert!(l[k].abs() < 1e-6 || turned.abs() < 1e-6 || (turned.abs() - std::f64::consts::PI).abs() < 1e-6, "{m}: {turned}");
                }
            }
        }
        assert_eq!(line_angle(Vec2::new(-1.0, -1.0)).map(|a| a.round()), Some(45.0));
        assert!(line_angle(Vec2::ZERO).is_none());
    }
}
