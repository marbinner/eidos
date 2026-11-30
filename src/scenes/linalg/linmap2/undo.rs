//! The undo layer: what lands where, what is lost, and how the map is undone.
//!
//! While the map can be undone: the two arrows that land on î and ĵ (the columns of
//! the inverse), and a target b on the plane after the map with the one input x that
//! lands on it. When it cannot (the plane is squashed onto a line): the line of
//! inputs that all land on 0, the line everything lands on, and for a target on that
//! line the whole line of inputs that land on it.

use super::*;

pub struct State {
    /// The point to be landed on.
    b: Vec2,
    /// Show the target and what lands on it.
    target: bool,
    /// The rows of the matrix as measurements: the lines of inputs that land on the
    /// grid lines of the plane after the map.
    rows: bool,
}

impl Default for State {
    fn default() -> Self {
        State { b: Vec2::new(2.0, -1.0), target: true, rows: false }
    }
}

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("undo", |ui| {
        ui::checkbox(ui, &mut state.target, "a target $b$, and the input $x$ that lands on it");
        ui::checkbox(ui, &mut state.rows, "the rows as measurements: the inputs that land on each grid line");
    });
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (UNDO, r"cyan arrows: the inputs that land on $\hat\imath$ and on $\hat\jmath$, the columns of $A^{-1}$".to_string()),
        (UNDO, "cyan lines, when the plane is squashed: dashed, the inputs that all land on $0$; solid, the line everything lands on".to_string()),
    ];
    if state.target {
        key.push((UNDO, "the cyan dot $b$ (drag it), and $x$, the input that lands on it: the answer to $Ax = b$".to_string()));
    }
    if state.rows {
        key.push((UNDO, "thin cyan grid: the inputs that land on the grid lines of the plane after the map. The first row of $A$ counts across one family of them, the second row across the other.".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Inverse:", r"the map $A^{-1}$ that takes every point back to where it came from: $A^{-1}A = I$. There is one exactly when $\det A \ne 0$.");
    ui::term(ui, "Null space:", "the inputs that land on $0$: only $0$ itself, unless the map squashes the plane, and then a whole line (or everything).");
    ui::term(ui, "Column space:", "everything the map can reach: all the plane, or the line it is squashed onto (the line along the columns).");
}

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts2) {
    let degrees = |a: f64| format!("{:.1}°", a.to_degrees().rem_euclid(180.0));
    match facts.inverse() {
        Some(inverse) => {
            ui::equation(ui, &format!(r"A^{{-1}} = {}", bmatrix(&[[inverse.x_axis.x, inverse.y_axis.x], [inverse.x_axis.y, inverse.y_axis.y]], 2)));
            ui::readout(ui, r"$\det A^{-1} = 1 / \det A$", format!("${}$", num(1.0 / facts.det, 3)));
            ui::readout(ui, r"the most $A^{-1}$ stretches: $1 / \sigma_2$", format!("${}$", num(1.0 / facts.sigma[1], 3)));
            ui::note(ui, "The inverse stretches most the direction the map squeezes most. As the map comes close to squashing the plane, undoing it magnifies without end.");
        }
        None if facts.rank == 1 => {
            ui::readout_colored(ui, "no inverse: the plane lands on the line at", degrees(facts.alpha), UNDO);
            ui::readout_colored(ui, "the inputs that land on $0$: the line at", degrees(facts.beta + std::f64::consts::FRAC_PI_2), UNDO);
            ui::note(ui, "One dimension is lost: all the points of any line parallel to the dashed one land on a single point, and nothing can tell them apart afterwards. One dimension lost, one kept: the two numbers always add up to 2.");
        }
        None => ui::note(ui, "No inverse: every input lands on $0$."),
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

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, a, facts, wpp) = (cx.lay.inp, cx.lay.out, cx.a, cx.facts, cx.lay.wpp);
    let inverse = facts.inverse().map(|m| m.as_mat2()).filter(|m| m.is_finite());

    if state.rows {
        if let Some(back) = inverse {
            // the grid lines of the plane after the map, taken back through it: far
            // enough out to cover what is in sight of the plane before
            let corners = [inp.min, inp.max, Vec2::new(inp.min.x, inp.max.y), Vec2::new(inp.max.x, inp.min.y)];
            let far = corners.iter().map(|c| (a * *c).abs().max_element()).fold(0.0f32, f32::max);
            if far.is_finite() {
                let n = (far.ceil() as i32).clamp(4, 40);
                let l = n as f32;
                for k in -n..=n {
                    let kf = k as f32;
                    let alpha = if k == 0 { 0.6 } else { 0.28 };
                    inp.line(f, back * Vec2::new(kf, -l), back * Vec2::new(kf, l), 1.0, UNDO.a(alpha));
                    inp.line(f, back * Vec2::new(-l, kf), back * Vec2::new(l, kf), 1.0, UNDO.a(alpha));
                }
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
            let (kernel, image) = (facts.v()[1].as_vec2(), facts.u()[0].as_vec2());
            inp.through(f, Vec2::ZERO, kernel, 2.0, UNDO, true);
            out.through(f, Vec2::ZERO, image, 1.6, UNDO.a(0.8), false);
            // (named a little way along each line, where it is clear of the middle)
            let along = 70.0 * wpp;
            cx.name(Plane::In, "kernel", kernel * along, "these all land on $0$", 12.5, UNDO, Vec2::new(-kernel.y, kernel.x));
            cx.name(Plane::Out, "image", -image * along, "everything lands on this line", 12.5, UNDO, Vec2::new(-image.y, image.x));
        }
        _ => {}
    }

    if state.target {
        let mut b = state.b;
        if out.drag(f, 50, &mut b, UNDO) {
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
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A squashed plane: the nearest point reached is on the line everything lands
    /// on, at right angles from b; the input given lands on it, and so does that
    /// input plus anything from the null space; and it is the shortest such input.
    #[test]
    fn a_squashed_plane_reaches_the_nearest_point_from_a_whole_line_of_inputs() {
        let mut rng = Rng::new(43);
        for _ in 0..200 {
            let any = DMat2::from_cols(DVec2::new(rng.normal() as f64, rng.normal() as f64), DVec2::new(rng.normal() as f64, rng.normal() as f64));
            let m = Kind2::Singular.nearest(any);
            let facts = Facts2::of(m);
            if facts.rank != 1 {
                continue;
            }
            let b = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0;
            let (reach, x) = nearest_answer(&facts, b);
            let (image, kernel) = (facts.u()[0], facts.v()[1]);
            assert!(reach.perp_dot(image).abs() < 1e-9 && (b - reach).dot(image).abs() < 1e-9);
            assert!((m * x - reach).length() < 1e-9 && (m * kernel).length() < 1e-9, "{m}");
            for s in [-2.0, 0.7, 3.0] {
                assert!((m * (x + kernel * s) - reach).length() < 1e-9 && (x + kernel * s).length() >= x.length() - 1e-12);
            }
            // a target on the line: it is reached itself
            let on = image * 1.7;
            assert!((nearest_answer(&facts, on).0 - on).length() < 1e-9);
        }
    }

    /// The thin grid of "rows as measurements" is where the key says: its lines land
    /// on the grid lines of the plane after the map, and the rows of A count across them.
    #[test]
    fn the_rows_count_across_the_lines_that_land_on_the_grid() {
        let m = Mat2::from_cols(Vec2::new(1.5, 0.5), Vec2::new(-0.5, 1.2));
        let back = m.inverse();
        let (row1, row2) = (Vec2::new(m.x_axis.x, m.y_axis.x), Vec2::new(m.x_axis.y, m.y_axis.y));
        for k in -3..=3 {
            for t in [-2.0, 0.5, 4.0] {
                // a point of the line that lands on x = k, and one of the line that lands on y = k
                let (p, q) = (back * Vec2::new(k as f32, t), back * Vec2::new(t, k as f32));
                assert!((row1.dot(p) - k as f32).abs() < 1e-4 && (row2.dot(q) - k as f32).abs() < 1e-4);
                assert!(((m * p).x - k as f32).abs() < 1e-4 && ((m * q).y - k as f32).abs() < 1e-4);
            }
        }
    }
}
