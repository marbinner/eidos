//! The undo layer: what lands where, what is lost, and how the map is undone.
//!
//! While the map can be undone: the three arrows that land on e₁, e₂ and e₃ (the
//! columns of the inverse), and a target b with the one input x that lands on it.
//! When it cannot: the line (or the plane) of inputs that all land on 0, the plane
//! (or the line) everything lands on, and for a target the nearest point that is
//! landed on, with the inputs that land there.

use super::*;

pub struct State {
    /// The point to be landed on.
    b: Vec3,
    /// Show the target and what lands on it.
    target: bool,
}

impl Default for State {
    fn default() -> Self {
        State { b: Vec3::new(1.5, -1.0, 1.2), target: true }
    }
}

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("undo", |ui| {
        ui::checkbox(ui, &mut state.target, "a target $b$, and the input $x$ that lands on it");
    });
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (UNDO, "cyan arrows: the inputs that land on $e_1$, $e_2$ and $e_3$, the columns of $A^{-1}$".to_string()),
        (UNDO, "cyan line and sheet, when space is squashed: dashed (or the sheet with the dashed edge), the inputs that all land on $0$; solid, what everything lands on".to_string()),
    ];
    if state.target {
        key.push((UNDO, "the cyan dot $b$ (drag it), and $x$, the input that lands on it: the answer to $Ax = b$".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Inverse:", r"the map $A^{-1}$ that takes every point back to where it came from: $A^{-1}A = I$. There is one exactly when $\det A \ne 0$.");
    ui::term(ui, "Null space:", "the inputs that land on $0$: only $0$ itself, unless the map squashes space, and then a line, a plane or everything.");
    ui::term(ui, "Column space:", "everything the map can reach: all of space, or the plane or the line it is squashed onto. Its dimension is the rank, and the null space's dimension is 3 less the rank.");
}

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts3) {
    let direction = |d: DVec3| format!("${}$", tuple(&[d.x, d.y, d.z], 2));
    match (facts.inverse(), facts.rank) {
        (Some(i), _) => {
            ui::equation(ui, &format!(r"A^{{-1}} = {}", bmatrix(&[[i.x_axis.x, i.y_axis.x, i.z_axis.x], [i.x_axis.y, i.y_axis.y, i.z_axis.y], [i.x_axis.z, i.y_axis.z, i.z_axis.z]], 2)));
            ui::readout(ui, r"$\det A^{-1} = 1 / \det A$", format!("${}$", num(1.0 / facts.det, 3)));
            ui::readout(ui, r"the most $A^{-1}$ stretches: $1 / \sigma_3$", format!("${}$", num(1.0 / facts.sigma[2], 3)));
            ui::note(ui, "The inverse stretches most the direction the map squeezes most. As the map comes close to squashing space flat, undoing it magnifies without end.");
        }
        (None, 2) => {
            ui::readout_colored(ui, "no inverse: space lands on the plane at right angles to", direction(facts.u.col(2)), UNDO);
            ui::readout_colored(ui, "the inputs that land on $0$: the line along", direction(facts.v.col(2)), UNDO);
            ui::note(ui, "One dimension is lost and two are kept: all the points of any line parallel to the dashed one land on a single point.");
        }
        (None, 1) => {
            ui::readout_colored(ui, "no inverse: space lands on the line along", direction(facts.u.col(0)), UNDO);
            ui::readout_colored(ui, "the inputs that land on $0$: the plane at right angles to", direction(facts.v.col(0)), UNDO);
            ui::note(ui, "Two dimensions are lost and one is kept: all the points of any plane parallel to the sheet land on a single point.");
        }
        _ => ui::note(ui, "No inverse: every input lands on $0$."),
    }
}

/// For a map that squashes space: the point it reaches nearest to `b` (`b` itself,
/// if it reaches `b`), and the input nearest to 0 that lands there. Every other input
/// that lands there is that one plus something from the null space.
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

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (facts, was, now) = (cx.facts.clone(), cx.was, cx.now);
    let wpp = f.cam.world_per_px(Vec3::ZERO) * f.px;
    let inverse = facts.inverse().map(|m| m.as_mat3()).filter(|m| m.is_finite());
    let (u, v) = (facts.u.as_mat3(), facts.v.as_mat3());
    match (inverse, facts.rank) {
        (Some(back), _) => {
            for k in 0..3 {
                let p = back.col(k);
                cx.arrow(f, was, p, 1.8, UNDO);
                cx.name(("inverse", k), was, p, format!("$A^{{-1}}e_{}$", k + 1), 13.0, UNDO);
            }
        }
        (None, 2) => {
            // a line lands on 0; everything lands on a plane
            was.dashed(f, -v.col(2) * 6.0, v.col(2) * 6.0, 2.0, UNDO);
            now.plane(f, Vec3::ZERO, u.col(0), u.col(1), 2.6, UNDO);
            cx.name("kernel", was, v.col(2) * 2.2, "these all land on $0$", 12.5, UNDO);
            cx.name("image", now, (u.col(0) - u.col(1)) * 1.8, "everything lands on this plane", 12.5, UNDO);
        }
        (None, 1) => {
            // a plane lands on 0; everything lands on a line
            was.plane(f, Vec3::ZERO, v.col(1), v.col(2), 2.6, UNDO);
            was.dashed_path(f, ring(v.col(1), v.col(2)).into_iter().map(|p| p * 2.6), 1.4, UNDO);
            now.line(f, -u.col(0) * 6.0, u.col(0) * 6.0, 1.8, UNDO);
            cx.name("kernel", was, (v.col(1) - v.col(2)) * 1.8, "these all land on $0$", 12.5, UNDO);
            cx.name("image", now, u.col(0) * 2.2, "everything lands on this line", 12.5, UNDO);
        }
        _ => {}
    }
    if state.target {
        let mut b = state.b;
        if now.drag(f, 30, &mut b, UNDO) {
            state.b = b;
        }
        let b = state.b;
        cx.name("target", now, b, "$b$", 15.0, UNDO);
        match (inverse, facts.rank) {
            (Some(back), _) => {
                let x = back * b;
                was.dashed(f, Vec3::ZERO, x, 1.4, UNDO.a(0.8));
                was.dot(f, x, 8.0, UNDO);
                cx.name("answer", was, x, "$x = A^{-1}b$", 13.5, UNDO);
            }
            (None, 1 | 2) => {
                let (reach, x) = nearest_answer(&facts, b.as_dvec3());
                let (reach, x) = (reach.as_vec3(), x.as_vec3());
                if (reach - b).length() <= 5.0 * wpp {
                    // b is reached: by a whole line of inputs (or a whole plane of them)
                    if facts.rank == 2 {
                        was.line(f, x - v.col(2) * 6.0, x + v.col(2) * 6.0, 1.6, UNDO);
                    } else {
                        was.plane(f, x, v.col(1), v.col(2), 1.6, UNDO);
                    }
                    was.dot(f, x, 7.0, UNDO);
                    cx.name("answer", was, x, "all of these land on $b$", 12.5, UNDO);
                } else {
                    now.dashed(f, b, reach, 1.2, UNDO.a(0.8));
                    now.dot(f, reach, 6.0, UNDO.a(0.8));
                    cx.name("nearest", now, reach, "nothing lands on $b$: this is as near as it gets", 12.5, UNDO);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A squashed space: the nearest point reached is reached, at right angles from b;
    /// the input given lands on it, as does that input plus anything from the null
    /// space; and it is the shortest such input.
    #[test]
    fn a_squashed_space_reaches_the_nearest_point_from_many_inputs() {
        let mut rng = Rng::new(83);
        for trial in 0..200 {
            let any = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            let flat = Kind3::Singular.nearest(any);
            // (every other one squashed further, onto a line)
            let m = if trial % 2 == 0 { flat } else { maps3::outer(flat.col(0), any.col(1)) };
            let facts = Facts3::of(m);
            assert_eq!(facts.rank, if trial % 2 == 0 { 2 } else { 1 }, "{m}");
            let b = DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64) * 2.0;
            let (reach, x) = nearest_answer(&facts, b);
            assert!((m * x - reach).length() < 1e-8, "{m}");
            // b − reach is at right angles to everything the map reaches
            for k in 0..facts.rank {
                assert!((b - reach).dot(facts.u.col(k)).abs() < 1e-8);
            }
            // what lands on 0, added to x, still lands on reach, and is no shorter
            for k in facts.rank..3 {
                let null = facts.v.col(k);
                assert!((m * null).length() < 1e-8 && (m * (x + null * 1.7) - reach).length() < 1e-8 && (x + null * 1.7).length() >= x.length());
            }
            let on = m * DVec3::new(0.3, -0.8, 0.5);
            assert!((nearest_answer(&facts, on).0 - on).length() < 1e-8);
        }
    }
}
