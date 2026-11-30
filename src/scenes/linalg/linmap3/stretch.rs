//! The stretch layer: how much the map lengthens each direction.
//!
//! Before the map: the ball of arrows of length 1 (as three circles) and the three
//! directions at right angles, v₁, v₂ and v₃, that are stretched most, in between and
//! least. After it: the stretched ball they land on (an ellipsoid, as the three
//! ellipses those circles become), with A v₁, A v₂ and A v₃ as its half-axes, of
//! lengths σ₁, σ₂ and σ₃ (the singular values) and at right angles again.

use super::*;

#[derive(Default)]
pub struct State {}

pub fn controls(_: &mut State, _: &mut egui::Ui) {}

pub fn key(_: &State) -> Vec<(Color, String)> {
    vec![
        (STRETCH, "purple circles and ellipses: the ball of arrows of length 1 (thin), and the stretched ball it lands on".to_string()),
        (STRETCH, r"$v_1$, $v_2$, $v_3$: the three directions at right angles that land at right angles; where they land are the stretched ball's half-axes, $\sigma_1$, $\sigma_2$ and $\sigma_3$ long".to_string()),
    ]
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Singular values:", r"$\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0$: the half-axes of the stretched ball (an ellipsoid) the unit ball lands on. The largest and the smallest are the most and the least the map stretches any arrow, and their product is $|\det A|$.");
    ui::term(ui, "Condition number:", r"$\sigma_1 / \sigma_3$: how much more the map stretches its most stretched direction than its least. 1 for a map that keeps shapes; without end as the map comes to squash space flat.");
}

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts3) {
    let s = facts.sigma;
    ui::readout_colored(ui, r"singular values $\sigma_1$, $\sigma_2$, $\sigma_3$", format!("${}, {}, {}$", num(s[0], 3), num(s[1], 3), num(s[2], 3)), STRETCH);
    for k in 0..3 {
        let (v, u) = (facts.v.col(k), facts.u.col(k));
        ui::readout(ui, &format!("$v_{}$, and the direction it lands along", k + 1), format!("${}, {}$", tuple(&[v.x, v.y, v.z], 2), tuple(&[u.x, u.y, u.z], 2)));
    }
    ui::readout(ui, r"$\sigma_1 / \sigma_3$ (condition number)", if facts.rank == 3 { format!("${}$", num(facts.condition(), 3)) } else { r"$\infty$".to_string() });
    ui::readout(ui, r"$\sigma_1 \sigma_2 \sigma_3 = |\det A|$", format!("${}$", num(s[0] * s[1] * s[2], 3)));
    let g = facts.m.transpose() * facts.m;
    ui::note(ui, r"The lengths of the columns and the angles between them are what $A^\top A$ holds: its entries are the dot products of the columns.");
    ui::equation(ui, &format!(r"A^\top A = {}", bmatrix(&[[g.x_axis.x, g.y_axis.x, g.z_axis.x], [g.x_axis.y, g.y_axis.y, g.z_axis.y], [g.x_axis.z, g.y_axis.z, g.z_axis.z]], 2)));
}

pub fn draw(_: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (a, was, now) = (cx.a, cx.was, cx.now);
    let (v, u, s) = (cx.facts.v.as_mat3(), cx.facts.u.as_mat3(), cx.facts.sigma.map(|x| x as f32));
    // the unit ball, as its three circles through pairs of the directions; and where they land
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let circle = ring(v.col(i), v.col(j));
        was.path(f, circle.iter().copied(), 1.0, STRETCH.a(if cx.split { 0.8 } else { 0.45 }));
        now.path(f, circle.into_iter().map(|p| a * p), 2.0, STRETCH);
    }
    for k in 0..3 {
        let (from, to) = (v.col(k), u.col(k) * s[k]);
        now.line(f, -to, to, 1.0, STRETCH.a(0.5));
        was.arrow(f, Vec3::ZERO, from, 1.4, STRETCH.a(0.7));
        cx.arrow(f, now, to, 2.3, STRETCH);
        cx.name(("singular", k), was, from, format!("$v_{}$", k + 1), 12.5, STRETCH.a(0.9));
        cx.name(("sigma", k), now, to, format!(r"$\sigma_{} = {}$", k + 1, num(s[k] as f64, 2)), 13.0, STRETCH);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the key says: the half-axes drawn are where v₁, v₂, v₃ land, they are at
    /// right angles before and after, and each circle drawn lands on an ellipse with
    /// two of them as its half-axes.
    #[test]
    fn the_half_axes_are_where_the_three_directions_land() {
        let mut rng = Rng::new(81);
        for _ in 0..100 {
            let m = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            let facts = Facts3::of(m);
            for k in 0..3 {
                assert!((m * facts.v.col(k) - facts.u.col(k) * facts.sigma[k]).length() < 1e-9);
                for j in 0..k {
                    assert!(facts.v.col(k).dot(facts.v.col(j)).abs() < 1e-9 && facts.u.col(k).dot(facts.u.col(j)).abs() < 1e-9);
                }
            }
            // a point of the circle through v₁ and v₂ lands on the ellipse with half-axes σ₁ u₁ and σ₂ u₂
            let (a, v, u) = (m.as_mat3(), facts.v.as_mat3(), facts.u.as_mat3());
            for p in ring(v.col(0), v.col(1)) {
                let q = a * p;
                let (x, y) = (q.dot(u.col(0)) / facts.sigma[0] as f32, q.dot(u.col(1)) / facts.sigma[1] as f32);
                assert!((x * x + y * y - 1.0).abs() < 1e-3 && q.dot(u.col(2)).abs() < 1e-3 * (1.0 + q.length()), "{m}");
            }
        }
    }
}
