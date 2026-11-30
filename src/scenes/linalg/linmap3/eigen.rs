//! The eigenvector layer: the lines and planes through 0 that the map sends onto
//! themselves.
//!
//! A real eigenvalue has a line of eigenvectors (drawn dashed, with the arrow of
//! length 1 along it and the arrow it lands as, λ times as long), or a whole plane of
//! them (drawn as a sheet). A complex pair of eigenvalues has no eigenvector, but a
//! plane the map keeps and turns within itself: drawn as a sheet with a circle in it
//! and the ellipse the circle lands on.

use super::*;

#[derive(Default)]
pub struct State {}

pub fn controls(_: &mut State, _: &mut egui::Ui) {}

pub fn key(_: &State) -> Vec<(Color, String)> {
    vec![
        (EIGEN, r"orange, dashed: the eigenvector lines; on each, the arrow of length 1 (thin) and where it lands, $\lambda$ times as long".to_string()),
        (EIGEN, "orange sheet: a plane the map sends onto itself. Either every arrow in it is an eigenvector, or the map turns the plane within itself (a complex pair of eigenvalues): then the circle drawn in it lands on the ellipse drawn in it".to_string()),
    ]
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Eigenvector:", r"an arrow $e$, not $0$, that the map keeps on its own line: $Ae = \lambda e$. The factor $\lambda$ is its eigenvalue (negative: the arrow is turned round; $0$: it lands on $0$).");
    ui::term(ui, "Characteristic polynomial:", r"$\det(A - \lambda I)$, a polynomial of degree 3 in $\lambda$ whose roots are the eigenvalues. A polynomial of odd degree has a real root, so a map of space always has an eigenvector line; the other two roots are real too, or a complex pair.");
}

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts3) {
    let times = |n: usize| match n {
        1 => "",
        2 => " (twice)",
        _ => " (three times)",
    };
    for (k, r) in facts.eigen.real.iter().enumerate() {
        ui::readout_colored(ui, &format!(r"eigenvalue $\lambda_{}${}", k + 1, times(r.times)), format!("${}$", num(r.l, 3)), EIGEN);
        let along: Vec<String> = r.along.iter().map(|e| tuple(&[e.x, e.y, e.z], 2)).collect();
        match r.along.len() {
            1 => ui::readout(ui, "its eigenvectors: the line along", format!("${}$", along[0])),
            2 => ui::readout(ui, "its eigenvectors: the plane through", format!("${}, {}$", along[0], along[1])),
            _ => ui::note(ui, "Every arrow is an eigenvector."),
        }
        if r.along.len() < r.times {
            ui::note(ui, "It is a repeated root with fewer directions of eigenvectors than the times it is repeated: lines of a nearby map have closed onto each other.");
        }
    }
    if let Some(p) = facts.eigen.pair {
        ui::readout_colored(ui, r"and a complex pair $\lambda$", format!(r"${} \pm {}i$", num(p.re, 3), num(p.im, 3)), EIGEN);
        ui::readout(ui, r"its size $|\lambda|$ and angle", format!("${}$, {:.1}°", num(p.re.hypot(p.im), 3), p.im.atan2(p.re).to_degrees()));
        ui::note(ui, "A complex pair has no eigenvector line. It has a plane instead, which the map sends onto itself, turning every direction in it the same way round.");
    }
    // λ³ − (tr A) λ² + c λ − det A, with c the sum of the three 2 × 2 determinants along the diagonal
    let m = facts.m;
    let c = m.x_axis.x * m.y_axis.y - m.y_axis.x * m.x_axis.y + m.x_axis.x * m.z_axis.z - m.z_axis.x * m.x_axis.z + m.y_axis.y * m.z_axis.z - m.z_axis.y * m.y_axis.z;
    let term = |v: f64, sign: f64| format!("{} {}", if v * sign < 0.0 { "-" } else { "+" }, num(v.abs(), 3));
    ui::readout(ui, "characteristic polynomial", format!(r"$\lambda^3 {}\lambda^2 {}\lambda {}$", term(facts.trace, -1.0), term(c, 1.0), term(facts.det, -1.0)));
}

pub fn draw(_: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (a, eigen, was, now) = (cx.a, cx.facts.eigen.clone(), cx.was, cx.now);
    // (a line or a plane the map keeps is the same in space before the map and after
    // it: side by side, it is drawn in both)
    let both: Vec<Space> = if cx.split { vec![was, now] } else { vec![now] };
    for (k, r) in eigen.real.iter().enumerate() {
        let l = r.l as f32;
        let name = format!(r"$\lambda_{} = {}$", k + 1, num(r.l, 2));
        match r.along.as_slice() {
            [e] => {
                let e = e.as_vec3();
                for space in &both {
                    space.dashed(f, -e * 6.0, e * 6.0, 1.5, EIGEN.a(0.8));
                }
                was.arrow(f, Vec3::ZERO, e, 1.3, EIGEN.a(0.7));
                cx.arrow(f, now, e * l, 2.4, EIGEN);
                cx.name(("eigen", k), now, if l.abs() > 0.05 { e * l } else { e }, name, 13.0, EIGEN);
            }
            [e0, e1] => {
                // a plane of eigenvectors: all of it is scaled alike
                let (e0, e1) = (e0.as_vec3(), e1.as_vec3());
                for space in &both {
                    space.plane(f, Vec3::ZERO, e0, e1, 1.8, EIGEN);
                }
                cx.name(("eigen", k), now, (e0 + e1) * 1.4, format!("{name} for every arrow in this plane"), 13.0, EIGEN);
            }
            _ => {}
        }
    }
    if let Some(p) = eigen.pair {
        // the plane the map turns within itself: a circle in it, and where it lands
        let (p0, p1) = (p.plane[0].as_vec3(), p.plane[1].as_vec3());
        for space in &both {
            space.plane(f, Vec3::ZERO, p0, p1, 1.8, EIGEN);
        }
        let circle = ring(p0, p1);
        was.path(f, circle.iter().copied(), 1.1, EIGEN.a(0.6));
        now.path(f, circle.iter().map(|x| a * *x), 2.0, EIGEN);
        // one arrow of the circle, and where it goes: the turn
        was.arrow(f, Vec3::ZERO, p0, 1.3, EIGEN.a(0.7));
        cx.arrow(f, now, a * p0, 2.2, EIGEN);
        cx.name("turned", now, (p0 - p1) * 1.3, "the map turns this plane within itself", 12.5, EIGEN);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the key says of the sheet for a complex pair: the circle drawn in the
    /// plane lands in the plane, on a closed curve round 0 that it goes round once.
    #[test]
    fn the_circle_in_the_kept_plane_lands_in_it() {
        let mut rng = Rng::new(82);
        let mut pairs = 0;
        for _ in 0..200 {
            let m = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            let Some(p) = Facts3::of(m).eigen.pair else { continue };
            pairs += 1;
            let (a, p0, p1) = (m.as_mat3(), p.plane[0].as_vec3(), p.plane[1].as_vec3());
            let normal = p0.cross(p1);
            let landed: Vec<Vec3> = ring(p0, p1).into_iter().map(|x| a * x).collect();
            assert!(landed.iter().all(|q| q.dot(normal).abs() < 1e-3 * (1.0 + q.length())), "{m}");
            // (the angle of the landed point goes once round as the circle is gone round)
            let angle = |q: Vec3| q.dot(p1).atan2(q.dot(p0));
            let total: f32 = landed.windows(2).map(|w| (angle(w[1]) - angle(w[0]) + PI).rem_euclid(TAU) - PI).sum();
            assert!((total.abs() - TAU).abs() < 1e-2, "{m}: {total}");
        }
        assert!(pairs > 40);
    }
}
