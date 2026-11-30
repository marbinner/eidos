//! The eigenvector layer: the lines through 0 that the map sends onto themselves.
//!
//! Each such line is drawn dashed, with the unit arrow along it before the map and the
//! arrow it lands as, λ times as long (and turned round if λ is negative). A map may
//! have two such lines, one, every line, or none (a complex pair of eigenvalues: the
//! map turns every direction).

use super::*;

#[derive(Default)]
pub struct State {
    /// The input v split into its parts along the two lines.
    split_v: bool,
}

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("eigen", |ui| {
        ui::checkbox(ui, &mut state.split_v, "split $v$ along the eigenvector lines");
    });
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![(EIGEN, r"orange, dashed: the eigenvector lines; on each, the arrow of length 1 (thin) and where it lands, $\lambda$ times as long".to_string())];
    if state.split_v {
        key.push((EIGEN, r"orange, thin: $v$ as a part along each line, and $Av$ as each part times its $\lambda$".to_string()));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Eigenvector:", r"an arrow $e$, not $0$, that the map keeps on its own line: $Ae = \lambda e$. The factor $\lambda$ is its eigenvalue (negative: the arrow is turned round; $0$: it lands on $0$).");
    ui::term(ui, "Characteristic polynomial:", r"$\lambda^2 - (\tr A)\lambda + \det A$. Its two roots are the eigenvalues: two real numbers, one number twice, or a complex pair.");
}

/// An angle of a line through 0, in degrees from 0 up to 180.
fn line_degrees(d: DVec2) -> String {
    format!("{:.1}°", d.y.atan2(d.x).to_degrees().rem_euclid(180.0))
}

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts2, v: DVec2) {
    match facts.eigen {
        Eigen2::Two { l, v: e } => {
            ui::readout_colored(ui, r"eigenvalues $\lambda_1$, $\lambda_2$", format!("${}, {}$", num(l[0], 3), num(l[1], 3)), EIGEN);
            ui::readout(ui, "their lines are at", format!("{}, {}", line_degrees(e[0]), line_degrees(e[1])));
            let between = e[0].perp_dot(e[1]).abs().asin().to_degrees();
            ui::readout(ui, "angle between the lines", format!("{between:.1}°"));
            // v as so much of each eigenvector
            let basis = DMat2::from_cols(e[0], e[1]);
            if basis.determinant().abs() > 1e-9 {
                let c = basis.inverse() * v;
                ui::readout(ui, "$v = c_1 e_1 + c_2 e_2$ with $c_1$, $c_2$", format!("${}, {}$", num(c.x, 3), num(c.y, 3)));
                ui::note(ui, r"So $Av = \lambda_1 c_1 e_1 + \lambda_2 c_2 e_2$: along its eigenvector lines the map is only a scaling.");
            }
        }
        Eigen2::One { l, v: e } => {
            ui::readout_colored(ui, r"eigenvalue $\lambda$ (twice)", format!("${}$", num(l, 3)), EIGEN);
            ui::readout(ui, "its one line is at", line_degrees(e));
            ui::note(ui, "A repeated eigenvalue with a single eigenvector line: the two lines of a nearby map have closed onto each other.");
        }
        Eigen2::Every { l } => {
            ui::readout_colored(ui, r"eigenvalue $\lambda$ (twice)", format!("${}$", num(l, 3)), EIGEN);
            ui::note(ui, "Every line through $0$ stays on itself: every arrow is an eigenvector.");
        }
        Eigen2::Pair { re, im } => {
            ui::readout_colored(ui, r"eigenvalues $\lambda$", format!(r"${} \pm {}i$", num(re, 3), num(im, 3)), EIGEN);
            ui::readout(ui, r"their size $|\lambda|$ and angle", format!("${}$, {:.1}°", num(re.hypot(im), 3), im.atan2(re).to_degrees()));
            ui::note(ui, r"A complex pair: no line through $0$ stays on itself, and the map turns every direction the same way round. $|\lambda|^2 = \det A$.");
        }
    }
    ui::readout(ui, "characteristic polynomial", format!(r"$\lambda^2 {} {}\lambda {} {}$", if facts.trace > 0.0 { "-" } else { "+" }, num(facts.trace.abs(), 3), if facts.det < 0.0 { "-" } else { "+" }, num(facts.det.abs(), 3)));
    ui::readout(ui, r"$(\tr A)^2 - 4 \det A$", format!("${}$", num(facts.disc, 3)));
    ui::note(ui, "That last number decides the case: positive, two eigenvector lines; zero, one (or every line); negative, none.");
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, facts, split) = (cx.lay.inp, cx.lay.out, cx.facts, cx.lay.split);
    let lines: Vec<(f64, DVec2, String)> = match facts.eigen {
        Eigen2::Two { l, v } => (0..2).map(|k| (l[k], v[k], format!(r"$\lambda_{} = {}$", k + 1, num(l[k], 2)))).collect(),
        Eigen2::One { l, v } => vec![(l, v, format!(r"$\lambda = {}$ (twice)", num(l, 2)))],
        Eigen2::Every { .. } | Eigen2::Pair { .. } => Vec::new(),
    };
    for (k, (l, e, name)) in lines.iter().enumerate() {
        let e = e.as_vec2();
        let landed = e * *l as f32;
        out.through(f, Vec2::ZERO, e, 1.6, EIGEN.a(0.85), true);
        if split {
            inp.through(f, Vec2::ZERO, e, 1.3, EIGEN.a(0.6), true);
        }
        // the arrow of length 1 along the line, and where it lands
        inp.arrow(f, Vec2::ZERO, e, 1.4, EIGEN.a(0.75));
        cx.arrow(f, Plane::Out, landed, 2.5, EIGEN);
        cx.name(Plane::Out, ("eigen", k), landed, name.as_str(), 13.0, EIGEN, if landed.length_squared() > 1e-6 { landed } else { e });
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parallelograms of "split v": the parts add up to v, each lies on its line,
    /// and each times its λ is the part of Av on that line.
    #[test]
    fn v_splits_into_parts_the_map_only_scales() {
        let mut rng = Rng::new(42);
        let mut real = 0;
        for _ in 0..300 {
            let m = DMat2::from_cols(DVec2::new(rng.normal() as f64, rng.normal() as f64), DVec2::new(rng.normal() as f64, rng.normal() as f64));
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
    }
}
