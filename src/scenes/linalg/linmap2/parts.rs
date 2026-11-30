//! The map taken apart: three ways of writing it as simpler maps, in numbers.
//!
//! As a sum, of a symmetric part and a skew-symmetric part; as a product, of a
//! stretch with no turning and a turn (or a mirror); and as a product the other way
//! round, of a turn and a matrix with a zero under its diagonal. Each of these has a
//! scene of its own further on; here they are read off the matrix on the bench.

use super::*;

/// The matrix as a turn times a matrix with a zero under the diagonal, `m = q · r`:
/// `q` turns î onto the direction of the first column, and `r` is what is left (a
/// scaling along the axes and a shear along the x axis). None if the first column is 0.
pub fn turn_and_triangle(m: DMat2) -> Option<(DMat2, DMat2)> {
    let first = m.x_axis.try_normalize()?;
    let q = DMat2::from_cols(first, maps::J * first);
    Some((q, q.transpose() * m))
}

fn matrix(m: DMat2) -> String {
    bmatrix(&[[m.x_axis.x, m.y_axis.x], [m.x_axis.y, m.y_axis.y]], 2)
}

pub fn numbers(ui: &mut egui::Ui, facts: &Facts2) {
    let a = facts.parts;
    let (sym, skew) = facts.sym_skew();
    ui::note(ui, "The map taken apart, three ways. As a sum of a symmetric part (a scaling along two lines at right angles) and a skew-symmetric part (a quarter turn, scaled):");
    ui::equation(ui, &format!(r"A = \tfrac{{1}}{{2}}(A + A^\top) + \tfrac{{1}}{{2}}(A - A^\top) = {} + {}", matrix(sym), matrix(skew)));
    ui::readout(ui, "the symmetric part scales by", format!("${}, {}$", num(a.t + a.rho(), 3), num(a.t - a.rho(), 3)));
    ui::readout(ui, r"half the gap between those, $\rho$", format!("${}$", num(a.rho(), 3)));
    ui::readout(ui, r"the skew part's rate, $\omega$", format!("${}$", num(a.r, 3)));
    ui::note(ui, r"The eigenvalues of $A$ are $\tfrac{1}{2}\tr A \pm \sqrt{\rho^2 - \omega^2}$: the map has eigenvector lines exactly when its symmetric part pulls its two directions apart at least as hard as its skew part turns them, $\rho \ge |\omega|$.");
    let (q, s) = facts.polar();
    ui::note(ui, if facts.flip > 0.0 { "As a product: a stretch with no turning (the matrix on the right, which is symmetric), then a turn:" } else { "As a product: a stretch with no turning (the matrix on the right, which is symmetric), then a mirror:" });
    ui::equation(ui, &format!(r"A = QS = {} {}", matrix(q), matrix(s)));
    match turn_and_triangle(facts.m) {
        Some((q, r)) => {
            ui::note(ui, r"And the other way round: a scaling along the axes with a shear along the $x$ axis (the matrix on the right, with its zero under the diagonal), then the turn that takes $\hat\imath$ to the direction of the first column:");
            ui::equation(ui, &format!(r"A = QR = {} {}", matrix(q), matrix(r)));
        }
        None => ui::note(ui, "(The first column is $0$: there is no direction to turn $\\hat\\imath$ to.)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::{apart, Parts2};

    /// What the notes say of the three ways: each gives the matrix back, each factor
    /// is of the kind it is said to be, and the eigenvalues are real exactly when ρ is
    /// at least |ω|, and are then what the formula gives.
    #[test]
    fn each_way_of_taking_the_map_apart_gives_it_back() {
        let mut rng = Rng::new(91);
        let (mut real, mut complex) = (0, 0);
        for _ in 0..400 {
            let m = DMat2::from_cols(DVec2::new(rng.normal() as f64, rng.normal() as f64), DVec2::new(rng.normal() as f64, rng.normal() as f64));
            let facts = Facts2::of(m);
            let a = Parts2::of(m);
            // the sum
            let (sym, skew) = facts.sym_skew();
            assert!(apart(sym + skew, m) < 1e-12 && Kind2::Symmetric.off(sym) < 1e-12 && Kind2::Skew.off(skew) < 1e-12);
            // the symmetric part scales by t ± ρ along two directions at right angles
            if let Eigen2::Two { l, v } = Facts2::of(sym).eigen {
                assert!((l[0] - (a.t + a.rho())).abs() < 1e-9 && (l[1] - (a.t - a.rho())).abs() < 1e-9 && v[0].dot(v[1]).abs() < 1e-9);
            }
            // the skew part is ω times the quarter turn
            assert!(apart(skew, maps::J * a.r) < 1e-12);
            // the eigenvalues
            match facts.eigen {
                Eigen2::Two { l, .. } => {
                    real += 1;
                    let root = (a.rho().powi(2) - a.r.powi(2)).sqrt();
                    assert!(a.rho() >= a.r.abs() && (l[0] - (facts.trace * 0.5 + root)).abs() < 1e-9 && (l[1] - (facts.trace * 0.5 - root)).abs() < 1e-9);
                }
                Eigen2::Pair { .. } => {
                    complex += 1;
                    assert!(a.rho() < a.r.abs());
                }
                _ => {}
            }
            // the two products
            let (q, s) = facts.polar();
            assert!(apart(q * s, m) < 1e-10 && Kind2::Symmetric.off(s) < 1e-10 && Kind2::Lengths.off(q) < 1e-10);
            assert!((q.determinant() > 0.0) == (facts.flip > 0.0));
            let (q, r) = turn_and_triangle(m).unwrap();
            assert!(apart(q * r, m) < 1e-12 && Kind2::Rotation.off(q) < 1e-12 && r.x_axis.y.abs() < 1e-12 && r.x_axis.x > 0.0);
            assert!((q * DVec2::X).perp_dot(m.x_axis).abs() < 1e-12);
        }
        assert!(real > 100 && complex > 100);
        assert!(turn_and_triangle(DMat2::from_cols(DVec2::ZERO, DVec2::Y)).is_none());
    }
}
