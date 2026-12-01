//! A gallery of matrices worth knowing: the plain ones, the turns and mirrors, the
//! shears and drops, the ones with names. Chosen from a list in the panel, the map
//! goes to the one chosen; from there it is the visitor's to change.
//!
//! Each entry says which kinds of map it must be of, and a test holds every entry to
//! that: so a slip of the pen in a matrix does not end up on the screen under a name
//! it has no right to.

use super::*;

/// A matrix of the gallery: what the list calls it, the matrix, and kinds it is of.
pub struct Entry {
    pub name: &'static str,
    pub m: DMat2,
    /// (What the test holds the entry to.)
    #[cfg_attr(not(test), allow(dead_code))]
    pub is: &'static [Kind2],
}

fn e(name: &'static str, [a, b, c, d]: [f64; 4], is: &'static [Kind2]) -> Entry {
    Entry { name, m: maps::rows(a, b, c, d), is }
}

fn matrix(name: &'static str, m: DMat2, is: &'static [Kind2]) -> Entry {
    Entry { name, m, is }
}

/// The gallery, in groups: a heading and its matrices.
pub fn groups() -> &'static [(&'static str, Vec<Entry>)] {
    use Kind2::*;
    static GROUPS: std::sync::OnceLock<Vec<(&'static str, Vec<Entry>)>> = std::sync::OnceLock::new();
    GROUPS.get_or_init(|| {
        let turn = |degrees: f64| maps::turn(degrees.to_radians());
        let mirror = |degrees: f64| maps::mirror(degrees.to_radians());
        // the drop at right angles onto the line at an angle
        let drop = |degrees: f64| {
            let d = maps::unit(degrees.to_radians());
            DMat2::from_cols(d * d.x, d * d.y)
        };
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let (ch, sh) = (0.6f64.cosh(), 0.6f64.sinh());
        vec![
            (
                "plain",
                vec![
                    e("the identity", [1.0, 0.0, 0.0, 1.0], &[Identity, Rotation, Symmetric]),
                    e("the zero map", [0.0, 0.0, 0.0, 0.0], &[Singular, Nilpotent]),
                    e("the map this scene opens with", [1.5, -0.5, 0.5, 1.2], &[]),
                ],
            ),
            (
                "turns",
                vec![
                    matrix("a turn by 30°", turn(30.0), &[Rotation]),
                    matrix("a turn by 45°", turn(45.0), &[Rotation]),
                    matrix("a turn by 60°", turn(60.0), &[Rotation]),
                    matrix("a quarter turn", turn(90.0), &[Rotation, Skew]),
                    matrix("a third of a turn", turn(120.0), &[Rotation]),
                    matrix("half a turn: every point to its opposite", turn(180.0), &[Rotation, Scaling, Involution]),
                    matrix("a quarter turn clockwise", turn(-90.0), &[Rotation, Skew]),
                ],
            ),
            (
                "mirrors",
                vec![
                    e("a mirror in the $x$ axis", [1.0, 0.0, 0.0, -1.0], &[Reflection, Diagonal, Involution]),
                    e("a mirror in the $y$ axis", [-1.0, 0.0, 0.0, 1.0], &[Reflection, Diagonal, Involution]),
                    e("a mirror in the line $y = x$: the swap", [0.0, 1.0, 1.0, 0.0], &[Reflection, Symmetric, Involution]),
                    e("a mirror in the line $y = -x$", [0.0, -1.0, -1.0, 0.0], &[Reflection, Symmetric]),
                    matrix("a mirror in the line at 30°", mirror(30.0), &[Reflection, Symmetric]),
                    matrix("Hadamard's matrix: a mirror in the line at 22.5°", maps::rows(h, h, h, -h), &[Reflection, Symmetric]),
                ],
            ),
            (
                "scalings",
                vec![
                    e("twice the size", [2.0, 0.0, 0.0, 2.0], &[Scaling, Angles]),
                    e("half the size", [0.5, 0.0, 0.0, 0.5], &[Scaling, Angles]),
                    e("a stretch along $x$", [2.0, 0.0, 0.0, 1.0], &[Diagonal, Symmetric]),
                    e("a stretch along $y$", [1.0, 0.0, 0.0, 2.0], &[Diagonal, Symmetric]),
                    e("a squeeze: wider and flatter, the same area", [2.0, 0.0, 0.0, 0.5], &[Diagonal, Areas]),
                    e("diagonal, one factor negative", [2.0, 0.0, 0.0, -1.0], &[Diagonal]),
                    matrix("a turn and a scaling", turn(40.0) * 1.5, &[Angles]),
                    matrix("a mirror and a scaling", mirror(20.0) * 1.5, &[Angles, Symmetric]),
                ],
            ),
            (
                "shears",
                vec![
                    e("a shear along $x$", [1.0, 1.0, 0.0, 1.0], &[Shear, Areas, Triangular, Defective]),
                    e("a shear along $y$", [1.0, 0.0, 1.0, 1.0], &[Shear, Areas, Triangular]),
                    e("a gentle shear along $x$", [1.0, 0.5, 0.0, 1.0], &[Shear, Areas]),
                    e("a shear along the line $y = x$", [0.5, 0.5, -0.5, 1.5], &[Shear, Areas, Defective]),
                ],
            ),
            (
                "drops and squashes",
                vec![
                    e("a drop onto the $x$ axis", [1.0, 0.0, 0.0, 0.0], &[OrthProjection, Projection, Singular]),
                    e("a drop onto the $y$ axis", [0.0, 0.0, 0.0, 1.0], &[OrthProjection, Singular]),
                    e("a drop onto the line $y = x$", [0.5, 0.5, 0.5, 0.5], &[OrthProjection, Symmetric]),
                    matrix("a drop onto the line at 30°", drop(30.0), &[OrthProjection]),
                    e("a slanted drop onto the $x$ axis", [1.0, -1.0, 0.0, 0.0], &[Projection, Singular]),
                    e("a slanted drop onto the line $y = x$", [1.0, 0.0, 1.0, 0.0], &[Projection, Singular]),
                    e("all ones", [1.0, 1.0, 1.0, 1.0], &[Singular, Symmetric]),
                    e("onto a line, and stretched", [1.0, 2.0, 2.0, 4.0], &[Singular, Symmetric]),
                    e("onto a line, from a slant", [1.0, 2.0, 0.5, 1.0], &[Singular]),
                    e("nearly onto a line", [1.0, 1.0, 1.0, 1.05], &[Symmetric]),
                ],
            ),
            (
                "symmetric",
                vec![
                    e("symmetric, both factors positive", [2.0, 1.0, 1.0, 2.0], &[Symmetric]),
                    e("symmetric, one factor negative", [1.0, 2.0, 2.0, 1.0], &[Symmetric]),
                    e("symmetric, both factors negative", [-2.0, 1.0, 1.0, -2.0], &[Symmetric]),
                    e("a hyperbolic turn (a boost)", [ch, sh, sh, ch], &[Symmetric, Areas]),
                    e("Hilbert's matrix", [1.0, 0.5, 0.5, 1.0 / 3.0], &[Symmetric]),
                    e("a doubly stochastic matrix", [0.7, 0.3, 0.3, 0.7], &[Symmetric]),
                ],
            ),
            (
                "skew-symmetric, and spirals",
                vec![
                    e("skew-symmetric: a quarter turn, doubled", [0.0, -2.0, 2.0, 0.0], &[Skew, Angles]),
                    matrix("a spiral inwards", turn(30.0) * 0.8, &[Angles]),
                    matrix("a spiral outwards", turn(30.0) * 1.15, &[Angles]),
                    e("multiplying by $1 + i$", [1.0, -1.0, 1.0, 1.0], &[Angles]),
                    e("round an ellipse", [0.0, -2.0, 0.5, 0.0], &[Areas]),
                ],
            ),
            (
                "doing it again",
                vec![
                    e("its own inverse, and no mirror", [1.0, 1.0, 0.0, -1.0], &[Involution, Triangular]),
                    e("its own inverse, in whole numbers", [2.0, -3.0, 1.0, -2.0], &[Involution]),
                    e("three times gives the identity", [0.0, -1.0, 1.0, -1.0], &[Areas]),
                    e("six times gives the identity", [1.0, -1.0, 1.0, 0.0], &[Areas]),
                    e("twice gives minus the identity", [1.0, -2.0, 1.0, -1.0], &[Areas]),
                    e("twice gives zero", [1.0, -1.0, 1.0, -1.0], &[Nilpotent, Singular, Defective]),
                    e("twice gives zero: a Jordan block", [0.0, 1.0, 0.0, 0.0], &[Nilpotent, Triangular]),
                    e("twice is the same as once", [2.0, -2.0, 1.0, -1.0], &[Projection]),
                ],
            ),
            (
                "one eigenvector line",
                vec![e("a Jordan block with 2", [2.0, 1.0, 0.0, 2.0], &[Defective, Triangular]), e("one eigenvector line, and not triangular", [3.0, 1.0, -1.0, 1.0], &[Defective])],
            ),
            (
                "triangular and diagonal",
                vec![e("upper triangular", [1.0, 2.0, 0.0, 3.0], &[Triangular]), e("lower triangular", [1.0, 0.0, 2.0, 3.0], &[Triangular]), e("diagonal", [2.0, 0.0, 0.0, 3.0], &[Diagonal, Symmetric])],
            ),
            (
                "with names",
                vec![
                    e("Fibonacci's matrix", [1.0, 1.0, 1.0, 0.0], &[Symmetric, Areas]),
                    e("Arnold's cat map", [2.0, 1.0, 1.0, 1.0], &[Symmetric, Areas]),
                    e("a Markov matrix", [0.9, 0.5, 0.1, 0.5], &[]),
                    e("a companion matrix", [0.0, 1.0, -2.0, 3.0], &[]),
                    e("a Vandermonde matrix", [1.0, 1.0, 1.0, 2.0], &[Symmetric]),
                    e("a contraction", [0.5, 0.3, -0.2, 0.6], &[]),
                ],
            ),
        ]
    })
}

/// The name of the entry that is this matrix (to the tolerance of the kinds), if one is.
pub fn name_of(m: DMat2) -> Option<&'static str> {
    groups().iter().flat_map(|g| g.1.iter()).find(|entry| maps::apart(entry.m, m) <= maps::TOL * maps::size(m).max(1.0)).map(|entry| entry.name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::apart;

    /// Every matrix of the gallery is of the kinds its entry says, its name is set as
    /// it should be, and no two entries have one name or one matrix.
    #[test]
    fn every_matrix_is_what_the_list_says() {
        let all: Vec<&Entry> = groups().iter().flat_map(|g| g.1.iter()).collect();
        assert!(all.len() >= 60, "{}", all.len());
        for (i, entry) in all.iter().enumerate() {
            for kind in entry.is {
                assert!(kind.is(entry.m), "{}: not {kind:?} ({})", entry.name, entry.m);
            }
            assert!(crate::typeset::inspect(entry.name).error.is_none() && entry.m.is_finite(), "{}", entry.name);
            // (the names are on the screen only while the list is open: read here as the lint reads what is)
            assert!(crate::headless::mathlint::lint("linmap2", entry.name).is_empty(), "{}: mathematics outside its dollars, or words inside them", entry.name);
            for other in &all[..i] {
                assert!(other.name != entry.name && apart(other.m, entry.m) > 1e-6, "{} and {}", other.name, entry.name);
            }
            assert_eq!(name_of(entry.m), Some(entry.name));
        }
        // what a name says in so many words
        let m = |name: &str| all.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("no entry {name}")).m;
        let id = DMat2::IDENTITY;
        let cubed = m("three times gives the identity");
        assert!(apart(cubed * cubed * cubed, id) < 1e-12 && apart(cubed, id) > 0.1);
        let sixth = m("six times gives the identity");
        assert!(apart(sixth * sixth * sixth, id * -1.0) < 1e-12 && apart(sixth * sixth * sixth * sixth * sixth * sixth, id) < 1e-12);
        let root = m("twice gives minus the identity");
        assert!(apart(root * root, id * -1.0) < 1e-12);
        // the turns turn by what they say, the mirrors mirror in the lines they say
        assert!((Facts2::of(m("a turn by 30°")).parts.theta().to_degrees() - 30.0).abs() < 1e-9);
        let hadamard = m("Hadamard's matrix: a mirror in the line at 22.5°");
        assert!((hadamard * maps::unit(22.5f64.to_radians()) - maps::unit(22.5f64.to_radians())).length() < 1e-12);
        let swap = m("a mirror in the line $y = x$: the swap");
        assert!((swap * DVec2::new(0.3, 1.7) - DVec2::new(1.7, 0.3)).length() < 1e-12);
        // a Markov matrix: no entry negative, each column adding up to 1; the doubly stochastic one, each row too
        let markov = m("a Markov matrix");
        assert!(markov.to_cols_array().iter().all(|x| *x >= 0.0) && (markov.x_axis.x + markov.x_axis.y - 1.0).abs() < 1e-12 && (markov.y_axis.x + markov.y_axis.y - 1.0).abs() < 1e-12);
        let doubly = m("a doubly stochastic matrix");
        assert!((doubly.x_axis.x + doubly.y_axis.x - 1.0).abs() < 1e-12 && (doubly.x_axis.x + doubly.x_axis.y - 1.0).abs() < 1e-12);
        // a companion matrix: of λ² − 3λ + 2, whose roots 1 and 2 are its eigenvalues
        match Facts2::of(m("a companion matrix")).eigen {
            Eigen2::Two { l, .. } => assert!((l[0] - 2.0).abs() < 1e-9 && (l[1] - 1.0).abs() < 1e-9),
            other => panic!("{other:?}"),
        }
        // the boost keeps areas; the ellipse map has eigenvalues ±i (round and round, never out)
        assert!(matches!(Facts2::of(m("round an ellipse")).eigen, Eigen2::Pair { re, im } if re.abs() < 1e-12 && (im - 1.0).abs() < 1e-12));
        // the shear along y = x leaves that line's points where they are
        let shear = m("a shear along the line $y = x$");
        assert!((shear * DVec2::ONE - DVec2::ONE).length() < 1e-12);
        // the slanted drop onto y = x lands everything on that line and leaves the line alone
        let slanted = m("a slanted drop onto the line $y = x$");
        assert!((slanted * DVec2::new(0.4, -2.0)).perp_dot(DVec2::ONE).abs() < 1e-12 && (slanted * DVec2::ONE - DVec2::ONE).length() < 1e-12);
    }
}
