//! A gallery of 3 × 3 matrices worth knowing: the plain ones, the turns and mirrors,
//! the shears and drops, the ones with names. Chosen from a list in the panel, the map
//! goes to the one chosen; from there it is the visitor's to change.
//!
//! Each entry says which kinds of map it must be of, and a test holds every entry to
//! that: so a slip of the pen in a matrix does not end up on the screen under a name
//! it has no right to.

use super::*;

/// A matrix of the gallery: what the list calls it, the matrix, and kinds it is of.
pub struct Entry {
    pub name: &'static str,
    pub m: DMat3,
    /// (What the test holds the entry to.)
    #[cfg_attr(not(test), allow(dead_code))]
    pub is: &'static [Kind3],
}

fn e(name: &'static str, rows: [[f64; 3]; 3], is: &'static [Kind3]) -> Entry {
    Entry { name, m: maps3::rows(rows), is }
}

fn matrix(name: &'static str, m: DMat3, is: &'static [Kind3]) -> Entry {
    Entry { name, m, is }
}

/// The gallery, in groups: a heading and its matrices.
pub fn groups() -> &'static [(&'static str, Vec<Entry>)] {
    use Kind3::*;
    static GROUPS: std::sync::OnceLock<Vec<(&'static str, Vec<Entry>)>> = std::sync::OnceLock::new();
    GROUPS.get_or_init(|| {
        let id = DMat3::IDENTITY;
        let turn = |axis: DVec3, degrees: f64| maps3::turn(axis.normalize(), degrees.to_radians());
        let d = |a: f64, b: f64, c: f64| DMat3::from_diagonal(DVec3::new(a, b, c));
        let ones = maps3::outer(DVec3::ONE, DVec3::ONE);
        let diagonal = DVec3::ONE.normalize();
        let (c30, s30) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        vec![
            (
                "plain",
                vec![
                    matrix("the identity", id, &[Identity, Rotation, Symmetric]),
                    matrix("the zero map", DMat3::ZERO, &[Singular]),
                    e("the map this scene opens with", [[1.2, -0.4, 0.2], [0.3, 1.0, 0.2], [0.0, 0.3, 1.4]], &[]),
                ],
            ),
            (
                "turns",
                vec![
                    matrix("a quarter turn about $x$", turn(DVec3::X, 90.0), &[Rotation]),
                    matrix("a quarter turn about $y$", turn(DVec3::Y, 90.0), &[Rotation]),
                    matrix("a quarter turn about $z$", turn(DVec3::Z, 90.0), &[Rotation]),
                    matrix("a turn by 45° about $z$", turn(DVec3::Z, 45.0), &[Rotation]),
                    matrix("half a turn about $z$", d(-1.0, -1.0, 1.0), &[Rotation, Diagonal, Involution]),
                    e("a third of a turn about the diagonal: the axes cycled", [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[Rotation]),
                    matrix("a turn by 63° about the diagonal", turn(DVec3::ONE, 63.0), &[Rotation]),
                ],
            ),
            (
                "mirrors",
                vec![
                    matrix("a mirror in the floor", d(1.0, 1.0, -1.0), &[Reflection, Diagonal, Involution]),
                    matrix("a mirror in the wall $x = 0$", d(-1.0, 1.0, 1.0), &[Reflection, Diagonal]),
                    e("a mirror in the plane $x = y$: $x$ and $y$ swapped", [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], &[Reflection, Symmetric]),
                    e("a mirror in the plane $x = z$: the axes reversed", [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], &[Reflection, Symmetric]),
                    matrix("a mirror at right angles to the diagonal", maps3::mirror(diagonal), &[Reflection, Symmetric]),
                    matrix("every point to its opposite", d(-1.0, -1.0, -1.0), &[Lengths, Scaling, Involution]),
                    matrix("a quarter turn about $z$, and a mirror in the floor", turn(DVec3::Z, 90.0) * d(1.0, 1.0, -1.0), &[Lengths]),
                ],
            ),
            (
                "scalings",
                vec![
                    matrix("twice the size", d(2.0, 2.0, 2.0), &[Scaling, Angles]),
                    matrix("half the size", d(0.5, 0.5, 0.5), &[Scaling, Angles]),
                    matrix("a stretch along $z$", d(1.0, 1.0, 2.0), &[Diagonal, Symmetric]),
                    matrix("a brick: longer, the same, shorter, and the same volume", d(2.0, 1.0, 0.5), &[Diagonal, Volumes]),
                    matrix("diagonal, one factor negative", d(1.5, 1.0, -0.5), &[Diagonal]),
                    matrix("a turn and a scaling", turn(DVec3::Z, 40.0) * 1.4, &[Angles]),
                ],
            ),
            (
                "shears",
                vec![
                    e("a shear: $x$ by $y$", [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &[Shear, Volumes, Triangular]),
                    e("a shear: $x$ by $z$", [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &[Shear, Volumes, Triangular]),
                    e("a shear: $z$ by $x$", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], &[Shear, Volumes, Triangular]),
                    matrix("a shear of the floor's diagonal, by height", id + maps3::outer(DVec3::new(1.0, 1.0, 0.0).normalize(), DVec3::Z), &[Shear, Volumes]),
                ],
            ),
            (
                "drops and squashes",
                vec![
                    matrix("a drop onto the floor", d(1.0, 1.0, 0.0), &[OrthProjection, Projection, Singular]),
                    matrix("a drop onto the $z$ axis", d(0.0, 0.0, 1.0), &[OrthProjection, Singular]),
                    matrix("a drop onto the plane at right angles to the diagonal", id - ones * (1.0 / 3.0), &[OrthProjection, Symmetric]),
                    matrix("a drop onto the diagonal line", ones * (1.0 / 3.0), &[OrthProjection, Symmetric]),
                    e("a slanted drop onto the floor", [[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 0.0]], &[Projection, Singular]),
                    matrix("all ones", ones, &[Singular, Symmetric]),
                    e("flat: the third column is the sum of the others", [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.5, 0.5, 1.0]], &[Singular]),
                    e("nearly flat", [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.5, 0.5, 1.05]], &[]),
                    e("onto a line", [[1.0, 0.5, -0.5], [0.6, 0.3, -0.3], [0.8, 0.4, -0.4]], &[Singular]),
                ],
            ),
            (
                "symmetric",
                vec![
                    e("the second difference", [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]], &[Symmetric]),
                    e("a triangle's Laplacian", [[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]], &[Symmetric, Singular]),
                    e("Hilbert's matrix", [[1.0, 0.5, 1.0 / 3.0], [0.5, 1.0 / 3.0, 0.25], [1.0 / 3.0, 0.25, 0.2]], &[Symmetric]),
                    e("Pascal's matrix", [[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 3.0, 6.0]], &[Symmetric, Volumes]),
                    e("symmetric, one factor negative", [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &[Symmetric]),
                    e("a doubly stochastic matrix", [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]], &[Symmetric]),
                ],
            ),
            (
                "skew-symmetric",
                vec![
                    e("the cross product with $e_3$", [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], &[Skew, Singular]),
                    e("the cross product with $(1, 1, 1)$", [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], &[Skew, Singular]),
                ],
            ),
            (
                "doing it again",
                vec![
                    e("twice gives zero", [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], &[Singular, Triangular]),
                    e("three times gives zero: a Jordan block", [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], &[Singular, Triangular]),
                    e("its own inverse, and no mirror", [[1.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], &[Involution, Triangular]),
                    e("twice is the same as once, slanted", [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], &[Projection, Singular]),
                ],
            ),
            (
                "triangular, and too few eigenvectors",
                vec![
                    e("running sums: upper triangular, all ones", [[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], &[Triangular, Volumes]),
                    e("differences: the inverse of the running sums", [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]], &[Triangular, Volumes]),
                    e("Pascal's triangle: lower triangular", [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 2.0, 1.0]], &[Triangular, Volumes]),
                    e("a Jordan block with 1", [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], &[Triangular, Volumes]),
                    e("a Jordan block, and a 2 beside it", [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]], &[Triangular]),
                ],
            ),
            (
                "with names",
                vec![
                    e("a Markov matrix", [[0.8, 0.1, 0.3], [0.1, 0.7, 0.2], [0.1, 0.2, 0.5]], &[]),
                    e("a circulant matrix", [[1.0, 0.5, 0.2], [0.2, 1.0, 0.5], [0.5, 0.2, 1.0]], &[]),
                    e("a Vandermonde matrix", [[1.0, -1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], &[]),
                    e("a companion matrix", [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]], &[]),
                    e("a spiral: turning and shrinking about $z$, growing along it", [[0.8 * c30, -0.8 * s30, 0.0], [0.8 * s30, 0.8 * c30, 0.0], [0.0, 0.0, 1.2]], &[]),
                ],
            ),
        ]
    })
}

/// The name of the entry that is this matrix (to the tolerance of the kinds), if one is.
pub fn name_of(m: DMat3) -> Option<&'static str> {
    groups().iter().flat_map(|g| g.1.iter()).find(|entry| maps3::apart(entry.m, m) <= maps3::size(m).max(1.0) * 1e-4).map(|entry| entry.name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::apart;

    /// Every matrix of the gallery is of the kinds its entry says, its name is set as
    /// it should be, and no two entries have one name or one matrix.
    #[test]
    fn every_matrix_is_what_the_list_says() {
        let all: Vec<&Entry> = groups().iter().flat_map(|g| g.1.iter()).collect();
        assert!(all.len() >= 50, "{}", all.len());
        for (i, entry) in all.iter().enumerate() {
            for kind in entry.is {
                assert!(kind.is(entry.m), "{}: not {kind:?} ({})", entry.name, entry.m);
            }
            assert!(crate::typeset::inspect(entry.name).error.is_none() && entry.m.is_finite(), "{}", entry.name);
            // (the names are on the screen only while the list is open: read here as the lint reads what is)
            assert!(crate::headless::mathlint::lint("linmap3", entry.name).is_empty(), "{}: mathematics outside its dollars, or words inside them", entry.name);
            for other in &all[..i] {
                assert!(other.name != entry.name && apart(other.m, entry.m) > 1e-6, "{} and {}", other.name, entry.name);
            }
            assert_eq!(name_of(entry.m), Some(entry.name));
        }
        // what a name says in so many words
        let m = |name: &str| all.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("no entry {name}")).m;
        let id = DMat3::IDENTITY;
        // the axes cycled: x to y to z to x, a third of a turn about the diagonal
        let cycle = m("a third of a turn about the diagonal: the axes cycled");
        assert!((cycle * DVec3::X - DVec3::Y).length() < 1e-12 && (cycle * DVec3::Y - DVec3::Z).length() < 1e-12 && apart(cycle * cycle * cycle, id) < 1e-12);
        let (axis, angle) = maps3::axis_angle(cycle);
        assert!(axis.cross(DVec3::ONE).length() < 1e-9 && (angle.to_degrees() - 120.0).abs() < 1e-9);
        let (axis, angle) = maps3::axis_angle(m("a turn by 63° about the diagonal"));
        assert!(axis.cross(DVec3::ONE).length() < 1e-9 && (angle.to_degrees() - 63.0).abs() < 1e-9);
        // powers
        let twice = m("twice gives zero");
        assert!(apart(twice * twice, DMat3::ZERO) < 1e-12 && apart(twice, DMat3::ZERO) > 0.5);
        let thrice = m("three times gives zero: a Jordan block");
        assert!(apart(thrice * thrice * thrice, DMat3::ZERO) < 1e-12 && apart(thrice * thrice, DMat3::ZERO) > 0.5);
        // the running sums and the differences undo each other
        assert!(apart(m("running sums: upper triangular, all ones") * m("differences: the inverse of the running sums"), id) < 1e-12);
        // the cross products are cross products
        let x = DVec3::new(0.3, -1.1, 0.7);
        assert!((m("the cross product with $e_3$") * x - DVec3::Z.cross(x)).length() < 1e-12 && (m("the cross product with $(1, 1, 1)$") * x - DVec3::ONE.cross(x)).length() < 1e-12);
        // a Markov matrix: no entry negative, each column adding up to 1; the doubly stochastic one, each row too
        let markov = m("a Markov matrix");
        assert!(markov.to_cols_array().iter().all(|v| *v >= 0.0) && (0..3).all(|k| (markov.col(k).element_sum() - 1.0).abs() < 1e-12));
        let doubly = m("a doubly stochastic matrix");
        assert!((0..3).all(|k| (doubly.col(k).element_sum() - 1.0).abs() < 1e-12 && (doubly.row(k).element_sum() - 1.0).abs() < 1e-12));
        // a circulant: each row the one above, moved one place on
        let c = m("a circulant matrix");
        assert!((0..3).all(|i| (0..3).all(|j| (c.col(j)[i] - c.col((j + 1) % 3)[(i + 1) % 3]).abs() < 1e-12)));
        // a Vandermonde matrix: rows 1, x, x² for x = −1, 0, 1
        let v = m("a Vandermonde matrix");
        assert!([-1.0f64, 0.0, 1.0].iter().enumerate().all(|(i, x)| (v.row(i) - DVec3::new(1.0, *x, x * x)).length() < 1e-12));
        // a companion matrix: of λ³ − λ − 1, so its real eigenvalue is the root of that (1.3247...)
        let facts = Facts3::of(m("a companion matrix"));
        assert!(facts.eigen.real.iter().any(|r| (r.l.powi(3) - r.l - 1.0).abs() < 1e-8) && facts.eigen.pair.is_some());
        // the flat one: its third column is the sum of the other two
        let flat = m("flat: the third column is the sum of the others");
        assert!((flat.z_axis - flat.x_axis - flat.y_axis).length() < 1e-12);
        // the slanted drop lands everything on the floor and leaves the floor alone
        let slanted = m("a slanted drop onto the floor");
        assert!((slanted * DVec3::new(0.4, -2.0, 1.3)).z.abs() < 1e-12 && (slanted * DVec3::new(0.4, -2.0, 0.0) - DVec3::new(0.4, -2.0, 0.0)).length() < 1e-12);
        // the mirror with a turn turns space inside out and keeps lengths, and is no plain mirror
        let both = m("a quarter turn about $z$, and a mirror in the floor");
        assert!(both.determinant() < 0.0 && !Kind3::Reflection.is(both));
        assert!(Facts3::of(m("onto a line")).rank == 1 && Facts3::of(m("nearly flat")).rank == 3);
    }
}
