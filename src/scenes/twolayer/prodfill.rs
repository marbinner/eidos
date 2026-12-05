//! Filling in a matrix (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "prodfill",
    title: "Filling in a matrix: what the gaps become",
    group: crate::scenes::UNWRITTEN,
    blurb: "Two layers fitted to some entries of a matrix and left free on the rest: a large start leaves the gaps as they were, a small start fills them with the matrix of lowest rank that fits.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
