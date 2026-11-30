//! How the distributions are related (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "distmap",
    title: "How the distributions are related",
    group: crate::scenes::UNWRITTEN,
    blurb: "A map of the distributions with a live demonstration on every road: sums, limits, transformations, mixtures and special cases that turn one into another.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
