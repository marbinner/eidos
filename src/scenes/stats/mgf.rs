//! Generating functions and cumulants (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "mgf",
    title: "Generating functions and cumulants",
    group: crate::scenes::UNWRITTEN,
    blurb: "One function that holds every moment of a distribution: why sums become products, why cumulants add, and how the bell appears when all but two of them fade.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
