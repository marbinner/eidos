//! Beta: a distribution of probabilities (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "beta",
    title: "Beta: a distribution of probabilities",
    group: crate::scenes::UNWRITTEN,
    blurb: "A distribution on the numbers from 0 to 1, seen as a belief about a chance, as the k-th smallest of some uniform numbers, and as a share of a random total.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
