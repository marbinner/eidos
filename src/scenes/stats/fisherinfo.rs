//! Fisher information (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "fisherinfo",
    title: "Fisher information",
    group: crate::scenes::UNWRITTEN,
    blurb: "How much one observation says about a parameter: the spread of the score, the curvature of the log-likelihood, and the limit it puts on any unbiased estimate.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
