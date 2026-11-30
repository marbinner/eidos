//! The normal distribution (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "normal",
    title: "The normal distribution",
    group: crate::scenes::UNWRITTEN,
    blurb: "The bell curve from several sides: what its two numbers mean, why sums land on it, which properties single it out, and how to tell when data do not follow it.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
