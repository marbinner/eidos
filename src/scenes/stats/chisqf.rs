//! Chi-square and F: sums of squares (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "chisqf",
    title: "Chi-square and F: sums of squares",
    group: crate::scenes::UNWRITTEN,
    blurb: "The squared length of a normal vector, the spread of a sample scaled by the truth, and the ratio of two such: where degrees of freedom come from and what they count.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
