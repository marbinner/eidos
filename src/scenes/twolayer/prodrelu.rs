//! A ReLU between two layers (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "prodrelu",
    title: "One ReLU in the middle: $y = w_1^\\top \\mathrm{relu}(W_2 x)$",
    group: crate::scenes::UNWRITTEN,
    blurb: "Two layers with a ReLU between them, beside the same two layers without it: what of the linear story survives (the slow start, the balance each unit keeps, learning in stages) and what is new (units that turn before they grow, and units that go dark).",
    make: |_| Box::new(crate::scenes::Unwritten),
};
