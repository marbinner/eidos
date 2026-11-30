//! Categorical, multinomial and Dirichlet: several outcomes (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "multinomial",
    title: "Categorical, multinomial and Dirichlet: several outcomes",
    group: crate::scenes::UNWRITTEN,
    blurb: "A die with unequal faces, the counts of many rolls as a point in a triangle, and the Dirichlet as a distribution over the die itself.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
