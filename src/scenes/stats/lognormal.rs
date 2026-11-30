//! Log-normal: when effects multiply (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "lognormal",
    title: "Log-normal: when effects multiply",
    group: crate::scenes::UNWRITTEN,
    blurb: "Multiply many random factors and the logarithm does the adding: a skewed curve whose mean sits far above its typical value, and a bell again on a logarithmic axis.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
