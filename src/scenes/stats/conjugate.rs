//! Conjugate priors (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "conjugate",
    title: "Conjugate priors",
    group: crate::scenes::UNWRITTEN,
    blurb: "Pairs of prior and likelihood for which updating a belief is adding numbers: imagined earlier observations, the predictions that follow, and what such a prior cannot say.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
