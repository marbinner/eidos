//! Geometric and negative binomial: waiting for successes (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "geometric",
    title: "Geometric and negative binomial: waiting for successes",
    group: crate::scenes::UNWRITTEN,
    blurb: "Trying until it works: how long the wait is, why a long run of failures makes success no nearer, and the wait for several successes as a count that spreads more than Poisson's.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
