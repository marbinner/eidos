//! Bernoulli and binomial: counting successes (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "bernoulli",
    title: "Bernoulli and binomial: counting successes",
    group: crate::scenes::UNWRITTEN,
    blurb: "The same try made again and again, each a success with the same chance: how many succeed, why the count spreads as it does, and what breaks when the tries are not independent.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
