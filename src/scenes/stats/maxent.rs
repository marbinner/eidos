//! Maximum entropy (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "maxent",
    title: "Maximum entropy",
    group: crate::scenes::UNWRITTEN,
    blurb: "Of all distributions that agree with what is known, the one that assumes least: why knowing a mean gives the exponential, a mean and a variance the bell, and nothing at all the uniform.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
