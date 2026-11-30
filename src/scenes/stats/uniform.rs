//! Uniform: the raw material of chance (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "uniform",
    title: "Uniform: the raw material of chance",
    group: crate::scenes::UNWRITTEN,
    blurb: "Every value as likely as every other: how all other random numbers are made from it, why a correct model turns data back into it, and what its largest and k-th smallest values do.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
