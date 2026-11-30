//! Gamma: waiting for several events (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "gamma",
    title: "Gamma: waiting for several events",
    group: crate::scenes::UNWRITTEN,
    blurb: "The wait for the k-th event, the sum of exponential waits, with a shape that need not be a whole number: its relatives, its additions, and its place as a belief about a rate.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
