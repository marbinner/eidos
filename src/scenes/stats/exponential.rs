//! Exponential and Weibull: waiting, with and without memory (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "exponential",
    title: "Exponential and Weibull: waiting, with and without memory",
    group: crate::scenes::UNWRITTEN,
    blurb: "The wait for an event that comes at a steady rate forgets how long it has lasted; lifetimes whose risk rises or falls with age do not.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
