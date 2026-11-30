//! Sufficient statistics (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "sufficient",
    title: "Sufficient statistics",
    group: crate::scenes::UNWRITTEN,
    blurb: "What a sample can forget without losing anything about a parameter: one or two numbers that carry the whole likelihood, and the models for which no such numbers exist.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
