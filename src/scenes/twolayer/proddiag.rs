//! Many answers fit: which one is found (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "proddiag",
    title: "Many answers fit: which one a start finds",
    group: crate::scenes::UNWRITTEN,
    blurb: "More weights than data, each weight a product of two: every start fits the data exactly, and the size of the start decides whether the answer found is the smallest one or one with only a few weights in use.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
