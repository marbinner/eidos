//! Heavy tails: Cauchy and Pareto (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "heavytails",
    title: "Heavy tails: Cauchy and Pareto",
    group: crate::scenes::UNWRITTEN,
    blurb: "Distributions whose rare large values decide everything: a mean that averaging does not settle, one draw that outweighs the rest together, and the straight line on logarithmic axes.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
