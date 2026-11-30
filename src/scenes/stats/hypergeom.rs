//! Hypergeometric: drawing without putting back (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "hypergeom",
    title: "Hypergeometric: drawing without putting back",
    group: crate::scenes::UNWRITTEN,
    blurb: "Draws from a finite lot with no replacement: how the count of marked ones differs from the binomial's, and what it says about card hands, recaptured fish and a two-by-two table.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
