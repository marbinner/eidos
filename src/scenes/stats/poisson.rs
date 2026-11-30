//! Poisson: counting rare events (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "poisson",
    title: "Poisson: counting rare events",
    group: crate::scenes::UNWRITTEN,
    blurb: "Events scattered at random at a steady rate: how many fall in a window, why the mean and the variance are the same number, and how thinning, adding and clustering change the count.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
