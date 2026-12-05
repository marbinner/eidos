//! Noisy steps on two weights (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "prodnoise",
    title: "Noisy steps: the slide to the flattest answer",
    group: crate::scenes::UNWRITTEN,
    blurb: "Two weights in a row, trained on a few points at a time. The flow and plain gradient descent stop where they reach the floor of answers; noisy steps keep sliding along it, to the point where the floor is flattest.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
