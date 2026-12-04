//! Two layers of any size (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "prodn",
    title: "Two layers of any size: $y = W_1 W_2 x$",
    group: crate::scenes::UNWRITTEN,
    blurb: "A hidden layer between any number of inputs and outputs: singular values that switch on in turn, pauses at saddles, a taste for low rank, and what a long step changes.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
