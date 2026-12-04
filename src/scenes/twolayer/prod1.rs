//! Two weights in a row (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "prod1",
    title: "Two weights in a row: $y = w_1 w_2 x$",
    group: crate::scenes::UNWRITTEN,
    blurb: "The smallest network there is, trained by gradient flow and by gradient descent: a slow start at a saddle, a whole valley of answers, and how the length of the step decides which of them is found.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
