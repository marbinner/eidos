//! More layers in a row (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "prodl",
    title: "More layers: $y = w_1 w_2 \\cdots w_L x$",
    group: crate::scenes::UNWRITTEN,
    blurb: "The same product with more factors, trained by gradient flow and by gradient descent: the wait at the start grows from a logarithm to a power, the rise sharpens, and the floor of answers becomes a surface with one flattest point.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
