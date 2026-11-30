//! Student's t: a bell with an unsure spread (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "studentt",
    title: "Student's t: a bell with an unsure spread",
    group: crate::scenes::UNWRITTEN,
    blurb: "Divide by an estimated spread instead of the true one and the bell grows heavy tails: where the t comes from, how heavy its tails are, and what using the bell in its place costs.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
