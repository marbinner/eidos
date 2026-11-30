//! Extremes: the largest of many (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "extremes",
    title: "Extremes: the largest of many",
    group: crate::scenes::UNWRITTEN,
    blurb: "The largest of many draws has laws of its own: three shapes that a maximum can settle on, how often a record falls, and what a hundred-year flood is.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
