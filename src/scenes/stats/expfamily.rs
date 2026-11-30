//! The exponential family (planned; not written yet).

use super::*;

pub const DEF: SceneDef = SceneDef {
    id: "expfamily",
    title: "The exponential family",
    group: crate::scenes::UNWRITTEN,
    blurb: "One formula that most named distributions fit: a natural parameter, a sufficient statistic and a normaliser whose slope is the mean and whose curvature is the variance.",
    make: |_| Box::new(crate::scenes::Unwritten),
};
