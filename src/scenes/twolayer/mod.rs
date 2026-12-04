//! Two linear layers in a row, y = W₁W₂x, and how they learn: under gradient descent
//! (steps of a chosen length) and under gradient flow (the path those steps trace as
//! their length shrinks to nothing). Three scenes: two numbers, two 2 × 2 matrices,
//! matrices of any size. The arithmetic of all three is in `crate::math::product`.
//!
//! The notation is fixed for the three: W₂ acts first, W₁ second (many texts number the
//! layers the other way, and each scene says so once).

use crate::scenes::prelude::*;

// The scenes of this topic, in the order they appear in the catalogue. A scene not yet
// written holds its place here with a stand-in (`scenes::Unwritten`).
crate::scenes::topic!(prod1, prod2, prodn);

/// The heading the scenes of this topic are listed under.
#[allow(dead_code)] // (until its scenes are written)
pub const GROUP: &str = "Two linear layers: how they learn";

// The colours of the three scenes, one meaning each in all of them. (A scene uses the
// ones it needs: hence the allowances.) Any further colour comes from `pal`.
/// Gradient descent: its steps, its path, where it is now (the colour plain gradient
/// descent has in the optimisation course).
#[allow(dead_code)]
pub const DESCENT: Color = pal::SERIES[0];
/// Gradient flow: the path of infinitely small steps (drawn dashed where it is a line
/// beside gradient descent's).
#[allow(dead_code)]
pub const FLOW: Color = pal::WHITE;
/// What is to be fitted: the target slope, the target map and its singular values, and
/// the minima, where it is fitted exactly.
#[allow(dead_code)]
pub const TARGET: Color = pal::GREEN;
/// Curvature: the sharpness, the largest second derivative of the loss.
#[allow(dead_code)]
pub const CURVATURE: Color = pal::ORANGE;
/// A limit that the step's length sets: 2/η, the sharpest place gradient descent can rest.
#[allow(dead_code)]
pub const LIMIT: Color = pal::YELLOW;
/// What the flow keeps and a step changes: the imbalance between the two layers.
#[allow(dead_code)]
pub const KEPT: Color = pal::PURPLE;
/// The layer that acts second, W₁ (w₁).
#[allow(dead_code)]
pub const OUTER: Color = pal::BLUE;
/// The layer that acts first, W₂ (w₂).
#[allow(dead_code)]
pub const INNER: Color = pal::PINK;
/// Something that has gone wrong: a run thrown off, a loss that grows.
#[allow(dead_code)]
pub const ALARM: Color = pal::RED;
