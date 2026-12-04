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
pub const GROUP: &str = "Two linear layers: how they learn";

// The colours of the three scenes, one meaning each in all of them. Any further colour
// comes from `pal`.
/// Gradient descent: its steps, its path, where it is now (the colour plain gradient
/// descent has in the optimisation course).
pub const DESCENT: Color = pal::SERIES[0];
/// Gradient flow: the path of infinitely small steps (drawn dashed where it is a line
/// beside gradient descent's).
pub const FLOW: Color = pal::WHITE;
/// What is to be fitted: the target slope, the target map and its singular values, and
/// the minima, where it is fitted exactly.
pub const TARGET: Color = pal::GREEN;
/// Curvature: the sharpness, the largest second derivative of the loss.
pub const CURVATURE: Color = pal::ORANGE;
/// A limit that the step's length sets: 2/η, the sharpest place gradient descent can rest.
pub const LIMIT: Color = pal::YELLOW;
/// What the flow keeps and a step changes: the imbalance between the two layers.
pub const KEPT: Color = pal::PURPLE;
/// The layer that acts second, W₁ (w₁).
pub const OUTER: Color = pal::BLUE;
/// The layer that acts first, W₂ (w₂).
pub const INNER: Color = pal::PINK;
/// Something that has gone wrong: a run thrown off, a loss that grows.
pub const ALARM: Color = pal::RED;
