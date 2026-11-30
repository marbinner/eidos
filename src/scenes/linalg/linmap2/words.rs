//! What the scene says in words: the name of each kind of map and what the name
//! means, and one sentence that says what the map on the picture does, with numbers,
//! such that the sentence alone would let a reader rebuild the map.

use super::*;

/// The kind's name, as it stands on a tag.
pub fn name(kind: Kind2) -> &'static str {
    match kind {
        Kind2::Lengths => "lengths",
        Kind2::Angles => "angles",
        Kind2::Areas => "areas",
        Kind2::Identity => "identity",
        Kind2::Scaling => "uniform scaling",
        Kind2::Rotation => "rotation",
        Kind2::Reflection => "reflection",
        Kind2::Shear => "shear",
        Kind2::Projection => "projection",
        Kind2::OrthProjection => "orthogonal projection",
        Kind2::Symmetric => "symmetric",
        Kind2::Skew => "skew-symmetric",
        Kind2::Diagonal => "diagonal",
        Kind2::Triangular => "triangular",
        Kind2::Involution => "its own inverse",
        Kind2::Nilpotent => "nilpotent",
        Kind2::Singular => "singular",
        Kind2::Defective => "one eigenvector line",
    }
}

/// The equation that makes a matrix of the kind, and what it means for the picture.
pub fn means(kind: Kind2) -> &'static str {
    match kind {
        Kind2::Lengths => r"$A^\top A = I$ (an orthogonal matrix): every arrow keeps its length. A rotation or a reflection.",
        Kind2::Angles => r"$A^\top A = cI$ with $c > 0$: the angle between any two arrows is kept, so every shape keeps its shape. A rotation or a reflection, scaled.",
        Kind2::Areas => r"$|\det A| = 1$: every shape keeps its area.",
        Kind2::Identity => "$A = I$: every point stays where it is.",
        Kind2::Scaling => "$A = cI$: every arrow is multiplied by the same number $c$.",
        Kind2::Rotation => r"$A^\top A = I$ and $\det A = 1$: the plane is turned about $0$.",
        Kind2::Reflection => r"$A^\top A = I$ and $\det A = -1$: the plane is mirrored in a line through $0$.",
        Kind2::Shear => r"$(A - I)^2 = 0$ and $A \ne I$: one line through $0$ stays put, point for point, and every line parallel to it slides along itself.",
        Kind2::Projection => "$A^2 = A$: every point is dropped onto a line and the points of that line stay put, so doing it again changes nothing. (Leaving every point alone, and sending every point to $0$, count too.)",
        Kind2::OrthProjection => r"$A^2 = A = A^\top$: every point is dropped onto a line at right angles to it.",
        Kind2::Symmetric => r"$A = A^\top$: a scaling along two lines at right angles, with no turning.",
        Kind2::Skew => r"$A = -A^\top$: every arrow lands at right angles to itself. A quarter turn, scaled.",
        Kind2::Diagonal => "zeros off the diagonal: a scaling along the two axes.",
        Kind2::Triangular => "a zero below the diagonal or above it: the $x$ axis, or the $y$ axis, stays on itself.",
        Kind2::Involution => "$A^2 = I$ (an involution): doing it twice puts everything back.",
        Kind2::Nilpotent => "$A^2 = 0$: doing it twice sends everything to $0$.",
        Kind2::Singular => r"$\det A = 0$: the plane is squashed onto a line or a point, and the map cannot be undone.",
        Kind2::Defective => "a repeated eigenvalue with only one line of eigenvectors (a defective matrix): no two lines for the map to scale along.",
    }
}

/// An angle in degrees to one decimal, as written and as a number (in radians again).
fn degrees(a: f64) -> (String, f64) {
    let d = (a.to_degrees() * 10.0).round() / 10.0;
    let d = if d == 0.0 { 0.0 } else { d };
    let text = if d == d.round() { format!("{d:.0}°") } else { format!("{d:.1}°") };
    (text, d.to_radians())
}

/// The angle of a line through 0 (the same line half a turn on), from 0° up to 180°.
fn line_degrees(a: f64) -> (String, f64) {
    let mut d = (a.to_degrees().rem_euclid(180.0) * 10.0).round() / 10.0;
    // (180° is the line at 0° again; and a nought with a minus sign is a nought)
    if d >= 180.0 || d == 0.0 {
        d = 0.0;
    }
    let text = if d == d.round() { format!("{d:.0}°") } else { format!("{d:.1}°") };
    (text, d.to_radians())
}

/// A turn, in words: "by 30° anticlockwise".
fn turn_words(a: f64) -> (String, f64) {
    // (between −180° and 180°: the short way round)
    let a = (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    let (text, back) = degrees(a.abs());
    if back == 0.0 {
        // (a turn there is, or the map would have been called symmetric: too small to show)
        ("by less than 0.05°".to_string(), 0.0)
    } else if (back - std::f64::consts::PI).abs() < 1e-9 {
        ("half round".to_string(), std::f64::consts::PI)
    } else if a > 0.0 {
        (format!("by {text} anticlockwise"), back)
    } else {
        (format!("by {text} clockwise"), -back)
    }
}

/// A factor to two decimals, as a formula and as the number written.
fn factor(v: f64) -> (String, f64) {
    let r = (v * 100.0).round() / 100.0;
    let r = if r == 0.0 { 0.0 } else { r };
    (format!("${}$", num(r, 2)), r)
}

/// What a sentence says, and the map a reader would rebuild from its numbers alone.
pub struct Told {
    pub text: String,
    /// (What the tests hold the sentence to.)
    #[cfg_attr(not(test), allow(dead_code))]
    pub map: DMat2,
}

/// One sentence on what the map does to the plane.
pub fn describe(f: &Facts2) -> Told {
    let m = f.m;
    let v = f.v();
    let angle = |d: DVec2| d.y.atan2(d.x);
    if f.rank == 0 {
        return Told { text: "Sends every point to $0$.".to_string(), map: DMat2::ZERO };
    }
    if f.rank == 1 {
        // onto the line along u₁; the points of each line along v₂ land together
        let (onto, onto_a) = line_degrees(f.alpha);
        let (along, along_a) = line_degrees(angle(v[1]));
        let (d, k) = (maps::unit(onto_a), maps::unit(along_a));
        // the drop along k onto the line along d: x ↦ d (n·x)/(n·d), n at right angles to k
        let n = maps::J * k;
        let drop = DMat2::from_cols(d * (n.x / n.dot(d)), d * (n.y / n.dot(d)));
        if f.is(Kind2::OrthProjection) {
            return Told { text: format!("Drops every point at right angles onto the line at {onto}, and leaves the points of that line where they are."), map: drop };
        }
        if f.is(Kind2::Projection) {
            return Told { text: format!("Drops every point onto the line at {onto}, moving it along the direction at {along}, and leaves the points of that line where they are."), map: drop };
        }
        // Any other: A x = σ₁ (v₁·x) u₁. The points of a line along v₂ land together,
        // and how far apart two such lines are is scaled by σ₁. (Which way round the
        // plane lands on the line, the sentence leaves unsaid.)
        let (by, by_v) = factor(f.sigma[0]);
        let across = maps::J * k;
        let side = if (m * across).dot(d) >= 0.0 { 1.0 } else { -1.0 };
        let map = DMat2::from_cols(d * (across.x * by_v * side), d * (across.y * by_v * side));
        let text = if f.is(Kind2::Nilpotent) {
            format!("Squashes the plane onto the line at {onto}, scaling distances from that line by {by}, and sends the line itself to $0$: doing it twice leaves nothing.")
        } else {
            format!("Squashes the plane onto the line at {onto}: all the points of any line at {along} land on one point, and distances across those lines are scaled by {by}.")
        };
        return Told { text, map };
    }
    if f.is(Kind2::Identity) {
        return Told { text: "Leaves every point where it is.".to_string(), map: DMat2::IDENTITY };
    }
    if f.is(Kind2::Scaling) {
        let (c, c_v) = factor(f.parts.t);
        let text = if c_v > 1.0 {
            format!("Enlarges everything {c} times, away from $0$.")
        } else if c_v > 0.0 {
            format!("Shrinks everything to {c} of its size, towards $0$.")
        } else if c_v == -1.0 {
            "Turns the plane half round: every point goes to the one opposite it.".to_string()
        } else {
            format!("Turns the plane half round and scales it by {}.", factor(-f.parts.t).0)
        };
        return Told { text, map: DMat2::IDENTITY * c_v };
    }
    // the turn, or the mirror, that follows the stretch with no turning
    let (turned, turned_a) = turn_words(f.alpha - f.beta);
    let (glass, glass_a) = line_degrees(0.5 * (f.alpha + f.beta));
    if f.is(Kind2::Rotation) {
        return Told { text: format!("Turns the plane {turned} about $0$, and changes nothing else."), map: maps::turn(turned_a) };
    }
    if f.is(Kind2::Reflection) {
        return Told { text: format!("Mirrors the plane in the line at {glass}."), map: maps::mirror(glass_a) };
    }
    if f.is(Kind2::Angles) {
        let (k, k_v) = factor(f.sigma[0]);
        return if f.flip > 0.0 {
            Told { text: format!("Turns the plane {turned} and scales it by {k}: every shape keeps its shape."), map: maps::turn(turned_a) * k_v }
        } else {
            Told { text: format!("Mirrors the plane in the line at {glass} and scales it by {k}: every shape keeps its shape, turned over."), map: maps::mirror(glass_a) * k_v }
        };
    }
    if f.is(Kind2::Shear) {
        // A x = x + s (n·x) d, with d along the line that stays put and n at right angles to it
        if let Eigen2::One { v: d, .. } = f.eigen {
            let (line, line_a) = line_degrees(angle(d));
            let d = maps::unit(line_a);
            let n = maps::J * d;
            let (s, s_v) = factor(d.dot((m - DMat2::IDENTITY) * n).abs());
            let side = if d.dot((m - DMat2::IDENTITY) * n) >= 0.0 { 1.0 } else { -1.0 };
            let map = DMat2::IDENTITY + DMat2::from_cols(d * (n.x * s_v * side), d * (n.y * s_v * side));
            return Told { text: format!("Slides every line parallel to the line at {line} along itself, by {s} times its distance from that line, which stays put."), map };
        }
    }
    if f.is(Kind2::Symmetric) {
        if let Eigen2::Two { l, v: e } = f.eigen {
            let (first, first_a) = line_degrees(angle(e[0]));
            let (second, _) = line_degrees(angle(e[0]) + std::f64::consts::FRAC_PI_2);
            let ((a, a_v), (b, b_v)) = (factor(l[0]), factor(l[1]));
            let e0 = maps::unit(first_a);
            let e1 = maps::J * e0;
            let outer = |e: DVec2, s: f64| DMat2::from_cols(e * (e.x * s), e * (e.y * s));
            let back = if b_v < 0.0 || a_v < 0.0 { " (a negative factor turns the arrows on its line round)" } else { "" };
            return Told { text: format!("Scales by {a} along the line at {first} and by {b} along the line at {second}, at right angles to it{back}, and turns nothing."), map: outer(e0, a_v) + outer(e1, b_v) };
        }
    }
    // any other map: a stretch along two lines at right angles, then a turn or a mirror
    let (first, first_a) = line_degrees(f.beta);
    let ((a, a_v), (b, b_v)) = (factor(f.sigma[0]), factor(f.sigma[1]));
    let e0 = maps::unit(first_a);
    let e1 = maps::J * e0;
    let outer = |e: DVec2, s: f64| DMat2::from_cols(e * (e.x * s), e * (e.y * s));
    let stretch = outer(e0, a_v) + outer(e1, b_v);
    if f.flip > 0.0 {
        Told { text: format!("Stretches by {a} along the line at {first} and by {b} across it, then turns the plane {turned}."), map: maps::turn(turned_a) * stretch }
    } else {
        Told { text: format!("Stretches by {a} along the line at {first} and by {b} across it, then mirrors the plane in the line at {glass}."), map: maps::mirror(glass_a) * stretch }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::{apart, rows, size, KINDS2};

    /// Whatever the matrix, the sentence's own numbers rebuild it, to the rounding of
    /// the numbers; and every kind of sentence is come by.
    #[test]
    fn the_sentence_says_what_the_map_does() {
        let mut rng = Rng::new(21);
        let mut seen: std::collections::BTreeMap<String, usize> = Default::default();
        let mut matrices: Vec<DMat2> = Vec::new();
        for _ in 0..400 {
            let m = rows(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64, rng.normal() as f64) * 1.3;
            matrices.push(m);
            // and the nearest map of each kind to it
            matrices.extend(KINDS2.iter().map(|k| k.nearest(m)));
        }
        matrices.extend([DMat2::ZERO, DMat2::IDENTITY, DMat2::IDENTITY * -1.0, DMat2::IDENTITY * 0.5, DMat2::IDENTITY * 3.0, DMat2::IDENTITY * -2.0]);
        for m in matrices {
            let f = Facts2::of(m);
            let told = describe(&f);
            // (an angle to a tenth of a degree and a factor to a hundredth: an error of
            // at most this much in a matrix of this size)
            let slack = 0.012 * size(m).max(1.0).powi(2) + 0.012;
            assert!(apart(told.map, m) < slack, "{m}: \"{}\" is the map {}, {} away", told.text, told.map, apart(told.map, m));
            assert!(crate::typeset::inspect(&told.text).error.is_none(), "{}", told.text);
            let opening: String = told.text.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
            *seen.entry(opening).or_default() += 1;
        }
        for opening in [
            "Sends every", "Drops every", "Squashes the", "Leaves every", "Enlarges everything", "Shrinks everything", "Turns the", "Mirrors the", "Slides every", "Scales by", "Stretches by",
        ] {
            assert!(seen.get(opening).is_some_and(|n| *n >= 2), "no sentence opens \"{opening}\": {seen:?}");
        }
    }

    #[test]
    fn well_known_maps_are_told_as_they_are() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let told = |m: DMat2| describe(&Facts2::of(m)).text;
        assert_eq!(told(rows(h, -h, h, h)), "Turns the plane by 45° anticlockwise about $0$, and changes nothing else.");
        assert_eq!(told(rows(0.0, 1.0, -1.0, 0.0)), "Turns the plane by 90° clockwise about $0$, and changes nothing else.");
        assert_eq!(told(rows(0.0, 1.0, 1.0, 0.0)), "Mirrors the plane in the line at 45°.");
        assert_eq!(told(rows(1.0, 1.0, 0.0, 1.0)), "Slides every line parallel to the line at 0° along itself, by $1.00$ times its distance from that line, which stays put.");
        assert_eq!(told(rows(0.8, 0.4, 0.4, 0.2)), "Drops every point at right angles onto the line at 26.6°, and leaves the points of that line where they are.");
        assert_eq!(told(rows(2.0, 0.0, 0.0, 0.5)), "Scales by $2.00$ along the line at 0° and by $0.50$ along the line at 90°, at right angles to it, and turns nothing.");
        assert_eq!(told(rows(2.0, 0.0, 0.0, 2.0)), "Enlarges everything $2.00$ times, away from $0$.");
        assert_eq!(told(rows(-1.0, 0.0, 0.0, -1.0)), "Turns the plane half round: every point goes to the one opposite it.");
        // every kind has a name and a meaning that parses
        for k in KINDS2 {
            assert!(!name(k).is_empty() && crate::typeset::inspect(means(k)).error.is_none(), "{k:?}");
        }
    }
}
