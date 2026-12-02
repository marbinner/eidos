//! What the scene says in words: the name of each kind of map of space and what the
//! name means, and one sentence that says what the map on the picture does, with
//! numbers, such that (but for a map that squashes space flat, which takes more
//! numbers than a sentence holds) the sentence alone would let a reader rebuild the map.

use super::*;

/// The kind's name, as it stands on a tag.
pub fn name(kind: Kind3) -> &'static str {
    match kind {
        Kind3::Lengths => "lengths",
        Kind3::Angles => "angles",
        Kind3::Volumes => "volumes",
        Kind3::Identity => "identity",
        Kind3::Scaling => "uniform scaling",
        Kind3::Rotation => "rotation",
        Kind3::Reflection => "reflection",
        Kind3::Shear => "shear",
        Kind3::Projection => "projection",
        Kind3::OrthProjection => "orthogonal projection",
        Kind3::Symmetric => "symmetric",
        Kind3::Skew => "skew-symmetric",
        Kind3::Diagonal => "diagonal",
        Kind3::Triangular => "triangular",
        Kind3::Involution => "its own inverse",
        Kind3::Singular => "singular",
    }
}

/// The equation that makes a matrix of the kind, and what it means for the picture.
pub fn means(kind: Kind3) -> &'static str {
    match kind {
        Kind3::Lengths => r"$A^\top A = I$ (an orthogonal matrix): every arrow keeps its length. A turn, or a turn and a mirror.",
        Kind3::Angles => r"$A^\top A = cI$ with $c > 0$: the angle between any two arrows is kept, so every solid keeps its shape. A map that keeps lengths, scaled.",
        Kind3::Volumes => r"$|\det A| = 1$: every solid keeps its volume.",
        Kind3::Identity => "$A = I$: every point stays where it is.",
        Kind3::Scaling => "$A = cI$: every arrow is multiplied by the same number $c$.",
        Kind3::Rotation => r"$A^\top A = I$ and $\det A = 1$: space is turned about a line through $0$.",
        Kind3::Reflection => r"$A = I - 2nn^\top$ for an arrow $n$ of length 1: space is mirrored in the plane through $0$ at right angles to $n$.",
        Kind3::Shear => r"$(A - I)^2 = 0$ and $A \ne I$: one plane through $0$ stays put, point for point, and every plane parallel to it slides along itself.",
        Kind3::Projection => "$A^2 = A$: every point is dropped onto a plane or onto a line, whose points stay put, so doing it again changes nothing. (Leaving every point alone, and sending every point to $0$, count too.)",
        Kind3::OrthProjection => r"$A^2 = A = A^\top$: every point is dropped at right angles onto a plane or a line.",
        Kind3::Symmetric => r"$A = A^\top$: a scaling along three lines at right angles, with no turning.",
        Kind3::Skew => r"$A = -A^\top$: every arrow lands at right angles to itself. $Ax$ is the cross product $a \times x$ with one fixed arrow $a$.",
        Kind3::Diagonal => "zeros off the diagonal: a scaling along the three axes.",
        Kind3::Triangular => "zeros below the diagonal, or above it: one axis stays on itself, and so does one of the planes through it.",
        Kind3::Involution => "$A^2 = I$ (an involution): doing it twice puts everything back.",
        Kind3::Singular => r"$\det A = 0$: space is squashed onto a plane, a line or a point, and the map cannot be undone.",
    }
}

/// An angle in degrees to one decimal, as written and as a number (in radians again).
fn degrees(a: f64) -> (String, f64) {
    let d = (a.to_degrees() * 10.0).round() / 10.0;
    let d = if d == 0.0 { 0.0 } else { d };
    let text = if d == d.round() { format!("{d:.0}°") } else { format!("{d:.1}°") };
    (text, d.to_radians())
}

/// A factor to two decimals, as a formula and as the number written.
fn factor(v: f64) -> (String, f64) {
    let r = (v * 100.0).round() / 100.0;
    let r = if r == 0.0 { 0.0 } else { r };
    (format!("${}$", num(r, 2)), r)
}

/// A direction, as an arrow of length 1 to two decimals: as written, and as the arrow
/// written (made of length 1 again).
fn arrow(d: DVec3) -> (String, DVec3) {
    let r = (d.normalize_or_zero() * 100.0).round() / 100.0;
    // (a nought with a minus sign is a nought)
    let r = DVec3::new(r.x + 0.0, r.y + 0.0, r.z + 0.0);
    (format!("${}$", tuple(&[r.x, r.y, r.z], 2)), r.normalize_or_zero())
}

/// The direction of a line through 0: the arrow along it whose first number that is
/// not 0 is positive (the same line, whichever way its arrow was pointing).
fn line(d: DVec3) -> (String, DVec3) {
    let r = (d.normalize_or_zero() * 100.0).round() / 100.0;
    let lead = [r.x, r.y, r.z].into_iter().find(|c| *c != 0.0).unwrap_or(1.0);
    arrow(if lead < 0.0 { -d } else { d })
}

/// A map that keeps lengths, in words and as the map the words give: a turn about a
/// line, with a mirror in the plane at right angles to that line if it turns space
/// inside out. `then` is put before it ("then turns space ...").
fn told_rigid(q: DMat3) -> (String, DMat3) {
    if q.determinant() > 0.0 {
        let (axis, angle) = maps3::axis_angle(q);
        let ((axis_text, axis), (angle_text, angle)) = (arrow(axis), degrees(angle));
        if (angle - std::f64::consts::PI).abs() < 1e-9 {
            (format!("turns space half round about the line along {axis_text}"), maps3::turn(axis, angle))
        } else if angle == 0.0 {
            // (a turn there is, or the map would have been called symmetric: too small to show)
            ("turns space by less than 0.05°".to_string(), DMat3::IDENTITY)
        } else {
            (format!("turns space by {angle_text} about the line along {axis_text} (anticlockwise, seen from that arrow's tip)"), maps3::turn(axis, angle))
        }
    } else {
        // −q is a turn about the same line by half a turn more; so q is a turn about
        // it and a mirror in the plane at right angles to it
        let (axis, more) = maps3::axis_angle(q * -1.0);
        let turned = more - std::f64::consts::PI;
        // (a turn the other way round is a turn about the opposite arrow)
        let (axis, turned) = if turned < 0.0 { (-axis, -turned) } else { (axis, turned) };
        let (angle_text, angle) = degrees(turned);
        if angle == 0.0 {
            let (n_text, n) = line(axis);
            (format!("mirrors space in the plane at right angles to {n_text}"), maps3::mirror(n))
        } else {
            let (axis_text, axis) = arrow(axis);
            (
                format!("turns space by {angle_text} about the line along {axis_text} (anticlockwise, seen from that arrow's tip) and mirrors it in the plane at right angles to that line"),
                maps3::turn(axis, angle) * maps3::mirror(axis),
            )
        }
    }
}

/// With a capital letter.
fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|first| first.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// What a sentence says, and the map a reader would rebuild from its numbers alone
/// (none where the sentence does not say enough to: a map that squashes space flat
/// onto a plane without being a projection).
pub struct Told {
    pub text: String,
    /// The same in brief, for a sentence that runs to three lines: with its factors
    /// and its angle, and without the directions (which the picture shows, and the
    /// whole sentence, in the panel, gives).
    pub brief: Option<String>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub map: Option<DMat3>,
    /// For a map that squashes space onto a plane: the arrow at right angles to that
    /// plane, and the direction that lands on 0, as the sentence gives them.
    #[cfg_attr(not(test), allow(dead_code))]
    pub flat: Option<(DVec3, DVec3)>,
}

fn whole(text: String, map: DMat3) -> Told {
    Told { text, brief: None, map: Some(map), flat: None }
}

/// What a map that keeps lengths does (as [`told_rigid`] words it), without the line
/// or the plane it does it about: "turns space by 30° about a line".
fn briefly(rigid: &str) -> String {
    let mut text = rigid.replace(" (anticlockwise, seen from that arrow's tip)", "");
    for (long, short) in [(" about the line along $", " about a line"), (" in the plane at right angles to $", " in a plane")] {
        // (from the words up to the end of the formula that follows them)
        while let Some(at) = text.find(long) {
            let rest = at + long.len();
            let Some(end) = text[rest..].find('$') else { break };
            text.replace_range(at..rest + end + 1, short);
        }
    }
    text
}

impl Told {
    /// The sentence for the line over the picture: the brief one, where there is one.
    pub fn line(&self) -> &str {
        self.brief.as_deref().unwrap_or(&self.text)
    }
}

/// One sentence on what the map does to space.
pub fn describe(f: &Facts3) -> Told {
    let m = f.m;
    let id = DMat3::IDENTITY;
    let (u, v) = (f.u, f.v);
    match f.rank {
        0 => return whole("Sends every point to $0$.".to_string(), DMat3::ZERO),
        1 => {
            // A x = σ₁ u₁ (v₁·x)
            let ((onto_text, onto), (across_text, across)) = (line(u.col(0)), line(v.col(0)));
            if f.is(Kind3::OrthProjection) {
                return whole(format!("Drops every point at right angles onto the line along {onto_text}, and leaves the points of that line where they are."), maps3::outer(onto, onto));
            }
            if f.is(Kind3::Projection) {
                return whole(
                    format!("Drops every point onto the line along {onto_text}, moving it within a plane at right angles to {across_text}, and leaves the points of that line where they are."),
                    maps3::outer(onto, across) * (1.0 / onto.dot(across)),
                );
            }
            let (by_text, by) = factor(f.sigma[0]);
            // (which way round space lands on the line, the sentence leaves unsaid)
            let side = if (m * across).dot(onto) >= 0.0 { 1.0 } else { -1.0 };
            return whole(
                format!("Squashes space onto the line along {onto_text}: all the points of any plane at right angles to {across_text} land on one point, and distances across those planes are scaled by {by_text}."),
                maps3::outer(onto, across) * (by * side),
            );
        }
        2 => {
            // onto the plane at right angles to u₃; what lies along v₃ lands on 0
            let ((n_text, n), (k_text, k)) = (line(u.col(2)), line(v.col(2)));
            if f.is(Kind3::OrthProjection) {
                return whole(format!("Drops every point at right angles onto the plane at right angles to {n_text}, and leaves the points of that plane where they are."), id - maps3::outer(n, n));
            }
            if f.is(Kind3::Projection) {
                return whole(
                    format!("Drops every point onto the plane at right angles to {n_text}, moving it along the direction {k_text}, and leaves the points of that plane where they are."),
                    id - maps3::outer(k, n) * (1.0 / n.dot(k)),
                );
            }
            return Told { text: format!("Squashes space flat onto the plane at right angles to {n_text}: all the points of any line along {k_text} land on one point."), brief: None, map: None, flat: Some((n, k)) };
        }
        _ => {}
    }
    if f.is(Kind3::Identity) {
        return whole("Leaves every point where it is.".to_string(), id);
    }
    if f.is(Kind3::Scaling) {
        let (c_text, c) = factor(f.trace / 3.0);
        let text = if c > 1.0 {
            format!("Enlarges everything {c_text} times, away from $0$.")
        } else if c > 0.0 {
            format!("Shrinks everything to {c_text} of its size, towards $0$.")
        } else if c == -1.0 {
            "Sends every point to the one opposite it, through $0$: space is turned inside out.".to_string()
        } else {
            format!("Sends every point to the one opposite it, through $0$, and scales by {}.", factor(-f.trace / 3.0).0)
        };
        return whole(text, id * c);
    }
    let (q, _) = f.polar();
    if f.is(Kind3::Lengths) {
        let (text, map) = told_rigid(q);
        let more = if f.is(Kind3::Rotation) { ", and changes nothing else" } else { "" };
        return whole(format!("{}{more}.", capital(&text)), map);
    }
    if f.is(Kind3::Angles) {
        let (text, map) = told_rigid(q);
        let (k_text, k) = factor((f.sigma[0] + f.sigma[1] + f.sigma[2]) / 3.0);
        return whole(format!("{}, and scales it by {k_text}: every solid keeps its shape.", capital(&text)), map * k);
    }
    if f.is(Kind3::Shear) {
        // A = I + a bᵀ with b·a = 0: the plane at right angles to b stays put, and a
        // point at distance d from it slides by |a||b| d along a
        let (uu, s, vv) = maps3::svd(m - id);
        let ((n_text, n), (d_text, d)) = (line(vv.col(0)), line(uu.col(0)));
        let (s_text, by) = factor(s[0]);
        let side = if ((m - id) * n).dot(d) >= 0.0 { 1.0 } else { -1.0 };
        return whole(
            format!("Slides every plane parallel to the plane at right angles to {n_text} along the direction {d_text}, by {s_text} times its distance from that plane, which stays put."),
            id + maps3::outer(d, n) * (by * side),
        );
    }
    if f.is(Kind3::Symmetric) {
        let (l, e) = maps3::eig_sym(m);
        let parts: Vec<(String, f64, String, DVec3)> = (0..3)
            .map(|k| {
                let ((l_text, l), (e_text, e)) = (factor(l[k]), line(e[k]));
                (l_text, l, e_text, e)
            })
            .collect();
        let back = if parts.iter().any(|p| p.1 < 0.0) { " (a negative factor turns the arrows on its line round)" } else { "" };
        let map = parts.iter().fold(DMat3::ZERO, |sum, p| sum + maps3::outer(p.3, p.3) * p.1);
        let brief = format!("Scales by {}, {} and {} along three directions at right angles{back}, and turns nothing.", parts[0].0, parts[1].0, parts[2].0);
        return Told {
            brief: Some(brief),
            ..whole(
                format!("Scales by {} along {}, by {} along {} and by {} along {}, three directions at right angles{back}, and turns nothing.", parts[0].0, parts[0].2, parts[1].0, parts[1].2, parts[2].0, parts[2].2),
                map,
            )
        };
    }
    // any other map: a stretch along three directions at right angles, then a map that keeps lengths
    let parts: Vec<(String, f64, String, DVec3)> = (0..3)
        .map(|k| {
            let ((s_text, s), (e_text, e)) = (factor(f.sigma[k]), line(v.col(k)));
            (s_text, s, e_text, e)
        })
        .collect();
    let stretch = parts.iter().fold(DMat3::ZERO, |sum, p| sum + maps3::outer(p.3, p.3) * p.1);
    let (text, rigid) = told_rigid(q);
    let brief = format!("Stretches by {}, {} and {} along three directions at right angles; then {}.", parts[0].0, parts[1].0, parts[2].0, briefly(&text));
    Told {
        brief: Some(brief),
        ..whole(
            format!("Stretches by {} along {}, by {} along {} and by {} along {}, three directions at right angles; then {text}.", parts[0].0, parts[0].2, parts[1].0, parts[1].2, parts[2].0, parts[2].2),
            rigid * stretch,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::{apart, rows, size, KINDS3};

    /// Whatever the matrix, the sentence's own numbers rebuild it, to the rounding of
    /// the numbers (or, for a map that squashes space flat, the two things the sentence
    /// says are so); and every kind of sentence is come by.
    #[test]
    fn the_sentence_says_what_the_map_does() {
        let mut rng = Rng::new(61);
        let mut seen: std::collections::BTreeMap<String, usize> = Default::default();
        let mut matrices: Vec<DMat3> = Vec::new();
        for _ in 0..80 {
            let m = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            matrices.push(m);
            matrices.extend(KINDS3.iter().map(|k| k.nearest(m)));
            // (and a map onto a line, and a projection onto one)
            matrices.push(Kind3::Singular.nearest(Kind3::Singular.nearest(m) - maps3::outer(DVec3::X, DVec3::X) * 0.0));
            let (u, s, v) = maps3::svd(m);
            matrices.push(maps3::outer(u.col(0), v.col(0)) * s[0]);
            matrices.push(maps3::outer(u.col(0), v.col(0)) * (1.0 / u.col(0).dot(v.col(0))));
            matrices.push(maps3::outer(u.col(0), u.col(0)));
            matrices.push(maps3::mirror(u.col(0)));
            matrices.push(maps3::mirror(u.col(0)) * 1.7);
        }
        let d = |a: f64, b: f64, c: f64| DMat3::from_diagonal(DVec3::new(a, b, c));
        matrices.extend([DMat3::ZERO, DMat3::IDENTITY, d(-1.0, -1.0, -1.0), d(0.5, 0.5, 0.5), d(3.0, 3.0, 3.0), d(-2.0, -2.0, -2.0), d(-1.0, -1.0, 1.0)]);
        let mut briefs = 0;
        for m in matrices {
            let f = Facts3::of(m);
            let told = describe(&f);
            // the brief sentence, where there is one: shorter, with no direction in it,
            // and no number in it that the whole one has not
            match &told.brief {
                Some(brief) => {
                    assert!(brief.len() < told.text.len() && !brief.contains("$(") && told.line() == brief, "{brief}");
                    for formula in brief.split('$').skip(1).step_by(2) {
                        assert!(told.text.contains(&format!("${formula}$")), "{brief} / {}", told.text);
                    }
                    assert!(crate::typeset::inspect(brief).error.is_none() && crate::headless::mathlint::lint("linmap3", brief).is_empty(), "{brief}");
                    briefs += 1;
                }
                None => assert_eq!(told.line(), told.text),
            }
            // (arrows to a hundredth, an angle to a tenth of a degree, a factor to a hundredth)
            let slack = 0.04 * size(m).max(1.0).powi(2) + 0.04;
            if let Some(map) = told.map {
                assert!(apart(map, m) < slack, "{m}: \"{}\" is the map {map}, {} away", told.text, apart(map, m));
            }
            if let Some((n, k)) = told.flat {
                // everything lands at right angles to n, and what lies along k lands on 0
                assert!((m.transpose() * n).length() < slack && (m * k).length() < slack, "{m}: \"{}\"", told.text);
            }
            assert!(told.map.is_some() || told.flat.is_some());
            assert!(crate::typeset::inspect(&told.text).error.is_none(), "{}", told.text);
            let opening: String = told.text.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
            *seen.entry(opening).or_default() += 1;
        }
        assert!(briefs > 80, "{briefs}");
        // (and what a map that keeps lengths does, in brief)
        assert_eq!(briefly("turns space by 30° about the line along $(0.6, 0, 0.8)$ (anticlockwise, seen from that arrow's tip)"), "turns space by 30° about a line");
        assert_eq!(briefly("mirrors space in the plane at right angles to $(0, 0, 1)$"), "mirrors space in a plane");
        assert_eq!(
            briefly("turns space by 30° about the line along $(0.6, 0, 0.8)$ (anticlockwise, seen from that arrow's tip) and mirrors it in the plane at right angles to that line"),
            "turns space by 30° about a line and mirrors it in the plane at right angles to that line"
        );
        assert_eq!(briefly("turns space by less than 0.05°"), "turns space by less than 0.05°");
        for opening in [
            "Sends every", "Drops every", "Squashes space", "Leaves every", "Enlarges everything", "Shrinks everything", "Turns space", "Mirrors space", "Slides every", "Scales by", "Stretches by",
        ] {
            assert!(seen.get(opening).is_some_and(|n| *n >= 2), "no sentence opens \"{opening}\": {seen:?}");
        }
    }

    #[test]
    fn well_known_maps_are_told_as_they_are() {
        let told = |m: DMat3| describe(&Facts3::of(m)).text;
        let d = |a: f64, b: f64, c: f64| DMat3::from_diagonal(DVec3::new(a, b, c));
        assert_eq!(told(maps3::turn(DVec3::Z, std::f64::consts::FRAC_PI_2)), "Turns space by 90° about the line along $(0.00, 0.00, 1.00)$ (anticlockwise, seen from that arrow's tip), and changes nothing else.");
        assert_eq!(told(d(1.0, 1.0, -1.0)), "Mirrors space in the plane at right angles to $(0.00, 0.00, 1.00)$.");
        assert_eq!(told(d(-1.0, -1.0, 1.0)), "Turns space half round about the line along $(0.00, 0.00, 1.00)$, and changes nothing else.");
        assert_eq!(told(d(1.0, 1.0, 0.0)), "Drops every point at right angles onto the plane at right angles to $(0.00, 0.00, 1.00)$, and leaves the points of that plane where they are.");
        assert_eq!(told(d(1.0, 0.0, 0.0)), "Drops every point at right angles onto the line along $(1.00, 0.00, 0.00)$, and leaves the points of that line where they are.");
        assert_eq!(
            told(rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
            "Slides every plane parallel to the plane at right angles to $(0.00, 1.00, 0.00)$ along the direction $(1.00, 0.00, 0.00)$, by $1.00$ times its distance from that plane, which stays put."
        );
        assert_eq!(told(d(2.0, 2.0, 2.0)), "Enlarges everything $2.00$ times, away from $0$.");
        assert_eq!(told(d(2.0, 1.0, 0.5)), "Scales by $2.00$ along $(1.00, 0.00, 0.00)$, by $1.00$ along $(0.00, 1.00, 0.00)$ and by $0.50$ along $(0.00, 0.00, 1.00)$, three directions at right angles, and turns nothing.");
        // a turn about the upright line with a mirror in the floor
        let both = maps3::turn(DVec3::Z, 0.5) * d(1.0, 1.0, -1.0);
        assert_eq!(told(both), "Turns space by 28.6° about the line along $(0.00, 0.00, 1.00)$ (anticlockwise, seen from that arrow's tip) and mirrors it in the plane at right angles to that line.");
        for k in KINDS3 {
            assert!(!name(k).is_empty() && crate::typeset::inspect(means(k)).error.is_none(), "{k:?}");
        }
    }
}
