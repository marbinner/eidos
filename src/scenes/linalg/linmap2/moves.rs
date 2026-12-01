//! Moving the whole map by one simple move: a turn, a mirror, a scaling, a stretch
//! along a line, a shear along a line.
//!
//! Dragging a column's tip changes one column. A move changes the map as a whole: it
//! is a simple map M of its own, made after the map (on everything the map lands: the
//! new map is M A) or before it (on the inputs: A M). Each kind of move has one knob
//! on the picture to make it with, and the kinds that go by a line (a mirror, a
//! stretch, a shear) a second knob at the end of that line to aim it.

use super::*;

/// The colour of the knobs and lines a move is made with.
const MOVE: Color = Color::hex(0xC8F03C);

/// A kind of simple map to move the whole map by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Turn,
    Mirror,
    Scale,
    Stretch,
    Shear,
}

pub const KINDS: [Kind; 5] = [Kind::Turn, Kind::Mirror, Kind::Scale, Kind::Stretch, Kind::Shear];

impl Kind {
    /// What it says on its button, and what the button's knobs do.
    pub fn control(self) -> bench::Control {
        match self {
            Kind::Turn => ("a turn", "Drag the knob round the ring: the whole map turns with it. With snapping on, the turn stops at every 15°."),
            Kind::Mirror => ("a mirror", "Aim the dashed line with the knob at its end, then press \"mirror\" beside it: the map is mirrored in that line. The faint arrows show where the columns would land."),
            Kind::Scale => ("a scaling", "Pull the knob outwards or inwards: everything is scaled by the same factor."),
            Kind::Stretch => ("a stretch", "Aim the dashed line with the knob at its end, then pull the knob on the line: the map is stretched along that line and left alone across it."),
            Kind::Shear => ("a shear", "Aim the dashed line with the knob at its end, then slide the other knob: the map is sheared along that line, and areas stay as they are."),
        }
    }

    /// The amount of it that is no move at all.
    fn rest(self) -> f64 {
        match self {
            Kind::Turn | Kind::Mirror | Kind::Shear => 0.0,
            Kind::Scale | Kind::Stretch => 1.0,
        }
    }
}

/// The two sides a move can be made on.
pub const SIDES: [bench::Control; 2] = [
    ("after the map", "The move is made on everything the map lands: the new map is the move times the old one, $MA$."),
    ("before the map", "The move is made on the inputs, before the map gets them: the new map is the old one times the move, $AM$. The same move on the other side gives another map, as a rule: the order matters."),
];

/// The simple map itself: a turn by `amount` (radians, anticlockwise); the mirror in
/// the line at the angle `aim`; a scaling by the factor `amount`; a stretch by the
/// factor `amount` along the line at `aim`; a shear along that line, by `amount` for
/// each unit of distance from it.
pub fn simple(kind: Kind, aim: f64, amount: f64) -> DMat2 {
    let d = maps::unit(aim);
    let n = maps::J * d;
    let outer = |a: DVec2, b: DVec2| DMat2::from_cols(a * b.x, a * b.y);
    match kind {
        Kind::Turn => maps::turn(amount),
        Kind::Mirror => maps::mirror(aim),
        Kind::Scale => DMat2::IDENTITY * amount,
        Kind::Stretch => DMat2::IDENTITY + outer(d, d) * (amount - 1.0),
        Kind::Shear => DMat2::IDENTITY + outer(d, n) * amount,
    }
}

/// A move in full: its kind, the line it goes by, how much of it, and the side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct By {
    pub kind: Kind,
    pub aim: f32,
    pub amount: f32,
    pub after: bool,
}

/// The map `from`, `share` of the way (0 to 1) through the move: at 1 it is the move
/// times `from` (or `from` times the move, for one made before the map). On the way a
/// turn turns, a scaling and a stretch grow, a shear slides; a mirror cannot be come
/// to by turning, and squashes the plane flat on its way over.
pub fn moved(by: By, from: Mat2, share: f32) -> Mat2 {
    let s = share as f64;
    let id = DMat2::IDENTITY;
    let part = match by.kind {
        Kind::Mirror => id + (maps::mirror(by.aim as f64) - id) * s,
        kind => simple(kind, by.aim as f64, kind.rest() + (by.amount as f64 - kind.rest()) * s),
    };
    let from = from.as_dmat2();
    (if by.after { part * from } else { from * part }).as_mat2()
}

/// What the visitor has asked of the map through a move.
pub enum Asked {
    /// A knob is being dragged: the map is this one now.
    Set(Mat2),
    /// A button was pressed: the map goes by this move, to be watched.
    Go(By),
}

/// A move being dragged: the map it started from, and how far it has gone.
#[derive(Clone, Copy, Debug)]
struct Start {
    from: Mat2,
    amount: f32,
}

pub struct State {
    /// The whole map is what is dragged (not a column's tip).
    pub on: bool,
    pub kind: Kind,
    /// The move is made after the map, not before it.
    pub after: bool,
    /// The angle of the line a mirror, a stretch or a shear goes by.
    pub aim: f32,
    /// Where the knob of a turn stands on its ring.
    knob: f32,
    drag: Option<Start>,
}

impl Default for State {
    fn default() -> Self {
        State { on: false, kind: Kind::Turn, after: true, aim: PI / 6.0, knob: PI / 6.0, drag: None }
    }
}

/// A turn stops at every so many degrees, if within a little of it.
const NOTCH: f32 = 15.0;

fn notched(angle: f32, snap: bool) -> f32 {
    let near = (angle.to_degrees() / NOTCH).round() * NOTCH;
    if snap && (angle.to_degrees() - near).abs() < 2.0 {
        near.to_radians()
    } else {
        angle
    }
}

/// The buttons for moves of exact amounts. Says which was pressed.
pub fn steps(state: &State, ui: &mut egui::Ui) -> Option<By> {
    let by = |amount: f32, aim: f32| By { kind: state.kind, aim, amount, after: state.after };
    let quarter = std::f32::consts::FRAC_PI_2;
    match state.kind {
        Kind::Turn => ui::buttons(ui, &["90° clockwise", "15°", "15° anticlockwise", "90°"]).map(|k| by([-quarter, -quarter / 6.0, quarter / 6.0, quarter][k], 0.0)),
        Kind::Mirror => ui::buttons(ui, &["in the $x$ axis", "in the $y$ axis", "in the diagonal", "in the line shown"]).map(|k| by(0.0, [0.0, quarter, quarter / 2.0, state.aim][k])),
        Kind::Scale => ui::buttons(ui, &["half", "double", "opposite"]).map(|k| by([0.5, 2.0, -1.0][k], 0.0)),
        Kind::Stretch => ui::buttons(ui, &["half along the line", "double", "flat"]).map(|k| by([0.5, 2.0, 0.0][k], state.aim)),
        Kind::Shear => ui::buttons(ui, &["by half, one way", "by half, the other"]).map(|k| by([0.5, -0.5][k], state.aim)),
    }
}

/// The knobs of the move on the picture. Says what was asked of the map `m`.
pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx, m: Mat2, snap: bool) -> Option<Asked> {
    if !f.ptr.down {
        state.drag = None;
    }
    let plane = if state.after { Plane::Out } else { Plane::In };
    let pane = cx.pane(plane);
    // (how far out the knobs stand: a third of the plane in sight, the same whatever the zoom)
    let reach = ((pane.max - pane.min).min_element() * 0.32).max(0.5).min(50.0);
    let live = cx.settled;
    let by = |state: &State, amount: f32| By { kind: state.kind, aim: state.aim, amount, after: state.after };
    let from = state.drag.map_or(m, |s| s.from);
    let mut asked = None;

    // the line a mirror, a stretch or a shear goes by, and the knob at its end that aims it
    if matches!(state.kind, Kind::Mirror | Kind::Stretch | Kind::Shear) {
        let mut p = Vec2::from_angle(state.aim) * reach;
        if live && pane.drag(f, 61, &mut p, MOVE) && p.length() > 1e-4 {
            state.aim = notched(p.y.atan2(p.x), snap).rem_euclid(PI);
        }
        let d = Vec2::from_angle(state.aim);
        pane.through(f, Vec2::ZERO, d, 1.5, MOVE.a(0.85), true);
        let says = match state.kind {
            Kind::Mirror => "the mirror",
            Kind::Stretch => "stretched along this line",
            _ => "sheared along this line",
        };
        cx.name(plane, "aim", d * reach, says, 12.5, MOVE, d);
    }
    let d = Vec2::from_angle(state.aim);
    match state.kind {
        Kind::Turn => {
            let ring: Vec<Vec2> = (0..96).map(|i| Vec2::from_angle(i as f32 / 96.0 * TAU) * reach).collect();
            pane.path(f, &ring, 1.2, MOVE.a(0.45), true);
            let mut p = Vec2::from_angle(state.knob) * reach;
            if live && pane.drag(f, 60, &mut p, MOVE) && p.length() > 1e-4 {
                // (round the ring the short way from where the knob was: so a turn can
                // go on past half way, and round again)
                let step = (p.y.atan2(p.x) - state.knob + PI).rem_euclid(TAU) - PI;
                let total = state.drag.map_or(0.0, |s| s.amount) + step;
                (state.drag, state.knob) = (Some(Start { from, amount: total }), state.knob + step);
                let turned = notched(total, snap);
                asked = Some(Asked::Set(moved(by(state, turned), from, 1.0)));
                cx.name(plane, "moved", p, format!("turned by {:.0}°", turned.to_degrees()), 13.0, MOVE, p);
            } else {
                pane.line(f, Vec2::ZERO, p, 1.0, MOVE.a(0.35));
                cx.name(plane, "moved", p, "drag round to turn the map", 12.5, MOVE.a(0.9), p);
            }
        }
        Kind::Mirror => {
            // where the columns would land, faintly
            let ghost = moved(by(state, 0.0), m, 1.0);
            let out = cx.lay.out;
            out.arrow(f, Vec2::ZERO, ghost.x_axis, 1.3, FIRST.a(0.45));
            out.arrow(f, Vec2::ZERO, ghost.y_axis, 1.3, SECOND.a(0.45));
            // the button, beside the knob that aims the line
            if let (true, Some(at)) = (live, on_screen(f, pane.at(d * reach))) {
                let min = at + Vec2::new(14.0, 12.0);
                let width = f.text_size("mirror", 12.0).x + 16.0;
                if bench::chip(f, (min, min + Vec2::new(width, 22.0)), "mirror", 12.0, false, true) {
                    asked = Some(Asked::Go(by(state, 0.0)));
                }
            }
        }
        Kind::Scale | Kind::Stretch | Kind::Shear => {
            // one knob to pull: along the diagonal for a scaling, along the line for a
            // stretch, and for a shear along a line parallel to it, one step off it
            let across = Vec2::new(-d.y, d.x);
            let (along, rest) = match state.kind {
                Kind::Scale => (Vec2::from_angle(PI / 4.0), Vec2::from_angle(PI / 4.0) * (reach * 0.55)),
                Kind::Stretch => (d, d * (reach * 0.55)),
                _ => (d, across * (reach * 0.55)),
            };
            if state.kind == Kind::Scale {
                pane.line(f, Vec2::ZERO, along * reach, 1.0, MOVE.a(0.4));
            } else if state.kind == Kind::Shear {
                pane.line(f, rest - along * reach, rest + along * reach, 1.0, MOVE.a(0.4));
            }
            let mut p = rest;
            if live && pane.drag(f, 62, &mut p, MOVE) {
                let amount = match state.kind {
                    Kind::Shear => (p - rest).dot(along) / (reach * 0.55),
                    _ => p.dot(along) / (reach * 0.55),
                };
                let amount = amount.max(-20.0).min(20.0);
                state.drag = Some(Start { from, amount });
                asked = Some(Asked::Set(moved(by(state, amount), from, 1.0)));
                let says = match state.kind {
                    Kind::Scale => format!("scaled by ${}$", num(amount as f64, 2)),
                    Kind::Stretch => format!("stretched by ${}$", num(amount as f64, 2)),
                    _ => format!("sheared by ${}$", num(amount as f64, 2)),
                };
                cx.name(plane, "moved", p, says, 13.0, MOVE, p);
            } else {
                let says = match state.kind {
                    Kind::Scale => "pull to scale the map",
                    Kind::Stretch => "pull to stretch the map",
                    _ => "slide to shear the map",
                };
                cx.name(plane, "moved", rest, says, 12.5, MOVE.a(0.9), rest);
            }
        }
    }
    asked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::apart;

    fn random(rng: &mut Rng) -> Mat2 {
        Mat2::from_cols(Vec2::new(rng.normal(), rng.normal()), Vec2::new(rng.normal(), rng.normal())) * 1.2
    }

    /// Each simple map is what its button says: a turn turns and nothing else, a
    /// mirror keeps its line and reverses what is across it, a scaling scales
    /// everything alike, a stretch scales along its line only, and a shear slides
    /// along its line, by the distance from it, keeping areas.
    #[test]
    fn each_simple_map_is_what_it_is_called() {
        let mut rng = Rng::new(95);
        for _ in 0..200 {
            let (aim, amount) = (rng.f32() as f64 * 3.0, rng.normal() as f64 * 1.3);
            let (d, n) = (maps::unit(aim), maps::J * maps::unit(aim));
            let turn = simple(Kind::Turn, aim, amount);
            assert!(Kind2::Rotation.off(turn) < 1e-9 && ((turn * d).perp_dot(d).atan2((turn * d).dot(d)) + amount).sin().abs() < 1e-9);
            let mirror = simple(Kind::Mirror, aim, amount);
            assert!(Kind2::Reflection.off(mirror) < 1e-9 && (mirror * d - d).length() < 1e-9 && (mirror * n + n).length() < 1e-9);
            let scale = simple(Kind::Scale, aim, amount);
            assert!((scale * d - d * amount).length() < 1e-9 && (scale * n - n * amount).length() < 1e-9);
            let stretch = simple(Kind::Stretch, aim, amount);
            assert!((stretch * d - d * amount).length() < 1e-9 && (stretch * n - n).length() < 1e-9);
            let shear = simple(Kind::Shear, aim, amount);
            assert!((shear * d - d).length() < 1e-9 && (shear * n - (n + d * amount)).length() < 1e-9 && (shear.determinant() - 1.0).abs() < 1e-9);
            // and each, at the amount that is no move, is no move
            for kind in [Kind::Turn, Kind::Scale, Kind::Stretch, Kind::Shear] {
                assert!(apart(simple(kind, aim, kind.rest()), DMat2::IDENTITY) < 1e-12);
            }
        }
    }

    /// A move made after the map is the move times the map, and before it the map
    /// times the move; it starts from the map as it was, and what it keeps is kept:
    /// a turn and a mirror the stretches, a shear the area, and a mirror turns the
    /// plane over.
    #[test]
    fn a_move_goes_on_the_side_it_is_made_on_and_keeps_what_it_should() {
        let mut rng = Rng::new(96);
        let mut differ = 0;
        for _ in 0..200 {
            let a = random(&mut rng);
            let (aim, amount) = (rng.f32() * 3.0, 0.3 + rng.f32() * 1.5);
            let facts = Facts2::of(a.as_dmat2());
            for kind in KINDS {
                let m = simple(kind, aim as f64, amount as f64);
                let (after, before) = (By { kind, aim, amount, after: true }, By { kind, aim, amount, after: false });
                let (ma, am) = (moved(after, a, 1.0), moved(before, a, 1.0));
                assert!(apart(ma.as_dmat2(), m * a.as_dmat2()) < 1e-5 && apart(am.as_dmat2(), a.as_dmat2() * m) < 1e-5, "{kind:?}");
                assert!(moved(after, a, 0.0) == a && moved(before, a, 0.0) == a);
                differ += (apart(ma.as_dmat2(), am.as_dmat2()) > 1e-3) as usize;
                for moved_map in [ma, am] {
                    let now = Facts2::of(moved_map.as_dmat2());
                    match kind {
                        Kind::Turn | Kind::Mirror => assert!((now.sigma[0] - facts.sigma[0]).abs() < 1e-4 && (now.sigma[1] - facts.sigma[1]).abs() < 1e-4),
                        Kind::Shear => assert!((now.det - facts.det).abs() < 1e-4 * (1.0 + facts.det.abs())),
                        Kind::Scale => assert!((now.det - facts.det * (amount * amount) as f64).abs() < 1e-3 * (1.0 + facts.det.abs())),
                        Kind::Stretch => assert!((now.det - facts.det * amount as f64).abs() < 1e-3 * (1.0 + facts.det.abs())),
                    }
                    if kind == Kind::Mirror {
                        assert!(now.det * facts.det <= 0.0);
                    }
                }
                // no jump on the way there
                for i in 0..50 {
                    let (p, q) = (moved(after, a, i as f32 / 50.0), moved(after, a, (i + 1) as f32 / 50.0));
                    assert!(apart(p.as_dmat2(), q.as_dmat2()) < 0.2 * (1.0 + maps::size(a.as_dmat2())), "{kind:?} at {i}");
                }
            }
        }
        // (the order matters: the two sides give different maps nearly every time)
        assert!(differ > 700, "{differ}");
        // a turn stops at the notches only when snapping is on
        assert_eq!(notched(0.53, true), 30f32.to_radians());
        assert_eq!(notched(0.53, false), 0.53);
        assert_eq!(notched(0.40, true), 0.40);
    }
}
