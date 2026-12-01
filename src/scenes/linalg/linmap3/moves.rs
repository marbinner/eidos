//! Moving the whole map of space by one simple move: a turn about a line, a mirror in
//! a plane, a scaling, a stretch along a line.
//!
//! Dragging a column's tip changes one column. A move changes the map as a whole: it
//! is a simple map M of its own, made after the map (on everything the map lands: the
//! new map is M A) or before it (on the inputs: A M). A turn, a mirror and a stretch
//! go by a direction, aimed with a knob at the end of a dashed line through 0: the
//! axis of the turn, the direction at right angles to the mirror, the line of the
//! stretch. A second knob makes the move.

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
}

pub const KINDS: [Kind; 4] = [Kind::Turn, Kind::Mirror, Kind::Scale, Kind::Stretch];

impl Kind {
    /// What it says on its button, and what the button's knobs do.
    pub fn control(self) -> bench::Control {
        match self {
            Kind::Turn => (
                "a turn",
                "Aim the dashed line, the axis, with the knob at its end; then drag the knob on the ring round it: the whole map turns about the axis. With snapping on, the turn stops at every 15°. (A ring seen edge-on is hard to drag round: turn the view.)",
            ),
            Kind::Mirror => (
                "a mirror",
                "Aim the dashed line with the knob at its end: the mirror is the sheet at right angles to it. Then press \"mirror\" beside the knob: the map is mirrored in that plane. The faint arrows show where the columns would land.",
            ),
            Kind::Scale => ("a scaling", "Pull the knob outwards or inwards: everything is scaled by the same factor."),
            Kind::Stretch => ("a stretch", "Aim the dashed line with the knob at its end, then pull the knob on the line: the map is stretched along that line and left alone across it."),
        }
    }

    /// The amount of it that is no move at all.
    fn rest(self) -> f64 {
        match self {
            Kind::Turn | Kind::Mirror => 0.0,
            Kind::Scale | Kind::Stretch => 1.0,
        }
    }

    fn aimed(self) -> bool {
        self != Kind::Scale
    }
}

/// The two sides a move can be made on.
pub const SIDES: [bench::Control; 2] = [
    ("after the map", "The move is made on everything the map lands: the new map is the move times the old one, $MA$."),
    ("before the map", "The move is made on the inputs, before the map gets them: the new map is the old one times the move, $AM$. The same move on the other side gives another map, as a rule: the order matters."),
];

/// The simple map itself: a turn by `amount` (radians, anticlockwise seen from the
/// tip of `aim`) about the line along `aim`; the mirror in the plane at right angles
/// to `aim`; a scaling by the factor `amount`; a stretch by the factor `amount` along
/// the line along `aim`. (`aim` is an arrow of length 1.)
pub fn simple(kind: Kind, aim: DVec3, amount: f64) -> DMat3 {
    match kind {
        Kind::Turn => maps3::turn(aim, amount),
        Kind::Mirror => maps3::mirror(aim),
        Kind::Scale => DMat3::IDENTITY * amount,
        Kind::Stretch => DMat3::IDENTITY + maps3::outer(aim, aim) * (amount - 1.0),
    }
}

/// A move in full: its kind, the direction it goes by, how much of it, and the side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct By {
    pub kind: Kind,
    pub aim: Vec3,
    pub amount: f32,
    pub after: bool,
}

/// The map `from`, `share` of the way (0 to 1) through the move: at 1 it is the move
/// times `from` (or `from` times the move, for one made before the map). On the way a
/// turn turns, a scaling and a stretch grow; a mirror cannot be come to by turning,
/// and squashes space flat on its way through.
pub fn moved(by: By, from: Mat3, share: f32) -> Mat3 {
    let s = share as f64;
    let id = DMat3::IDENTITY;
    let aim = by.aim.as_dvec3().normalize_or(DVec3::Z);
    let part = match by.kind {
        Kind::Mirror => id + (maps3::mirror(aim) - id) * s,
        kind => simple(kind, aim, kind.rest() + (by.amount as f64 - kind.rest()) * s),
    };
    let from = from.as_dmat3();
    (if by.after { part * from } else { from * part }).as_mat3()
}

/// What the visitor has asked of the map through a move.
pub enum Asked {
    /// A knob is being dragged: the map is this one now.
    Set(Mat3),
    /// A button was pressed: the map goes by this move, to be watched.
    Go(By),
}

/// A move being dragged: the map it started from, and how far it has gone.
#[derive(Clone, Copy, Debug)]
struct Start {
    from: Mat3,
    amount: f32,
}

pub struct State {
    /// The whole map is what is dragged (not a column's tip).
    pub on: bool,
    pub kind: Kind,
    /// The move is made after the map, not before it.
    pub after: bool,
    /// The direction a turn, a mirror or a stretch goes by: an arrow of length 1.
    pub aim: Vec3,
    /// Where the knob of a turn stands on its ring.
    knob: f32,
    drag: Option<Start>,
}

impl Default for State {
    fn default() -> Self {
        State { on: false, kind: Kind::Turn, after: true, aim: Vec3::Z, knob: 0.6, drag: None }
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

/// Two unit arrows at right angles to `aim` and to each other: the ring of a turn is
/// drawn in their plane, and the knob's place on it measured from the first towards
/// the second, which is anticlockwise as seen from the tip of `aim` (the way a turn
/// about `aim` by a positive angle goes).
fn across(aim: Vec3) -> [Vec3; 2] {
    let any = aim.any_orthonormal_vector();
    let first = maps3::plane_frame(any.as_dvec3(), aim.cross(any).as_dvec3())[0].as_vec3();
    [first, aim.cross(first)]
}

/// The buttons that aim the move along an axis, and those for moves of exact
/// amounts. Says which move was asked for, if one was.
pub fn steps(state: &mut State, ui: &mut egui::Ui) -> Option<By> {
    if state.kind.aimed() {
        if let Some(k) = ui::buttons(ui, &["aim along $x$", "along $y$", "along $z$"]) {
            state.aim = [Vec3::X, Vec3::Y, Vec3::Z][k];
        }
    }
    let by = |amount: f32| By { kind: state.kind, aim: state.aim, amount, after: state.after };
    let quarter = std::f32::consts::FRAC_PI_2;
    match state.kind {
        Kind::Turn => ui::buttons(ui, &["90° clockwise", "15°", "15° anticlockwise", "90°"]).map(|k| by([-quarter, -quarter / 6.0, quarter / 6.0, quarter][k])),
        Kind::Mirror => ui::buttons(ui, &["mirror in the plane shown"]).map(|_| by(0.0)),
        Kind::Scale => ui::buttons(ui, &["half", "double", "opposite"]).map(|k| by([0.5, 2.0, -1.0][k])),
        Kind::Stretch => ui::buttons(ui, &["half along the line", "double", "flat"]).map(|k| by([0.5, 2.0, 0.0][k])),
    }
}

/// The knobs of the move on the picture. Says what was asked of the map `m`.
pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx, m: Mat3, snap: bool) -> Option<Asked> {
    if !f.ptr.down {
        state.drag = None;
    }
    let space = if state.after { cx.now } else { cx.was };
    // (how far out the knobs stand: a share of what the view takes in, the same whatever the zoom)
    let reach = (f.cam.world_per_px(f.cam.target()) * f.px * f.view_size().min_element() * 0.26).max(0.5).min(50.0);
    let live = cx.settled;
    let by = |state: &State, amount: f32| By { kind: state.kind, aim: state.aim, amount, after: state.after };
    let from = state.drag.map_or(m, |s| s.from);
    let mut asked = None;

    // the direction a turn, a mirror or a stretch goes by, and the knob at its end that aims it
    if state.kind.aimed() {
        let mut p = state.aim * reach;
        if live && space.drag(f, 61, &mut p, MOVE) {
            if let Some(to) = p.try_normalize() {
                state.aim = to;
            }
        }
        let aim = state.aim;
        space.dashed(f, -aim * reach * 1.6, aim * reach * 1.6, 1.5, MOVE.a(0.85));
        let says = match state.kind {
            Kind::Turn => "the axis of the turn",
            Kind::Mirror => "at right angles to the mirror",
            _ => "stretched along this line",
        };
        cx.name("aim", space, aim * reach, says, 12.5, MOVE);
    }
    let aim = state.aim;
    match state.kind {
        Kind::Turn => {
            let [e1, e2] = across(aim);
            let radius = reach * 0.75;
            let at = |a: f32| (e1 * a.cos() + e2 * a.sin()) * radius;
            space.path(f, (0..=96).map(|i| at(i as f32 / 96.0 * TAU)), 1.2, MOVE.a(0.5));
            let mut p = at(state.knob);
            if live && space.drag(f, 60, &mut p, MOVE) {
                // where the pointer is, dropped into the ring's plane; round the ring the
                // short way from where the knob was
                let (x, y) = (p.dot(e1), p.dot(e2));
                if x.hypot(y) > 1e-4 {
                    let step = (y.atan2(x) - state.knob + PI).rem_euclid(TAU) - PI;
                    let total = state.drag.map_or(0.0, |s| s.amount) + step;
                    (state.drag, state.knob) = (Some(Start { from, amount: total }), state.knob + step);
                    let turned = notched(total, snap);
                    asked = Some(Asked::Set(moved(by(state, turned), from, 1.0)));
                    cx.name("moved", space, p, format!("turned by {:.0}°", turned.to_degrees()), 13.0, MOVE);
                }
            } else {
                cx.name("moved", space, p, "drag round to turn the map", 12.5, MOVE.a(0.9));
            }
        }
        Kind::Mirror => {
            // the mirror itself, and where the columns would land, faintly
            let [e1, e2] = across(aim);
            space.plane(f, Vec3::ZERO, e1, e2, reach * 0.8, MOVE);
            let ghost = moved(by(state, 0.0), m, 1.0);
            for (k, column) in [ghost.x_axis, ghost.y_axis, ghost.z_axis].into_iter().enumerate() {
                cx.now.arrow(f, Vec3::ZERO, column, 1.3, COLUMNS[k].a(0.45));
            }
            // the button, beside the knob that aims the line
            if let (true, Some(at)) = (live, on_screen(f, space.at(aim * reach))) {
                let min = at + Vec2::new(14.0, 12.0);
                let width = f.text_size("mirror", 12.0).x + 16.0;
                if bench::chip(f, (min, min + Vec2::new(width, 22.0)), "mirror", 12.0, false, true) {
                    asked = Some(Asked::Go(by(state, 0.0)));
                }
            }
        }
        Kind::Scale | Kind::Stretch => {
            // one knob to pull: along the diagonal of space for a scaling, along the line for a stretch
            let along = if state.kind == Kind::Scale { Vec3::ONE.normalize() } else { aim };
            let rest = along * (reach * 0.55);
            if state.kind == Kind::Scale {
                space.line(f, Vec3::ZERO, along * reach, 1.0, MOVE.a(0.4));
            }
            let mut p = rest;
            if live && space.drag(f, 62, &mut p, MOVE) {
                let amount = (p.dot(along) / (reach * 0.55)).max(-20.0).min(20.0);
                state.drag = Some(Start { from, amount });
                asked = Some(Asked::Set(moved(by(state, amount), from, 1.0)));
                let says = if state.kind == Kind::Scale { format!("scaled by ${}$", num(amount as f64, 2)) } else { format!("stretched by ${}$", num(amount as f64, 2)) };
                cx.name("moved", space, p, says, 13.0, MOVE);
            } else {
                cx.name("moved", space, rest, if state.kind == Kind::Scale { "pull to scale the map" } else { "pull to stretch the map" }, 12.5, MOVE.a(0.9));
            }
        }
    }
    asked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::apart;

    fn random(rng: &mut Rng) -> Mat3 {
        Mat3::from_cols_array(&std::array::from_fn(|_| rng.normal()))
    }

    fn unit(rng: &mut Rng) -> Vec3 {
        Vec3::new(rng.normal(), rng.normal(), rng.normal()).normalize()
    }

    /// Each simple map is what its button says: a turn keeps its axis and lengths and
    /// turns what is across the axis by the angle; a mirror keeps its plane and
    /// reverses the direction across it; a scaling scales everything alike; a stretch
    /// scales along its line only.
    #[test]
    fn each_simple_map_is_what_it_is_called() {
        let mut rng = Rng::new(97);
        for _ in 0..200 {
            // (an arrow of length 1 to double precision, as `moved` makes it)
            let (aim, amount) = (unit(&mut rng).as_dvec3().normalize(), rng.normal() as f64 * 1.3);
            let [e1, e2] = across(aim.as_vec3()).map(|e| e.as_dvec3());
            assert!(e1.dot(aim).abs() < 1e-5 && e2.dot(aim).abs() < 1e-5 && e1.dot(e2).abs() < 1e-5 && (e1.cross(e2) - aim).length() < 1e-4);
            let turn = simple(Kind::Turn, aim, amount);
            assert!(Kind3::Rotation.off(turn) < 1e-9 && (turn * aim - aim).length() < 1e-9);
            // e1 is turned towards e2 by the angle: anticlockwise, seen from the tip of the axis
            assert!(((turn * e1).dot(e1) - amount.cos()).abs() < 1e-4 && ((turn * e1).dot(e2) - amount.sin()).abs() < 1e-4);
            let mirror = simple(Kind::Mirror, aim, amount);
            assert!(Kind3::Reflection.off(mirror) < 1e-9 && (mirror * aim + aim).length() < 1e-9 && (mirror * e1 - e1).length() < 1e-5);
            let scale = simple(Kind::Scale, aim, amount);
            assert!((scale * e1 - e1 * amount).length() < 1e-9 && (scale * aim - aim * amount).length() < 1e-9);
            let stretch = simple(Kind::Stretch, aim, amount);
            assert!((stretch * aim - aim * amount).length() < 1e-9 && (stretch * e1 - e1).length() < 1e-5 && (stretch * e2 - e2).length() < 1e-5);
            for kind in [Kind::Turn, Kind::Scale, Kind::Stretch] {
                assert!(apart(simple(kind, aim, kind.rest()), DMat3::IDENTITY) < 1e-12);
            }
        }
    }

    /// A move made after the map is the move times the map, and before it the map
    /// times the move; it starts from the map as it was, and what it keeps is kept.
    #[test]
    fn a_move_goes_on_the_side_it_is_made_on_and_keeps_what_it_should() {
        let mut rng = Rng::new(98);
        let mut differ = 0;
        for _ in 0..100 {
            let a = random(&mut rng);
            let (aim, amount) = (unit(&mut rng), 0.3 + rng.f32() * 1.5);
            let facts = Facts3::of(a.as_dmat3());
            for kind in KINDS {
                let m = simple(kind, aim.as_dvec3(), amount as f64);
                let (after, before) = (By { kind, aim, amount, after: true }, By { kind, aim, amount, after: false });
                let (ma, am) = (moved(after, a, 1.0), moved(before, a, 1.0));
                assert!(apart(ma.as_dmat3(), m * a.as_dmat3()) < 1e-4 && apart(am.as_dmat3(), a.as_dmat3() * m) < 1e-4, "{kind:?}");
                assert!(moved(after, a, 0.0) == a && moved(before, a, 0.0) == a);
                differ += (apart(ma.as_dmat3(), am.as_dmat3()) > 1e-3) as usize;
                for moved_map in [ma, am] {
                    let now = Facts3::of(moved_map.as_dmat3());
                    let scale = 1.0 + facts.det.abs();
                    match kind {
                        Kind::Turn | Kind::Mirror => assert!((0..3).all(|k| (now.sigma[k] - facts.sigma[k]).abs() < 1e-3)),
                        Kind::Scale => assert!((now.det - facts.det * (amount as f64).powi(3)).abs() < 1e-2 * scale),
                        Kind::Stretch => assert!((now.det - facts.det * amount as f64).abs() < 1e-2 * scale),
                    }
                    if kind == Kind::Mirror {
                        assert!(now.det * facts.det <= 0.0);
                    }
                }
                for i in 0..40 {
                    let (p, q) = (moved(after, a, i as f32 / 40.0), moved(after, a, (i + 1) as f32 / 40.0));
                    assert!(apart(p.as_dmat3(), q.as_dmat3()) < 0.3 * (1.0 + maps3::size(a.as_dmat3())), "{kind:?} at {i}");
                }
            }
        }
        assert!(differ > 280, "{differ}");
    }
}
