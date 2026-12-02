//! The planes the scene draws on.
//!
//! A linear map takes the plane to the plane. The scene can show the two on top of
//! each other (the plane before the map, faint, with the plane after it drawn over
//! it), or side by side: the plane as it was on the left (on top, in an upright
//! window) and where the map sends it on the right. Either way everything is drawn on
//! one of two [`Pane`]s, in that plane's own coordinates, and the pane puts it where
//! it belongs on the picture and cuts it off at its edge.

use super::*;

/// One plane as it lies on the picture: a point `p` of the plane is drawn at
/// `p + shift`, if it is inside `min`..`max` (in the plane's own coordinates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pane {
    pub shift: Vec2,
    pub min: Vec2,
    pub max: Vec2,
}

/// Where the two planes lie in this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    /// The plane before the map, and the plane after it.
    pub inp: Pane,
    pub out: Pane,
    /// Side by side (or one above the other), not on top of each other.
    pub split: bool,
    /// One above the other: the window is upright.
    pub tall: bool,
    /// The plane's units to a logical pixel.
    pub wpp: f32,
    /// How much of the picture's right side (logical pixels) is a strip of charts,
    /// which the planes keep out of.
    pub strip: f32,
}

impl Layout {
    /// The layout for a view showing the plane from `lo` to `hi`, `view` logical
    /// pixels across and down, of which the top `top` are taken by what is written
    /// over the picture, and the right `strip` by a strip of charts. (The top is kept
    /// clear only where the planes lie one above the other: side by side, and on top
    /// of each other, what is written lies over a corner of the picture. The strip is
    /// kept clear always: a plane's own middle is drawn in the middle of what is left
    /// for it.)
    pub fn of(lo: Vec2, hi: Vec2, view: Vec2, split: bool, top: f32, strip: f32) -> Layout {
        let wpp = (hi.y - lo.y) / view.y.max(1.0);
        let tall = split && upright(view);
        let strip = if tall { 0.0 } else { strip.max(0.0).min(view.x * 0.6) };
        let centre = (lo + hi) * 0.5;
        // (what is left of the picture beside the strip)
        let hi = Vec2::new(hi.x - strip * wpp, hi.y);
        // A plane in a box of the picture: the camera's own middle of the plane is
        // drawn in the middle of the box.
        let pane = |min: Vec2, max: Vec2| {
            let shift = (min + max) * 0.5 - centre;
            Pane { shift, min: min - shift, max: max - shift }
        };
        if !split {
            let whole = pane(lo, hi);
            return Layout { inp: whole, out: whole, split, tall: false, wpp, strip };
        }
        // (the planes stop a little short of each other)
        let gap = 5.0 * wpp;
        let (inp, out) = if tall {
            let ceiling = hi.y - top.clamp(0.0, view.y * 0.5) * wpp;
            let mid = (lo.y + ceiling) * 0.5;
            (pane(Vec2::new(lo.x, mid + gap), Vec2::new(hi.x, ceiling)), pane(lo, Vec2::new(hi.x, mid - gap)))
        } else {
            let mid = (lo.x + hi.x) * 0.5;
            (pane(lo, Vec2::new(mid - gap, hi.y)), pane(Vec2::new(mid + gap, lo.y), hi))
        };
        Layout { inp, out, split, tall, wpp, strip }
    }

    pub fn now(f: &Frame, split: bool, top: f32, strip: f32) -> Layout {
        let (lo, hi) = f.cam.flat_bounds();
        Layout::of(lo, hi, f.view_size(), split, top, strip)
    }
}

/// Is a picture of this size upright enough that two planes go one above the other?
pub fn upright(view: Vec2) -> bool {
    view.y > view.x * 1.15
}

/// The part of the segment from `a` to `b` inside the box `min`..`max`, if any.
pub fn cut(a: Vec2, b: Vec2, min: Vec2, max: Vec2) -> Option<(Vec2, Vec2)> {
    if !(a.is_finite() && b.is_finite()) {
        return None;
    }
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [(-d.x, a.x - min.x), (d.x, max.x - a.x), (-d.y, a.y - min.y), (d.y, max.y - a.y)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then(|| (a + d * t0, a + d * t1))
}

/// The part of a convex polygon inside the box `min`..`max` (its corners in order;
/// fewer than three if nothing of it is inside).
pub fn cut_polygon(corners: &[Vec2], min: Vec2, max: Vec2) -> Vec<Vec2> {
    let mut poly: Vec<Vec2> = corners.to_vec();
    // one edge of the box at a time: keep what is on its inner side
    for (axis, bound, keep_above) in [(0, min.x, true), (0, max.x, false), (1, min.y, true), (1, max.y, false)] {
        let inside = |p: Vec2| if keep_above { p[axis] >= bound } else { p[axis] <= bound };
        let mut next: Vec<Vec2> = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
            if inside(p) {
                next.push(p);
            }
            if inside(p) != inside(q) {
                let t = (bound - p[axis]) / (q[axis] - p[axis]);
                next.push(p + (q - p) * t);
            }
        }
        poly = next;
        if poly.len() < 3 {
            return Vec::new();
        }
    }
    poly
}

impl Pane {
    /// Where the plane's point `p` is drawn.
    pub fn at(&self, p: Vec2) -> Vec3 {
        (p + self.shift).extend(0.0)
    }

    /// Is the point in sight?
    pub fn sees(&self, p: Vec2) -> bool {
        p.is_finite() && p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    pub fn cut(&self, a: Vec2, b: Vec2) -> Option<(Vec2, Vec2)> {
        cut(a, b, self.min, self.max)
    }

    pub fn line(&self, f: &mut Frame, a: Vec2, b: Vec2, width: f32, color: Color) {
        if let Some((a, b)) = self.cut(a, b) {
            f.line(self.at(a), self.at(b), width, color);
        }
    }

    pub fn dashed(&self, f: &mut Frame, a: Vec2, b: Vec2, width: f32, color: Color) {
        if let Some((a, b)) = self.cut(a, b) {
            f.dashed(self.at(a), self.at(b), width, color);
        }
    }

    /// The whole line through `p` along `dir`, as far as the plane is in sight.
    pub fn through(&self, f: &mut Frame, p: Vec2, dir: Vec2, width: f32, color: Color, dashed: bool) {
        let d = dir.normalize_or_zero();
        if d == Vec2::ZERO || !p.is_finite() {
            return;
        }
        // (from the foot of the perpendicular from the middle of what is in sight, as
        // far either way as its diagonal: enough to cross it wherever the line runs)
        let mid = (self.min + self.max) * 0.5;
        let foot = p + d * (mid - p).dot(d);
        let reach = (self.max - self.min).length();
        if dashed {
            self.dashed(f, foot - d * reach, foot + d * reach, width, color);
        } else {
            self.line(f, foot - d * reach, foot + d * reach, width, color);
        }
    }

    /// An arrow from `a` to `b`: without its head if the tip is out of sight.
    pub fn arrow(&self, f: &mut Frame, a: Vec2, b: Vec2, width: f32, color: Color) {
        let Some((a, end)) = self.cut(a, b) else { return };
        if self.sees(b) {
            f.arrow(self.at(a), self.at(b), width, color);
        } else {
            f.line(self.at(a), self.at(end), width, color);
        }
    }

    /// A curve through the points, each piece of it cut off at the edge.
    pub fn path(&self, f: &mut Frame, points: &[Vec2], width: f32, color: Color, closed: bool) {
        let n = points.len();
        if n < 2 {
            return;
        }
        // (cut off piece by piece, and joined up again where one piece ends where the
        // next begins, so that a curve wholly in sight is one line with clean joints)
        let mut run: Vec<Vec3> = Vec::with_capacity(n + 1);
        let count = if closed { n } else { n - 1 };
        for i in 0..count {
            let (a, b) = (points[i], points[(i + 1) % n]);
            match self.cut(a, b) {
                Some((p, q)) => {
                    if run.last().is_none_or(|last| (*last - self.at(p)).length_squared() > 1e-10) {
                        if run.len() >= 2 {
                            f.path(run.drain(..), width, color);
                        }
                        run.clear();
                        run.push(self.at(p));
                    }
                    run.push(self.at(q));
                    if q != b {
                        f.path(run.drain(..), width, color);
                    }
                }
                None => {
                    if run.len() >= 2 {
                        f.path(run.drain(..), width, color);
                    }
                    run.clear();
                }
            }
        }
        if run.len() >= 2 {
            f.path(run, width, color);
        }
    }

    /// The same, dashed, the pattern running on along the whole curve.
    pub fn dashed_path(&self, f: &mut Frame, points: &[Vec2], width: f32, color: Color) {
        let all: Vec<Vec3> = points.iter().map(|p| if self.sees(*p) { self.at(*p) } else { Vec3::NAN }).collect();
        for piece in all.split(|p| !p.is_finite()).filter(|piece| piece.len() >= 2) {
            f.dashed_path(piece.iter().copied(), width, color);
        }
    }

    /// A filled convex polygon (corners in order), as much of it as is in sight.
    pub fn fill(&self, f: &mut Frame, corners: &[Vec2], color: Color) {
        if corners.iter().any(|c| !c.is_finite()) {
            return;
        }
        let poly = cut_polygon(corners, self.min, self.max);
        for i in 1..poly.len().saturating_sub(1) {
            f.dl.tris_alpha.tri(self.at(poly[0]), self.at(poly[i]), self.at(poly[i + 1]), color);
        }
    }

    pub fn dot(&self, f: &mut Frame, p: Vec2, size: f32, color: Color) {
        if self.sees(p) {
            f.dot(self.at(p), size, color);
        }
    }

    /// A dot that can be dragged, at the plane's point `p`: true while it is being
    /// moved. (Not offered, and not drawn, while the point is out of sight.)
    pub fn drag(&self, f: &mut Frame, id: u32, p: &mut Vec2, color: Color) -> bool {
        if !self.sees(*p) {
            return false;
        }
        let mut world = *p + self.shift;
        if f.drag2(id, &mut world, color) {
            *p = world - self.shift;
            true
        } else {
            false
        }
    }

    /// Keep labels off the segment from `a` to `b` of this plane.
    pub fn busy(&self, f: &Frame, room: &mut Room, a: Vec2, b: Vec2) {
        if let Some((a, b)) = self.cut(a, b) {
            room.line(f, self.at(a), self.at(b));
        }
    }

    /// The square grid, faint, with the two axes a little stronger: what the renderer
    /// draws for other flat scenes, drawn here because a plane may be only half the
    /// picture. The grid is drawn at `strength` (1 its usual self, 0 not at all), and
    /// the two axes with it, or at their full strength if `axes` asks for them whatever
    /// the grid. (The numbers along them are [`Pane::graph_numbers`], written last.)
    pub fn graph_paper(&self, f: &mut Frame, wpp: f32, strength: f32, axes: bool) {
        if !(wpp.is_finite() && wpp > 0.0) || !(strength > 0.0 || axes) {
            return;
        }
        let ink = Color::hex(0xA9B8D8);
        // a line a unit, or every 2, 5, 10, ... when the view takes in too many
        let step = nice_step(wpp * 34.0).max(1.0);
        let lines = |lo: f32, hi: f32| {
            let first = (lo / step).ceil() as i64;
            let last = ((hi / step).floor() as i64).min(first + 400);
            (first..=last).map(move |k| k as f32 * step)
        };
        // (an axis: wider, and stronger; the other lines only as strong as the grid is)
        let look = |at: f32| if at == 0.0 { (1.3, 0.42 * if axes { 1.0 } else { strength }) } else { (1.0, 0.16 * strength) };
        for x in lines(self.min.x, self.max.x) {
            let (w, a) = look(x);
            if a > 0.0 {
                self.line(f, Vec2::new(x, self.min.y), Vec2::new(x, self.max.y), w, ink.a(a));
            }
        }
        for y in lines(self.min.y, self.max.y) {
            let (w, a) = look(y);
            if a > 0.0 {
                self.line(f, Vec2::new(self.min.x, y), Vec2::new(self.max.x, y), w, ink.a(a));
            }
        }
    }

    /// The numbers along the two axes: under the x axis and beside the y axis, or
    /// along the edge when an axis is out of sight. None is written inside one of the
    /// boxes `taken` (on the screen, logical pixels): what lies over the picture, where
    /// a number would show through.
    pub fn graph_numbers(&self, f: &mut Frame, wpp: f32, taken: &[(Vec2, Vec2)]) {
        if !(wpp.is_finite() && wpp > 0.0) {
            return;
        }
        let step = nice_step(wpp * 95.0);
        let margin = 16.0 * wpp;
        let y_anchor = 0.0f32.max(self.min.y + margin * 1.6).min(self.max.y - margin * 0.4);
        let x_anchor = 0.0f32.max(self.min.x + margin * 0.4).min(self.max.x - margin * 2.4);
        let edge = 20.0 * wpp;
        let numbers = |lo: f32, hi: f32| {
            let first = (lo / step).ceil() as i64;
            let last = ((hi / step).floor() as i64).min(first + 400);
            (first..=last).map(move |k| k as f32 * step)
        };
        let write = |f: &mut Frame, at: Vec2, offset: Vec2, value: f32, align: Align2| {
            let Some(px) = on_screen(f, self.at(at)) else { return };
            let px = px + offset;
            // (a number is some 30 pixels by 14: kept that clear of a box)
            let near = |(min, max): &(Vec2, Vec2)| px.x > min.x - 30.0 && px.x < max.x + 30.0 && px.y > min.y - 16.0 && px.y < max.y + 16.0;
            if !taken.iter().any(near) {
                f.text_px(px, fmt_tick(value, step), 12.0, pal::DIM, align);
            }
        };
        for x in numbers(self.min.x, self.max.x) {
            if x.abs() > step * 0.01 && x > self.min.x + edge && x < self.max.x - edge {
                write(f, Vec2::new(x, y_anchor), Vec2::new(0.0, 5.0), x, Align2::CENTER_TOP);
            }
        }
        for y in numbers(self.min.y, self.max.y) {
            if y.abs() > step * 0.01 && y > self.min.y + edge * 0.6 && y < self.max.y - edge * 0.6 {
                write(f, Vec2::new(x_anchor, y), Vec2::new(6.0, 0.0), y, Align2::LEFT_CENTER);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_by_side_each_plane_has_its_own_half_and_its_origin_in_the_middle_of_it() {
        let (lo, hi, view) = (Vec2::new(-6.0, -4.0), Vec2::new(6.0, 4.0), Vec2::new(900.0, 600.0));
        let one = Layout::of(lo, hi, view, false, 0.0, 0.0);
        assert!(one.inp == one.out && one.inp.shift == Vec2::ZERO && one.inp.min == lo && one.inp.max == hi && !one.tall);
        let two = Layout::of(lo, hi, view, true, 100.0, 0.0);
        assert!(two.split && !two.tall);
        // The origin of each plane is drawn in the middle of its half (of what is left of
        // its half, a gap of 10 pixels being kept between the two), and each shows as
        // much of its plane either side of it.
        let gap = 5.0 * 8.0 / 600.0;
        assert!((two.inp.at(Vec2::ZERO) - Vec3::new(-3.0 - gap * 0.5, 0.0, 0.0)).length() < 1e-5 && (two.out.at(Vec2::ZERO) - Vec3::new(3.0 + gap * 0.5, 0.0, 0.0)).length() < 1e-5);
        let half = Vec2::new(3.0 - gap * 0.5, 4.0);
        for pane in [two.inp, two.out] {
            assert!((pane.min + half).length() < 1e-5 && (pane.max - half).length() < 1e-5);
        }
        // and nothing of one is drawn in the other's half
        for p in [Vec2::new(2.9, 0.0), Vec2::new(-2.9, 3.0), Vec2::ZERO] {
            assert!(two.inp.sees(p) && two.inp.at(p).x < 0.0 && two.out.sees(-p) && two.out.at(-p).x > 0.0);
        }
        assert!(!two.inp.sees(Vec2::new(3.2, 0.0)) && !two.out.sees(Vec2::new(-3.2, 0.0)));
        // an upright window: the plane before the map on top
        let tall = Layout::of(Vec2::new(-3.0, -6.0), Vec2::new(3.0, 6.0), Vec2::new(390.0, 780.0), true, 0.0, 0.0);
        let gap = 5.0 * 12.0 / 780.0;
        assert!(tall.tall && (tall.inp.at(Vec2::ZERO) - Vec3::new(0.0, 3.0 + gap * 0.5, 0.0)).length() < 1e-5 && (tall.out.at(Vec2::ZERO) - Vec3::new(0.0, -3.0 - gap * 0.5, 0.0)).length() < 1e-5);
        // with the top 130 pixels (2 units) written over, the two planes share what is left below
        let under = Layout::of(Vec2::new(-3.0, -6.0), Vec2::new(3.0, 6.0), Vec2::new(390.0, 780.0), true, 130.0, 0.0);
        assert!((under.inp.at(Vec2::ZERO) - Vec3::new(0.0, 1.5 + gap * 0.5, 0.0)).length() < 1e-5 && (under.out.at(Vec2::ZERO) - Vec3::new(0.0, -3.5 - gap * 0.5, 0.0)).length() < 1e-5);
        assert!((under.inp.at(under.inp.max).y - 4.0).abs() < 1e-5 && (under.out.at(under.out.min).y + 6.0).abs() < 1e-5);
        assert!((under.inp.max.y - under.inp.min.y - (under.out.max.y - under.out.min.y)).abs() < 1e-5);
    }

    /// A strip of charts down the right side: the planes keep out of it, each with
    /// its own middle in the middle of what is left for it; an upright window, whose
    /// planes lie one above the other, has no strip.
    #[test]
    fn the_planes_keep_out_of_a_strip_of_charts() {
        let (lo, hi, view) = (Vec2::new(-6.0, -4.0), Vec2::new(6.0, 4.0), Vec2::new(900.0, 600.0));
        // 300 pixels of 900: 4 of the 12 units across
        let one = Layout::of(lo, hi, view, false, 0.0, 300.0);
        assert!(one.inp == one.out && (one.strip - 300.0).abs() < 1e-6);
        assert!((one.out.at(Vec2::ZERO) - Vec3::new(-2.0, 0.0, 0.0)).length() < 1e-5);
        assert!((one.out.at(one.out.max).x - 2.0).abs() < 1e-5 && (one.out.at(one.out.min).x + 6.0).abs() < 1e-5);
        assert!(one.out.sees(Vec2::new(3.9, 0.0)) && !one.out.sees(Vec2::new(4.1, 0.0)) && one.out.sees(Vec2::new(-3.9, 3.9)));
        let two = Layout::of(lo, hi, view, true, 0.0, 300.0);
        let gap = 5.0 * 8.0 / 600.0;
        assert!((two.inp.at(Vec2::ZERO).x - (-4.0 - gap * 0.5)).abs() < 1e-5 && (two.out.at(Vec2::ZERO).x - (0.0 + gap * 0.5)).abs() < 1e-5);
        for pane in [two.inp, two.out] {
            assert!(pane.at(pane.max).x <= 2.0 + 1e-5 && pane.at(pane.min).x >= -6.0 - 1e-5 && (pane.max.x + pane.min.x).abs() < 1e-5);
        }
        let tall = Layout::of(Vec2::new(-3.0, -6.0), Vec2::new(3.0, 6.0), Vec2::new(390.0, 780.0), true, 0.0, 300.0);
        assert!(tall.tall && tall.strip == 0.0 && (tall.inp.at(tall.inp.max).x - 3.0).abs() < 1e-5);
        // no strip: as before
        assert_eq!(Layout::of(lo, hi, view, false, 0.0, 0.0).out, Pane { shift: Vec2::ZERO, min: lo, max: hi });
    }

    #[test]
    fn lines_and_shapes_are_cut_off_at_the_edge() {
        let (min, max) = (Vec2::new(-1.0, -1.0), Vec2::new(1.0, 1.0));
        assert_eq!(cut(Vec2::new(-3.0, 0.0), Vec2::new(3.0, 0.0), min, max), Some((Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0))));
        assert_eq!(cut(Vec2::new(0.0, 0.5), Vec2::new(0.5, 0.5), min, max), Some((Vec2::new(0.0, 0.5), Vec2::new(0.5, 0.5))));
        assert!(cut(Vec2::new(-3.0, 2.0), Vec2::new(3.0, 2.0), min, max).is_none());
        assert!(cut(Vec2::new(f32::NAN, 0.0), Vec2::ONE, min, max).is_none());
        let area = |p: &[Vec2]| (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f32>() * 0.5;
        // a square twice the size of the box: the box is what is left of it
        let big = [Vec2::new(-2.0, -2.0), Vec2::new(2.0, -2.0), Vec2::new(2.0, 2.0), Vec2::new(-2.0, 2.0)];
        assert!((area(&cut_polygon(&big, min, max)) - 4.0).abs() < 1e-5);
        // a triangle with one corner outside loses that corner
        let tri = [Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(0.0, 1.0)];
        assert!((area(&cut_polygon(&tri, min, max)) - 0.75).abs() < 1e-5);
        // one wholly inside is left as it is, one wholly outside is gone
        let small = [Vec2::new(0.0, 0.0), Vec2::new(0.5, 0.0), Vec2::new(0.0, 0.5)];
        assert_eq!(cut_polygon(&small, min, max), small.to_vec());
        assert!(cut_polygon(&small.map(|p| p + Vec2::splat(5.0)), min, max).is_empty());
    }
}
