//! Tokens and controls from the Figma redesign ("ConferenceASR-redesign", Spec page): palette for
//! light and dark, type scale, motion tokens, icons, and the controls every page shares.
//!
//! Every control takes `on: fn-like(&mut State, &mut Tx)`; `act` routes the click to the root view.

use std::time::Duration;

use gpui::prelude::*;
use gpui::{
    AnyElement, Animation, AnimationExt, BoxShadow, Div, FontWeight, Hsla, SharedString, Stateful, Window, App, div,
    point, px, rgb, svg,
};

use crate::{State, Tx, act};

// ---- motion: the OnSpeak47 rules (D:\onspeak47-motion, Motion.java). Strong ease-out for
// entrances, ease-in-out for moves, no bounce. ponytail: no exits (GPUI drops an element at
// once; OnSpeak47 fades out over 160 ms) and no 0.97 press scale (GPUI has no div transforms). Settings ›
// Animations off (`reduce`) = every helper shows the end state.
pub const SHORT: Duration = Duration::from_millis(150); // content swapped in place (pending → done)
pub const ENTER: Duration = Duration::from_millis(200);
pub const MOVE: Duration = Duration::from_millis(240);
pub const DROPDOWN: Duration = ENTER; // menus fade + drop in like dialogs
pub const STAGGER_MS: u64 = 30; // + per row, only the first 10 cascade
const RISE: f32 = 8.0;

/// CSS cubic-bezier(x1, y1, x2, y2) as a GPUI easing (Newton on x, then y).
pub fn bezier(x1: f32, y1: f32, x2: f32, y2: f32) -> impl Fn(f32) -> f32 + Clone {
    let b = |a: f32, c: f32, t: f32| 3.0 * a * t * (1.0 - t).powi(2) + 3.0 * c * t * t * (1.0 - t) + t.powi(3);
    move |x: f32| {
        let mut t = x;
        for _ in 0..8 {
            let d = 3.0 * x1 * (1.0 - t).powi(2) + 6.0 * (x2 - x1) * t * (1.0 - t) + 3.0 * (1.0 - x2) * t * t;
            if d.abs() < 1e-5 { break; }
            t = (t - (b(x1, x2, t) - x) / d).clamp(0.0, 1.0);
        }
        b(y1, y2, t)
    }
}
pub fn ease_out() -> impl Fn(f32) -> f32 + Clone { bezier(0.23, 1.0, 0.32, 1.0) }
pub fn ease_in_out() -> impl Fn(f32) -> f32 + Clone { bezier(0.77, 0.0, 0.175, 1.0) }

/// Entrance: fade + 8 px rise, 200 ms ease-out, after `i` × 30 ms (i < 10).
pub fn enter(e: impl IntoElement + 'static, id: impl Into<gpui::ElementId>, i: usize, reduce: bool) -> AnyElement {
    if reduce || i >= 10 { return e.into_any_element(); }
    let delay = STAGGER_MS * i as u64;
    let total = ENTER + Duration::from_millis(delay);
    let lead = delay as f32 / total.as_millis() as f32;
    let ease = ease_out();
    div().child(e)
        .with_animation(id, Animation::new(total), move |d, t| {
            let k = ease(((t - lead) / (1.0 - lead)).clamp(0.0, 1.0));
            d.opacity(k).relative().top(px(RISE * (1.0 - k)))
        })
        .into_any_element()
}

/// Content swapped in place (a translation lands, a page or icon changes): 150 ms fade.
pub fn fade_in(e: impl IntoElement + 'static, id: impl Into<gpui::ElementId>, reduce: bool, dur: Duration) -> AnyElement {
    if reduce { return e.into_any_element(); }
    div().child(e).with_animation(id, Animation::new(dur).with_easing(ease_out()), |d, t| d.opacity(t)).into_any_element()
}

thread_local! {
    static REDUCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SEEN: std::cell::RefCell<std::collections::HashMap<String, (bool, std::time::Instant)>> = Default::default();
}

/// Settings › Animations off, for helpers that get no State (set once per frame by the root).
pub fn set_reduce(r: bool) { REDUCE.with(|c| c.set(r)) }

/// True while `key` changed to `on` less than MOVE ago. A control's first appearance is not a
/// change, so opening a page doesn't replay every switch's slide.
pub fn just_changed(key: &str, on: bool) -> bool {
    let now = std::time::Instant::now();
    SEEN.with(|m| {
        let mut m = m.borrow_mut();
        match m.get(key) {
            Some(&(v, _)) if v != on => { m.insert(key.into(), (on, now)); true }
            Some(&(_, at)) => now - at < MOVE,
            None => { m.insert(key.into(), (on, now - MOVE)); false }
        }
    })
}

/// Colour tween for a state change (record button idle → red): 200 ms ease-out.
pub fn mix(a: Hsla, b: Hsla, t: f32) -> Hsla {
    let (ra, rb) = (a.to_rgb(), b.to_rgb());
    gpui::Rgba { r: ra.r + (rb.r - ra.r) * t, g: ra.g + (rb.g - ra.g) * t, b: ra.b + (rb.b - ra.b) * t, a: ra.a + (rb.a - ra.a) * t }.into()
}

// ---- palette (light → dark)
pub const ULTRAMARINE: u32 = 0x2e4ad1;
pub const AQUA: u32 = 0x8ceaef;
pub const INK: u32 = 0x090d16;

pub fn c(x: u32) -> Hsla { rgb(x).into() }
pub fn ca(x: u32, a: f32) -> Hsla { let mut h: Hsla = rgb(x).into(); h.a = a; h }
pub fn alpha(mut h: Hsla, a: f32) -> Hsla { h.a = a; h }

#[derive(Clone, Copy)]
pub struct Pal {
    pub dark: bool,
    pub window: Hsla,
    pub sidebar: Hsla,
    pub sidebar_stroke: Hsla,
    pub card: Hsla,
    pub card_stroke: Hsla,
    pub text: Hsla,
    pub text2: Hsla,
    pub text3: Hsla,
    pub primary: Hsla,
    pub primary_hover: Hsla,
    pub primary_press: Hsla,
    pub on_primary: Hsla,
    pub track: Hsla,
    pub seg_on: Hsla,
    pub input: Hsla,
    pub input_stroke: Hsla,
    pub selected_row: Hsla,
    pub selected_stroke: Hsla,
    pub hair: Hsla,
    pub tag_bg: Hsla,
    pub tag_fg: Hsla,
    pub live_bg: Hsla,
    pub live_fg: Hsla,
    pub warn_bg: Hsla,
    pub warn_fg: Hsla,
    pub red: Hsla,
    pub tile: Hsla,
    pub focus: Hsla,
    pub hover: Hsla,
    pub menu: Hsla,
}

pub fn pal(dark: bool) -> Pal {
    if dark {
        Pal {
            dark,
            window: ca(INK, 0.72),
            sidebar: ca(0x1e263a, 0.42),
            sidebar_stroke: ca(0xffffff, 0.10),
            card: ca(0x1a2030, 0.55),
            card_stroke: ca(0xffffff, 0.08),
            text: c(0xf5f5f7),
            text2: c(0xa1a1a6),
            text3: c(0x6e6e73),
            primary: c(AQUA),
            primary_hover: c(0xa6f0f3),
            primary_press: c(0x74d6dc),
            on_primary: c(INK),
            track: ca(0xffffff, 0.07),
            seg_on: ca(0xffffff, 0.18),
            input: ca(0xffffff, 0.06),
            input_stroke: ca(0xffffff, 0.12),
            selected_row: ca(0xffffff, 0.10),
            selected_stroke: ca(0xffffff, 0.14),
            hair: ca(0xffffff, 0.08),
            tag_bg: ca(AQUA, 0.14),
            tag_fg: c(AQUA),
            live_bg: ca(0xff453a, 0.16),
            live_fg: c(0xff6961),
            warn_bg: ca(0xff9f0a, 0.16),
            warn_fg: c(0xffb340),
            red: c(0xff453a),
            tile: ca(0xffffff, 0.05),
            focus: c(AQUA),
            hover: ca(0xffffff, 0.06),
            menu: c(0x1a2030),
        }
    } else {
        Pal {
            dark,
            window: ca(0xf6f6f8, 0.62),
            sidebar: ca(0xffffff, 0.46),
            sidebar_stroke: ca(0xffffff, 0.75),
            card: ca(0xffffff, 0.66),
            card_stroke: ca(0xffffff, 0.80),
            text: c(INK),
            text2: c(0x6e6e73),
            text3: c(0xa1a1a6),
            primary: c(ULTRAMARINE),
            primary_hover: c(0x4862df),
            primary_press: c(0x243cb0),
            on_primary: c(0xffffff),
            track: ca(0x000000, 0.05),
            seg_on: c(0xffffff),
            input: ca(0xffffff, 0.70),
            input_stroke: ca(0x000000, 0.12),
            selected_row: ca(0xffffff, 0.90),
            selected_stroke: ca(0x000000, 0.08),
            hair: ca(0x000000, 0.08),
            tag_bg: ca(AQUA, 0.42),
            tag_fg: c(ULTRAMARINE),
            live_bg: ca(0xff3b30, 0.10),
            live_fg: c(0xd70015),
            warn_bg: ca(0xff9500, 0.14),
            warn_fg: c(0x9a5a00),
            red: c(0xff3b30),
            tile: ca(0x000000, 0.04),
            focus: c(ULTRAMARINE),
            hover: ca(0x000000, 0.04),
            menu: c(0xffffff),
        }
    }
}

/// Speaker avatar colours (fill, initials): S1 plum, S2 blue, S3 aqua, then amber.
pub fn avatar(p: &Pal, idx: usize) -> (Hsla, Hsla) {
    match (idx % 4, p.dark) {
        (0, false) => (ca(0xaf52de, 0.16), c(0x8e3fb9)),
        (0, true) => (ca(0xbf5af2, 0.20), c(0xd29bf0)),
        (1, false) => (ca(0x2563eb, 0.13), c(0x2563eb)),
        (1, true) => (ca(0x3b82f6, 0.22), c(0x93b4fb)),
        (2, false) => (ca(AQUA, 0.38), c(0x1b6f75)),
        (2, true) => (ca(AQUA, 0.18), c(AQUA)),
        (_, false) => (ca(0xff9500, 0.16), c(0x9a5a00)),
        (_, true) => (ca(0xff9f0a, 0.18), c(0xffb340)),
    }
}

/// OCR region colours, cycled per block.
pub const REGION: [u32; 5] = [ULTRAMARINE, 0x1fa3ad, 0xaf52de, 0xff9500, 0xff2d55];

// ---- type scale (Inter, bundled in assets/fonts)
#[derive(Clone, Copy)]
pub struct Ts { pub size: f32, pub weight: f32, pub lh: Option<f32> }
pub const fn t(size: f32, weight: f32) -> Ts { Ts { size, weight, lh: None } }
impl Ts { pub const fn lh(mut self, lh: f32) -> Ts { self.lh = Some(lh); self } }
pub const H1: Ts = t(26.0, 600.0).lh(32.0);
pub const TITLE: Ts = t(15.0, 600.0);
pub const BODY: Ts = t(14.0, 400.0).lh(21.0);
pub const LEAD: Ts = t(13.0, 400.0).lh(19.0);
pub const SMALL: Ts = t(12.0, 400.0);
pub const LABEL: Ts = t(12.5, 500.0);
pub const TECH: Ts = t(11.5, 400.0);
pub const KICKER: Ts = t(11.0, 600.0);

pub fn styled(d: Div, st: Ts, color: Hsla) -> Div {
    let d = d.text_size(px(st.size)).font_weight(FontWeight(st.weight)).text_color(color);
    match st.lh { Some(l) => d.line_height(px(l)), None => d }
}

/// One line of text (truncates when its parent is narrower).
pub fn label(s: impl Into<SharedString>, st: Ts, color: Hsla) -> Div {
    styled(div(), st, color).whitespace_nowrap().child(s.into())
}

/// Wrapping text block.
pub fn para(s: impl Into<SharedString>, st: Ts, color: Hsla) -> Div {
    styled(div(), st, color).child(s.into())
}

// ---- icons: 24×24 stroke paths (lucide-style), served as SVG by `Assets`, tinted by text colour
pub fn icon(name: &'static str, size: f32, color: Hsla) -> gpui::Svg {
    svg().path(format!("ic/{name}.svg")).size(px(size)).flex_none().text_color(color)
}

pub mod ic {
    pub const MENU: &str = "menu";
    pub const PLUS: &str = "plus";
    pub const WAVE: &str = "wave";
    pub const LIBRARY: &str = "library";
    pub const BOOK: &str = "book";
    pub const TRANSLATE: &str = "translate";
    pub const SCAN: &str = "scan";
    pub const SETTINGS: &str = "settings";
    pub const MIC: &str = "mic";
    pub const PAUSE: &str = "pause";
    pub const STOP: &str = "stop";
    pub const COPY: &str = "copy";
    pub const CHECK: &str = "check";
    pub const UPLOAD: &str = "upload";
    pub const DOWNLOAD: &str = "download";
    pub const SEARCH: &str = "search";
    pub const SPEAKER: &str = "speaker";
    pub const SUN: &str = "sun";
    pub const MOON: &str = "moon";
    pub const CHEVRON: &str = "chevron";
    pub const DOWN: &str = "down";
    pub const BACK: &str = "back";
    pub const ARROW: &str = "arrow";
    pub const SWAP: &str = "swap";
    pub const CLOCK: &str = "clock";
    pub const ROT_L: &str = "rot_l";
    pub const ROT_R: &str = "rot_r";
    pub const CROP: &str = "crop";
    pub const PLAY: &str = "play";
    pub const ZOOM_IN: &str = "zoom_in";
    pub const ZOOM_OUT: &str = "zoom_out";
    pub const X: &str = "x";

    /// Path data per icon name; `stop`/`play` are filled shapes.
    pub fn path(name: &str) -> Option<&'static str> {
        Some(match name {
            "menu" => "M4 7h16M4 12h16M4 17h16",
            "plus" => "M12 5v14M5 12h14",
            "wave" => "M3 12h2M7 8v8M11 5v14M15 9v6M19 11v2",
            "library" => "M5 4v16M10 4v16M15 5l4 15",
            "book" => "M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2zM4 19V5",
            "translate" => "M4 6h9M8.5 4v2M6 6c0 4 3 7 6 8M11 6c-1 4-4 7-7 8M13 20l4-9 4 9M14.5 17h5",
            "scan" => "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M7 12h10",
            "settings" => "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z",
            "mic" => "M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM19 11a7 7 0 0 1-14 0M12 18v3",
            "pause" => "M9 5v14M15 5v14",
            "stop" => "M7 7h10v10H7z",
            "copy" => "M9 9h10v10H9zM5 15V5h10",
            "check" => "M5 12l5 5L20 7",
            "upload" => "M12 16V4M7 9l5-5 5 5M4 20h16",
            "download" => "M12 4v12M7 11l5 5 5-5M4 20h16",
            "search" => "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4",
            "speaker" => "M4 9v6h4l5 4V5L8 9zM16 9a4 4 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11",
            "sun" => "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4",
            "moon" => "M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z",
            "chevron" => "M9 6l6 6-6 6",
            "down" => "M7 10l5 5 5-5",
            "back" => "M15 6l-6 6 6 6",
            "arrow" => "M5 12h14M13 6l6 6-6 6",
            "swap" => "M7 7h13M16 3l4 4-4 4M17 17H4M8 13l-4 4 4 4",
            "clock" => "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7v5l3 2",
            "rot_l" => "M4 4v5h5M5.5 13a7 7 0 1 0 1.6-6.6L4 9",
            "rot_r" => "M20 4v5h-5M18.5 13a7 7 0 1 1-1.6-6.6L20 9",
            "crop" => "M6 2v14a2 2 0 0 0 2 2h14M18 22V8a2 2 0 0 0-2-2H2",
            "play" => "M7 4l13 8-13 8z",
            "zoom_in" => "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4M11 8v6M8 11h6",
            "zoom_out" => "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4M8 11h6",
            "x" => "M6 6l12 12M18 6L6 18",
            _ => return None,
        })
    }

    pub fn svg(name: &str) -> Option<String> {
        if name == "logo" { return Some(include_str!("../assets/logo.svg").into()); }
        let d = path(name)?;
        let paint = if matches!(name, "stop" | "play") { r#"fill="black" stroke="black""# } else { r#"fill="none" stroke="black""# };
        Some(format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" {paint} stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="{d}"/></svg>"#))
    }
}

/// The ConfLive mark (electron/build/icon.svg): ultramarine (aqua on dark) tile, speech bubble with bars.
pub fn logo(p: &Pal, size: f32) -> Div {
    let (bg, fg) = if p.dark { (c(AQUA), c(INK)) } else { (c(ULTRAMARINE), c(0xffffff)) };
    div().size(px(size)).flex_none().rounded(px(size * 0.18)).bg(bg).flex().items_center().justify_center()
        .child(icon("logo", size, fg))
}

// ---- surfaces

pub fn shadow(y: f32, blur: f32, a: f32) -> Vec<BoxShadow> {
    vec![BoxShadow { color: ca(0, a), offset: point(px(0.), px(y)), blur_radius: px(blur), spread_radius: px(0.), inset: false }]
}

pub fn row() -> Div { div().flex().flex_row().items_center() }
pub fn col() -> Div { div().flex().flex_col() }

/// A card: translucent fill, hairline, soft shadow (no blur: Spec › at most four blurred layers).
pub fn card(p: &Pal) -> Div { surface(p, col()) }
pub fn surface(p: &Pal, d: Div) -> Div {
    d.bg(p.card).border_1().border_color(p.card_stroke).rounded(px(16.0)).shadow(shadow(1.0, 2.3, if p.dark { 0.25 } else { 0.04 }))
}

// ---- controls (targets ≥ 32 px; in-row actions 28 px; 3 px focus ring, keyboard only)

/// Make `d` a keyboard-reachable button: id, tab stop, focus ring, pointer cursor, click → `on`.
pub fn pressable(p: &Pal, d: Div, key: impl Into<gpui::ElementId>, on: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let ring = p.focus;
    d.id(key).tab_index(0).cursor_pointer()
        .focus_visible(move |s| s.border_2().border_color(ring))
        .on_click(act(on))
}

fn disabled(d: Div, key: impl Into<gpui::ElementId>) -> Stateful<Div> { d.id(key).opacity(0.4) }

/// Primary pill (ultramarine; aqua on dark). Disabled = 40 %.
pub fn primary(p: &Pal, key: &str, glyph: Option<&'static str>, txt: &str, enabled: bool,
    on: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let mut b = row().h(px(32.0)).px(px(16.0)).gap(px(6.0)).rounded_full().bg(p.primary).flex_none();
    if let Some(g) = glyph { b = b.child(icon(g, 14.0, p.on_primary)); }
    b = b.child(label(txt.to_string(), t(12.5, 600.0), p.on_primary));
    let (h, pr) = (p.primary_hover, p.primary_press);
    if enabled { pressable(p, b, SharedString::from(key.to_string()), on).hover(move |s| s.bg(h)).active(move |s| s.bg(pr)) }
    else { disabled(b, SharedString::from(key.to_string())) }
}

/// Secondary pill: input fill with a hairline.
pub fn button(p: &Pal, key: &str, glyph: Option<&'static str>, txt: &str, enabled: bool,
    on: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let mut b = row().h(px(32.0)).px(px(14.0)).gap(px(6.0)).rounded_full().bg(p.input).border_1().border_color(p.input_stroke).flex_none();
    if let Some(g) = glyph { b = b.child(icon(g, 15.0, p.text)); }
    b = b.child(label(txt.to_string(), LABEL, p.text));
    let h = p.selected_row;
    if enabled { pressable(p, b, SharedString::from(key.to_string()), on).hover(move |s| s.bg(h)) } else { disabled(b, SharedString::from(key.to_string())) }
}

/// Text button without a fill (Copy / Upload / Export, Remove).
pub fn text_button(p: &Pal, key: &str, glyph: Option<&'static str>, txt: &str, color: Hsla,
    on: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let mut b = row().h(px(32.0)).px(px(12.0)).gap(px(6.0)).rounded_full().flex_none();
    if let Some(g) = glyph { b = b.child(icon(g, 15.0, color)); }
    let h = p.hover;
    pressable(p, b.child(label(txt.to_string(), LABEL, color)), SharedString::from(key.to_string()), on).hover(move |s| s.bg(h))
}

/// Destructive pill (Stop, Delete): red, kept apart from primary actions.
pub fn destructive(p: &Pal, key: &str, glyph: Option<&'static str>, txt: &str, enabled: bool,
    on: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let mut b = row().h(px(32.0)).px(px(15.0)).gap(px(6.0)).rounded_full().bg(p.live_bg).flex_none();
    if let Some(g) = glyph { b = b.child(icon(g, 13.0, p.live_fg)); }
    b = b.child(label(txt.to_string(), LABEL, p.live_fg));
    let h = alpha(p.red, 0.18);
    if enabled { pressable(p, b, SharedString::from(key.to_string()), on).hover(move |s| s.bg(h)) } else { disabled(b, SharedString::from(key.to_string())) }
}

/// Round icon button (theme toggle 32, in-row Listen/Copy 28). `hint` is the tooltip and the name.
pub fn round(p: &Pal, key: &str, glyph: &'static str, size: f32, hint: &str, filled: bool, enabled: bool,
    on: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let mut b = div().size(px(size)).flex_none().rounded_full().flex().items_center().justify_center()
        .child(icon(glyph, (size * 0.5).round(), p.text2));
    if filled { b = b.bg(p.input).border_1().border_color(p.input_stroke); }
    let h = p.selected_row;
    let hint = SharedString::from(hint.to_string());
    if enabled {
        pressable(p, b, SharedString::from(key.to_string()), on).hover(move |s| s.bg(h)).tooltip(tooltip(hint))
    } else { disabled(b, SharedString::from(key.to_string())) }
}

pub fn tooltip(txt: SharedString) -> impl Fn(&mut Window, &mut App) -> gpui::AnyView + 'static {
    move |window, cx| gpui_component::tooltip::Tooltip::new(txt.clone()).build(window, cx)
}

/// Segmented control. Pill on the selected option (Spec: 300 ms move; here it switches in place).
pub fn segmented(p: &Pal, key: &'static str, opts: &[(&str, &str)], on_value: &str,
    pick: fn(&mut State, &str, &mut Tx)) -> Div {
    let mut track = row().bg(p.track).rounded_full().p(px(2.0)).gap(px(2.0)).flex_none();
    for (code, name) in opts {
        let on = *code == on_value;
        let code_s = code.to_string();
        let mut seg = div().h(px(27.0)).px(px(13.0)).flex().items_center().justify_center().rounded_full()
            .child(label(name.to_string(), t(12.0, 500.0), if on { p.text } else { p.text2 }));
        if on { seg = seg.bg(p.seg_on).shadow(shadow(1.0, 3.5, 0.08)); }
        let h = p.hover;
        let seg = pressable(p, seg, SharedString::from(format!("{key}-{code}")), move |s, tx| pick(s, &code_s, tx));
        track = track.child(if on { seg } else { seg.hover(move |s| s.bg(h)) });
    }
    track
}

/// Switch 36×21; knob slides 240 ms ease-in-out (a move), track colour follows.
pub fn switch(p: &Pal, key: &str, on: bool, toggle: fn(&mut State, &mut Tx)) -> Stateful<Div> {
    let (x0, x1) = if on { (2.0, 17.0) } else { (17.0, 2.0) };
    let (c0, c1) = if on { (p.track, c(ULTRAMARINE)) } else { (c(ULTRAMARINE), p.track) };
    let ease = ease_in_out();
    // keyed by state: the tween plays when `on` flips; GPUI keeps applying t = 1 afterwards,
    // so the knob drawn here is the only one
    let base = div().relative().w(px(36.0)).h(px(21.0)).flex_none().rounded_full().bg(c1);
    if REDUCE.with(|c| c.get()) || !just_changed(key, on) {
        let knob = div().size(px(17.0)).rounded_full().bg(c(0xffffff)).shadow(shadow(1.0, 3.5, 0.2)).absolute().top(px(2.0)).left(px(x1));
        return pressable(p, base.child(knob), SharedString::from(key.to_string()), move |s, tx| toggle(s, tx));
    }
    let track = base
        .with_animation(SharedString::from(format!("{key}-sw-{on}")), Animation::new(MOVE), move |d, t| {
            let k = ease(t);
            d.bg(mix(c0, c1, k)).child(div().size(px(17.0)).rounded_full().bg(c(0xffffff)).shadow(shadow(1.0, 3.5, 0.2))
                .absolute().top(px(2.0)).left(px(x0 + (x1 - x0) * k)))
        });
    let track = div().child(track);
    pressable(p, track, SharedString::from(key.to_string()), move |s, tx| toggle(s, tx))
}

/// Chip (Translate into): ultramarine when on.
pub fn chip(p: &Pal, key: String, name: &str, on: bool, f: impl Fn(&mut State, &mut Tx) + 'static) -> Stateful<Div> {
    let fg = if on { c(0xffffff) } else { p.text };
    let mut b = row().h(px(30.0)).px(px(12.0)).gap(px(5.0)).rounded_full().border_1().flex_none()
        .border_color(if on { c(ULTRAMARINE) } else { p.input_stroke }).bg(if on { c(ULTRAMARINE) } else { p.input });
    if on { b = b.child(icon(ic::CHECK, 13.0, fg)); }
    pressable(p, b.child(label(name.to_string(), LABEL, fg)), SharedString::from(key), f)
}

/// Lang tag (en / vi / zh) on a translation line.
pub fn lang_tag(p: &Pal, code: &str) -> Div {
    div().flex_none().px(px(6.0)).py(px(2.0)).rounded(px(5.0)).bg(p.tag_bg).child(label(code.to_string(), t(10.0, 700.0), p.tag_fg))
}

pub fn badge(txt: &str, bg: Hsla, fg: Hsla) -> Div {
    div().flex_none().px(px(8.0)).py(px(3.0)).rounded_full().bg(bg).child(label(txt.to_string(), t(10.5, 700.0), fg))
}

pub fn kicker(p: &Pal, s: &str) -> Div { label(s.to_uppercase(), KICKER, p.text3) }

/// Page heading: 26 px title + lead paragraph.
pub fn heading(p: &Pal, title: &str, lead: &str) -> Div {
    col().gap(px(14.0)).child(label(title.to_string(), H1, p.text))
        .child(para(lead.to_string(), LEAD, p.text2).max_w(px(760.0)))
}

/// Grouped settings-style rows: `[label (+hint)] ... [control]`.
pub fn form_row(p: &Pal, name: &str, hint: Option<&str>, control: impl IntoElement, last: bool) -> Div {
    let mut lab = col().gap(px(2.0)).flex_1().min_w_0().child(label(name.to_string(), t(13.0, 500.0), p.text));
    if let Some(h) = hint { lab = lab.child(label(h.to_string(), TECH, p.text2)); }
    let r = row().w_full().min_h(px(52.0)).px(px(16.0)).py(px(10.0)).gap(px(16.0)).child(lab).child(control);
    if last { r } else { col().w_full().child(r).child(div().ml(px(16.0)).h(px(1.0)).bg(p.hair)) }
}

pub fn group(p: &Pal, title: &str, rows: Vec<Div>) -> Div {
    col().w_full().gap(px(8.0))
        .child(div().px(px(4.0)).child(label(title.to_string(), t(13.0, 600.0), p.text)))
        .child(card(p).w_full().py(px(2.0)).children(rows))
}

/// "00:03:52"
pub fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_icon_has_svg() {
        for n in ["menu", "wave", "stop", "x", "zoom_out", "down", "logo"] { assert!(super::ic::svg(n).is_some(), "{n}"); }
        assert_eq!(super::clock(3723.4), "01:02:03");
        let (o, io) = (super::ease_out(), super::ease_in_out());
        for f in [&o as &dyn Fn(f32) -> f32, &io] { assert!(f(0.0).abs() < 1e-3 && (f(1.0) - 1.0).abs() < 1e-3); }
        assert!(o(0.25) > 0.7 && io(0.25) < 0.15 && (io(0.5) - 0.596).abs() < 0.01);  // (0.77,0,0.175,1) leans late
    }
}
