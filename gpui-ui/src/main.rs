//! ConfLive desktop client: GPUI over the Python backend (`run.py`, 127.0.0.1:8000).
//! Replaces the Electron shell: one native process starts the backend, captures the mic with cpal
//! and streams it over `/ws/live`, following the Figma redesign (light + dark, Mica window material).
//!
//! `cargo run` opens the window; `conflive --scene live` opens a demo scene (no backend) for screenshots.

mod api;
mod audio;
mod backend;
mod live;
mod ocr;
mod pages;
mod theme;

use std::borrow::Cow;
use std::cell::RefCell;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use gpui::prelude::*;
use gpui::Focusable as _;
use gpui::{
    AnyElement, App, AssetSource, Bounds, ClickEvent, ClipboardItem, Context, Entity, KeyDownEvent, PathPromptOptions,
    ScrollHandle, SharedString, Subscription, TitlebarOptions, WeakEntity, Window, WindowBackgroundAppearance, WindowBounds,
    WindowOptions, div, point, px, size,
};
use gpui_component::input::{InputEvent, InputState, TextareaState};

use api::{ArchivedSession, Health, Prefs, Terms};
use theme::{Pal, col, ic, icon, label, pal, row};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Page { Live, Library, Glossary, Translate, Ocr, Settings }

const NAV: [(Page, &str, &str, &str); 5] = [
    (Page::Live, "Live Session", "Live", ic::WAVE),
    (Page::Library, "Library", "Library", ic::LIBRARY),
    (Page::Glossary, "Glossary", "Glossary", ic::BOOK),
    (Page::Translate, "Translate", "Translate", ic::TRANSLATE),
    (Page::Ocr, "OCR", "OCR", ic::SCAN),
];

/// Translation languages (code, English name, own name): display picker, target chips, names.
pub const DISPLAY: [(&str, &str, &str); 5] = [("vi", "Vietnamese", "Tiếng Việt"), ("en", "English", "English"), ("zh", "Chinese", "中文"),
    ("ko", "Korean", "한국어"), ("ja", "Japanese", "日本語")];

// ---------------- text fields ----------------

/// Text fields are gpui-component inputs; their text is mirrored into `State` on every change.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field { LiveQ, LibQ, GSrc, GTgt, TrText }

pub struct Inputs {
    pub live_q: Entity<InputState>,
    pub lib_q: Entity<InputState>,
    pub g_src: Entity<InputState>,
    pub g_tgt: Entity<InputState>,
    pub tr_text: Entity<TextareaState>,
}

fn field_mut(s: &mut State, f: Field) -> &mut String {
    match f {
        Field::LiveQ => &mut s.live.query,
        Field::LibQ => &mut s.lib.q,
        Field::GSrc => &mut s.gloss.src,
        Field::GTgt => &mut s.gloss.tgt,
        Field::TrText => &mut s.tr.text,
    }
}

// ---------------- effects + cross-thread updates ----------------

type Then<T> = Box<dyn FnOnce(&mut State, T, &mut Tx)>;

/// Side effects a handler asks for; the root view runs them with the window afterwards.
pub enum Fx {
    Copy(String),
    Top,
    Bottom,
    Focus(Field),
    Set(Field, String),
    Wake(Duration),
    Open { multiple: bool, then: Then<Vec<PathBuf>> },
    Save { name: String, then: Then<PathBuf> },
}

#[derive(Default)]
pub struct Tx { pub fx: Vec<Fx> }

impl Tx {
    pub fn copy(&mut self, s: impl Into<String>) { self.fx.push(Fx::Copy(s.into())); }
    pub fn scroll_top(&mut self) { self.fx.push(Fx::Top); }
    pub fn scroll_to_bottom(&mut self) { self.fx.push(Fx::Bottom); }
    pub fn focus(&mut self, f: Field) { self.fx.push(Fx::Focus(f)); }
    pub fn set(&mut self, f: Field, v: impl Into<String>) { self.fx.push(Fx::Set(f, v.into())); }
    pub fn wake_after(&mut self, d: Duration) { self.fx.push(Fx::Wake(d)); }
    pub fn open_files(&mut self, multiple: bool, then: impl FnOnce(&mut State, Vec<PathBuf>, &mut Tx) + 'static) {
        self.fx.push(Fx::Open { multiple, then: Box::new(then) });
    }
    pub fn save_file(&mut self, name: &str, then: impl FnOnce(&mut State, PathBuf, &mut Tx) + 'static) {
        self.fx.push(Fx::Save { name: name.into(), then: Box::new(then) });
    }
}

pub type Job = Box<dyn FnOnce(&mut State, &mut Tx) + Send>;

/// Lands work from other threads (sockets, backend probe, `bg`) on the UI thread.
#[derive(Clone)]
pub struct Handle(async_channel::Sender<Job>);
impl Handle {
    pub fn update(&self, f: impl FnOnce(&mut State, &mut Tx) + Send + 'static) { let _ = self.0.try_send(Box::new(f)); }
}

thread_local! { static ROOT: RefCell<Option<WeakEntity<ConfLive>>> = const { RefCell::new(None) }; }

/// Click handler that runs `f` on the app state, then the effects it queued.
pub fn act(f: impl Fn(&mut State, &mut Tx) + 'static) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
    move |_, window, cx| {
        cx.stop_propagation();
        with_state(window, cx, |s, tx| f(s, tx));
    }
}

pub fn with_state(window: &mut Window, cx: &mut App, f: impl FnOnce(&mut State, &mut Tx)) {
    let Some(root) = ROOT.with(|r| r.borrow().clone()) else { return };
    let _ = root.update(cx, |r, cx| {
        let mut tx = Tx::default();
        f(&mut r.s, &mut tx);
        r.apply(tx, window, cx);
        cx.notify();
    });
}

// ---------------- state ----------------

pub struct State {
    pub page: Page,
    pub prefs: Prefs,
    pub status: String,
    pub health: Option<Health>,
    pub targets: Vec<String>,
    pub src_choice: String,
    pub denoise: bool,
    pub mics: Vec<(String, String)>,
    pub terms: Terms,
    pub archive: Vec<ArchivedSession>,
    pub live: live::Live,
    pub lib: pages::Library,
    pub gloss: pages::Glossary,
    pub tr: pages::Translate,
    pub ocr: ocr::Ocr,
    pub say: pages::Say,
    pub handle: Option<Handle>,
    pub menu: Option<pages::Menu>,
    pub ws: ScrollHandle,
    pub inputs: Option<Inputs>,
    pub reduce_motion: bool,
}

impl Default for State {
    fn default() -> Self {
        State {
            page: Page::Live,
            prefs: Prefs::default(),
            status: "Starting…".into(),
            health: None,
            targets: vec!["vi".into(), "en".into(), "zh".into()],
            src_choice: "auto".into(),
            denoise: false,
            mics: vec![],
            terms: Terms::new(),
            archive: vec![],
            live: live::Live::default(),
            lib: pages::Library::default(),
            gloss: pages::Glossary::default(),
            tr: pages::Translate::default(),
            ocr: ocr::Ocr::default(),
            say: pages::Say::default(),
            handle: None,
            menu: None,
            ws: ScrollHandle::new(),
            inputs: None,
            reduce_motion: false,
        }
    }
}

impl State {
    pub fn dark(&self) -> bool { self.prefs.dark.unwrap_or(false) }
    pub fn pal(&self) -> Pal { pal(self.dark()) }
    pub fn display(&self) -> &str { &self.prefs.display_lang }

    /// Run blocking work off the UI thread, then land its result on it.
    pub fn bg<T: Send + 'static>(&self, work: impl FnOnce() -> T + Send + 'static,
        done: impl FnOnce(&mut State, T, &mut Tx) + Send + 'static) {
        let Some(h) = self.handle.clone() else { return }; // demo scenes and tests: no backend
        std::thread::spawn(move || {
            let r = work();
            h.update(move |s, tx| done(s, r, tx));
        });
    }

    // Writes go off the UI thread; demo scenes and tests (no handle) never touch the real store.
    pub fn save_prefs(&self) { if self.handle.is_some() { let p = self.prefs.clone(); std::thread::spawn(move || api::save(api::PREFS, &p)); } }
    pub fn save_terms(&self) { if self.handle.is_some() { let t = self.terms.clone(); std::thread::spawn(move || api::save(api::GLOSSARY, &t)); } }
    pub fn save_archive(&self) { if self.handle.is_some() { let a = self.archive.clone(); std::thread::spawn(move || api::save(api::ARCHIVE, &a)); } }

    pub fn go(&mut self, page: Page, tx: &mut Tx) {
        self.page = page;
        self.lib.open = None;
        self.menu = None;
        if page == Page::Settings { pages::refresh_health(self); }
        tx.scroll_top();
    }
}

// ---------------- root view ----------------

pub struct ConfLive {
    pub s: State,
    t0: Instant,
    last_off: f32,
    _subs: Vec<Subscription>,
}

impl ConfLive {
    fn new(mut s: State, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mk = |hint: &str, window: &mut Window, cx: &mut Context<Self>| {
            let h = hint.to_string();
            cx.new(|cx| InputState::new(window, cx).placeholder(h))
        };
        let inputs = Inputs {
            live_q: mk("Search", window, cx),
            lib_q: mk("Search all sessions", window, cx),
            g_src: mk("Term as spoken", window, cx),
            g_tgt: mk("Preferred translation", window, cx),
            tr_text: cx.new(|cx| TextareaState::new(window, cx).placeholder("Type or paste text of any length…")),
        };
        let mut subs = vec![];
        for (e, f) in [(&inputs.live_q, Field::LiveQ), (&inputs.lib_q, Field::LibQ), (&inputs.g_src, Field::GSrc), (&inputs.g_tgt, Field::GTgt)] {
            subs.push(cx.subscribe_in(e, window, move |this: &mut Self, st: &Entity<InputState>, ev: &InputEvent, window, cx| {
                match ev {
                    InputEvent::Change => { *field_mut(&mut this.s, f) = st.read(cx).value().to_string(); cx.notify(); }
                    InputEvent::PressEnter { .. } if matches!(f, Field::GSrc | Field::GTgt) => {
                        let mut tx = Tx::default();
                        pages::add_term(&mut this.s, &mut tx);
                        this.apply(tx, window, cx);
                        cx.notify();
                    }
                    _ => {}
                }
            }));
        }
        subs.push(cx.subscribe_in(&inputs.tr_text, window, |this: &mut Self, st: &Entity<TextareaState>, ev: &InputEvent, window, cx| {
            match ev {
                InputEvent::Change => { this.s.tr.text = st.read(cx).value().to_string(); cx.notify(); }
                // Return translates, Shift-Return keeps the new line (Spec: Translate lead)
                InputEvent::PressEnter { shift: false, .. } => {
                    let trimmed = this.s.tr.text.trim_end_matches(['\n', '\r']).to_string();
                    let mut tx = Tx::default();
                    if trimmed != this.s.tr.text { tx.set(Field::TrText, trimmed.clone()); this.s.tr.text = trimmed; }
                    pages::run_translate(&mut this.s, &mut tx);
                    this.apply(tx, window, cx);
                    cx.notify();
                }
                _ => {}
            }
        }));
        // demo scenes may have filled fields before the inputs existed
        let pre: Vec<(Field, String)> = [Field::LiveQ, Field::LibQ, Field::GSrc, Field::GTgt, Field::TrText]
            .into_iter().map(|f| (f, field_mut(&mut s, f).clone())).filter(|(_, v)| !v.is_empty()).collect();
        s.inputs = Some(inputs);
        let mut me = ConfLive { s, t0: Instant::now(), last_off: 0.0, _subs: subs };
        let tx = Tx { fx: pre.into_iter().map(|(f, v)| Fx::Set(f, v)).collect() };
        me.apply(tx, window, cx);
        me
    }

    /// Run the effects handlers queued.
    pub fn apply(&mut self, tx: Tx, window: &mut Window, cx: &mut Context<Self>) {
        for fx in tx.fx {
            match fx {
                Fx::Copy(t) => cx.write_to_clipboard(ClipboardItem::new_string(t)),
                Fx::Top => self.s.ws.set_offset(point(px(0.0), px(0.0))),
                Fx::Bottom => self.s.ws.scroll_to_bottom(),
                Fx::Wake(d) => cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(d).await;
                    let _ = this.update(cx, |_, cx| cx.notify());
                }).detach(),
                Fx::Focus(f) | Fx::Set(f, _) if self.s.inputs.is_none() => { let _ = f; }
                Fx::Focus(f) => {
                    let i = self.s.inputs.as_ref().unwrap();
                    match f {
                        Field::LiveQ => i.live_q.update(cx, |st, cx| st.focus(window, cx)),
                        Field::LibQ => i.lib_q.update(cx, |st, cx| st.focus(window, cx)),
                        Field::GSrc => i.g_src.update(cx, |st, cx| st.focus(window, cx)),
                        Field::GTgt => i.g_tgt.update(cx, |st, cx| st.focus(window, cx)),
                        Field::TrText => i.tr_text.update(cx, |st, cx| st.focus(window, cx)),
                    }
                }
                Fx::Set(f, v) => {
                    *field_mut(&mut self.s, f) = v.clone();
                    let i = self.s.inputs.as_ref().unwrap();
                    let i = (i.live_q.clone(), i.lib_q.clone(), i.g_src.clone(), i.g_tgt.clone(), i.tr_text.clone());
                    match f {
                        Field::LiveQ => i.0.update(cx, |st, cx| st.set_value(v, window, cx)),
                        Field::LibQ => i.1.update(cx, |st, cx| st.set_value(v, window, cx)),
                        Field::GSrc => i.2.update(cx, |st, cx| st.set_value(v, window, cx)),
                        Field::GTgt => i.3.update(cx, |st, cx| st.set_value(v, window, cx)),
                        Field::TrText => i.4.update(cx, |st, cx| st.set_value(v, window, cx)),
                    }
                }
                Fx::Open { multiple, then } => {
                    let rx = cx.prompt_for_paths(PathPromptOptions { files: true, directories: false, multiple, prompt: None });
                    cx.spawn_in(window, async move |this, cx| {
                        if let Ok(Ok(Some(paths))) = rx.await {
                            let _ = this.update_in(cx, |r, window, cx| {
                                let mut tx = Tx::default();
                                then(&mut r.s, paths, &mut tx);
                                r.apply(tx, window, cx);
                                cx.notify();
                            });
                        }
                    }).detach();
                }
                Fx::Save { name, then } => {
                    let dir = std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("Documents")).unwrap_or_default();
                    let rx = cx.prompt_for_new_path(&dir, Some(&name));
                    cx.spawn_in(window, async move |this, cx| {
                        if let Ok(Ok(Some(path))) = rx.await {
                            let _ = this.update_in(cx, |r, window, cx| {
                                let mut tx = Tx::default();
                                then(&mut r.s, path, &mut tx);
                                r.apply(tx, window, cx);
                                cx.notify();
                            });
                        }
                    }).detach();
                }
            }
        }
    }

    /// 80 ms: session clock, level, watchdog, timeouts, and the workspace scroll position.
    fn tick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mut tx = Tx::default();
        let now = self.t0.elapsed().as_secs_f64();
        let mut changed = live::tick(&mut self.s, now, &mut tx);
        changed |= self.scroll_state();
        if !tx.fx.is_empty() { self.apply(tx, window, cx); changed = true; }
        if changed || self.s.live.now - self.s.live.copied_at < 2.0 || self.s.say.copied_at > self.s.live.now - 2.0 { cx.notify(); }
    }

    /// Compact record bar after 220 px of scroll, "Jump to live" when 160 px from the bottom;
    /// scrolling up while live stops following the newest row.
    fn scroll_state(&mut self) -> bool {
        let s = &mut self.s;
        let off = -f32::from(s.ws.offset().y);
        let max = f32::from(s.ws.max_offset().y);
        let live_page = s.page == Page::Live;
        let user_moved = (off - self.last_off).abs() > 1.0;
        let far = live_page && max - off > 160.0;
        if live_page && s.live.live && s.live.follow && far && user_moved { s.live.follow = false; }
        if live_page && s.live.follow && max - off > 1.0 { s.ws.scroll_to_bottom(); }
        self.last_off = -f32::from(s.ws.offset().y);
        let stuck = live_page && off > 220.0;
        let changed = stuck != s.live.stuck || far != s.live.far;
        s.live.stuck = stuck;
        s.live.far = far && !s.live.follow;
        changed
    }

    fn on_key(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let k = &ev.keystroke;
        let mut tx = Tx::default();
        let s = &mut self.s;
        let typing = s.inputs.as_ref().is_some_and(|i| {
            i.live_q.read(cx).focus_handle(cx).is_focused(window) || i.lib_q.read(cx).focus_handle(cx).is_focused(window)
                || i.g_src.read(cx).focus_handle(cx).is_focused(window) || i.g_tgt.read(cx).focus_handle(cx).is_focused(window)
                || i.tr_text.read(cx).focus_handle(cx).is_focused(window)
        });
        let handled = if k.modifiers.control || k.modifiers.platform {
            match k.key.as_str() {
                "1" => { s.go(Page::Live, &mut tx); true }
                "2" => { s.go(Page::Library, &mut tx); true }
                "3" => { s.go(Page::Glossary, &mut tx); true }
                "4" => { s.go(Page::Translate, &mut tx); true }
                "5" => { s.go(Page::Ocr, &mut tx); true }
                "," => { s.go(Page::Settings, &mut tx); true }
                "n" => { live::new_session(s, &mut tx); true }
                "." => { live::stop(s, &mut tx); true }
                "f" => match s.page {
                    Page::Live => { tx.focus(Field::LiveQ); true }
                    Page::Library => { tx.focus(Field::LibQ); true }
                    _ => false,
                },
                _ => false,
            }
        } else {
            match k.key.as_str() {
                "space" if s.page == Page::Live && !typing => { live::toggle_pause(s, &mut tx); true }
                "escape" if s.menu.is_some() => { s.menu = None; true }
                "escape" if s.lib.open.is_some() => { s.lib.open = None; true }
                k if s.page == Page::Ocr && !typing => ocr::key(s, k),
                _ => false,
            }
        };
        if handled {
            cx.stop_propagation();
            self.apply(tx, window, cx);
            cx.notify();
        }
    }
}

impl Render for ConfLive {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = &self.s;
        let p = s.pal();
        theme::set_reduce(s.reduce_motion);
        let side_w = if s.prefs.nav_mini { 76.0 } else { 236.0 };
        let _ = window;
        div().id("root").size_full().relative().font_family("Inter").bg(p.window).text_color(p.text)
            .on_key_down(cx.listener(Self::on_key))
            .child(row().size_full().items_start()
                .child(div().w(px(side_w + 10.0)).h_full().flex_none().p(px(10.0)).pr(px(0.0)).child(sidebar(s, &p)))
                .child(col().flex_1().min_w_0().h_full()
                    .child(toolbar(s, &p))
                    .child(workspace(s, &p))))
            .children(live::floating(s, &p))
            .child(pages::menu_layer(s, &p))
    }
}

// ---------------- shell ----------------

fn sidebar(s: &State, p: &Pal) -> AnyElement {
    let mini = s.prefs.nav_mini;
    let item = |page: Page, name: &'static str, short: &'static str, glyph: &'static str| {
        let on = s.page == page;
        let fg = if on { p.on_primary } else { p.text };
        let mut b = if mini { col().w(px(60.0)).h(px(52.0)).gap(px(3.0)).items_center().justify_center().rounded(px(12.0)) }
            else { row().w_full().h(px(36.0)).px(px(12.0)).gap(px(10.0)).rounded_full() };
        if on { b = b.bg(p.primary); }
        b = b.child(icon(glyph, 20.0, fg));
        b = if mini { b.child(label(short, theme::t(10.0, 500.0), fg)) }
            else { b.child(label(name, theme::t(13.0, if on { 600.0 } else { 500.0 }), fg).flex_1()) };
        if page == Page::Live && s.live.live { b = b.child(div().size(px(8.0)).rounded_full().bg(p.red)); }
        let h = p.hover;
        let b = theme::pressable(p, b, SharedString::from(format!("nav-{name}")), move |s, tx| s.go(page, tx));
        if on { b } else { b.hover(move |st| st.bg(h)) }
    };

    let h = p.hover;
    let toggle = theme::pressable(p, div().size(px(32.0)).flex_none().rounded(px(9.0)).flex().items_center().justify_center()
        .child(if mini { theme::logo(p, 30.0).into_any_element() } else { icon(ic::MENU, 20.0, p.text).into_any_element() }),
        "nav-toggle", |s, _| { s.prefs.nav_mini = !s.prefs.nav_mini; s.save_prefs(); })
        .hover(move |st| st.bg(h)).tooltip(theme::tooltip(if mini { "Expand menu" } else { "Collapse menu" }.into()));
    let mut brand = row().w_full().h(px(32.0)).gap(px(10.0)).child(toggle);
    if !mini { brand = brand.child(theme::logo(p, 24.0)).child(label("ConfLive", theme::TITLE, p.text)); }

    let (ph, pp) = (p.primary_hover, p.primary_press);
    let mut ns = row().w(px(if mini { 52.0 } else { 210.0 })).h(px(36.0)).gap(px(6.0)).justify_center().rounded_full().bg(p.primary)
        .child(icon(ic::PLUS, 16.0, p.on_primary));
    if !mini { ns = ns.child(label("New Session", theme::t(13.0, 600.0), p.on_primary)); }
    let new_session = theme::pressable(p, ns, "new-session", live::new_session)
        .hover(move |st| st.bg(ph)).active(move |st| st.bg(pp)).tooltip(theme::tooltip("New Session (Ctrl+N)".into()));

    let mut nav = col().w_full().gap(px(4.0)).items_center();
    if !mini { nav = nav.child(div().w_full().px(px(12.0)).pt(px(6.0)).pb(px(4.0)).child(theme::kicker(p, "Workspace"))); }
    for (page, name, short, glyph) in NAV { nav = nav.child(item(page, name, short, glyph)); }

    col().size_full().p(px(if mini { 8.0 } else { 13.0 })).gap(px(14.0)).items_center()
        .bg(p.sidebar).border_1().border_color(p.sidebar_stroke).rounded(px(20.0))
        .shadow(theme::shadow(8.0, 32.0, if p.dark { 0.35 } else { 0.08 }))
        .child(brand).child(new_session).child(nav)
        .child(div().flex_1())
        .child(item(Page::Settings, "Settings", "Settings", ic::SETTINGS))
        .into_any_element()
}

fn toolbar(s: &State, p: &Pal) -> AnyElement {
    let title = match s.page {
        Page::Live => "Live Session", Page::Library => "Library", Page::Glossary => "Glossary",
        Page::Translate => "Translate", Page::Ocr => "OCR", Page::Settings => "Settings",
    };
    let dot = if s.live.live && !s.live.paused { p.red } else { p.primary };
    row().w_full().h(px(60.0)).flex_none().px(px(28.0)).gap(px(10.0))
        .child(col().flex_1().min_w_0().gap(px(4.0))
            .child(label(title, theme::TITLE, p.text))
            .child(row().gap(px(6.0)).min_w_0()
                .child(div().size(px(6.0)).flex_none().rounded_full().bg(dot))
                .child(label(s.status.clone(), theme::SMALL, p.text2).truncate())))
        .child(theme::segmented(p, "display", &DISPLAY.map(|(c, _, n)| (c, n)), s.display(), |s, code, _| {
            s.prefs.display_lang = code.to_string();
            if !s.targets.iter().any(|t| t == code) { s.targets.push(code.into()); } // shown first = translated
            s.save_prefs();
            live::push_config(s);
        }))
        .child(theme::round(p, "theme", if p.dark { ic::SUN } else { ic::MOON }, 32.0,
            if p.dark { "Switch to light mode" } else { "Switch to dark mode" }, true, true,
            |s, _| { s.prefs.dark = Some(!s.dark()); s.save_prefs(); }))
        .into_any_element()
}

fn workspace(s: &State, p: &Pal) -> AnyElement {
    let page = match s.page {
        Page::Live => live::view(s, p),
        Page::Library => pages::library(s, p),
        Page::Glossary => pages::glossary(s, p),
        Page::Translate => pages::translate(s, p),
        Page::Ocr => ocr::view(s, p),
        Page::Settings => pages::settings(s, p),
    };
    div().id("ws").w_full().flex_1().min_h_0().overflow_y_scroll().track_scroll(&s.ws)
        .child(col().w_full().px(px(28.0)).pt(px(6.0)).pb(px(28.0)).gap(px(16.0))
            .child(theme::fade_in(page, SharedString::from(format!("page-{:?}", s.page)), s.reduce_motion, theme::ENTER)))
        .into_any_element()
}

// ---------------- assets, boot ----------------

/// Icons are generated SVGs (`ic/<name>.svg`); everything else is not ours.
struct Assets;
impl AssetSource for Assets {
    fn load(&self, path: &str) -> gpui::Result<Option<Cow<'static, [u8]>>> {
        Ok(path.strip_prefix("ic/").and_then(|n| n.strip_suffix(".svg")).and_then(ic::svg).map(|s| Cow::Owned(s.into_bytes())))
    }
    fn list(&self, _: &str) -> gpui::Result<Vec<SharedString>> { Ok(vec![]) }
}

fn boot(s: &mut State) {
    s.prefs = api::load(api::PREFS);
    if s.prefs.display_lang.is_empty() { s.prefs.display_lang = "en".into(); }
    s.reduce_motion = !s.prefs.motion;
    s.terms = api::load(api::GLOSSARY);
    s.archive = api::load_archive();
    s.live.mic_id = s.prefs.mic.clone();
}

/// Demo scenes (Figma frames) for screenshots: no backend, no store writes.
const SCENES: &[(&str, fn(&mut State))] = &[
    ("live", |s| live::demo(s, false)),
    ("live-dark", |s| { s.prefs.dark = Some(true); live::demo(s, false) }),
    ("live-mini", |s| { s.prefs.nav_mini = true; live::demo(s, true) }),
    ("library", |s| { pages::demo_archive(s); s.page = Page::Library }),
    ("library-empty", |s| s.page = Page::Library),
    ("library-detail", |s| { pages::demo_archive(s); s.page = Page::Library; s.lib.open = Some(s.archive[0].id.clone()); s.lib.q = "latency".into() }),
    ("glossary", |s| { pages::demo_terms(s); s.page = Page::Glossary }),
    ("translate", |s| { pages::demo_terms(s); pages::demo_translate(s); s.page = Page::Translate }),
    ("ocr", |s| s.page = Page::Ocr),
    ("ocr-results", |s| { ocr::demo(s); s.page = Page::Ocr }),
    ("settings", |s| { pages::demo_health(s); s.page = Page::Settings }),
    ("settings-dark", |s| { s.prefs.dark = Some(true); pages::demo_health(s); s.page = Page::Settings }),
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scene = args.iter().position(|a| a == "--scene").and_then(|i| args.get(i + 1)).cloned();
    if args.iter().any(|a| a == "--list-scenes") { for (n, _) in SCENES { println!("{n}"); } return; }

    gpui_platform::application().with_assets(Assets).run(move |cx: &mut App| {
        gpui_component::init(cx);
        cx.text_system().add_fonts(vec![
            Cow::Borrowed(include_bytes!("../assets/fonts/Inter-Regular.ttf").as_slice()),
            Cow::Borrowed(include_bytes!("../assets/fonts/Inter-Medium.ttf").as_slice()),
            Cow::Borrowed(include_bytes!("../assets/fonts/Inter-SemiBold.ttf").as_slice()),
        ]).ok();

        let mut s = State::default();
        let (tx, rx) = async_channel::unbounded::<Job>();
        match &scene {
            Some(name) => match SCENES.iter().find(|(n, _)| n == name) {
                Some((_, f)) => { s.prefs.display_lang = "en".into(); s.status = "Ready.".into(); f(&mut s); }
                None => { eprintln!("unknown scene {name}; try --list-scenes"); cx.quit(); return; }
            },
            None => { boot(&mut s); s.handle = Some(Handle(tx)); }
        }
        if s.prefs.dark.is_none() { s.prefs.dark = Some(false); }

        let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
        let opts = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(980.0), px(640.0))),
            titlebar: Some(TitlebarOptions { title: Some("ConfLive".into()), ..Default::default() }),
            window_background: WindowBackgroundAppearance::MicaBackdrop,
            ..Default::default()
        };
        cx.open_window(opts, move |window, cx| {
            let view = cx.new(|cx| ConfLive::new(s, window, cx));
            ROOT.with(|r| *r.borrow_mut() = Some(view.downgrade()));
            let handle = view.read(cx).s.handle.clone();
            // cross-thread updates
            view.update(cx, |_, cx| {
                cx.spawn_in(window, async move |this, cx| {
                    while let Ok(job) = rx.recv().await {
                        if this.update_in(cx, |r, window, cx| {
                            let mut tx = Tx::default();
                            job(&mut r.s, &mut tx);
                            r.apply(tx, window, cx);
                            cx.notify();
                        }).is_err() { break; }
                    }
                }).detach();
                // 80 ms tick
                cx.spawn_in(window, async move |this, cx| loop {
                    cx.background_executor().timer(Duration::from_millis(80)).await;
                    if this.update_in(cx, |r, window, cx| r.tick(window, cx)).is_err() { break; }
                }).detach();
                // slow work after the window is up: mic list, backend spawn + health, warmup
                if let Some(h) = handle {
                    std::thread::spawn(move || {
                        let mics = audio::list_inputs();
                        h.update(move |s, _| s.mics = mics);
                        backend::ensure(&h);
                    });
                }
            });
            window.on_window_should_close(cx, |_, cx| {
                if let Some(root) = ROOT.with(|r| r.borrow().clone()) {
                    let _ = root.update(cx, |r, _| live::flush_on_quit(&mut r.s));
                }
                true
            });
            cx.new(|cx| gpui_component::Root::new(view, window, cx))
        }).detach_and_log_err(cx);
        cx.activate(true);
        cx.on_window_closed(|cx, _| { if cx.windows().is_empty() { cx.quit(); } }).detach();
    });
    backend::kill();
}
