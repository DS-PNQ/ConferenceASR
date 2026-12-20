//! Live Session (Figma frames 02/03): socket + mic lifecycle, row upserts, token-streamed
//! translations, archive on stop, and the page: heading, recording stage, transcript, session panel,
//! plus the compact record bar and "Jump to live" that float over the workspace.

use std::collections::{BTreeMap, HashMap};

use gpui::prelude::*;
use gpui::AnimationExt as _;
use gpui::{AnyElement, SharedString, div, px};
use gpui_component::input::Input;

use crate::api::{self, ArchivedSession, ArchivedUtterance, LiveSocket, Partial, Timings, Utterance, WsEvent};
use crate::audio::Mic;
use crate::theme::{self, Pal, clock, col, ic, icon, label, para, row};
use crate::{Page, State, Tx};

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub id: u64,
    pub at: f64,
    pub speaker: String,
    pub text: String,
    pub translations: BTreeMap<String, String>,
    pub timings: Option<Timings>,
    pub pending: bool,
}

#[derive(Default, PartialEq, Clone, Copy, Debug)]
enum Phase {
    #[default]
    Idle,
    /// stream_start sent; the mic opens on stream_started (the server loads ASR first)
    Starting { since: f64 },
    Live,
    /// stream_stop sent; the server finalizes the open segment and drains MT (up to 300 s)
    Stopping { since: f64 },
}

pub struct Live {
    pub rows: Vec<Row>,
    pub partial: Option<Partial>,
    pub tok: Option<(u64, String)>,
    tok_acc: HashMap<u64, String>,
    pub live: bool,
    pub paused: bool,
    pub elapsed: f64,
    last_tick: Option<f64>,
    pub level: f32,
    socket: Option<LiveSocket>,
    mic: Option<Mic>,
    pub mic_id: Option<String>,
    pub mic_label: String,
    anchor: Option<f64>,
    saved: usize,
    pub selected: Option<u64>,
    pub show_tr: bool,
    pub query: String,
    pub follow: bool,
    pub far: bool,
    pub stuck: bool,
    pub copied_at: f64,
    socket_gen: u64,
    phase: Phase,
    restarts: u32,
    last_watch: f64,
    reconnect_at: Option<f64>,
    pub now: f64,
}

impl Default for Live {
    fn default() -> Self {
        Live {
            rows: vec![], partial: None, tok: None, tok_acc: HashMap::new(), live: false, paused: false, elapsed: 0.0,
            last_tick: None, level: 0.0, socket: None, mic: None, mic_id: None, mic_label: String::new(), anchor: None,
            saved: 0, selected: None, show_tr: true, query: String::new(), follow: true, far: false, stuck: false,
            copied_at: -10.0, socket_gen: 0, phase: Phase::Idle, restarts: 0, last_watch: 0.0, reconnect_at: None, now: 0.0,
        }
    }
}

fn epoch() -> f64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0) }

pub fn speaker_name(sp: &str) -> String {
    match sp.chars().filter(char::is_ascii_digit).collect::<String>().parse::<u32>() {
        Ok(n) => format!("Speaker {n:02}"),
        Err(_) if sp.is_empty() => "Speaker".into(),
        Err(_) => sp.to_string(),
    }
}
pub fn speaker_idx(sp: &str) -> usize {
    sp.chars().filter(char::is_ascii_digit).collect::<String>().parse::<usize>().map(|n| n.saturating_sub(1)).unwrap_or(0)
}
fn initials(sp: &str) -> String {
    sp.chars().filter(char::is_ascii_digit).collect::<String>().parse::<u32>().map(|n| format!("S{n}")).unwrap_or_else(|_| "S?".into())
}

pub fn fmt_latency(t: &Option<Timings>) -> Option<String> {
    let t = t.as_ref()?;
    let f = |ms: f64| if ms >= 1000.0 { format!("{:.1}s", ms / 1000.0) } else { format!("{}ms", ms.round()) };
    Some(format!("asr {} · mt {} · diar {} · e2e {}", f(t.asr_ms), f(t.mt_ms), f(t.diar_ms), f(t.total_ms)))
}

/// Display language first, then the rest in backend order; a streaming text overlays the display language.
pub fn ordered(tr: &BTreeMap<String, String>, display: &str, tok: Option<&str>) -> Vec<(String, String, bool)> {
    let mut v: Vec<(String, String, bool)> = tr.iter().map(|(k, t)| (k.clone(), t.clone(), false)).collect();
    if let Some(t) = tok {
        match v.iter_mut().find(|(k, ..)| k == display) {
            Some(e) => { e.1 = t.to_string(); e.2 = true; }
            None => v.push((display.to_string(), t.to_string(), true)),
        }
    }
    v.sort_by_key(|(k, ..)| k != display);
    v
}

// ---------------- socket + mic lifecycle ----------------

fn connect(s: &mut State) -> Result<(), String> {
    s.live.socket_gen += 1;
    let generation = s.live.socket_gen;
    let Some(h) = s.handle.clone() else { return Err("no backend in headless mode".into()) };
    let sock = LiveSocket::connect(move |ev| h.update(move |s, tx| on_event(s, generation, ev, tx)))?;
    let src = (s.src_choice != "auto").then_some(s.src_choice.as_str());
    sock.start(&s.targets, src, s.denoise, &s.terms, &s.prefs.display_lang, s.live.live);
    s.live.socket = Some(sock);
    Ok(())
}

fn open_mic(s: &mut State) -> bool {
    s.live.mic = None;
    let Some(out) = s.live.socket.as_ref().map(LiveSocket::sender) else { return false };
    match Mic::open(s.live.mic_id.as_deref(), out) {
        Ok(m) => { s.live.mic_label = m.label.clone(); s.live.mic = Some(m); true }
        Err(e) => { s.status = format!("Microphone failed: {e}"); false }
    }
}

pub fn start(s: &mut State, tx: &mut Tx) {
    if s.live.phase != Phase::Idle { return; }
    s.status = "Opening microphone…".into();
    if let Err(e) = connect(s) { s.status = format!("Could not reach backend: {e}"); return; }
    s.status = "Starting models — warming up…".into();
    s.live.phase = Phase::Starting { since: s.live.now };
    tx.wake_after(std::time::Duration::from_millis(500));
}

fn on_event(s: &mut State, generation: u64, ev: WsEvent, tx: &mut Tx) {
    if generation != s.live.socket_gen { return; } // a socket we already replaced
    let l = &mut s.live;
    match ev {
        WsEvent::Started => match l.phase {
            Phase::Starting { .. } => {
                l.anchor = Some(epoch());
                if !open_mic(s) { drop_socket(s); return; }
                let l = &mut s.live;
                l.phase = Phase::Live;
                l.live = true;
                l.paused = false;
                l.partial = None;
                l.follow = true;
                l.restarts = 0;
                l.last_tick = None;
                s.status = "Recording — speak in vi / en / zh.".into();
                tx.scroll_to_bottom();
                tx.wake_after(std::time::Duration::from_millis(80));
            }
            Phase::Live => {
                // reconnected: a fresh server session, same transcript; re-aim the mic at it
                if open_mic(s) { s.status = "Reconnected — listening.".into(); }
            }
            _ => {}
        },
        WsEvent::Partial(p) => l.partial = Some(p),
        WsEvent::Tok { id, tgt, seq, delta } => {
            if tgt != s.prefs.display_lang { return; } // the full translations land with the utterance
            let acc = l.tok_acc.entry(id).or_default();
            if seq == 0 { acc.clear(); } // a new translation of this segment
            acc.push_str(&delta);
            l.tok = Some((id, acc.clone()));
        }
        WsEvent::Utterance(u) => {
            if l.partial.as_ref().is_some_and(|p| p.id == u.id) { l.partial = None; }
            l.tok_acc.remove(&u.id);
            if l.tok.as_ref().is_some_and(|t| t.0 == u.id) { l.tok = None; }
            append(l, u);
        }
        WsEvent::Stopped => if matches!(l.phase, Phase::Stopping { .. }) { finish_stop(s) },
        WsEvent::Error(e) => s.status = format!("Error: {e}"),
        WsEvent::Closed => match l.phase {
            Phase::Stopping { .. } => finish_stop(s),
            Phase::Live => reconnect(s),
            Phase::Starting { .. } => { drop_socket(s); s.status = "Backend closed the connection while starting.".into(); }
            Phase::Idle => {}
        },
    }
}

fn append(l: &mut Live, u: Utterance) {
    let anchor = *l.anchor.get_or_insert(u.start);
    let row = Row { id: u.id, at: (u.start - anchor).max(0.0), speaker: u.speaker, text: u.text,
        translations: u.translations, timings: u.timings, pending: u.pending };
    // upsert by id: the server sends each segment twice (ASR text, then translations)
    match l.rows.iter_mut().find(|r| r.id == row.id) {
        Some(r) => *r = row,
        None => l.rows.push(row),
    }
    l.selected = Some(u.id);
}

fn reconnect(s: &mut State) {
    s.live.mic = None; // its sender points at the dead socket
    s.status = "Connection lost — reconnecting…".into();
    if connect(s).is_err() { s.live.reconnect_at = Some(s.live.now + 3.0); }
}

fn drop_socket(s: &mut State) {
    s.live.socket_gen += 1;
    s.live.socket = None;
    s.live.mic = None;
    s.live.phase = Phase::Idle;
}

pub fn toggle_pause(s: &mut State, tx: &mut Tx) {
    if !s.live.live { start(s, tx); return; }
    let next = !s.live.paused;
    if let Some(m) = &s.live.mic { m.set_paused(next); }
    if next { if let Some(k) = &s.live.socket { k.flush(); } }
    s.live.paused = next;
    s.live.last_tick = None;
    s.status = if next { "Paused — resume to continue the same session." } else { "Listening — streaming ASR + translation." }.into();
}

pub fn stop(s: &mut State, _: &mut Tx) {
    if !s.live.live { return; }
    s.live.mic = None;
    s.live.live = false;
    s.live.paused = false;
    s.status = "Finishing last segment and translations…".into();
    match &s.live.socket {
        Some(k) => { k.stop(); s.live.phase = Phase::Stopping { since: s.live.now }; }
        None => finish_stop(s),
    }
}

fn finish_stop(s: &mut State) {
    drop_socket(s);
    archive_delta(s, "Live session");
    s.live.partial = None;
    s.status = "Stopped — session archived to Library.".into();
}

/// Archive only rows not archived yet, so stop / upload / new / quit never duplicate.
pub fn archive_delta(s: &mut State, label: &str) -> bool {
    let l = &mut s.live;
    if l.rows.len() <= l.saved { return false; }
    let fresh = &l.rows[l.saved..];
    let sess = ArchivedSession {
        id: format!("{}-{}", (epoch() * 1000.0) as u64, l.socket_gen),
        label: label.into(),
        started_at: l.anchor.unwrap_or_else(epoch) * 1000.0,
        seconds: l.elapsed,
        utterances: fresh.iter().map(|r| ArchivedUtterance { time: clock(r.at), speaker: speaker_name(&r.speaker), text: r.text.clone(),
            translations: r.translations.clone(), timings: r.timings.clone(), translation: None }).collect(),
    };
    l.saved = l.rows.len();
    s.archive.insert(0, sess);
    s.archive.truncate(api::ARCHIVE_MAX);
    s.save_archive();
    true
}

pub fn flush_on_quit(s: &mut State) {
    archive_delta(s, "Interrupted session");
    if s.handle.is_some() { api::save(api::ARCHIVE, &s.archive); } // synchronous: the process is about to end
}

pub fn new_session(s: &mut State, tx: &mut Tx) {
    if s.live.live { stop(s, tx); } else { archive_delta(s, "Live session"); }
    let l = &mut s.live;
    l.rows.clear();
    l.saved = 0;
    l.partial = None;
    l.selected = None;
    l.elapsed = 0.0;
    l.anchor = None;
    s.page = Page::Live;
    // a stop still draining keeps its socket until stream_stopped; record once it is done
    if s.live.phase == Phase::Idle { start(s, tx); }
}

pub fn push_config(s: &State) {
    if let (true, Some(k)) = (s.live.live, &s.live.socket) { k.config(&s.targets, &s.terms, &s.prefs.display_lang); }
}

pub fn switch_mic(s: &mut State) {
    if !s.live.live { return; }
    s.status = "Switching microphone…".into();
    if open_mic(s) {
        if let Some(m) = &s.live.mic { m.drop_next(0.5); }
        s.status = "Listening — streaming ASR + translation.".into();
    }
}

pub fn upload(s: &mut State, path: std::path::PathBuf) {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    s.status = format!("Transcribing {name}…");
    let (targets, src, denoise, terms) = (s.targets.clone(), s.src_choice.clone(), s.denoise, s.terms.clone());
    s.bg(move || api::transcribe(path, &targets, &src, denoise, &terms), move |s, r, _| match r {
        Ok(list) => {
            if s.live.anchor.is_none() { s.live.anchor = list.iter().map(|u| u.start).reduce(f64::min); }
            let n = list.len();
            for u in list { append(&mut s.live, u); }
            let saved = archive_delta(s, &format!("Upload · {name}"));
            s.status = if saved { format!("Done — {n} utterances, archived to Library.") } else { format!("Done — {n} utterances.") };
        }
        Err(e) => s.status = format!("Upload failed: {e}"),
    });
}

/// Poll hook: session clock, level meter (80 ms), mic watchdog (500 ms), retries, timeouts.
pub fn tick(s: &mut State, now: f64, tx: &mut Tx) -> bool {
    s.live.now = now;
    let mut changed = false;
    match s.live.phase {
        Phase::Starting { since } if now - since > 120.0 => {
            drop_socket(s);
            s.status = "Backend did not answer stream_start — is it still loading models? Try again.".into();
            return true;
        }
        Phase::Stopping { since } if now - since > 310.0 => { finish_stop(s); return true; }
        Phase::Starting { .. } | Phase::Stopping { .. } => tx.wake_after(std::time::Duration::from_millis(500)),
        _ => {}
    }
    if s.live.reconnect_at.is_some_and(|at| now >= at) {
        s.live.reconnect_at = None;
        if s.live.live { reconnect(s); }
        changed = true;
    }
    if !s.live.live { return changed; }
    // add real elapsed time, not +1 per tick: a throttled window would fall behind
    if !s.live.paused {
        if let Some(prev) = s.live.last_tick {
            let before = s.live.elapsed as u64;
            s.live.elapsed += now - prev;
            changed |= s.live.elapsed as u64 != before;
        }
        s.live.last_tick = Some(now);
    }
    let level = s.live.mic.as_ref().map_or(0.0, Mic::level);
    if (level - s.live.level).abs() > 0.01 { s.live.level = level; changed = true; }
    if now - s.live.last_watch >= 0.5 {
        s.live.last_watch = now;
        if let Some(m) = &s.live.mic {
            if m.dead.load(std::sync::atomic::Ordering::Relaxed) {
                s.status = "Microphone unplugged — session stopped, transcript kept.".into();
                stop(s, tx);
                return true;
            }
            // capture stall: frames stopped arriving -> rebuild the chain (twice at most)
            if !s.live.paused && m.idle_for() > 3.0 && s.live.restarts < 2 {
                s.live.restarts += 1;
                s.status = "Mic stalled — restarting capture…".into();
                if open_mic(s) { s.status = "Listening — streaming ASR + translation.".into(); }
                changed = true;
            }
        }
    }
    changed
}


// ---------------- view ----------------

fn visible<'a>(s: &'a State) -> Vec<&'a Row> {
    let q = s.live.query.to_lowercase();
    s.live.rows.iter().filter(|r| q.is_empty() || r.text.to_lowercase().contains(&q) || speaker_name(&r.speaker).to_lowercase().contains(&q)).collect()
}

pub fn view(s: &State, p: &Pal) -> AnyElement {
    let l = &s.live;
    let rows = visible(s);
    let speakers = l.rows.iter().map(|r| r.speaker.as_str()).collect::<std::collections::HashSet<_>>().len();
    let date = chrono::DateTime::from_timestamp(l.anchor.unwrap_or_else(epoch) as i64, 0)
        .map(|d| d.with_timezone(&chrono::Local).format("%A, %B %-d").to_string()).unwrap_or_default();
    let plural = |n: usize, w: &str| format!("{n} {w}{}", if n == 1 { "" } else { "s" });
    let copied = l.now - l.copied_at < 1.8;

    let heading = row().w_full().gap(px(16.0)).items_end()
        .child(col().flex_1().gap(px(6.0))
            .child(label("Conference session", theme::H1, p.text))
            .child(label(format!("{date} · {} · {}", plural(speakers, "speaker"), plural(rows.len(), "segment")), theme::LEAD, p.text2)))
        .child(row().gap(px(4.0))
            .child(theme::text_button(p, "copy-all", Some(if copied { ic::CHECK } else { ic::COPY }), if copied { "Copied" } else { "Copy" }, p.text,
                |s, tx| {
                    tx.copy(s.live.rows.iter().map(|r| format!("{}: {}", speaker_name(&r.speaker), r.text)).collect::<Vec<_>>().join("\n\n"));
                    s.live.copied_at = s.live.now;
                }))
            .child(theme::text_button(p, "upload", Some(ic::UPLOAD), "Upload", p.text, |_, tx| {
                tx.open_files(false, |s, paths, _| if let Some(path) = paths.into_iter().next() { upload(s, path) });
            }))
            .child(theme::text_button(p, "export", Some(ic::DOWNLOAD), "Export", p.text, |s, tx| {
                let body = export_text(s);
                tx.save_file("conference-transcript.txt", move |s, path, _| {
                    s.status = match std::fs::write(&path, &body) { Ok(()) => "Transcript exported.".into(), Err(e) => format!("Export failed: {e}") };
                });
            })));

    let toolbar = row().w_full().h(px(32.0)).gap(px(12.0))
        .child(row().flex_1().gap(px(8.0)).child(label("Transcript", theme::t(15.0, 600.0), p.text))
            .children(l.live.then(|| theme::badge("LIVE", p.live_bg, p.live_fg))))
        .child(row().gap(px(8.0)).child(label("Translations", theme::SMALL, p.text2))
            .child(theme::switch(p, "show-tr", l.show_tr, |s, _| s.live.show_tr = !s.live.show_tr)))
        .child(search_field(s, p, crate::Field::LiveQ, 200.0));

    let mut list = theme::card(p).flex_1().min_w_0().p(px(8.0)).gap(px(2.0));
    let reduce = s.reduce_motion;
    let n = rows.len();
    for (i, r) in rows.iter().enumerate() {
        let tok = l.tok.as_ref().filter(|t| t.0 == r.id).map(|t| t.1.as_str());
        // only the newest rows animate in (stagger 30 ms each, at most 8)
        let el = transcript_row(s, p, r, tok);
        list = list.child(if n - i <= 8 { theme::enter(el, SharedString::from(format!("in{}", r.id)), 0, reduce) } else { el.into_any_element() });
    }
    if let Some(pt) = l.partial.as_ref().filter(|pt| !pt.text.is_empty()) {
        list = list.child(live_caption(s, p, pt));
    }
    if rows.is_empty() && l.partial.is_none() {
        list = list.child(col().w_full().py(px(48.0)).gap(px(8.0)).items_center()
            .child(icon(ic::WAVE, 30.0, p.text3))
            .child(label(if l.live { "Listening…" } else { "No transcript yet" }, theme::t(15.0, 600.0), p.text))
            .child(label(if l.live { "Speak in Vietnamese, English or Chinese." } else { "Press Record, or Upload an audio file." }, theme::LEAD, p.text2)));
    }

    let stat = |v: String, k: &str| col().flex_1().flex_basis(px(0.0)).min_w_0().p(px(10.0)).gap(px(3.0)).rounded(px(10.0)).bg(p.tile)
        .child(label(v, theme::t(15.0, 600.0), p.text).truncate()).child(label(k.to_string(), theme::TECH, p.text2));
    let panel = theme::card(p).w(px(248.0)).flex_none().p(px(14.0)).gap(px(10.0))
        .child(theme::kicker(p, "Session"))
        .child(row().w_full().gap(px(8.0)).child(stat(clock(l.elapsed), "Duration")).child(stat(rows.len().to_string(), "Segments")))
        // Speakers is one number: narrow, so up to five target codes fit beside it
        .child(row().w_full().gap(px(8.0)).child(stat(speakers.to_string(), "Speakers").flex_none().w(px(76.0)))
            .child(stat(s.targets.iter().map(|t| t.to_uppercase()).collect::<Vec<_>>().join(" "), "Targets")));

    col().w_full().gap(px(16.0))
        .child(heading)
        .child(stage(s, p))
        .child(toolbar)
        .child(row().w_full().gap(px(16.0)).items_start().child(list).child(panel))
        .into_any_element()
}

/// Search box 32 tall: icon + borderless input.
pub fn search_field(s: &State, p: &Pal, f: crate::Field, w: f32) -> gpui::Div {
    let mut b = row().w(px(w)).h(px(32.0)).flex_none().px(px(10.0)).gap(px(7.0)).rounded(px(9.0)).bg(p.input).border_1().border_color(p.input_stroke)
        .child(icon(ic::SEARCH, 15.0, p.text3));
    if let Some(i) = &s.inputs {
        let e = match f { crate::Field::LiveQ => &i.live_q, crate::Field::LibQ => &i.lib_q, crate::Field::GSrc => &i.g_src, _ => &i.g_tgt };
        b = b.child(div().flex_1().min_w_0().text_size(px(12.5)).child(Input::new(e).appearance(false)));
    }
    b
}

fn stage(s: &State, p: &Pal) -> AnyElement {
    let l = &s.live;
    let active = l.live && !l.paused;
    let state_txt = if active { "Recording" } else if l.live { "Paused" } else { "Idle" };
    let mic = if l.mic_label.is_empty() { "Default input".to_string() } else { l.mic_label.clone() };
    let core_hint = if active { "Pause recording" } else if l.live { "Resume recording" } else { "Start recording" };
    let (from, to) = if active { (p.primary, p.red) } else { (p.red, p.primary) };
    let glyph = icon(if active { ic::PAUSE } else { ic::MIC }, 22.0, if active { theme::c(0xffffff) } else { p.on_primary });
    let disc = div().size(px(56.0)).flex_none().rounded_full().bg(to).flex().items_center().justify_center();
    let disc: AnyElement = if s.reduce_motion || !theme::just_changed("record", active) { disc.child(glyph).into_any_element() } else {
        // mic turns red / back: the fill tweens 200 ms while the icons crossfade (Motion.swapIcon)
        let ease = theme::ease_out();
        disc.child(theme::fade_in(glyph, SharedString::from(format!("rec-ic-{active}")), false, theme::ENTER))
            .with_animation(SharedString::from(format!("rec-bg-{active}")), gpui::Animation::new(theme::ENTER), move |d, t| d.bg(theme::mix(from, to, ease(t))))
            .into_any_element()
    };
    let core = theme::pressable(p, div().flex_none().rounded_full().child(disc), "record", toggle_pause).tooltip(theme::tooltip(format!("{core_hint} (Space)").into()));
    theme::surface(p, row()).w_full().h(px(90.0)).px(px(20.0)).gap(px(18.0))
        .child(core)
        .child(col().gap(px(4.0)).flex_none()
            .child(label(clock(l.elapsed), theme::t(28.0, 600.0), p.text))
            .child(row().gap(px(6.0)).child(div().size(px(7.0)).rounded_full().bg(if active { p.red } else { p.text3 }))
                .child(label(format!("{state_txt} · {mic}"), theme::SMALL, p.text2))))
        .child(waveform(p, l.level, active, s.reduce_motion).flex_1())
        .child(theme::destructive(p, "stop", Some(ic::STOP), "Stop", l.live, stop).tooltip(theme::tooltip("Stop and save to Library (Ctrl+.)".into())))
        .into_any_element()
}

const BARS: [f32; 32] = [18., 28., 40., 24., 55., 74., 52., 85., 44., 64., 78., 48., 31., 67., 52., 88., 70., 42., 60., 32., 75., 48., 23., 38., 56., 31., 21., 46., 62., 35., 50., 27.];

/// 32 bars whose heights follow the mic level (80 ms ticks). Reduce Motion: a flat level meter.
fn waveform(p: &Pal, level: f32, live: bool, reduce: bool) -> gpui::Div {
    let mut w = row().h(px(44.0)).gap(px(4.0)).justify_center();
    for h in BARS {
        let pct = if !live { h * 0.45 } else if reduce { (level * 240.0).min(100.0) } else { (h * (0.35 + level * 2.4)).min(100.0) };
        w = w.child(div().w(px(3.0)).h(px((pct / 100.0 * 44.0).max(3.0))).rounded(px(2.0))
            .bg(if live { p.primary } else { theme::alpha(p.text3, 0.5) }));
    }
    w
}

fn transcript_row(s: &State, p: &Pal, r: &Row, tok: Option<&str>) -> gpui::Stateful<gpui::Div> {
    let sel = s.live.selected == Some(r.id);
    let (bg, fg) = theme::avatar(p, speaker_idx(&r.speaker));
    let mut body = col().flex_1().min_w_0().gap(px(5.0))
        .child(label(speaker_name(&r.speaker), theme::t(12.0, 600.0), p.text))
        .child(para(r.text.clone(), theme::BODY, p.text));
    if s.live.show_tr {
        for (code, t, streaming) in ordered(&r.translations, s.display(), tok) {
            if t.is_empty() { continue; }
            body = body.child(tr_line(s, p, &format!("r{}-{code}", r.id), &code, &t, streaming));
        }
    }
    if r.pending { body = body.child(row().child(theme::badge("Translating…", p.warn_bg, p.warn_fg))); }
    else if s.prefs.dev { if let Some(lat) = fmt_latency(&r.timings) { body = body.child(label(lat, theme::TECH, p.text2)); } }
    let id = r.id;
    let mut row_el = row().w_full().px(px(14.0)).py(px(12.0)).gap(px(12.0)).rounded(px(12.0)).items_start().border_1().border_color(theme::ca(0, 0.0))
        .child(div().w(px(58.0)).flex_none().pt(px(7.0)).child(label(clock(r.at), theme::TECH, p.text2)))
        .child(div().size(px(30.0)).flex_none().rounded_full().bg(bg).flex().items_center().justify_center()
            .child(label(initials(&r.speaker), theme::t(11.0, 700.0), fg)))
        .child(body);
    if sel { row_el = row_el.bg(p.selected_row).border_color(p.selected_stroke); }
    let h = p.hover;
    let e = row_el.id(SharedString::from(format!("row{}", r.id))).on_click(crate::act(move |s, _| { s.live.follow = false; s.live.selected = Some(id); }));
    if sel { e } else { e.hover(move |st| st.bg(h)) }
}

/// One translation line: lang tag, text, Listen + Copy (28 px) once it stops streaming.
pub fn tr_line(s: &State, p: &Pal, key: &str, code: &str, txt: &str, streaming: bool) -> AnyElement {
    let mut line = row().w_full().gap(px(9.0)).items_start()
        .child(div().pt(px(1.0)).child(theme::lang_tag(p, code)))
        .child(para(if streaming { format!("{txt}▍") } else { txt.to_string() }, theme::LEAD, p.text2).flex_1().min_w_0());
    if !streaming { line = line.child(crate::pages::tr_actions(s, p, key, code, txt)); }
    theme::fade_in(line, SharedString::from(format!("tr-in-{key}")), s.reduce_motion, theme::SHORT)
}

fn live_caption(s: &State, p: &Pal, pt: &Partial) -> AnyElement {
    let tok = s.live.tok.as_ref().filter(|t| t.0 == pt.id).map(|t| t.1.as_str());
    let mut body = col().flex_1().min_w_0().gap(px(5.0)).child(para(format!("{}▍", pt.text), theme::BODY, p.text));
    if s.live.show_tr {
        for (code, t, streaming) in ordered(pt.translations.as_ref().unwrap_or(&BTreeMap::new()), s.display(), tok) {
            if t.is_empty() { continue; }
            body = body.child(row().gap(px(9.0)).items_start().child(theme::lang_tag(p, &code))
                .child(para(if streaming { format!("{t}▍") } else { t }, theme::LEAD, p.text2).flex_1().min_w_0()));
        }
    }
    row().w_full().px(px(14.0)).py(px(12.0)).gap(px(12.0)).rounded(px(12.0)).border_1().border_color(p.selected_stroke).items_start()
        .child(div().w(px(58.0)).flex_none().pt(px(8.0)).child(div().size(px(8.0)).rounded_full().bg(p.red)))
        .child(body)
        .into_any_element()
}

/// The two floating controls (compact record bar, Jump to live), centred over the workspace.
pub fn floating(s: &State, p: &Pal) -> Vec<AnyElement> {
    let l = &s.live;
    let side = if s.prefs.nav_mini { 86.0 } else { 246.0 };
    let mut layer = vec![];
    let active = l.live && !l.paused;
    let anim = |e: gpui::Div, id: &'static str, reduce: bool| -> AnyElement {
        if reduce { return e.into_any_element(); }
        e.with_animation(id, gpui::Animation::new(theme::ENTER).with_easing(theme::ease_out()), |d, t| d.opacity(t)).into_any_element()
    };
    if s.page == Page::Live && l.stuck {
        let bar = row().absolute().top(px(64.0)).left(px(side)).right(px(0.0)).justify_center()
            .child(row().w(px(428.0)).h(px(42.0)).px(px(14.0)).gap(px(10.0)).rounded_full().bg(p.menu).border_1().border_color(p.card_stroke)
                .shadow(theme::shadow(8.0, 32.0, 0.12))
                .child(div().size(px(8.0)).rounded_full().bg(if active { p.red } else { p.text3 }))
                .child(label(clock(l.elapsed), theme::t(13.0, 600.0), p.text))
                .child(label(s.status.clone(), theme::SMALL, p.text2).truncate().flex_1().min_w_0())
                .child(theme::round(p, "mini-pause", if active { ic::PAUSE } else { ic::MIC }, 28.0,
                    if active { "Pause" } else if l.live { "Resume" } else { "Start recording" }, true, true, toggle_pause))
                .child(theme::round(p, "mini-stop", ic::STOP, 28.0, "Stop recording", true, l.live, stop)));
        layer.push(anim(bar, "mini-stage-in", s.reduce_motion));
    }
    if s.page == Page::Live && l.live && l.far {
        let h = p.primary_hover;
        let jump = row().absolute().bottom(px(30.0)).left(px(side)).right(px(0.0)).justify_center()
            .child(theme::pressable(p, row().h(px(32.0)).px(px(16.0)).rounded_full().bg(p.primary).shadow(theme::shadow(6.0, 18.0, 0.18))
                .child(label("↓  Jump to live", theme::t(12.5, 600.0), p.on_primary)),
                "jump", |s, tx| { s.live.follow = true; tx.scroll_to_bottom(); }).hover(move |st| st.bg(h)));
        layer.push(anim(jump, "jump-in", s.reduce_motion));
    }
    layer
}

fn export_text(s: &State) -> String {
    s.live.rows.iter().map(|r| {
        let trs = ordered(&r.translations, s.display(), None).into_iter().map(|(c, t, _)| format!("[{c}] {t}")).collect::<Vec<_>>().join("\n");
        format!("[{}] {}\n{}\n{trs}", clock(r.at), speaker_name(&r.speaker), r.text)
    }).collect::<Vec<_>>().join("\n\n")
}
// ---------------- demo data for headless scenes (frame 02's content) ----------------

pub fn demo(s: &mut State, scrolled: bool) {
    s.targets = crate::DISPLAY.iter().map(|d| d.0.to_string()).collect(); // all five: the Targets tile's worst case
    let rows = [
        (1, 41.0, "S3", "我们的延迟已经降到一秒以内。", [("en", "Our latency is now under one second."), ("vi", "Độ trễ của chúng tôi đã giảm xuống dưới một giây.")], (164., 352., 33., 600.)),
        (2, 88.0, "S1", "Next quarter we focus on speaker labels for overlapping speech.", [("vi", "Quý tới chúng tôi tập trung vào nhãn người nói khi lời nói chồng lấn."), ("zh", "下个季度我们将专注于重叠语音的说话人标注。")], (198., 402., 47., 700.)),
        (3, 131.0, "S2", "Chúng ta cần thêm thuật ngữ vào bảng chú giải trước buổi họp.", [("en", "We need to add terms to the glossary before the meeting."), ("zh", "我们需要在会议前把术语加入词汇表。")], (171., 366., 29., 600.)),
    ];
    let reps = if scrolled { 4 } else { 1 };
    for k in 0..reps {
        for (id, at, sp, t, tr, (a, m, d, e)) in rows {
            s.live.rows.push(Row { id: id + 10 * k, at: at + 140.0 * k as f64, speaker: sp.into(), text: t.into(),
                translations: tr.iter().map(|(c, x)| (c.to_string(), x.to_string())).collect(),
                timings: Some(Timings { asr_ms: a, mt_ms: m, diar_ms: d, total_ms: e }), pending: false });
        }
    }
    if let Some(r) = s.live.rows.last_mut() { r.pending = true; r.translations.retain(|k, _| k == "en"); }
    s.live.selected = Some(2);
    s.live.partial = Some(Partial { id: 99, text: "Và bây giờ chúng ta chuyển sang phần hỏi đáp".into(), translations: None });
    s.live.tok = Some((99, "And now we move on to the Q&A".into()));
    s.live.live = true;
    s.live.elapsed = 232.0;
    s.live.level = 0.22;
    s.live.mic_label = "MacBook Pro Microphone".into();
    s.live.anchor = Some(1_797_000_000.0);
    s.status = "Listening — streaming ASR + translation.".into();
    s.live.stuck = scrolled;
    s.live.far = scrolled;
    s.page = Page::Live;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_puts_display_first_and_overlays_stream() {
        let tr: BTreeMap<String, String> = [("en".into(), "hi".into()), ("vi".into(), "chào".into())].into();
        let v = ordered(&tr, "vi", None);
        assert_eq!(v[0].0, "vi");
        let v = ordered(&tr, "zh", Some("你"));
        assert_eq!((v[0].0.as_str(), v[0].1.as_str(), v[0].2), ("zh", "你", true));
        assert_eq!(speaker_name("SPEAKER_3"), "Speaker 03");
        assert_eq!(speaker_idx("S2"), 1);
    }

    #[test]
    fn upsert_and_archive_delta_never_duplicate() {
        let mut s = State::default();
        let u = |id, text: &str| Utterance { id, text: text.into(), start: 100.0 + id as f64, ..Default::default() };
        append(&mut s.live, u(1, "a"));
        append(&mut s.live, u(1, "a2")); // same segment, translated
        append(&mut s.live, u(2, "b"));
        assert_eq!(s.live.rows.len(), 2);
        assert_eq!(s.live.rows[0].text, "a2");
        assert!(archive_delta(&mut s, "x"));
        assert!(!archive_delta(&mut s, "x"), "nothing new");
        append(&mut s.live, u(3, "c"));
        assert!(archive_delta(&mut s, "x"));
        assert_eq!(s.archive.len(), 2);
        assert_eq!(s.archive[0].utterances.len(), 1, "only the new row");
    }
}
