//! Client contract for the Python backend (port of the old `electron/ui/src/api.ts`):
//! REST calls, the `/ws/live` socket on its own thread, and the on-disk archive / glossary / prefs.
//! Every call here blocks: run it off the UI thread (`State::bg`).

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const PORT: u16 = 8000;
pub fn base() -> String { format!("http://127.0.0.1:{PORT}") }

pub type Terms = BTreeMap<String, String>;

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Timings { pub asr_ms: f64, pub diar_ms: f64, pub mt_ms: f64, pub total_ms: f64 }

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Utterance {
    pub id: u64,
    #[serde(default)] pub speaker: String,
    #[serde(default)] pub text: String,
    #[serde(default)] pub translations: BTreeMap<String, String>,
    #[serde(default)] pub start: f64,
    #[serde(default)] pub timings: Option<Timings>,
    #[serde(default)] pub pending: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Partial {
    pub id: u64,
    #[serde(default)] pub text: String,
    #[serde(default)] pub translations: Option<BTreeMap<String, String>>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Health {
    #[serde(default)] pub device: Device,
    #[serde(default)] pub asr: Engine,
    #[serde(default)] pub mt: Engine,
    #[serde(default)] pub diarizer: String,
    #[serde(default)] pub diarizer_status: DiarStatus,
    #[serde(default)] pub denoise: Denoise,
    #[serde(default)] pub ocr: Option<Ocr>,
    #[serde(default)] pub tts: Option<Tts>,
    #[serde(default)] pub mem: Option<Mem>,
}
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Device { #[serde(default)] pub device: String, #[serde(default)] pub gpu_name: Option<String> }
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Engine { #[serde(default)] pub model: String, #[serde(default)] pub ready: bool }
#[derive(Clone, Debug, Default, Deserialize)]
pub struct DiarStatus { #[serde(default)] pub backend: String, #[serde(default)] pub device: Option<String>, #[serde(default)] pub latency_ms: Option<f64> }
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Denoise { #[serde(default)] pub backend: String, #[serde(default)] pub device: Option<String> }
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Ocr { #[serde(default)] pub vietocr: bool }
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Tts { #[serde(default)] pub langs: Vec<String> }
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Mem { pub ram_mb: Option<f64>, pub vram_mb: Option<f64>, pub gpu_used_mb: Option<f64> }

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct OcrBlock {
    pub id: u64,
    #[serde(default)] pub text: String,
    #[serde(default)] pub conf: f64,
    #[serde(default)] pub box_: Option<[f64; 4]>,
    #[serde(default)] pub translation: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct OcrPage {
    #[serde(default)] pub file: String,
    #[serde(default)] pub page: u32,
    #[serde(default)] pub text: Option<String>,
    #[serde(default)] pub blocks: Vec<OcrBlock>,
    #[serde(default)] pub overall_conf: Option<f64>,
    #[serde(default)] pub backend: Option<String>,
    #[serde(default, skip_serializing)] pub preview: Option<String>,
    #[serde(default)] pub translation: Option<String>,
    #[serde(default)] pub error: Option<String>,
    #[serde(default)] pub translation_error: Option<String>,
    #[serde(default)] pub ocr_ms: Option<f64>,
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(900))) // OCR / long uploads
        .http_status_as_error(false)
        .build()
        .into()
}

fn get_json(path: &str) -> Result<Value, String> {
    let mut r = agent().get(format!("{}{path}", base())).call().map_err(|e| e.to_string())?;
    if r.status() != 200 { return Err(format!("{path} {}", r.status())); }
    r.body_mut().read_json().map_err(|e| e.to_string())
}

fn post_json(path: &str, body: &Value) -> Result<Value, String> {
    let mut r = agent().post(format!("{}{path}", base())).send_json(body).map_err(|e| e.to_string())?;
    let status = r.status();
    let v: Value = r.body_mut().read_json().map_err(|e| format!("{path} {status}: {e}"))?;
    if status != 200 { return Err(format!("{path} {status}: {}", v.get("detail").or(v.get("error")).unwrap_or(&v))); }
    Ok(v)
}

/// multipart/form-data by hand: ureq has no form encoder and the backend needs only files + strings.
fn post_form(path: &str, fields: &[(&str, String)], files: &[(&str, PathBuf)]) -> Result<Value, String> {
    let boundary = "----conflive7MA4YWxkTrZu0gW";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    for (k, p) in files {
        let name = p.file_name().map(|n| n.to_string_lossy().replace('"', "")).unwrap_or_default();
        body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").as_bytes());
        body.extend(std::fs::read(p).map_err(|e| format!("{name}: {e}"))?);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{boundary}--\r\n").as_bytes());
    let mut r = agent()
        .post(format!("{}{path}", base()))
        .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
        .send(&body[..])
        .map_err(|e| e.to_string())?;
    let v: Value = r.body_mut().read_json().map_err(|e| e.to_string())?;
    if v.get("ok") != Some(&Value::Bool(true)) {
        return Err(v.get("error").and_then(Value::as_str).unwrap_or("request failed").to_string());
    }
    Ok(v)
}

pub fn health() -> Result<Health, String> {
    serde_json::from_value(get_json("/api/health")?).map_err(|e| e.to_string())
}
pub fn health_ok() -> bool {
    get_json("/api/health").map(|v| v.get("ok") == Some(&Value::Bool(true))).unwrap_or(false)
}
pub fn warmup() -> Result<(), String> { post_json("/api/warmup", &json!({})).map(|_| ()) }
pub fn set_diarizer(mode: &str) -> Result<(), String> { post_json("/api/settings", &json!({ "diarizer": mode })).map(|_| ()) }

pub fn translate(text: &str, target: &str, terms: &Terms, src: &str) -> Result<String, String> {
    let v = post_json("/api/translate", &json!({ "text": text, "targets": [target], "src": src, "terms": terms }))?;
    Ok(v["translations"][target].as_str().unwrap_or_default().to_string())
}

pub fn transcribe(file: PathBuf, targets: &[String], src: &str, denoise: bool, terms: &Terms) -> Result<Vec<Utterance>, String> {
    let v = post_form("/api/transcribe", &[
        ("targets", targets.join(",")),
        ("src_lang", src.to_string()),
        ("denoise", denoise.to_string()),
        ("terms", serde_json::to_string(terms).unwrap_or_default()),
    ], &[("file", file)])?;
    serde_json::from_value(v["utterances"].clone()).map_err(|e| e.to_string())
}

pub struct OcrJob { pub files: Vec<PathBuf>, pub task: String, pub translate_to: String, pub src: String, pub terms: Terms, pub rotate: i32, pub crop: Option<[f64; 4]> }

pub fn ocr(j: OcrJob) -> Result<Vec<OcrPage>, String> {
    let files: Vec<(&str, PathBuf)> = j.files.into_iter().map(|f| ("files", f)).collect();
    let v = post_form("/api/ocr", &[
        ("task", j.task),
        ("translate_to", j.translate_to),
        ("src", j.src),
        ("terms", serde_json::to_string(&j.terms).unwrap_or_default()),
        ("rotate", j.rotate.to_string()),
        ("crop", j.crop.map(|c| serde_json::to_string(&c).unwrap_or_default()).unwrap_or_default()),
    ], &files)?;
    // the backend calls a block's rectangle `box` (a Rust keyword)
    let mut pages = v["pages"].clone();
    for p in pages.as_array_mut().into_iter().flatten() {
        for b in p["blocks"].as_array_mut().into_iter().flatten() {
            if let Some(bx) = b.get("box").cloned() { b["box_"] = bx; }
        }
    }
    serde_json::from_value(pages).map_err(|e| e.to_string())
}

/// WAV bytes of the backend's Piper voice; `Ok(None)` = no voice for this language (404).
pub fn tts(text: &str, lang: &str) -> Result<Option<Vec<u8>>, String> {
    let mut r = agent().post(format!("{}/api/tts", base())).send_json(json!({ "text": text, "lang": lang })).map_err(|e| e.to_string())?;
    match r.status().as_u16() {
        200 => r.body_mut().with_config().limit(64 << 20).read_to_vec().map(Some).map_err(|e| e.to_string()),
        404 => Ok(None),
        s => Err(format!("tts {s}")),
    }
}

// ---------- /ws/live ----------

/// What the socket thread reports back to the UI.
#[derive(Debug)]
pub enum WsEvent {
    Partial(Partial),
    Tok { id: u64, tgt: String, seq: u64, delta: String },
    Utterance(Utterance),
    Started,
    Stopped,
    Error(String),
    Closed,
}

/// Commands into the socket thread; JSON messages of the WS contract.
pub struct LiveSocket { out: Sender<String> }

impl LiveSocket {
    /// Connects, then runs the socket on its own thread; `on` gets every server event.
    pub fn connect(on: impl Fn(WsEvent) + Send + 'static) -> Result<LiveSocket, String> {
        let (mut ws, _) = tungstenite::connect(format!("ws://127.0.0.1:{PORT}/ws/live"))
            .map_err(|_| "websocket failed — is the backend running?".to_string())?;
        if let tungstenite::stream::MaybeTlsStream::Plain(s) = ws.get_ref() {
            set_timeout(s);
        }
        let (tx, rx) = channel::<String>();
        std::thread::Builder::new().name("conflive-ws".into()).spawn(move || pump(&mut ws, &rx, &on)).map_err(|e| e.to_string())?;
        Ok(LiveSocket { out: tx })
    }
    pub fn send(&self, v: Value) { let _ = self.out.send(v.to_string()); }
    pub fn start(&self, targets: &[String], src: Option<&str>, denoise: bool, terms: &Terms, display: &str, resume: bool) {
        self.send(json!({ "type": "stream_start", "targets": targets, "src_lang": src, "denoise": denoise, "terms": terms, "display_lang": display, "resume": resume }));
    }
    pub fn config(&self, targets: &[String], terms: &Terms, display: &str) {
        self.send(json!({ "type": "stream_config", "targets": targets, "terms": terms, "display_lang": display }));
    }
    pub fn flush(&self) { self.send(json!({ "type": "stream_flush" })); }
    pub fn stop(&self) { self.send(json!({ "type": "stream_stop" })); }
    /// A cloneable sender for the audio thread.
    pub fn sender(&self) -> Sender<String> { self.out.clone() }
}

fn set_timeout(s: &TcpStream) {
    let _ = s.set_read_timeout(Some(Duration::from_millis(20)));
    let _ = s.set_nodelay(true);
}

fn pump(ws: &mut tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<TcpStream>>, rx: &Receiver<String>, on: &dyn Fn(WsEvent)) {
    use tungstenite::{Error, Message};
    loop {
        // outgoing first: audio must not wait behind a quiet read
        loop {
            match rx.try_recv() {
                Ok(m) => if ws.send(Message::text(m)).is_err() { on(WsEvent::Closed); return; },
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => { let _ = ws.close(None); return; } // dropped = intentional close
            }
        }
        match ws.read() {
            Ok(Message::Text(t)) => if let Some(ev) = parse(&t) { on(ev) },
            Ok(Message::Close(_)) => { on(WsEvent::Closed); return; }
            Ok(_) => {}
            Err(Error::Io(e)) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(_) => { on(WsEvent::Closed); return; }
        }
    }
}

fn parse(t: &str) -> Option<WsEvent> {
    let m: Value = serde_json::from_str(t).ok()?;
    if m.get("ok") != Some(&Value::Bool(true)) {
        return Some(WsEvent::Error(m.get("error").and_then(Value::as_str).unwrap_or("backend error").to_string()));
    }
    Some(match m.get("type")?.as_str()? {
        "partial" => WsEvent::Partial(serde_json::from_value(m).ok()?),
        "tok" => WsEvent::Tok {
            id: m["id"].as_u64()?, tgt: m["tgt"].as_str()?.to_string(),
            seq: m["seq"].as_u64().unwrap_or(0), delta: m["delta"].as_str().unwrap_or_default().to_string(),
        },
        "utterance" => WsEvent::Utterance(serde_json::from_value(m).ok()?),
        "stream_started" => WsEvent::Started,
        "stream_stopped" => WsEvent::Stopped,
        _ => return None,
    })
}

// ---------- on-disk store (%APPDATA%\ConfLive): Library, Glossary, prefs ----------

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ArchivedUtterance {
    #[serde(default)] pub time: String,
    #[serde(default)] pub speaker: String,
    #[serde(default)] pub text: String,
    #[serde(default)] pub translations: BTreeMap<String, String>,
    #[serde(default)] pub timings: Option<Timings>,
    /// Archives from older builds kept one `translation` string; read as `translations["saved"]`.
    #[serde(default, skip_serializing)] pub translation: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ArchivedSession {
    pub id: String,
    #[serde(default)] pub label: String,
    #[serde(rename = "startedAt")] pub started_at: f64, // epoch ms
    #[serde(default)] pub seconds: f64,
    pub utterances: Vec<ArchivedUtterance>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Prefs { pub dark: Option<bool>, pub nav_mini: bool, pub dev: bool, pub display_lang: String, pub mic: Option<String>, pub motion: bool }
impl Default for Prefs {
    fn default() -> Self { Prefs { dark: None, nav_mini: false, dev: true, display_lang: "en".into(), mic: None, motion: true } }
}

pub fn store_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("ConfLive")
}

pub fn load<T: for<'a> Deserialize<'a> + Default>(name: &str) -> T {
    std::fs::read(store_dir().join(name)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Atomic: write a temp file, then rename over the old one (a crash never leaves half a Library).
pub fn save<T: Serialize>(name: &str, v: &T) {
    let dir = store_dir();
    let _ = std::fs::create_dir_all(&dir);
    let tmp = dir.join(format!("{name}.tmp"));
    if serde_json::to_vec(v).ok().and_then(|b| std::fs::write(&tmp, b).ok()).is_some() {
        let _ = std::fs::rename(&tmp, dir.join(name));
    }
}

pub const ARCHIVE: &str = "sessions.json";
pub const GLOSSARY: &str = "glossary.json";
pub const PREFS: &str = "prefs.json";
pub const ARCHIVE_MAX: usize = 50;

/// The Library, skipping entries an older build or a crash left unreadable (one bad entry
/// must not empty the whole Library).
pub fn load_archive() -> Vec<ArchivedSession> {
    let all: Vec<Value> = load(ARCHIVE);
    let mut out: Vec<ArchivedSession> = all.into_iter().filter_map(|v| serde_json::from_value(v).ok()).take(ARCHIVE_MAX).collect();
    for u in out.iter_mut().flat_map(|s| s.utterances.iter_mut()) {
        if let Some(t) = u.translation.take().filter(|_| u.translations.is_empty()) { u.translations.insert("saved".into(), t); }
    }
    out
}
