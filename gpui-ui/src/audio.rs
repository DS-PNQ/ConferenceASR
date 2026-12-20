//! Audio in and out (cpal / WASAPI): mic or system-audio loopback → 16 kHz mono PCM16 frames of
//! 0.5 s, base64'd into `stream_audio` messages; and playback of the backend's Listen WAVs.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde_json::json;

/// Device id of "what this computer plays": a WASAPI loopback stream on the default output.
pub const SYSTEM_AUDIO: &str = "system";
const FRAME: usize = 8000; // 0.5 s at 16 kHz

pub fn list_inputs() -> Vec<(String, String)> {
    let host = cpal::default_host();
    let mut out: Vec<(String, String)> = host
        .input_devices()
        .map(|it| it.filter_map(|d| d.name().ok()).map(|n| (n.clone(), n)).collect())
        .unwrap_or_default();
    out.push((SYSTEM_AUDIO.into(), "System audio (what this computer plays)".into()));
    out
}

fn now_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0) }

/// One open capture. Dropping it stops the stream.
pub struct Mic {
    _stream: cpal::Stream,
    pub label: String,
    paused: Arc<AtomicBool>,
    drop_until: Arc<AtomicU64>,
    last_emit: Arc<AtomicU64>,
    peak: Arc<AtomicU32>,
    pub dead: Arc<AtomicBool>, // the OS took the device away
}

impl Mic {
    /// `device`: None = system default, `SYSTEM_AUDIO`, or an input device name from `list_inputs`.
    pub fn open(device: Option<&str>, out: Sender<String>) -> Result<Mic, String> {
        let host = cpal::default_host();
        let (dev, label) = match device {
            Some(SYSTEM_AUDIO) => (host.default_output_device().ok_or("no output device for system audio")?, "System audio".to_string()),
            Some(name) => {
                let d = host.input_devices().map_err(|e| e.to_string())?.find(|d| d.name().ok().as_deref() == Some(name)).ok_or("microphone not found")?;
                (d, name.to_string())
            }
            None => {
                let d = host.default_input_device().ok_or("no microphone")?;
                let n = d.name().unwrap_or_else(|_| "Microphone".into());
                (d, n)
            }
        };
        // an output device's default *output* config opens a loopback capture on WASAPI
        let cfg = if device == Some(SYSTEM_AUDIO) { dev.default_output_config() } else { dev.default_input_config() }.map_err(|e| e.to_string())?;
        let (rate, ch) = (cfg.sample_rate().0 as f64, cfg.channels() as usize);
        let paused = Arc::new(AtomicBool::new(false));
        let drop_until = Arc::new(AtomicU64::new(now_ms() + 400)); // swallow the open pop
        let last_emit = Arc::new(AtomicU64::new(now_ms()));
        let peak = Arc::new(AtomicU32::new(0));
        let dead = Arc::new(AtomicBool::new(false));
        let st = Mutex::new(Resampler { step: rate / 16000.0, pos: 0.0, buf: Vec::with_capacity(FRAME * 2) });
        let (p, du, le, pk) = (paused.clone(), drop_until.clone(), last_emit.clone(), peak.clone());
        let on_samples = move |mono: &mut dyn Iterator<Item = f32>| {
            let mut m = 0f32;
            let mut s = st.lock().unwrap();
            let skip = p.load(Relaxed) || now_ms() < du.load(Relaxed);
            for x in mono {
                m = m.max(x.abs());
                if !skip { s.push(x); }
            }
            pk.store(m.to_bits(), Relaxed);
            while s.buf.len() >= FRAME {
                let pcm: Vec<u8> = s.buf.drain(..FRAME).flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
                let b64 = base64::engine::general_purpose::STANDARD.encode(pcm);
                let _ = out.send(json!({ "type": "stream_audio", "audio_b64": b64, "sr": 16000 }).to_string());
                le.store(now_ms(), Relaxed);
            }
        };
        let d2 = dead.clone();
        let err = move |e: cpal::StreamError| { if matches!(e, cpal::StreamError::DeviceNotAvailable) { d2.store(true, Relaxed) } };
        let sc: cpal::StreamConfig = cfg.clone().into();
        let stream = match cfg.sample_format() {
            cpal::SampleFormat::F32 => dev.build_input_stream(&sc, move |d: &[f32], _: &_| on_samples(&mut d.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32)), err, None),
            cpal::SampleFormat::I16 => dev.build_input_stream(&sc, move |d: &[i16], _: &_| on_samples(&mut d.chunks(ch).map(|f| f.iter().map(|&x| x as f32 / 32768.0).sum::<f32>() / ch as f32)), err, None),
            f => return Err(format!("unsupported sample format {f:?}")),
        }.map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Mic { _stream: stream, label, paused, drop_until, last_emit, peak, dead })
    }

    pub fn set_paused(&self, p: bool) {
        self.paused.store(p, Relaxed);
        if !p { self.drop_next(0.25); } // swallow the resume pop
    }
    pub fn drop_next(&self, seconds: f64) { self.drop_until.store(now_ms() + (seconds * 1000.0) as u64, Relaxed); }
    /// Seconds since the last frame went out (watchdog input).
    pub fn idle_for(&self) -> f64 { now_ms().saturating_sub(self.last_emit.load(Relaxed)) as f64 / 1000.0 }
    pub fn level(&self) -> f32 { f32::from_bits(self.peak.load(Relaxed)) }
}

/// Nearest-sample decimation to 16 kHz (same as the old UI's `resample16k`; speech band only).
struct Resampler { step: f64, pos: f64, buf: Vec<f32> }
impl Resampler {
    fn push(&mut self, x: f32) {
        self.pos += 1.0;
        while self.pos >= self.step { self.pos -= self.step; self.buf.push(x); }
    }
}

// ---------- Listen: play one WAV at a time app-wide ----------

static PLAYING: Mutex<Option<(u64, cpal::Stream)>> = Mutex::new(None);
static SEQ: AtomicU64 = AtomicU64::new(0);

pub fn stop_playback() { SEQ.fetch_add(1, Relaxed); *PLAYING.lock().unwrap() = None; }

/// Plays a PCM16 WAV; `done` runs when it ends or is stopped. Returns the play id.
pub fn play_wav(wav: &[u8], done: impl FnOnce() + Send + 'static) -> Result<u64, String> {
    let (rate, ch, pcm) = parse_wav(wav).ok_or("not a PCM16 WAV")?;
    stop_playback();
    let id = SEQ.fetch_add(1, Relaxed) + 1;
    let dev = cpal::default_host().default_output_device().ok_or("no speaker")?;
    let cfg = dev.default_output_config().map_err(|e| e.to_string())?;
    let out_rate = cfg.sample_rate().0 as f64;
    let out_ch = cfg.channels() as usize;
    let mono: Vec<f32> = pcm.chunks(ch).map(|f| f.iter().map(|&x| x as f32 / 32768.0).sum::<f32>() / ch as f32).collect();
    let step = rate as f64 / out_rate;
    let mut pos = 0f64;
    let started = Instant::now();
    let total = mono.len() as f64 / rate as f64;
    let done = Mutex::new(Some(done));
    let stream = dev.build_output_stream(&cfg.into(), move |o: &mut [f32], _: &_| {
        for f in o.chunks_mut(out_ch) {
            let v = mono.get(pos as usize).copied().unwrap_or(0.0);
            f.fill(v);
            pos += step;
        }
        if pos as usize >= mono.len() && started.elapsed().as_secs_f64() > total {
            if let Some(d) = done.lock().unwrap().take() { d() }
        }
    }, |_| {}, None).map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    *PLAYING.lock().unwrap() = Some((id, stream));
    Ok(id)
}


fn parse_wav(b: &[u8]) -> Option<(u32, usize, Vec<i16>)> {
    if b.get(..4)? != b"RIFF" || b.get(8..12)? != b"WAVE" { return None; }
    let (mut i, mut fmt) = (12, None);
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into().ok()?) as usize;
        let body = b.get(i + 8..(i + 8 + n).min(b.len()))?;
        if id == b"fmt " {
            let ch = u16::from_le_bytes(body.get(2..4)?.try_into().ok()?) as usize;
            let rate = u32::from_le_bytes(body.get(4..8)?.try_into().ok()?);
            let bits = u16::from_le_bytes(body.get(14..16)?.try_into().ok()?);
            if bits != 16 { return None; }
            fmt = Some((rate, ch.max(1)));
        } else if id == b"data" {
            let (rate, ch) = fmt?;
            return Some((rate, ch, body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()));
        }
        i += 8 + n + (n & 1);
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn wav_roundtrip_and_resample() {
        let pcm: Vec<i16> = vec![0, 1000, -1000, 32767];
        let mut w = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        w.extend(16u32.to_le_bytes());
        w.extend(1u16.to_le_bytes()); w.extend(1u16.to_le_bytes());
        w.extend(22050u32.to_le_bytes()); w.extend(44100u32.to_le_bytes());
        w.extend(2u16.to_le_bytes()); w.extend(16u16.to_le_bytes());
        w.extend(b"data"); w.extend(8u32.to_le_bytes());
        for s in &pcm { w.extend(s.to_le_bytes()); }
        assert_eq!(super::parse_wav(&w), Some((22050, 1, pcm)));

        let mut r = super::Resampler { step: 48000.0 / 16000.0, pos: 0.0, buf: vec![] };
        for i in 0..48000 { r.push(i as f32); }
        assert_eq!(r.buf.len(), 16000, "1 s at 48 kHz -> 16000 samples");
    }
}
