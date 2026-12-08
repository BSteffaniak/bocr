//! Synthesizes text with a neural voice and writes a 16-bit WAV.
//!
//! ```sh
//! cargo run -p bocr_tts --features neural-tts --example say -- \
//!     <voice-dir> <out.wav> "Text to speak." [speed] [speaker]
//! ```

use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: say <voice-dir> <out.wav> <text> [speed] [speaker]";
    let voice_dir = PathBuf::from(args.next().ok_or(usage)?);
    let out = PathBuf::from(args.next().ok_or(usage)?);
    let text = args.next().ok_or(usage)?;
    let speed: f32 = args.next().map_or(Ok(1.0), |s| s.parse())?;
    let speaker: u32 = args.next().map_or(Ok(0), |s| s.parse())?;

    let manifest = bocr_tts::inspect_voice_dir(&voice_dir)?;
    println!("voice: {} ({})", manifest.name, manifest.kind);

    let started = Instant::now();
    let mut engine = bocr_tts::load_voice(&manifest, 0)?;
    println!("loaded in {:.2?}", started.elapsed());

    let rate = engine.sample_rate();
    let mut samples = Vec::new();
    let started = Instant::now();
    for chunk in bocr_tts::chunk_text(&text, 300) {
        samples.extend(engine.synthesize(&chunk, speed, speaker)?);
    }
    let elapsed = started.elapsed();
    #[allow(clippy::cast_precision_loss)] // Display only.
    let audio_secs = samples.len() as f64 / f64::from(rate);
    println!(
        "synthesized {audio_secs:.2}s of audio at {rate} Hz in {elapsed:.2?} (RTF {:.3})",
        elapsed.as_secs_f64() / audio_secs.max(f64::EPSILON)
    );

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&out, spec)?;
    for sample in bocr_tts::to_pcm16(&samples) {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    println!("wrote {}", out.display());
    Ok(())
}
