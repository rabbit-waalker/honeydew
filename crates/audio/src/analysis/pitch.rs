//! Offline monophonic pitch tracking for humming and sung melodies.
//!
//! This is intentionally a small, deterministic detector rather than a cloud model. It downsamples the input to a
//! bounded working rate, uses normalized autocorrelation to estimate one fundamental per analysis frame, and joins
//! stable frames into editable note candidates. It is suitable for a first mobile MVP; a downloaded resource pack can
//! later provide a more advanced tracker without changing the returned note representation.

use std::ops::Range;

use crate::sample::SampleData;

const WORKING_RATE: u32 = 11_025;
const WINDOW: usize = 1_024;
const HOP: usize = 256;
const MIN_HZ: f32 = 65.0;
const MAX_HZ: f32 = 1_000.0;
const RMS_FLOOR: f32 = 0.008;
const CORRELATION_FLOOR: f32 = 0.62;
const MAX_JUMP_SEMITONES: f32 = 1.5;

/// A stable monophonic note candidate, expressed in source sample frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    pub start_frame: usize,
    pub end_frame: usize,
    /// Nearest MIDI key, 0–127. The tracker deliberately quantizes only after measuring pitch.
    pub midi: u8,
    /// Normalized autocorrelation confidence, 0–1.
    pub confidence: f32,
}

/// Detects monophonic notes in `frames` of a sample. Silence, breath noise, and uncertain frames are omitted.
pub fn detect(sample: &SampleData, frames: Range<usize>) -> Vec<Note> {
    if sample.sample_rate == 0 || sample.frames() == 0 {
        return Vec::new();
    }
    let end = frames.end.min(sample.frames());
    let start = frames.start.min(end);
    let stride = (sample.sample_rate / WORKING_RATE).max(1) as usize;
    let working_rate = sample.sample_rate as f32 / stride as f32;
    let available = (end - start) / stride;
    if available < WINDOW {
        return Vec::new();
    }

    let mono = |i: usize| {
        let left = sample.left[i];
        sample
            .right
            .as_deref()
            .map_or(left, |right| 0.5 * (left + right[i]))
    };
    let min_lag = (working_rate / MAX_HZ).floor().max(1.0) as usize;
    let max_lag = (working_rate / MIN_HZ).ceil() as usize;
    let mut observations = Vec::new();
    let mut at = 0;
    while at + WINDOW <= available {
        let mut values = [0.0_f32; WINDOW];
        let mut energy = 0.0;
        for (j, value) in values.iter_mut().enumerate() {
            let source = start + (at + j) * stride;
            *value = mono(source);
            energy += *value * *value;
        }
        let rms = (energy / WINDOW as f32).sqrt();
        if rms >= RMS_FLOOR {
            if let Some((lag, confidence)) = best_lag(&values, min_lag, max_lag) {
                if confidence >= CORRELATION_FLOOR {
                    let hz = working_rate / lag as f32;
                    let midi = (69.0 + 12.0 * (hz / 440.0).log2()).round();
                    if (0.0..=127.0).contains(&midi) {
                        observations.push((
                            start + (at + WINDOW / 2) * stride,
                            midi as u8,
                            confidence,
                        ));
                    }
                }
            }
        }
        at += HOP;
    }
    join(observations, HOP * stride)
}

fn best_lag(values: &[f32; WINDOW], min_lag: usize, max_lag: usize) -> Option<(usize, f32)> {
    let max_lag = max_lag.min(values.len() / 2);
    let energy = values.iter().map(|v| v * v).sum::<f32>();
    if energy <= f32::EPSILON || min_lag >= max_lag {
        return None;
    }
    (min_lag..=max_lag)
        .map(|lag| {
            let dot = (0..values.len() - lag)
                .map(|i| values[i] * values[i + lag])
                .sum::<f32>();
            let delayed = values[lag..].iter().map(|v| v * v).sum::<f32>();
            let correlation = dot / (energy * delayed).sqrt().max(f32::EPSILON);
            (lag, correlation)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

fn join(observations: Vec<(usize, u8, f32)>, frame_gap: usize) -> Vec<Note> {
    let mut notes = Vec::new();
    let mut current: Option<Note> = None;
    for (frame, midi, confidence) in observations {
        match &mut current {
            Some(note)
                if frame.saturating_sub(note.end_frame) <= frame_gap
                    && (f32::from(midi) - f32::from(note.midi)).abs() <= MAX_JUMP_SEMITONES =>
            {
                note.end_frame = frame + frame_gap;
                note.confidence = note.confidence.max(confidence);
            }
            Some(note) => {
                notes.push(*note);
                current = Some(Note {
                    start_frame: frame.saturating_sub(frame_gap / 2),
                    end_frame: frame + frame_gap,
                    midi,
                    confidence,
                });
            }
            None => {
                current = Some(Note {
                    start_frame: frame.saturating_sub(frame_gap / 2),
                    end_frame: frame + frame_gap,
                    midi,
                    confidence,
                });
            }
        }
    }
    if let Some(note) = current {
        notes.push(note);
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;
    use std::sync::Arc;

    fn tone(midi: u8, seconds: f32) -> SampleData {
        let rate = 44_100;
        let hz = 440.0 * ((f32::from(midi) - 69.0) / 12.0).exp2();
        let frames = (seconds * rate as f32) as usize;
        let left = (0..frames)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let fade = (t * 30.0).min((seconds - t) * 30.0).clamp(0.0, 1.0);
                0.25 * fade * (TAU * hz * t).sin()
            })
            .collect::<Vec<_>>();
        SampleData {
            sample_rate: rate,
            left: Arc::from(left),
            right: None,
            meta: Default::default(),
        }
    }

    #[test]
    fn finds_a_sung_a4() {
        let sample = tone(69, 1.0);
        let notes = detect(&sample, 0..sample.frames());
        assert!(!notes.is_empty());
        assert!(notes.iter().any(|note| note.midi == 69));
    }

    #[test]
    fn ignores_silence_and_short_inputs() {
        let sample = SampleData {
            sample_rate: 44_100,
            left: Arc::from(vec![0.0; 44_100]),
            right: None,
            meta: Default::default(),
        };
        assert!(detect(&sample, 0..sample.frames()).is_empty());
        assert!(detect(&sample, 0..100).is_empty());
    }
}
