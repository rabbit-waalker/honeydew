//! Offline music-tool resource packs.
//!
//! Audio stays on the device. The analysis implementation can be bundled in the app, while larger optional models
//! and recommendation data are distributed as verified resource packs. A normal build can download these packs later;
//! a Beatspree build can bundle the same files in the APK. This registry deliberately has no network code.

use honeydew_audio::analysis::pitch::Note;

use crate::song::{Event, PPQ};

/// The credit shown by offline music tools.
pub const CREDIT: &str = "Beatspree — Muhammad Nasir Shehu, with Manus";

/// A resource pack understood by the offline music tools.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Pack {
    /// Stable identifier used by manifests and future download URLs.
    pub id: &'static str,
    /// Human-readable name shown in the resource manager.
    pub name: &'static str,
    /// Approximate installed size in megabytes, shown before a download.
    pub size_mb: u32,
    /// The feature that becomes available when this pack is installed.
    pub feature: Feature,
}

/// Offline features that may use a resource pack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Feature {
    VoiceToMidi,
    VocalMixAssistant,
    SoundRecommendations,
    Lyrics,
}

/// The initial pack catalog. The files themselves will be added with the corresponding feature implementation.
pub const PACKS: &[Pack] = &[
    Pack {
        id: "voice-to-midi",
        name: "Voice to MIDI",
        size_mb: 40,
        feature: Feature::VoiceToMidi,
    },
    Pack {
        id: "vocal-mix-assistant",
        name: "Vocal Mix Assistant",
        size_mb: 70,
        feature: Feature::VocalMixAssistant,
    },
    Pack {
        id: "sound-recommendations",
        name: "Sound Recommendations",
        size_mb: 15,
        feature: Feature::SoundRecommendations,
    },
    Pack {
        id: "lyrics-en",
        name: "English Vocal and Lyrics Analysis",
        size_mb: 90,
        feature: Feature::Lyrics,
    },
];

/// The on-device folder used for downloaded packs.
pub const INSTALL_FOLDER: &str = "offline-tools";

/// The APK asset folder used by a bundled Beatspree build.
pub const ASSET_FOLDER: &str = "offline";

/// Finds a pack by its stable id.
pub fn pack(id: &str) -> Option<&'static Pack> {
    PACKS.iter().find(|pack| pack.id == id)
}

/// Returns the pack's expected relative asset path inside an installed resource directory.
pub fn asset_path(pack: &Pack) -> String {
    format!("{}/{}.pack", ASSET_FOLDER, pack.id)
}

/// Converts detected source frames into ordinary editable Honeydew note events.
///
/// `tempo_bpm` places audio time on the song grid; it does not force the song's key or quantize pitches beyond the MIDI
/// keys already returned by the detector. Every resulting note remains editable in the normal piano roll.
pub fn midi_events(notes: &[Note], sample_rate: u32, tempo_bpm: f64) -> Vec<Event> {
    if sample_rate == 0 || !tempo_bpm.is_finite() || tempo_bpm <= 0.0 {
        return Vec::new();
    }
    let ticks_per_frame = tempo_bpm * f64::from(PPQ) / (60.0 * f64::from(sample_rate));
    notes
        .iter()
        .filter(|note| note.end_frame > note.start_frame)
        .map(|note| {
            let pos = (note.start_frame as f64 * ticks_per_frame).round();
            let end = (note.end_frame as f64 * ticks_per_frame).round();
            Event::Note {
                pos: pos.max(0.0).min(u32::MAX as f64) as u32,
                len_beats: ((end - pos).max(1.0)) / f64::from(PPQ),
                key: note.midi,
                velocity: (64.0 + 96.0 * f64::from(note.confidence.clamp(0.0, 1.0)))
                    .round()
                    .min(127.0) as u8,
                pan: Event::DEFAULT_PAN,
                slide: false,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_ids_are_unique_and_paths_are_stable() {
        for (index, first) in PACKS.iter().enumerate() {
            assert!(
                PACKS[index + 1..]
                    .iter()
                    .all(|second| first.id != second.id)
            );
            assert_eq!(asset_path(first), format!("offline/{}.pack", first.id));
        }
    }

    #[test]
    fn catalog_lookup_is_by_stable_id() {
        assert_eq!(
            pack("voice-to-midi").map(|p| p.feature),
            Some(Feature::VoiceToMidi)
        );
        assert!(pack("missing").is_none());
    }

    #[test]
    fn detected_notes_become_editable_song_events() {
        let notes = [Note {
            start_frame: 0,
            end_frame: 22_050,
            midi: 69,
            confidence: 0.75,
        }];
        let [
            Event::Note {
                pos,
                len_beats,
                key,
                velocity,
                pan,
                slide,
            },
        ] = midi_events(&notes, 44_100, 120.0)[..]
        else {
            panic!("expected one note event")
        };
        assert_eq!(pos, 0);
        assert_eq!(len_beats, 1.0);
        assert_eq!(key, 69);
        assert_eq!(velocity, 127);
        assert_eq!(pan, Event::DEFAULT_PAN);
        assert!(!slide);
    }
}
