# JFK fixture provenance

`jfk.wav` contains the eleven seconds of public speech used by faster-whisper in
its own tests. It is not a customer conversation or synthesized audio.

- Speaker/work: John F. Kennedy, inaugural address of January 20, 1961.
- Exact source: https://raw.githubusercontent.com/SYSTRAN/faster-whisper/65882eee9f5cdbeeb2d877f1131d48cf241b327d/tests/data/jfk.flac
- Upstream revision: `65882eee9f5cdbeeb2d877f1131d48cf241b327d` (tag `v1.2.1`).
- Upstream test: https://github.com/SYSTRAN/faster-whisper/blob/65882eee9f5cdbeeb2d877f1131d48cf241b327d/tests/test_transcribe.py
- Audio license: **United States public domain**, work of the federal government
  prepared as part of official duties, pursuant to 17 USC §105. The MIT license of
  the faster-whisper code is not attributed to the audio.
- Archival reference: https://www.jfklibrary.org/asset-viewer/archives/jfkwha-001
- Recording public domain reference:
  https://commons.wikimedia.org/wiki/File:JFK_inaugural_address.ogg

## Transformation and integrity

The original FLAC was decoded with PyAV 16.1.0, resampled to 16 kHz mono, `s16`
format, and saved in full as little-endian PCM16 WAV via `wave`. All eleven
seconds were preserved, without transcription or editing of the speech. The WAV
is 352044 bytes, below the repository file size limit; the original FLAC is
1152693 bytes.

SHA-256 of the original FLAC:
`63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715`

SHA-256 of the versioned WAV:
`b9e1ae4e0837e7b99f05e4f61f70f5732320a56614ab4514d803fa85f9a563c4`

`generate.py` locally builds a ten-second stereo WAV:
- Left: seconds [0, 5) of JFK followed by five seconds of silence.
- Right: five seconds of silence followed by seconds [6, 11) of JFK.

These are two distinct fragments of the same historical speaker. The customer/agent
roles are channel labels to test stereo attribution, not a claim of real two-person
diarization. No test downloads audio, runs TTS, or logs the speech.
