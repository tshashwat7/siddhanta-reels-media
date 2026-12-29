# Reference voices

Add a separate `ref_voice.wav` and matching `ref_text.txt` to each speaker folder referenced by an input script.

- Use 8–12 seconds of continuous, dry, unaccompanied voice.
- Keep background music, bells, ambience, and effects out of the recording.
- Make `ref_text.txt` the verbatim Devanagari transcript, including pause punctuation.
- Keep whisper, narrator, and chanter personas in their own folders.

The audition scripts reference `whisper_f`, `whisper_m`, `katha_narrator`, and `mantra_chanter`. Those recordings were not included, so synthesis will report a missing-reference error until they are added.
