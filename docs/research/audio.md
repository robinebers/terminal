# Audio

## Use
```ts
import { createAudio, spokenCalls } from '../audio/index.ts';
const audio = createAudio(site, { onLine: (l) => {}, volumes: { master, music, effects, voice }, muted });   // one instance for the whole app
ui = createUI(root, siteList, { calls: spokenCalls });          // subtitles = exactly what the voices say
onFirstClick: await audio.unlock(); await audio.title();        // menu music; it leaves by itself when a jump starts
onPick: audio.setSite(site); void audio.load((f) => …);         // drops the old site's buffers, ~0.5 s from a local server
every unpaused frame, after director.update():
  audio.update(session.state, { pos: cam.pos, quat: cam.quat, firstPerson: director.firstPerson, insideAircraft: director.insideAircraft, inCloud: session.fog, sources }, dtReal);
  // sources = session.life.soundSources(), refreshed about 5 times per second (it allocates); without it, fixed sources per site are used
ui.onSound = (k) => audio.ui(k);   settings → audio.setVolume(bus, v), audio.setMuted(b);   pause menu → audio.pause() / audio.resume()
```
`vel` is optional: listener velocity is differentiated from `pos` and discarded across camera cuts. Replays work through the same `update()`.
Bench: `src/dev/audio.ts` (live). Offline: `node tools/audio/render.mjs palm` then `tools/audio/analyse.py palm_all`.

## Five dives, five sounds
Every cue is a licensed track by Scott Buckley (CC BY 4.0) plus an original part of about the same loudness (`tools/audio/score.py`), in the track's key and on its bars (`harmony.py`).

| | backing | our part | lead-in and hit | wind and headgear | machine |
|---|---|---|---|---|---|
| palm | Golden Hour, 100 bpm | sub pulse, pumping pad, darbuka and riq, oud | riser, sub drop | round, humid, open face | twin PT6, roller door |
| alps | Wayfarer, 80 bpm | alphorn and its echo, strings, tuned bells, no drums | timpani roll, horns and bell | crisp, shell resonance 245 Hz | AS350, sliding door |
| canyon | Patagonia, Amberlight, 75 pulses | slide guitar, two toms, bowed metal, empty bars | bowed cymbal, falling toms and iron | dry, bright, goggles whistle at 2.1 kHz | single PT6 with rasp, rattling roll-up door |
| everest | Ascension, Last and First Light, no pulse | bowls, long horns, breath choir | 3 s of silence, bowl, gong and sub | thin, high, hood at 420 Hz; own breath up front | AS350 B3, sharper slap, higher whine |
| giza | Uprising, Memories Of Stone, bars of 2 s | frame drums, bending reed, low men's choir | boots on steel, brass swell, all drums and brass | wide, low, heavy suit | four T56, hydraulic ramp |

Runtime character lives in `src/audio/worlds.ts`: wind, machine, line set, hum / bed / point sources / calls by height. Recordings and one-shots per dive: `tools/audio/worlds.py`. `setSite()` plays the dive's menu signature.
At Everest the mask comes off at "Mask off. Climb out." (-6 s), so the regulator is heard until then and thin-air breathing afterwards.

## Proof (`tools/audio/identity.py`, `clicks.py`)
Score files: tempo / key / centroid / onsets per second, then the distance between whole mixes (diagonal: a dive against itself, shifted by 1.5-5 s).

| | after the hit | canopy | palm | alps | canyon | everest | giza |
|---|---|---|---|---|---|---|---|
| palm | 100.0 / Fm / 410 Hz / 3.6 | 100.0 / Fm / 583 Hz / 3.3 | 0.18 | 0.86 | 0.88 | 0.89 | 0.98 |
| alps | none / E / 661 Hz / 0.1 | 60.0 / A / 602 Hz / 0.1 | 0.86 | 0.25 | 0.82 | 0.80 | 0.98 |
| canyon | 75.0 / G# / 483 Hz / 1.5 | 120.0 / F#m / 695 Hz / 0.7 | 0.88 | 0.82 | 0.24 | 0.94 | 1.12 |
| everest | 80.0 / F#m / 292 Hz / 0.2 | none / C#m / 362 Hz / 0.0 | 0.89 | 0.80 | 0.94 | 0.24 | 1.04 |
| giza | 60.0 / C / 403 Hz / 1.1 | none / A#m / 399 Hz / 0.0 | 0.98 | 0.98 | 1.12 | 1.04 | 0.24 |

All pairs are further apart than any dive is from itself, in every phase. Mixes, wind included:

| dive | phase | centroid Hz | crest dB | onsets/s | strongest modulation Hz | LUFS |
|---|---|---|---|---|---|---|
| palm | build | 1054 | 19.0 | 1.9 | 0.5 | -17.2 |
| palm | exit | 356 | 12.0 | 3.3 | 2 | -12.1 |
| palm | freefall | 439 | 15.7 | 0.2 | 0.25 | -15.3 |
| palm | canopy | 583 | 16.3 | 2.8 | 2 | -21.3 |
| palm | landing | 814 | 20.0 | 1.9 | 4 | -18.5 |
| alps | build | 1069 | 18.6 | 1.5 | 0.5 | -16.8 |
| alps | exit | 602 | 13.1 | 0.7 | 0.25 | -12.1 |
| alps | freefall | 649 | 16.9 | 0.2 | 2 | -15.8 |
| alps | canopy | 607 | 14.6 | 0.0 | 0.5 | -21.4 |
| alps | landing | 892 | 19.9 | 1.3 | 4 | -18.4 |
| canyon | build | 933 | 17.8 | 2.2 | 0.5 | -15.8 |
| canyon | exit | 477 | 13.3 | 1.3 | 2 | -12.5 |
| canyon | freefall | 1427 | 15.4 | 0.1 | 2 | -13.0 |
| canyon | canopy | 738 | 17.2 | 0.4 | 2 | -22.2 |
| canyon | landing | 917 | 18.5 | 1.7 | 0.5 | -18.3 |
| everest | build | 1173 | 17.2 | 1.6 | 2 | -15.1 |
| everest | exit | 268 | 12.2 | 0.7 | 0.25 | -12.3 |
| everest | freefall | 855 | 15.8 | 0.2 | 0.25 | -15.2 |
| everest | canopy | 409 | 15.0 | 0.0 | 0.5 | -22.1 |
| everest | landing | 858 | 19.0 | 1.5 | 1 | -17.3 |
| giza | build | 526 | 17.0 | 0.8 | 0.5 | -16.5 |
| giza | exit | 335 | 11.6 | 0.3 | 0.25 | -11.3 |
| giza | freefall | 200 | 13.1 | 0.2 | 1 | -13.3 |
| giza | canopy | 412 | 16.3 | 0.0 | 0.25 | -22.1 |
| giza | landing | 820 | 18.1 | 1.6 | 0.5 | -18.1 |

Clicks: none in any mix or cue. The analyser's old "click suspects" were breaths, buckles and drum strokes; `clicks.py` looks for steps that stand alone within 1 ms.

## Cloud and landings
- Cloud (`inCloud` 0-1): wind drops by more than half, highs close to about 2.8 kHz, buffeting calms, one breath; on leaving, a 1.5 s swell of wind, highs and music.
- Water: splash, 1.1 s under water, a gasp. Roof and tumble have their own sequences; steps, slide-in and canopy collapse differ per dive.

## Diction
`takes.py` voices a line up to 32 ways, applies the voice chain, mixes it over the cabin loop, transcribes it (Whisper small.en) and keeps the best take that matches the text. Whole mixes: 95 % of words recognised by the weaker base.en.

## Against references (`tools/audio/compare.py`)
| | loudness range LU | side/mid <250 Hz dB | 2-5 kHz share dB |
|---|---|---|---|
| Sintel / Tears of Steel, whole film | 24 / 21 | -8 / -3 | -12 / -11 |
| Tears of Steel, action | 13 | -2 | -9 |
| onboard skydive video | 6 | mono | -6 |
| ours before | 12 | -0.4 … -3.8 | -9.5 … -12 |
| ours now | 12.4 … 13.4 | -6 … -8 | -9 … -11 |

References were only measured; none of them ships: Sintel and Tears of Steel (Blender Foundation, CC BY 3.0), "Skydive landing on a beach" (Philip Thomas, CC BY 3.0), "Skydive-video-formationpractice-2013" (Pigheart, CC BY-SA 4.0).

## Sources not used
Freesound, OpenGameArt and BigSoundBank block automated or AI access in robots.txt; "public domain" uploads of commercial effects libraries on archive.org were rejected as not credible. NPS was not needed. Recordings come from the CC0 USC libraries and radio aporee on archive.org.

## Format
Ogg/Opus only. The game needs WebGPU (Safari 26+), and Safari has decoded Ogg Opus in Web Audio since 18.4 according to one published third-party test; not tested on Safari here.
