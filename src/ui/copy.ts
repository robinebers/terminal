// Every word the interface says that is specific to a jump. Physical numbers come from SiteDef, never from here.
import type { AircraftKind, CallId, JumpStats } from '../sim/types.ts';
import type { SiteDef, SiteId } from '../sites/types.ts';

export type CallText = Partial<Record<CallId, string>>;

export interface SiteCopy {
  /** two sentences on the briefing screen */
  brief: string;
  landing: string;
  /** true and worth reading, a new one every ten seconds while loading */
  loading: string[];
  calls: CallText;
  /** named places drawn on the loading plan: [label, lat, lon] */
  places: [string, number, number][];
}

export const AIRCRAFT: Record<AircraftKind, { name: string; exit: string }> = {
  c130: { name: 'C-130', exit: 'off the rear ramp' },
  twinotter: { name: 'DHC-6 Twin Otter', exit: 'side door' },
  as350: { name: 'AS350 \u00c9cureuil', exit: 'from the skid' },
  caravan: { name: 'Cessna 208 Caravan', exit: 'side door' },
  b3everest: { name: 'AS350 B3', exit: 'from the skid, on oxygen' },
};

const CALLS: Record<CallId, string> = {
  two_minutes: 'Two minutes. Check your handles.',
  thirty_seconds: 'Thirty seconds.',
  door: 'Door.',
  spot_check: 'Spot looks good.',
  clear: 'Clear below.',
  climb_out: 'Climb out.',
  ready: 'Ready.',
  set: 'Set.',
  go: 'Go!',
  radio_canopy_good: 'Good canopy. Find the landing area and turn toward it.',
  radio_landing_pattern: 'Into the wind now. Hands all the way up.',
  radio_flare: 'Flare, flare, flare.',
  radio_welcome: 'Welcome back. Nicely done.',
};

/** first line on the loading screen for somebody without a single jump on record */
export const FIRST_JUMP = 'First jump? There is nothing to press until you are in the air. After that, one hint at a time.';

const COPY: Record<SiteId, SiteCopy> = {
  giza: {
    brief: 'The ramp comes down and four of you run off the end of it, out over the last of the ancient wonders still standing. For almost four thousand years nothing on Earth was taller. You will be looking down on it.',
    landing: 'Open sand, beside the pyramids',
    loading: ['The Great Pyramid holds about 2.3 million blocks. It was 146 metres tall when it was finished and has lost about eight since.', 'Its sides point to true north to within about a fifteenth of a degree. Nobody is certain how that was done.', 'It was once cased in polished white limestone. Most of that stone went into the buildings of Cairo.', 'Four engines and an open ramp. You will not hear much, so watch the light.'],
    calls: {
      door: 'Ramp.',
      spot_check: 'Pyramids in sight. Good spot.',
      climb_out: 'To the edge of the ramp.',
      clear: 'Clear of traffic. Clear below.',
      radio_canopy_good: 'Good canopy. Stay on the desert side, well clear of the pyramids.',
      radio_landing_pattern: 'Open sand ahead. Into the wind, hands up.',
      radio_welcome: 'Welcome to Giza. They have been waiting a while.',
    },
    places: [['Khufu', 29.9792, 31.1342], ['Khafre', 29.9761, 31.1308], ['Menkaure', 29.9725, 31.1283], ['Sphinx', 29.9753, 31.1376]],
  },
  palm: {
    brief: 'The Gulf is flat calm and the fronds still throw long shadows. You leave the Twin Otter above the towers of the Marina and fly back to a strip of grass beside the trunk.',
    landing: 'Grass, beside the runway',
    loading: ['The island is dredged sand, about 94 million cubic metres of it, sprayed into place by ships steering with satellite navigation.', 'The crescent is a breakwater eleven kilometres long. Its two gaps let the tide change the water between the fronds.', 'At terminal velocity the air pushes up with exactly your own weight. It feels less like falling than like lying on wind.', 'The sea is glass this early. Judge your height by the altimeter, not the water.'],
    calls: {
      spot_check: 'Trunk, crescent, runway. Spot\u2019s good.',
      clear: 'Clear of traffic. Clear below.',
      radio_canopy_good: 'Good canopy. Stay over the grass, clear of the runway.',
      radio_landing_pattern: 'Turn into wind, over the grass. Hands up.',
      radio_welcome: 'Welcome to the Palm. That was a good one.',
    },
    places: [['Palm Jumeirah', 25.1185, 55.138], ['Dubai Marina', 25.0772, 55.1398]],
  },
  alps: {
    brief: 'You step off the skid higher than the summits and fall past the snow line into a valley with walls of bare limestone. The meadow is narrow, so open early and stay in the middle.',
    landing: 'Hay meadow, valley floor',
    loading: ['Seventy-two waterfalls drop into this valley. Staubbach alone falls almost three hundred metres.', 'The Tr\u00fcmmelbach carries the meltwater of the Eiger, M\u00f6nch and Jungfrau down through the inside of the mountain, up to twenty thousand litres a second.', 'Ice cut this valley. That is why the floor is flat and the walls stand straight up.', 'The rotor wash is cold. Keep your chin down until you are clear of it.'],
    calls: {
      door: 'Door\u2019s open. Mind the skid.',
      spot_check: 'Meadow\u2019s in sight. Mist is burning off.',
      climb_out: 'Out on the skid. Hold the strut.',
      radio_canopy_good: 'Good canopy. Stay in the middle of the valley, away from the walls.',
      radio_landing_pattern: 'Long meadow, straight ahead. Into the wind.',
      radio_welcome: 'Welcome to Lauterbrunnen.',
    },
    places: [['Lauterbrunnen', 46.5935, 7.9091], ['Wengen', 46.6053, 7.9222], ['M\u00fcrren', 46.5592, 7.8923]],
  },
  canyon: {
    brief: 'The storms have moved east and the last sun is coming in level with the rim. Below it the walls go down through nearly two billion years of rock. Parachuting into the park is illegal; here you can.',
    landing: 'Desert scrub, above the river',
    loading: ['The Colorado needed roughly five or six million years to cut its way down here. The rock was already very old.', 'The dark stone in the inner gorge is about 1.7 billion years old, more than a third of the age of the Earth.', 'From end to end the canyon is 446 kilometres long. At its widest, the rims are 29 kilometres apart.', 'Warm air rises off the rock late in the day. Expect a few bumps under the canopy.'],
    calls: {
      spot_check: 'River\u2019s behind us, platform\u2019s below. Good spot.',
      clear: 'Clear below. Nothing but canyon.',
      radio_canopy_good: 'Good canopy. Stay over the platform, well back from the river.',
      radio_landing_pattern: 'Flat ground ahead. Into wind, hands up.',
      radio_welcome: 'You\u2019re down. It\u2019s a long walk out.',
    },
    places: [['Phantom Ranch', 36.1055, -112.0947], ['South Rim', 36.0580, -112.1300]],
  },
  everest: {
    brief: 'You breathe oxygen until the count, with four of the six highest mountains on Earth in the door. The landing is higher than most jumps begin, and the thin air makes everything faster.',
    landing: 'Gravel airstrip, above Namche',
    loading: ['There is less than half the air at the door. On the summit of Everest there is about a third.', 'The white plume on the summit is snow and ice, blown off the ridge by the jet stream.', 'Syangboche is one of the highest airstrips in the world. Most people need days to walk up to it.', 'Thin air makes everything quicker: the fall, the canopy and the landing.'],
    calls: {
      two_minutes: 'Two minutes. Stay on the oxygen.',
      thirty_seconds: 'Thirty seconds. Last deep breaths.',
      door: 'Door. It\u2019s cold, keep moving your hands.',
      spot_check: 'Airstrip\u2019s below. That\u2019s Everest, on the nose.',
      climb_out: 'Mask off. Climb out.',
      radio_canopy_good: 'Good canopy. It\u2019ll feel fast, that\u2019s the altitude. Head for the strip.',
      radio_landing_pattern: 'Line up with the strip. You\u2019ll carry more speed than you\u2019re used to.',
      radio_flare: 'Flare now, all the way down.',
      radio_welcome: 'Welcome to Syangboche. Breathe slowly.',
    },
    places: [['Namche Bazaar', 27.8069, 86.714], ['Khumjung', 27.8203, 86.7172]],
  },
};

const GENERIC: SiteCopy = {
  brief: '', landing: 'Open ground', calls: {}, places: [],
  loading: ['Handles, chest strap, leg straps. Then once more.', 'Look at the horizon, not at the ground.', 'Arch, and let the air do the work.'],
};

export const siteCopy = (s: SiteDef): SiteCopy => COPY[s.id] ?? { ...GENERIC, brief: s.tagline };
export const callText = (s: SiteDef, id: CallId, over?: CallText): string => over?.[id] ?? siteCopy(s).calls[id] ?? CALLS[id];
/** a transport carries a loadmaster where the others have a jumpmaster */
export const speaker = (s: SiteDef, id: CallId) => (id.startsWith('radio') ? 'Radio' : id === 'thirty_seconds' ? 'Pilot' : s.aircraft === 'c130' ? 'Loadmaster' : 'Jumpmaster');

export function verdict(st: JumpStats): { head: string; tail: string } {
  const own = ownVerdict(st);
  // the sim's own judgement leads: its first sentence is the headline, the rest (or a plain description) follows
  const m = /^(.+?)\.\s*(.*)$/.exec(st.rating.trim());
  return m ? { head: m[1]!, tail: m[2] || own.tail } : own;
}

function ownVerdict(st: JumpStats): { head: string; tail: string } {
  const d = st.distanceToTarget;
  const tail = d < 3 ? 'Close enough to touch the target.' : d < 25 ? 'A few steps from the centre.' : d < 120 ? 'A short walk from the centre.' : d < 800 ? 'A long walk from where you aimed.' : 'A very long walk from where you aimed.';
  switch (st.landedOn) {
    case 'water': return { head: 'In the water', tail: 'Unclip, swim clear of the lines, and wave at the boat.' };
    case 'roof': return { head: 'On a roof', tail: 'Collapse the canopy before the wind finds it.' };
    case 'rough': return { head: 'On rough ground', tail };
    case 'sand': return { head: 'In the sand', tail };
    default: return { head: d < 3 ? 'Dead centre' : d < 25 ? 'On target' : d < 120 ? 'On the field' : 'Off the field', tail };
  }
}

export function softness(st: JumpStats): string {
  const v = Math.hypot(st.landingSink, st.landingSpeed * 0.25);
  return v < 1.6 ? 'Feather-soft' : v < 2.8 ? 'Soft' : v < 4.2 ? 'Firm' : v < 6 ? 'Hard' : 'Brutal';
}
