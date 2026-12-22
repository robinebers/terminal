"""Data-driven façade styles and the per-site rules that pick them. Everything the shader needs is numbers in STYLES; nothing in the
renderer knows about Dubai. Colours are linear albedo (walls) or linear F0 (glass)."""
import re

# defaults for every field; order below is the GPU layout (12 vec4 per style)
D = dict(
    wall=(.55, .52, .47), wallRough=.82,
    glass=(.08, .09, .1), glassRough=.07,
    bay=3.6, floor=3.5, mx=.5, sill=.9,            # bay width, storey height, side margin of the opening, sill height (m)
    head=.45, recess=.18, balcony=1.5, balPeriod=0,  # head height above the opening, reveal depth, balcony depth, pattern length in bays (0 = none)
    balMask=0, rail=1, nx=2, ny=1,                  # which bays of the pattern are balconies (bits), railing 1 glass 2 solid 3 bars, panes per opening
    mull=.07, mullLum=.35, spandrel=0., slab=0.,     # mullion width, mullion albedo, opaque glass spandrel height (m), projecting slab line height (m)
    accent=(.3, .3, .3), accentEvery=0,              # vertical accent strip every n bays (0 = none, negative = horizontal band every n floors)
    ground=1, groundH=5., mech=0, arch=0.,           # ground floor 0 same 1 shopfront 2 lobby glass 3 plain; height; mechanical floor every n storeys; arched heads
    pil=0., pilEvery=1, curtains=.55, dirt=.35,      # pilaster width (m), every n bays, share of drawn curtains, dirt
    kind=0, jitter=.08, tilt=.004, lit=.03,
    surf=0, trim=0., pal=0, shut=0.,                 # wall surface 0 render 1 rubble masonry 2 timber beams 3 vertical boards 4 ashlar; painted surround of openings (m); paint palette 1 Himalaya 2 Alps 3 white 4 brown; share of windows with shutters
    baseH=0., flower=0., door=0., plank=.2,          # rendered ground storey under timber (m); share of flower boxes; share of walls with a door; course / board size (m)          # 0 façade, 1 plain, 2 ribbed metal, 3 fabric, 4 roof plant; colour jitter; pane tilt (rad); lit windows
)
ORDER = ['wall', 'wallRough', 'glass', 'glassRough', 'bay', 'floor', 'mx', 'sill', 'head', 'recess', 'balcony', 'balPeriod', 'balMask', 'rail', 'nx', 'ny', 'mull', 'mullLum', 'spandrel', 'slab',
         'accent', 'accentEvery', 'ground', 'groundH', 'mech', 'arch', 'pil', 'pilEvery', 'curtains', 'dirt', 'kind', 'jitter', 'tilt', 'lit', 'surf', 'trim', 'pal', 'shut', 'baseH', 'flower', 'door', 'plank']

VI = dict(ground=0, balPeriod=0, lit=.02, curtains=.55, dirt=.45, wallRough=.88, mull=.05, mullLum=.5, jitter=.14, glassRough=.06, door=.5)      # village base
CW = dict(sill=0., head=0., mx=0., recess=.05, balPeriod=0, curtains=.3, dirt=.15, nx=2, ny=1, spandrel=1.0, ground=2, wallRough=.4, mull=.06)     # curtain wall base
STYLES = {
    'plain': dict(kind=1),
    'plant': dict(kind=4, wall=(.5, .5, .49), wallRough=.6),
    'gardenwall': dict(kind=1, wall=(.6, .54, .44), dirt=.5),
    'fabric': dict(kind=3, wall=(.8, .8, .78), wallRough=.7),
    'steel_white': dict(kind=1, wall=(.72, .73, .74), wallRough=.35, dirt=.1),
    'steel_grey': dict(kind=1, wall=(.42, .43, .45), wallRough=.35, dirt=.1),
    'asphalt': dict(kind=1, wall=(.08, .08, .083), wallRough=.92, dirt=.3),
    'concrete': dict(kind=1, wall=(.42, .4, .37), wallRough=.85, dirt=.5),
    # --- glass towers
    'cw_blue': dict(CW, glass=(.13, .2, .26), wall=(.3, .33, .36), bay=3., floor=3.9, mech=22, mullLum=.3),
    'cw_green': dict(CW, glass=(.11, .2, .2), wall=(.33, .37, .36), bay=3., floor=3.8, mech=20),
    'cw_silver': dict(CW, glass=(.27, .29, .31), wall=(.5, .51, .52), bay=3.2, floor=3.9, mullLum=.5, slab=.25),
    'cw_bronze': dict(CW, glass=(.26, .19, .12), wall=(.34, .27, .19), bay=3., floor=3.8, mullLum=.22),
    'cw_dark': dict(CW, glass=(.09, .11, .13), wall=(.12, .13, .14), bay=3., floor=3.9, mullLum=.1, mech=18),
    'glass_slab': dict(CW, glass=(.12, .18, .21), wall=(.72, .72, .7), bay=3.4, floor=3.6, slab=.55, spandrel=0., curtains=.5, mullLum=.45, recess=.12),      # white slab lines, full-height glass
    'burj': dict(CW, glass=(.25, .28, .31), wall=(.45, .47, .49), bay=1.4, floor=3.3, nx=1, spandrel=1.1, mullLum=.62, mull=.14, mech=30),
    'atrium': dict(CW, glass=(.14, .19, .23), wall=(.6, .61, .62), bay=4., floor=4., nx=2, ny=2, spandrel=0., mullLum=.55),
    # --- residential towers
    'white_balcony': dict(wall=(.7, .69, .66), bay=3.7, floor=3.35, balPeriod=4, balMask=0b0011, rail=1, mx=.35, sill=.35, slab=.22),
    'podium': dict(wall=(.6, .57, .51), glass=(.12, .15, .17), bay=5.2, floor=4.4, mx=.45, sill=.5, head=.7, recess=.35, ground=1, groundH=5.5, nx=3, ny=1, curtains=.2, slab=.3, pil=.6, pilEvery=2, jitter=.06),
    'podium_louvre': dict(wall=(.58, .56, .52), glass=(.05, .05, .05), glassRough=.6, bay=4.2, floor=3.1, mx=.12, sill=1.05, head=.2, recess=.8, ground=1, groundH=5.5, nx=1, ny=1, curtains=0., slab=.25, pil=.5, pilEvery=2, jitter=.06, lit=0.),
    'white_strip': dict(wall=(.72, .71, .69), glass=(.1, .15, .18), bay=4., floor=3.4, balPeriod=1, balMask=1, balcony=1.7, rail=1, slab=.3, mx=0., sill=0., head=.3),    # Emaar Beachfront: continuous glazed terraces
    'emaar': dict(wall=(.74, .73, .71), glass=(.1, .15, .18), bay=4.2, floor=3.35, balPeriod=5, balMask=0b01110, balcony=1.9, rail=1, slab=.34, mx=.25, sill=.1, head=.35, curtains=.6, dirt=.15),
    'beige_balcony': dict(wall=(.58, .48, .35), bay=3.6, floor=3.35, balPeriod=4, balMask=0b1001, rail=3, mx=.6, sill=.8, slab=.2),
    'beige_grid': dict(wall=(.6, .51, .39), bay=3.4, floor=3.4, mx=.75, sill=.9, head=.6, recess=.25, accentEvery=4, accent=(.42, .32, .22)),
    'white_grid': dict(wall=(.66, .65, .62), bay=3.3, floor=3.4, mx=.6, sill=.85, head=.55, recess=.22),
    'grey_blue_mix': dict(wall=(.5, .51, .52), glass=(.1, .17, .22), bay=3.4, floor=3.45, mx=.1, sill=.2, head=.3, recess=.12, accentEvery=3, accent=(.68, .68, .66), balPeriod=6, balMask=0b100001, slab=.2),
    'jbr': dict(wall=(.6, .47, .3), glass=(.065, .1, .092), bay=3.9, floor=3.45, mx=.85, sill=.75, head=.55, recess=.32, balPeriod=5, balMask=0b01010, balcony=1.4, rail=2, arch=0., accentEvery=0,
                accent=(.42, .27, .15), pil=.7, pilEvery=5, slab=.14, dirt=.45, jitter=.05),
    'jbr_arch': dict(wall=(.62, .49, .32), glass=(.05, .06, .07), bay=4.6, floor=6.5, mx=1., sill=.6, head=1., recess=.6, arch=1., pil=.6, pilEvery=1, ground=1, groundH=6.),
    'tan_blue': dict(wall=(.55, .45, .33), glass=(.09, .17, .24), bay=3.4, floor=3.5, mx=.3, sill=.5, head=.35, recess=.15, accentEvery=2, accent=(.6, .55, .46), balPeriod=8, balMask=0b10000001),
    'pink_atlantis': dict(wall=(.68, .47, .35), glass=(.05, .07, .08), bay=4.2, floor=3.6, mx=.7, sill=.35, head=.7, recess=.3, balPeriod=2, balMask=0b01, balcony=1.2, rail=2, arch=.6, pil=.5, pilEvery=2, ground=1, jitter=0., dirt=.2, slab=.12),
    'royal': dict(wall=(.76, .74, .7), glass=(.1, .13, .15), bay=4.4, floor=3.2, mx=.05, sill=.05, head=.3, recess=.2, balPeriod=1, balMask=1, balcony=2.2, rail=1, slab=.42, jitter=0., dirt=.1, curtains=.5),
    'hotel_white': dict(wall=(.7, .68, .64), bay=4., floor=3.5, mx=.4, sill=.1, head=.5, balPeriod=1, balMask=1, balcony=1.3, rail=1, slab=.25, curtains=.65),
    'hotel_beige': dict(wall=(.62, .53, .41), bay=4., floor=3.5, mx=.6, sill=.1, head=.6, balPeriod=1, balMask=1, balcony=1.3, rail=3, slab=.2, curtains=.65),
    'wave': dict(CW, glass=(.16, .25, .31), wall=(.72, .73, .73), bay=4., floor=3.4, slab=.5, spandrel=0., mullLum=.6, recess=.2, curtains=.5),
    'five': dict(wall=(.74, .73, .71), glass=(.1, .14, .17), bay=4.2, floor=3.6, mx=.2, sill=.05, head=.45, balPeriod=1, balMask=1, balcony=1.8, rail=1, slab=.4, jitter=0.),
    # --- mid and low rise
    'mid_beige': dict(wall=(.58, .5, .39), bay=3.6, floor=3.4, mx=.8, sill=.9, head=.6, recess=.2, balPeriod=4, balMask=0b0100, rail=2),
    'mid_white': dict(wall=(.66, .64, .6), bay=3.6, floor=3.4, mx=.75, sill=.9, head=.6, recess=.2, balPeriod=3, balMask=0b010, rail=1),
    'mid_glass': dict(CW, glass=(.12, .18, .21), wall=(.5, .5, .49), bay=3.4, floor=3.8, slab=.3),
    'shoreline': dict(wall=(.6, .47, .31), bay=3.8, floor=3.3, mx=.8, sill=.4, head=.6, recess=.28, balPeriod=3, balMask=0b101, balcony=1.5, rail=2, accentEvery=0, pil=.5, pilEvery=3, slab=.15, arch=.35),
    'villa': dict(wall=(.68, .6, .48), bay=4.4, floor=3.7, mx=1.35, sill=.75, head=.9, recess=.22, ground=0, curtains=.6, lit=.01, jitter=.1, nx=2, arch=.3),
    'villa_modern': dict(wall=(.74, .73, .7), bay=5.2, floor=3.7, mx=.8, sill=.1, head=.7, recess=.35, ground=0, curtains=.7, lit=.02, jitter=.08, nx=3),
    'townhouse': dict(wall=(.66, .57, .44), bay=4., floor=3.5, mx=1.2, sill=.9, head=.8, recess=.2, ground=0, curtains=.8, jitter=.1, nx=2),
    'mall': dict(kind=0, wall=(.62, .57, .48), bay=9., floor=9., mx=2.4, sill=.0, head=3.6, recess=.4, ground=1, groundH=6., nx=4, ny=2, curtains=0., jitter=.08),
    'shed': dict(kind=2, wall=(.55, .55, .53), wallRough=.5, bay=6., floor=9., jitter=.16),
    'hangar': dict(kind=2, wall=(.74, .74, .72), wallRough=.45, bay=6., floor=9., jitter=0.),
    'mosque': dict(wall=(.72, .69, .62), bay=3.8, floor=8., mx=1.2, sill=.8, head=1.4, recess=.3, arch=1., ground=0, curtains=0., nx=1),
    'construction': dict(wall=(.38, .36, .33), glass=(.03, .03, .03), glassRough=.6, bay=6.5, floor=3.6, mx=.35, sill=0., head=.28, recess=2.5, balPeriod=1, balMask=1, balcony=3., rail=0, slab=.28, curtains=0., lit=0., ground=0, dirt=.7),
    'chalet_plain': dict(wall=(.2, .11, .055), bay=2.6, floor=2.7, mx=.75, sill=.9, head=.5, recess=.12, ground=3, groundH=2.8, curtains=.7, mullLum=.7, jitter=.25, dirt=.5, balPeriod=0),
    # --- villages. Khumbu: rubble walls, bare or lime-washed; painted timber windows; Bernese Oberland: dark larch over a rendered ground floor
    'khumbu_stone': dict(VI, wall=(.3, .275, .24), surf=1, trim=.12, pal=1, plank=.2, bay=2.5, floor=2.6, mx=.72, sill=.75, head=.45, recess=.16, nx=2, ny=2),
    'khumbu_white': dict(VI, wall=(.62, .6, .55), surf=1, trim=.13, pal=1, plank=.22, bay=2.5, floor=2.6, mx=.7, sill=.75, head=.45, recess=.16, nx=2, ny=2),
    'khumbu_lodge': dict(VI, wall=(.42, .38, .32), surf=4, trim=.12, pal=1, plank=.18, bay=2.3, floor=2.6, mx=.42, sill=.7, head=.4, recess=.14, nx=3, ny=1, curtains=.5),
    'gompa': dict(VI, wall=(.36, .07, .045), surf=1, trim=.2, pal=5, plank=.24, bay=3., floor=3.2, mx=.85, sill=.9, head=.6, recess=.2, nx=2, ny=2),
    'drystone': dict(VI, kind=1, wall=(.27, .25, .22), surf=1, plank=.2, jitter=.12),
    'chalet': dict(VI, wall=(.088, .054, .034), surf=2, trim=.08, pal=3, shut=.75, baseH=2.6, flower=.55, door=.5, plank=.17, bay=2.35, floor=2.65, mx=.68, sill=.85, head=.5, recess=.1, nx=2, ny=2, jitter=.22),
    'chalet_light': dict(VI, wall=(.19, .118, .068), surf=2, trim=.09, pal=3, shut=.6, baseH=2.6, flower=.5, door=.5, plank=.16, bay=2.4, floor=2.7, mx=.62, sill=.8, head=.45, recess=.1, nx=2, ny=2, jitter=.18),
    'alp_plaster': dict(VI, wall=(.66, .63, .55), surf=0, trim=.1, pal=4, shut=.8, flower=.4, door=.5, bay=2.7, floor=2.8, mx=.85, sill=.9, head=.5, recess=.15, nx=2, ny=2, jitter=.08),
    'alp_modern': dict(VI, wall=(.6, .59, .56), surf=0, bay=3.4, floor=3., mx=.45, sill=.5, head=.4, recess=.15, balPeriod=3, balMask=0b010, balcony=1.4, rail=1, nx=2, ny=1, jitter=.08),
    'barn': dict(VI, wall=(.092, .064, .045), surf=2, baseH=.7, door=.6, plank=.2, bay=4.5, floor=3.2, mx=1.8, sill=1.5, head=1., recess=.08, nx=1, ny=1, curtains=0., lit=0., jitter=.28, dirt=.6),
    'church_white': dict(VI, wall=(.76, .75, .71), surf=0, trim=.12, pal=6, bay=3.6, floor=6., mx=1.15, sill=1.3, head=1., recess=.35, arch=1., nx=2, ny=4, curtains=0., lit=0., jitter=0., dirt=.12),
    'log_lodge': dict(VI, wall=(.12, .065, .036), surf=2, trim=.1, pal=2, baseH=1., plank=.26, bay=3., floor=3., mx=.75, sill=.85, head=.5, recess=.12, nx=2, ny=2, jitter=.2),
    'drystone_house': dict(VI, wall=(.34, .22, .14), surf=1, trim=0., pal=4, plank=.26, bay=3.6, floor=3., mx=1.3, sill=.9, head=.7, recess=.3, nx=2, ny=2),
    'park_house': dict(VI, wall=(.3, .24, .18), surf=3, trim=.1, pal=4, plank=.22, bay=3.4, floor=2.9, mx=1., sill=.9, head=.55, recess=.12, nx=2, ny=1, jitter=.22),
    # --- Giza. surf 5 = concrete frame with brick infill, 6 = banded bedrock; negative shut = share of windowless party walls
    'pit': dict(kind=1, wall=(.05, .043, .035), jitter=0.),
    'tomb': dict(VI, kind=1, wall=(.36, .315, .25), surf=1, plank=.52, jitter=.16, dirt=.5),
    'temple': dict(VI, kind=1, wall=(.37, .325, .26), surf=1, plank=1.05, jitter=.08, dirt=.5),
    'temple_granite': dict(VI, kind=1, wall=(.19, .16, .143), surf=4, plank=1.2, jitter=.06, dirt=.3),
    'sphinx_rock': dict(VI, kind=1, wall=(.4, .345, .265), surf=6, plank=.9, jitter=0., dirt=.35),
    'sphinx_head': dict(VI, kind=1, wall=(.425, .36, .28), surf=7, plank=.5, jitter=0., dirt=.25),
    'sphinx_masonry': dict(VI, kind=1, wall=(.42, .37, .29), surf=4, plank=.3, jitter=0., dirt=.35),
    'sand_rubble': dict(VI, kind=1, wall=(.43, .365, .275), surf=0, plank=.38, jitter=.05, dirt=.2),
    'sand_bank': dict(VI, kind=6, wall=(.45, .37, .26), surf=0, jitter=0., dirt=0.),
    'fallen_stone': dict(VI, kind=1, wall=(.42, .36, .285), surf=7, plank=.4, jitter=0., dirt=.2),
    'cairo_brick': dict(VI, wall=(.235, .143, .102), surf=5, plank=.085, bay=3.3, floor=3.05, mx=1.05, sill=1.05, head=.65, recess=.2, balPeriod=4, balMask=0b0010, balcony=1.1, rail=2, shut=-.55, nx=2, ny=1, mullLum=.25, curtains=.35, jitter=.16, dirt=.6, lit=.015),
    'cairo_render': dict(VI, wall=(.45, .395, .315), bay=3.3, floor=3.05, mx=.95, sill=1., head=.6, recess=.2, balPeriod=3, balMask=0b010, balcony=1.15, rail=2, shut=-.4, nx=2, ny=1, mullLum=.3, curtains=.4, jitter=.2, dirt=.8, lit=.02, slab=.12),
    'cairo_grey': dict(VI, wall=(.4, .37, .325), bay=3.2, floor=3.05, mx=.8, sill=.95, head=.55, recess=.18, balPeriod=4, balMask=0b1010, balcony=1.1, rail=3, shut=-.35, nx=2, ny=1, curtains=.4, jitter=.16, dirt=.85, lit=.02, slab=.15),
    'gem': dict(kind=5, wall=(.56, .5, .4), wallRough=.5, bay=14., floor=14., dirt=.12, jitter=0., ground=0),
    'stone_house': dict(wall=(.36, .34, .31), bay=2.4, floor=2.8, mx=.75, sill=.8, head=.55, recess=.2, ground=0, curtains=.6, mullLum=.4, jitter=.2, dirt=.6, accent=(.1, .25, .4)),
    'plateau_plain': dict(VI, wall=(.475, .41, .31), surf=0, bay=3.6, floor=3.05, mx=1.25, sill=1.15, head=.7, recess=.16, balPeriod=0, shut=-.35, nx=2, ny=1, curtains=.3, lit=0., jitter=.12, dirt=.5),          # Giza plateau: ticket offices, posts, sheds (keep last: indices are stored)
}
NAMES = list(STYLES)
IDX = {n: i for i, n in enumerate(NAMES)}


def table():
    out = []
    for n in NAMES:
        s = dict(D, **STYLES[n]); row = []
        for k in ORDER: row += list(s[k]) if isinstance(s[k], tuple) else [float(s[k])]
        assert len(row) == 48, (n, len(row)); out.append(row)
    return out


def get(n, k): return STYLES[n].get(k, D[k])


# ---- roofs: 0 satellite image, 1 grey gravel/membrane, 2 pale concrete tiles, 3 fired-clay tiles (pitched), 4 metal sheet, 5 white membrane, 6 pool deck, 7 glass, 8 slate/shingle, 9 helipad, 10 pool water, 11 dusty roof in the record's colour
SAT, GRAVEL, PALE, TILE, METAL, WHITE, DECK, GLASSR, SLATE, HELI, POOL, DUST = range(12)

R = re.compile
PALM_NAMES = [  # first match wins: regex on the name, style, options (floor counts and colours are kept from OSM)
    (R('amwaj|rimal|bahar|sadaf|murjan [0-9]|shams|hilton dubai the walk|sheraton the walk|ocean view|al sahab', re.I), 'jbr', dict(crown='jbr')),
    (R('marina gate|damac heights|marina arcade|al seef tower$|silverene|stella maris|gateway|media one|concord', re.I), 'cw_blue', {}),
    (R('address.*resort|address jumeirah', re.I), 'glass_slab', {}),
    (R('beach vista|grand bleu|beach isle|marina vista|sunrise bay|south beach|palace beach|harbour residences|liv ', re.I), 'emaar', {}),
    (R('al fattan', re.I), 'cw_blue', {}), (R('emirates crown|marina crown|le reve|marina heights|horizon', re.I), 'white_balcony', {}),
    (R('ocean heights', re.I), 'grey_blue_mix', {}), (R('cayan', re.I), 'white_grid', {}), (R('ciel', re.I), 'cw_blue', {}), (R('sulafa|tamani|grosvenor|habtoor', re.I), 'tan_blue', {}),
    (R('tiger tower|marina quay|la riviera|cascades|al majara|marina residence', re.I), 'white_balcony', {}),
    (R('al mass|fairooz|murjan tower|mesk|anbar|al yass', re.I), 'beige_grid', dict(crown='dome')),
    (R('atlantis the royal|sky bridge', re.I), 'royal', {}), (R('atlantis hotel', re.I), 'pink_atlantis', {}),
    (R('palm tower', re.I), 'cw_silver', {}), (R('oceana|baltric', re.I), 'hotel_beige', {}), (R('five palm', re.I), 'five', {}),
    (R('index tower|central park|brookfield|obelisk', re.I), 'cw_silver', {}), (R('marriott marquis', re.I), 'cw_silver', {}), (R('burj khalifa', re.I), 'burj', {}),
    (R('emirates (office )?tower|jumeirah emirates', re.I), 'cw_silver', {}), (R('gevora', re.I), 'cw_bronze', {}), (R('almas', re.I), 'cw_blue', {}), (R('uptown', re.I), 'cw_dark', {}),
    (R('mall|souk|ibn battuta|forum', re.I), 'mall', {}),
]

# unnamed parts of multi-part buildings take the style of the place: x, z, radius, style, roof, options
PALM_PLACES = [
    (-797, 1921, 80, 'glass_slab', DECK, dict(crown='none')), (14045, -11918, 85, 'burj', GRAVEL, dict(crown='none')), (-750, -5350, 175, 'royal', DECK, dict(crown='none', only_part=1)), (14401, -13049, 85, 'cw_silver', GRAVEL, dict(crown='none')),
    (12395, -10594, 45, 'cw_silver', GRAVEL, dict(crown='spire')), (12463, -10672, 45, 'cw_silver', GRAVEL, dict(crown='spire')), (11928, -10249, 70, 'cw_dark', GRAVEL, {}), (636, 2292, 45, 'cw_blue', GRAVEL, dict(crown='none')), (683, 3213, 40, 'cw_dark', GRAVEL, dict(crown='none')),
    (1475, 147, 25, 'construction', PALE, dict(crown='none', raw=1)), (1085, 256, 25, 'cw_blue', GRAVEL, dict(crown='fin')),
]
