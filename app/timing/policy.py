"""Global timing measurement and fit policy."""

# All timing constants, global for every line of every video (owner decisions 2026-12-20).
FRAME_SECONDS = 0.01  # detector frame
SPEECH_RANGE_DB = 30.0  # a frame is speech within this range of the line's loudest frame
MERGE_GAP_SECONDS = 0.12  # shorter gaps are inside a word or phrase
PAUSE_SECONDS = 0.25  # a gap this long or longer inside a line is a pause
STRAY_PAUSE_SECONDS = 0.35  # an Arabic pause this long over an English phrase is stray
ONSET_TOLERANCE = 0.12  # onset error allowed either way (about three frames at 24 fps)
END_EARLY_TOLERANCE = 0.30  # stopping early is less noticeable than running late
END_LATE_TOLERANCE = 0.12
PAUSE_TOLERANCE = 0.25  # matched pause error allowed either way
MAX_CUE_MARGIN_SECONDS = 0.5  # limit the search outside a subtitle
NOISE_FLOOR_PERCENTILE = 10  # estimate the quiet background without requiring absolute silence
NOISE_MARGIN_DB = 6.0  # keep the estimated floor below the activity threshold
MIN_CONTRAST_DB = SPEECH_RANGE_DB + NOISE_MARGIN_DB
# A sustained local pedestal can be absent from the clip floor (e.g. music bleed).
BLEED_STATIONARITY_DB = 3.0
CUE_BLEED_PEAK_SEPARATION_DB = 12.0
BLEED_EDGE_SECONDS = 0.15  # require sustained elevated power, not a few quiet speech frames
BLEED_EDGE_PERCENTILES = (10, 90)
BLEED_DECAY_DROP_DB = 2.0
BLEED_EDGE_LOW_DB = 42.0  # allow modulation dips below the activity range
BLEED_DECAY_BLOCKS = 3  # compare median power across successive parts of an edge
BLEED_EDGE_SEPARATION_DB = 18.0  # distinguish the plateau from soft voiced speech
DETACHED_WORD_SECONDS = 0.15  # short detached clicks are not words
GAP_QUIET_FRAMES = 3  # average over a few frames instead of cutting at a single dip

MAX_SHIFT_SECONDS = 0.40  # avoid moving speech far from its subtitle
MIN_LEAD_SECONDS = 0.03  # retain a little context before the attack
NEIGHBOUR_GAP_SECONDS = 0.08  # avoid crowding adjacent takes
MIN_PAUSE_SECONDS = 0.15  # preserve breathing room even if the detector changes
PAUSE_FLOOR_SECONDS = max(MIN_PAUSE_SECONDS, PAUSE_SECONDS) + FRAME_SECONDS  # retain detector recognition
MAX_PAUSE_CHANGE_SECONDS = 0.50  # cap cumulative edits, not just net movement
MIN_COST_DROP_SECONDS = 0.10  # ignore imperceptibly small wins
RETAKE_EXCESS_SECONDS = 0.10  # regenerate only when the speech itself is long
MIN_RETAKE_FRACTION = 0.80  # avoid asking the provider to rush
MAX_CHARACTERS_PER_SECOND = 17  # keep speech intelligible
MAX_RETAKES = 2  # limit retries of the same words
STRETCH_LATE_SECONDS = 0.25  # reserve stretching for modest residual drift
MAX_STRETCH_FACTOR = 1.08  # preserve natural delivery
MAX_SPEEDUP = 1.30  # bound combined acceleration against the original
EXTRA_TAKES_PER_LINE = 0.75  # bound additional synthesis across the dub
EXTRA_WALL_FRACTION = 0.50  # limit fitting overhead relative to the first pass
STAGE_MARGIN_SECONDS = 45  # reserve worker shutdown and manifest publication
TARGET_SPEECH_KEY = "targetSpeechSeconds"  # optional measured target carried on provider input
RUNG_ORDER = ["timing_placed", "timing_pauses", "timing_retake", "timing_stretch"]  # cheapest fixes first
SIDECAR_NAME = "timing.json"  # diagnostic artifact, independent of export
DISABLE_ENV = "DUB_DISABLE_TIMING_FIT"  # leave every screened take untouched on opt-out
