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

MAX_SHIFT_SECONDS = 0.40
MIN_LEAD_SECONDS = 0.03
NEIGHBOUR_GAP_SECONDS = 0.08
MIN_PAUSE_SECONDS = 0.15
MAX_PAUSE_CHANGE_SECONDS = 0.50
MIN_COST_DROP_SECONDS = 0.10
RUNG_ORDER = ["timing_placed", "timing_pauses"]
SIDECAR_NAME = "timing.json"
DISABLE_ENV = "DUB_DISABLE_TIMING_FIT"
