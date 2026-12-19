"""All simulation parameters in one place (CLAUDE.md, Section 12: no magic numbers in code)."""

import os

# ---------------------------------------------------------------- paths
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
REPORT_DIR = os.path.join(ROOT_DIR, "report")

CAPABILITIES_FILE = os.path.join(DATA_DIR, "capabilities.json")
REQUESTS_FILE = os.path.join(DATA_DIR, "requests.json")
EMBEDDINGS_CACHE = os.path.join(DATA_DIR, "embeddings.npz")
RADIO_TABLE_FILE = os.path.join(DATA_DIR, "radio_table.npz")   # built offline by Sionna (M8)

# ---------------------------------------------------------------- embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------- topology (Section 5.1)
NUM_CORE_ROUTERS = 3          # fully connected to each other
GRID_ROWS = 3                 # 3 x 3 grid of cells -> 9 base stations
GRID_COLS = 3
CELL_SIZE_M = 100.0           # each cell is 100 m x 100 m
AREA_WIDTH_M = GRID_COLS * CELL_SIZE_M   # 300 m
AREA_HEIGHT_M = GRID_ROWS * CELL_SIZE_M  # 300 m
BS_PER_CORE = 3               # each core router serves 3 base stations

# ---------------------------------------------------------------- mobility (Section 5.2)
AGENT_SPEED = 1.0             # m per time step (default setting)

# ---------------------------------------------------------------- delay model (Section 5.3)
HOP_DELAY_MS = 2.0            # delay per link hop

# ---------------------------------------------------------------- simulation / requests (Section 5.4)
NUM_STEPS = 100               # time steps per simulation run
REQUESTS_PER_STEP = 3         # random requests generated each step
VERBOSE_TRACES = 5            # requests traced hop by hop with --verbose

# ---------------------------------------------------------------- proposed routing (Section 7)
SUMMARY_PERIOD = 10           # periodic summary refresh every N steps
MATCH_THRESHOLD = 0.5         # BS delivers locally if best similarity >= this
TTL = 10                      # max hops per request
SUMMARY_TYPE = "full"         # "full" (all vectors) or "mean" (one averaged vector per neighbor)

# ---------------------------------------------------------------- baseline (Section 8)
REGISTRY_NODE = "core_0"      # central registry lives at core router 0
REGISTRY_UPDATE_DELAY = 2     # steps until registry learns about a handover

# ---------------------------------------------------------------- overhead in bytes (decision 2026-11-28)
VECTOR_BYTES = 384 * 4        # one float32 all-MiniLM-L6-v2 vector
REGISTRATION_BYTES = 16       # one registry registration message (agent id + BS id)

# ---------------------------------------------------------------- radio access link (M8, decision 2026-11-28)
# Applies only to requester <-> BS and BS <-> target agent. Path loss: 3GPP TR 38.901 UMi-Street Canyon
# NLOS + log-normal shadow fading (one value per link per request, no spatial correlation).
# SNR -> TBLER from a table built offline with Sionna SYS PHYAbstraction
# (scripts/build_radio_table.py); the simulation only reads that table.
USE_RADIO = False             # default for single runs; experiments.py runs Exp 1-2 both off and on
RADIO_FC_GHZ = 3.5            # carrier frequency
RADIO_H_BS_M = 10.0           # BS antenna height (UMi default)
RADIO_H_UT_M = 1.5            # requester / agent antenna height
RADIO_MIN_D2D_M = 10.0        # UMi path loss valid for d2D >= 10 m; shorter distances are clamped
RADIO_SHADOW_STD_DB = 7.82    # TR 38.901 Table 7.4.1-1, UMi-Street Canyon NLOS shadow fading sigma
RADIO_TX_POWER_DBM = 23.0     # same transmit power for uplink and downlink (simplification)
RADIO_BANDWIDTH_HZ = 20e6     # noise bandwidth
RADIO_NOISE_FIGURE_DB = 9.0
RADIO_THERMAL_NOISE_DBM_HZ = -174.0
# One fixed MCS for both methods, chosen by a fading-margin rule in scripts/build_radio_table.py:
# the highest MCS whose TBLER for the larger (proposed) packet is <= RADIO_MCS_TARGET_TBLER at the
# design SNR = SNR at the cell corner - RADIO_MCS_FADE_MARGIN_DB (one shadow-fading sigma).
# The chosen index is stored in data/radio_table.npz.
RADIO_MCS_TARGET_TBLER = 0.10
RADIO_MCS_FADE_MARGIN_DB = RADIO_SHADOW_STD_DB
RADIO_MCS_CANDIDATES = range(0, 29)   # NR MCS table 1 (64-QAM), indices 0-28
RADIO_MCS_TABLE = 1           # 5G NR MCS table index (Sionna convention)
RADIO_MCS_CATEGORY = 1        # 1 = PDSCH tables (same tables used for both link directions)
RADIO_MAX_RETX = 3            # retransmissions after the first attempt (4 attempts in total)
RADIO_RETX_DELAY_MS = 2.0     # extra delay per retransmission
REQUEST_BASE_BYTES = 200      # request packet without vector (sentence + headers), both methods
REQUEST_PROPOSED_BYTES = REQUEST_BASE_BYTES + VECTOR_BYTES   # proposed request also carries q
RADIO_SNR_GRID_DB = (-5.0, 30.0, 0.1)   # (min, max, step) of the offline SNR -> TBLER table
# Slot capacity, only to check whether one request fits in one slot (airtime is not modelled):
RADIO_SCS_KHZ = 30            # subcarrier spacing
RADIO_NUM_PRB = 51            # TS 38.101-1 Table 5.3.2-1: 20 MHz at 30 kHz SCS
RADIO_DATA_SYMBOLS_PER_SLOT = 11   # 14 OFDM symbols - 2 control - 1 DMRS (assumption)
RADIO_DATA_RE_PER_SLOT = RADIO_NUM_PRB * 12 * RADIO_DATA_SYMBOLS_PER_SLOT   # 6,732

# ---------------------------------------------------------------- experiments (Section 10)
SEEDS = [0, 1, 2, 3, 4]
EXP2_SPEEDS = [0, 1, 2, 5, 10]           # m per time step
EXP3_SUMMARY_TYPES = ["full", "mean"]
