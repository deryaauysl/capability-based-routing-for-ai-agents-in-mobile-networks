"""Access-link radio model (M8): distance -> path loss -> SNR -> TBLER -> retransmissions.

- Path loss: 3GPP TR 38.901 Table 7.4.1-1, UMi-Street Canyon NLOS:
      PL = max(PL_UMi-LOS, PL'_UMi-NLOS),  PL' = 35.3 log10(d3D) + 22.4 + 21.3 log10(fc) - 0.3 (hUT - 1.5)
- Shadow fading: log-normal, N(0, RADIO_SHADOW_STD_DB) in dB, one value per link per request,
  the same for all retransmissions of that request; no spatial correlation.
- SNR = tx power - (path loss + shadow fading) - noise power (kTB + noise figure).
- TBLER(SNR) per packet size comes from data/radio_table.npz, built offline with Sionna SYS
  PHYAbstraction (scripts/build_radio_table.py). Sionna is never imported here.
- Each transmission fails with probability TBLER; up to RADIO_MAX_RETX retransmissions.
"""

import numpy as np

import config

_C = 299_792_458.0
_table = None


def _load_table():
    global _table
    if _table is None:
        _table = dict(np.load(config.RADIO_TABLE_FILE))
    return _table


def path_loss_db(d2d):
    """UMi-Street Canyon NLOS path loss (dB) for 2D distance d2d (m)."""
    d2d = max(float(d2d), config.RADIO_MIN_D2D_M)
    fc, hbs, hut = config.RADIO_FC_GHZ, config.RADIO_H_BS_M, config.RADIO_H_UT_M
    d3d = np.hypot(d2d, hbs - hut)
    d_bp = 4 * (hbs - 1) * (hut - 1) * fc * 1e9 / _C          # breakpoint distance d'BP
    if d2d <= d_bp:
        pl_los = 32.4 + 21 * np.log10(d3d) + 20 * np.log10(fc)
    else:
        pl_los = (32.4 + 40 * np.log10(d3d) + 20 * np.log10(fc)
                  - 9.5 * np.log10(d_bp ** 2 + (hbs - hut) ** 2))
    pl_nlos = 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(fc) - 0.3 * (hut - 1.5)
    return max(pl_los, pl_nlos)


def noise_dbm():
    return (config.RADIO_THERMAL_NOISE_DBM_HZ + 10 * np.log10(config.RADIO_BANDWIDTH_HZ)
            + config.RADIO_NOISE_FIGURE_DB)


def snr_db(d2d):
    return config.RADIO_TX_POWER_DBM - path_loss_db(d2d) - noise_dbm()


def tbler(snr, method):
    """Transport-block error rate of one transmission of `method`'s request packet."""
    t = _load_table()
    return float(np.interp(snr, t["snr_db"], t[f"tbler_{method}"]))


def resource_elements(method):
    """Resource elements used by one transmission of `method`'s request packet."""
    return int(_load_table()[f"num_re_{method}"])


def transmit(d2d, method, u, shadow_db=0.0):
    """Send one packet over a link of length d2d (m) with shadow fading shadow_db (dB).

    `u` holds one uniform random number per attempt (shared by both methods for fairness):
    attempt k fails if u[k] < TBLER. Returns (delivered, number_of_retransmissions).
    """
    p = tbler(snr_db(d2d) - shadow_db, method)
    for k in range(config.RADIO_MAX_RETX + 1):
        if u[k] >= p:
            return True, k
    return False, config.RADIO_MAX_RETX
