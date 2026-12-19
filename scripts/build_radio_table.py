"""Build the SNR (dB) -> transport-block error rate table with Sionna SYS (run once, offline).

Uses sionna.sys.PHYAbstraction (Sionna's pre-computed 5G NR LDPC BLER tables, AWGN-equivalent)
for two packet sizes:
  - baseline request: REQUEST_BASE_BYTES
  - proposed request: REQUEST_PROPOSED_BYTES (= base + one 1,536 B float32 vector)
Each packet is sent as one transport block. Its size in resource elements (RE) is the smallest
allocation whose 5G NR transport block size (Sionna TransportBlockNR) holds the packet.
The output TBLER is the probability that one transmission of the packet fails.

MCS selection (fading-margin rule, same MCS for both methods): the highest MCS in
RADIO_MCS_CANDIDATES whose TBLER for the larger (proposed) packet is <= RADIO_MCS_TARGET_TBLER at
design SNR = SNR at the cell corner - RADIO_MCS_FADE_MARGIN_DB.

Needs the separate Sionna environment:
    python -m venv .venv-sionna && .venv-sionna/bin/pip install -r requirements-sionna.txt
    .venv-sionna/bin/python scripts/build_radio_table.py
Writes data/radio_table.npz. The main simulation only reads that file (no Sionna at run time).
"""

import os
import sys

import numpy as np
import sionna
import torch
from sionna.phy.nr.utils import MCSDecoderNR, TransportBlockNR
from sionna.sys import PHYAbstraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from src import radio  # noqa: E402  (path loss / SNR only; does not need the table)


def num_re_for_packet(mcs_decoder, tb_fun, mcs, nbytes):
    """Smallest number of REs whose transport block size (info bits) >= packet size."""
    qm, rate = mcs_decoder(mcs_index=torch.tensor(mcs),
                           mcs_table_index=config.RADIO_MCS_TABLE,
                           mcs_category=config.RADIO_MCS_CATEGORY)
    lo, hi = 1, 10 ** 6
    while lo < hi:                       # binary search on the allocation size
        mid = (lo + hi) // 2
        tbs, _, _ = tb_fun.transport_block_size(qm, rate, torch.tensor(mid * int(qm)))
        if int(tbs) >= 8 * nbytes:
            hi = mid
        else:
            lo = mid + 1
    return lo, int(qm), float(rate)


def tbler_curve(phy, mcs, num_re, snr_db):
    n = len(snr_db)
    _, _, _, tbler, _ = phy(
        mcs_index=torch.full((n,), mcs, dtype=torch.int32),
        sinr_eff=torch.tensor(10 ** (np.asarray(snr_db) / 10), dtype=torch.float32),
        num_allocated_re=torch.full((n,), num_re, dtype=torch.int32),
        mcs_table_index=config.RADIO_MCS_TABLE, mcs_category=config.RADIO_MCS_CATEGORY)
    return np.clip(tbler.cpu().numpy().astype(np.float64), 0.0, 1.0)


def select_mcs(phy, mcs_decoder, tb_fun):
    """Fading-margin rule (see module docstring), evaluated on the larger packet."""
    corner = radio.snr_db(np.hypot(config.CELL_SIZE_M / 2, config.CELL_SIZE_M / 2))
    design = corner - config.RADIO_MCS_FADE_MARGIN_DB
    chosen = None
    for mcs in config.RADIO_MCS_CANDIDATES:
        num_re, qm, rate = num_re_for_packet(mcs_decoder, tb_fun, mcs, config.REQUEST_PROPOSED_BYTES)
        p = tbler_curve(phy, mcs, num_re, [design])[0]
        print(f"  MCS {mcs:2d} (Qm={qm}, R={rate:.3f}): TBLER(proposed, {design:.2f} dB) = {p:.4f}")
        if p <= config.RADIO_MCS_TARGET_TBLER:
            chosen = mcs
    if chosen is None:
        raise SystemExit("no MCS meets the target TBLER at the design SNR")
    print(f"cell-corner SNR {corner:.2f} dB, design SNR {design:.2f} dB -> MCS {chosen}")
    return chosen, corner, design


def main():
    lo, hi, step = config.RADIO_SNR_GRID_DB
    snr_db = np.round(np.arange(lo, hi + step / 2, step), 4)
    phy = PHYAbstraction()
    mcs_decoder, tb_fun = MCSDecoderNR(), TransportBlockNR()
    mcs, corner, design = select_mcs(phy, mcs_decoder, tb_fun)

    out = {"snr_db": snr_db, "sionna_version": np.array(sionna.__version__),
           "mcs_index": mcs, "mcs_table": config.RADIO_MCS_TABLE,
           "mcs_category": config.RADIO_MCS_CATEGORY,
           "corner_snr_db": corner, "design_snr_db": design}
    for name, nbytes in (("baseline", config.REQUEST_BASE_BYTES),
                         ("semantic", config.REQUEST_PROPOSED_BYTES)):
        num_re, qm, rate = num_re_for_packet(mcs_decoder, tb_fun, mcs, nbytes)
        tbler = tbler_curve(phy, mcs, num_re, snr_db)
        out[f"tbler_{name}"] = tbler
        out[f"bytes_{name}"] = nbytes
        out[f"num_re_{name}"] = num_re
        print(f"{name:>8}: {nbytes} B, MCS {mcs} (Qm={qm}, R={rate:.3f}), {num_re} RE; "
              f"TBLER=0.5 at about {snr_db[np.argmin(abs(tbler - 0.5))]:.1f} dB")
    out["modulation_order"], out["coderate"] = qm, rate

    np.savez(config.RADIO_TABLE_FILE, **out)
    print(f"Sionna {sionna.__version__}; saved {config.RADIO_TABLE_FILE}")


if __name__ == "__main__":
    main()
