#!/usr/bin/env python3
"""Mux-side CBR pacing analyzer for MPEG-TS (backlog #3).

Parses 188-byte TS packets from a file. The encoder paces against its own
clock; the decoder faces mux-paced arrival (ES + null padding at muxrate) and
consumes at PTS. This tool reconstructs that picture and reports:
  es_kbps_pXX      — elementary-stream byte rate per 1s window (nulls EXCLUDED:
                     the real content-rate variability the buffer must absorb)
  null_pkts, null_gap_bytes_pXX/max — is padding spread evenly or clumped?
  occ_*            — decoder-buffer occupancy under muxrate-paced uniform
                     arrival, consumption at frame PTS: mean / p1 / p99.9 MB
                     and oscillation amplitude (the pumping the VBV never sees)
  pcr_off_ms_pXX   — PCR minus its own byte-position arrival time: mux pacing
                     accuracy
Usage: ts_arrival.py FILE.ts --muxrate BPS [--json out]
"""
import argparse
import json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ts")
    ap.add_argument("--muxrate", type=int, required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    data = open(a.ts, "rb").read()
    n = len(data) // 188
    arr = np.frombuffer(memoryview(data)[: n * 188], dtype=np.uint8).reshape(n, 188)
    ok_sync = bool((arr[:, 0] == 0x47).all())
    pid = ((arr[:, 1].astype(np.uint16) & 0x1F) << 8) | arr[:, 2]
    pusi = (arr[:, 1].astype(np.uint16) >> 6) & 1
    afc = (arr[:, 3].astype(np.uint16) >> 4) & 3
    adapt = (afc >> 1) & 1                       # 1 = adaptation field present
    afd = np.where(adapt == 1, arr[:, 4].astype(np.int32), 0)
    off = np.where(adapt == 1, 5 + afd, 4)       # first payload byte index
    payload = np.clip(188 - off, 0, None)        # payload bytes this packet
    pkt_t = np.arange(n, dtype=np.float64) * 188 * 8 / a.muxrate  # arrival s

    res = {"file": a.ts, "ok_sync": ok_sync, "npk": int(n),
           "muxrate_kbps": round(a.muxrate / 1e3, 1),
           "duration_s": round(float(pkt_t[-1]), 2)}

    # --- null padding: structure + gaps -------------------------------------
    is_null = pid == 0x1FFF
    res["null_pkts"] = int(is_null.sum())
    nullpos = np.where(is_null)[0]
    if len(nullpos) > 1:
        gaps = np.diff(nullpos).astype(np.float64)
        res["null_gap_pkts_p50"] = float(np.median(gaps))
        res["null_gap_pkts_p95"] = float(np.percentile(gaps, 95))
        res["null_gap_pkts_max"] = float(gaps.max())
        res["null_gap_s_p95"] = round(float(np.percentile(gaps, 95)) * 188 * 8 / a.muxrate, 5)

    # --- PES stream ids (PUSI packets starting 00 00 01) --------------------
    cand = np.where((pusi == 1) & (payload >= 9))[0]
    sid = {}
    if len(cand):
        o = off[cand]
        good = (arr[cand, o] == 0) & (arr[cand, o + 1] == 0) & (arr[cand, o + 2] == 1)
        for i, g in zip(cand, good):
            if g:
                sid.setdefault(int(arr[i, o[np.where(cand == i)[0][0]] + 3]), int(pid[i]))
    # simpler second pass (vectorized tuple check) if loop above came up empty
    if not sid and len(cand):
        o = off[cand]
        m = (arr[cand, o] == 0) & (arr[cand, o + 1] == 0) & (arr[cand, o + 2] == 1)
        ids = arr[cand[m], o[m] + 3].astype(int)
        pids = pid[cand[m]].astype(int)
        for s_id, p_id in zip(ids, pids):
            sid.setdefault(s_id, p_id)
    streams = {}
    for s in range(0xE0, 0xF0):
        if s in sid:
            streams["video"] = sid[s]
            break
    for s in range(0xC0, 0xC4):
        if s in sid:
            streams["audio"] = sid[s]
            break
    res["pes_pid"] = streams

    # --- ES byte-rate windows (nulls excluded: true content rate) -----------
    es_mask = ~is_null & (payload > 0) & (pid != 0x0000) & (pid != 0x0001)
    es_bytes = np.zeros(int(pkt_t[-1]) + 2)
    np.add.at(es_bytes, pkt_t[es_mask].astype(int), payload[es_mask] * 8)
    mid = es_bytes[2:-2]
    res["es_kbps_p50"] = round(float(np.median(mid)) / 1e3, 1)
    res["es_kbps_p01"] = round(float(np.percentile(mid, 1)) / 1e3, 1)
    res["es_kbps_p99"] = round(float(np.percentile(mid, 99)) / 1e3, 1)
    res["es_kbps_p99_p01"] = round(res["es_kbps_p99"] - res["es_kbps_p01"], 1)

    if "video" not in streams:
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)
        print(json.dumps(res))
        return

    # --- video PES: frame bytes + PTS -> occupancy --------------------------
    vp = streams["video"]
    vm = (pid == vp) & (payload > 0)
    vpk = np.where(vm)[0]
    vsz = payload[vpk].astype(np.float64)
    vstart = (pusi[vpk] == 1)
    b = arr[vpk]
    o = off[vpk]
    # PTS from PES header: bytes o+9..o+13 (marker 10xx), 33-bit base
    pts = np.full(len(vpk), -1.0)
    si = np.where(vstart)[0]
    hdr_ok = (b[si, o[si]] == 0) & (b[si, o[si] + 1] == 0) & (b[si, o[si] + 2] == 1)
    si = si[hdr_ok]
    for k in si:
        oo = o[k] + 9
        w = b[k, oo:oo + 5].astype(np.uint64)
        # marker: PTS_DTS='11' -> byte0 '0011'+PTS32:30+1; bytes 1-4 'PPPPPPP1'
        p = ((w[0] & 0x0E) << 29) | ((w[1] & 0xFF) << 22) | ((w[2] & 0xFE) << 14) | \
            ((w[3] & 0xFE) << 6) | ((w[4] & 0xFE) >> 1)
        pts[k] = float(p & 0x1FFFFFFFF)
    pts_s = pts.copy()
    pts_s[si] = pts[si] / 90000.0
    # unwrap 33-bit wrap (95.33s at 90kHz)
    for i in range(1, len(pts_s)):
        if pts_s[i] >= 0 and pts_s[i - 1] >= 0 and pts_s[i] < pts_s[i - 1] - 50:
            pts_s[i:] += 2**33 / 90000.0
    # frame = PES start .. next PES start
    ends = np.append(si[1:], len(vsz))
    fsz = np.add.reduceat(vsz, si)
    fpts = pts_s[si]
    farr = pkt_t[vpk][si]  # arrival of the PES header (frame first byte)
    # B-frame reordering: PTS is NOT sorted in file/decode order — sort the
    # consumption stream before any searchsorted
    srt = np.argsort(fpts)
    fsz, fpts = fsz[srt], fpts[srt]

    res["n_frames"] = int(len(si))
    res["video_kbps"] = round(float(fsz.sum()) * 8 / float(pkt_t[-1]) / 1e3, 1)

    if (pts_s[si] >= 0).all() and a.muxrate > 0:
        tg = np.arange(float(farr[0]) + 2.0, float(farr[-1]) - 1.0, 0.04)
        arrived = np.cumsum(vsz)[np.maximum(np.searchsorted(pkt_t[vpk], tg) - 1, 0)]
        consumed = np.cumsum(fsz)[np.maximum(np.searchsorted(fpts, tg) - 1, 0)]
        occ = arrived - consumed
        res["occ_mean_MB"] = round(float(occ.mean()) / 1e6, 3)
        res["occ_min_MB"] = round(float(occ.min()) / 1e6, 3)
        res["occ_max_MB"] = round(float(occ.max()) / 1e6, 3)
        res["occ_osc_kB"] = round(float(occ.max() - occ.min()) / 1e3, 1)

    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
