#!/usr/bin/env python3
"""解析 SMF Type 1，量化转录质量指标（无第三方依赖）。

用法: python3 tools/eval_midi.py <file.mid> [--json out.json]
示例音频 gen_demo 的真实音高集合:
  warm {48,55,60} / odd {64,67,71} / bright {72,76,79}
"""
import json
import struct
import sys

TRUE_PITCHES = {48, 55, 60, 64, 67, 71, 72, 76, 79}


def vlq(b, p):
    v = 0
    while True:
        c = b[p]
        p += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, p


def parse(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'MThd', 'not SMF'
    fmt, ntrk, div = struct.unpack('>HHH', d[8:14])
    p = 14
    tracks = []
    for _ in range(ntrk):
        assert d[p:p + 4] == b'MTrk'
        ln = struct.unpack('>I', d[p + 4:p + 8])[0]
        body = d[p + 8:p + 8 + ln]
        p += 8 + ln + (ln & 1)  # SMF chunk 偶字节对齐，padding 不计入长度
        q = tick = 0
        name, prog, ons, offs, tempo = None, None, [], [], None
        while q < len(body):
            dt, q = vlq(body, q)
            tick += dt
            st = body[q]
            q += 1
            if st == 0xFF:
                typ = body[q]
                q += 1
                l, q = vlq(body, q)
                data = body[q:q + l]
                q += l
                if typ == 0x03:
                    name = data.decode('utf8', 'replace')
                elif typ == 0x51:
                    tempo = int.from_bytes(data, 'big')
                elif typ == 0x2F:
                    break
            elif 0x80 <= st <= 0xEF:
                typ, ch = st & 0xF0, st & 0x0F
                b1 = body[q]
                q += 1
                b2 = 0
                if typ not in (0xC0, 0xD0):
                    b2 = body[q]
                    q += 1
                if typ == 0xC0:
                    prog = b1
                elif typ == 0x90 and b2 > 0:
                    ons.append((tick, b1, b2))
                elif typ == 0x80 or (typ == 0x90 and b2 == 0):
                    offs.append((tick, b1))
            else:
                q += 1
        tracks.append(dict(name=name, program=prog, tempo=tempo,
                           note_on=ons, note_off=offs))
    return dict(fmt=fmt, tracks=tracks, division=div, size=len(d))


def metrics(path):
    r = parse(path)
    notes = [(t, p, v, i) for i, tr in enumerate(r['tracks'])
             for (t, p, v) in tr['note_on']]
    pitches = [p for _, p, _, _ in notes]
    vels = [v for _, _, v, _ in notes]
    hits = sum(1 for p in pitches if p in TRUE_PITCHES)
    below = sum(1 for p in pitches if p < 48)
    paired = sum(1 for tr in r['tracks'] if len(tr['note_on']) == len(tr['note_off']))
    per_track = []
    for i, tr in enumerate(r['tracks']):
        ps = sorted(set(p for _, p, _ in tr['note_on']))
        if ps:
            per_track.append(dict(track=i,
                                  name=tr['name'],
                                  program=tr['program'],
                                  n=len(tr['note_on']),
                                  pitches=ps,
                                  pitch_min=min(ps),
                                  pitch_max=max(ps),
                                  true_hits=sum(1 for p in [x[1] for x in tr['note_on']]
                                                if p in TRUE_PITCHES)))
    return dict(
        size_bytes=r['size'], format=r['fmt'], tracks=len(r['tracks']),
        division=r['division'], events=len(notes),
        paired_tracks=paired, total_tracks=len(r['tracks']),
        pitch_hit_rate=round(hits / len(notes), 4) if notes else 0.0,
        pitch_hits=hits,
        sub_true_pitches=below,
        velocity_min=min(vels) if vels else None,
        velocity_max=max(vels) if vels else None,
        velocity_mean=round(sum(vels) / len(vels), 1) if vels else None,
        distinct_pitches=sorted(set(pitches)),
        per_track=per_track,
    )


if __name__ == '__main__':
    m = metrics(sys.argv[1])
    print(json.dumps(m, ensure_ascii=False, indent=2))
    if '--json' in sys.argv:
        out = sys.argv[sys.argv.index('--json') + 1]
        with open(out, 'w') as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
