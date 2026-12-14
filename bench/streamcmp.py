#!/usr/bin/env python3
"""streamcmp.py BASE.tsv HYP.tsv [GEMINI_DIR]: streamed (HYP) vs whole-file (BASE) nano, both from `cohearme stream`
(segments joined by " | "). Prints per clip and total word differences, how many sit within 2 words of a cut on
either side, WER and fillers vs Gemini, and writes the differences to HYP.diff.txt.
Normalization is HearAndSpeak/neon_bench/eval/wer.py's."""
import re, sys, collections
from pathlib import Path

FILLERS = {"um", "uh", "hmm", "er", "erm", "ah"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
VARIANTS = {"'cause": "because", "cause": "because", "cuz": "because", "gonna": "going to", "wanna": "want to",
            "gotta": "got to", "kinda": "kind of", "sorta": "sort of", "lemme": "let me", "gimme": "give me",
            "dunno": "don't know", "ok": "okay", "alright": "all right", "umm": "um", "uhm": "um", "mm": "hmm",
            "mhm": "hmm"}
PHRASES = [(r"\br clone\b", "rclone"), (r"\bper cent\b", "percent"), (r"\bfront end\b", "frontend"),
           (r"\bdata set\b", "dataset"), (r"\bet cetera\b", "etc"), (r"\bsub agent\b", "subagent"),
           (r"\btext to speech\b", "tts")]


def num_words(n):
    n = int(n)
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num_words(n % 100))
    if n < 1000000: return num_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + num_words(n % 1000))
    return str(n)


def digits(m):
    s = m.group(0).replace(",", "")
    pct = s.endswith("%"); s = s.rstrip("%")
    if "." in s:
        a, b = s.split(".", 1)
        out = num_words(a) + " point " + " ".join(ONES[int(c)] for c in b if c.isdigit())
    else:
        out = num_words(s)
    return " " + out + (" percent" if pct else "") + " "


def normalize(text):
    t = text.replace("’", "'").replace("‘", "'")
    t = re.sub(r"[\u2014\u2013]|\.\.\.|\u2026", " ", t)
    t = re.sub(r"\d[\d,]*(\.\d+)?%?", digits, t).lower().replace("-", " ")
    t = re.sub(r"[^a-z' ]+", " ", t)
    toks = []
    for w in t.split():
        w = w if w == "'cause" else w.strip("'")
        if w: toks.extend(VARIANTS.get(w, w).split())
    t = " ".join(toks)
    for a, b in PHRASES: t = re.sub(a, b, t)
    return t.split()


def segmented(text):
    words, cuts = [], []
    for seg in text.split(" | "):
        if words: cuts.append(len(words))
        words += normalize(seg)
    return words, cuts


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    d = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1)); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", i - 1, j)); i -= 1
        else:
            ops.append(("I", i, j - 1)); j -= 1
    return ops[::-1]


def near(pos, cuts, k=2):
    return any(c - k <= pos <= c + k for c in cuts)


def main():
    base_path, hyp_path = Path(sys.argv[1]), Path(sys.argv[2])
    gem = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    read = lambda p: {l.split("\t")[0]: l.rstrip("\n").split("\t")[3] for l in p.read_text().splitlines()}
    base, hyp = read(base_path), read(hyp_path)
    tot = collections.Counter()
    out = []
    print("clip\twords\tS/D/I vs whole\tat stream cut\tat whole cut\tsegs\twer_g whole\twer_g stream\tfillers g/whole/stream")
    for clip in sorted(hyp):
        bw, bc = segmented(base[clip])
        hw, hc = segmented(hyp[clip])
        ops = align(bw, hw)
        c = collections.Counter()
        i = 0
        while i < len(ops):
            if ops[i][0] == "=": i += 1; continue
            j = i
            while j < len(ops) and ops[j][0] != "=": j += 1
            run = ops[i:j]
            at_h = any(near(h, hc) for _, _, h in run)
            at_b = any(near(r, bc) for _, r, _ in run)
            for o, _, _ in run: c[o] += 1
            c["hcut"] += sum(o != "=" for o, _, _ in run) * at_h
            c["bcut"] += sum(o != "=" for o, _, _ in run) * at_b
            r = " ".join(bw[x] for o, x, _ in run if o != "I"); h = " ".join(hw[y] for o, _, y in run if o != "D")
            left = " ".join(bw[max(0, run[0][1] - 4):run[0][1]]); right = " ".join(bw[run[-1][1] + 1:run[-1][1] + 4])
            tag = ("S" if at_h else "-") + ("W" if at_b else "-")
            out.append(f"{clip[:16]:16} {tag} ...{left} [{r} -> {h}] {right}...")
            i = j
        row = [clip[:24], len(bw), f"{c['S']}/{c['D']}/{c['I']}", c["hcut"], c["bcut"], len(hc) + 1]
        for k in ("S", "D", "I", "hcut", "bcut"): tot[k] += c[k]
        tot["words"] += len(bw); tot["segs"] += len(hc) + 1
        fb, fh = sum(w in FILLERS for w in bw), sum(w in FILLERS for w in hw)
        tot["fb"] += fb; tot["fh"] += fh
        gf = gem / f"{clip}.txt" if gem else None
        if gf and gf.exists() and gf.stat().st_size:
            g = normalize(gf.read_text())
            eb = sum(o != "=" for o, _, _ in align(g, bw)); eh = sum(o != "=" for o, _, _ in align(g, hw))
            fg = sum(w in FILLERS for w in g)
            tot["g"] += len(g); tot["eb"] += eb; tot["eh"] += eh; tot["fg"] += fg
            row += [f"{100 * eb / len(g):.2f}", f"{100 * eh / len(g):.2f}", f"{fg}/{fb}/{fh}"]
        else:
            row += ["-", "-", f"-/{fb}/{fh}"]
        print("\t".join(map(str, row)))
    t = tot
    g = f"{100 * t['eb'] / max(t['g'], 1):.2f}\t{100 * t['eh'] / max(t['g'], 1):.2f}\t{t['fg']}/{t['fb']}/{t['fh']}"
    print(f"total\t{t['words']}\t{t['S']}/{t['D']}/{t['I']}\t{t['hcut']}\t{t['bcut']}\t{t['segs']}\t{g}")
    Path(str(hyp_path).replace(".tsv", ".diff.txt")).write_text(
        "S: within 2 words of a stream cut, W: of a whole-file cut. [whole -> stream]\n" + "\n".join(out) + "\n")


if __name__ == "__main__":
    main()
