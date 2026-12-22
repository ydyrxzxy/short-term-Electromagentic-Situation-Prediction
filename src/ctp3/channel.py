"""Optional task-1 handoff of non-overlapping, source-resolved observations."""
import csv
import math
from collections import defaultdict


def minute_duty(path, source_ids):
    """Duration above background + 3 dB. Times are seconds from history start."""
    stats = defaultdict(lambda: [[0., 0.] for _ in range(10)])
    end_by_source = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            source = row["source_id"]
            if source not in source_ids:
                raise ValueError(f"unknown channel source {source}")
            start, end, freq, bw, level, noise = [
                float(row[k]) for k in ("start_s", "end_s", "freq_hz", "channel_hz",
                                        "signal_db", "noise_db")
            ]
            if not all(map(math.isfinite, (start,end,freq,bw,level,noise))):
                raise ValueError("non-finite channel measurement")
            if not end_by_source.get(source, 0.) <= start < end <= 600:
                raise ValueError("channel intervals overlap, are unordered or extend outside history")
            if not 1.5e6 <= freq <= 18e9:
                raise ValueError("channel frequency out of range")
            expected = 3000 if freq < 30e6 else 25000 if freq <= 3e9 else 1000000
            if bw != expected:
                raise ValueError(f"expected channel width {expected} Hz at {freq} Hz")
            end_by_source[source] = end
            while start < end:
                minute = int(start // 60)
                stop = min(end, (minute+1)*60)
                bucket = stats[source][minute]
                bucket[1] += stop - start
                if level > noise + 3.:
                    bucket[0] += stop - start
                start = stop
    # Missing coverage is not inactivity. Discard incomplete minutes.
    return {source: [100. * occupied / observed if observed >= 60.-1e-6 else None
                     for occupied, observed in buckets] for source, buckets in stats.items()}
