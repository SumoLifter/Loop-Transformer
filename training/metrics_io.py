from datetime import datetime, timezone
import hashlib
import json
import os
import numpy as np

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump(path,obj):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    os.replace(temp,path)


def append(path,obj):
    with path.open("a",encoding="utf8") as f:
        f.write(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


def digest_plan(plan):
    content=json.dumps(plan,separators=(",",":")).encode()
    return content,hashlib.sha256(content).hexdigest()


def summarize_predictions(totals, sources, length_bounds=()):
    def rates(row):
        l1, l2, correct1, correct2, improved, regressed, changed, count = row
        if not count:
            return None
        return dict(supervised_tokens=int(count), l1=l1/count, l2=l2/count,
                    delta_l=(l2-l1)/count, first_accuracy=correct1/count, second_accuracy=correct2/count,
                    wrong_to_right=int(improved), right_to_wrong=int(regressed), flips=int(changed),
                    wrong_to_right_rate=improved/count, right_to_wrong_rate=regressed/count,
                    prediction_flip_rate=changed/count)
    per_source = totals[:len(sources)]
    result = {**rates(per_source.sum(dim=0).tolist()),
              "by_source": dict(zip(sources, (rates(x) for x in per_source.tolist())))}
    if length_bounds:
        result["by_length"] = dict(zip(length_bounds, (rates(x) for x in totals[len(sources):].tolist())))
    return result


def source_counts(data,indices,field):
    return np.bincount(data.source[indices],weights=field[indices],minlength=len(data.sources)).astype(np.int64)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
