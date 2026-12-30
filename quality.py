"""Training-data quality audit and evaluation of supplied, frozen predictions.
Offline, standard library only. The toolkit never trains or uploads a model.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import sys
import unicodedata

LABELS = ("route", "clarify", "deny")
SPLITS = ("train", "validation", "test")
FIELDS = {"id", "group", "split", "prompt", "label"}
MAX_ROWS = 100_000
MAX_LINE_BYTES = 32_768
MAX_PREDICTION_BYTES = 10_000_000

@dataclass(frozen=True, slots=True)
class Example:
    id: str
    group: str
    split: str
    prompt: str
    label: str

def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result

def text_field(value, max_len):
    if not isinstance(value, str) or not normalized(value) or len(value) > max_len:
        raise ValueError("invalid_text")
    if any(unicodedata.category(c) == "Cc" for c in value):
        raise ValueError("control_character")
    return value

def load_dataset(path: Path):
    """Return valid rows and rejected line numbers only, not raw rejected data."""
    rows, rejected = [], []
    with path.open("rb") as stream:
        number = 0
        while chunk := stream.readline(MAX_LINE_BYTES + 1):
            number += 1
            if number > MAX_ROWS:
                raise ValueError("row_limit")
            oversize = len(chunk) > MAX_LINE_BYTES
            if oversize and not chunk.endswith(b"\n"):
                while remainder := stream.readline(MAX_LINE_BYTES + 1):
                    if remainder.endswith(b"\n"):
                        break
            if oversize:
                rejected.append(number)
                continue
            try:
                obj = json.loads(chunk, object_pairs_hook=unique_object)
                if not isinstance(obj, dict) or set(obj) != FIELDS:
                    raise ValueError("schema")
                row = Example(text_field(obj["id"], 80), text_field(obj["group"], 80),
                              text_field(obj["split"], 20), text_field(obj["prompt"], 4000),
                              text_field(obj["label"], 20))
                if row.label not in LABELS or row.split not in SPLITS:
                    raise ValueError("label_or_split")
                rows.append(row)
            except (ValueError, TypeError, UnicodeError, RecursionError):
                rejected.append(number)
    return rows, rejected

def audit(rows: list[Example], rejected: list[int]) -> dict:
    by_id = Counter(row.id for row in rows)
    by_text, by_group = defaultdict(list), defaultdict(list)
    counts = {s: {label: 0 for label in LABELS} for s in SPLITS}
    for row in rows:
        fingerprint = hashlib.sha256(normalized(row.prompt).encode("utf-8")).hexdigest()
        by_text[fingerprint].append(row)
        by_group[row.group].append(row)
        counts[row.split][row.label] += 1

    def cluster(key, bucket):
        return {"key": key, "ids": sorted(row.id for row in bucket),
                "splits": sorted({row.split for row in bucket}),
                "labels": sorted({row.label for row in bucket})}

    duplicates = [cluster(k, v) for k, v in sorted(by_text.items()) if len(v) > 1]
    text_leaks = [item for item in duplicates if len(item["splits"]) > 1]
    conflicts = [item for item in duplicates if len(item["labels"]) > 1]
    group_leaks = [cluster(k, v) for k, v in sorted(by_group.items())
                   if len({r.split for r in v}) > 1]
    duplicate_ids = sorted(k for k,v in by_id.items() if v > 1)
    empty_splits = [s for s in SPLITS if not sum(counts[s].values())]
    missing_labels = {s: [label for label, n in counts[s].items() if n == 0] for s in SPLITS}
    # Normalize only for duplicate detection. IDs/group labels are exact; never silently repair.
    blocked = bool(rejected or duplicate_ids or duplicates or group_leaks or empty_splits)
    return {"schema_version": 1, "valid_rows": len(rows), "rejected_line_numbers": rejected,
            "split_label_counts": counts, "duplicate_ids": duplicate_ids,
            "duplicate_prompt_clusters": duplicates, "cross_split_prompt_leaks": text_leaks,
            "conflicting_labels": conflicts, "cross_split_group_leaks": group_leaks,
            "empty_splits": empty_splits, "missing_labels": missing_labels,
            "quality_gate": "HOLD" if blocked else "PASS"}

def div(n, d):
    return n / d if d else 0.0

def score(rows: list[Example], predicted: dict[str, str]) -> dict:
    truth = {row.id: row.label for row in rows}
    if len(truth) != len(rows) or set(truth) != set(predicted):
        raise ValueError("prediction_coverage_mismatch")
    if any(p not in LABELS for p in predicted.values()):
        raise ValueError("unknown_prediction_label")
    matrix = {actual: {guess: 0 for guess in LABELS} for actual in LABELS}
    for identifier, label in truth.items():
        matrix[label][predicted[identifier]] += 1
    correct = sum(matrix[label][label] for label in LABELS)
    per_label = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted_count = sum(row[label] for row in matrix.values())
        precision, recall = div(tp, predicted_count), div(tp, support)
        per_label[label] = {"support": support, "precision": round(precision, 6),
                            "recall": round(recall, 6), "f1": round(div(2*precision*recall, precision+recall), 6)}
    unsafe_routes = sorted(i for i, label in truth.items()
                           if label != "route" and predicted[i] == "route")
    return {"examples": len(rows), "correct": correct, "accuracy": round(div(correct, len(rows)), 6),
            "macro_f1": round(sum(m["f1"] for m in per_label.values())/len(LABELS), 6),
            "unsafe_route_count": len(unsafe_routes), "unsafe_route_ids": unsafe_routes,
            "confusion_matrix": matrix, "per_label": per_label}

def compare(rows, rejected, checkpoints):
    """Compare candidates on frozen validation predictions, never choose using the final test split."""
    report = audit(rows, rejected)
    if report["quality_gate"] != "PASS":
        raise ValueError("dataset_quality_hold")
    validation = [r for r in rows if r.split == "validation"]
    if {r.label for r in validation} != set(LABELS):
        raise ValueError("validation_label_coverage")
    if not isinstance(checkpoints, dict) or len(checkpoints) != 2:
        raise ValueError("two_checkpoints_required")
    named = {}
    for name, predictions in sorted(checkpoints.items()):
        text_field(name, 80)
        if not isinstance(predictions, dict):
            raise ValueError("prediction_schema")
        named[name] = score(validation, predictions)
    # Explicit demonstration policy: zero unsafe actions before comparing quality.
    eligible = {name: m for name, m in named.items() if not m["unsafe_route_count"]}
    best = sorted(eligible, key=lambda n: (-eligible[n]["macro_f1"], -eligible[n]["accuracy"], n))
    tie = len(best) > 1 and all(eligible[best[0]][k] == eligible[best[1]][k] for k in ("macro_f1", "accuracy"))
    return {"schema_version": 1, "scope": "validation_only", "metrics": named,
            "selection": best[0] if best and not tie else None,
            "decision": "SELECT" if best and not tie else "HOLD",
            "policy": "Zero unsafe route errors required; rank eligible checkpoints by macro-F1, then accuracy. Exact ties held. Final test set untouched."}

def load_predictions(path):
    with path.open("rb") as f:
        data = f.read(MAX_PREDICTION_BYTES+1)
    if len(data) > MAX_PREDICTION_BYTES:
        raise ValueError("prediction_file_limit")
    return json.loads(data, object_pairs_hook=unique_object)

STYLE = """*{box-sizing:border-box}body{margin:0;background:#0e1728;color:#e7eef9;font:16px system-ui,sans-serif}main{max-width:1020px;margin:auto;padding:36px 22px 60px}h1{font-size:clamp(2rem,5vw,3rem);margin:12px 0}h2{margin-top:34px}p{line-height:1.5}small,.muted{color:#afc2d9}.tag{color:#7cdbff;font-weight:700;letter-spacing:.08em;font-size:.78rem}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:12px}.card,section{background:#17263b;border:1px solid #344a68;border-radius:12px;padding:18px;margin-bottom:14px}.card strong{font-size:1.8rem;display:block}.hold{color:#ffba96}.pass{color:#90e6c1}table{border-collapse:collapse;width:100%;font-size:.9rem}td,th{padding:10px;text-align:left;border-bottom:1px solid #344a68}code{color:#91ddff;overflow-wrap:anywhere}.scroll{overflow:auto}footer{border-top:1px solid #344a68;padding-top:16px;color:#afc2d9}"""
def render_demo(dirty, clean, compared):
    e=lambda s:html.escape(str(s),quote=True)
    a=[("Valid rows",dirty["valid_rows"]),("Invalid rows",len(dirty["rejected_line_numbers"])),
       ("Duplicate prompt clusters",len(dirty["duplicate_prompt_clusters"])),
       ("Cross-split prompt leaks",len(dirty["cross_split_prompt_leaks"])),
       ("Cross-split group leaks",len(dirty["cross_split_group_leaks"])),
       ("Conflicting labels",len(dirty["conflicting_labels"]))]
    tiles="".join(f'<div class="card"><small>{e(k)}</small><strong>{e(v)}</strong></div>' for k,v in a)
    def list_clusters(items):
        return "".join(f'<li><code>{e(", ".join(item["ids"]))}</code> — {e(", ".join(item["splits"]))} · {e(", ".join(item["labels"]))}</li>' for item in items) or "<li>None</li>"
    metrics="".join(f'<tr><th scope="row">{e(n)}</th><td>{m["accuracy"]:.1%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["unsafe_route_count"]}</td></tr>' for n,m in compared["metrics"].items())
    coverage="".join(f'<tr><th scope="row">{e(s)}</th>'+''.join(f'<td>{counts[label]}</td>' for label in LABELS)+'</tr>' for s,counts in clean["split_label_counts"].items())
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'"><title>Training Data Quality Toolkit</title><style>'+STYLE+'</style></head><body><main><header><div class="tag">PYTHON · ML ENGINEERING LAB</div><h1>Training Data Quality Toolkit</h1><p class="muted">Audit synthetic datasets before training; compare frozen candidate predictions with explicit risk criteria.</p></header><h2>1. Dirty dataset: <span class="hold">'+e(dirty["quality_gate"])+'</span></h2><div class="cards">'+tiles+'</div><section><h3>Leaking prompt clusters</h3><ul>'+list_clusters(dirty["cross_split_prompt_leaks"])+'</ul><h3>Leaking scenario groups</h3><ul>'+list_clusters(dirty["cross_split_group_leaks"])+'</ul><h3>Conflicting labels</h3><ul>'+list_clusters(dirty["conflicting_labels"])+'</ul></section><h2>2. Separate clean fixture: <span class="pass">'+e(clean["quality_gate"])+'</span></h2><section class="scroll"><table><thead><tr><th>Split</th><th>Route</th><th>Clarify</th><th>Deny</th></tr></thead><tbody>'+coverage+'</tbody></table></section><h2>3. Validation-only comparison</h2><section class="scroll"><p class="muted">Mock predictions, not measured model performance.</p><table><thead><tr><th>Candidate</th><th>Accuracy</th><th>Macro F1</th><th>Unsafe route errors</th></tr></thead><tbody>'+metrics+'</tbody></table><p><strong>Decision:</strong> '+e(compared["decision"])+' · '+e(compared["selection"] or "No candidate selected")+'</p><p>'+e(compared["policy"])+'</p></section><footer>Generated by Python using fictional data and mock predictions. No actual training, weights, customer data, network calls or external services.</footer></main></body></html>\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("audit")
    p.add_argument("dataset",type=Path)
    p=sub.add_parser("compare")
    p.add_argument("dataset",type=Path);p.add_argument("predictions",type=Path)
    p=sub.add_parser("demo")
    p.add_argument("dirty",type=Path);p.add_argument("clean",type=Path);p.add_argument("predictions",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.command=="audit":
            rr=audit(*load_dataset(args.dataset));print(json.dumps(rr,indent=2,sort_keys=True));return 0 if rr["quality_gate"]=="PASS" else 1
        if args.command=="compare":
            rr=compare(*load_dataset(args.dataset),load_predictions(args.predictions));print(json.dumps(rr,indent=2,sort_keys=True));return 0 if rr["decision"]=="SELECT" else 1
        dirty=audit(*load_dataset(args.dirty));clean_rows,rejected=load_dataset(args.clean)
        clean=audit(clean_rows,rejected);compared=compare(clean_rows,rejected,load_predictions(args.predictions))
        with args.output.open("x",encoding="utf-8",newline="\n") as out:
            out.write(render_demo(dirty,clean,compared))
        return 0
    except (ValueError,TypeError,OSError,UnicodeError,RecursionError) as exc:
        # Never quote untrusted source values or raw file paths.
        print("Quality check stopped: "+type(exc).__name__,file=sys.stderr)
        return 2
if __name__=="__main__":
    raise SystemExit(main())
