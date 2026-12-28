"""
Local dashboard to review the rhythm labels of the ECGs selected by an active learning run.

    python benchmark/review_labels.py --dump-folder <mongodump>/orion

Shows the ECGs that have exactly one rhythm label, which is one of --rhythms. The reviewed labels are written to
--output, which can be passed to train.py with --corrections. Nothing leaves this computer: the server only listens on
localhost.
"""
import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import numpy as np

from dataloader import load_al_records_from_dump
from load import SegmentGenerator

QRS, T, P, NOISE, ABNORMAL_QRS = 0, 1, 2, 3, 5
CLASSES = SegmentGenerator.class_names


def get_hints(annotations):
    """Simple heuristics on the beat annotations that can point to a second rhythm. They are not a diagnosis."""
    beats = sorted((a["start"], a["type"]) for a in annotations if a["type"] in (QRS, ABNORMAL_QRS))
    p_waves = sorted(a["start"] for a in annotations if a["type"] == P)
    hints = []
    if len(beats) < 4:
        return hints

    abnormal = sum(t == ABNORMAL_QRS for _, t in beats)
    if 0.2 <= abnormal/len(beats) <= 0.8:
        hints.append(f"{abnormal} of {len(beats)} beats have an abnormal QRS")

    #beats with a P wave between the previous beat and this one
    with_p = sum(any(prev < p < cur for p in p_waves) for (prev, _), (cur, _) in zip(beats[:-1], beats[1:]))
    if 0.2 <= with_p/(len(beats) - 1) <= 0.8:
        hints.append(f"{with_p} of {len(beats) - 1} beats are preceded by a P wave")

    rr = np.diff([s for s, _ in beats])
    if len(rr) >= 6 and rr.min() > 0:
        smooth = [np.median(rr[i:i+3]) for i in range(len(rr) - 2)]
        if max(smooth)/min(smooth) > 1.4:
            hints.append(f"rate changes between {60/max(smooth):.0f} and {60/min(smooth):.0f} bpm")
    return hints


class Reviews:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {}
        if os.path.exists(path):
            with open(path, "r") as f:
                self.data = json.load(f)

    def update(self, record_id, review):
        with self.lock:
            data = dict(self.data)
            if review is None:
                data.pop(record_id, None)
            else:
                data[record_id] = review
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path + ".tmp", "w") as f:
                json.dump(data, f, indent=1)
            os.replace(self.path + ".tmp", self.path) #never leaves a half written file
            self.data = data


def select_records(dump_folder, expname, rhythms):
    generator = SegmentGenerator.__new__(SegmentGenerator) #only its label rules are needed
    generator.define_labels()
    generator.corrections = {}

    records = {}
    for data in load_al_records_from_dump(dump_folder, expname):
        labels = [CLASSES[k] for k in generator.get_labels(data) or []]
        #an ECG that is noisy throughout has only the label NOISE, but its rhythm code still has to be checked
        rhythm = [CLASSES[k] for k in generator.get_rhythms(data["diagnoses"]) or []]
        if len(rhythm) != 1 or rhythm[0] not in rhythms:
            continue
        ecg = np.array(data["ecg"], dtype=float)
        annotations = [{"start": a["start"], "end": a["end"], "type": a["type"]} for a in data.get("annotations") or []]
        records[str(data["_id"])] = {
            "meta": {
                "id": str(data["_id"]), "record": str(data["recordname"]), "database": data["database"],
                "onset": data["onset"], "age": data["age"], "sex": data["sex"], "rhythm": rhythm[0], "labels": labels,
                "codes": [c for c in data["diagnoses"] if c], "hints": get_hints(annotations),
            },
            "ecg": {"fs": data["fs"], "leads": {name: np.round(ecg[:, i], 4).tolist() for i, name in enumerate(["II", "V1", "V6"])}, "annotations": annotations},
        }
    return records


def make_handler(records, reviews, rhythms, port):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_labels.html"), "rb") as f:
        page = f.read()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content, status=200, content_type="application/json"):
            body = content if isinstance(content, bytes) else json.dumps(content).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            #refuse requests that other websites make through the browser
            if self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}"):
                return True
            self.reply({"error": "forbidden"}, 403)
            return False

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/":
                self.reply(page, content_type="text/html; charset=utf-8")
            elif self.path == "/api/records":
                self.reply({"classes": CLASSES, "rhythms": rhythms, "output": os.path.abspath(reviews.path),
                            "records": [r["meta"] for r in records.values()], "reviews": reviews.data})
            elif self.path.startswith("/api/ecg/") and unquote(self.path[9:]) in records:
                self.reply(records[unquote(self.path[9:])]["ecg"])
            else:
                self.reply({"error": "not found"}, 404)

        def do_POST(self):
            if not self.allowed():
                return
            if self.path != "/api/review" or self.headers.get("Content-Type") != "application/json":
                return self.reply({"error": "bad request"}, 400)
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            record_id, review = request["id"], request["review"]
            if record_id not in records:
                return self.reply({"error": "unknown record"}, 400)
            if review is not None:
                labels = [c for c in CLASSES if c in review["labels"]]
                if len(labels) != len(review["labels"]) or (len(labels) == 0 and not review["exclude"]):
                    return self.reply({"error": "invalid labels"}, 400)
                review = {"labels": labels, "exclude": bool(review["exclude"]), "note": str(review["note"]),
                          "original": records[record_id]["meta"]["labels"], "record": records[record_id]["meta"]["record"]}
            reviews.update(record_id, review)
            self.reply({"review": review})

        def log_message(self, *args):
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review the rhythm labels of the active learning set")
    parser.add_argument("--dump-folder", type=str, required=True, help="mongodump folder of the orion database")
    parser.add_argument("--expname", type=str, default="ALADIN", help="name of the active learning run")
    parser.add_argument("--rhythms", nargs="+", default=["VT", "EAR", "IVR", "SVT", "JUNCTIONAL"], choices=CLASSES)
    parser.add_argument("--output", type=str, default="./label_review/corrections.json")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print("Reading the ECGs from the dump...", flush=True)
    records = select_records(args.dump_folder, args.expname, args.rhythms)
    reviews = Reviews(args.output)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(records, reviews, args.rhythms, args.port))
    print(f"{len(records)} ECGs to review, {len(reviews.data)} reviews loaded from {args.output}")
    print(f"Dashboard: http://localhost:{args.port} (stop with ctrl+c)", flush=True)
    if not args.no_browser:
        webbrowser.open(f"http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
