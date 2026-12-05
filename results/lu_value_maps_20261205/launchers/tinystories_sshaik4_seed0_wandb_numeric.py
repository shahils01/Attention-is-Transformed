"""Stream only finite numeric history and its summary. No SDK environment collection."""
import fcntl
import json
import math
import signal
import time
from pathlib import Path
import requests

root = Path(__file__).resolve().parents[1]
lock = (root / "slurm/wandb-numeric.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
session = requests.Session()
api = "https://api.wandb.ai"
entity, project, run_id = "i2rLAB", "lgma", "ts-lu-deltaai-v3luv-h500k-s0"
label = "TinyStories LU GT-MHA + LU value maps · 500k horizon · seed 0"
endpoint = f"{api}/files/{entity}/{project}/{run_id}/file_stream"
stopping = False

def stop(*args):
    global stopping
    stopping = True

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)

def post(url, payload):
    delay = 2
    while True:
        try:
            response = session.post(url, json=payload, timeout=25)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as exc:
            if exc.response is not None and 400 <= exc.response.status_code < 500 and exc.response.status_code not in (408, 429):
                raise
            if stopping:
                raise
            print("Connection retry", type(exc).__name__, flush=True)
            time.sleep(delay)
            delay = min(30, 2 * delay)

mutation = """mutation Track($project:String!, $entity:String!, $name:String!, $label:String!) {
    upsertBucket(input:{modelName:$project, entityName:$entity, name:$name, displayName:$label, groupName:"tinystories_lu_gqa4_v3_luvalues_h500k", state:"running"}) {
        bucket {name historyLineCount historyTail}
    }
}"""
result = post(api + "/graphql", {"query":mutation,"variables":{"project":project,"entity":entity,"name":run_id,"label":label}})
if result.get("errors"):
    raise ValueError(result["errors"])
bucket = result["data"]["upsertBucket"]["bucket"]
offset = int(bucket["historyLineCount"] or 0)
tail = bucket.get("historyTail") or []
if isinstance(tail, str):
    tail = json.loads(tail)
last = -1
if tail:
    last_row = tail[-1]
    last = (json.loads(last_row) if isinstance(last_row,str) else last_row)["_step"]
if offset and last < 0:
    raise RuntimeError("Cannot safely determine last uploaded step")
print("Connected", run_id, "offset", offset, "last", last, flush=True)
summary = {}
last_contact = time.monotonic()
with (root / "metrics.jsonl").open() as stream:
    while True:
        batch = []
        while len(batch) < 128:
            position = stream.tell()
            line = stream.readline()
            if not line.endswith("\n"):
                stream.seek(position)
                break
            row = {k:v for k,v in json.loads(line).items() if type(v) in (int,float) and math.isfinite(v)}
            step = row["step"]
            summary.update(row) if step >= summary.get("step",-1) else None
            if step > last:
                row["_step"] = step
                batch.append(json.dumps(row,allow_nan=False))
                last = step
        if batch:
            post(endpoint,{"files":{"wandb-history.jsonl":{"offset":offset,"content":batch},
                                    "wandb-summary.json":{"offset":0,"content":[json.dumps(dict(summary,_step=last),allow_nan=False)]}}})
            offset += len(batch)
            last_contact = time.monotonic()
            print("Uploaded", len(batch), "records through", last, flush=True)
            continue
        if stopping or (root / "checkpoint_final.pt").exists():
            post(endpoint,{"complete":True,"exitcode":0})
            break
        if time.monotonic()-last_contact >= 30:
            post(endpoint,{"files":{}})
            last_contact = time.monotonic()
        time.sleep(4)
