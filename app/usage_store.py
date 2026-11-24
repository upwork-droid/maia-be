"""Where KAI keeps what people do with it: every question ("questions") and the "Missed something?" reports ("feedback").

One small JSON file per record, under USAGE_DIR/<kind>/ (default <CHATBOT_DATA>/usage). In the cloud USAGE_DIR is a private Cloud Storage
bucket mounted as a folder (deploy_cloudrun.sh), because Cloud Run keeps nothing between restarts. A file per record is what makes that
safe: a bucket mount has no file locking and the last write to a file wins, so a shared file or a database there would lose records when
two instances write. Files are never rewritten. No database and no client library: the same code runs on a laptop and in the cloud.
"""
import concurrent.futures
import datetime
import json
import logging
import os
import uuid

from . import config

log = logging.getLogger(__name__)


class FileStore:
    def __init__(self, folder):
        self.folder = folder

    def add(self, kind, record):
        now = datetime.datetime.now(datetime.timezone.utc)
        rec = {**record, "id": record.get("id") or uuid.uuid4().hex[:16], "created_at": now.isoformat(timespec="seconds")}
        folder = os.path.join(self.folder, kind)
        os.makedirs(folder, exist_ok=True)
        text = json.dumps(rec, ensure_ascii=False, default=str)   # all of it first: a record that can't be written leaves no half file
        with open(os.path.join(folder, f"{now:%Y-%m-%dT%H-%M-%S-%f}_{rec['id']}.json"), "w", encoding="utf-8") as f:
            f.write(text)
        return rec["id"]

    def list(self, kind, limit=200):
        """The newest records first (the file names start with the time). An unreadable file is skipped and logged, not fatal; files are
        read in parallel, because one by one over a bucket mount a long export would hit the proxy's time limit."""
        folder = os.path.join(self.folder, kind)
        if not os.path.isdir(folder):
            return []

        def read(name):
            try:
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError) as e:
                log.warning("skipped unreadable record %s: %s", name, type(e).__name__)
                return None

        names = sorted((n for n in os.listdir(folder) if n.endswith(".json")), reverse=True)
        out = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for i in range(0, len(names), max(limit, 1)):
                out += [r for r in pool.map(read, names[i:i + max(limit, 1)]) if r]
                if len(out) >= limit:
                    break
        return out[:limit]

    def check(self, require_mount=False):
        """Can records really be kept? A write-and-read at startup, reported by /api/health. Without the bucket mounted, the folder is just
        part of the container: writes succeed and vanish at the next restart, so the cloud also requires a real mount."""
        try:
            if require_mount and not os.path.ismount(self.folder):
                return {"ok": False, "why": f"{self.folder} is not a mounted bucket: records would be lost at restart"}
            os.makedirs(self.folder, exist_ok=True)
            probe = os.path.join(self.folder, f".check-{uuid.uuid4().hex[:8]}")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            with open(probe, encoding="utf-8") as f:
                f.read()
            os.remove(probe)
            return {"ok": True, "folder": self.folder}
        except OSError as e:
            return {"ok": False, "why": f"{type(e).__name__} on {self.folder}"}


_store = None


def get():
    global _store
    if _store is None:
        _store = FileStore(os.environ.get("USAGE_DIR") or os.path.join(config.DATA, "usage"))
    return _store
