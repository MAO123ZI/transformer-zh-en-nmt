"""DeepLab NMT 全栈训练平台 HTTP 服务（零额外依赖，Python 标准库实现）。

启动：
    python platform/server.py --host 127.0.0.1 --port 8765
"""

import argparse
import os
import json
import mimetypes
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import core  # noqa: E402
from trainer import trainer  # noqa: E402

STATIC_DIR = HERE / "static"
MAX_BODY = 80 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    server_version = "DeepLabNMT/1.0"

    def log_message(self, fmt, *args):
        msg = fmt % args
        if "/api/train/status" not in self.path:
            sys.stderr.write(f"[{self.address_string()}] {msg}\n")

    def _send(self, data, status=200, content_type="application/json; charset=utf-8"):
        if isinstance(data, (dict, list)):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        elif isinstance(data, str):
            body = data.encode("utf-8")
        else:
            body = data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _query(self):
        return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

    def do_GET(self):
        parsed = urlparse(self.path)
        path, q = parsed.path, self._query()
        try:
            if path in ("/", "/index.html"):
                return self._send((STATIC_DIR / "index.html").read_bytes(), content_type="text/html; charset=utf-8")
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                f = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() not in f.parents and f != STATIC_DIR.resolve():
                    raise ValueError("非法静态路径")
                if not f.exists() or not f.is_file():
                    return self._send({"error": "not found"}, 404)
                ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                    ctype += "; charset=utf-8"
                return self._send(f.read_bytes(), content_type=ctype)

            if path == "/api/hardware":
                return self._send(core.hardware_info(force_benchmark=q.get("benchmark") == "1"))
            if path == "/api/datasets":
                files = core.list_split_files()
                stats = {}
                for item in files:
                    if item["group"] == "raw":
                        stats[item["path"]] = core.pairs_stats(core.read_pairs_rel(item["path"]))
                return self._send({"files": files, "raw_stats": stats})
            if path == "/api/data/samples":
                pairs = core.read_pairs_rel(q["path"])
                rows = core.sample_rows(
                    pairs, int(q.get("offset", 0)), int(q.get("limit", 20)),
                    q.get("direction", "zh2en"),
                )
                return self._send({"total": len(pairs), "rows": rows})
            if path == "/api/data/stats":
                pairs = core.read_pairs_rel(q["path"])
                return self._send(core.pairs_stats(pairs))
            if path == "/api/models":
                return self._send({"models": core.list_models(), "training": trainer.snapshot()})
            if path == "/api/model/structure":
                return self._send(core.describe_model(q["path"]))
            if path == "/api/train/status":
                return self._send(trainer.snapshot())
            if path == "/api/metrics":
                p = (ROOT / q["path"]).resolve()
                if ROOT.resolve() not in p.parents or not p.exists():
                    return self._send({"metrics": []})
                lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
                return self._send({"metrics": lines})
            if path == "/api/augment/methods":
                return self._send({"methods": core.AUG_METHODS})
            if path == "/api/metric-files":
                files = []
                for base in (core.MODEL_DIR, ROOT / "outputs"):
                    for p in sorted(base.glob("*/metrics.jsonl")):
                        files.append(str(p.relative_to(ROOT)).replace("\\", "/"))
                return self._send({"files": files})
            if path == "/api/download":
                p = (ROOT / q["path"]).resolve()
                if core.MODEL_DIR.resolve() not in p.parents or not p.exists() or not p.is_file():
                    raise ValueError("文件不存在或不在导出目录")
                ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
                self.send_header("Content-Length", str(p.stat().st_size))
                self.end_headers()
                self.wfile.write(p.read_bytes())
                return
            return self._send({"error": "unknown endpoint"}, 404)
        except Exception as e:
            traceback.print_exc()
            return self._send({"error": str(e)}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/models/upload":
                q = self._query()
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_BODY:
                    raise ValueError("上传文件过大")
                return self._send(core.save_uploaded_model(q.get("filename", "upload.pt"), self.rfile.read(length)))

            body = self._json_body()

            if path == "/api/data/split":
                return self._send(core.split_dataset(
                    body["source"], float(body.get("train_ratio", 0.8)),
                    float(body.get("val_ratio", 0.1)), int(body.get("seed", 42)),
                    body.get("name", "split"),
                ))
            if path == "/api/data/augment":
                return self._send(core.augment_data(
                    body["source"], body.get("methods", ["word_dropout"]),
                    float(body.get("ratio", 0.2)), int(body.get("seed", 42)),
                    int(body.get("count", 2000)), body.get("name"),
                    bool(body.get("export", False)),
                ))
            if path == "/api/train/start":
                return self._send(trainer.start(body))
            if path == "/api/train/stop":
                return self._send(trainer.stop())
            if path == "/api/models/convert":
                return self._send(core.export_model(body["path"], body["format"], body.get("name")))
            if path == "/api/models/delete":
                return self._send(core.delete_model_file(body["path"]))
            if path == "/api/infer":
                return self._send(core.infer_text(
                    body["model"], body["text"],
                    int(body.get("beam_size", 4)), int(body.get("max_len", 80)),
                    attn_layer=int(body.get("attn_layer", -1)),
                    attn_head=int(body.get("attn_head", 0)),
                    direction=body.get("direction") or None,
                ))
            if path == "/api/infer/batch":
                return self._send(core.infer_batch(
                    body["model"], body["texts"],
                    int(body.get("beam_size", 4)), int(body.get("max_len", 80)),
                    direction=body.get("direction") or None,
                ))
            if path == "/api/evaluate":
                pairs = core.read_pairs_rel(body["data_path"])
                return self._send(core.evaluate_pair_bleu(
                    body["model"], pairs,
                    beam_size=int(body.get("beam_size", 4)),
                    max_len=int(body.get("max_len", 80)),
                    direction=body.get("direction") or None,
                    samples=int(body.get("samples", 200)),
                ))
            return self._send({"error": "unknown endpoint"}, 404)
        except Exception as e:
            traceback.print_exc()
            return self._send({"error": str(e)}, 400)


def main():
    ap = argparse.ArgumentParser()
    default_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    ap.add_argument("--host", default=os.environ.get("HOST", default_host))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    args = ap.parse_args()
    hw = core.hardware_info()
    print("=" * 60)
    print("  DeepLab NMT 全栈训练平台")
    print("=" * 60)
    print(f"  PyTorch {hw['torch_version']} | CUDA {hw['gpu']['cuda_version']}")
    print(f"  推荐设备: {hw['recommended_device']} ({hw['gpu']['name'] or 'CPU'})")
    print(f"  访问地址: http://{args.host}:{args.port}")
    print("  按 Ctrl+C 停止服务")
    print("=" * 60, flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
