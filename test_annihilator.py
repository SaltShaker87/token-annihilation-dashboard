#!/usr/bin/env python3
"""Stdlib checks for the Ollama, vLLM, SGLang and llama.cpp token counting. Run: python3 test_annihilator.py"""
import contextlib, http.client, http.server, io, json, os, socket, sqlite3, subprocess, sys, tempfile, threading, time, unittest
from socketserver import ThreadingMixIn

os.environ.setdefault("DASH_BIND", "127.0.0.1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import token_annihilator as ta


def parse(body, req=b"{}"):
    if isinstance(body, str): body = body.encode()
    return ta.parse_usage("/test", req, body)


class ParseTests(unittest.TestCase):
    def test_ollama_ndjson_and_pretty_json(self):
        body = '\n'.join(['{"model":"llama3","done":false,"message":{"content":"Hi"}}',
                          '{"model":"llama3","done":true,"prompt_eval_count":10,"eval_count":20,"eval_duration":2000000000}'])
        self.assertEqual(parse(body), ("llama3", 10, 20, 2.0))
        self.assertEqual(parse('{\n  "model": "m",\n  "prompt_eval_count": 1,\n  "eval_count": 2\n}\n')[:3], ("m", 1, 2))

    def test_openai_sse_ignores_null_usage_and_done(self):
        body = ('data: {"model":"streamy","usage":null}\n\n'
                'data: {"model":"streamy","usage":{"prompt_tokens":3,"completion_tokens":4}}\n\ndata: [DONE]\n')
        self.assertEqual(parse(body, b'{"model":"from-req"}'), ("streamy", 3, 4, None))

    def test_llamacpp_openai_timings(self):
        body = '{"model":"gguf","usage":{"prompt_tokens":8,"completion_tokens":6},"timings":{"predicted_ms":250}}'
        self.assertEqual(parse(body), ("gguf", 8, 6, 0.25))

    def test_embeddings_use_the_usage_object_not_the_vectors(self):
        body = '{"model":"e","data":[{"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":6,"total_tokens":6}}'
        self.assertEqual(parse(body), ("e", 6, 0, None))   # our version records 0 output tokens

    def test_responses_api_usage(self):
        self.assertEqual(parse('{"model":"r","usage":{"input_tokens":9,"output_tokens":11,"total_tokens":20}}'), ("r", 9, 11, None))
        body = ('event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
                'event: response.completed\ndata: {"type":"response.completed","response":{"model":"rs","usage":{"input_tokens":2,"output_tokens":3}}}\n\n')
        self.assertEqual(parse(body), ("rs", 2, 3, None))
        self.assertEqual(ta.add_usage_opt("/v1/responses", b'{"stream":true}'), b'{"stream":true}')   # never inject there

    def test_request_model_fallback(self):
        self.assertEqual(parse('{"id":"x"}', b'{"model":"asked"}'), ("asked", None, None, None))

    def test_stream_usage_injection(self):
        out = json.loads(ta.add_usage_opt("/v1/chat/completions", b'{"stream":true}'))
        self.assertEqual(out["stream_options"], {"include_usage": True})
        self.assertEqual(ta.add_usage_opt("/v1/chat/completions", b'{"stream":true,"stream_options":{}}'), b'{"stream":true,"stream_options":{}}')
        self.assertEqual(ta.add_usage_opt("/api/chat", b'{"stream":true}'), b'{"stream":true}')
        self.assertEqual(ta.add_usage_opt("/v1/chat/completions", b'not json'), b'not json')
        # /v1/completions is what `vllm bench serve` calls. Same ask, and an ask the client already made is left alone.
        out = json.loads(ta.add_usage_opt("/v1/completions", b'{"model":"m","prompt":"hi","stream":true}'))
        self.assertEqual(out["stream_options"], {"include_usage": True})
        already = b'{"stream":true,"stream_options":{"include_usage":true}}'
        self.assertEqual(ta.add_usage_opt("/v1/completions", already), already)
        self.assertEqual(ta.add_usage_opt("/v1/completions", b'{"stream":false}'), b'{"stream":false}')

    def test_vllm_bench_completions_usage(self):
        # The shape vLLM and SGLang send: a chunk with usage null, then a chunk that carries the counts, then [DONE].
        body = ('data: {"id":"cmpl","object":"text_completion","model":"Inkling-2-Mini","choices":[{"text":"hi","index":0}],"usage":null}\n\n'
                'data: {"id":"cmpl","object":"text_completion","model":"Inkling-2-Mini","choices":[],"usage":{"prompt_tokens":12,"total_tokens":20,"completion_tokens":8}}\n\n'
                'data: [DONE]\n')
        self.assertEqual(parse(body, b'{"model":"Inkling-2-Mini","prompt":"hi","stream":true}'), ("Inkling-2-Mini", 12, 8, None))
        plain = '{"id":"cmpl","object":"text_completion","model":"Inkling-2-Mini","choices":[{"text":"hi"}],"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}}'
        self.assertEqual(parse(plain)[:3], ("Inkling-2-Mini", 5, 6))


def _llama_req(task, prompt, out, n_tokens, load=None, prefix="", eval_ms=200.0):
    lines = []
    if load:
        lines.append(load)
    lines.append("%sslot print_timing: id  0 | task %d | prompt eval time = %10.2f ms / %5d tokens" % (prefix, task, 10.0, prompt))
    lines.append("%sslot print_timing: id  0 | task %d |        eval time = %10.2f ms / %5d tokens" % (prefix, task, eval_ms, out))
    lines.append("%sslot print_timing: id  0 | task %d |       total time = %10.2f ms" % (prefix, task, 10.0 + eval_ms))
    lines.append("%sslot      release: id  0 | task %d | stop processing: n_tokens = %d, truncated = 0" % (prefix, task, n_tokens))
    return ("\n".join(lines) + "\n").encode()


class LlamaLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = (ta.DB, tuple(ta.TOT), list(ta.DONE), ta.LIVE_VER[0], ta.LLAMA_READ_MAX,
                      ta.LLAMA_LOG, ta.OPENAI_PROXIES, ta.ENGINES)
        ta.DB = os.path.join(self.tmp, "s.db")
        ta.init_db()

    def tearDown(self):
        db, tot, done, ver, cap, log, proxies, engines = self.saved
        ta.DB = db
        ta.TOT[:] = tot
        ta.DONE[:] = done
        ta.LIVE_VER[0] = ver
        ta.LLAMA_READ_MAX = cap
        ta.LLAMA_LOG = log
        ta.OPENAI_PROXIES = proxies
        ta.ENGINES = engines

    def _rows(self):
        return sqlite3.connect(ta.DB).execute(
            "SELECT source, model, input_tokens, output_tokens, eval_s FROM requests ORDER BY id").fetchall()

    def test_log_tail_counts_requests(self):
        log = os.path.join(self.tmp, "server.log")
        with open(log, "wb") as f:
            f.write(_llama_req(7, 12, 30, 42, load="llama_model_loader: load_model: loading model '/models/my-gguf.gguf'"))
        with open(log, "rb") as f:
            before = f.read()
        mtime = os.stat(log).st_mtime_ns
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(ta.llama_scan(log), 0)   # reading it again does not count twice
        with open(log, "rb") as f:
            self.assertEqual(f.read(), before)   # the log itself is never written
        self.assertEqual(os.stat(log).st_mtime_ns, mtime)
        self.assertEqual(self._rows(), [("llamacpp", "my-gguf", 12, 30, 0.2)])

    def test_missing_log_is_not_an_error_and_is_not_created(self):
        missing = os.path.join(self.tmp, "no-such-dir", "run", "server.log")
        self.assertEqual(ta.llama_scan(missing), 0)
        self.assertFalse(os.path.exists(os.path.dirname(missing)))
        self.assertEqual(ta.llama_scan(self.tmp), 0)   # a directory, not a file
        self.assertEqual(self._rows(), [])

    def test_modern_log_uses_prompt_eval_not_context_size(self):
        # Real llama-server lines: release n_tokens is the slot context (28639), not 467+189.
        # Colour codes and a harness prefix sit in front. Neither is part of the count.
        body = "\n".join([
            "\x1b[32m0.00.018.151 I srv    load_model: loading model '/models/Qwen3.6-27B-Q4_K_M.gguf'\x1b[0m",
            "Nov  4 03:14:01 spark \x1b[32m1482.46.938.685 I slot print_timing: id  3 | task 232040 | prompt eval time =     897.72 ms /   467 tokens (    1.92 ms per token,   520.21 tokens per second)\x1b[0m",
            "Nov  4 03:14:01 spark 1482.46.938.692 I slot print_timing: id  3 | task 232040 |        eval time =   24572.14 ms /   189 tokens (  130.01 ms per token,     7.69 tokens per second)",
            "1482.46.938.693 I slot print_timing: id  3 | task 232040 |       total time =   25469.85 ms /   656 tokens",
            "1482.46.938.694 I slot print_timing: id  3 | task 232040 |    graphs reused =     224999",
            "1482.46.940.473 I slot      release: id  3 | task 232040 | stop processing: n_tokens = 28639, truncated = 0",
        ]) + "\n"
        log = os.path.join(self.tmp, "server.log")
        with open(log, "w") as f:
            f.write(body)
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(ta.llama_scan(log), 0)
        source, model, inp, out, eval_s = self._rows()[0]
        self.assertEqual((source, model, inp, out), ("llamacpp", "Qwen3.6-27B-Q4_K_M", 467, 189))
        self.assertNotEqual(inp, 28639 - 189)
        self.assertAlmostEqual(eval_s, 24.57214, places=2)
        labels = {s["label"]: s["tok"] for s in ta.api_stats()["sources"]}
        self.assertEqual(labels["llama.cpp"], 467 + 189)
        board = ta.api_stats()["leaderboard"][0]
        self.assertEqual(board["model"], "Qwen3.6-27B-Q4_K_M")
        self.assertIn("llama.cpp", board["src"])

    def test_older_generation_eval_lines_count_too(self):
        log = os.path.join(self.tmp, "server.log")
        with open(log, "w") as f:
            f.write("INFO [print_timings] prompt eval time     =    643.03 ms /     8 tokens | id_task=30\n"
                    "INFO [print_timings] generation eval time =     784.10 ms /     5 runs | id_task=30\n"
                    "INFO [print_timings]           total time =    1427.13 ms | id_task=30\n")
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(self._rows()[0][:4], ("llamacpp", "llama.cpp", 8, 5))

    def test_interleaved_tasks_are_both_counted(self):
        log = os.path.join(self.tmp, "server.log")
        a = _llama_req(1, 10, 4, 99999).split(b"\n")
        b = _llama_req(2, 3, 7, 99999).split(b"\n")
        # task 2's prompt line, then all of task 1, then the rest of task 2. The huge n_tokens must not win.
        lines = [b[0], a[0], a[1], a[2], a[3], b[1], b[2], b[3]]
        with open(log, "wb") as f:
            f.write(b"\n".join(lines) + b"\n")
        self.assertEqual(ta.llama_scan(log), 2)
        self.assertEqual(sorted((row[2], row[3]) for row in self._rows()), [(3, 7), (10, 4)])

    def test_partial_line_waits_and_junk_does_not_get_reread(self):
        log = os.path.join(self.tmp, "server.log")
        full = _llama_req(4, 6, 8, 14)
        mark = b"|        eval time"
        cut = full.index(mark) + len(b"|        ev")   # prompt line is complete; the eval line is cut off
        with open(log, "wb") as f:
            f.write(b"warmup noise\n" * 5)
            f.write(full[:cut])
        self.assertEqual(ta.llama_scan(log), 0)
        off = sqlite3.connect(ta.DB).execute("SELECT off FROM llama_state").fetchone()[0]
        self.assertGreater(off, 0)
        self.assertLess(off, os.path.getsize(log))
        with open(log, "ab") as f:
            f.write(full[cut:])
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(ta.llama_scan(log), 0)
        self.assertEqual(self._rows(), [("llamacpp", "llama.cpp", 6, 8, 0.2)])

    def test_append_counts_only_the_new_request(self):
        log = os.path.join(self.tmp, "server.log")
        with open(log, "wb") as f:
            f.write(_llama_req(1, 2, 3, 5))
        self.assertEqual(ta.llama_scan(log), 1)
        with open(log, "ab") as f:
            f.write(_llama_req(2, 4, 5, 9))
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(ta.llama_scan(log), 0)
        self.assertEqual([(r[2], r[3]) for r in self._rows()], [(2, 3), (4, 5)])

    def test_truncation_counts_the_new_contents(self):
        log = os.path.join(self.tmp, "server.log")
        with open(log, "wb") as f:
            f.write(b"header-one\n" + _llama_req(1, 2, 3, 5) + b"padding-so-this-file-is-longer\n")
        self.assertEqual(ta.llama_scan(log), 1)
        # Replaced in place, and already longer than the old offset, so size alone is not the signal.
        with open(log, "wb") as f:
            f.write(b"header-two-different\n" + _llama_req(9, 8, 1, 9) + b"and some extra lines so the new file is longer than the old one\n" * 3)
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(sorted((r[2], r[3]) for r in self._rows()), [(2, 3), (8, 1)])
        self.assertEqual(ta.llama_scan(log), 0)

    def test_rename_rotation_keeps_the_unread_tail_and_the_new_file(self):
        log = os.path.join(self.tmp, "server.log")
        first, second = _llama_req(1, 2, 3, 5), _llama_req(2, 4, 6, 10)
        with open(log, "wb") as f:
            f.write(first + second)
        ta.LLAMA_READ_MAX = len(first)
        self.assertEqual(ta.llama_scan(log), 1)
        os.rename(log, log + ".1")
        third = _llama_req(3, 7, 8, 15, load="srv load_model: loading model '/m/rotated.gguf'")
        with open(log, "wb") as f:
            f.write(third)
        ta.LLAMA_READ_MAX = 10 ** 7
        self.assertEqual(ta.llama_scan(log), 2)   # the rest of the renamed file, then the new file
        self.assertEqual(sorted((r[1], r[2], r[3]) for r in self._rows()),
                         [("llama.cpp", 2, 3), ("llama.cpp", 4, 6), ("rotated", 7, 8)])
        self.assertEqual(ta.llama_scan(log), 0)

    def test_old_llama_state_table_still_resumes(self):
        log = os.path.join(self.tmp, "server.log")
        body = _llama_req(1, 2, 3, 5, load="load_model: loading model '/m/old.gguf'")
        with open(log, "wb") as f:
            f.write(body)
        st = os.stat(log)
        c = sqlite3.connect(ta.DB)
        c.execute("CREATE TABLE llama_state(path TEXT PRIMARY KEY, ino INTEGER, off INTEGER)")
        c.execute("INSERT INTO llama_state(path, ino, off) VALUES(?,?,?)", (log, st.st_ino, st.st_size))
        c.commit(); c.close()
        self.assertEqual(ta.llama_scan(log), 0)   # the stored offset is already at the end
        with open(log, "ab") as f:
            f.write(_llama_req(2, 6, 7, 13))
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual([(r[2], r[3]) for r in self._rows()], [(6, 7)])

    def test_old_requests_stay_out_of_the_live_gauge(self):
        log = os.path.join(self.tmp, "server.log")
        with open(log, "w") as f:
            f.write("10.00.000.000 I slot print_timing: id  0 | task 1 | prompt eval time =      10.00 ms /     4 tokens\n"
                    "10.00.000.100 I slot print_timing: id  0 | task 1 |        eval time =     200.00 ms /     5 tokens\n"
                    "10.00.000.200 I slot print_timing: id  0 | task 1 |       total time =     210.00 ms /     9 tokens\n")
        old = time.time() - 3600
        os.utime(log, (old, old))
        ta.DONE.clear()
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(ta.DONE, [])
        self.assertEqual(self._rows()[0][2:4], (4, 5))

    def test_a_request_that_just_finished_is_shown_live(self):
        log = os.path.join(self.tmp, "server.log")
        with open(log, "wb") as f:
            f.write(_llama_req(1, 4, 5, 9))
        ta.DONE.clear()
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(ta.DONE[-1][1]["src"], "llamacpp")
        self.assertEqual((ta.DONE[-1][1]["in"], ta.DONE[-1][1]["out"]), (4, 5))

    def test_json_log_lines(self):
        log = os.path.join(self.tmp, "server.log")
        def line(msg, task):
            return json.dumps({"msg": msg, "id_task": task})
        with open(log, "w") as f:
            f.write(line("prompt eval time = 10.00 ms / 4 tokens", 3) + "\n")
            f.write(line("eval time = 200.00 ms / 6 tokens", 3) + "\n")
            f.write(line("total time = 210.00 ms / 10 tokens", 3) + "\n")
        self.assertEqual(ta.llama_scan(log), 1)
        self.assertEqual(self._rows()[0][2:4], (4, 6))

    def test_default_log_path_and_proxy_choice(self):
        self.assertEqual(ta.DEFAULT_LLAMA_LOG, os.path.expanduser(os.path.join("~", "pixpilot", "run", "server.log")))
        self.assertEqual(ta.resolve_llama_log(present=False), ta.DEFAULT_LLAMA_LOG)
        self.assertEqual(ta.resolve_llama_log("", True), "")
        ta.OPENAI_PROXIES = None
        ta.ENGINES = ["ollama", "vllm", "llamacpp"]
        ta.LLAMA_LOG = ""
        self.assertIn("llamacpp:8081=127.0.0.1:8080", ta.proxy_specs())
        ta.LLAMA_LOG = ta.DEFAULT_LLAMA_LOG
        specs = ta.proxy_specs()
        self.assertIn("vllm:", specs)
        self.assertNotIn("llamacpp", specs)


class MigrationTests(unittest.TestCase):
    def test_older_build_rows_get_their_real_runtime(self):
        tmp = tempfile.mkdtemp(); old = ta.DB
        try:
            ta.DB = os.path.join(tmp, "s.db"); c = ta.db()
            c.execute("ALTER TABLE requests ADD COLUMN backend TEXT")
            c.executemany("INSERT INTO requests(ts,model,input_tokens,output_tokens,source,backend) VALUES(?,?,?,?,?,?)",
                          [(1, "qwen", 1, 2, "proxy", "vllm"), (2, "small", 1, 2, "proxy", "ollama"), (3, "gguf", 1, 2, "proxy", "llamacpp"), (4, None, None, None, "backfill", "ollama")])
            c.commit(); c.close()
            ta.init_db(); ta.init_db()   # idempotent
            rows = sqlite3.connect(ta.DB).execute("SELECT model, source FROM requests ORDER BY ts").fetchall()
            self.assertEqual(rows, [("qwen", "vllm"), ("small", "proxy"), ("gguf", "llamacpp"), (None, "backfill")])
        finally: ta.DB = old

    def test_older_build_env_vars_still_start_proxies(self):
        saved = (ta.OPENAI_PROXIES, ta.ENGINES, ta.LLAMA_LOG, dict(os.environ))
        try:
            ta.OPENAI_PROXIES, ta.ENGINES, ta.LLAMA_LOG = None, ["ollama", "vllm", "llamacpp"], ""
            os.environ.update(VLLM_PROXY_PORT="9001", VLLM_UPSTREAM_PORT="9000")
            self.assertEqual(ta.proxy_specs(), "vllm:9001=127.0.0.1:9000,llamacpp:8081=127.0.0.1:8080")
            ta.LLAMA_LOG = "/tmp/x.log"; self.assertEqual(ta.proxy_specs(), "vllm:9001=127.0.0.1:9000")   # log tail counts llama.cpp
            ta.OPENAI_PROXIES = ""; self.assertEqual(ta.proxy_specs(), "")   # explicitly empty = none
            ta.OPENAI_PROXIES = None; self.assertFalse(ta.auto_proxies())   # VLLM_* set: the user asked for it, start now
            for k in ta.LEGACY_ENV: os.environ.pop(k, None)
            self.assertTrue(ta.auto_proxies())   # nothing configured: defaults wait for detection
        finally:
            ta.OPENAI_PROXIES, ta.ENGINES, ta.LLAMA_LOG = saved[:3]; os.environ.clear(); os.environ.update(saved[3])


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _reply(self, body, status=200):
        body = body.encode() if isinstance(body, str) else body
        self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        g = getattr(self.server, "gets", {}).get(self.path)
        self._reply(g) if g else self._reply('{"error":"nope"}', 404)
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)); self.server.seen.append((self.path, body))
        q = self.server.queue.get(self.path.split("?")[0])
        item = q.pop(0) if q else '{"ok":true}'
        if isinstance(item, list):   # a slow token stream, one SSE event at a time
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            for part in item:
                p = part.encode(); self.wfile.write(b"%x\r\n%s\r\n" % (len(p), p)); self.wfile.flush(); time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n"); return
        self._reply(item)


class Server(ThreadingMixIn, http.server.HTTPServer): daemon_threads = True; allow_reuse_address = True


def req(port, method, path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
    r = c.getresponse(); d = r.read(); c.close(); return r.status, d


class ProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="annihilator-"); cls.db = os.path.join(cls.tmp, "stats.db")
        cls.up = {"ollama": 19134, "vllm": 19100, "llamacpp": 19180}
        cls.px = {"ollama": 18135, "vllm": 18136, "llamacpp": 18137}; cls.dash = 18180
        queues = {
            "ollama": {"/api/chat": ['{"model":"llama3","done":false}\n{"model":"llama3","done":true,"prompt_eval_count":10,"eval_count":20,"eval_duration":2000000000}']},
            "vllm": {"/v1/chat/completions": [
                '{"model":"meta-llama","usage":{"prompt_tokens":5,"completion_tokens":7}}',
                'data: {"model":"streamy","usage":null}\n\ndata: {"model":"streamy","usage":{"prompt_tokens":3,"completion_tokens":4}}\n\ndata: [DONE]\n',
                '{"id":"blank"}',
                ['data: {"model":"slowpoke","choices":[{"delta":{"content":"a"}}]}\n\n'] * 4 +
                ['data: {"model":"slowpoke","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":5}}\n\n', 'data: [DONE]\n\n']]},
            "llamacpp": {"/v1/chat/completions": ['{"model":"gguf","usage":{"prompt_tokens":8,"completion_tokens":6},"timings":{"predicted_ms":250}}']},
        }
        gets = {"ollama": {"/api/version": '{"version":"0.12.0"}', "/api/tags": '{"models":[]}'},
                "vllm": {"/v1/models": '{"object":"list","data":[{"id":"qwen","owned_by":"vllm"}]}'},
                "llamacpp": {"/v1/models": '{"object":"list","data":[{"id":"gguf","owned_by":"llamacpp"}]}'}}
        cls.servers = {}
        for k, port in cls.up.items():
            s = Server(("127.0.0.1", port), Handler); s.queue = queues[k]; s.seen = []; s.gets = gets[k]
            threading.Thread(target=s.serve_forever, daemon=True).start(); cls.servers[k] = s
        env = dict(os.environ, STATS_DB=cls.db, DASH_BIND="127.0.0.1", DASH_PORT=str(cls.dash), PROXY_BIND="127.0.0.1",
                   PROXY_PORT=str(cls.px["ollama"]), UPSTREAM_HOST="127.0.0.1", UPSTREAM_PORT=str(cls.up["ollama"]), LLAMA_LOG="",
                   OPENAI_PROXIES="vllm:%d=127.0.0.1:%d,llamacpp:%d=127.0.0.1:%d" % (cls.px["vllm"], cls.up["vllm"], cls.px["llamacpp"], cls.up["llamacpp"]),
                   AUTO_DETECT="0")
        cls.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "token_annihilator.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        cls.boot = ""; deadline = time.time() + 8
        while time.time() < deadline and "Ollama proxy" not in cls.boot: cls.boot += cls.proc.stdout.readline()
        time.sleep(0.3)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try: cls.proc.wait(timeout=3)
        except subprocess.TimeoutExpired: cls.proc.kill()
        cls.proc.stdout.close()
        for s in cls.servers.values(): s.shutdown(); s.server_close()

    def test_startup_lists_three_proxies(self):
        self.assertIn("vLLM proxy 127.0.0.1:18136 -> 127.0.0.1:19100", self.boot)
        self.assertIn("llama.cpp proxy 127.0.0.1:18137 -> 127.0.0.1:19180", self.boot)
        self.assertIn("Ollama proxy 127.0.0.1:18135 -> 127.0.0.1:19134", self.boot)

    def test_counts_each_engine_and_serves_dashboard(self):
        self.assertEqual(req(self.px["ollama"], "POST", "/api/chat", {"model": "llama3"})[0], 200)
        self.assertEqual(req(self.px["vllm"], "POST", "/v1/chat/completions", {"model": "meta-llama"})[0], 200)
        st, streamed = req(self.px["vllm"], "POST", "/v1/chat/completions", {"model": "streamy", "stream": True})
        self.assertIn(b"[DONE]", streamed)
        self.assertIn(b'"include_usage": true', self.servers["vllm"].seen[-1][1])   # usage was requested upstream
        self.assertEqual(req(self.px["vllm"], "POST", "/v1/chat/completions", {"model": "a<b>"})[0], 200)
        self.assertEqual(req(self.px["llamacpp"], "POST", "/v1/chat/completions", {"model": "gguf"})[0], 200)
        st, tags = req(self.px["ollama"], "GET", "/api/tags"); self.assertEqual(st, 200)   # untracked passthrough
        deadline = time.time() + 3; rows = []
        while time.time() < deadline and len(rows) < 5:
            rows = sqlite3.connect(self.db).execute("SELECT source, model, input_tokens, output_tokens, eval_s FROM requests ORDER BY id").fetchall(); time.sleep(0.05)
        self.assertEqual(rows, [("proxy", "llama3", 10, 20, 2.0), ("vllm", "meta-llama", 5, 7, None), ("vllm", "streamy", 3, 4, None),
                                ("vllm", "a<b>", None, None, None), ("llamacpp", "gguf", 8, 6, 0.25)])
        st, page = req(self.dash, "GET", "/"); self.assertEqual(st, 200); text = page.decode()
        self.assertIn('src="static/icon.webp"', text); self.assertIn("static/splash.mp4", text)
        self.assertIn("esc(x.model)", text)   # model names are HTML-escaped client-side; embedded JSON escapes "</"
        self.assertIn("id=setBtn", text); self.assertIn("id=setDlg", text)   # settings gear + window
        self.assertIn("viewport-fit=cover", text); self.assertIn("id=setScroll", text); self.assertIn("100dvh", text)   # mobile-safe settings window
        self.assertIn("id=msToggle", text); self.assertIn('class="chips one" id=msList', text)   # badges start collapsed
        self.assertIn("id=updBtn", text); self.assertIn(">Update</button>", text)
        self.assertIn('"version": "%s"' % ta.read_version(), text); self.assertIn('"boot":', text)
        st, img = req(self.dash, "GET", "/static/icon-32.png"); self.assertTrue(img.startswith(b"\x89PNG"))
        j = json.loads(req(self.dash, "GET", "/api/stats")[1])
        labels = {s["label"]: s["tok"] for s in j["sources"]}
        self.assertEqual(labels, {"Ollama": 30, "vLLM": 19, "llama.cpp": 14})
        self.assertEqual(len(j["records"]), 27)
        self.assertEqual(j["rng"]["nreq"], 5)
        j7 = json.loads(req(self.dash, "GET", "/api/stats?days=7")[1]); self.assertEqual(j7["rng"]["nreq"], 5)
        junk = json.loads(req(self.dash, "GET", "/api/stats?days=%3Cscript%3E")[1]); self.assertIsNone(junk["rng"]["since"])
        rts = {r["label"]: r for r in j["runtimes"]}
        self.assertEqual(set(rts), {"Ollama", "vLLM", "llama.cpp"}); self.assertTrue(all(r["ok"] for r in rts.values()))

    def test_probe_tells_runtimes_apart(self):
        self.assertEqual(ta.probe("127.0.0.1", self.up["ollama"]), "ollama")
        self.assertEqual(ta.probe("127.0.0.1", self.up["vllm"]), "vllm")
        self.assertEqual(ta.probe("127.0.0.1", self.up["llamacpp"]), "llamacpp")
        self.assertIsNone(ta.probe("127.0.0.1", 1))

    def test_default_proxy_pointed_at_vllm_is_labelled_vllm(self):
        saved = list(ta.RUNTIMES)
        try:
            ta.RUNTIMES[:] = [{"src": "proxy", "listen": 1, "up": ("127.0.0.1", self.up["vllm"]), "cls": ta.Proxy, "started": True}]
            ta.check_runtimes(); self.assertEqual(ta.Proxy.SRC, "vllm")
            ta.RUNTIMES[0]["up"] = ("127.0.0.1", self.up["ollama"])
            ta.check_runtimes(); self.assertEqual(ta.Proxy.SRC, "proxy")
        finally: ta.RUNTIMES[:] = saved; ta.Proxy.SRC = "proxy"

    def test_default_proxy_waits_for_the_right_runtime(self):
        saved, bind = list(ta.RUNTIMES), ta.PROXY_BIND
        try:
            ta.RUNTIMES[:] = []; ta.PROXY_BIND = "127.0.0.1"
            H = type("Proxy_vllm", (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": self.up["llamacpp"], "SRC": "vllm"})
            ta.start_proxy(H, "vllm", 18190, ("127.0.0.1", self.up["llamacpp"]), auto=True)   # something else answers there
            ta.check_runtimes(); rt = ta.RUNTIMES[0]
            self.assertFalse(rt["started"]); self.assertFalse(rt["ok"])
            with self.assertRaises(OSError): req(18190, "GET", "/v1/models")   # port left alone
            rt["up"] = ("127.0.0.1", self.up["vllm"]); ta.check_runtimes()   # vLLM shows up later
            self.assertTrue(rt["started"]); self.assertTrue(rt["ok"])
        finally:
            for rt in ta.RUNTIMES:
                if rt.get("srv"): rt["srv"].shutdown(); rt["srv"].server_close()
            ta.RUNTIMES[:] = saved; ta.PROXY_BIND = bind

    def test_streamed_vllm_gets_speed(self):
        while self.servers["vllm"].queue["/v1/chat/completions"][:-1]: self.servers["vllm"].queue["/v1/chat/completions"].pop(0)   # if run alone
        st, body = req(self.px["vllm"], "POST", "/v1/chat/completions", {"model": "slowpoke", "stream": True})
        self.assertEqual(st, 200); self.assertIn(b"[DONE]", body)
        deadline = time.time() + 3; r = None
        while time.time() < deadline and not r:
            r = sqlite3.connect(self.db).execute("SELECT input_tokens, output_tokens, eval_s FROM requests WHERE model='slowpoke'").fetchone(); time.sleep(0.05)
        self.assertEqual(r[:2], (2, 5)); self.assertTrue(0.1 < r[2] < 2, r)



class MascotTests(unittest.TestCase):
    def test_brand_uses_the_inhaling_robot(self):
        p = ta.PAGE
        self.assertIn('id=mascotImg', p)
        self.assertIn('src="static/mascot-idle.webp"', p)
        self.assertIn('href="static/mascot-inhale.webp"', p)   # preloaded so the first swap is not blank
        self.assertIn('alt="Angry chip robot inhaling tokens"', p)
        self.assertIn('mascotSync()', p)
        self.assertIn('setTimeout(go,1500)', p)
        self.assertIn('if(mascotOn)return', p)   # an SSE tick must not restart the loop
        self.assertIn('mascotIdle(true)', p)   # a dropped feed goes idle immediately
        self.assertIn("prefers-reduced-motion: reduce", p)
        self.assertNotIn("mascotVid", p)
        self.assertNotIn("mascot-inhale.webm", p)
        self.assertNotIn("mascot-inhale.mp4", p)
        self.assertNotIn("mascot-idle.png", p)
        self.assertNotIn("static/icon-128.png", p)
        self.assertIn('src="static/icon.webp"', p)   # milestone box still uses the old art
        self.assertIn('class=orb src="static/icon.webp"', p)
        self.assertIn('poster="static/icon-180.png"', p)   # share / celebration video untouched
        self.assertIn("static/splash.mp4", p)

    def test_mascot_files_are_served_with_their_types(self):
        srv = ta.TS(("127.0.0.1", 0), ta.Dash)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        port = srv.server_address[1]
        bodies = {}
        for path, ctype, magic in (
            ("/static/mascot-idle.webp", "image/webp", b"RIFF"),
            ("/static/mascot-inhale.webp", "image/webp", b"RIFF"),
        ):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", path)
            r = c.getresponse(); body = r.read(); c.close()
            self.assertEqual(r.status, 200, path)
            self.assertEqual(r.getheader("Content-Type"), ctype, path)
            self.assertTrue(body.startswith(magic) and b"WEBP" in body[:16], path)
            bodies[path] = body
        self.assertNotIn(b"ANIM", bodies["/static/mascot-idle.webp"])   # the still is one frame
        self.assertIn(b"ANIM", bodies["/static/mascot-inhale.webp"])   # the loop is an animated webp
        self.assertLess(len(bodies["/static/mascot-inhale.webp"]), 260000)
        for path in ("/static/mascot-inhale.webm", "/static/mascot-inhale.mp4", "/static/mascot-idle.png"):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", path)
            r = c.getresponse(); r.read(); c.close()
            self.assertEqual(r.status, 404, path)



class GaugeDecayTests(unittest.TestCase):
    # runs the page's real gauge animation loop in node with a fake clock and DOM
    def run_gauge(self, start_tps, arrivals, hz, secs, win=3000, tau="1/3"):
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        p = ta.PAGE
        js = p[p.index("let last=performance.now()"):p.index("document.addEventListener('visibilitychange'")]
        stub = """let NOW=0;const performance={now:()=>NOW};const document={hidden:false};const requestAnimationFrame=()=>{};
const E={};const $=id=>E[id]||(E[id]={textContent:'',setAttribute(){}});
let curTps=%f,hist=Array(60).fill(0),secOut=0,arr=[];const WIN=%d,T0=0,TAU=%s;let seeded=true;
""" % (start_tps, win, tau)
        drive = """const A=%s,step=1000/%d;let i=0;for(let t=step;t<=%d;t+=step){while(i<A.length&&A[i][A[i].length>2?1:0]<=t){arr.push(A[i].length>2?A[i]:[A[i][0],A[i][0],A[i][1]]);i++}NOW=t;frame(t)}
console.log(JSON.stringify({shown:$('tps').textContent,cur:curTps}))""" % (json.dumps(arrivals), hz, secs * 1000)
        out = subprocess.run([node, "-e", stub + js + drive], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_batched_non_streamed_load_is_steady(self):
        # 8 parallel non-streamed requests, each 20 s long, 400 tokens, finishing together every 20 s = 160 tok/s.
        # Spread over their duration in a 60 s window, the needle must hold near 160 instead of spiking and dropping.
        arrivals = [[e - 20000, e, 3200] for e in range(20000, 120001, 20000)]
        seen = []
        for secs in range(62, 121, 3):
            seen.append(float(self.run_gauge(160, [a for a in arrivals], 60, secs, win=60000, tau=6)["shown"]))
        self.assertTrue(all(110 <= v <= 180 for v in seen), seen); self.assertLess(max(seen) - min(seen), 30, seen)   # the batch still in flight is unknown until it ends, so it reads a bit under 160

    def test_gauge_shows_aggregate_rate(self):
        # 96 tokens every 1 s = 96 tok/s total (three in-flight requests at ~32 each)
        arrivals = [[t, t, 96] for t in range(1000, 30001, 1000)]
        r = self.run_gauge(0, arrivals, 60, 30, win=25000, tau=4)
        self.assertAlmostEqual(float(r["shown"]), 96, delta=8)

    def test_idle_gauge_decays_to_zero(self):
        # a finished request leaves the gauge at ~1.6 tok/s; with no new tokens it must reach 0 on any refresh rate
        for hz in (30, 60, 120, 144, 240):
            r = self.run_gauge(1.6, [], hz, 10)
            self.assertEqual(r["shown"], "0.0", hz)
            self.assertEqual(r["cur"], 0, hz)

    def test_gauge_tracks_steady_load(self):
        # 10 tokens every 100 ms = 100 tok/s
        arrivals = [[t, 10] for t in range(100, 10001, 100)]
        for hz in (60, 144):
            r = self.run_gauge(0, arrivals, hz, 10)
            self.assertAlmostEqual(float(r["shown"]), 100, delta=5)


class OdometerTests(unittest.TestCase):
    # runs the page's real odometer code in node against a fake DOM and reads back what would be drawn
    def run_odo(self, seq, width=900):
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        p = ta.PAGE
        js = p[p.index("const ODO=$('odo')"):p.index("if(window.ResizeObserver)")]
        stub = """
const W=%d;let HTML='';const cls=new Set();
const odo={style:{setProperty(){}},parentElement:{clientWidth:W},classList:{toggle(c,on){on?cls.add(c):cls.delete(c)}},
 set innerHTML(v){HTML=v},get innerHTML(){return HTML},title:'',
 querySelectorAll(){return Array.from({length:(HTML.match(/class=dig>/g)||[]).length},()=>({style:{},parentElement:{classList:{add(){},remove(){}},offsetWidth:0}}))}};
const words_el={textContent:''};const $=id=>id=='odo'?odo:words_el;const fmt=n=>Math.round(n).toLocaleString('en-US');
""" % width
        drive = """const out=[];for(const n of %s){setOdo(n);const shown=reels.map(r=>Math.round(-parseFloat(r.style.transform.slice(11))/DH)).join('');
 const k=HTML.indexOf('<sup>'),sup=k<0?null:parseInt(HTML.slice(k+5));
 out.push({reels:reels.length,shown,sci:cls.has('sci'),exp:sup,commas:HTML.split('>,<').length-1,title:odo.title})}
console.log(JSON.stringify(out))""" % json.dumps(seq)
        out = subprocess.run([node, "-e", stub + js + drive], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_reels_show_exactly_the_digits_of_the_number(self):
        nums = [0, 7, 12935412, 999999999, 1000000000, 1234567890, 123456789012]
        for n, r in zip(nums, self.run_odo(nums)):
            self.assertFalse(r["sci"], n)
            self.assertEqual(r["shown"], str(n))           # no leading zeros, nothing cut off
            self.assertEqual(r["commas"], (len(str(n)) - 1) // 3)

    def test_count_shrinks_back_when_the_range_gets_smaller(self):
        r = self.run_odo([98765432109, 12935412, 5])
        self.assertEqual([x["shown"] for x in r], ["98765432109", "12935412", "5"])

    def test_huge_numbers_switch_to_scientific_notation(self):
        self.assertFalse(self.run_odo([4512345678901])[0]["sci"])   # 4.5T still fits as reels
        r = self.run_odo([45123456789012, 1234567890123456])
        self.assertEqual((r[0]["sci"], r[0]["shown"], r[0]["exp"]), (True, "4512", 13))
        self.assertEqual((r[1]["sci"], r[1]["shown"], r[1]["exp"]), (True, "1234", 15))
        self.assertEqual(r[1]["title"], "1,234,567,890,123,456 tokens")   # exact count still available

    def test_switching_ranges_flips_notation_both_ways(self):
        r = self.run_odo([2345678901234567, 3456789, 2345678901234999])
        self.assertEqual([x["sci"] for x in r], [True, False, True])
        self.assertEqual(r[1]["shown"], "3456789")
        self.assertEqual(r[2]["exp"], 15)

    def test_narrow_card_uses_notation_before_reels_get_unreadable(self):
        n = 123456789012
        self.assertFalse(self.run_odo([n], width=900)[0]["sci"])
        self.assertTrue(self.run_odo([n], width=200)[0]["sci"])

class GaugeTests(unittest.TestCase):
    def test_first_sse_message_only_sets_the_baseline(self):
        # tokens already streamed before the page connected must not count as a 3 s arrival (gauge overshoot on load)
        self.assertIn("de=primed?Math.max(0,e-prevEst):0;primed=true;", ta.PAGE)
        self.assertIn("es.onopen=()=>{primed=false;", ta.PAGE)
        self.assertIn("dg=gprimed?Math.max(0,m.gout-prevGout):0", ta.PAGE)
        self.assertIn("gprimed=false", ta.PAGE)

    def test_live_needle_uses_a_short_window(self):
        self.assertIn("const WIN=25000,", ta.PAGE)
        self.assertIn("hist.push(curTps)", ta.PAGE)
        self.assertIn("id=tpsCap", ta.PAGE)
        self.assertIn("in flight", ta.PAGE)

    def run_done(self, dones, primed=True, metered=None):
        # runs the page's real done-arrival line in node and returns what the gauge window received
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        p = ta.PAGE; i = p.index("if(primed&&!metered.has(f.src)){const r="); line = p[i:p.index("\n", i)]
        js = "const performance={now:()=>1};let arr=[],secOut=0,primed=%s,metered=new Set(%s);const t=performance.now();for(const f of %s){%s}console.log(JSON.stringify({arr,secOut}))" % (
            "true" if primed else "false", json.dumps(metered or []), json.dumps(dones), line)
        out = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_non_streamed_request_moves_the_gauge_when_it_finishes(self):
        # aider through vLLM is non-streamed: out_est stays 0, so the gauge read exactly 0 while the total climbed
        r = self.run_done([{"in": 1222, "out": 62, "est": 0}])
        self.assertEqual(r["arr"], [[1, 1, 62]]); self.assertEqual(r["secOut"], 62)

    def test_streamed_tokens_are_not_counted_twice(self):
        r = self.run_done([{"out": 50, "est": 48}, {"out": 10, "est": 10}])
        self.assertEqual(r["arr"], [[1, 1, 2]])

    def test_done_before_baseline_does_not_spike(self):
        self.assertEqual(self.run_done([{"out": 500, "est": 0}], primed=False)["arr"], [])

    def test_metered_done_is_not_counted_twice(self):
        r = self.run_done([{"out": 80, "est": 0, "src": "TensorFold"}], metered=["TensorFold"])
        self.assertEqual(r["arr"], []); self.assertEqual(r["secOut"], 0)


class Hold(http.server.BaseHTTPRequestHandler):
    """Upstream that reads the request, then waits, so a test can look at the live card mid-flight."""
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, body):
        body = body.encode() if isinstance(body, str) else body
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self._send(getattr(self.server, "get_body", '{"ok":true}'))
    def do_POST(self):
        self.server.seen.append(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.server.arrived.set()
        self.server.gate.wait(4)
        item = self.server.reply
        if isinstance(item, list):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            for part in item:
                p = part.encode(); self.wfile.write(b"%x\r\n%s\r\n" % (len(p), p)); self.wfile.flush(); time.sleep(0.03)
            self.wfile.write(b"0\r\n\r\n"); return
        self._send(item)


class InflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="inflight-")
        self.saved = (ta.DB, tuple(ta.TOT), dict(ta.LIVE), list(ta.DONE), ta.LIVE_VER[0], ta._rid[0], ta.CLIENTS[0])
        ta.DB = os.path.join(self.tmp, "s.db")
        ta.LIVE.clear(); ta.DONE.clear(); ta.init_db()
        self.servers, self.gate = [], threading.Event()
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        self.gate.set()
        for s in self.servers:
            try: s.shutdown(); s.server_close()
            except Exception: pass
        db, tot, live, done, ver, rid, clients = self.saved
        ta.DB = db; ta.TOT[:] = tot; ta.LIVE.clear(); ta.LIVE.update(live); ta.DONE[:] = done
        ta.LIVE_VER[0] = ver; ta._rid[0] = rid; ta.CLIENTS[0] = clients

    def _pair(self, reply):
        up = Server(("127.0.0.1", 0), Hold)
        up.gate, up.arrived, up.seen, up.reply, up.get_body = self.gate, threading.Event(), [], reply, '{"models":[]}'
        threading.Thread(target=up.serve_forever, daemon=True).start()
        H = type("InflightProxy", (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": up.server_address[1], "SRC": "vllm"})
        px = ta.TS(("127.0.0.1", 0), H)
        threading.Thread(target=px.serve_forever, daemon=True).start()
        self.servers.extend((up, px))
        return up, px

    def _post(self, port, path, payload):
        box = {}
        def run():
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
                raw = json.dumps(payload).encode()
                c.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
                r = c.getresponse(); box["res"] = (r.status, r.read()); c.close()
            except Exception as e:
                box["err"] = e
        t = threading.Thread(target=run); t.start(); return t, box

    def _wait_clear(self):
        deadline = time.time() + 2
        while time.time() < deadline:
            if not ta.live_state()[0]: return True
            time.sleep(0.02)
        return False

    def test_nonstream_is_on_the_card_until_the_exact_counts_land(self):
        self.assertIn("s.wait?'waiting for the full answer...'", ta.PAGE)
        answer = '{"model":"quiet","usage":{"prompt_tokens":5,"completion_tokens":7}}'
        up, px = self._pair(answer)
        t, box = self._post(px.server_address[1], "/v1/chat/completions", {"model": "quiet", "stream": False})
        self.assertTrue(up.arrived.wait(3))
        streams, _ = ta.live_state()
        self.assertEqual([(s["model"], s["endpoint"], s["wait"], s["out_est"]) for s in streams], [("quiet", "/v1/chat/completions", True, 0)])
        self.gate.set(); t.join(5)
        self.assertNotIn("err", box); self.assertEqual(box["res"], (200, answer.encode()))
        self.assertTrue(self._wait_clear())
        row = sqlite3.connect(ta.DB).execute("SELECT source, model, input_tokens, output_tokens FROM requests").fetchone()
        self.assertEqual(row, ("vllm", "quiet", 5, 7))

    def test_openai_request_without_stream_is_in_flight_immediately(self):
        answer = '{"model":"plain","usage":{"prompt_tokens":1,"completion_tokens":2}}'
        up, px = self._pair(answer)
        t, box = self._post(px.server_address[1], "/v1/chat/completions", {"model": "plain"})
        self.assertTrue(up.arrived.wait(3))
        streams, _ = ta.live_state()
        self.assertEqual(len(streams), 1); self.assertTrue(streams[0]["wait"]); self.assertEqual(streams[0]["model"], "plain")
        self.gate.set(); t.join(5)
        self.assertEqual(box["res"][0], 200)
        self.assertTrue(self._wait_clear())

    def test_ollama_default_stays_quiet_until_the_answer_starts(self):
        # Ollama streams unless the client says stream:false, so a plain /api/chat is not shown early.
        answer = '{"model":"llama3","done":true,"prompt_eval_count":4,"eval_count":6,"eval_duration":1000000000}'
        up, px = self._pair(answer)
        t, box = self._post(px.server_address[1], "/api/chat", {"model": "llama3"})
        self.assertTrue(up.arrived.wait(3))
        self.assertEqual(ta.live_state()[0], [])
        self.gate.set(); t.join(5)
        self.assertEqual(box["res"][0], 200)
        self.assertTrue(self._wait_clear())
        row = sqlite3.connect(ta.DB).execute("SELECT model, input_tokens, output_tokens FROM requests").fetchone()
        self.assertEqual(row, ("llama3", 4, 6))

    def test_stream_is_registered_the_old_way_and_chunks_count(self):
        ta.CLIENTS[0] = 1   # the live estimate only ticks while someone is watching the card
        parts = ['data: {"model":"streamy","choices":[{"delta":{"content":"a"}}]}\n\n'] * 8
        parts += ['data: {"model":"streamy","usage":{"prompt_tokens":3,"completion_tokens":4}}\n\n', 'data: [DONE]\n\n']
        up, px = self._pair(parts)
        t, box = self._post(px.server_address[1], "/v1/chat/completions", {"model": "streamy", "stream": True})
        self.assertTrue(up.arrived.wait(3))
        self.assertEqual(ta.live_state()[0], [])   # still hidden until the upstream starts answering
        self.gate.set()
        seen = None; deadline = time.time() + 2
        while time.time() < deadline:
            streams, _ = ta.live_state()
            if streams and streams[0]["out_est"] > 0:
                seen = streams[0]; break
            time.sleep(0.02)
        self.assertIsNotNone(seen)
        self.assertFalse(seen["wait"]); self.assertEqual(seen["model"], "streamy"); self.assertGreater(seen["out_est"], 0)
        t.join(5)
        self.assertEqual(box["res"][0], 200); self.assertIn(b"[DONE]", box["res"][1])
        self.assertTrue(self._wait_clear())

    def test_dead_upstream_does_not_leave_the_card_stuck(self):
        sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
        H = type("DeadProxy", (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": port, "SRC": "vllm"})
        px = ta.TS(("127.0.0.1", 0), H)
        threading.Thread(target=px.serve_forever, daemon=True).start(); self.servers.append(px)
        st, _ = req(px.server_address[1], "POST", "/v1/chat/completions", {"model": "gone", "stream": False})
        self.assertEqual(st, 502)
        self.assertEqual(ta.live_state()[0], [])

    def test_get_passthrough_is_not_a_live_request(self):
        up, px = self._pair('{"ok":true}')
        st, body = req(px.server_address[1], "GET", "/api/tags")
        self.assertEqual((st, body), (200, b'{"models":[]}'))
        self.assertEqual(ta.live_state()[0], [])


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def git(cwd, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="Test",
               GIT_COMMITTER_EMAIL="t@example.com", GIT_TERMINAL_PROMPT="0")
    p = subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError("%s: %s" % (" ".join(args), p.stderr or p.stdout))
    return p.stdout.strip()


def commit_ver(repo, ver, body, msg):
    with open(os.path.join(repo, "VERSION"), "w", encoding="utf-8") as f:
        f.write(ver + "\n")
    with open(os.path.join(repo, "token_annihilator.py"), "w", encoding="utf-8") as f:
        f.write(body)
    with open(os.path.join(repo, ".gitignore"), "w", encoding="utf-8") as f:
        f.write("stats.db*\n__pycache__/\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", msg)


def make_install(root):
    remote, inst = os.path.join(root, "remote"), os.path.join(root, "install")
    os.makedirs(remote)
    git(remote, "init", "-b", "main")
    commit_ver(remote, "1.0.0", "print('one')\n", "v1.0.0")
    git(remote, "tag", "v1.0.0")
    commit_ver(remote, "1.1.0", "print('two')\n", "v1.1.0")
    git(remote, "tag", "-a", "v1.1.0", "-m", "release 1.1.0")
    subprocess.run(["git", "clone", "--quiet", remote, inst], check=True, capture_output=True, text=True)
    git(inst, "checkout", "--quiet", "--detach", "v1.0.0")
    with open(os.path.join(inst, "stats.db"), "w", encoding="utf-8") as f:
        f.write("precious")
    return remote, inst


def write_hook(inst, marker):
    quoted = marker.replace("'", "'\\''")
    script = "#!/bin/sh\ntouch '%s'\nexit 1\n" % quoted
    hookdir = os.path.join(inst, ".git", "hooks")
    os.makedirs(hookdir, exist_ok=True)
    for name in ("pre-checkout", "post-checkout"):
        path = os.path.join(hookdir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        os.chmod(path, 0o755)


class ReleaseHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.server.agent = self.headers.get("User-Agent")
        if self.path != "/repos/SaltShaker87/token-annihilation-dashboard/releases/latest":
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        body = self.server.body
        self.send_response(self.server.code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class UpdateLogicTests(unittest.TestCase):
    def test_page_offers_one_update_and_does_not_poll(self):
        self.assertEqual(ta.PAGE.count("id=updBtn"), 1)
        self.assertIn(">Update</button>", ta.PAGE)
        chunk = ta.PAGE.split("function checkUpd", 1)[1]
        self.assertNotIn("setInterval", chunk)
        self.assertIn("checkUpd();", chunk)
        self.assertIn("confirm:true", chunk)
        self.assertIn("s.boot!==boot0", chunk.replace(" ", ""))
        self.assertIn("j.restart=='systemd'||j.restart=='reexec'", chunk.replace(" ", ""))

    def test_official_urls_and_restart_command_are_fixed(self):
        src = read_text(os.path.join(HERE, "token_annihilator.py"))
        self.assertIn('OFFICIAL_GIT = "https://github.com/SaltShaker87/token-annihilation-dashboard.git"', src)
        self.assertIn('RELEASES_URL = "https://api.github.com/repos/%s/releases/latest" % OFFICIAL_REPO', src)
        self.assertNotIn("x-access-token", src)
        self.assertNotIn('["systemctl", "--user", "restart"', src)   # do not restart a hardcoded unit name
        import inspect
        self.assertEqual(list(inspect.signature(ta.apply_update).parameters), [])

    def test_versions_and_tags(self):
        self.assertEqual(ta.ver_tuple("v1.2.3"), ta.ver_tuple("1.2.3"))
        self.assertLess(ta.ver_tuple("1.9.0"), ta.ver_tuple("1.10.0"))
        self.assertEqual(ta.ver_tuple("v1.2.3\n"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "v1.2.3-rc1", "main", "v1.2.3;reboot", "--version", ""):
            self.assertIsNone(ta.ver_tuple(bad), bad)
            self.assertFalse(ta.TAG_OK.match(bad), bad)
        self.assertTrue(ta.TAG_OK.match("v0.0.0"))
        self.assertFalse(ta.TAG_OK.match("1.2.3"))

    def test_origin_and_confirm(self):
        host = {"Origin": "http://127.0.0.1:11480", "Host": "127.0.0.1:11480"}
        self.assertTrue(ta.origin_ok(host))
        self.assertTrue(ta.origin_ok(dict(host, **{"Sec-Fetch-Site": "same-origin"})))
        self.assertFalse(ta.origin_ok({}))
        self.assertFalse(ta.origin_ok({"Host": "127.0.0.1:11480"}))
        self.assertFalse(ta.origin_ok({"Origin": "http://evil.example", "Host": "127.0.0.1:11480"}))
        self.assertFalse(ta.origin_ok({"Origin": "http://127.0.0.1:9", "Host": "127.0.0.1:11480"}))
        self.assertFalse(ta.origin_ok({"Origin": "http://127.0.0.1:11480.evil", "Host": "127.0.0.1:11480"}))
        self.assertFalse(ta.origin_ok(dict(host, **{"Sec-Fetch-Site": "cross-site"})))
        self.assertFalse(ta.origin_ok({"Origin": "http://127.0.0.1:11480\r\nX: y", "Host": "127.0.0.1:11480"}))
        seen = []
        old = ta.apply_update
        ta.apply_update = lambda: seen.append("go") or {"ok": True, "restart": "manual"}
        try:
            code, _ = ta.begin_update({"confirm": True, "tag": "main", "url": "https://evil.example/x.git", "ref": "refs/heads/main"}, host)
            self.assertEqual(code, 200)
            self.assertEqual(seen, ["go"])
            code, res = ta.begin_update({"confirm": True, "tag": "v9.9.9", "url": "https://evil.example/x.git"},
                                        {"Origin": "http://evil.example", "Host": "127.0.0.1:11480"})
            self.assertEqual(code, 403)
            self.assertFalse(res["ok"])
            code, _ = ta.begin_update({"confirm": "true", "tag": "v9.9.9"}, host)
            self.assertEqual(code, 400)
            self.assertEqual(seen, ["go"])
        finally:
            ta.apply_update = old

    def test_restart_plan_matches_only_this_process(self):
        show = "ActiveState=active\nMainPID=5\nRestart=always\n"
        self.assertIsNone(ta.exit_code_from_show(show, 5, ""))
        self.assertIsNone(ta.exit_code_from_show(show, 5, None))
        self.assertEqual(ta.exit_code_from_show(show, 5, "abc"), 0)   # Restart=always: a clean exit is enough
        self.assertEqual(ta.exit_code_from_show("ActiveState=active\nMainPID=5\nRestart=on-success\n", 5, "abc"), 0)
        self.assertEqual(ta.exit_code_from_show("ActiveState=active\nMainPID=5\nRestart=on-failure\n", 5, "abc"), 1)
        self.assertIsNone(ta.exit_code_from_show("ActiveState=active\nMainPID=5\nRestart=no\n", 5, "abc"))
        self.assertIsNone(ta.exit_code_from_show("ActiveState=inactive\nMainPID=5\nRestart=always\n", 5, "abc"))
        self.assertIsNone(ta.exit_code_from_show("ActiveState=active\nMainPID=9\nRestart=always\n", 5, "abc"))
        self.assertEqual(ta.unit_from_cgroup("0::/user.slice/user-1000.slice/user@1000.service/app.slice/spark-stats.service\n"), "spark-stats")
        self.assertEqual(ta.unit_from_cgroup("0::/user.slice/user-1000.slice/user@1000.service/app.slice/token-annihilator.service\n"), "token-annihilator")
        self.assertIsNone(ta.unit_from_cgroup("0::/user.slice/user-1000.slice/user@1000.service\n"))
        self.assertIsNone(ta.unit_from_cgroup("0::/app.slice/evil;reboot.service\n"))
        saved = os.environ.get("INVOCATION_ID")
        os.environ.pop("INVOCATION_ID", None)
        try:
            self.assertEqual(ta.restart_plan(), "reexec")   # started by hand: reload in place, do not look for a unit name
        finally:
            if saved is not None:
                os.environ["INVOCATION_ID"] = saved

    def test_schedule_restart_reloads_or_exits_and_does_not_shell_out(self):
        seen = {}
        def fake_exec(exe, argv):
            seen["exec"] = (exe, list(argv))
        def fake_exit(code):
            seen["exit"] = code
        old = (os.execv, os._exit, ta.RESTART_DELAY, ta.systemd_exit_code, ta.DASH_SERVER, ta.cloexec_all, ta.close_listeners, ta._RESTART.copy())
        os.execv, os._exit = fake_exec, fake_exit
        ta.RESTART_DELAY = 0
        ta.DASH_SERVER = None
        ta.cloexec_all = lambda: seen.setdefault("cloexec", True)
        ta.close_listeners = lambda: seen.setdefault("closed", True)
        ta._RESTART.update(go=False, code=None)
        try:
            ta.systemd_exit_code = lambda: None
            ta.schedule_restart().join(2)
            self.assertEqual(seen.get("exec"), (sys.executable, [sys.executable] + sys.argv))
            self.assertNotIn("exit", seen)
            self.assertTrue(seen.get("cloexec") and seen.get("closed"))
            seen.clear()
            ta._RESTART.update(go=False, code=None)
            ta.systemd_exit_code = lambda: 0
            ta.schedule_restart().join(2)
            self.assertEqual(seen.get("exit"), 0)
            self.assertNotIn("exec", seen)
            seen.clear()
            ta._RESTART.update(go=False, code=None)
            ta.systemd_exit_code = lambda: 1
            ta.schedule_restart().join(2)
            self.assertEqual(seen.get("exit"), 1)
            self.assertNotIn("exec", seen)
        finally:
            os.execv, os._exit, ta.RESTART_DELAY, ta.systemd_exit_code, ta.DASH_SERVER, ta.cloexec_all, ta.close_listeners, saved = old
            ta._RESTART.clear(); ta._RESTART.update(saved)

    def test_github_payload_cannot_choose_a_url(self):
        srv = ta.TS(("127.0.0.1", 0), ReleaseHandler)
        srv.code, srv.body, srv.agent = 200, b"", None
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        old = ta.RELEASES_URL
        try:
            port = srv.server_address[1]
            ta.RELEASES_URL = "http://127.0.0.1:%d/repos/SaltShaker87/token-annihilation-dashboard/releases/latest" % port
            srv.code, srv.body = 404, b'{"message":"Not Found","tarball_url":"https://evil.example/nope.tar.gz"}'
            self.assertIsNone(ta.fetch_latest())
            payload = {"tag_name": "v1.2.3", "tarball_url": "https://evil.example/evil.tar.gz",
                       "zipball_url": "https://evil.example/evil.zip", "target_commitish": "main",
                       "html_url": "https://evil.example/release"}
            srv.code, srv.body = 200, json.dumps(payload).encode()
            self.assertEqual(ta.fetch_latest(), {"tag": "v1.2.3", "version": "1.2.3"})
            self.assertEqual(srv.agent, "token-annihilation-dashboard")
            srv.body = json.dumps({"tag_name": "v1.2.3-rc1", "tarball_url": "https://evil.example/x.tar.gz"}).encode()
            with self.assertRaises(RuntimeError) as cm:
                ta.fetch_latest()
            self.assertNotIn("evil.example", str(cm.exception))
            srv.code = 403
            srv.body = b'{"message":"rate limit"}'
            with self.assertRaises(RuntimeError):
                ta.fetch_latest()
        finally:
            ta.RELEASES_URL = old
            srv.shutdown(); srv.server_close()


class UpdateRepoTests(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.real_head = subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], text=True)
        self.real_status = subprocess.check_output(["git", "-C", HERE, "status", "--porcelain"], text=True)
        self._git_env = {k: os.environ.get(k) for k in ("GIT_DIR", "GIT_WORK_TREE")}
        self.root = tempfile.mkdtemp(prefix="tad-upd-")
        self.addCleanup(self._cleanup)
        self._saved = {k: getattr(ta, k) for k in (
            "HOME", "OFFICIAL_GIT", "RELEASES_URL", "fetch_latest", "schedule_restart", "restart_plan", "apply_update", "git_cmd")}
        self.remote, self.inst = make_install(self.root)
        self.marker = os.path.join(self.root, "hook-touched")
        write_hook(self.inst, self.marker)
        self.restarts = []
        ta.HOME = self.inst
        ta.OFFICIAL_GIT = self.remote
        ta.fetch_latest = lambda: {"tag": "v1.1.0", "version": "1.1.0"}
        ta.schedule_restart = lambda: self.restarts.append(1)
        ta.restart_plan = lambda: "manual"

    def _cleanup(self):
        for k, v in self._saved.items():
            setattr(ta, k, v)
        try: os.chdir(self.cwd)
        except OSError: pass
        for k, v in self._git_env.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        subprocess.run(["rm", "-rf", self.root], check=False)
        now = subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], text=True)
        st = subprocess.check_output(["git", "-C", HERE, "status", "--porcelain"], text=True)
        self.assertEqual(now, self.real_head)
        self.assertEqual(st, self.real_status)

    def _ver(self):
        return read_text(os.path.join(self.inst, "VERSION")).strip()

    def _record(self):
        calls, real = [], ta.git_cmd
        def wrap(args, timeout=60):
            calls.append(list(args))
            return real(args, timeout)
        ta.git_cmd = wrap
        return calls

    def test_no_release_and_current_release_do_not_checkout(self):
        calls = self._record()
        ta.fetch_latest = lambda: None
        res = ta.apply_update()
        self.assertFalse(res["ok"]); self.assertEqual(res["state"], "no_release"); self.assertEqual(self._ver(), "1.0.0")
        ta.fetch_latest = lambda: {"tag": "v1.0.0", "version": "1.0.0"}
        res = ta.apply_update()
        self.assertTrue(res["ok"]); self.assertEqual(res["state"], "up_to_date"); self.assertIsNone(res["restart"])
        self.assertEqual(self._ver(), "1.0.0")
        self.assertFalse(any(c and c[0] in ("fetch", "checkout", "reset", "update-ref") for c in calls))
        self.assertFalse(os.path.exists(self.marker))

    def test_dirty_tree_is_left_alone(self):
        calls = self._record()
        path = os.path.join(self.inst, "token_annihilator.py")
        with open(path, "a", encoding="utf-8") as f:
            f.write("# local tweak\n")
        before = git(self.inst, "rev-parse", "HEAD")
        res = ta.apply_update()
        self.assertFalse(res["ok"]); self.assertEqual(res["state"], "dirty")
        self.assertIn("token_annihilator.py", res["message"])
        self.assertEqual(git(self.inst, "rev-parse", "HEAD"), before)
        self.assertIn("# local tweak", read_text(path))
        self.assertFalse(any(c and c[0] in ("fetch", "checkout", "reset", "update-ref") for c in calls))
        self.assertEqual(self.restarts, [])

    def test_untracked_files_do_not_block_update(self):
        for n in ("run.log", "my_helper.py"):
            with open(os.path.join(self.inst, n), "w", encoding="utf-8") as f:
                f.write("keep me\n")
        self.assertEqual(ta.local_modifications(), [])
        self.assertEqual(ta.update_status().get("dirty"), [])
        for n in ("run.log", "my_helper.py"):
            self.assertEqual(read_text(os.path.join(self.inst, n)), "keep me\n")

    def test_local_commits_are_not_overwritten(self):
        with open(os.path.join(self.inst, "LOCAL"), "w", encoding="utf-8") as f:
            f.write("mine\n")
        git(self.inst, "add", "LOCAL"); git(self.inst, "commit", "-m", "local only")
        head = git(self.inst, "rev-parse", "HEAD")
        calls = self._record()
        res = ta.apply_update()
        self.assertFalse(res["ok"]); self.assertEqual(res["state"], "blocked"); self.assertIn("commits", res["message"])
        self.assertEqual(git(self.inst, "rev-parse", "HEAD"), head)
        self.assertEqual(self._ver(), "1.0.0")
        self.assertTrue(os.path.exists(os.path.join(self.inst, "LOCAL")))
        self.assertFalse(any(c and c[0] in ("checkout", "reset") for c in calls))
        self.assertEqual(self.restarts, [])

    def test_bad_release_is_rolled_back(self):
        commit_ver(self.remote, "9.9.9", "print('nope')\n", "wrong version file")
        git(self.remote, "tag", "v1.2.0")
        commit_ver(self.remote, "1.3.0", "def (\n", "syntax error")
        git(self.remote, "tag", "v1.3.0")
        old = git(self.inst, "rev-parse", "HEAD")
        ta.fetch_latest = lambda: {"tag": "v1.2.0", "version": "1.2.0"}
        res = ta.apply_update()
        self.assertFalse(res["ok"]); self.assertIn("put back", res["message"])
        self.assertEqual(git(self.inst, "rev-parse", "HEAD"), old)
        self.assertEqual(self._ver(), "1.0.0")
        self.assertEqual(read_text(os.path.join(self.inst, "token_annihilator.py")), "print('one')\n")
        self.assertEqual(git(self.inst, "rev-parse", "refs/backup/token-annihilator-prev"), old)
        ta.fetch_latest = lambda: {"tag": "v1.3.0", "version": "1.3.0"}
        res = ta.apply_update()
        self.assertFalse(res["ok"]); self.assertIn("syntax error", res["message"]); self.assertIn("put back", res["message"])
        self.assertEqual(git(self.inst, "rev-parse", "HEAD"), old)
        self.assertEqual(read_text(os.path.join(self.inst, "token_annihilator.py")), "print('one')\n")
        self.assertEqual(read_text(os.path.join(self.inst, "stats.db")), "precious")
        self.assertEqual(self.restarts, [])

    def test_endpoint_installs_only_the_official_tag(self):
        calls = self._record()
        old = git(self.inst, "rev-parse", "HEAD")
        srv = ta.TS(("127.0.0.1", 0), ta.Dash)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_address[1]
        origin = "http://127.0.0.1:%d" % port
        try:
            st, raw = req(port, "GET", "/api/update")
            self.assertEqual(st, 200)
            info = json.loads(raw)
            self.assertEqual(info["state"], "update_available")
            self.assertEqual(info["current"], "1.0.0")
            self.assertEqual(info["latest"], "1.1.0")
            self.assertTrue(info["boot"])
            def post(body, headers):
                raw_body = json.dumps(body).encode()
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                c.request("POST", "/api/update", body=raw_body, headers=dict({"Content-Type": "application/json"}, **headers))
                r = c.getresponse(); data = r.read(); c.close()
                return r.status, json.loads(data)
            self.assertEqual(post({"confirm": True, "tag": "main", "url": "https://evil.example/x.git"}, {})[0], 403)
            self.assertEqual(post({"confirm": True, "url": "https://evil.example/x.git"}, {"Origin": "http://evil.example"})[0], 403)
            self.assertEqual(post({"confirm": True}, {"Origin": origin, "Sec-Fetch-Site": "cross-site"})[0], 403)
            self.assertEqual(post({"confirm": "true", "tag": "v9.9.9", "url": "https://evil.example/x.git"}, {"Origin": origin})[0], 400)
            self.assertEqual(self._ver(), "1.0.0")
            code, res = post({"confirm": True, "tag": "v9.9.9", "url": "https://evil.example/x.git", "ref": "main"},
                             {"Origin": origin, "Sec-Fetch-Site": "same-origin"})
            self.assertEqual(code, 200, res)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["restart"], "manual")
            self.assertEqual(res["version"], "1.1.0")
            self.assertIn("yourself", res["message"])
            self.assertEqual(self._ver(), "1.1.0")
            self.assertEqual(read_text(os.path.join(self.inst, "token_annihilator.py")), "print('two')\n")
            self.assertEqual(read_text(os.path.join(self.inst, "stats.db")), "precious")
            self.assertEqual(git(self.inst, "rev-parse", "HEAD"), git(self.inst, "rev-parse", "v1.1.0^{commit}"))
            self.assertEqual(git(self.inst, "rev-parse", "refs/backup/token-annihilator-prev"), old)
            self.assertFalse(os.path.exists(self.marker))
            self.assertEqual(self.restarts, [])
            self.assertIn(["fetch", "--quiet", self.remote, "+refs/tags/v1.1.0:refs/tags/v1.1.0"], calls)
            self.assertIn(["checkout", "--detach", "--quiet", "refs/tags/v1.1.0"], calls)
            self.assertFalse(any(c and c[0] == "reset" for c in calls))
            blob = " ".join(" ".join(c) for c in calls)
            self.assertNotIn("evil.example", blob)
            for bad in ("11434", "11435", "8080", "8081", "8000", "8001"):
                self.assertNotIn(bad, blob)
            self.assertEqual(os.getcwd(), self.cwd)
            again = json.loads(req(port, "GET", "/api/update")[1])
            self.assertEqual(again["state"], "up_to_date")
            self.assertEqual(again["current"], "1.1.0")
        finally:
            srv.shutdown(); srv.server_close()

    def test_git_dir_env_cannot_redirect_the_update(self):
        other = tempfile.mkdtemp(prefix="tad-other-")
        try:
            git(other, "init", "-b", "main")
            with open(os.path.join(other, "keep"), "w", encoding="utf-8") as f:
                f.write("safe\n")
            git(other, "add", "keep"); git(other, "commit", "-m", "keep")
            other_head = git(other, "rev-parse", "HEAD")
            os.environ["GIT_DIR"] = os.path.join(other, ".git")
            os.environ["GIT_WORK_TREE"] = other
            res = ta.apply_update()
            self.assertTrue(res["ok"], res)
            self.assertEqual(self._ver(), "1.1.0")
            env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE")}
            head = subprocess.run(["git", "-C", other, "rev-parse", "HEAD"], capture_output=True, text=True, env=env)
            self.assertEqual(head.stdout.strip(), other_head)
            self.assertFalse(os.path.exists(os.path.join(other, "token_annihilator.py")))
            self.assertEqual(read_text(os.path.join(other, "keep")), "safe\n")
        finally:
            os.environ.pop("GIT_DIR", None)
            os.environ.pop("GIT_WORK_TREE", None)
            subprocess.run(["rm", "-rf", other], check=False)


class LatestRelease(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = b'{"tag_name":"v9.0.1"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RestartEndToEndTests(unittest.TestCase):
    """A hand-started dashboard installs a newer tag and reloads itself. No systemd, no manual restart."""

    def test_reexec_comes_back_on_the_new_version_and_rebinds(self):
        root = tempfile.mkdtemp(prefix="tad-reexec-")
        remote, inst = os.path.join(root, "remote"), os.path.join(root, "install")
        rel = ta.TS(("127.0.0.1", 0), LatestRelease)
        threading.Thread(target=rel.serve_forever, daemon=True).start()
        proc = None
        try:
            src = read_text(os.path.join(HERE, "token_annihilator.py"))
            src = src.replace('OFFICIAL_GIT = "https://github.com/SaltShaker87/token-annihilation-dashboard.git"',
                              "OFFICIAL_GIT = %r" % remote)
            src = src.replace('RELEASES_URL = "https://api.github.com/repos/%s/releases/latest" % OFFICIAL_REPO',
                              "RELEASES_URL = %r" % ("http://127.0.0.1:%d/latest" % rel.server_address[1]))
            os.makedirs(remote)
            git(remote, "init", "-b", "main")
            def publish(ver, body):
                with open(os.path.join(remote, "VERSION"), "w", encoding="utf-8") as f:
                    f.write(ver + "\n")
                with open(os.path.join(remote, "token_annihilator.py"), "w", encoding="utf-8") as f:
                    f.write(body)
                with open(os.path.join(remote, "prices.json"), "w", encoding="utf-8") as f:
                    f.write(read_text(os.path.join(HERE, "prices.json")))
                with open(os.path.join(remote, ".gitignore"), "w", encoding="utf-8") as f:
                    f.write("stats.db*\n__pycache__/\n")
                git(remote, "add", "-A")
                git(remote, "commit", "-m", "v" + ver)
                git(remote, "tag", "-a", "v" + ver, "-m", "v" + ver)
            publish("9.0.0", src)
            publish("9.0.1", src)
            subprocess.run(["git", "clone", "--quiet", remote, inst], check=True, capture_output=True, text=True)
            git(inst, "checkout", "--quiet", "--detach", "v9.0.0")
            dash, proxy = 18780, 18735
            env = os.environ.copy()
            env.update(DASH_BIND="127.0.0.1", DASH_PORT=str(dash), PROXY_BIND="127.0.0.1", PROXY_PORT=str(proxy),
                       OLLAMA_PROXY="1", OPENAI_PROXIES="", LLAMA_LOG="", STATS_DB=os.path.join(inst, "stats.db"),
                       PYTHONDONTWRITEBYTECODE="1", AUTO_DETECT="0")
            env.pop("INVOCATION_ID", None)   # this is a hand start, so the process must reload itself
            proc = subprocess.Popen([sys.executable, os.path.join(inst, "token_annihilator.py")], cwd=inst, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            boot_log = []
            def drain():
                for line in proc.stdout:
                    boot_log.append(line)
            threading.Thread(target=drain, daemon=True).start()
            deadline = time.time() + 8
            up = None
            while time.time() < deadline:
                try:
                    up = json.loads(req(dash, "GET", "/api/update")[1]); break
                except Exception:
                    time.sleep(0.1)
            self.assertIsNotNone(up, "".join(boot_log[-20:]))
            self.assertEqual(up["current"], "9.0.0")
            old_boot, old_pid = up["boot"], up["boot"].split("-", 1)[0]
            self.assertEqual(req(proxy, "GET", "/api/version")[0], 502)   # proxy is listening; nothing is upstream yet
            try:
                from playwright.sync_api import sync_playwright
            except ImportError:
                sync_playwright = None
            if sync_playwright:
                with sync_playwright() as p:
                    browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-sandbox"])
                    page = browser.new_page()
                    page.goto("http://127.0.0.1:%d/" % dash, wait_until="domcontentloaded")
                    page.wait_for_function("() => (document.getElementById('updHint').textContent||'').includes('update available')", timeout=15000)
                    page.click("#updBtn")
                    page.wait_for_selector("#updGo", state="visible", timeout=10000)
                    page.click("#updGo")
                    page.wait_for_function("() => { const t=document.getElementById('updHint').textContent||''; return t.includes('up to date') && t.includes('9.0.1'); }", timeout=25000)
                    page.wait_for_function("() => (document.getElementById('conn').textContent||'').includes('connected')", timeout=15000)
                    os.makedirs("/opt/cursor/artifacts", exist_ok=True)
                    page.screenshot(path="/opt/cursor/artifacts/screenshot_update_reloaded.png")
                    browser.close()
            else:
                origin = "http://127.0.0.1:%d" % dash
                raw = json.dumps({"confirm": True}).encode()
                c = http.client.HTTPConnection("127.0.0.1", dash, timeout=30)
                c.request("POST", "/api/update", body=raw, headers={"Content-Type": "application/json", "Origin": origin,
                          "Host": "127.0.0.1:%d" % dash, "Sec-Fetch-Site": "same-origin"})
                r = c.getresponse(); res = json.loads(r.read()); c.close()
                self.assertEqual(r.status, 200, res)
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["restart"], "reexec", res)
            new = None
            deadline = time.time() + 15
            while time.time() < deadline:
                try:
                    got = json.loads(req(dash, "GET", "/api/update")[1])
                    if got.get("boot") and got["boot"] != old_boot and got.get("current") == "9.0.1":
                        new = got; break
                except Exception:
                    pass
                time.sleep(0.15)
            self.assertIsNotNone(new, "".join(boot_log[-30:]))
            self.assertEqual(new["boot"].split("-", 1)[0], old_pid)   # same process, reloaded in place
            self.assertEqual(new["state"], "up_to_date")
            self.assertEqual(req(proxy, "GET", "/api/version")[0], 502)   # proxy port was bound again by the reloaded process
            self.assertEqual(read_text(os.path.join(inst, "VERSION")).strip(), "9.0.1")
            # what the page does after the answer: wait until the boot id changes, then reload
            self.assertIn("j.restart=='systemd'||j.restart=='reexec'", ta.PAGE.replace(" ", ""))
            self.assertIn("location.reload()", ta.PAGE)
        finally:
            if proc:
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired: proc.kill()
                try: proc.stdout.close()
                except Exception: pass
            rel.shutdown(); rel.server_close()
            subprocess.run(["rm", "-rf", root], check=False)


class TensorFoldTests(unittest.TestCase):
    def test_probe_recognises_tensorfold_not_as_vllm(self):
        s = Server(("127.0.0.1", 19190), Handler); s.queue = {}; s.seen = []
        s.gets = {"/v1/models": '{"object":"list","data":[{"id":"qwen","owned_by":"tensorfold"}]}'}
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try: self.assertEqual(ta.probe("127.0.0.1", 19190), "tensorfold")
        finally: s.shutdown(); s.server_close()

    def test_vllm_proxy_relabels_to_whichever_backend_answers(self):
        saved = list(ta.RUNTIMES); H = type("Proxy_t", (ta.Proxy,), {"SRC": "vllm"}); real = ta.probe
        try:
            ta.RUNTIMES[:] = [{"src": "vllm", "listen": 1, "up": ("127.0.0.1", 1), "cls": H, "started": True}]
            ta.probe = lambda h, p: "tensorfold"; ta.check_runtimes(); self.assertEqual((ta.RUNTIMES[0]["src"], H.SRC), ("tensorfold", "tensorfold"))
            ta.probe = lambda h, p: "vllm"; ta.check_runtimes(); self.assertEqual((ta.RUNTIMES[0]["src"], H.SRC), ("vllm", "vllm"))
            ta.probe = lambda h, p: "llamacpp"; ta.check_runtimes(); self.assertEqual(H.SRC, "vllm")   # never relabelled to an unrelated engine
        finally: ta.probe = real; ta.RUNTIMES[:] = saved
        self.assertEqual(ta.SOURCE_LABELS["tensorfold"], "TensorFold")


class HeaderHandler(Handler):
    """Says SGLang in the Server header, and nothing useful in owned_by."""
    def version_string(self):
        return "sglang/0.5.0"


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class VllmSglangTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vllm-sglang-")
        self.saved = (ta.DB, tuple(ta.TOT), dict(ta.LIVE), list(ta.DONE), ta.LIVE_VER[0], ta._rid[0],
                      list(ta.RUNTIMES), ta.PROXY_BIND, ta.Proxy.SRC, ta.OPENAI_PROXIES, list(ta.ENGINES), ta.LLAMA_LOG, dict(os.environ))
        ta.DB = os.path.join(self.tmp, "s.db")
        ta.LIVE.clear(); ta.DONE.clear(); ta.RUNTIMES[:] = []; ta.init_db()
        self.servers = []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for s in self.servers:
            try: s.shutdown(); s.server_close()
            except Exception: pass
        for rt in list(ta.RUNTIMES):
            srv = rt.get("srv")
            if srv:
                try: srv.shutdown(); srv.server_close()
                except Exception: pass
        db, tot, live, done, ver, rid, rts, bind, src, proxies, engines, log, env = self.saved
        ta.DB = db; ta.TOT[:] = tot; ta.LIVE.clear(); ta.LIVE.update(live); ta.DONE[:] = done
        ta.LIVE_VER[0] = ver; ta._rid[0] = rid; ta.RUNTIMES[:] = rts; ta.PROXY_BIND = bind
        ta.Proxy.SRC = src; ta.OPENAI_PROXIES = proxies; ta.ENGINES[:] = engines; ta.LLAMA_LOG = log
        os.environ.clear(); os.environ.update(env)

    def _upstream(self, reply, models, handler=Handler):
        s = Server(("127.0.0.1", 0), handler)
        s.queue = {"/v1/completions": [reply], "/v1/chat/completions": [reply], "/api/chat": [reply]}
        s.seen = []; s.gets = {"/v1/models": models, "/api/version": '{"error":"nope"}'}
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.servers.append(s)
        return s

    def _proxy(self, src, up_port):
        H = type("Proxy_" + src, (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": up_port, "SRC": src})
        px = ta.TS(("127.0.0.1", 0), H)
        threading.Thread(target=px.serve_forever, daemon=True).start()
        self.servers.append(px)
        return px

    def _rows(self):
        return sqlite3.connect(ta.DB).execute(
            "SELECT source, model, endpoint, input_tokens, output_tokens FROM requests ORDER BY id").fetchall()

    def _count(self, src, path, payload, reply):
        up = self._upstream(reply, '{"object":"list","data":[{"id":"Inkling-2-Mini","owned_by":"%s"}]}' % src)
        px = self._proxy(src, up.server_address[1])
        before = len(self._rows())
        st, body = req(px.server_address[1], "POST", path, payload)
        self.assertEqual(st, 200)
        rows = self._rows(); deadline = time.time() + 3
        while time.time() < deadline and len(rows) < before + 1:
            rows = self._rows(); time.sleep(0.02)
        self.assertEqual(len(rows), before + 1, rows)
        return rows[-1], up.seen[-1][1], body

    def test_builtin_ports_and_custom_ports(self):
        ta.OPENAI_PROXIES = None
        ta.ENGINES[:] = ["ollama", "vllm", "sglang", "llamacpp"]
        ta.LLAMA_LOG = "/tmp/llama-kept-on-the-log.log"   # log tail counts llama.cpp, so no 8081 proxy
        for k in ta.LEGACY_ENV: os.environ.pop(k, None)
        self.assertEqual(ta.proxy_specs(), "vllm:8001=127.0.0.1:8000,sglang:30001=127.0.0.1:30000")
        self.assertTrue(ta.auto_proxies())   # nothing chosen by hand: wait until the server answers
        os.environ["VLLM_UPSTREAM_PORT"] = "8010"; os.environ["VLLM_PROXY_PORT"] = "8011"
        os.environ["SGLANG_UPSTREAM_HOST"] = "spark.local"; os.environ["SGLANG_UPSTREAM_PORT"] = "30000"; os.environ["SGLANG_PROXY_PORT"] = "30011"
        self.assertEqual(ta.proxy_specs(), "vllm:8011=127.0.0.1:8010,sglang:30011=spark.local:30000")
        self.assertFalse(ta.auto_proxies())   # a port was set by hand: open the counting ports now
        ta.ENGINES[:] = ["ollama", "vllm", "llamacpp"]   # an older ENGINES list does not grow an SGLang proxy
        ta.LLAMA_LOG = "/tmp/llama-kept-on-the-log.log"
        for k in ("VLLM_PROXY_PORT", "VLLM_UPSTREAM_PORT", "VLLM_UPSTREAM_HOST"): os.environ.pop(k, None)
        self.assertEqual(ta.proxy_specs(), "vllm:8001=127.0.0.1:8000")
        ta.LLAMA_LOG = ""
        self.assertIn("llamacpp:8081=127.0.0.1:8080", ta.proxy_specs())
        self.assertNotIn("sglang", ta.proxy_specs())
        # A fresh process with no port settings uses the same defaults.
        code = "import token_annihilator as ta; print(','.join(ta.ENGINES)); print(ta.proxy_specs())"
        env = {k: v for k, v in os.environ.items() if k not in ta.LEGACY_ENV and k != "OPENAI_PROXIES"}
        env["LLAMA_LOG"] = "/tmp/llama-kept-on-the-log.log"
        got = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(got.returncode, 0, got.stderr)
        self.assertEqual(got.stdout.splitlines(), ["ollama,vllm,sglang,llamacpp", "vllm:8001=127.0.0.1:8000,sglang:30001=127.0.0.1:30000"])

    def test_probe_recognises_sglang(self):
        sg = self._upstream('{"ok":true}', '{"object":"list","data":[{"id":"Inkling-2-Mini","owned_by":"sglang"}]}')
        self.assertEqual(ta.probe("127.0.0.1", sg.server_address[1]), "sglang")
        vl = self._upstream('{"ok":true}', '{"object":"list","data":[{"id":"qwen","owned_by":"vllm"}]}')
        self.assertEqual(ta.probe("127.0.0.1", vl.server_address[1]), "vllm")
        hdr = self._upstream('{"ok":true}', '{"object":"list","data":[{"id":"m","owned_by":"someone"}]}', HeaderHandler)
        self.assertEqual(ta.probe("127.0.0.1", hdr.server_address[1]), "sglang")

    def test_completions_and_chat_count_for_vllm_and_sglang(self):
        plain = '{"id":"cmpl","object":"text_completion","model":"Inkling-2-Mini","choices":[{"text":"hi"}],"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}}'
        row, sent, body = self._count("vllm", "/v1/completions", {"model": "Inkling-2-Mini", "prompt": "hello", "max_tokens": 8}, plain)
        self.assertEqual(row, ("vllm", "Inkling-2-Mini", "/v1/completions", 5, 6))
        self.assertNotIn(b"stream_options", sent)   # a normal request is forwarded unchanged
        bench = [
            'data: {"id":"cmpl","object":"text_completion","model":"Inkling-2-Mini","choices":[{"text":"a","index":0}],"usage":null}\n\n',
            'data: {"id":"cmpl","object":"text_completion","model":"Inkling-2-Mini","choices":[],"usage":{"prompt_tokens":12,"total_tokens":20,"completion_tokens":8}}\n\n',
            'data: [DONE]\n\n']
        asked = {"model": "Inkling-2-Mini", "prompt": "hello", "max_tokens": 8, "stream": True, "stream_options": {"include_usage": True}}
        row, sent, body = self._count("vllm", "/v1/completions", asked, bench)
        self.assertEqual(row, ("vllm", "Inkling-2-Mini", "/v1/completions", 12, 8))
        self.assertIn(b"[DONE]", body)
        self.assertEqual(json.loads(sent)["stream_options"], {"include_usage": True})   # bench serve's own ask is kept
        chat = [
            'data: {"model":"Inkling-2-Mini","choices":[{"delta":{"content":"yo"}}],"usage":null}\n\n',
            'data: {"model":"Inkling-2-Mini","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}\n\n',
            'data: [DONE]\n\n']
        row, sent, body = self._count("sglang", "/v1/chat/completions", {"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}], "stream": True}, chat)
        self.assertEqual(row, ("sglang", "Inkling-2-Mini", "/v1/chat/completions", 3, 4))
        self.assertEqual(json.loads(sent)["stream_options"], {"include_usage": True})   # added, because the client did not ask
        comp = [
            'data: {"model":"Inkling-2-Mini","choices":[{"text":"z"}],"usage":null}\n\n',
            'data: {"model":"Inkling-2-Mini","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":2,"total_tokens":11}}\n\n',
            'data: [DONE]\n\n']
        row, sent, _ = self._count("sglang", "/v1/completions", {"model": "Inkling-2-Mini", "prompt": "go", "stream": True}, comp)
        self.assertEqual(row, ("sglang", "Inkling-2-Mini", "/v1/completions", 9, 2))
        self.assertEqual(json.loads(sent)["stream_options"], {"include_usage": True})
        quiet = '{"model":"Inkling-2-Mini","choices":[{"message":{"content":"yo"}}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}'
        row, sent, _ = self._count("sglang", "/v1/chat/completions", {"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}]}, quiet)
        self.assertEqual(row, ("sglang", "Inkling-2-Mini", "/v1/chat/completions", 2, 1))
        self.assertNotIn(b"stream_options", sent)
        self.assertEqual(ta.SOURCE_LABELS["sglang"], "SGLang")
        self.assertEqual(ta.SOURCE_LABELS["vllm"], "vLLM")

    def test_sglang_proxy_waits_until_sglang_answers(self):
        other = self._upstream('{"ok":true}', '{"object":"list","data":[{"id":"qwen","owned_by":"vllm"}]}')
        sg = self._upstream('{"ok":true}', '{"object":"list","data":[{"id":"m","owned_by":"sglang"}]}')
        ta.PROXY_BIND = "127.0.0.1"
        listen = _free_port()
        H = type("Proxy_sglang", (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": other.server_address[1], "SRC": "sglang"})
        ta.start_proxy(H, "sglang", listen, ("127.0.0.1", other.server_address[1]), auto=True)
        ta.check_runtimes()
        self.assertFalse(ta.RUNTIMES[0]["started"])
        with self.assertRaises(OSError): req(listen, "GET", "/v1/models")
        ta.RUNTIMES[0]["up"] = ("127.0.0.1", sg.server_address[1]); H.UPP = sg.server_address[1]
        ta.check_runtimes()
        self.assertTrue(ta.RUNTIMES[0]["started"]); self.assertEqual(H.SRC, "sglang")

    def test_labels_follow_the_server_and_do_not_swap_unrelated_engines(self):
        sg = self._upstream('{"ok":true}', '{"object":"list","data":[{"id":"m","owned_by":"sglang"}]}')
        ta.RUNTIMES[:] = [{"src": "proxy", "listen": 1, "up": ("127.0.0.1", sg.server_address[1]), "cls": ta.Proxy, "started": True}]
        ta.check_runtimes(); self.assertEqual((ta.RUNTIMES[0]["src"], ta.Proxy.SRC), ("sglang", "sglang"))
        H = type("Proxy_sglang", (ta.Proxy,), {"SRC": "sglang"})
        ta.RUNTIMES[:] = [{"src": "sglang", "listen": 1, "up": ("127.0.0.1", 1), "cls": H, "started": True}]
        real = ta.probe
        try:
            ta.probe = lambda h, p: "vllm"; ta.check_runtimes(); self.assertEqual((ta.RUNTIMES[0]["src"], H.SRC), ("sglang", "sglang"))
        finally: ta.probe = real

    def test_busy_listen_port_skips_that_proxy_only(self):
        held = socket.socket(); held.bind(("127.0.0.1", 0)); held.listen(1); self.addCleanup(held.close)
        busy, free = held.getsockname()[1], _free_port()
        ta.PROXY_BIND = "127.0.0.1"
        err = io.StringIO()
        nim = type("Proxy_nim", (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": 9, "SRC": "nim"})
        sg = type("Proxy_sglang", (ta.Proxy,), {"UPH": "127.0.0.1", "UPP": 9, "SRC": "sglang"})
        with contextlib.redirect_stderr(err):
            ta.start_proxy(nim, "nim", busy, ("127.0.0.1", 9))
            ta.start_proxy(sg, "sglang", free, ("127.0.0.1", 9))
        text = err.getvalue()
        self.assertFalse(ta.RUNTIMES[0]["started"])
        self.assertEqual(ta.RUNTIMES[0]["error"], "port %d busy" % busy)
        self.assertIn("warning: NVIDIA NIM proxy skipped: port %d is already in use" % busy, text)
        self.assertIn("The dashboard and the other proxies keep running.", text)
        self.assertIn("Change its listen port in OPENAI_PROXIES.", text)
        self.assertTrue(ta.RUNTIMES[1]["started"]); self.assertIsNone(ta.RUNTIMES[1].get("error"))
        ta.check_runtimes()   # a skipped proxy stays skipped; the other one is left running
        self.assertEqual(ta.RUNTIMES[0]["error"], "port %d busy" % busy)
        self.assertTrue(ta.RUNTIMES[1]["started"])

    def _stop(self, proc):
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: proc.kill()
        try: proc.stdout.close()
        except Exception: pass

    def test_busy_port_does_not_stop_the_dashboard_or_the_other_counters(self):
        held = socket.socket(); held.bind(("127.0.0.1", 0)); held.listen(1); self.addCleanup(held.close)
        busy = held.getsockname()[1]
        dash, opx, up_ol, spx, up_sg = (_free_port() for _ in range(5))
        ol = Server(("127.0.0.1", up_ol), Handler)
        ol.queue = {"/api/chat": ['{"model":"llama3","done":true,"prompt_eval_count":4,"eval_count":6,"eval_duration":1000000000}']}
        ol.seen = []; ol.gets = {"/api/version": '{"version":"0.12.0"}'}
        threading.Thread(target=ol.serve_forever, daemon=True).start(); self.servers.append(ol)
        sg = Server(("127.0.0.1", up_sg), Handler)
        sg.queue = {"/v1/completions": ['{"model":"Inkling-2-Mini","usage":{"prompt_tokens":11,"completion_tokens":13,"total_tokens":24}}']}
        sg.seen = []; sg.gets = {"/v1/models": '{"object":"list","data":[{"id":"Inkling-2-Mini","owned_by":"sglang"}]}'}
        threading.Thread(target=sg.serve_forever, daemon=True).start(); self.servers.append(sg)
        db = os.path.join(self.tmp, "dash.db")
        env = dict(os.environ, STATS_DB=db, DASH_BIND="127.0.0.1", DASH_PORT=str(dash), PROXY_BIND="127.0.0.1", AUTO_DETECT="0",
                   PROXY_PORT=str(opx), UPSTREAM_HOST="127.0.0.1", UPSTREAM_PORT=str(up_ol),
                   OLLAMA_PROXY="1", LLAMA_LOG="",
                   OPENAI_PROXIES="vllm:%d=127.0.0.1:9,sglang:%d=127.0.0.1:%d" % (busy, spx, up_sg))
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "token_annihilator.py")], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self._stop, proc)
        boot = ""; deadline = time.time() + 8
        while time.time() < deadline and "Ollama proxy" not in boot:
            line = proc.stdout.readline()
            if not line: break
            boot += line
        self.assertIn("warning: vLLM proxy skipped: port %d is already in use" % busy, boot, boot)
        self.assertIn("The dashboard and the other proxies keep running.", boot)
        self.assertIn("Set VLLM_PROXY_PORT to a free port.", boot)
        self.assertIn("SGLang proxy 127.0.0.1:%d -> 127.0.0.1:%d" % (spx, up_sg), boot)
        self.assertIn("Ollama proxy 127.0.0.1:%d -> 127.0.0.1:%d" % (opx, up_ol), boot)
        up = False; deadline = time.time() + 8
        while time.time() < deadline and not up:
            try: up = req(dash, "GET", "/api/stats")[0] == 200
            except Exception: time.sleep(0.05)
        self.assertTrue(up, boot)
        self.assertIsNone(proc.poll(), boot)
        self.assertEqual(req(opx, "POST", "/api/chat", {"model": "llama3"})[0], 200)
        self.assertEqual(req(spx, "POST", "/v1/completions", {"model": "Inkling-2-Mini", "prompt": "hi"})[0], 200)
        st, page = req(dash, "GET", "/"); self.assertEqual(st, 200); text = page.decode()
        self.assertIn("port %d busy" % busy, text)
        self.assertIn("r.ok||r.error||r.used&&r.ok===false", text)
        rows = []; deadline = time.time() + 3
        while time.time() < deadline and len(rows) < 2:
            rows = sqlite3.connect(db).execute("SELECT source, model, input_tokens, output_tokens FROM requests ORDER BY id").fetchall(); time.sleep(0.05)
        self.assertEqual(rows, [("proxy", "llama3", 4, 6), ("sglang", "Inkling-2-Mini", 11, 13)])
        j = json.loads(req(dash, "GET", "/api/stats")[1])
        rts = {r["label"]: r for r in j["runtimes"]}
        self.assertEqual(rts["vLLM"]["error"], "port %d busy" % busy)
        self.assertTrue(rts["SGLang"]["ok"]); self.assertTrue(rts["Ollama"]["ok"])
        labels = {s["label"]: s["tok"] for s in j["sources"]}
        self.assertEqual(labels, {"Ollama": 10, "SGLang": 24})
        self.assertIsNone(proc.poll())


class MilestoneScheduleTests(unittest.TestCase):
    def test_default_schedule(self):
        usd = ta.ms_values(ta.MS_USD_FIXED, ta.MS_USD_TIERS, 25000)
        self.assertEqual(usd, list(range(100, 1001, 100)) + list(range(1500, 10001, 500)) + [20000])
        tok = ta.ms_values(ta.MS_TOK_FIXED, ta.MS_TOK_TIERS, 12_200_000_000)
        self.assertEqual(tok, [10**6, 10**7, 10**8, 5 * 10**8] + [i * 10**9 for i in range(1, 11)])
        self.assertTrue(all(v % 10**9 == 0 for v in tok if v >= 10**9))   # past 1 billion: whole billions only
        self.assertEqual(ta.ms_values([], [(None, 7)], 30), [7, 14, 21, 28])
        self.assertEqual(ta.ms_reached(0, 0), [])

    def test_env_overrides_and_bad_values(self):
        saved = dict(os.environ)
        try:
            os.environ["MS_USD_TIERS"] = "500:250,*:1000"
            self.assertEqual(ta._env_pairs("MS_USD_TIERS", "dflt"), [(500, 250), (None, 1000)])
            self.assertEqual(ta.ms_values([], [(500, 250), (None, 1000)], 3000), [250, 500, 1000, 2000, 3000])
            for bad in ("abc", "100:0", "*:5,100:10", "200:5,100:10", "100"):
                os.environ["MS_USD_TIERS"] = bad
                self.assertEqual(ta._env_pairs("MS_USD_TIERS", "dflt"), "dflt", bad)
            os.environ["MS_TOK_FIXED"] = "5, 10"; self.assertEqual(ta._env_ints("MS_TOK_FIXED", []), [5, 10])
            os.environ["MS_TOK_FIXED"] = "x"; self.assertEqual(ta._env_ints("MS_TOK_FIXED", [1]), [1])
        finally: os.environ.clear(); os.environ.update(saved)


class SettingsApiTests(unittest.TestCase):
    """The Settings window's API: validation, persistence in stats.db, live apply, and UI > env > default precedence."""
    PORT = 18195

    def start(self, **env):
        e = dict(os.environ, STATS_DB=self.db, DASH_BIND="127.0.0.1", DASH_PORT=str(self.PORT), PROXY_BIND="127.0.0.1", OLLAMA_PROXY="0", OPENAI_PROXIES="", LLAMA_LOG="", AUTO_DETECT="0")
        for k in [k for k in e if k.startswith("MS_")]: del e[k]
        e.update(env)
        self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "token_annihilator.py")], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.procs.append(self.proc)
        deadline = time.time() + 8
        while time.time() < deadline:
            try:
                if req(self.PORT, "GET", "/api/settings")[0] == 200: return
            except Exception: time.sleep(0.1)
        self.fail("dashboard did not start")

    def stop(self):
        self.proc.terminate()
        try: self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired: self.proc.kill()
        self.proc.stdout.close()

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="annihilator-settings-"); self.db = os.path.join(self.tmp, "stats.db"); self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None: self.stop_proc(p)

    def stop_proc(self, p):
        p.terminate()
        try: p.wait(timeout=3)
        except subprocess.TimeoutExpired: p.kill()
        p.stdout.close()

    def get(self): return json.loads(req(self.PORT, "GET", "/api/settings")[1])

    def post(self, payload, origin=True):
        c = http.client.HTTPConnection("127.0.0.1", self.PORT, timeout=5)
        h = {"Content-Type": "application/json"}
        if origin: h["Origin"] = "http://127.0.0.1:%d" % self.PORT
        c.request("POST", "/api/settings", body=json.dumps(payload), headers=h); r = c.getresponse(); d = json.loads(r.read()); c.close(); return r.status, d

    def test_defaults_and_get(self):
        self.start()
        j = self.get(); s = j["settings"]
        self.assertEqual(s["preview"], 6); self.assertEqual(s["usd_tiers"], [[1000, 100], [10000, 500], [None, 10000]])
        self.assertEqual(s["tok_fixed"], [10**6, 10**7, 10**8, 5 * 10**8]); self.assertEqual(set(j["sources"].values()), {"default"})
        self.assertEqual(json.loads(req(self.PORT, "GET", "/api/stats")[1])["ms_cfg"]["preview"], 6)
        self.stop()

    def test_save_applies_live_persists_and_resets(self):
        self.start()
        new = {"usd_tiers": [[1000, 250], [None, 5000]], "usd_fixed": [750, 750], "tok_tiers": [[None, 2 * 10**9]], "tok_fixed": [], "preview": 9}
        st, j = self.post({"settings": new}); self.assertEqual(st, 200, j)
        self.assertEqual(j["settings"]["usd_tiers"], [[1000, 250], [None, 5000]]); self.assertEqual(j["settings"]["usd_fixed"], [750]); self.assertEqual(set(j["sources"].values()), {"ui"})
        live = json.loads(req(self.PORT, "GET", "/api/stats")[1])["ms_cfg"]   # live, no restart
        self.assertEqual((live["preview"], live["tok"]["tiers"], live["usd"]["fixed"]), (9, [[None, 2 * 10**9]], [750]))
        self.stop(); self.start()   # persisted in stats.db
        self.assertEqual(self.get()["settings"]["preview"], 9)
        self.assertEqual(sqlite3.connect(self.db).execute("SELECT COUNT(*) FROM settings WHERE key='milestones'").fetchone()[0], 1)
        st, j = self.post({"reset": True}); self.assertEqual(st, 200); self.assertEqual(j["settings"]["preview"], 6); self.assertEqual(set(j["sources"].values()), {"default"})
        self.assertEqual(sqlite3.connect(self.db).execute("SELECT COUNT(*) FROM settings").fetchone()[0], 0)
        self.stop()

    def test_precedence_ui_then_env_then_default(self):
        self.start(MS_PREVIEW="3", MS_USD_TIERS="500:50,*:500")
        j = self.get(); self.assertEqual(j["settings"]["preview"], 3); self.assertEqual(j["settings"]["usd_tiers"], [[500, 50], [None, 500]])
        self.assertEqual((j["sources"]["preview"], j["sources"]["usd_tiers"], j["sources"]["tok_tiers"]), ("env", "env", "default"))
        st, j = self.post({"settings": {"preview": 12}}); self.assertEqual(st, 200)   # one setting saved: only that one moves to ui
        self.assertEqual((j["settings"]["preview"], j["sources"]["preview"], j["sources"]["usd_tiers"]), (12, "ui", "env"))
        self.stop(); self.start(MS_PREVIEW="3", MS_USD_TIERS="500:50,*:500")
        self.assertEqual(self.get()["settings"]["preview"], 12)   # saved beats env after a restart too
        st, j = self.post({"reset": True}); self.assertEqual(j["settings"]["preview"], 3)   # reset returns to env, not to the built-in default
        self.stop()

    def test_validation_and_origin_check(self):
        self.start()
        before = self.get()["settings"]
        bad = [{"preview": 0}, {"preview": 51}, {"preview": 2.5}, {"usd_tiers": [[100, 0]]}, {"usd_tiers": [[None, 5], [100, 5]]}, {"usd_tiers": [[100, 10], [50, 10]]},
               {"usd_tiers": [[10, 100]]}, {"tok_fixed": [-1]}, {"tok_fixed": ["x"]}, {"usd_tiers": "nope"}, {"nonsense": 1}, {"usd_tiers": [[1, 1]] * 13}]
        for b in bad:
            st, j = self.post({"settings": b}); self.assertEqual(st, 400, b); self.assertFalse(j["ok"]); self.assertTrue(j["errors"], b)
        self.assertEqual(self.post({"settings": {"preview": 4}}, origin=False)[0], 403)   # not from the dashboard page
        self.assertEqual(self.post({})[0], 400)
        self.assertEqual(self.get()["settings"], before)   # nothing half-applied
        self.stop()

    def test_changing_the_schedule_does_not_replay_old_milestones(self):
        self.start(); self.stop()   # create the schema
        c = sqlite3.connect(self.db); now = time.time()
        for i in range(10): c.execute("INSERT INTO requests(ts,model,endpoint,input_tokens,output_tokens,status,source) VALUES(?,?,?,?,?,?,?)", (now - 1000 + i, "m", "/v1/chat", 10**9, 0, 200, "vllm"))
        c.commit(); c.close()
        self.start()
        st, j = self.post({"settings": {"tok_tiers": [[None, 2_500_000_000]], "tok_fixed": []}}); self.assertEqual(st, 200)
        rows = {k: (r, a) for k, r, a in sqlite3.connect(self.db).execute("SELECT key,reached_ts,acked_ts FROM milestones WHERE kind='tok'")}
        for k in ("tok:2500000000", "tok:7500000000"):   # new on this schedule, already passed: recorded as seen, so no pop-up
            self.assertIn(k, rows); self.assertIsNotNone(rows[k][1])
        self.assertLess(rows["tok:2500000000"][0], now - 996)   # dated when the total really crossed it, not "now"
        self.assertEqual(self.post({"settings": {"tok_tiers": [[None, 1]]}})[0], 400)   # millions of milestones: refused, not hung
        sched = {m["key"]: m["sched"] for m in json.loads(req(self.PORT, "GET", "/api/stats")[1])["milestones"]}
        self.assertTrue(sched["tok:5000000000"]); self.assertFalse(sched["tok:3000000000"])
        self.stop()


class FailedRequestTests(unittest.TestCase):
    """Rejected requests (e.g. a probe with a short model alias that the backend answers with HTTP 400) must not become model rows."""
    def test_failed_probes_are_kept_but_not_counted_as_models(self):
        tmp = tempfile.mkdtemp(prefix="annihilator-failed-"); saved = (ta.DB, ta.TOT[0], ta.TOT[1])
        try:
            ta.DB = os.path.join(tmp, "s.db"); ta.TOT[0] = ta.TOT[1] = 0
            ta.init_db(); c = ta.db(); now = time.time()
            rows = [(now - 50, "big/Full-Model-Name", "/v1/chat/completions", 100, 50, 1.0, 0.5, 200, "vllm"),
                    (now - 40, "other/Full-Name", "/v1/chat/completions", 10, 5, 1.0, 0.5, 200, "bolt"),
                    (now - 30, "qwen", "/v1/chat/completions", None, None, 0.002, None, 400, "vllm"),
                    (now - 30, "bolt", "/v1/chat/completions", None, None, 0.01, None, 400, "bolt"),
                    (now - 30, "llm4d", "/v1/chat/completions", None, None, 0.02, None, 400, "llm4d")]
            c.executemany("INSERT INTO requests(ts,model,endpoint,input_tokens,output_tokens,duration_s,eval_s,status,source) VALUES(?,?,?,?,?,?,?,?,?)", rows); c.commit(); c.close()
            for j in (ta.api_stats(), ta.api_stats(time.time() - 86400)):
                self.assertEqual(sorted(m["model"] for m in j["leaderboard"]), ["big/Full-Model-Name", "other/Full-Name"])
                self.assertEqual(j["rng"]["nreq"], 2); self.assertEqual({s["src"] for s in j["sources"]}, {"vllm", "bolt"})
            self.assertEqual(sqlite3.connect(ta.DB).execute("SELECT COUNT(*) FROM requests").fetchone()[0], 5)   # nothing deleted
        finally: ta.DB, ta.TOT[0], ta.TOT[1] = saved


class PortDetectTests(unittest.TestCase):
    """Local servers are found with one read-only GET. Excluded ports are never contacted, and the server's own port is never taken."""

    def setUp(self):
        self.saved = (ta.DB, dict(ta.PORT_SAVED), list(ta.RUNTIMES), ta.PROXY_BIND, ta.OPENAI_PROXIES, list(ta.ENGINES),
                      ta.LLAMA_LOG, ta.probe_models, dict(ta._NEG), list(ta.LOG_ONLY), dict(os.environ), ta.DASH_PORT, ta.UP_PORT, ta.PROXY_PORT,
                      dict(ta.MS_SAVED), tuple(ta.TOT))
        ta.PORT_SAVED.clear(); ta.RUNTIMES[:] = []; ta.LOG_ONLY[:] = []; ta._NEG.clear()
        ta.PROXY_BIND = "127.0.0.1"
        self.servers = []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for s in self.servers:
            try: s.shutdown(); s.server_close()
            except Exception: pass
        for rt in list(ta.RUNTIMES):
            ta.stop_runtime(rt)
        db, saved, rts, bind, proxies, engines, log, probe, neg, notes, env, dash, up, px, ms, tot = self.saved
        ta.DB = db; ta.PORT_SAVED.clear(); ta.PORT_SAVED.update(saved); ta.RUNTIMES[:] = rts
        ta.PROXY_BIND = bind; ta.OPENAI_PROXIES = proxies; ta.ENGINES[:] = engines; ta.LLAMA_LOG = log
        ta.probe_models = probe; ta._NEG.clear(); ta._NEG.update(neg); ta.LOG_ONLY[:] = notes
        ta.DASH_PORT, ta.UP_PORT, ta.PROXY_PORT = dash, up, px
        ta.MS_SAVED.clear(); ta.MS_SAVED.update(ms); ta.TOT[0], ta.TOT[1] = tot; ta.ms_apply()
        os.environ.clear(); os.environ.update(env)

    def _models(self, owned):
        s = Server(("127.0.0.1", 0), Handler); s.queue = {}; s.seen = []
        s.gets = {"/v1/models": json.dumps({"object": "list", "data": [{"id": "m", "owned_by": owned}]})}
        threading.Thread(target=s.serve_forever, daemon=True).start(); self.servers.append(s)
        return s

    def test_listener_table_keeps_only_local_listen_ports(self):
        text = "\n".join([
            "  sl  local_address rem_address   st",
            "   0: 0100007F:2CAA 00000000:0000 0A 00000000:00000000 00:00000000 00000000 0 0 1 1 0 0 0 0",  # 127.0.0.1:11434 LISTEN
            "   1: 00000000:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000 0 0 1 1 0 0 0 0",  # 0.0.0.0:8000 LISTEN
            "   2: 08080808:0050 00000000:0000 0A 00000000:00000000 00:00000000 00000000 0 0 1 1 0 0 0 0",  # 8.8.8.8:80 LISTEN, not ours
            "   3: 0100007F:1F41 00000000:0000 01 00000000:00000000 00:00000000 00000000 0 0 1 1 0 0 0 0",  # 127.0.0.1:8001 established, not listen
        ]) + "\n"
        self.assertEqual(ta.listening_local_ports(text), {11434, 8000})

    def test_models_list_names_the_server_and_ignores_other_answers(self):
        sg = self._models("sglang"); self.assertEqual(ta.probe_models("127.0.0.1", sg.server_address[1]), "sglang")
        self.assertEqual(sg.seen, [])   # the check is a GET, never a prompt
        vl = self._models("vllm"); self.assertEqual(ta.probe_models("127.0.0.1", vl.server_address[1]), "vllm")
        tf = self._models("tensorfold"); self.assertEqual(ta.probe_models("127.0.0.1", tf.server_address[1]), "tensorfold")
        lc = self._models("llamacpp"); self.assertEqual(ta.probe_models("127.0.0.1", lc.server_address[1]), "llamacpp")
        other = self._models("someone"); self.assertEqual(ta.probe_models("127.0.0.1", other.server_address[1]), "openai")
        dead = _free_port(); self.assertIsNone(ta.probe_models("127.0.0.1", dead, timeout=0.2))

    def test_default_ignore_covers_ollama_and_the_dashboard(self):
        ta.PORT_SAVED.clear()
        os.environ.pop("PORT_IGNORE", None)
        self.assertTrue({11434, 11435, 11480, ta.DASH_PORT, ta.PROXY_PORT, ta.UP_PORT} <= ta.configured_ignore())
        os.environ["PORT_IGNORE"] = "3000, 8001"
        self.assertTrue({3000, 8001, 11434, ta.DASH_PORT} <= ta.configured_ignore())

    def test_excluded_ports_are_never_contacted(self):
        ta.PORT_SAVED.update({"auto": True, "ignore": [3000, 8001, 11434, 11480], "manual": [], "listen": {}})
        calls = []
        ta.probe_models = lambda h, p: calls.append(p) or None
        ta.scan_once(ports={3000, 8001, 11434, 11435, ta.DASH_PORT, 11480, 25111})
        self.assertEqual(calls, [25111])   # the only port that is allowed to be asked
        ta.PORT_SAVED["ignore"] = [9]   # the dashboard port was taken off the edited list
        calls.clear()
        ta.scan_once(ports={ta.DASH_PORT, 11434, 25112})
        self.assertNotIn(ta.DASH_PORT, calls)
        self.assertNotIn(11434, calls)   # Ollama's port stays out because it is this program's upstream
        self.assertIn(25112, calls)

    def test_a_found_server_gets_the_next_free_port_not_its_own(self):
        sg = self._models("sglang")
        up = sg.server_address[1]
        # The upstream listens on an ephemeral port, so up+1 can be another process's listener on this host: move the
        # fake upstream until both the port it listens on and the two above it are free, so the test is about ports.
        while True:
            try:
                for p in (up + 1, up + 2):
                    t = socket.socket(); t.bind(("127.0.0.1", p)); t.close()
                break
            except OSError:
                sg.shutdown(); sg.server_close(); sg = self._models("sglang"); up = sg.server_address[1]
        held = socket.socket(); held.bind(("127.0.0.1", up + 1)); held.listen(1); self.addCleanup(held.close)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ta.scan_once(ports={up})
        rt = ta._proxy_for("127.0.0.1", up)
        self.assertIsNotNone(rt); self.assertTrue(rt["started"]); self.assertEqual(rt["src"], "sglang")
        self.assertNotEqual(rt["listen"], up)
        self.assertEqual(rt["listen"], up + 2)
        self.assertIn("already in use", err.getvalue())
        self.assertIn("keeps running", err.getvalue())
        sg.queue["/v1/chat/completions"] = ['{"model":"Inkling-2-Mini","usage":{"prompt_tokens":4,"completion_tokens":6,"total_tokens":10}}']
        ta.DB = os.path.join(tempfile.mkdtemp(prefix="count-"), "s.db"); ta.init_db()
        st, _ = req(rt["listen"], "POST", "/v1/chat/completions", {"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st, 200)

    def test_ollama_and_a_logged_llama_server_are_not_proxied_again(self):
        ta.probe_models = lambda h, p: "ollama"
        ta.scan_once(ports={25221})
        self.assertFalse(any(rt.get("up") == ("127.0.0.1", 25221) for rt in ta.RUNTIMES))
        self.assertEqual(ta.LOG_ONLY[0]["how"], "ollama")
        ta.LLAMA_LOG = "/tmp/llama.log"
        ta.probe_models = lambda h, p: "llamacpp"
        ta.scan_once(ports={25222})
        self.assertFalse(any(rt.get("up") == ("127.0.0.1", 25222) for rt in ta.RUNTIMES))
        self.assertEqual(ta.LOG_ONLY[0]["how"], "log")

    def test_auto_detect_off_and_explicit_ports_still_work(self):
        calls = []
        ta.probe_models = lambda h, p: calls.append(p) or "vllm"
        os.environ["AUTO_DETECT"] = "0"
        self.assertEqual(ta.scan_once(ports={25333}), [])
        self.assertEqual(calls, [])
        ta.OPENAI_PROXIES = None
        ta.ENGINES[:] = ["ollama", "vllm", "sglang", "llamacpp"]
        ta.LLAMA_LOG = "/tmp/llama.log"
        for k in list(ta.LEGACY_ENV): os.environ.pop(k, None)
        os.environ.pop("AUTO_DETECT", None)
        self.assertTrue(ta.auto_detect_on()); self.assertEqual(ta.startup_specs(), "")
        os.environ["AUTO_DETECT"] = "0"
        self.assertEqual(ta.startup_specs(), "vllm:8001=127.0.0.1:8000,sglang:30001=127.0.0.1:30000")
        os.environ["AUTO_DETECT"] = "1"
        os.environ["VLLM_UPSTREAM_PORT"] = "8010"; os.environ["VLLM_PROXY_PORT"] = "8011"
        self.assertEqual(ta.explicit_proxy_specs(), "vllm:8011=127.0.0.1:8010")

    def test_port_settings_are_validated_and_saved(self):
        tmp = tempfile.mkdtemp(prefix="ports-"); old = ta.DB
        ta.DB = os.path.join(tmp, "s.db"); ta.init_db()
        bad, _ = ta.validate_ports({"auto": "yes", "ignore": [0], "manual": [{"name": "VLLM", "host": "http://nope", "port": 3000}], "listen": {"5": 5}})
        self.assertTrue(bad)
        st, j = ta.settings_save({"ports": {"auto": False, "ignore": [3000, 8001, 11434], "manual": [], "listen": {}}})
        self.assertEqual(st, 200, j)
        self.assertFalse(j["ports"]["auto"]); self.assertEqual(j["ports"]["ignore"], [3000, 8001, 11434])
        st, j = ta.settings_save({"ports": {"auto": True, "ignore": [3000], "manual": [{"name": "vllm", "host": "127.0.0.1", "port": 3000}], "listen": {}}})
        self.assertEqual(st, 400); self.assertIn("manual", j["errors"])
        st, j = ta.settings_save({"ports": {"auto": True, "ignore": [3000, 8001], "manual": [{"name": "sglang", "host": "127.0.0.1", "port": 31000, "listen": 31000}], "listen": {}}})
        self.assertEqual(st, 400)
        st, j = ta.settings_save({"settings": {"preview": 4}})   # milestones alone still save
        self.assertEqual(st, 200); self.assertEqual(j["settings"]["preview"], 4)
        self.assertEqual(j["ports"]["ignore"], [3000, 8001, 11434])   # the earlier port save is still there
        ta.DB = old

    def test_live_scan_counts_and_leaves_excluded_ports_alone(self):
        traps, hits, stop = [], [], threading.Event()
        for port in (3000, 8001, 11434):
            s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try: s.bind(("127.0.0.1", port))
            except OSError: s.close(); continue
            s.listen(8); s.settimeout(0.2); traps.append(s)
            def run(sock=s, p=port):
                while not stop.is_set():
                    try:
                        c, _ = sock.accept(); hits.append(p); c.close()
                    except socket.timeout: pass
                    except OSError: break
            threading.Thread(target=run, daemon=True).start()
        self.addCleanup(stop.set)
        for s in traps: self.addCleanup(s.close)
        sg = self._models("SGLang")
        up = sg.server_address[1]
        sg.queue["/v1/completions"] = ['{"model":"Inkling-2-Mini","usage":{"prompt_tokens":9,"completion_tokens":3,"total_tokens":12}}']
        dash = _free_port(); db = os.path.join(tempfile.mkdtemp(prefix="scan-"), "s.db")
        env = dict(os.environ, STATS_DB=db, DASH_BIND="127.0.0.1", DASH_PORT=str(dash), PROXY_BIND="127.0.0.1",
                   OLLAMA_PROXY="0", OPENAI_PROXIES="", LLAMA_LOG="", AUTO_DETECT="1", PORT_IGNORE="3000,8001")
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "token_annihilator.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        boot = []
        def drain():
            for line in proc.stdout: boot.append(line)
        threading.Thread(target=drain, daemon=True).start()
        def stop_proc():
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=3)
                except subprocess.TimeoutExpired: proc.kill()
            try: proc.stdout.close()
            except Exception: pass
        self.addCleanup(stop_proc)
        found = None; deadline = time.time() + 20
        while time.time() < deadline and not found:
            try:
                j = json.loads(req(dash, "GET", "/api/settings")[1])
                for row in j["ports"]["servers"]:
                    if row.get("src") == "sglang" and row.get("counting"): found = row; break
            except Exception: pass
            time.sleep(0.3)
        self.assertIsNotNone(found, "".join(boot))
        self.assertNotEqual(found["upstream_port"], int(found["counting"].rsplit(":", 1)[1].split("/")[0]))
        port = int(found["counting"].rsplit(":", 1)[1].split("/")[0])
        self.assertEqual(req(port, "POST", "/v1/completions", {"model": "Inkling-2-Mini", "prompt": "hi"})[0], 200)
        rows = []; deadline = time.time() + 3
        while time.time() < deadline and not rows:
            rows = sqlite3.connect(db).execute("SELECT source, model, input_tokens, output_tokens FROM requests").fetchall(); time.sleep(0.05)
        self.assertEqual(rows, [("sglang", "Inkling-2-Mini", 9, 3)])
        page = req(dash, "GET", "/")[1].decode()
        self.assertIn("Counted only at the counting address", page)
        self.assertIn("Ports to leave alone", page)
        self.assertIn("data-copy", page)
        self.assertEqual(hits, [])   # 3000, 8001 and Ollama's 11434 were never opened
        stop.set()


class UncountedBannerTests(unittest.TestCase):
    """The yellow counting-address banner is only for servers that are not yet counted."""

    def setUp(self):
        self.saved = (list(ta.RUNTIMES), list(ta.LOG_ONLY), list(ta.FOUND_NOTES))
        ta.RUNTIMES[:] = []; ta.LOG_ONLY[:] = []; ta.FOUND_NOTES[:] = []

    def tearDown(self):
        ta.RUNTIMES[:], ta.LOG_ONLY[:], ta.FOUND_NOTES[:] = self.saved

    def test_all_started_proxies_are_counted_even_if_upstream_is_down(self):
        ta.RUNTIMES[:] = [
            {"src": "vllm", "listen": 8889, "up": ("10.20.0.3", 8888), "started": True, "ok": True},
            {"src": "bolt", "listen": 8890, "up": ("192.168.68.213", 8000), "started": True, "ok": False},
            {"src": "llm4d", "listen": 8891, "up": ("192.168.68.213", 8001), "started": True, "ok": False},
            {"src": "nemotron", "listen": 8892, "up": ("10.20.0.2", 8888), "started": True, "ok": True},
        ]
        self.assertEqual(ta.uncounted_servers(), [])

    def test_busy_or_skipped_servers_are_listed(self):
        ta.RUNTIMES[:] = [{"src": "vllm", "listen": 8001, "up": ("127.0.0.1", 8000), "started": False, "error": "port 8001 busy"}]
        ta.remember_found_note("sglang", 30000, "Counting port 30001 is not free. Pick another one in Settings.")
        rows = ta.uncounted_servers()
        by_up = {r["up"]: r for r in rows}
        self.assertEqual(set(by_up), {"127.0.0.1:8000", "127.0.0.1:30000"})
        self.assertIn("busy", by_up["127.0.0.1:8000"]["reason"])
        self.assertIn("30001", by_up["127.0.0.1:30000"]["reason"])

    def test_ollama_proxy_and_llamacpp_log_are_not_uncounted(self):
        ta.LOG_ONLY[:] = [
            ta._note("ollama", 11434, "ollama", "Ollama keeps its own counting address on port 11435."),
            ta._note("llamacpp", 8080, "log", "Counted from the llama.cpp log."),
        ]
        self.assertEqual(ta.uncounted_servers(), [])

    def test_page_has_hidden_dismissible_banner(self):
        tmp = tempfile.mkdtemp(prefix="banner-"); old = ta.DB
        try:
            ta.DB = os.path.join(tmp, "s.db"); ta.db().close(); ta.init_db()
            html = ta.page()
        finally:
            ta.DB = old
        self.assertIn("Counted only at the counting address", html)
        self.assertIn("id=countWarn hidden", html)
        self.assertIn("id=countWarnX", html)
        self.assertIn('aria-label="Dismiss"', html)
        self.assertIn("tad.countwarn", html)
        self.assertIn("renderCountWarn", html)



class UsageAndMetricsTests(unittest.TestCase):
    """Anthropic messages, a Maya model list, and a server token counter. Direct traffic is counted once."""

    def test_anthropic_messages_and_openai_streams(self):
        plain = '{"id":"msg_1","type":"message","role":"assistant","model":"inkling-2-mini","usage":{"input_tokens":4,"output_tokens":2}}'
        self.assertEqual(parse(plain)[:3], ("inkling-2-mini", 4, 2))
        cached = '{"model":"inkling-2-mini","usage":{"input_tokens":8,"cache_read_input_tokens":3,"cache_creation_input_tokens":1,"output_tokens":5}}'
        self.assertEqual(parse(cached)[:3], ("inkling-2-mini", 12, 5))
        stream = ("event: message_start\n"
                  "data: {\"type\":\"message_start\",\"message\":{\"model\":\"inkling-2-mini\",\"usage\":{\"input_tokens\":11,\"output_tokens\":0}}}\n\n"
                  "event: content_block_delta\n"
                  "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n"
                  "event: message_delta\n"
                  "data: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":8,\"cache_read_input_tokens\":3,\"output_tokens\":5}}\n\n"
                  "event: message_stop\n"
                  "data: {\"type\":\"message_stop\"}\n")
        self.assertEqual(parse(stream)[:3], ("inkling-2-mini", 11, 5))
        no_usage = 'data: {"model":"m","choices":[{"text":"hi"}]}\n\ndata: [DONE]\n'
        self.assertEqual(parse(no_usage)[1:], (None, None, None))
        with_usage = 'data: {"model":"m","choices":[{"text":"hi"}],"usage":null}\n\ndata: {"model":"m","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}}\n\ndata: [DONE]\n'
        self.assertEqual(parse(with_usage)[:3], ("m", 2, 3))
        self.assertEqual(ta.add_usage_opt("/v1/messages", b'{"stream":true,"model":"m"}'), b'{"stream":true,"model":"m"}')
        asked = json.loads(ta.add_usage_opt("/v1/chat/completions", b'{"stream":true,"model":"m"}'))
        self.assertEqual(asked["stream_options"], {"include_usage": True})

    def test_maya_model_list_is_not_a_generic_server(self):
        body = json.dumps({"object": "list", "data": [{"id": "inkling-2-mini", "object": "model",
                          "status": {"value": "loaded"}, "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}}]}).encode()
        s = Server(("127.0.0.1", 0), Handler); s.queue = {}; s.seen = []
        s.gets = {"/v1/models": body.decode()}
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            self.assertEqual(ta.probe_models("127.0.0.1", s.server_address[1]), "maya")
            self.assertEqual(s.seen, [])
        finally:
            s.shutdown(); s.server_close()
        sg = Server(("127.0.0.1", 0), Handler); sg.queue = {}; sg.seen = []
        sg.gets = {"/v1/models": '{"object":"list","data":[{"id":"thinkingmachines/Inkling-2-Mini","owned_by":"sglang"}]}'}
        threading.Thread(target=sg.serve_forever, daemon=True).start()
        try: self.assertEqual(ta.probe_models("127.0.0.1", sg.server_address[1]), "sglang")
        finally: sg.shutdown(); sg.server_close()

    def test_counter_growth_skips_what_the_proxy_already_logged(self):
        tmp = tempfile.mkdtemp(prefix="prom-"); old, tot, ms = ta.DB, tuple(ta.TOT), dict(ta.MS_SAVED)
        ta.DB = os.path.join(tmp, "s.db"); ta.init_db()
        sample = "\n".join([
            "# HELP sglang:prompt_tokens_total Number of prefill tokens processed.",
            "# TYPE sglang:prompt_tokens_total counter",
            'sglang:prompt_tokens_total{model_name="thinkingmachines/Inkling-2-Mini",is_streaming="false"} 100',
            'sglang:prompt_tokens_total{model_name="thinkingmachines/Inkling-2-Mini",is_streaming="true"} 20',
            'sglang:generation_tokens_total{model_name="thinkingmachines/Inkling-2-Mini",is_streaming="false"} 40',
            'sglang:generation_tokens_total{model_name="thinkingmachines/Inkling-2-Mini",is_streaming="true"} 10',
        ])
        self.assertEqual(ta.parse_prom_counters(sample), {"thinkingmachines/Inkling-2-Mini": (120, 50)})
        self.assertIsNone(ta.parse_prom_counters('{"requests": []}'))
        tf = "\n".join(["# TYPE tensorfold:prompt_tokens_total counter",
                         "tensorfold:prompt_tokens_total 1000",
                         "# TYPE tensorfold:generation_tokens_total counter",
                         "tensorfold:generation_tokens_total 250"])
        self.assertEqual(ta.parse_prom_counters(tf), {"unknown": (1000, 250)})
        labeled = "tensorfold:prompt_tokens_total{model_name=\"deepseek\"} 10\ntensorfold:generation_tokens_total{model_name=\"deepseek\"} 4\n"
        self.assertEqual(ta.parse_prom_counters(labeled), {"deepseek": (10, 4)})
        host, port, kind = "127.0.0.1", 39991, "sglang"
        key = (host, port)
        for box in (ta.METRIC_BASE, ta.METRIC_CARRY, ta.PROXIED, ta.NO_METRICS): box.pop(key, None)
        self.assertEqual(ta.apply_metric_text(host, port, kind, sample), [])   # first read is the starting point
        grown = sample.replace("100", "130").replace("40", "55")   # +30 prompt, +15 generation, other series unchanged
        self.assertEqual(ta.apply_metric_text(host, port, kind, grown), [("thinkingmachines/Inkling-2-Mini", 30, 15)])
        ta.note_proxied(host, port, 5, 7)
        again = grown.replace("130", "135").replace("55", "62")   # +5 / +7, the request the proxy saw
        self.assertEqual(ta.apply_metric_text(host, port, kind, again), [])
        # the proxy logged tokens the counter has not published yet: they are not added, and not lost
        ta.note_proxied(host, port, 4, 1)
        self.assertEqual(ta.apply_metric_text(host, port, kind, again), [])
        later = again.replace("135", "139").replace("62", "63")
        self.assertEqual(ta.apply_metric_text(host, port, kind, later), [])
        ta.DB = old; ta.TOT[:] = tot
        ta.MS_SAVED.clear(); ta.MS_SAVED.update(ms); ta.ms_apply()

    def test_ignored_port_is_not_read_for_counters(self):
        calls = []
        real = ta._metrics_text
        ta._metrics_text = lambda h, p: calls.append(p) or None
        saved = (dict(ta.PORT_SAVED), list(ta.RUNTIMES))
        try:
            ta.PORT_SAVED.clear(); ta.PORT_SAVED.update({"auto": True, "ignore": [3000, 8001], "manual": [], "listen": {}})
            ta.RUNTIMES[:] = [{"src": "sglang", "listen": 30001, "up": ("127.0.0.1", 3000), "started": True, "how": "found"}]
            ta.metrics_pass()
            self.assertEqual(calls, [])
        finally:
            ta._metrics_text = real
            ta.PORT_SAVED.clear(); ta.PORT_SAVED.update(saved[0]); ta.RUNTIMES[:] = saved[1]

    def _gout_save(self):
        return (list(ta.RUNTIMES), dict(ta.PORT_SAVED), ta.LIVE_GOUT[0], dict(ta.GOUT_BASE),
                dict(ta.GOUT_FINISHED), list(ta.GOUT_METERED), dict(ta.GOUT_FAIL), ta.DB, tuple(ta.TOT))

    def _gout_restore(self, saved, real_metrics):
        ta._metrics_text = real_metrics
        rts, ports, gout, base, finished, metered, fail, db, tot = saved
        ta.RUNTIMES[:] = rts
        ta.PORT_SAVED.clear(); ta.PORT_SAVED.update(ports)
        ta.LIVE_GOUT[0] = gout
        ta.GOUT_BASE.clear(); ta.GOUT_BASE.update(base)
        ta.GOUT_FINISHED.clear(); ta.GOUT_FINISHED.update(finished)
        ta.GOUT_METERED[:] = metered
        ta.GOUT_FAIL.clear(); ta.GOUT_FAIL.update(fail)
        ta.DB = db; ta.TOT[:] = tot

    def test_live_gen_tick_sums_all_engines_and_does_not_write_the_db(self):
        # 90 tok on TensorFold + 6 on vLLM = 96 total, matching three in-flight at ~32 each.
        texts = {
            ("10.20.0.3", 8888): "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 100\n",
            ("10.20.0.2", 8888): "vllm:prompt_tokens_total 1\nvllm:generation_tokens_total 20\n",
        }
        real = ta._metrics_text
        saved = self._gout_save()
        tmp = tempfile.mkdtemp(prefix="gout-")
        ta.DB = os.path.join(tmp, "s.db"); ta.init_db()
        ta._metrics_text = lambda h, p: texts.get((h, int(p)))
        ta.PORT_SAVED.clear(); ta.PORT_SAVED.update({"auto": True, "ignore": [], "manual": [], "listen": {}})
        ta.RUNTIMES[:] = [
            {"src": "tensorfold", "listen": 8889, "up": ("10.20.0.3", 8888), "started": True, "how": "env"},
            {"src": "vllm", "listen": 8892, "up": ("10.20.0.2", 8888), "started": True, "how": "env"},
            {"src": "tensorfold", "listen": 8889, "up": ("10.20.0.3", 8888), "started": True, "how": "found"},  # same engine twice must not double-count
        ]
        ta.LIVE_GOUT[0] = 0; ta.GOUT_BASE.clear(); ta.GOUT_METERED[:] = []; ta.GOUT_FAIL.clear()
        try:
            self.assertEqual(ta.live_gen_tick(now=1), 0)   # first read is the starting point
            self.assertEqual(ta.LIVE_GOUT[0], 0)
            self.assertEqual(ta.GOUT_METERED, ["TensorFold", "vLLM"])
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 190\n"
            texts[("10.20.0.2", 8888)] = "vllm:prompt_tokens_total 1\nvllm:generation_tokens_total 26\n"
            self.assertEqual(ta.live_gen_tick(now=2), 96)
            self.assertEqual(ta.LIVE_GOUT[0], 96)
            self.assertEqual(ta.gout_state(), (96, ["TensorFold", "vLLM"]))
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 0\ntensorfold:generation_tokens_total 5\n"
            self.assertEqual(ta.live_gen_tick(now=3), 0)   # a counter reset is a new baseline, not a spike
            self.assertEqual(ta.LIVE_GOUT[0], 96)
            self.assertEqual(sqlite3.connect(ta.DB).execute("SELECT COUNT(*) FROM requests").fetchone()[0], 0)
            self.assertEqual(ta.METRIC_BASE.get(("10.20.0.3", 8888)), None)
        finally:
            self._gout_restore(saved, real)

    def test_generation_progress_adds_the_running_gauge(self):
        text = "\n".join([
            "tensorfold:prompt_tokens_total 10",
            "tensorfold:generation_tokens_total 100",
            "tensorfold:generation_tokens_running 50",
        ])
        self.assertEqual(ta.generation_total(text), 100)
        self.assertEqual(ta.generation_running(text), 50)
        self.assertEqual(ta.generation_progress(text), (100, 150))
        no_run = "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 100\n"
        self.assertEqual(ta.generation_running(no_run), 0)
        self.assertEqual(ta.generation_progress(no_run), (100, 100))

    def test_live_gen_tick_counts_in_flight_tokens_without_a_finish_spike(self):
        # total stays put while running grows; when the request finishes, total jumps
        # and running drops by the same amount, so progress should not spike.
        texts = {("10.20.0.3", 8888): "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 100\ntensorfold:generation_tokens_running 20\n"}
        real = ta._metrics_text
        saved = self._gout_save()
        tmp = tempfile.mkdtemp(prefix="gout-run-")
        ta.DB = os.path.join(tmp, "s.db"); ta.init_db()
        ta._metrics_text = lambda h, p: texts.get((h, int(p)))
        ta.PORT_SAVED.clear(); ta.PORT_SAVED.update({"auto": True, "ignore": [], "manual": [], "listen": {}})
        ta.RUNTIMES[:] = [{"src": "tensorfold", "listen": 8889, "up": ("10.20.0.3", 8888), "started": True, "how": "env"}]
        ta.LIVE_GOUT[0] = 0; ta.GOUT_BASE.clear(); ta.GOUT_FINISHED.clear(); ta.GOUT_METERED[:] = []; ta.GOUT_FAIL.clear()
        try:
            self.assertEqual(ta.live_gen_tick(now=1), 0)   # baseline at 100+20
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 100\ntensorfold:generation_tokens_running 110\n"
            self.assertEqual(ta.live_gen_tick(now=2), 90)  # in-flight tokens count immediately
            self.assertEqual(ta.LIVE_GOUT[0], 90)
            # request finishes: +90 on the finished counter, running drops by 90 → progress stays 210, no spike
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 190\ntensorfold:generation_tokens_running 20\n"
            self.assertEqual(ta.live_gen_tick(now=3), 0)
            self.assertEqual(ta.LIVE_GOUT[0], 90)
            # running drops a moment before total catches up: clamp, no negative, no later spike
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 190\ntensorfold:generation_tokens_running 5\n"
            self.assertEqual(ta.live_gen_tick(now=4), 0)
            self.assertEqual(ta.LIVE_GOUT[0], 90)
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 10\ntensorfold:generation_tokens_total 190\ntensorfold:generation_tokens_running 25\n"
            self.assertEqual(ta.live_gen_tick(now=5), 5)   # only the new tokens past the 210 baseline
            self.assertEqual(ta.LIVE_GOUT[0], 95)
            # finished counter reset is a new baseline, not a huge negative or rebound
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 0\ntensorfold:generation_tokens_total 5\ntensorfold:generation_tokens_running 0\n"
            self.assertEqual(ta.live_gen_tick(now=6), 0)
            self.assertEqual(ta.LIVE_GOUT[0], 95)
            texts[("10.20.0.3", 8888)] = "tensorfold:prompt_tokens_total 0\ntensorfold:generation_tokens_total 15\ntensorfold:generation_tokens_running 2\n"
            self.assertEqual(ta.live_gen_tick(now=7), 12)
            self.assertEqual(ta.LIVE_GOUT[0], 107)
            self.assertEqual(sqlite3.connect(ta.DB).execute("SELECT COUNT(*) FROM requests").fetchone()[0], 0)
        finally:
            self._gout_restore(saved, real)

    def test_ignored_port_is_not_read_for_live_gen(self):
        calls = []
        real = ta._metrics_text
        saved = self._gout_save()
        ta._metrics_text = lambda h, p: calls.append(p) or None
        try:
            ta.PORT_SAVED.clear(); ta.PORT_SAVED.update({"auto": True, "ignore": [3000], "manual": [], "listen": {}})
            ta.RUNTIMES[:] = [{"src": "sglang", "listen": 30001, "up": ("127.0.0.1", 3000), "started": True, "how": "found"}]
            ta.LIVE_GOUT[0] = 0; ta.GOUT_BASE.clear(); ta.GOUT_METERED[:] = []; ta.GOUT_FAIL.clear()
            self.assertEqual(ta.live_gen_tick(now=1), 0)
            self.assertEqual(calls, [])
        finally:
            self._gout_restore(saved, real)

    def test_proxy_counts_messages_and_metrics_count_the_rest_once(self):
        class M(Handler):
            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/metrics":
                    body = self.server.prom.encode()
                    self.send_response(200); self.send_header("Content-Type", "text/plain"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
                if path == "/v1/models":
                    body = b'{"object":"list","data":[{"id":"thinkingmachines/Inkling-2-Mini","owned_by":"sglang"}]}'
                    self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
                self._reply('{"error":"nope"}', 404)
        prom = ['sglang:prompt_tokens_total{model_name="thinkingmachines/Inkling-2-Mini"} 10',
                'sglang:generation_tokens_total{model_name="thinkingmachines/Inkling-2-Mini"} 4']
        up = Server(("127.0.0.1", 0), M); up.queue = {"/v1/messages": ['{"id":"msg_1","type":"message","model":"inkling-2-mini","usage":{"input_tokens":6,"output_tokens":2}}']}
        up.seen = []; up.prom = "\n".join(prom) + "\n"
        threading.Thread(target=up.serve_forever, daemon=True).start()
        tmp = tempfile.mkdtemp(prefix="metrics-"); saved = (ta.DB, tuple(ta.TOT), dict(ta.PORT_SAVED), list(ta.RUNTIMES), ta.PROXY_BIND, dict(ta.METRIC_BASE), dict(ta.PROXIED), dict(ta.METRIC_CARRY), dict(ta.MS_SAVED))
        try:
            ta.DB = os.path.join(tmp, "s.db"); ta.TOT[:] = (0, 0); ta.init_db()
            ta.PORT_SAVED.clear(); ta.RUNTIMES[:] = []; ta.PROXY_BIND = "127.0.0.1"
            ta.METRIC_BASE.clear(); ta.PROXIED.clear(); ta.METRIC_CARRY.clear()
            port = up.server_address[1]
            ta.scan_once(ports={port})
            rt = ta._proxy_for("127.0.0.1", port)
            self.assertIsNotNone(rt); self.assertEqual(rt["src"], "sglang"); self.assertNotEqual(rt["listen"], port)
            ta.metrics_pass()   # baseline 10/4, nothing logged
            prom[0] = prom[0].replace(" 10", " 25"); prom[1] = prom[1].replace(" 4", " 9")   # direct +15/+5
            up.prom = "\n".join(prom) + "\n"
            ta.metrics_pass()
            self.assertEqual(req(rt["listen"], "POST", "/v1/messages", {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})[0], 200)
            seen = []; deadline = time.time() + 3
            while time.time() < deadline and not seen:
                seen = sqlite3.connect(ta.DB).execute("SELECT 1 FROM requests WHERE endpoint='/v1/messages'").fetchall(); time.sleep(0.02)
            self.assertTrue(seen)
            prom[0] = prom[0].replace(" 25", " 31"); prom[1] = prom[1].replace(" 9", " 11")   # the proxied +6/+2
            up.prom = "\n".join(prom) + "\n"
            ta.metrics_pass()
            rows = sqlite3.connect(ta.DB).execute("SELECT source, model, endpoint, input_tokens, output_tokens FROM requests ORDER BY id").fetchall()
            self.assertEqual(rows, [
                ("sglang", "thinkingmachines/Inkling-2-Mini", "/metrics", 15, 5),
                ("sglang", "inkling-2-mini", "/v1/messages", 6, 2),
            ])
        finally:
            try: up.shutdown(); up.server_close()
            except Exception: pass
            for rt in list(ta.RUNTIMES): ta.stop_runtime(rt)
            ta.DB, tot, ports, rts, bind, base, prox, carry, ms = saved
            ta.DB = ta.DB; ta.TOT[:] = tot
            ta.PORT_SAVED.clear(); ta.PORT_SAVED.update(ports); ta.RUNTIMES[:] = rts; ta.PROXY_BIND = bind
            ta.METRIC_BASE.clear(); ta.METRIC_BASE.update(base); ta.PROXIED.clear(); ta.PROXIED.update(prox)
            ta.METRIC_CARRY.clear(); ta.METRIC_CARRY.update(carry)
            ta.MS_SAVED.clear(); ta.MS_SAVED.update(ms); ta.ms_apply()


class CountingAddressDisplayTests(unittest.TestCase):
    """Counting addresses with Copy buttons belong in Settings, not on the main page."""

    def test_page_keeps_copy_buttons_in_settings_only(self):
        old = ta.DB
        with tempfile.TemporaryDirectory() as tmp:
            try:
                ta.DB = os.path.join(tmp, "s.db")
                ta.db().close()
                ta.init_db()
                html = ta.page()
            finally:
                ta.DB = old
        self.assertNotIn("id=countList", html)
        self.assertNotIn("#countList", html)
        self.assertNotIn("function renderCount(", html)
        self.assertNotIn("$('countList')", html)
        self.assertNotRegex(html, r"renderCount\s*\(")
        self.assertIn("id=portServers", html)
        self.assertIn("function pServers()", html)
        self.assertIn("data-copy", html)
        self.assertIn(">Copy</button>", html)
        self.assertIn("Found servers", html)




class LeaderboardSpeedTests(unittest.TestCase):
    """Best tok/s is real generation speed, not a stream flushed in a few milliseconds."""

    def test_best_tok_s_ignores_tiny_eval_windows(self):
        old = ta.DB
        tot = tuple(ta.TOT)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                ta.DB = os.path.join(tmp, "s.db")
                ta.TOT[:] = [0, 0]
                ta.init_db()
                c = ta.db()
                now = time.time()
                c.executemany(
                    "INSERT INTO requests(ts,model,endpoint,input_tokens,output_tokens,duration_s,eval_s,status,source) VALUES(?,?,?,?,?,?,?,?,?)",
                    [
                        # Burst-flushed stream: 47 tokens in 2.5 ms would be ~18,800 tok/s if accepted.
                        (now - 50, "qwen3.8-flash-next", "/v1/chat/completions", 51387, 47, 35.3, 0.0025, 200, "vllm"),
                        # Real generation: 80 tokens in 0.40 s = 200 tok/s.
                        (now - 40, "qwen3.8-flash-next", "/v1/chat/completions", 1000, 80, 1.2, 0.40, 200, "vllm"),
                        # Just under the 0.25 s floor: 100 tokens in 0.249 s must not set the record.
                        (now - 35, "qwen3.8-flash-next", "/v1/chat/completions", 1000, 100, 1.0, 0.249, 200, "vllm"),
                        # DeepSeek burst: 129 tokens in 0.18 s would be ~699 tok/s if accepted.
                        (now - 30, "deepseek-ai/DeepSeek-V4.1-Flash-1017", "/v1/chat/completions", 17635, 129, 14.4, 0.18, 200, "vllm"),
                        # Real DeepSeek generation: 90 tokens in 1.0 s = 90 tok/s.
                        (now - 20, "deepseek-ai/DeepSeek-V4.1-Flash-1017", "/v1/chat/completions", 2000, 90, 2.0, 1.0, 200, "vllm"),
                        # A long single completion still owns Biggest out; /metrics must not invent a speed record (no eval_s).
                        (now - 10, "qwen3.8-flash-next", "/v1/chat/completions", 54921, 800, 20.0, 16.0, 200, "vllm"),
                        (now - 5, "qwen3.8-flash-next", "/metrics", 0, 200, None, None, 200, "vllm"),
                    ],
                )
                c.commit()
                c.close()
                stats = ta.api_stats()
                board = {m["model"]: m for m in stats["leaderboard"]}
                qwen = board["qwen3.8-flash-next"]
                deep = board["deepseek-ai/DeepSeek-V4.1-Flash-1017"]
                self.assertAlmostEqual(qwen["best"], 200.0, places=4)
                self.assertAlmostEqual(deep["best"], 90.0, places=4)
                self.assertEqual(qwen["maxout"], 800)
                self.assertEqual(deep["maxout"], 129)
                recs = {r["title"]: r for r in stats["records"]}
                self.assertEqual(recs["Speed Demon"]["value"], "200.0 tok/s")
                self.assertIn("qwen3.8-flash-next", recs["Speed Demon"]["detail"])
                # Boundary: 0.25 s exactly is eligible.
                c = ta.db()
                c.execute(
                    "INSERT INTO requests(ts,model,endpoint,input_tokens,output_tokens,duration_s,eval_s,status,source) VALUES(?,?,?,?,?,?,?,?,?)",
                    (now - 1, "qwen3.8-flash-next", "/v1/chat/completions", 100, 50, 1.0, 0.25, 200, "vllm"),
                )
                c.commit()
                c.close()
                qwen = {m["model"]: m for m in ta.api_stats()["leaderboard"]}["qwen3.8-flash-next"]
                self.assertAlmostEqual(qwen["best"], 200.0, places=4)  # 50 / 0.25 = 200, ties the earlier real row
            finally:
                ta.DB = old
                ta.TOT[:] = tot


class RealModelNameTests(unittest.TestCase):
    """A server can be served under another model's alias. The card names what is really running."""

    ALIAS = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

    def setUp(self):
        self._saved = (dict(ta.IDENTITY), ta.IDENTITY_URL)
        ta.IDENTITY["map"], ta.IDENTITY["t"] = {}, 0.0

    def tearDown(self):
        ta.IDENTITY.clear(); ta.IDENTITY.update(self._saved[0]); ta.IDENTITY_URL = self._saved[1]

    def fresh(self, mp):
        ta.IDENTITY["map"], ta.IDENTITY["t"] = mp, time.time()

    def test_real_model_overrides_alias_per_upstream(self):
        self.fresh({"10.20.0.3:8888": "Ergo 1.1T", "10.20.0.2:8888": None})
        self.assertEqual(ta.real_model(("10.20.0.3", 8888), self.ALIAS), "Ergo 1.1T")
        self.assertEqual(ta.real_model(("10.20.0.3", 8888), None), "Ergo 1.1T")   # request with no model field
        self.assertEqual(ta.real_model(("10.20.0.2", 8888), "nemotron-x"), "nemotron-x")   # nothing loaded: keep the request's name
        self.assertEqual(ta.real_model(("1.2.3.4", 1), "m"), "m")

    def test_switching_back_follows_the_map(self):
        self.fresh({"10.20.0.3:8888": "DeepSeek"})
        self.assertEqual(ta.real_model(("10.20.0.3", 8888), self.ALIAS), "DeepSeek")
        self.fresh({"10.20.0.3:8888": None, "10.20.0.2:8888": "Nemotron"})
        self.assertEqual(ta.real_model(("10.20.0.2", 8888), self.ALIAS), "Nemotron")

    def test_stale_or_missing_identity_falls_back_to_the_request_name(self):
        ta.IDENTITY["map"], ta.IDENTITY["t"] = {"10.20.0.3:8888": "Ergo 1.1T"}, time.time() - 3600
        self.assertEqual(ta.real_model(("10.20.0.3", 8888), self.ALIAS), self.ALIAS)
        self.assertEqual(ta.real_model(None, "m"), "m")

    def _db(self, tmp, rows=()):
        ta.DB = os.path.join(tmp, "s.db"); ta.TOT[:] = [0, 0]; ta.init_db()
        c = ta.db()
        c.executemany("INSERT INTO requests(ts,model,endpoint,input_tokens,output_tokens,duration_s,eval_s,status,source) VALUES(?,?,?,?,?,?,?,?,?)", rows)
        c.commit(); c.close()

    def test_models_now_never_blank(self):
        old, tot = ta.DB, tuple(ta.TOT)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self._db(tmp)
                c = ta.db()
                # No identity, no history: an explicit "none", which the page words as "No model loaded".
                self.assertEqual(ta.models_now(c), {"names": [], "src": "none"})
                # Identity says Ergo is running (and the other engine is idle).
                self.fresh({"10.20.0.3:8888": "Ergo 1.1T", "10.20.0.2:8888": None, "10.20.0.1:1": "Ergo 1.1T"})
                self.assertEqual(ta.models_now(c), {"names": ["Ergo 1.1T"], "src": "running"})
                # Identity reachable but nothing is loaded.
                self.fresh({"10.20.0.3:8888": None})
                self.assertEqual(ta.models_now(c), {"names": [], "src": "none"})
                c.close()
                # No identity source: the last model that answered a request.
                ta.IDENTITY["t"] = 0.0
                self._db(tmp, [(time.time() - 5, self.ALIAS, "/v1/chat/completions", 10, 20, 1.0, 0.5, 200, "vllm"),
                               (time.time() - 1, "bad", "/v1/chat/completions", None, None, 1.0, None, 500, "vllm")])
                c = ta.db()
                self.assertEqual(ta.models_now(c), {"names": [self.ALIAS], "src": "last"})
                c.close()
        finally:
            ta.DB = old; ta.TOT[:] = tot

    def test_stats_carry_models_now(self):
        old, tot = ta.DB, tuple(ta.TOT)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self._db(tmp)
                self.fresh({"10.20.0.3:8888": "Ergo 1.1T"})
                self.assertEqual(ta.api_stats()["models_now"]["names"], ["Ergo 1.1T"])
        finally:
            ta.DB = old; ta.TOT[:] = tot

    def test_live_state_names_the_real_model(self):
        self.fresh({"10.20.0.3:8888": "Ergo 1.1T"})
        with ta.LIVE_LOCK:
            ta.LIVE[987654] = {"model": self.ALIAS, "endpoint": "/v1/chat/completions", "out_est": 0, "t0": time.time(), "src": "vllm", "up": ("10.20.0.3", 8888)}
        try:
            streams, _ = ta.live_state()
            s = [x for x in streams if x["id"] == 987654][0]
            self.assertEqual(s["model"], self.ALIAS)   # what the client asked for is still reported
            self.assertEqual(s["name"], "Ergo 1.1T")   # what the page shows
        finally:
            with ta.LIVE_LOCK: ta.LIVE.pop(987654, None)

    def test_fetch_identity_parses_the_hub_payload_and_survives_errors(self):
        body = json.dumps({"ok": True, "engines": [{"id": "deepseek", "host": "10.20.0.3", "port": 8888, "model": "Ergo 1.1T"},
                                                    {"id": "nemotron", "host": "10.20.0.2", "port": 8888, "model": None}]}).encode()
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                if self.path != "/api/engines": self.send_response(404); self.end_headers(); return
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = "http://127.0.0.1:%d/api/engines" % srv.server_address[1]
            self.assertEqual(ta.fetch_identity(url), {"10.20.0.3:8888": "Ergo 1.1T", "10.20.0.2:8888": None})
            self.assertIsNone(ta.fetch_identity("http://127.0.0.1:%d/nope" % srv.server_address[1]))
        finally:
            srv.shutdown(); srv.server_close()
        self.assertIsNone(ta.fetch_identity("http://127.0.0.1:1/api/engines", timeout=0.3))
        self.assertIsNone(ta.fetch_identity(""))

    # --- builds that share one served alias -------------------------------------------------------------------
    NEW = "DeepSeek V4.1 Flash 1214 EXL3 v3 2.9bpw"

    def fresh_build(self, mp, bl):
        ta.IDENTITY["map"], ta.IDENTITY["build"], ta.IDENTITY["t"] = mp, bl, time.time()

    def test_alias_matches_build(self):
        m = ta.alias_matches_build
        self.assertTrue(m("qwen3.8-flash-next", "Qwen3.8 Flash Next NVFP4"))
        self.assertTrue(m("nemotron-3.5-super-vl", "Nemotron 3.5 Super NVFP4"))
        self.assertTrue(m(self.ALIAS, "DeepSeek V4.1 Flash 1017 EXL3 v2"))     # the old build keeps its alias row
        self.assertFalse(m(self.ALIAS, self.NEW))                              # the new build under the old alias
        self.assertFalse(m(None, self.NEW))
        self.assertFalse(m("qwen", None))

    def test_new_build_is_recorded_under_its_own_name_old_keeps_the_alias(self):
        up = ("10.20.0.3", 8888)
        self.fresh_build({"10.20.0.3:8888": "DeepSeek"}, {"10.20.0.3:8888": self.NEW})
        self.assertEqual(ta.recorded_model(up, self.ALIAS), self.NEW)
        self.assertEqual(ta.real_model(up, self.ALIAS), self.NEW)
        # The old build was loaded: its directory name carries 1017, so the alias row it always had is kept.
        self.fresh_build({"10.20.0.3:8888": "DeepSeek"}, {"10.20.0.3:8888": "DeepSeek V4.1 Flash 1017 EXL3 v2"})
        self.assertEqual(ta.recorded_model(up, self.ALIAS), self.ALIAS)
        self.assertEqual(ta.real_model(up, self.ALIAS), "DeepSeek")

    def test_build_never_changes_other_engines_or_unknown_builds(self):
        self.fresh_build({"10.20.0.3:8888": "DeepSeek", "10.20.0.2:8888": "Qwen"},
                         {"10.20.0.3:8888": self.NEW, "10.20.0.2:8888": "Qwen3.8 Flash Next NVFP4"})
        self.assertEqual(ta.recorded_model(("10.20.0.2", 8888), "qwen3.8-flash-next"), "qwen3.8-flash-next")
        self.assertEqual(ta.recorded_model(("9.9.9.9", 1), self.ALIAS), self.ALIAS)       # unlisted upstream
        self.fresh_build({"10.20.0.3:8888": "DeepSeek"}, {"10.20.0.3:8888": None})         # hub could not tell the build
        self.assertEqual(ta.recorded_model(("10.20.0.3", 8888), self.ALIAS), self.ALIAS)
        self.assertIsNone(ta.recorded_model(("10.20.0.3", 8888), None))                    # no model on the request: nothing to rename
        ta.IDENTITY["build"] = {"10.20.0.3:8888": self.NEW}; ta.IDENTITY["t"] = time.time() - 3600   # stale hub data
        self.assertEqual(ta.recorded_model(("10.20.0.3", 8888), self.ALIAS), self.ALIAS)
        del ta.IDENTITY["build"]                                                           # an older identity dict without builds
        ta.IDENTITY["t"] = time.time()
        self.assertEqual(ta.recorded_model(("10.20.0.3", 8888), self.ALIAS), self.ALIAS)

    def test_fetch_identity_fills_builds(self):
        body = json.dumps({"ok": True, "engines": [{"id": "deepseek", "host": "10.20.0.3", "port": 8888, "model": "DeepSeek", "build": self.NEW},
                                                    {"id": "nemotron", "host": "10.20.0.2", "port": 8888, "model": None},
                                                    {"id": "x", "host": "10.20.0.9", "port": 1, "model": "Qwen", "build": None}]}).encode()
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self): self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            bl = {}
            m = ta.fetch_identity("http://127.0.0.1:%d/api/engines" % srv.server_address[1], builds=bl)
            self.assertEqual(m, {"10.20.0.3:8888": "DeepSeek", "10.20.0.2:8888": None, "10.20.0.9:1": "Qwen"})
            self.assertEqual(bl, {"10.20.0.3:8888": self.NEW, "10.20.0.2:8888": None, "10.20.0.9:1": None})
        finally:
            srv.shutdown(); srv.server_close()

    def test_page_shows_a_name_when_idle(self):
        page = ta.PAGE
        self.assertIn("function idleModel()", page)
        self.assertIn("No model loaded", page)
        self.assertNotIn("<b id=nm>–</b>", page)
        self.assertIn("s.name||s.model", page)
        self.assertIn("f.name||f.model", page)
        # draw() sets the idle name unless a finished request is on show
        self.assertIn("if(!doneShown)$('nm').innerHTML=idleModel()", page)


class PriorityQueueTests(unittest.TestCase):
    """Admission queue: hold lane requests back so a live user request goes first. Fake upstream holds every request
    until the test releases it, so slots stay full and arrival order is easy to read."""

    def test_priority_queue_env_format(self):
        # host:port:slots:reserve, keyed by the upstream; bad entries skipped; reserve clamped
        q = ta._parse_priority_queue("10.20.0.3:8888:4:1,10.20.0.2:8894:8:1")
        self.assertEqual(q, {("10.20.0.3", 8888): (4, 1), ("10.20.0.2", 8894): (8, 1)})
        q = ta._parse_priority_queue("qwen:8893:8:99,bad,1.2.3.4:0:4:1,host:8888:4:x")
        self.assertEqual(q, {("qwen", 8893): (8, 7)})   # reserve clamped to slots-1; bad entries ignored
        self.assertEqual(ta._parse_priority_queue(""), {})

    class Up(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def do_GET(self):
            self.server.got.append(("GET", self.path, dict(self.headers)))
            body = b'{"object":"list","data":[]}'
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try: prompt = json.loads(raw or b"{}").get("prompt")
            except Exception: prompt = None
            self.server.got.append((prompt, self.path, dict(self.headers)))
            self.server.arrived.set()
            self.server.gate.wait(8)
            if self.server.fail: self.close_connection = True; return
            stream = False
            try: stream = json.loads(raw or b"{}").get("stream") is True
            except Exception: pass
            if stream:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
                for part in (['data: {"model":"m","choices":[{"delta":{"content":"a"}}]}\n\n'] * 2 +
                             ['data: {"model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}}\n\n', 'data: [DONE]\n\n']):
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part.encode())); self.wfile.flush(); time.sleep(0.02)
                self.wfile.write(b"0\r\n\r\n"); return
            body = json.dumps({"model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 7}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pqueue-")
        self.saved = (ta.DB, tuple(ta.TOT), dict(ta.LIVE), list(ta.DONE), ta.LIVE_VER[0], ta._rid[0], ta.CLIENTS[0],
                      dict(ta.PRIORITY_QUEUE), dict(ta.ADMISSION), ta.PRIORITY_MAX_WAIT, ta.PRIORITY_WAKE)
        ta.DB = os.path.join(self.tmp, "s.db")
        ta.LIVE.clear(); ta.DONE.clear(); ta.init_db()
        ta.PRIORITY_QUEUE.clear(); ta.ADMISSION.clear(); ta.PRIORITY_WAKE = 0.05
        self.servers, self.clients = [], []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for s in self.servers:
            if isinstance(s, threading.Thread): s.join(6); continue
            if hasattr(s, "gate"): s.gate.set()
            try: s.shutdown(); s.server_close()
            except Exception: pass
        for c in self.clients:
            try: c.close()
            except Exception: pass
        (db, tot, live, done, ver, rid, clients, pq, adm, mw, wake) = self.saved
        ta.DB = db; ta.TOT[:] = tot; ta.LIVE.clear(); ta.LIVE.update(live); ta.DONE[:] = done
        ta.LIVE_VER[0] = ver; ta._rid[0] = rid; ta.CLIENTS[0] = clients
        ta.PRIORITY_QUEUE.clear(); ta.PRIORITY_QUEUE.update(pq); ta.ADMISSION.clear(); ta.ADMISSION.update(adm)
        ta.PRIORITY_MAX_WAIT = mw; ta.PRIORITY_WAKE = wake

    def _upstream(self):
        """A fake upstream server that holds every POST until the test releases it."""
        up = Server(("127.0.0.1", 0), self.Up)
        up.gate, up.arrived, up.got, up.fail = threading.Event(), threading.Event(), [], False
        threading.Thread(target=up.serve_forever, daemon=True).start(); self.servers.append(up)
        return up

    def _configure(self, slots, reserve, host="127.0.0.1", port=8888):
        """Register an upstream in PRIORITY_QUEUE the way the env would, keyed by (host, port)."""
        ta.PRIORITY_QUEUE[(host, port)] = (slots, max(0, min(reserve, slots - 1)))

    def _proxy(self, up, src="vllm", up_addr=None):
        """A counting proxy pointing at `up`. `up_addr` overrides the upstream address it dials (e.g. a dead port)."""
        host, port = up_addr or ("127.0.0.1", up.server_address[1])
        H = type("PQueueProxy", (ta.Proxy,), {"UPH": host, "UPP": port, "SRC": src})
        px = ta.TS(("127.0.0.1", 0), H)
        threading.Thread(target=px.serve_forever, daemon=True).start(); self.servers.append(px)
        return px

    def _pair(self, slots=None, reserve=0, src="vllm", up=True):
        """Fake upstream + one proxy. slots=None means the queue is off for this upstream."""
        if up is True: up = self._upstream()
        if slots is not None: self._configure(slots, reserve, port=up.server_address[1])
        return up, self._proxy(up, src)

    def _post(self, port, payload, path="/v1/chat/completions", headers=None):
        box = {}
        def run():
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                h = {"Content-Type": "application/json"}; h.update(headers or {})
                c.request("POST", path, body=json.dumps(payload).encode(), headers=h)
                r = c.getresponse(); box["res"] = (r.status, r.read(), dict(r.getheaders())); c.close()
            except Exception as e:
                box["err"] = e
        t = threading.Thread(target=run, daemon=True); t.start(); self.servers.append(t)
        return box

    def _get(self, port, path):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", path); r = c.getresponse(); d = r.read(); c.close(); return r.status, d

    def _arrived(self, up, n, t=5):
        deadline = time.time() + t
        while time.time() < deadline and len(up.got) < n: time.sleep(0.02)
        self.assertGreaterEqual(len(up.got), n, up.got)

    def _waits(self, px, cls, n=1, t=3):
        """Wait until n requests of cls are queued (or fail if that never happens)."""
        deadline = time.time() + t
        while time.time() < deadline and self._q(px)["waiting"][cls] < n: time.sleep(0.02)
        self.assertGreaterEqual(self._q(px)["waiting"][cls], n)

    def _q(self, px):
        return json.loads(self._get(px.server_address[1], "/__queue")[1])

    def _poll(self, px, cond, t=2):
        """Poll /__queue until cond(q) holds: a slot is released just after the client's last byte, so reading the
        queue once right after a response can still catch the request as in flight."""
        deadline = time.time() + t
        q = self._q(px)
        while not cond(q) and time.time() < deadline: time.sleep(0.02); q = self._q(px)
        self.assertTrue(cond(q), q)
        return q

    def _idle(self, px, t=2):
        return self._poll(px, lambda q: not sum(q["inflight"].values()), t)

    def test_priority_jumps_the_queue(self):
        # The fake upstream holds EVERY request until one gate opens, and then finishes all of them, so what it sees
        # is exactly the set the proxy admitted. slots=1 makes every admission a real decision: while the single
        # slot is taken, nothing else can get in behind a lane request's back.
        up, px = self._pair(slots=1, reserve=0)
        port = px.server_address[1]
        self._post(port, {"prompt": "in0", "stream": False})
        self._arrived(up, 1)
        for i in range(3):
            self._post(port, {"prompt": "lane%d" % i, "stream": False}, headers={"X-Request-Priority": "batch"})
            self._waits(px, "low", i + 1)   # one at a time: the order they are queued in is the order they must leave in
        q = self._q(px); self.assertEqual(q["inflight"], {"high": 0, "normal": 1, "low": 0}); self.assertEqual(q["waiting"]["low"], 3)
        self.assertEqual(len(up.got), 1)
        self._post(port, {"prompt": "user", "stream": False}, headers={"X-Request-Priority": "live"})
        self._waits(px, "high", 1)   # the user is queued before the gate opens: nothing can take its slot first
        self.assertEqual(len(up.got), 1)   # no slot free yet, so the user waits too
        up.gate.set()
        self._arrived(up, 2)
        self.assertEqual(up.got[1][0], "user")   # the freed slot went to the user, before any lane request
        deadline = time.time() + 2
        while time.time() < deadline and not [g for g in up.got[2:] if g[0].startswith("lane")]: time.sleep(0.02)
        self.assertEqual([g[0] for g in up.got[2:]], ["lane0", "lane1", "lane2"])   # lanes stay FIFO, behind the user
        self.assertEqual([g[0] for g in up.got], ["in0", "user", "lane0", "lane1", "lane2"])
        deadline = time.time() + 3
        while time.time() < deadline and sum(self._q(px)["inflight"].values()): time.sleep(0.02)
        self.assertEqual(self._idle(px)["inflight"], {"high": 0, "normal": 0, "low": 0})

    def test_reservation_keeps_a_slot_for_live_users(self):
        up, px = self._pair(slots=3, reserve=1)
        for i in range(2):
            self._post(px.server_address[1], {"prompt": "n%d" % i, "stream": False})
            self._arrived(up, i + 1)
        self.assertEqual(len(up.got), 2); self.assertEqual(self._q(px)["inflight"]["normal"], 2)
        self._post(px.server_address[1], {"prompt": "n2", "stream": False})   # a slot is free, but not for normal
        deadline = time.time() + 2
        while time.time() < deadline and self._q(px)["waiting"]["normal"] < 1: time.sleep(0.02)
        self.assertEqual(self._q(px)["waiting"]["normal"], 1)
        self.assertEqual(len(up.got), 2)
        self._post(px.server_address[1], {"prompt": "user", "stream": False}, headers={"X-Request-Priority": "prod"})
        self._arrived(up, 3, t=2)   # admitted immediately, no release needed
        self.assertEqual(up.got[2][0], "user")
        self.assertEqual(self._q(px)["waiting"]["normal"], 1)   # the normal request still waits: only high may use the reserve
        up.gate.set()
        deadline = time.time() + 2
        while time.time() < deadline and "n2" not in [g[0] for g in up.got]: time.sleep(0.02)
        self.assertIn("n2", [g[0] for g in up.got])   # the held normal request got the freed slot

    def test_low_normal_ordering_header_prefix_and_stripping(self):
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False}, headers={"X-Request-Priority": "batch"})
        self._arrived(up, 1)
        port = px.server_address[1]
        # post one at a time and wait until each is queued, so FIFO within a class is what is measured
        self._post(port, {"prompt": "lowhdr", "stream": False}, headers={"X-Request-Priority": "BATCH"}); self._waits(px, "low", 1)   # case-insensitive
        self._post(port, {"prompt": "lowpath", "stream": False}, path="/_p/low/v1/chat/completions"); self._waits(px, "low", 2)
        self._post(port, {"prompt": "normhdr", "stream": False}, headers={"X-Request-Priority": "weird"}); self._waits(px, "normal", 1)   # unknown -> normal
        self._post(port, {"prompt": "normpath", "stream": False}, path="/_p/normal/v1/chat/completions"); self._waits(px, "normal", 2)
        self._post(port, {"prompt": "unknownclass", "stream": False}, path="/_p/bogus/v1/chat/completions"); self._waits(px, "normal", 3)   # unknown class -> normal, still stripped
        self.assertEqual(self._q(px)["waiting"], {"high": 0, "normal": 3, "low": 2})
        up.gate.set(); self._arrived(up, 6)
        # normal before low, FIFO inside normal (normhdr, normpath, unknownclass), low FIFO (lowhdr, lowpath)
        self.assertEqual([g[0] for g in up.got], ["hold", "normhdr", "normpath", "unknownclass", "lowhdr", "lowpath"])
        for _, path, hdrs in up.got[1:]:
            self.assertEqual(path, "/v1/chat/completions")   # prefix stripped before forwarding
            self.assertNotIn("x-request-priority", {k.lower() for k in hdrs})

    def test_get_with_prefix_passes_through_and_is_never_queued(self):
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False})
        self._arrived(up, 1)
        st, body = self._get(px.server_address[1], "/_p/high/v1/models")
        self.assertEqual(st, 200); self.assertIn(b'"data"', body)
        self.assertEqual(up.got[-1][:2], ("GET", "/v1/models"))
        q = self._q(px); self.assertEqual(q["waiting"], {"high": 0, "normal": 0, "low": 0})
        up.gate.set()

    def test_stream_and_nonstream_both_complete_through_the_queue(self):
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False})
        self._arrived(up, 1)
        self.assertEqual(len(up.got), 1); self.assertEqual(self._q(px)["inflight"]["normal"], 1)   # the slot is taken
        b1 = self._post(px.server_address[1], {"model": "plain", "prompt": "plain", "stream": False})
        b2 = self._post(px.server_address[1], {"model": "streamy", "prompt": "streamy", "stream": True}, headers={"X-Request-Priority": "high"})
        deadline = time.time() + 2
        while time.time() < deadline and sum(self._q(px)["waiting"].values()) < 2: time.sleep(0.02)
        self.assertEqual(self._q(px)["waiting"], {"high": 1, "normal": 1, "low": 0})   # both queued before the gate opens
        up.gate.set(); self._arrived(up, 3)
        self.assertEqual(up.got[1][0], "streamy")   # the high request went first
        deadline = time.time() + 5
        while time.time() < deadline and not all("res" in b or "err" in b for b in (b1, b2)): time.sleep(0.02)
        self.assertNotIn("err", b1); self.assertNotIn("err", b2)
        self.assertEqual(b1["res"][0], 200); self.assertEqual(b1["res"][1], b'{"model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 7}}')
        self.assertEqual(b2["res"][0], 200); self.assertIn(b"[DONE]", b2["res"][1])
        self.assertEqual(b2["res"][2].get("X-Priority-Class"), "high"); self.assertIn("X-Queue-Wait-Ms", b2["res"][2])
        self.assertEqual(b1["res"][2].get("X-Priority-Class"), "normal")
        self.assertGreaterEqual(int(b2["res"][2]["X-Queue-Wait-Ms"]), 0)   # a real, reported wait (queued before the gate opened)
        self.assertEqual(self._idle(px)["inflight"], {"high": 0, "normal": 0, "low": 0})

    def test_counters_still_update_and_dur_excludes_the_wait(self):
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False})
        self._arrived(up, 1)
        b = self._post(px.server_address[1], {"model": "queued", "prompt": "q", "stream": False})
        deadline = time.time() + 2
        while time.time() < deadline and self._q(px)["waiting"]["normal"] < 1: time.sleep(0.02)
        time.sleep(1.0)   # the request waits about a second before it is admitted
        up.gate.set(); self._arrived(up, 2)
        deadline = time.time() + 5
        while time.time() < deadline and "res" not in b and "err" not in b: time.sleep(0.02)
        self.assertEqual(b["res"][0], 200)
        self.assertGreaterEqual(int(b["res"][2]["X-Queue-Wait-Ms"]), 800)
        rows = []
        deadline = time.time() + 3
        while time.time() < deadline and len(rows) < 2:
            rows = sqlite3.connect(ta.DB).execute("SELECT model, input_tokens, output_tokens, source, duration_s FROM requests ORDER BY id").fetchall(); time.sleep(0.02)
        self.assertEqual([(r[1], r[2], r[3]) for r in rows], [(5, 7, "vllm"), (5, 7, "vllm")])   # both counted
        self.assertLess(rows[1][4], 0.5)   # the queue wait is not counted as request time
        deadline = time.time() + 3
        while time.time() < deadline and ta.live_state()[0]: time.sleep(0.02)
        self.assertEqual(ta.live_state()[0], [])

    def test_client_that_leaves_while_queued_never_takes_a_slot(self):
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False})
        self._arrived(up, 1)
        port = px.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        body = json.dumps({"prompt": "gone", "stream": False}).encode()
        c.putrequest("POST", "/v1/chat/completions"); c.putheader("Content-Type", "application/json"); c.putheader("Content-Length", str(len(body))); c.endheaders(); c.send(body)
        deadline = time.time() + 2
        while time.time() < deadline and self._q(px)["waiting"]["normal"] < 1: time.sleep(0.02)
        self.assertEqual(self._q(px)["waiting"]["normal"], 1)
        c.close()   # client disconnects while queued
        deadline = time.time() + 3
        while time.time() < deadline and self._q(px)["waiting"]["normal"]: time.sleep(0.02)
        q = self._q(px)
        self.assertEqual(q["waiting"]["normal"], 0); self.assertEqual(q["abandoned"], 1); self.assertEqual(q["inflight"]["normal"], 1)
        b = self._post(px.server_address[1], {"prompt": "next", "stream": False})
        up.gate.set(); self._arrived(up, 2)   # hold completes, freeing the slot for "next"
        deadline = time.time() + 5
        while time.time() < deadline and "res" not in b and "err" not in b: time.sleep(0.02)
        self.assertEqual(b["res"][0], 200)
        self.assertEqual([g[0] for g in up.got], ["hold", "next"])   # the abandoned request never reached upstream
        deadline = time.time() + 3
        while time.time() < deadline and sum(self._q(px)["inflight"].values()): time.sleep(0.02)
        self.assertEqual(self._idle(px)["inflight"], {"high": 0, "normal": 0, "low": 0})

    def test_slot_is_released_after_upstream_failure(self):
        sock = socket.socket(); sock.bind(("127.0.0.1", 0)); dead = sock.getsockname()[1]; sock.close()
        up, px = self._pair(slots=1, reserve=0, up=type("Dead", (), {"server_address": ("127.0.0.1", dead)})())
        st, _ = req(px.server_address[1], "POST", "/v1/chat/completions", {"model": "gone", "stream": False})
        self.assertEqual(st, 502)
        q = self._q(px); self.assertEqual(q["inflight"], {"high": 0, "normal": 0, "low": 0}); self.assertEqual(q["admitted"]["normal"], 1)
        st, _ = req(px.server_address[1], "POST", "/v1/chat/completions", {"model": "gone2", "stream": False})   # the slot is free again
        self.assertEqual(st, 502)
        self.assertEqual(self._q(px)["admitted"]["normal"], 2)

    def test_slot_is_released_after_client_abort_mid_stream(self):
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False})
        self._arrived(up, 1)
        port = px.server_address[1]
        s = socket.create_connection(("127.0.0.1", port), timeout=5); self.clients.append(s)
        body = json.dumps({"model": "abort", "stream": True}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        deadline = time.time() + 2
        while time.time() < deadline and self._q(px)["waiting"]["normal"] < 1: time.sleep(0.02)
        up.gate.set(); self._arrived(up, 2)
        deadline = time.time() + 3
        while time.time() < deadline and s.recv(4096) == b"": time.sleep(0.02)   # the stream starts
        s.close()   # abort while the upstream is still streaming
        deadline = time.time() + 5
        while time.time() < deadline and self._q(px)["inflight"]["normal"]: time.sleep(0.02)
        self.assertEqual(self._q(px)["inflight"], {"high": 0, "normal": 0, "low": 0})
        b = self._post(px.server_address[1], {"prompt": "after", "stream": False})
        deadline = time.time() + 5
        while time.time() < deadline and "res" not in b and "err" not in b: time.sleep(0.02)
        self.assertEqual(b["res"][0], 200)

    def test_max_wait_times_out_with_503(self):
        ta.PRIORITY_MAX_WAIT = 1.0
        up, px = self._pair(slots=1, reserve=0)
        self._post(px.server_address[1], {"prompt": "hold", "stream": False})
        self._arrived(up, 1)
        t, body = time.time(), json.dumps({"prompt": "impatient", "stream": False}).encode()
        c = http.client.HTTPConnection("127.0.0.1", px.server_address[1], timeout=10)
        c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse(); d = r.read(); c.close()
        self.assertEqual(r.status, 503); self.assertEqual(r.getheader("Retry-After"), "30"); self.assertIn(b"priority queue", d)
        self.assertLess(time.time() - t, 5)
        q = self._q(px); self.assertEqual(q["timed_out"], 1); self.assertEqual(q["waiting"]["normal"], 0)
        self.assertEqual([g[0] for g in up.got], ["hold"])
        up.gate.set()

    def test_disabled_proxy_adds_no_headers_and_no_delay(self):
        up, px = self._pair(slots=None)
        boxes = [self._post(px.server_address[1], {"prompt": "p%d" % i, "stream": False}) for i in range(6)]   # many at once
        self._arrived(up, 6, t=3)   # every one reaches the upstream even though the fake holds them
        up.gate.set()
        deadline = time.time() + 5
        while time.time() < deadline and not all("res" in b or "err" in b for b in boxes): time.sleep(0.02)
        for b in boxes:
            self.assertEqual(b["res"][0], 200); self.assertNotIn("X-Priority-Class", b["res"][2]); self.assertNotIn("X-Queue-Wait-Ms", b["res"][2])
        q = self._q(px); self.assertEqual(q["enabled"], False); self.assertEqual(q["admitted"], {"high": 0, "normal": 0, "low": 0})

    def test_unconfigured_upstream_is_not_queued(self):
        up = self._upstream()
        px = self._proxy(up, src="llamacpp")   # this upstream is not in PRIORITY_QUEUE
        boxes = [self._post(px.server_address[1], {"prompt": "p%d" % i, "stream": False}) for i in range(3)]
        self._arrived(up, 3, t=3)
        up.gate.set()
        deadline = time.time() + 5
        while time.time() < deadline and not all("res" in b or "err" in b for b in boxes): time.sleep(0.02)
        self.assertEqual(self._q(px)["enabled"], False)
        self.assertNotIn("X-Priority-Class", boxes[0]["res"][2])

    def test_queue_endpoint_reports_inflight_waiting_admitted(self):
        up, px = self._pair(slots=2, reserve=1)
        q0 = self._q(px)
        self.assertEqual(q0["enabled"], True); self.assertEqual(q0["upstream"], "127.0.0.1:%d" % up.server_address[1])
        self.assertIn(q0["upstream"], q0["all"]); self.assertEqual(q0["all"][q0["upstream"]]["slots"], 2)
        self._post(px.server_address[1], {"prompt": "a", "stream": False})
        self._arrived(up, 1)
        self._post(px.server_address[1], {"prompt": "b", "stream": False}, headers={"X-Request-Priority": "high"})
        self._arrived(up, 2)
        self.assertEqual(len(up.got), 2); self.assertEqual(self._q(px)["inflight"], {"high": 1, "normal": 1, "low": 0})
        self._post(px.server_address[1], {"prompt": "c", "stream": False})   # normal, reserve held for high: waits
        deadline = time.time() + 2
        while time.time() < deadline and self._q(px)["waiting"]["normal"] < 1: time.sleep(0.02)
        q = self._q(px)
        self.assertEqual((q["slots"], q["reserve"]), (2, 1))
        self.assertEqual(q["inflight"], {"high": 1, "normal": 1, "low": 0}); self.assertEqual(q["waiting"], {"high": 0, "normal": 1, "low": 0})
        self.assertEqual(q["admitted"], {"high": 1, "normal": 1, "low": 0})
        self.assertEqual(q["max_wait_s"], ta.PRIORITY_MAX_WAIT); self.assertEqual((q["timed_out"], q["abandoned"]), (0, 0))
        self.assertEqual(len(up.got), 2)   # /__queue never went upstream
        up.gate.set(); self._arrived(up, 3)
        deadline = time.time() + 3
        while time.time() < deadline and sum(self._q(px)["inflight"].values()): time.sleep(0.02)
        self.assertEqual(self._idle(px)["inflight"], {"high": 0, "normal": 0, "low": 0})


    def test_two_proxy_ports_sharing_one_upstream_share_the_queue(self):
        # Two counting ports (different SRC labels) -> the SAME fake upstream. One slot: a high request on port B must
        # overtake a lane request already queued through port A, and both ports count against the same slot cap.
        up = self._upstream()
        self._configure(1, 0, port=up.server_address[1])
        pa = self._proxy(up, src="vllm")        # e.g. :8889
        pb = self._proxy(up, src="deepseek")    # e.g. :8892, same upstream
        self.assertIs(ta.admission_for("127.0.0.1", up.server_address[1]), ta.admission_for("127.0.0.1", up.server_address[1]))
        self._post(pa.server_address[1], {"prompt": "hold", "stream": False})   # fills the one shared slot
        self._arrived(up, 1)
        lane = self._post(pa.server_address[1], {"prompt": "laneA", "stream": False}, headers={"X-Request-Priority": "lane"})
        self._waits(pa, "low", 1)
        self.assertEqual(self._q(pa)["waiting"]["low"], 1)
        self.assertEqual(self._q(pb)["waiting"]["low"], 1)   # the same queue, seen from the other port
        self.assertEqual(self._q(pa)["upstream"], self._q(pb)["upstream"])
        high = self._post(pb.server_address[1], {"prompt": "userB", "stream": False}, headers={"X-Request-Priority": "live"})
        self._waits(pb, "high", 1)
        self.assertEqual(len(up.got), 1)   # both wait: the slot is full
        up.gate.set(); self._arrived(up, 3)
        self.assertEqual([g[0] for g in up.got], ["hold", "userB", "laneA"])   # B's high jumped A's lane
        deadline = time.time() + 5
        while time.time() < deadline and not all("res" in b or "err" in b for b in (lane, high)): time.sleep(0.02)
        self.assertEqual(lane["res"][0], 200); self.assertEqual(high["res"][0], 200)
        self.assertEqual(high["res"][2].get("X-Priority-Class"), "high"); self.assertEqual(lane["res"][2].get("X-Priority-Class"), "low")
        q = self._idle(pa)
        self.assertEqual(q["inflight"], {"high": 0, "normal": 0, "low": 0})
        self.assertEqual(q["admitted"], {"high": 1, "normal": 1, "low": 1})   # one shared tally for both ports

    def test_port_default_class(self):
        self.assertEqual(ta._parse_port_classes("8892:high, 8889:batch,bad,70000:high,8893:x"), {8892: "high", 8889: "low"})
        up, px = self._pair(slots=1, reserve=0)
        port = px.server_address[1]
        saved = dict(ta.PRIORITY_PORT_CLASS)
        self.addCleanup(lambda: (ta.PRIORITY_PORT_CLASS.clear(), ta.PRIORITY_PORT_CLASS.update(saved)))
        ta.PRIORITY_PORT_CLASS.clear(); ta.PRIORITY_PORT_CLASS[port] = "high"
        a = self._post(port, {"prompt": "hold", "stream": False}, headers={"X-Request-Priority": "batch"})   # header beats the port default
        self._arrived(up, 1)
        b = self._post(port, {"prompt": "dflt", "stream": False}); self._waits(px, "high", 1)   # no header: the port default is high
        self.assertEqual(self._q(px)["waiting"]["normal"], 0)
        up.gate.set()
        for x in (a, b):
            for _ in range(250):
                if "res" in x: break
                time.sleep(0.02)
        self.assertEqual(a["res"][2].get("X-Priority-Class"), "low"); self.assertEqual(b["res"][2].get("X-Priority-Class"), "high")
        ta.PRIORITY_PORT_CLASS.clear()
        c = self._post(port, {"prompt": "none", "stream": False})
        for _ in range(250):
            if "res" in c: break
            time.sleep(0.02)
        self.assertEqual(c["res"][2].get("X-Priority-Class"), "normal")


class BuildLeaderboardEndToEnd(unittest.TestCase):
    """A request answered by a new build behind an old alias lands on the leaderboard under the build's name."""

    ALIAS = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    NEW = "DeepSeek V4.1 Flash 1214 EXL3 v3 2.9bpw"
    UP, PX, DASH, HUB = 19230, 18236, 18280, 18281

    def test_leaderboard_has_a_row_per_build(self):
        tmp = tempfile.mkdtemp(prefix="annihilator-build-")
        s = Server(("127.0.0.1", self.UP), Handler); s.seen = []
        s.gets = {"/v1/models": '{"object":"list","data":[{"id":"%s","owned_by":"vllm"}]}' % self.ALIAS}
        one = '{"model":"%s","usage":{"prompt_tokens":5,"completion_tokens":7}}' % self.ALIAS
        s.queue = {"/v1/chat/completions": [one, one]}
        threading.Thread(target=s.serve_forever, daemon=True).start()
        engines = {"build": self.NEW}
        class Hub(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                b = json.dumps({"ok": True, "engines": [{"id": "ds", "host": "127.0.0.1", "port": BuildLeaderboardEndToEnd.UP, "model": "DeepSeek", "build": engines["build"]}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        hub = http.server.ThreadingHTTPServer(("127.0.0.1", self.HUB), Hub)
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        env = dict(os.environ, STATS_DB=os.path.join(tmp, "stats.db"), DASH_BIND="127.0.0.1", DASH_PORT=str(self.DASH), PROXY_BIND="127.0.0.1",
                   PROXY_PORT=str(self.PX + 1), UPSTREAM_HOST="127.0.0.1", UPSTREAM_PORT="1", LLAMA_LOG="",
                   OPENAI_PROXIES="vllm:%d=127.0.0.1:%d" % (self.PX, self.UP), AUTO_DETECT="0",
                   MODEL_IDENTITY_URL="http://127.0.0.1:%d/api/engines" % self.HUB)
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "token_annihilator.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            boot = ""; deadline = time.time() + 8
            while time.time() < deadline and "vLLM proxy" not in boot: boot += proc.stdout.readline()
            time.sleep(1.0)   # the first hub poll
            self.assertEqual(req(self.PX, "POST", "/v1/chat/completions", {"model": self.ALIAS})[0], 200)
            lb = {}
            for _ in range(40):
                lb = {m["model"]: m for m in json.loads(req(self.DASH, "GET", "/api/stats")[1])["leaderboard"]}
                if lb: break
                time.sleep(0.1)
            self.assertIn(self.NEW, lb)
            self.assertNotIn(self.ALIAS, lb)
            self.assertEqual(lb[self.NEW]["tout"], 7)
        finally:
            proc.terminate()
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: proc.kill()
            proc.stdout.close(); hub.shutdown(); hub.server_close(); s.shutdown(); s.server_close()


if __name__ == "__main__":
    unittest.main()
