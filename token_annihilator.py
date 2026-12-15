#!/usr/bin/env python3
"""Token Annihilation Dashboard: transparent token-counting proxies (Ollama, vLLM, SGLang, llama.cpp / any
OpenAI-compatible server) + llama.cpp log tailing + a tiny, gloriously dramatic dashboard. Stdlib only.
MIT licensed. https://github.com/SaltShaker87/token-annihilation-dashboard"""
import ast, errno, fcntl, http.client, http.server, json, os, re, select, socket, sqlite3, stat, subprocess, sys, threading, time, html, urllib.error, urllib.request
from datetime import datetime
from socketserver import ThreadingMixIn

HOME = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HOME, "stats.db")
PRICES = os.path.join(HOME, "prices.json")
DB = os.environ.get("STATS_DB", DB)
UP_HOST, UP_PORT = os.environ.get("UPSTREAM_HOST", "127.0.0.1"), int(os.environ.get("UPSTREAM_PORT", 11434))   # Ollama
PROXY_BIND, PROXY_PORT = os.environ.get("PROXY_BIND", "0.0.0.0"), int(os.environ.get("PROXY_PORT", 11435))
# Older builds picked runtimes with ENGINES=ollama,vllm,llamacpp (+ VLLM_* / LLAMACPP_* ports). Still honoured.
# SGLang is a first-class default too: SGLANG_PROXY_PORT / SGLANG_UPSTREAM_* (30001 -> 127.0.0.1:30000).
ENGINES = [{"llama.cpp": "llamacpp", "llama-cpp": "llamacpp", "llama": "llamacpp"}.get(x.strip().lower(), x.strip().lower())
           for x in os.environ.get("ENGINES", "ollama,vllm,sglang,llamacpp").split(",") if x.strip()]
OLLAMA_PROXY = os.environ.get("OLLAMA_PROXY", "1" if "ollama" in ENGINES else "0") != "0"   # set 0 if you only run vLLM / SGLang / llama.cpp
PROXY_SOURCE = os.environ.get("PROXY_SOURCE", "")   # force the label of the :11435 proxy (default: detect what answers upstream)

def _default_bind():
    try:
        ip = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5).stdout.split()
        if ip: return ip[0]
    except Exception: pass
    return "127.0.0.1"
DASH_BIND, DASH_PORT = os.environ.get("DASH_BIND") or _default_bind(), int(os.environ.get("DASH_PORT", 11480))
# Extra OpenAI-compatible counting proxies (vLLM, SGLang, llama-server, anything that returns a "usage" field):
#   OPENAI_PROXIES="vllm:8001=127.0.0.1:8000,sglang:30001=127.0.0.1:30000,llamacpp:8081=127.0.0.1:8080"
#   (source:listen_port=upstream_host:port)
# Unset = vLLM on 8001 (-> 8000), SGLang on 30001 (-> 30000), and llama.cpp on 8081 only when no log is being read.
# Set it empty for none. A listen port that is already taken is skipped with a warning; the rest still start.
OPENAI_PROXIES = os.environ.get("OPENAI_PROXIES")
INJECT_USAGE = os.environ.get("INJECT_USAGE", "1") != "0"   # add stream_options.include_usage to streaming /v1 requests
TRACK = ("/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/api/embed", "/api/embeddings", "/v1/embeddings")
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection"}
lock = threading.Lock()
LIVE = {}            # request id -> {model, endpoint, out_est, t0}
LIVE_LOCK = threading.Lock()
LIVE_VER = [0]       # bumped on every change
DONE = []            # recent finished requests with exact counts: (ver, dict)
CLIENTS = [0]        # connected SSE clients
_rid = [0]
def live_bump():
    LIVE_VER[0] += 1

def db():
    c = sqlite3.connect(DB, timeout=10)
    c.execute("""CREATE TABLE IF NOT EXISTS requests(id INTEGER PRIMARY KEY, ts REAL, model TEXT, endpoint TEXT,
      input_tokens INTEGER, output_tokens INTEGER, duration_s REAL, eval_s REAL, status INTEGER, source TEXT, dedupe TEXT UNIQUE)""")
    return c

# Rows that count. Only the token-less journal backfill is hidden; any future source (e.g. llama.cpp) is included automatically.
# Failed requests (HTTP 400 and up) carry no tokens and are not inference: a rejected probe such as {"model": "qwen"} sent to a
# proxy must not show up as a one-request "model". They stay in the table (nothing is deleted), they are just not counted.
V = "source!='backfill' AND COALESCE(status,200)<400"
SOURCE_LABELS = {"proxy": "Ollama", "ollama": "Ollama", "llamacpp": "llama.cpp", "vllm": "vLLM", "tensorfold": "TensorFold", "nim": "NVIDIA NIM", "nemo": "NeMo",
                 "trtllm": "TensorRT-LLM", "triton": "Triton", "onnx": "ONNX Runtime", "sglang": "SGLang", "lmstudio": "LM Studio",
                 "openai": "OpenAI-compatible", "maya": "Maya"}   # any other OPENAI_PROXIES name is shown as written
TOT = [0, 0]         # running all-time (input, output) for milestone checks
RUNTIMES = []        # every proxy we run: {"src", "listen", "up", "cls", "ok", "kind", "error"}

def init_db():
    c = db()
    c.executescript("""CREATE TABLE IF NOT EXISTS milestones(key TEXT PRIMARY KEY, kind TEXT, value REAL, reached_ts REAL, acked_ts REAL);
      CREATE TABLE IF NOT EXISTS trips(id INTEGER PRIMARY KEY, name TEXT, start_ts REAL, end_ts REAL);
      CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
      CREATE INDEX IF NOT EXISTS req_ts ON requests(ts); CREATE INDEX IF NOT EXISTS req_src ON requests(source);""")
    # The older multi-engine build logged every proxy as source='proxy' and kept the runtime in a `backend` column,
    # which made vLLM / llama.cpp traffic show up as Ollama. Move those rows to their real source (idempotent).
    if "backend" in [r[1] for r in c.execute("PRAGMA table_info(requests)")]:
        n = c.execute("UPDATE requests SET source=backend WHERE source='proxy' AND backend IN ('vllm','llamacpp')").rowcount
        if n: print("relabelled %d older vLLM / llama.cpp rows that were shown as Ollama" % n, flush=True)
    if not c.execute("SELECT 1 FROM trips WHERE end_ts IS NULL").fetchone():
        first = c.execute(f"SELECT MIN(ts) FROM requests WHERE {V}").fetchone()[0]
        c.execute("INSERT INTO trips(name,start_ts) VALUES(NULL,?)", (first or time.time(),))
    TOT[0], TOT[1] = c.execute(f"SELECT COALESCE(SUM(input_tokens),0),COALESCE(SUM(output_tokens),0) FROM requests WHERE {V}").fetchone()
    ms_load_saved(c)
    port_load_saved(c)
    check_ms(c); c.commit(); c.close()

def hero_price():
    try:
        for p in json.load(open(PRICES))["models"]:
            if p.get("input_per_mtok") is not None and p.get("output_per_mtok") is not None: return p
    except Exception: pass
    return None

def usd(p, i, o): return (i or 0) / 1e6 * p["input_per_mtok"] + (o or 0) / 1e6 * p["output_per_mtok"] if p else 0.0

# ===== Milestone schedule: which totals get a celebration pop-up and a badge ("Extinction events survived") =====
# Where the settings come from, highest priority first (decided per setting):
#   1. Saved from the dashboard's gear button (Settings window). Stored in the `settings` table of stats.db.
#   2. Environment variables (below). A malformed value is ignored with a warning.
#   3. The built-in defaults in MS_DEFAULTS.
# Saving or resetting in the Settings window applies immediately, with no restart.
#
#   *_FIXED  one-off values, e.g. MS_TOK_FIXED="1000000,10000000"
#   *_TIERS  "upper_bound:step" pairs, comma-separated. Every multiple of `step` above the previous tier's bound,
#            up to `upper_bound` ("*" = no upper bound, so it must come last), is a milestone.
#            MS_USD_TIERS="1000:100,10000:500,*:10000" means $100, $200 ... $1,000, then $1,500, $2,000 ... $10,000,
#            then $20,000, $30,000 ...
#   MS_PREVIEW  how many of the most recent badges show while the badge section is collapsed.
#
# Defaults: dollars saved every $100 to $1,000, every $500 to $10,000, then every $10,000. Tokens 1M, 10M, 100M, 500M,
# then whole billions only: every 1B to 10B, every 5B to 100B, then every 50B. Changing the schedule never deletes anything:
# milestones already stored stay in the database, they just stop being shown once they are off the schedule.
MS_DEFAULTS = {"usd_tiers": [(1_000, 100), (10_000, 500), (None, 10_000)], "usd_fixed": [],
               "tok_tiers": [(10_000_000_000, 1_000_000_000), (100_000_000_000, 5_000_000_000), (None, 50_000_000_000)],
               "tok_fixed": [1_000_000, 10_000_000, 100_000_000, 500_000_000], "preview": 6}
MS_ENV_NAMES = {"usd_tiers": "MS_USD_TIERS", "usd_fixed": "MS_USD_FIXED", "tok_tiers": "MS_TOK_TIERS", "tok_fixed": "MS_TOK_FIXED", "preview": "MS_PREVIEW"}
MS_MAX_TIERS, MS_MAX_FIXED, MS_MAX_VALUE, MS_MAX_PREVIEW, MS_MAX_COUNT = 12, 40, 10**15, 50, 2000

def _check_tiers(tiers):
    """[(upper_bound or None, step), ...] -> validated list of tuples. Raises ValueError with a readable reason."""
    if not isinstance(tiers, (list, tuple)): raise ValueError("tiers must be a list")
    if len(tiers) > MS_MAX_TIERS: raise ValueError("at most %d tiers" % MS_MAX_TIERS)
    out, prev = [], 0
    for n, t in enumerate(tiers):
        if not isinstance(t, (list, tuple)) or len(t) != 2: raise ValueError("each tier needs an upper limit and a step")
        hi, step = t
        if isinstance(step, bool) or not isinstance(step, (int, float)) or step != int(step) or not 0 < step <= MS_MAX_VALUE: raise ValueError("every step must be a whole number above 0")
        step = int(step)
        if hi is None:
            if n != len(tiers) - 1: raise ValueError("only the last tier can have no upper limit")
        else:
            if isinstance(hi, bool) or not isinstance(hi, (int, float)) or hi != int(hi) or not 0 < hi <= MS_MAX_VALUE: raise ValueError("every upper limit must be a whole number above 0, or empty for the last tier")
            hi = int(hi)
            if hi <= prev: raise ValueError("upper limits must increase from one tier to the next")
            if hi < step: raise ValueError("a tier's upper limit must be at least its step")
            prev = hi
        out.append((hi, step))
    return out

def _check_fixed(vals):
    if not isinstance(vals, (list, tuple)): raise ValueError("fixed values must be a list")
    if len(vals) > MS_MAX_FIXED: raise ValueError("at most %d fixed values" % MS_MAX_FIXED)
    out = set()
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not 0 < v <= MS_MAX_VALUE: raise ValueError("fixed values must be whole numbers above 0")
        out.add(int(v))
    return sorted(out)

def _check_preview(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not 1 <= v <= MS_MAX_PREVIEW: raise ValueError("badge preview must be a whole number from 1 to %d" % MS_MAX_PREVIEW)
    return int(v)

MS_CHECKS = {"usd_tiers": _check_tiers, "tok_tiers": _check_tiers, "usd_fixed": _check_fixed, "tok_fixed": _check_fixed, "preview": _check_preview}

def _env_pairs(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip(): return default
    try:
        return _check_tiers([(None if b.strip() == "*" else int(float(b)), int(float(st))) for b, st in (x.split(":") for x in raw.split(",") if x.strip())])
    except Exception as e:
        print("ignoring %s=%r (%s); using the default" % (name, raw, e), file=sys.stderr, flush=True); return default

def _env_ints(name, default):
    raw = os.environ.get(name)
    if raw is None: return default
    try: return [int(float(x)) for x in raw.split(",") if x.strip()]
    except Exception as e:
        print("ignoring %s=%r (%s); using the default" % (name, raw, e), file=sys.stderr, flush=True); return default

def ms_env_settings():
    """Only the settings that the environment actually provides (valid ones)."""
    out = {}
    for k, name in MS_ENV_NAMES.items():
        if name not in os.environ or (not os.environ[name].strip() and not k.endswith("_fixed")): continue   # an empty *_FIXED means "none"
        try:
            if k.endswith("_tiers"): v = _env_pairs(name, None)
            elif k == "preview": v = _check_preview(float(os.environ[name]))
            else: v = _check_fixed(_env_ints(name, None) or [])
        except Exception as e:
            print("ignoring %s=%r (%s); using the default" % (name, os.environ[name], e), file=sys.stderr, flush=True); continue
        if v is not None: out[k] = v
    return out

MS_ENV = ms_env_settings()
MS_SAVED = {}   # settings saved from the dashboard (loaded from stats.db by init_db)

def ms_baseline():
    """What 'reset to defaults' returns to: the environment where set, else the built-in default."""
    return {k: MS_ENV.get(k, MS_DEFAULTS[k]) for k in MS_DEFAULTS}

def ms_effective():
    return {k: MS_SAVED.get(k, v) for k, v in ms_baseline().items()}

def ms_apply():
    """Make the effective settings the live ones (no restart needed)."""
    global MS_USD_FIXED, MS_USD_TIERS, MS_TOK_FIXED, MS_TOK_TIERS, MS_PREVIEW, MS_CFG
    e = ms_effective()
    MS_USD_FIXED, MS_USD_TIERS, MS_TOK_FIXED, MS_TOK_TIERS, MS_PREVIEW = e["usd_fixed"], e["usd_tiers"], e["tok_fixed"], e["tok_tiers"], e["preview"]
    MS_CFG = {"usd": {"fixed": MS_USD_FIXED, "tiers": MS_USD_TIERS}, "tok": {"fixed": MS_TOK_FIXED, "tiers": MS_TOK_TIERS}, "preview": MS_PREVIEW}

ms_apply()

def ms_values(fixed, tiers, upto):
    """Every scheduled milestone value <= upto, ascending."""
    out = {int(v) for v in fixed if v <= upto}
    prev = 0
    for hi, step in tiers:
        v = (prev // step + 1) * step
        while v <= upto and (hi is None or v <= hi):
            out.add(v); v += step
            if len(out) > 200_000: raise ValueError("too many milestones: use a bigger step")
        if hi is None or upto <= hi: break
        prev = hi
    return sorted(out)

def ms_reached(tok, dollars):
    return [("tok", v) for v in ms_values(MS_TOK_FIXED, MS_TOK_TIERS, tok)] + [("usd", v) for v in ms_values(MS_USD_FIXED, MS_USD_TIERS, dollars)]

def check_ms(c):
    new = []
    try: reached = ms_reached(TOT[0] + TOT[1], usd(hero_price(), TOT[0], TOT[1]))
    except ValueError as e:   # a silly schedule must never stop requests being logged
        print("milestone schedule error:", e, file=sys.stderr, flush=True); return new
    for kind, v in reached:
        key = "%s:%d" % (kind, v)
        if c.execute("INSERT OR IGNORE INTO milestones(key,kind,value,reached_ts) VALUES(?,?,?,?)", (key, kind, v, time.time())).rowcount:
            new.append({"key": key, "kind": kind, "value": v})
    return new

def ms_load_saved(c):
    """Load the dashboard-saved settings (settings table) into MS_SAVED, dropping anything that no longer validates."""
    MS_SAVED.clear()
    row = c.execute("SELECT value FROM settings WHERE key='milestones'").fetchone()
    if not row: return
    try: saved = json.loads(row[0])
    except Exception: saved = {}
    for k, chk in MS_CHECKS.items():
        if isinstance(saved, dict) and k in saved:
            try: MS_SAVED[k] = chk(saved[k])
            except ValueError as e: print("ignoring saved setting %s: %s" % (k, e), file=sys.stderr, flush=True)
    ms_apply()

def ms_backfill_seen(c):
    """After a schedule change, record milestones that are on the new schedule and were already passed. They are marked seen
    (no pop-up), dated when the totals really crossed them."""
    price = hero_price()
    top_t, top_u = TOT[0] + TOT[1], usd(price, TOT[0], TOT[1])
    want = {"tok": [v for v in ms_values(MS_TOK_FIXED, MS_TOK_TIERS, top_t)], "usd": [v for v in ms_values(MS_USD_FIXED, MS_USD_TIERS, top_u)]}
    have = {r[0] for r in c.execute("SELECT key FROM milestones")}
    need = {k: [v for v in vs if "%s:%d" % (k, v) not in have] for k, vs in want.items()}
    if not need["tok"] and not need["usd"]: return 0
    ti_t = ti_u = 0; cum_t = 0; cum_u = 0.0; n = 0
    pend = {k: sorted(v) for k, v in need.items()}; found = {}
    for ts, i, o in c.execute(f"SELECT ts,COALESCE(input_tokens,0),COALESCE(output_tokens,0) FROM requests WHERE {V} ORDER BY ts"):
        cum_t += i + o; cum_u += usd(price, i, o)
        while ti_t < len(pend["tok"]) and cum_t >= pend["tok"][ti_t]: found["tok:%d" % pend["tok"][ti_t]] = ts; ti_t += 1
        while ti_u < len(pend["usd"]) and cum_u >= pend["usd"][ti_u]: found["usd:%d" % pend["usd"][ti_u]] = ts; ti_u += 1
        if ti_t >= len(pend["tok"]) and ti_u >= len(pend["usd"]): break
    now = time.time()
    for k, vs in need.items():
        for v in vs:
            key = "%s:%d" % (k, v)
            n += c.execute("INSERT OR IGNORE INTO milestones(key,kind,value,reached_ts,acked_ts) VALUES(?,?,?,?,?)", (key, k, v, found.get(key, now), now)).rowcount
    return n

def settings_payload():
    base = ms_baseline(); eff = ms_effective()
    src = {k: "ui" if k in MS_SAVED else "env" if k in MS_ENV else "default" for k in MS_DEFAULTS}
    return {"ok": True, "settings": eff, "baseline": base, "defaults": MS_DEFAULTS, "sources": src, "env": {k: MS_ENV_NAMES[k] for k in MS_ENV},
            "ports": ports_public()}

def settings_save(body):
    """POST /api/settings. {"settings": {...}} saves milestones, {"ports": {...}} saves the port list,
    {"reset": true} clears both. Returns (http_status, payload)."""
    if not isinstance(body, dict): body = {}
    resetting = body.get("reset") is True
    has_ms, has_ports = "settings" in body, "ports" in body
    if not resetting and not has_ms and not has_ports:
        return 400, {"ok": False, "errors": {"settings": "send {\"settings\": {...}} or {\"reset\": true}"}}
    new, port_clean = {}, None
    if has_ms and not resetting:
        incoming = body.get("settings")
        if not isinstance(incoming, dict) or not incoming: return 400, {"ok": False, "errors": {"settings": "send {\"settings\": {...}} or {\"reset\": true}"}}
        errors = {}
        for k, v in incoming.items():
            if k not in MS_CHECKS: errors[k] = "unknown setting"; continue
            try: new[k] = MS_CHECKS[k](v)
            except ValueError as e: errors[k] = str(e)
        if errors: return 400, {"ok": False, "errors": errors}
        # a schedule with thousands of milestones is almost certainly a typo (an extra zero too few)
        trial = {**ms_effective(), **new}
        for kind, tiers, fixed, top in (("tok", trial["tok_tiers"], trial["tok_fixed"], TOT[0] + TOT[1]), ("usd", trial["usd_tiers"], trial["usd_fixed"], usd(hero_price(), TOT[0], TOT[1]))):
            try: n = len(ms_values(fixed, tiers, top))
            except ValueError: n = MS_MAX_COUNT + 1
            if n > MS_MAX_COUNT: errors[kind + "_tiers"] = "that would make more than %d milestones at your current totals; use bigger steps" % MS_MAX_COUNT
        if errors: return 400, {"ok": False, "errors": errors}
    if has_ports and not resetting:
        err, port_clean = validate_ports(body.get("ports"))
        if err: return 400, {"ok": False, "errors": err}
    with lock:
        c = db()
        try:
            if resetting:
                c.execute("DELETE FROM settings WHERE key IN ('milestones','ports')")
                MS_SAVED.clear(); ms_apply(); PORT_SAVED.clear()
            else:
                if has_ms:
                    merged = {**MS_SAVED, **new}
                    if merged: c.execute("INSERT INTO settings(key,value) VALUES('milestones',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (json.dumps({k: merged[k] for k in merged}),))
                    else: c.execute("DELETE FROM settings WHERE key='milestones'")
                    MS_SAVED.clear(); MS_SAVED.update(merged); ms_apply()
                if port_clean is not None:
                    c.execute("INSERT INTO settings(key,value) VALUES('ports',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (json.dumps(port_clean),))
                    PORT_SAVED.clear(); PORT_SAVED.update(port_clean)
            ms_backfill_seen(c); c.commit()
        finally: c.close()
    try: apply_port_config()
    except Exception as e: print("port apply error:", e, file=sys.stderr, flush=True)
    return 200, settings_payload()

def log_row(**r):
    try:
        with lock:
            c = db(); cur = c.execute("INSERT OR IGNORE INTO requests(ts,model,endpoint,input_tokens,output_tokens,duration_s,eval_s,status,source,dedupe) VALUES(?,?,?,?,?,?,?,?,?,?)",
              (r.get("ts"), r.get("model"), r.get("endpoint"), r.get("inp"), r.get("out"), r.get("dur"), r.get("eval_s"), r.get("status"), r.get("source"), r.get("dedupe")))
            new = []
            if cur.rowcount and r.get("source") != "backfill":
                TOT[0] += r.get("inp") or 0; TOT[1] += r.get("out") or 0
                new = check_ms(c)
            c.commit(); c.close()
            return new
    except Exception as e:
        print("log error:", e, file=sys.stderr)
    return []

def parse_usage(endpoint, req_body, tail):
    model = inp = out = eval_s = None
    try: model = json.loads(req_body or b"{}").get("model")
    except Exception: pass
    text = tail.decode("utf-8", "replace")
    cands = [text] + [l[5:].strip() if l.startswith("data:") else l for l in reversed(text.splitlines())]
    got = False
    for cand in cands:
        try: o = json.loads(cand)
        except Exception: continue
        if not isinstance(o, dict): continue
        model = o.get("model") or model
        if isinstance(o.get("message"), dict):
            msg = o["message"]   # Anthropic stream: message_start carries the model, and usage, inside message
            if isinstance(msg, dict):
                model = msg.get("model") or model
                if not isinstance(o.get("usage"), dict) and isinstance(msg.get("usage"), dict):
                    o = dict(o, usage=msg["usage"])
        if got: continue
        if "prompt_eval_count" in o or "eval_count" in o:
            inp, out = o.get("prompt_eval_count"), o.get("eval_count")
            if o.get("eval_duration"): eval_s = o["eval_duration"] / 1e9
            got = True
        elif isinstance(o.get("response"), dict) and isinstance(o["response"].get("usage"), dict):   # /v1/responses stream
            o = o["response"]; model = o.get("model") or model
            u = o.get("usage")
            if "input_tokens" in u:
                inp, out = u.get("input_tokens"), u.get("output_tokens", 0); got = True
        else:
            u = o.get("usage")
            if isinstance(u, dict) and "input_tokens" in u:   # Responses API, and Anthropic /v1/messages
                extra = 0
                for k in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                    try: extra += int(u.get(k) or 0)
                    except (TypeError, ValueError): pass
                inp, out = (u.get("input_tokens") or 0) + extra, u.get("output_tokens", 0)
                got = True
            elif isinstance(u, dict) and ("prompt_tokens" in u or "completion_tokens" in u):
                inp, out = u.get("prompt_tokens"), u.get("completion_tokens", 0)
                tm = o.get("timings")   # llama-server extra
                if isinstance(tm, dict) and tm.get("predicted_ms"): eval_s = tm["predicted_ms"] / 1e3
                got = True
        if got and model: break
    return model, inp, out, eval_s

def add_usage_opt(path, body):
    """vLLM, SGLang and llama-server only report usage on a stream when asked. Ask politely; never break the request."""
    if not INJECT_USAGE or not body or not path.startswith("/v1/") or "embed" in path or path.endswith("/responses") or path.endswith("/messages"): return body
    try:
        j = json.loads(body)
        if isinstance(j, dict) and j.get("stream") and "stream_options" not in j:
            j["stream_options"] = {"include_usage": True}; return json.dumps(j).encode()
    except Exception: pass
    return body

# ===== Priority admission queue =====
# Optional (PRIORITY_QUEUE unset = off, and every request is forwarded exactly as before). Live user requests ("high")
# must never wait behind coding-lane requests, so the proxy holds back lower-priority tracked POSTs itself when the
# upstream slots are full, and always hands a freed slot to the best waiter. The upstream (TensorFold / vLLM) also
# queues, but only FIFO, so a lane request would otherwise sit in front of a user's.
# Admission is keyed by the UPSTREAM, not the proxy port: several listening ports can share one upstream (e.g. two
# proxies both -> 10.20.0.3:8888), and they must share one slot pool so a high request on one port jumps lane requests
# queued through another.
#   PRIORITY_QUEUE="10.20.0.3:8888:4:1,10.20.0.2:8894:8:1"   host:port:slots:reserve, comma-separated. The upstream
#                               address (host, port) is what a proxy points at; slots>=1; reserve is clamped 0..slots-1.
#                               Only POSTs to a tracked path go through admission; everything else passes straight through.
#   PRIORITY_MAX_WAIT=3600      seconds a request may wait before 503 + Retry-After (0 = wait forever)
PRIORITY_MAX_WAIT = 3600.0
PRIORITY_CLASSES = ("high", "normal", "low")
PRIORITY_ALIASES = {"prod": "high", "live": "high", "user": "high", "batch": "low", "lane": "low", "background": "low"}
PRIORITY_HEADER = "x-request-priority"
PRIORITY_WAKE = 1.0   # seconds between client-alive checks while a request waits
ADMISSION_LOCK = threading.Lock()   # guards the ADMISSION registry itself (one object per upstream)

def _parse_priority_queue(raw):
    """PRIORITY_QUEUE -> {(host, port): (slots, reserve)}. Bad entries are skipped with one warning each.
    Each entry is host:port:slots:reserve, so the last two fields are ints and host/port are the first two."""
    out = {}
    if not raw: return out
    for item in raw.split(","):
        item = item.strip()
        if not item: continue
        parts = item.split(":")
        try:
            if len(parts) != 4: raise ValueError("want host:port:slots:reserve")
            host, port_s, slots_s, reserve_s = (p.strip() for p in parts)
            if not host: raise ValueError("empty host")
            port, slots, reserve = int(port_s), int(slots_s), int(reserve_s)
            if not (0 < port < 65536) or slots < 1: raise ValueError("port must be 1..65535 and slots >= 1")
        except (IndexError, ValueError) as e:
            print("warning: ignoring PRIORITY_QUEUE entry %r (%s)" % (item, e), file=sys.stderr, flush=True); continue
        out[(host, port)] = (slots, max(0, min(reserve, slots - 1)))
    return out

try:
    _pmw = float(os.environ.get("PRIORITY_MAX_WAIT", "") or PRIORITY_MAX_WAIT)
    PRIORITY_MAX_WAIT = _pmw if _pmw >= 0 else PRIORITY_MAX_WAIT
except ValueError:
    print("warning: ignoring PRIORITY_MAX_WAIT=%r; using %d" % (os.environ.get("PRIORITY_MAX_WAIT"), PRIORITY_MAX_WAIT), file=sys.stderr, flush=True)
PRIORITY_QUEUE = _parse_priority_queue(os.environ.get("PRIORITY_QUEUE"))

def _parse_port_classes(raw):
    """PRIORITY_PORT_CLASS -> {listen_port: class}. Entries are port:class (class or alias); bad ones are skipped with a warning."""
    out = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item: continue
        try:
            port_s, name = (x.strip().lower() for x in item.split(":"))
            port = int(port_s)
            cls = name if name in PRIORITY_CLASSES else PRIORITY_ALIASES.get(name)
            if not (0 < port < 65536) or cls is None: raise ValueError("want port:high|normal|low")
        except ValueError as e:
            print("warning: ignoring PRIORITY_PORT_CLASS entry %r (%s)" % (item, e), file=sys.stderr, flush=True); continue
        out[port] = cls
    return out
#   PRIORITY_PORT_CLASS="8892:high"   default class for requests arriving on a counting (listen) port, e.g. the port Hermes
#                               uses. A /_p/<class>/ prefix or an X-Request-Priority header on the request still wins.
PRIORITY_PORT_CLASS = _parse_port_classes(os.environ.get("PRIORITY_PORT_CLASS"))
ADMISSION = {}   # (host, port) -> Admission; one shared controller per configured upstream, built lazily on first use

def admission_for(host, port):
    """The ONE Admission object for an upstream (host, port), shared by every proxy port that points at it. None when
    that upstream is not configured. Built under the lock so two proxies starting at once never make two objects."""
    key = (host, port)
    with ADMISSION_LOCK:
        adm = ADMISSION.get(key)
        if adm is None and key in PRIORITY_QUEUE:
            adm = ADMISSION[key] = Admission(*PRIORITY_QUEUE[key])
        return adm

def _priority_class(path):
    """Class named by a /_p/<class>/ prefix, or None when the path has no such prefix."""
    if path.startswith("/_p/"):
        name = path[4:].split("/", 1)[0].lower()
        return name if name in PRIORITY_CLASSES else "normal"
    return None

class Admission:
    """Thread-safe slot accounting for ONE upstream (host, port), shared by every proxy port that points at it:
    strict priority (high, normal, low), FIFO within a class. At most `slots` requests are upstream at once, and at
    most slots-reserve of them are normal or low."""
    def __init__(self, slots, reserve, max_wait=None):
        self.slots, self.reserve = int(slots), int(reserve)
        self.max_wait = PRIORITY_MAX_WAIT if max_wait is None else float(max_wait)
        self.cv = threading.Condition()
        self.inflight = dict.fromkeys(PRIORITY_CLASSES, 0)
        self.waiting = dict.fromkeys(PRIORITY_CLASSES, 0)
        self.admitted = dict.fromkeys(PRIORITY_CLASSES, 0)
        self.timed_out = self.abandoned = 0
        self._q, self._seq = [], dict.fromkeys(PRIORITY_CLASSES, 0)   # _seq[cls] = FIFO order WITHIN that class

    def _can_admit(self, cls):
        if sum(self.inflight.values()) >= self.slots: return False
        return cls == "high" or self.inflight["normal"] + self.inflight["low"] < self.slots - self.reserve

    def _admit(self, cls):
        self.inflight[cls] += 1; self.admitted[cls] += 1

    def _drain(self):
        """Admit waiting requests, best first, until no waiter can be admitted. Strict priority (high, normal, low),
        FIFO within a class, and the reserve keeps high a slot. Caller holds self.cv."""
        changed = True
        while changed:
            changed = False
            for me in sorted(self._q):   # sorted by (class index, seq): best waiter first
                cls = PRIORITY_CLASSES[me[0]]
                if self._can_admit(cls):
                    self._q.remove(me); self.waiting[cls] -= 1; self._admit(cls)
                    changed = True; break

    def acquire(self, cls, client_gone):
        """Take a slot for `cls`, waiting while it is not eligible. Returns the wait in seconds, or None when the
        request was abandoned (client gone) or timed out -- nothing was taken, and the caller must not release."""
        with self.cv:
            if not self._q and self._can_admit(cls):   # nothing waiting ahead of us: take the slot now
                self._admit(cls); return 0.0
            self._seq[cls] += 1; me = (PRIORITY_CLASSES.index(cls), self._seq[cls])   # per-class seq: FIFO inside a class
            self._q.append(me); self.waiting[cls] += 1
            self._drain()   # a slot may be free for us right now (e.g. a high request with room under the cap)
            t0 = time.time()
            try:
                while me in self._q:
                    if client_gone():
                        self._q.remove(me); self.waiting[cls] -= 1; self.abandoned += 1; return None
                    if self.max_wait and time.time() - t0 >= self.max_wait:
                        self._q.remove(me); self.waiting[cls] -= 1; self.timed_out += 1; return None
                    self.cv.wait(PRIORITY_WAKE)
                return time.time() - t0   # _drain admitted us
            except BaseException:
                if me in self._q:
                    self._q.remove(me); self.waiting[cls] -= 1
                raise

    def release(self, cls):
        with self.cv:
            self.inflight[cls] -= 1
            self._drain()   # the freed slot goes to the best waiter
            self.cv.notify_all()

    def snapshot(self):
        with self.cv:
            return {"slots": self.slots, "reserve": self.reserve, "inflight": dict(self.inflight), "waiting": dict(self.waiting),
                    "admitted": dict(self.admitted), "max_wait_s": self.max_wait, "timed_out": self.timed_out, "abandoned": self.abandoned}

class Proxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    UPH, UPP, SRC = UP_HOST, UP_PORT, "proxy"
    def log_message(self, *a): pass
    def handle_any(self):
        t0 = time.time()
        if self.path.split("?")[0] == "/__queue":   # introspection only: never forwarded upstream, counted or logged
            adm = admission_for(self.UPH, self.UPP)
            up_key = "%s:%d" % (self.UPH, self.UPP)
            state = adm.snapshot() if adm else {
                "slots": 0, "reserve": 0, "inflight": dict.fromkeys(PRIORITY_CLASSES, 0), "waiting": dict.fromkeys(PRIORITY_CLASSES, 0),
                "admitted": dict.fromkeys(PRIORITY_CLASSES, 0), "max_wait_s": PRIORITY_MAX_WAIT, "timed_out": 0, "abandoned": 0}
            j = json.dumps(dict({"enabled": adm is not None, "upstream": up_key}, **state,
                                all={"%s:%d" % k: dict({"enabled": True}, **a.snapshot()) for k, a in list(ADMISSION.items())})).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(j))); self.end_headers()
            self.wfile.write(j); return
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        cls = _priority_class(self.path)
        if cls is not None:   # strip /_p/<class>/ before anything else looks at the path
            rest = self.path[4:]
            self.path = (rest.split("/", 1)[1] if "/" in rest else "") or "/"
            if not self.path.startswith("/"): self.path = "/" + self.path
        if self.command == "POST": body = add_usage_opt(self.path.split("?")[0], body)
        hdr_prio = self.headers.get("X-Request-Priority")
        if cls is None and hdr_prio:
            name = hdr_prio.strip().lower()
            cls = name if name in PRIORITY_CLASSES else PRIORITY_ALIASES.get(name, "normal")
        if cls is None: cls = PRIORITY_PORT_CLASS.get(self.server.server_address[1])   # per-port default, else None = normal
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "content-length" and k.lower() != PRIORITY_HEADER}   # never forwarded upstream
        if body is not None: hdrs["Content-Length"] = str(len(body))
        path = self.path.split("?")[0]
        track = self.command == "POST" and path in TRACK
        adm, wait_s, held = admission_for(self.UPH, self.UPP), 0.0, None
        if track and adm is not None:   # hold lane requests back so a live user request never waits behind them
            gone = [False]
            def client_gone():   # polled while waiting: EOF (or any socket error) means the client left
                if gone[0]: return True
                try:
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK): gone[0] = True
                except (OSError, ValueError): gone[0] = True
                return gone[0]
            w = adm.acquire(cls or "normal", client_gone)
            if w is None:   # abandoned or timed out: never takes a slot, never reaches upstream
                if not gone[0]:
                    msg = b"priority queue: waited longer than the limit, try again shortly\n"
                    self.send_response(503); self.send_header("Content-Type", "text/plain"); self.send_header("Retry-After", "30")
                    self.send_header("Content-Length", str(len(msg))); self.end_headers()
                    try: self.wfile.write(msg); self.wfile.flush()
                    except OSError: pass
                self.close_connection = True; return
            wait_s, held = w, cls or "normal"
            t0 = time.time()   # durations and tokens/sec are measured from here, exactly as without the queue
        freed = [False]
        def free_slot():   # exactly once: normal finish, upstream failure, or client gone
            if held is not None and not freed[0]: freed[0] = True; adm.release(held)   # held is only set when adm is not None
        try:
            self._relay(body, hdrs, path, track, t0, adm, held, wait_s, free_slot)
        finally:
            free_slot()

    def _relay(self, body, hdrs, path, track, t0, adm, held, wait_s, free_slot):
        up = http.client.HTTPConnection(self.UPH, self.UPP, timeout=3600)
        rid = None
        if track:   # non-streamed: nothing arrives until the answer is done, so show it as in flight from the start
            try:
                j = json.loads(body or b"{}")
                if j.get("stream") is False or (j.get("stream") is None and not path.startswith("/api/")):
                    with LIVE_LOCK:
                        _rid[0] += 1; rid = _rid[0]
                        LIVE[rid] = {"model": j.get("model"), "endpoint": path, "out_est": 0, "t0": t0, "src": self.SRC, "wait": True, "up": (self.UPH, self.UPP)}; live_bump()
            except Exception: rid = None
        try:
            up.request(self.command, self.path, body=body, headers=hdrs)
            r = up.getresponse()
        except Exception as e:
            if rid is not None:
                with LIVE_LOCK: LIVE.pop(rid, None); live_bump()
            free_slot()   # the slot goes back now, not after the stats bookkeeping below
            self.send_error(502, "upstream error: %s" % e); return
        self.send_response(r.status, r.reason)
        chunked = r.getheader("Content-Length") is None and self.command != "HEAD" and r.status not in (204, 304)
        for k, v in r.getheaders():
            if k.lower() not in HOP: self.send_header(k, v)
        if held is not None:
            self.send_header("X-Priority-Class", held); self.send_header("X-Queue-Wait-Ms", str(int(wait_s * 1000)))
        if chunked: self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        tail = bytearray()
        src = self.SRC
        streamed, t_first, t_last, nchunks = False, None, None, 0
        if track:
            try:
                m = None
                try: j = json.loads(body or b"{}"); m = j.get("model"); streamed = j.get("stream") is True
                except Exception: pass
                if rid is None:
                    with LIVE_LOCK:
                        _rid[0] += 1; rid = _rid[0]
                        LIVE[rid] = {"model": m, "endpoint": path, "out_est": 0, "t0": t0, "src": src, "up": (self.UPH, self.UPP)}; live_bump()
            except Exception: pass
        try:
            while True:
                chunk = r.read1(65536) if self.command != "HEAD" else b""
                if not chunk: break
                if chunked: self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                else: self.wfile.write(chunk)
                self.wfile.flush()
                if track:
                    tail += chunk
                    t_last = time.time(); t_first = t_first or t_last; nchunks += 1
                    if rid is not None and CLIENTS[0]:
                        try:   # SSE (vLLM / llama-server) = one "data:" event per token; Ollama NDJSON = one line per token
                            LIVE[rid]["out_est"] += chunk.count(b"data:") or chunk.count(b"\n") or 1; live_bump()
                        except Exception: pass
                    if len(tail) > 4_000_000: del tail[:-262144]
            if chunked: self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError): pass
        finally: up.close()
        free_slot()   # the client has its last byte: hand the slot to the next waiter before parsing/logging
        if track:
            try:
                model, inp, out, eval_s = parse_usage(path, body, bytes(tail))
                if eval_s is None and streamed and (out or 0) >= 2 and nchunks >= 3 and t_last > t_first:
                    # vLLM reports no timings. The first chunk lands after prefill, so first->last chunk is decode time
                    # for out-1 tokens; scale it up to all out tokens.
                    eval_s = (t_last - t_first) * out / (out - 1)
                if r.status < 400: note_proxied(self.UPH, self.UPP, inp, out)
                new_ms = log_row(ts=t0, model=recorded_model((self.UPH, self.UPP), model), endpoint=path, inp=inp, out=out, dur=time.time() - t0, eval_s=eval_s, status=r.status, source=src)
                with LIVE_LOCK:
                    est = (LIVE.pop(rid, None) or {}).get("out_est", 0); live_bump()   # tokens the gauge already saw stream in
                    DONE.append((LIVE_VER[0], {"model": model, "name": real_model((self.UPH, self.UPP), model), "endpoint": path, "in": inp or 0, "out": out or 0, "est": est, "dur": round(time.time() - t0, 2), "eval_s": eval_s, "src": src, "ms": new_ms}))
                    del DONE[:-20]
            except Exception as e: print("parse error:", e, file=sys.stderr)
            finally:
                if rid is not None and rid in LIVE:
                    LIVE.pop(rid, None); live_bump()
    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = handle_any

SWAPPABLE = ("vllm", "tensorfold")   # backends that may take turns behind one proxy port; the probe decides which label applies

def probe(host, port):
    """Who answers at host:port? 'ollama' / 'vllm' / 'sglang' / 'tensorfold' / 'llamacpp', 'up' (something else), or None (nothing)."""
    hdr = {}
    def get(path):
        c = http.client.HTTPConnection(host, port, timeout=2)
        try: c.request("GET", path); r = c.getresponse(); hdr["server"] = (r.getheader("Server") or "").lower(); return r.status, r.read(1_000_000)
        finally: c.close()
    try:
        s, b = get("/api/version")
        if s == 200 and b'"version"' in b: return "ollama"
        s, b = get("/v1/models")
        try: owners = {str(m.get("owned_by", "")).lower() for m in json.loads(b).get("data", [])} if s == 200 else set()
        except Exception: owners = set()
        # TensorFold (MiaAI-Lab's Zig engine, not a vLLM fork) says so in /v1/models owned_by and in its Server header
        if "tensorfold" in owners or "tensorfold" in hdr.get("server", ""): return "tensorfold"
        for k in ("vllm", "sglang", "llamacpp"):
            if k in owners: return k
        # SGLang's model list says owned_by "sglang". A Server header is the fallback if a build words that differently.
        if "sglang" in hdr.get("server", ""): return "sglang"
        return "up"
    except Exception:
        return None

def check_runtimes():
    for rt in list(RUNTIMES):
        if rt.get("error"): continue
        kind = probe(*rt["up"])
        if not rt["started"]:   # a default proxy claims its port only once the right runtime answers upstream
            if kind == rt["src"] or (kind in SWAPPABLE and rt["src"] in SWAPPABLE):
                if kind != rt["src"]: rt["src"] = rt["cls"].SRC = kind
                bind_proxy(rt)
            rt["ok"], rt["kind"] = rt["started"], kind
            continue
        rt["ok"], rt["kind"] = kind is not None, kind
        # vLLM and TensorFold are interchangeable OpenAI-compatible servers on the same upstream port (we swap which one
        # runs there): relabel the proxy, and so every row it logs from now on, by whichever one actually answers
        if rt["cls"] is not Proxy and kind in SWAPPABLE and rt["src"] in SWAPPABLE and kind != rt["src"]:
            print("upstream %s:%d is now %s (was %s)" % (rt["up"][0], rt["up"][1], SOURCE_LABELS.get(kind, kind), SOURCE_LABELS.get(rt["src"], rt["src"])), flush=True)
            rt["src"] = rt["cls"].SRC = kind
            admission_for(rt["up"][0], rt["up"][1])   # relabel only changes the source; the upstream key stays the same
        # the :11435 proxy is Ollama's by default, but people point it at vLLM or SGLang too: label by what actually answers
        if rt["cls"] is Proxy and not PROXY_SOURCE and kind in ("ollama", "vllm", "sglang", "llamacpp"):
            Proxy.SRC = rt["src"] = "proxy" if kind == "ollama" else kind

def runtimes_loop():
    while True:
        try: check_runtimes()
        except Exception as e: print("runtime check error:", e, file=sys.stderr)
        time.sleep(30)

def runtimes_info(c):
    """`used`: it has counted tokens before, so it being down is news (an unused default proxy being down is not)."""
    used = lambda s: bool(c.execute("SELECT 1 FROM requests WHERE source=? LIMIT 1", (s,)).fetchone())
    return [{"label": SOURCE_LABELS.get(rt["src"], rt["src"]), "listen": rt["listen"], "up": "%s:%d" % rt["up"],
             "ok": rt.get("ok"), "error": rt.get("error"), "used": used(rt["src"]), "how": rt.get("how") or "",
             "counting": counting_url(rt["listen"]) if rt.get("started") else None} for rt in RUNTIMES]

def proxy_specs():
    """OPENAI_PROXIES if set; otherwise the built-in defaults / VLLM_* / SGLANG_* / LLAMACPP_* env vars."""
    if OPENAI_PROXIES is not None: return OPENAI_PROXIES
    e, out = os.environ.get, []
    if "vllm" in ENGINES:
        out.append("vllm:%s=%s:%s" % (e("VLLM_PROXY_PORT", "8001"), e("VLLM_UPSTREAM_HOST", "127.0.0.1"), e("VLLM_UPSTREAM_PORT", "8000")))
    if "sglang" in ENGINES:
        out.append("sglang:%s=%s:%s" % (e("SGLANG_PROXY_PORT", "30001"), e("SGLANG_UPSTREAM_HOST", "127.0.0.1"), e("SGLANG_UPSTREAM_PORT", "30000")))
    if "llamacpp" in ENGINES and not LLAMA_LOG:   # a log path already counts llama.cpp; don't also open :8081
        out.append("llamacpp:%s=%s:%s" % (e("LLAMACPP_PROXY_PORT", "8081"), e("LLAMACPP_UPSTREAM_HOST", "127.0.0.1"), e("LLAMACPP_UPSTREAM_PORT", "8080")))
    return ",".join(out)

LEGACY_ENV = ("ENGINES", "VLLM_PROXY_PORT", "VLLM_UPSTREAM_HOST", "VLLM_UPSTREAM_PORT",
              "SGLANG_PROXY_PORT", "SGLANG_UPSTREAM_HOST", "SGLANG_UPSTREAM_PORT",
              "LLAMACPP_PROXY_PORT", "LLAMACPP_UPSTREAM_HOST", "LLAMACPP_UPSTREAM_PORT")
def auto_proxies():
    """Nothing configured: the vLLM / SGLang / llama.cpp proxies are only defaults, so wait until the right runtime is detected
    upstream. Otherwise a default could grab a port someone else uses, or forward (on PROXY_BIND) to an unrelated app on 8000/30000/8080."""
    return OPENAI_PROXIES is None and not any(k in os.environ for k in LEGACY_ENV)

# Which knob moves a built-in proxy's listen port. Anything else is an OPENAI_PROXIES name.
PROXY_PORT_ENV = {"vllm": "VLLM_PROXY_PORT", "sglang": "SGLANG_PROXY_PORT", "llamacpp": "LLAMACPP_PROXY_PORT", "proxy": "PROXY_PORT"}

def start_proxy(cls, src, port, up, auto=False, how="env"):
    rt = {"src": src, "listen": port, "up": up, "cls": cls, "ok": None, "kind": None, "started": False, "srv": None, "how": how}
    RUNTIMES.append(rt)
    if auto: print(f"{SOURCE_LABELS.get(src, src)} proxy {PROXY_BIND}:{port} starts once {SOURCE_LABELS.get(src, src)} answers at {up[0]}:{up[1]}", flush=True)
    else: bind_proxy(rt)

def bind_proxy(rt):
    src, port, up = rt["src"], rt["listen"], rt["up"]
    label = SOURCE_LABELS.get(src, src)
    admission_for(up[0], up[1])   # the shared controller for this upstream, if it is configured (else None)
    try: srv = TS((PROXY_BIND, port), rt["cls"])
    except OSError as e:
        rt["error"] = "port %d busy" % port
        if src in PROXY_PORT_ENV: how = "Set %s to a free port." % PROXY_PORT_ENV[src]
        else: how = "Change its listen port in OPENAI_PROXIES."
        if e.errno == errno.EADDRINUSE: why = "port %d is already in use (%s)" % (port, e)
        else: why = "port %d could not be opened (%s)" % (port, e)
        print("warning: %s proxy skipped: %s. The dashboard and the other proxies keep running. %s" % (label, why, how), file=sys.stderr, flush=True)
        return
    rt["started"], rt["srv"] = True, srv
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"{label} proxy {PROXY_BIND}:{port} -> {up[0]}:{up[1]}", flush=True)

# ===== Finding model servers on this machine =====
# A read-only look at which ports are listening, then one short GET /v1/models on anything that is not
# on the ignore list and is not a port this dashboard itself opened. Never a prompt. Never the server's own port.
# Ollama keeps the counting proxy it already has. llama.cpp keeps the log tail when that is turned on.
DEFAULT_IGNORE = (11434, 11435, 11480)   # Ollama, the Ollama counting port, the dashboard
PORT_SAVED = {}    # port settings saved from the gear window
FOUND_NOTES = []   # servers we saw but did not open a counting port for (log tail, or a port the user told us to skip)
LOG_ONLY = []
try: SCAN_EVERY = max(2.0, float(os.environ.get("SCAN_EVERY", "5")))
except ValueError: SCAN_EVERY = 5.0
PROBE_TIMEOUT = 0.4
NAME_OK = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
HOST_OK = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_NEG = {}   # port -> last time a GET /v1/models said "not a model server"

def counting_url(port):
    if not port: return None
    return "http://127.0.0.1:%d/v1" % int(port)

def forget_found_note(port):
    port = int(port)
    FOUND_NOTES[:] = [n for n in FOUND_NOTES if n.get("upstream_port") != port]

def remember_found_note(kind, port, detail):
    """Keep a skipped detected server visible until it disappears or gets a counting address."""
    forget_found_note(port)
    FOUND_NOTES.append(_note(kind, port, "found", detail))

def uncounted_servers():
    """Detected or configured servers that are not behind a counting address and are not counted another way.

    The yellow banner used to show for everyone, even when every server already had a counting
    address. The page now hides that notice unless this list is non-empty.
    """
    out, seen = [], set()
    def add(label, up, reason):
        key = (label, up)
        if key in seen: return
        seen.add(key)
        out.append({"label": label, "up": up, "reason": reason})
    for rt in list(RUNTIMES):
        if rt.get("started") and rt.get("listen"):
            continue
        up = rt.get("up")
        if isinstance(up, tuple): up = "%s:%d" % up
        reason = rt.get("error") or "waiting for the server to answer"
        add(SOURCE_LABELS.get(rt["src"], rt["src"]), up or "", reason)
    for n in list(FOUND_NOTES) + list(LOG_ONLY):
        if n.get("how") in ("ollama", "log") or n.get("counting"):
            continue
        add(n.get("label") or n.get("src") or "server", n.get("up") or "", n.get("detail") or "no counting address")
    return out

def _port_num(v, label):
    if isinstance(v, bool) or not isinstance(v, (int, float, str)): raise ValueError("%s must be a port number" % label)
    try: n = int(str(v).strip())
    except ValueError: raise ValueError("%s must be a port number" % label)
    if not 1 <= n <= 65535: raise ValueError("%s must be between 1 and 65535" % label)
    return n

def _parse_port_list(raw):
    out = []
    if raw is None: return out
    if isinstance(raw, str): raw = [x for x in re.split(r"[^0-9]+", raw) if x]
    if not isinstance(raw, (list, tuple)): raise ValueError("The ignore list must be a list of ports.")
    if len(raw) > 200: raise ValueError("The ignore list can hold at most 200 ports.")
    for p in raw: out.append(_port_num(p, "An ignored port"))
    return sorted(set(out))

def port_env_ignore():
    """Ports named in PORT_IGNORE. A bad token is skipped with a warning, never a crash."""
    raw = os.environ.get("PORT_IGNORE")
    if not raw: return []
    try: return _parse_port_list(raw)
    except ValueError as e:
        print("ignoring PORT_IGNORE=%r (%s)" % (raw, e), file=sys.stderr, flush=True); return []

def auto_detect_on():
    """Saved setting, then AUTO_DETECT=0, then on. On is the normal way to run."""
    if "auto" in PORT_SAVED: return bool(PORT_SAVED["auto"])
    return os.environ.get("AUTO_DETECT", "1") != "0"

def configured_ignore():
    """The list the user can edit. The live skip list adds this dashboard's own ports on top."""
    if "ignore" in PORT_SAVED: return set(int(p) for p in PORT_SAVED["ignore"])
    s = set(DEFAULT_IGNORE)
    s.add(int(DASH_PORT)); s.add(int(PROXY_PORT)); s.add(int(UP_PORT))
    s.update(port_env_ignore())
    return s

def own_ports():
    """Ports this process is responsible for. Never probed, even if someone deletes them from the list."""
    s = {int(DASH_PORT)}
    s.add(int(PROXY_PORT)); s.add(int(UP_PORT))
    for rt in list(RUNTIMES):
        if rt.get("listen"): s.add(int(rt["listen"]))
    return s

def skip_ports():
    return configured_ignore() | own_ports()

def explicit_proxy_specs():
    """Counting ports the user named with environment variables. An empty OPENAI_PROXIES means none."""
    if OPENAI_PROXIES is not None: return OPENAI_PROXIES
    e, out = os.environ.get, []
    if "vllm" in ENGINES and any(k in os.environ for k in ("VLLM_PROXY_PORT", "VLLM_UPSTREAM_HOST", "VLLM_UPSTREAM_PORT")):
        out.append("vllm:%s=%s:%s" % (e("VLLM_PROXY_PORT", "8001"), e("VLLM_UPSTREAM_HOST", "127.0.0.1"), e("VLLM_UPSTREAM_PORT", "8000")))
    if "sglang" in ENGINES and any(k in os.environ for k in ("SGLANG_PROXY_PORT", "SGLANG_UPSTREAM_HOST", "SGLANG_UPSTREAM_PORT")):
        out.append("sglang:%s=%s:%s" % (e("SGLANG_PROXY_PORT", "30001"), e("SGLANG_UPSTREAM_HOST", "127.0.0.1"), e("SGLANG_UPSTREAM_PORT", "30000")))
    if "llamacpp" in ENGINES and not LLAMA_LOG and any(k in os.environ for k in ("LLAMACPP_PROXY_PORT", "LLAMACPP_UPSTREAM_HOST", "LLAMACPP_UPSTREAM_PORT")):
        out.append("llamacpp:%s=%s:%s" % (e("LLAMACPP_PROXY_PORT", "8081"), e("LLAMACPP_UPSTREAM_HOST", "127.0.0.1"), e("LLAMACPP_UPSTREAM_PORT", "8080")))
    return ",".join(out)

def startup_specs():
    """Auto-detect on: only the ports the user named. Auto-detect off: the same defaults as before."""
    return explicit_proxy_specs() if auto_detect_on() else proxy_specs()

def validate_ports(body):
    """Port settings from the gear window. Returns (errors, cleaned). errors is empty when cleaned is usable."""
    if not isinstance(body, dict): return {"ports": "Send the port settings as an object."}, None
    errors = {}
    auto = body.get("auto", True)
    if not isinstance(auto, bool): errors["auto"] = "Choose on or off for finding servers automatically."
    try: ignore = _parse_port_list(body.get("ignore", []))
    except ValueError as e: errors["ignore"] = str(e); ignore = []
    manual, raw_m = [], body.get("manual", [])
    if not isinstance(raw_m, list): errors["manual"] = "The extra servers must be a list."; raw_m = []
    elif len(raw_m) > 40: errors["manual"] = "At most 40 extra servers."
    for m in raw_m:
        if not isinstance(m, dict): errors["manual"] = "Each extra server needs a name, a host and a port."; break
        name = str(m.get("name") or "openai").strip().lower()
        if not NAME_OK.match(name): errors["manual"] = "Names use letters, numbers, _ and -, and stay under 32 characters."; break
        host = str(m.get("host") or "127.0.0.1").strip()
        if not HOST_OK.match(host) or ".." in host: errors["manual"] = "Host must look like 127.0.0.1, with no http:// and no slash."; break
        try: port = _port_num(m.get("port"), "Server port")
        except ValueError as e: errors["manual"] = str(e); break
        item = {"name": name, "host": host, "port": port}
        if m.get("listen") not in (None, "", 0):
            try: listen = _port_num(m.get("listen"), "Counting port")
            except ValueError as e: errors["manual"] = str(e); break
            if listen == port: errors["manual"] = "The counting port has to be a different port from the server."; break
            item["listen"] = listen
        if port in set(ignore) or port == int(DASH_PORT):
            errors["manual"] = "Port %d is excluded, so it cannot be added as a server." % port; break
        manual.append(item)
    listen, raw_l = {}, body.get("listen", {})
    if raw_l in (None, ""): raw_l = {}
    if not isinstance(raw_l, dict): errors["listen"] = "A counting-port override is a server port and the port you want programs to use."; raw_l = {}
    elif len(raw_l) > 40: errors["listen"] = "At most 40 counting-port overrides."
    for k, v in raw_l.items():
        try: up, lp = _port_num(k, "Server port"), _port_num(v, "Counting port")
        except ValueError as e: errors["listen"] = str(e); break
        if up == lp: errors["listen"] = "The counting port has to be a different port from the server."; break
        if up in set(ignore) or up == int(DASH_PORT): errors["listen"] = "Port %d is excluded, so it cannot have a counting port." % up; break
        listen[str(up)] = lp
    if errors: return errors, None
    return {}, {"auto": bool(auto), "ignore": ignore, "manual": manual, "listen": listen}

def port_load_saved(c):
    PORT_SAVED.clear()
    row = c.execute("SELECT value FROM settings WHERE key='ports'").fetchone()
    if not row: return
    try: saved = json.loads(row[0])
    except Exception: return
    errors, cleaned = validate_ports(saved if isinstance(saved, dict) else {})
    if errors:
        print("ignoring saved port settings:", "; ".join("%s: %s" % kv for kv in errors.items()), file=sys.stderr, flush=True); return
    PORT_SAVED.update(cleaned)

def listen_overrides():
    out = {}
    for k, v in (PORT_SAVED.get("listen") or {}).items():
        try: out[int(k)] = int(v)
        except (TypeError, ValueError): continue
    return out

def _local_bind(ip_hex):
    """True when a listening socket is reachable as localhost. /proc stores the address in hex."""
    if len(ip_hex) == 8: return ip_hex in ("00000000", "0100007F")   # 0.0.0.0 and 127.0.0.1
    if len(ip_hex) == 32: return ip_hex == "0" * 32 or ip_hex == "00000000000000000000000001000000"   # :: and ::1
    return False

def listening_local_ports(text=None):
    """Ports on this machine that accept local connections. Reads the kernel table. Sends nothing."""
    if text is not None:
        blobs = [text]
    else:
        blobs = []
        for path in ("/proc/net/tcp", "/proc/net/tcp6"):
            try: blobs.append(open(path).read())
            except OSError: continue
    ports = set()
    for blob in blobs:
        for line in blob.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4 or parts[3] != "0A": continue   # 0A is LISTEN
            try: ip_hex, port_hex = parts[1].split(":")
            except ValueError: continue
            if not _local_bind(ip_hex): continue
            try: port = int(port_hex, 16)
            except ValueError: continue
            if 0 < port <= 65535: ports.add(port)
    return ports

def probe_models(host, port, timeout=None):
    """One GET /v1/models. Returns a label, or None when nothing model-like answered. Never a prompt."""
    timeout = PROBE_TIMEOUT if timeout is None else timeout
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        c.request("GET", "/v1/models")
        r = c.getresponse()
        server = (r.getheader("Server") or "").lower()
        body = r.read(65536)
        status = r.status
    except Exception:
        return None
    finally:
        try: c.close()
        except Exception: pass
    if status != 200: return None
    try: o = json.loads(body)
    except Exception: return None
    if not isinstance(o, dict) or not isinstance(o.get("data"), list): return None
    if o.get("object") not in (None, "list"): return None
    owners = set()
    for m in o["data"]:
        if isinstance(m, dict): owners.add(str(m.get("owned_by", "")).lower())
    if "tensorfold" in owners or "tensorfold" in server: return "tensorfold"
    for k in ("vllm", "sglang", "llamacpp", "ollama", "maya"):
        if k in owners: return k
    if "sglang" in server: return "sglang"
    if "maya" in server: return "maya"
    # Maya's model list has no owned_by. A card with architecture and status.value is that shape.
    for m in o["data"]:
        if isinstance(m, dict) and isinstance(m.get("architecture"), dict) and isinstance(m.get("status"), dict) and "value" in m["status"]:
            return "maya"
    return "openai"

def port_available(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((PROXY_BIND if PROXY_BIND else "0.0.0.0", int(port)))
        return True
    except OSError:
        return False
    finally:
        try: s.close()
        except Exception: pass

def choose_listen(upstream, prefer=None):
    """A free port next to the server. Never the server's own port. None when the user's chosen port is busy or excluded."""
    skip = skip_ports()
    upstream = int(upstream)
    if prefer is not None:
        prefer = int(prefer)
        if prefer == upstream or prefer in skip or not port_available(prefer): return None
        return prefer
    nxt = upstream + 1
    for p in range(nxt, min(65536, nxt + 40)):
        if p in skip: continue
        if not port_available(p): continue
        if p != nxt:
            why = "on the leave-alone list" if nxt in skip else "already in use"
            print("warning: counting port %d is %s, using %d for the server on %d. The dashboard keeps running." % (nxt, why, p, upstream), file=sys.stderr, flush=True)
        return p
    print("warning: no free counting port near %d. That server was skipped. The dashboard keeps running." % upstream, file=sys.stderr, flush=True)
    return None

def stop_runtime(rt):
    srv = rt.get("srv")
    if srv:
        try: srv.shutdown()
        except Exception: pass
        try: srv.server_close()
        except Exception: pass
    try: RUNTIMES.remove(rt)
    except ValueError: pass

def _proxy_for(host, port, how=None):
    for rt in list(RUNTIMES):
        if rt.get("up") == (host, int(port)) and (how is None or rt.get("how") == how): return rt
    return None

def open_counting_proxy(kind, host, port, listen, how):
    """Open a counting proxy. The server port itself is never bound."""
    port, listen = int(port), int(listen)
    if listen == port: return None
    if _proxy_for(host, port): return _proxy_for(host, port)
    label = re.sub(r"\W", "_", str(kind))[:24] or "openai"
    H = type("Proxy_%s_%d" % (label, port), (Proxy,), {"UPH": host, "UPP": port, "SRC": kind})
    before = len(RUNTIMES)
    start_proxy(H, kind, listen, (host, port), how=how)
    rt = RUNTIMES[-1] if len(RUNTIMES) > before else None
    return rt

def apply_manual_servers():
    want = []
    for m in PORT_SAVED.get("manual") or []:
        try: want.append((m.get("host") or "127.0.0.1", int(m["port"]), m))
        except (KeyError, TypeError, ValueError): continue
    wanted = {(h, p) for h, p, _ in want}
    for rt in list(RUNTIMES):
        if rt.get("how") == "manual" and rt.get("up") not in wanted: stop_runtime(rt)
    for host, port, m in want:
        if port in skip_ports() and port != int(UP_PORT): continue
        if _proxy_for(host, port): continue
        prefer = m.get("listen") or listen_overrides().get(port)
        listen = choose_listen(port, prefer)
        if listen is None:
            print("warning: %s on %s:%d skipped, counting port %s is not free. The dashboard keeps running." % (m.get("name") or "server", host, port, prefer or "nearby"), file=sys.stderr, flush=True)
            continue
        open_counting_proxy(m.get("name") or "openai", host, port, listen, "manual")

def apply_port_config():
    """Make the saved port settings true right away. Turns auto-found proxies off when auto-detect is off or the port is now excluded."""
    if not auto_detect_on():
        LOG_ONLY[:] = []
        for rt in list(RUNTIMES):
            if rt.get("how") == "found": stop_runtime(rt)
    skip = skip_ports()
    for rt in list(RUNTIMES):
        if rt.get("how") == "found" and rt["up"][1] in skip: stop_runtime(rt)
    apply_manual_servers()

def _note(kind, port, how, detail):
    return {"label": SOURCE_LABELS.get(kind, kind), "src": kind, "listen": None, "up": "127.0.0.1:%d" % port,
            "upstream_port": port, "ok": True, "error": None, "how": how, "counting": None, "detail": detail}

def scan_once(ports=None):
    """Look for new local model servers and open a counting port beside each one. Returns the ports that were probed."""
    LOG_ONLY[:] = []
    if not auto_detect_on(): return []
    skip = skip_ports()
    known = {rt["up"][1] for rt in list(RUNTIMES) if rt.get("up") and rt["up"][0] in ("127.0.0.1", "localhost")}
    listening = set(listening_local_ports() if ports is None else ports)
    FOUND_NOTES[:] = [n for n in FOUND_NOTES if n.get("upstream_port") in listening and n.get("upstream_port") not in known]
    probed = []
    now = time.time()
    for port in sorted(listening_local_ports() if ports is None else ports):
        if port in skip or port in known or port < 1024: continue
        if port in _NEG and now - _NEG[port] < 60: continue
        probed.append(port)
        kind = probe_models("127.0.0.1", port)
        if not kind:
            _NEG[port] = now; continue
        _NEG.pop(port, None)
        if kind == "ollama":
            LOG_ONLY.append(_note("ollama", port, "ollama", "Ollama keeps its own counting address on port %d." % PROXY_PORT))
            continue
        if kind == "llamacpp" and LLAMA_LOG:
            LOG_ONLY.append(_note("llamacpp", port, "log", "Counted from the llama.cpp log. No extra address, so this request is not counted twice."))
            continue
        prefer = listen_overrides().get(port)
        if prefer and (prefer in skip or prefer == port or not port_available(prefer)):
            print("warning: %s on port %d skipped, counting port %d is not free. The dashboard keeps running." % (SOURCE_LABELS.get(kind, kind), port, prefer), file=sys.stderr, flush=True)
            detail = "Counting port %d is not free. Pick another one in Settings." % prefer
            LOG_ONLY.append(_note(kind, port, "found", detail))
            remember_found_note(kind, port, detail)
            _NEG[port] = now; continue
        listen = choose_listen(port, prefer)
        if listen is None:
            detail = "No free counting port nearby. Pick one in Settings."
            LOG_ONLY.append(_note(kind, port, "found", detail))
            remember_found_note(kind, port, detail)
            _NEG[port] = now; continue
        forget_found_note(port)
        open_counting_proxy(kind, "127.0.0.1", port, listen, "found")
        known.add(port)
    return probed

# Token counters a server publishes (Prometheus text). Direct traffic, which never touches the counting
# address, still shows up here. The first read is a baseline and is not counted. Later growth, minus what
# the counting address already logged, is the part that bypassed it.
COUNTER_PAIRS = (
    ("sglang:prompt_tokens_total", "sglang:generation_tokens_total"),
    ("vllm:prompt_tokens_total", "vllm:generation_tokens_total"),
    ("tensorfold:prompt_tokens_total", "tensorfold:generation_tokens_total"),
    ("llamacpp:prompt_tokens_total", "llamacpp:tokens_predicted_total"),
)
METRIC_KINDS = {"sglang", "vllm", "llamacpp", "maya", "openai", "tensorfold"}
PROM_LINE = re.compile(r"^([^{\s]+)(?:\{([^}]*)\})?\s+([-+0-9.eE]+)")
METRIC_BASE = {}    # (host, port) -> {model: (prompt_total, generation_total)}
METRIC_CARRY = {}   # (host, port) -> [input, output] the proxy logged that the counter has not caught up to
PROXIED = {}        # (host, port) -> [input, output] logged by the counting address since the last read
NO_METRICS = {}     # (host, port) -> time we last looked and found no counter
LIVE_GOUT = [0]     # cumulative generation tokens observed for the live gauge (not a database count)
GOUT_BASE = {}      # (host, port) -> last progress (finished + in-flight running)
GOUT_FINISHED = {}  # (host, port) -> last finished generation counter (reset detection)
GOUT_METERED = []   # source labels whose counters are feeding LIVE_GOUT
GOUT_FAIL = {}      # (host, port) -> time a live scrape last failed
GOUT_LOCK = threading.Lock()
GOUT_FAIL_FOR = 30  # seconds to wait before retrying a silent /metrics endpoint

def note_proxied(host, port, inp, out):
    """Remember tokens the counting address already wrote down, so a server counter does not count them again."""
    if not host or port is None: return
    if inp is None and out is None: return
    with lock:
        slot = PROXIED.setdefault((host, int(port)), [0, 0])
        slot[0] += int(inp or 0); slot[1] += int(out or 0)

def parse_prom_counters(text):
    """Sum the first known prompt/generation counter pair, by model_name. None when the text has neither."""
    if not text: return None
    found = None
    for pair in COUNTER_PAIRS:
        if pair[0] in text and pair[1] in text:
            found = pair; break
    if not found: return None
    acc = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"): continue
        m = PROM_LINE.match(line)
        if not m or m.group(1) not in found: continue
        labels = m.group(2) or ""
        mm = re.search(r'(?:model_name|model)="([^"]*)"', labels)
        model = (mm.group(1) if mm and mm.group(1) else "") or "unknown"
        try: val = float(m.group(3))
        except ValueError: continue
        slot = acc.setdefault(model, [0.0, 0.0])
        slot[0 if m.group(1) == found[0] else 1] += val
    return {k: (int(round(v[0])), int(round(v[1]))) for k, v in acc.items()}

def direct_from_counters(prev, new, credit):
    """Growth since prev, minus credit the proxy already logged. Returns rows and leftover credit.
    A counter that went backwards (the server restarted) is treated as a new baseline, not a negative."""
    deltas = []
    for model, (ni, no) in new.items():
        oi, oo = prev.get(model, (0, 0))
        di, do = ni - oi, no - oo
        if di < 0: di = 0
        if do < 0: do = 0
        if di or do: deltas.append([model, di, do, ni, no])
    tin, tout = sum(d[1] for d in deltas), sum(d[2] for d in deltas)
    cin, cout = credit
    direct_in, direct_out = tin - cin, tout - cout
    carry = [max(0, -direct_in), max(0, -direct_out)]
    direct_in, direct_out = max(0, direct_in), max(0, direct_out)
    def scale(idx, total, direct):
        if total <= 0 or direct <= 0:
            for d in deltas: d[idx] = 0
            return
        if direct >= total: return
        raw = [d[idx] * direct / total for d in deltas]
        floors = [int(x) for x in raw]
        rem = direct - sum(floors)
        for i in sorted(range(len(deltas)), key=lambda i: (raw[i] - floors[i], -i), reverse=True)[:rem]:
            floors[i] += 1
        for i, d in enumerate(deltas): d[idx] = floors[i]
    scale(1, tin, direct_in); scale(2, tout, direct_out)
    return [(d[0], d[1], d[2], d[3], d[4]) for d in deltas if d[1] or d[2]], carry

def _metrics_text(host, port):
    """Read /metrics, then /metrics/prometheus, and keep the body only when it has a token counter. Read-only."""
    for path in ("/metrics", "/metrics/prometheus"):
        c = http.client.HTTPConnection(host, int(port), timeout=0.8)
        try:
            c.request("GET", path)
            r = c.getresponse()
            body = r.read(1_000_000)
            status = r.status
        except Exception:
            continue
        finally:
            try: c.close()
            except Exception: pass
        if status != 200: continue
        text = body.decode("utf-8", "replace")
        if parse_prom_counters(text) is not None: return text
    return None

def apply_metric_text(host, port, kind, text):
    """Turn one counter reading into rows for traffic the counting address did not already log.
    The first reading only remembers the totals."""
    totals = parse_prom_counters(text)
    if totals is None: return []
    key = (host, int(port))
    prev = METRIC_BASE.get(key)
    METRIC_BASE[key] = totals
    if prev is None: return []
    with lock:
        credit = PROXIED.pop(key, [0, 0])
        carry = METRIC_CARRY.get(key, [0, 0])
    rows, new_carry = direct_from_counters(prev, totals, [credit[0] + carry[0], credit[1] + carry[1]])
    METRIC_CARRY[key] = new_carry
    logged = []
    for model, inp, out, pin, pout in rows:
        log_row(ts=time.time(), model=model, endpoint="/metrics", inp=inp, out=out, status=200, source=kind,
                dedupe="metrics:%s:%d:%s:%d:%d" % (host, int(port), model, pin, pout))
        logged.append((model, inp, out))
    return logged

def metrics_pass():
    """Read token counters for servers we already count. Skips the leave-alone list. A miss waits five minutes."""
    now = time.time()
    quiet = configured_ignore()
    for rt in list(RUNTIMES):
        if not rt.get("started") or not rt.get("up"): continue
        if rt.get("src") not in METRIC_KINDS: continue
        host, port = rt["up"]
        if int(port) in quiet: continue
        key = (host, int(port))
        if key in NO_METRICS and now - NO_METRICS[key] < 300: continue
        text = _metrics_text(host, port)
        if text is None:
            NO_METRICS[key] = now; continue
        NO_METRICS.pop(key, None)
        try:
            if apply_metric_text(host, port, rt.get("src") or "openai", text):
                rt["metrics"] = True
            elif key in METRIC_BASE:
                rt["metrics"] = True
        except Exception as e:
            print("metrics read error:", e, file=sys.stderr, flush=True)

def generation_total(text):
    """Sum generation tokens across models in one /metrics body. None when there is no counter."""
    totals = parse_prom_counters(text)
    if not totals:
        return None
    return sum(gen for _prompt, gen in totals.values())

# In-flight generation gauges. TensorFold (and similar) only increment
# generation_tokens_total when a request finishes; the running gauge holds
# tokens already produced by requests that are still in flight.
RUNNING_GAUGES = ("tensorfold:generation_tokens_running",)

def generation_running(text):
    """In-flight generation tokens from a gauge, if the engine exposes one. Else 0."""
    if not text:
        return 0
    acc = 0.0
    found = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE.match(line)
        if not m or m.group(1) not in RUNNING_GAUGES:
            continue
        try:
            acc += float(m.group(3))
            found = True
        except ValueError:
            continue
    return int(round(acc)) if found else 0

def generation_progress(text):
    """Finished generation tokens plus in-flight tokens when a running gauge exists.

    Live rate only; database rows still use the finished counters alone.
    Returns (finished, progress) or None when there is no generation counter.
    """
    finished = generation_total(text)
    if finished is None:
        return None
    return finished, finished + generation_running(text)

def gout_state():
    """Snapshot for the SSE feed: cumulative generation tokens, and the sources those counters cover."""
    with GOUT_LOCK:
        return LIVE_GOUT[0], list(GOUT_METERED)

def live_gen_tick(now=None):
    """Add every counted server's generation-counter growth since the last tick to LIVE_GOUT.

    This is the live 'rate of extermination' total: output tokens across all in-flight
    requests on all engines, including traffic that never streamed through the proxy.
    The first reading and a counter reset are baselines, not spikes. Does not write
    the database (metrics_pass still owns /metrics rows and proxy credit).
    """
    now = time.time() if now is None else now
    quiet = configured_ignore()
    found = {}   # (host, port) -> (generation total, [source labels])
    for rt in list(RUNTIMES):
        if not rt.get("started") or not rt.get("up"):
            continue
        if rt.get("src") not in METRIC_KINDS and not rt.get("metrics"):
            continue
        host, port = rt["up"]
        if port is None:
            continue
        key = (host, int(port))
        if int(port) in quiet:
            continue
        label = SOURCE_LABELS.get(rt.get("src"), rt.get("src"))
        if key in found:
            if label and label not in found[key][2]:
                found[key][2].append(label)
            continue
        if key in GOUT_FAIL and now - GOUT_FAIL[key] < GOUT_FAIL_FOR:
            continue
        text = _metrics_text(host, port)
        prog = generation_progress(text) if text else None
        if prog is None:
            GOUT_FAIL[key] = now
            continue
        GOUT_FAIL.pop(key, None)
        finished, progress = prog
        found[key] = (finished, progress, [label] if label else [])
    delta = 0
    with GOUT_LOCK:
        labels = []
        for key, (finished, progress, labs) in found.items():
            prev = GOUT_BASE.get(key)
            prev_fin = GOUT_FINISHED.get(key)
            labels.extend(labs)
            # First reading, or the finished counter went backwards: a new baseline, not a spike.
            if prev is None or (prev_fin is not None and finished < prev_fin):
                GOUT_BASE[key] = progress
                GOUT_FINISHED[key] = finished
                continue
            GOUT_FINISHED[key] = finished
            if progress < prev:
                # Running dropped a moment before the finished counter caught up. Keep the
                # baseline so the recovery is not counted as a burst, and do not go negative.
                continue
            delta += progress - prev
            GOUT_BASE[key] = progress
        LIVE_GOUT[0] += delta
        if found:
            seen = []
            for lab in labels:
                if lab not in seen:
                    seen.append(lab)
            GOUT_METERED[:] = seen
        return delta

def gout_loop():
    while True:
        try:
            live_gen_tick()
        except Exception as e:
            print("live rate metrics error:", e, file=sys.stderr, flush=True)
        time.sleep(1)

def watch_loop():
    tick = 0
    while True:
        try:
            apply_port_config()
            if auto_detect_on(): scan_once()
            tick += 1
            if tick % 6 == 1:
                check_runtimes()
                metrics_pass()
        except Exception as e: print("port watch error:", e, file=sys.stderr, flush=True)
        time.sleep(SCAN_EVERY)

def server_rows():
    rows = []
    for rt in list(RUNTIMES):
        rows.append({"label": SOURCE_LABELS.get(rt["src"], rt["src"]), "src": rt["src"], "listen": rt.get("listen"),
                     "up": "%s:%d" % rt["up"], "upstream_port": rt["up"][1], "ok": rt.get("ok"), "error": rt.get("error"),
                     "how": rt.get("how") or "", "counting": counting_url(rt["listen"]) if rt.get("started") else None,
                     "detail": "Traffic sent straight to this server is counted from its token counter." if rt.get("metrics") else ""})
    rows.extend(LOG_ONLY)
    have = {(r.get("up"), r.get("how")) for r in rows}
    for n in FOUND_NOTES:
        if (n.get("up"), n.get("how")) not in have:
            rows.append(n)
    return rows

def ports_public():
    ign = sorted(configured_ignore())
    return {"auto": auto_detect_on(), "ignore": ign, "manual": list(PORT_SAVED.get("manual") or []),
            "listen": {str(k): v for k, v in listen_overrides().items()},
            "defaults": {"auto": True, "ignore": sorted(set(DEFAULT_IGNORE) | {int(DASH_PORT), int(PROXY_PORT), int(UP_PORT)})},
            "servers": server_rows(),
            "note": "Programs are counted only when they use the counting address."}

GIN = re.compile(r'\[GIN\] (\d{4}/\d\d/\d\d - \d\d:\d\d:\d\d) \| (\d+) \|\s+([\d.]+)(ns|µs|us|ms|s|m)?\S* \|\s+(\S+) \| (\w+)\s+"([^"]+)"')
UNIT = {"ns": 1e-9, "µs": 1e-6, "us": 1e-6, "ms": 1e-3, "s": 1, "m": 60, None: 1}
def backfill(before=None):
    out = subprocess.run(["journalctl", "-u", "ollama", "--no-pager", "-o", "cat"], capture_output=True, text=True, errors="replace").stdout
    n = 0
    for line in out.splitlines():
        m = GIN.search(line)
        if not m: continue
        ts_s, status, dur, unit, ip, meth, path = m.groups()
        if meth != "POST" or path.split("?")[0] not in TRACK: continue
        ts = datetime.strptime(ts_s, "%Y/%m/%d - %H:%M:%S").timestamp()
        if before and ts >= before: continue
        log_row(ts=ts, model=None, endpoint=path, inp=None, out=None, dur=float(dur) * UNIT.get(unit, 1), status=int(status), source="backfill", dedupe=line[-160:]); n += 1
    print("backfill rows seen:", n)

def fmt(n): return "{:,}".format(int(n or 0))
def money(x): return "${:,.4f}".format(x) if x < 1 else "${:,.2f}".format(x)

def stats(c, since=None):
    q = lambda s_, *a: c.execute(s_, a).fetchall()
    W = V + (" AND ts>=%f" % float(since) if since else "")   # time-filtered view
    hp = hero_price(); pi, po = (float(hp["input_per_mtok"]), float(hp["output_per_mtok"])) if hp else (0.0, 0.0)
    TOKX = "(COALESCE(input_tokens,0)+COALESCE(output_tokens,0))"
    COST = f"((COALESCE(input_tokens,0)*{pi}+COALESCE(output_tokens,0)*{po})/1e6)"
    LT = "'unixepoch','localtime'"
    R = []
    def add(icon, title, value=None, detail="", ts=None, date=None, hint="Not yet earned. Keep feeding the beast."):
        R.append({"icon": icon, "title": title, "value": value, "detail": detail, "ts": ts, "date": date, "hint": hint})
    def top(expr, where="1", asc=False):
        return c.execute(f"SELECT {expr} v, COALESCE(model,'?'), ts FROM requests WHERE {V} AND {where} AND ({expr}) IS NOT NULL ORDER BY v {'ASC' if asc else 'DESC'} LIMIT 1").fetchone()
    def grp(key, where="1", order="t"):
        return c.execute(f"SELECT {key} k, SUM({TOKX}) t, COUNT(*) n, SUM({COST}) s, COUNT(DISTINCT model) m FROM requests WHERE {V} AND {where} GROUP BY k ORDER BY {order} DESC LIMIT 1").fetchone()
    F = lambda n: "{:,}".format(int(n or 0))
    M = lambda x: "${:,.4f}".format(x) if x < 1 else "${:,.2f}".format(x)
    def pretty_day(d):
        try: return datetime.strptime(d, "%Y-%m-%d").strftime("%a %b {d}, %Y").format(d=datetime.strptime(d, "%Y-%m-%d").day)
        except Exception: return d
    # Best tok/s (leaderboard and Speed Demon / Sloth) is output_tokens / eval_s.
    # Ignore decode windows under 0.25s: a streamed reply flushed in one burst can
    # make eval_s a few milliseconds and invent thousands of tok/s.
    SPD = "output_tokens*1.0/eval_s"; SPW = "eval_s>=0.25 AND output_tokens>=20"
    r = top(SPD, SPW); add("🏎️", "Speed Demon", r and "%.1f tok/s" % r[0], r and f"{r[1]}, fastest single generation", r and r[2], hint="Needs a chat/generate run with 20+ output tokens.")
    r = top(SPD, SPW, asc=True); add("🐢", "Thoughtful Sloth", r and "%.1f tok/s" % r[0], r and f"{r[1]} took its sweet time", r and r[2])
    r = top("input_tokens", "input_tokens>0"); add("🍔", "Biggest Appetite", r and F(r[0]) + " tokens", r and f"Largest prompt devoured in one bite ({r[1]})", r and r[2])
    r = top("output_tokens", "output_tokens>0"); add("📜", "Epic Monologue", r and F(r[0]) + " tokens", r and f"Longest single answer ({r[1]})", r and r[2])
    r = top(TOKX, f"{TOKX}>0"); add("🦣", "Mammoth Request", r and F(r[0]) + " tokens", r and f"Biggest request, in + out ({r[1]})", r and r[2])
    r = top("duration_s", "duration_s>0"); add("⏳", "Marathon Generation", r and "%.1f s" % r[0], r and f"Longest single request ({r[1]})", r and r[2])
    r = top("duration_s", "duration_s>0 AND output_tokens>0", asc=True); add("⚡", "Blink and You Missed It", r and "%.2f s" % r[0], r and f"Quickest complete answer ({r[1]})", r and r[2])
    r = top(COST, f"{TOKX}>0") if hp else None; add("💸", "Priciest Request Dodged", r and M(r[0]), r and f"What {hp['label']} would have billed for one {r[1]} call", r and r[2])
    days = q(f"SELECT date(ts,{LT}) d, SUM({TOKX}), COUNT(*), SUM({COST}), COUNT(DISTINCT model) FROM requests WHERE {V} GROUP BY d ORDER BY d")
    if days:
        b = max(days, key=lambda x: x[1]); add("📅", "Day of Reckoning", F(b[1]) + " tokens", "Busiest day ever", date=pretty_day(b[0]))
    else: add("📅", "Day of Reckoning")
    r = grp(f"strftime('%Y-%m-%d %H:00',ts,{LT})"); add("🔥", "Rush Hour", r and F(r[1]) + " tokens", r and "Most tokens in a single clock hour", date=r and r[0])
    r = grp(f"date(ts,{LT},'-6 days','weekday 1')"); add("🗓️", "Week of Wrath", r and F(r[1]) + " tokens", "Busiest week", date=r and "week of " + pretty_day(r[0]))
    r = grp(f"strftime('%Y-%m',ts,{LT})"); add("🌕", "Month of Mayhem", r and F(r[1]) + " tokens", "Busiest calendar month", date=r and datetime.strptime(r[0], "%Y-%m").strftime("%B %Y"))
    if days:
        b = max(days, key=lambda x: x[2]); add("🔁", "Request Frenzy", F(b[2]) + " requests", "Most requests in one day", date=pretty_day(b[0]))
    else: add("🔁", "Request Frenzy")
    r = grp(f"strftime('%Y-%m-%d %H:00',ts,{LT})", order="n"); add("🐝", "Hive Mind Hour", r and F(r[2]) + " requests", "Most requests in one clock hour", date=r and r[0])
    # streaks
    best = cur = 0; bend = None; prev = None; ds = []
    for d in days:
        dt = datetime.strptime(d[0], "%Y-%m-%d").date(); ds.append(dt)
        cur = cur + 1 if prev and (dt - prev).days == 1 else 1; prev = dt
        if cur > best: best, bend = cur, dt
    add("🔗", "Iron Streak", best and f"{best} day{'s' if best != 1 else ''}", "Longest run of consecutive active days", date=bend and "ended " + bend.strftime("%b {}, %Y").format(bend.day))
    today = datetime.now().date(); live = 0
    if ds and (today - ds[-1]).days <= 1:
        live = 1
        for i in range(len(ds) - 1, 0, -1):
            if (ds[i] - ds[i - 1]).days == 1: live += 1
            else: break
    add("🕯️", "Current Streak", live and f"{live} day{'s' if live != 1 else ''}", "Don't let the flame go out", date=live and "still burning", hint="Use a model today (or yesterday) to light it.")
    if days and hp:
        b = max(days, key=lambda x: x[3]); add("💰", "Biggest Payday", M(b[3]), f"Most saved in one day vs {hp['label']}", date=pretty_day(b[0]))
        b = max(days, key=lambda x: x[4]); add("🧪", "Model Buffet", f"{b[4]} model{'s' if b[4] != 1 else ''}", "Most different models used in one day", date=pretty_day(b[0]))
    else: add("💰", "Biggest Payday"); add("🧪", "Model Buffet")
    r = grp(f"date(ts,{LT})", f"CAST(strftime('%H',ts,{LT}) AS INTEGER)<5"); add("🦉", "Night Owl", r and F(r[1]) + " tokens", "Most tokens annihilated between midnight and 5 AM", date=r and pretty_day(r[0]), hint="Requires questionable sleep hygiene.")
    r = grp(f"date(ts,{LT})", f"strftime('%w',ts,{LT}) IN ('0','6')"); add("🛋️", "Weekend Warrior", r and F(r[1]) + " tokens", "Busiest Saturday or Sunday", date=r and pretty_day(r[0]), hint="Touch grass? Never heard of it.")
    r = grp(f"strftime('%H',ts,{LT})")
    add("📺", "Prime Time", r and datetime.strptime(r[0], "%H").strftime("%I %p").lstrip("0"), r and f"Hour of the day with the most carnage ({F(r[1])} tokens all-time)")
    r = c.execute(f"SELECT ts, COALESCE(model,'?') FROM requests WHERE {V} ORDER BY ts LIMIT 1").fetchone()
    add("🐣", "First Blood", r and r[1], "The very first token annihilated", r and r[0])
    add("📆", "Days of Destruction", days and f"{len(days)} day{'s' if len(days) != 1 else ''}", "Total days with any annihilation", date=days and "since " + pretty_day(days[0][0]))
    # leaderboard (all-time for trophies, filtered for display)
    def board(where):
      L = []
      for m, n, ti, to, eo, es, bst, mo, f0, f1, src in q(f"""SELECT COALESCE(model,'?'), COUNT(*), SUM(COALESCE(input_tokens,0)), SUM(COALESCE(output_tokens,0)),
        SUM(CASE WHEN eval_s>0 AND output_tokens>0 THEN output_tokens ELSE 0 END), SUM(CASE WHEN eval_s>0 AND output_tokens>0 THEN eval_s ELSE 0 END),
        MAX(CASE WHEN {SPW} THEN {SPD} END), MAX(COALESCE(output_tokens,0)), MIN(ts), MAX(ts), GROUP_CONCAT(DISTINCT source)
        FROM requests WHERE {where} GROUP BY 1 ORDER BY SUM({TOKX}) DESC"""):
        L.append({"model": m, "n": n, "tin": ti, "tout": to, "tok": ti + to, "avg": eo / es if es else None, "best": bst, "maxout": mo, "first": f0, "last": f1,
                  "src": ", ".join(SOURCE_LABELS.get(x, x) for x in (src or "").split(",") if x)})
      return L
    L = board(V)
    if L:
        add("👑", "Reigning Champion", L[0]["model"], f"Hungriest model: {F(L[0]['tok'])} tokens", L[0]["last"])
        fa = [x for x in L if x["avg"]]; b = max(fa, key=lambda x: x["avg"]) if fa else None
        add("🚀", "Fastest Model", b and b["model"], b and "%.1f tok/s average" % b["avg"], b and b["last"])
        ch = [x for x in L if x["tout"]]; b = max(ch, key=lambda x: x["tout"] / x["n"]) if ch else None
        add("🗣️", "Chattiest Model", b and b["model"], b and f"{F(b['tout'] / b['n'])} output tokens per request on average", b and b["last"])
        b = max(L, key=lambda x: x["n"]); add("🧲", "Most Loyal Model", b["model"], f"{F(b['n'])} requests answered", b["last"])
    else:
        for t in ("👑 Reigning Champion", "🚀 Fastest Model", "🗣️ Chattiest Model", "🧲 Most Loyal Model"): add(*t.split(" ", 1))
    for x in R:
        if not x["value"]: x["value"] = x["ts"] = x["date"] = None; x["detail"] = ""
    sources = [{"src": s_, "label": SOURCE_LABELS.get(s_, s_), "n": n, "tok": t} for s_, n, t in q(f"SELECT source, COUNT(*), SUM({TOKX}) FROM requests WHERE {W} GROUP BY 1 ORDER BY 3 DESC")]
    ri, ro, rn = q(f"SELECT COALESCE(SUM(input_tokens),0),COALESCE(SUM(output_tokens),0),COUNT(*) FROM requests WHERE {W}")[0]
    re_ = q(f"SELECT COALESCE(SUM(output_tokens),0),COALESCE(SUM(eval_s),0) FROM requests WHERE {W} AND eval_s>0 AND output_tokens>0")[0]
    rng = {"since": since, "tin": ri, "tout": ro, "nreq": rn, "ev_out": re_[0], "ev_s": re_[1]}
    # trips
    def tt(a, b):
        i, o, n, eo, es = c.execute(f"""SELECT COALESCE(SUM(input_tokens),0),COALESCE(SUM(output_tokens),0),COUNT(*),
          COALESCE(SUM(CASE WHEN eval_s>0 AND output_tokens>0 THEN output_tokens END),0),COALESCE(SUM(CASE WHEN eval_s>0 AND output_tokens>0 THEN eval_s END),0)
          FROM requests WHERE {V} AND ts>=? AND ts<?""", (a, b or 1e13)).fetchone()
        return {"tin": i, "tout": o, "n": n, "usd": usd(hp, i, o), "ev_out": eo, "ev_s": es}
    trip = None; hist = []
    for tid, name, a, b in q("SELECT id,name,start_ts,end_ts FROM trips ORDER BY id DESC LIMIT 13"):
        d = {"id": tid, "name": name, "start_ts": a, "end_ts": b, **tt(a, b)}
        if b is None and trip is None: trip = d
        elif b is not None: hist.append(d)
    rows = q("SELECT key,kind,value,reached_ts,acked_ts FROM milestones ORDER BY reached_ts, value")
    top = {kd: max([v for _, k2, v, _, _ in rows if k2 == kd] or [0]) for kd in ("tok", "usd")}
    sched = {"tok": set(ms_values(MS_TOK_FIXED, MS_TOK_TIERS, top["tok"])), "usd": set(ms_values(MS_USD_FIXED, MS_USD_TIERS, top["usd"]))}
    # "sched": on the current schedule. Older, denser milestones stay in the table (never deleted) but are not badges or popups.
    ms = [{"key": k, "kind": kd, "value": v, "reached_ts": rt, "acked": at is not None, "sched": int(v) in sched.get(kd, ())} for k, kd, v, rt, at in rows]
    return {"records": R, "leaderboard": board(W) if since else L, "rng": rng, "sources": sources, "trip": trip, "trips": hist[:12], "milestones": ms, "ms_cfg": MS_CFG,
            "runtimes": runtimes_info(c), "uncounted": uncounted_servers(), "models_now": models_now(c)}

def page_data():
    c = db(); q = lambda s, *a: c.execute(s, a).fetchall()
    P = V
    tin, tout, nreq = q(f"SELECT COALESCE(SUM(input_tokens),0),COALESCE(SUM(output_tokens),0),COUNT(*) FROM requests WHERE {P}")[0]
    ev = q(f"SELECT COALESCE(SUM(output_tokens),0),COALESCE(SUM(eval_s),0) FROM requests WHERE {P} AND eval_s>0 AND output_tokens>0")[0]
    days = q(f"SELECT date(ts,'unixepoch','localtime') d, SUM(COALESCE(input_tokens,0)), SUM(COALESCE(output_tokens,0)) FROM requests WHERE {P} GROUP BY d ORDER BY d DESC LIMIT 400")
    st = stats(c)
    c.close()
    try: prices = [p for p in json.load(open(PRICES))["models"]]
    except Exception: prices = []
    return {"tin": tin, "tout": tout, "nreq": nreq, "ev_out": ev[0], "ev_s": ev[1], "days": days, "prices": prices,
            "today": datetime.now().strftime("%Y-%m-%d"), "port": PROXY_PORT, "st": st, "version": read_version(), "boot": BOOT_ID}

def api_stats(since=None):
    c = db()
    try: return stats(c, since)
    finally: c.close()

def trip_reset(name):
    name = (str(name or "").strip()[:60]) or None
    with lock:
        c = db(); now = time.time()
        c.execute("UPDATE trips SET end_ts=?, name=COALESCE(?,name) WHERE end_ts IS NULL", (now, name))
        c.execute("INSERT INTO trips(name,start_ts) VALUES(NULL,?)", (now,)); c.commit(); c.close()

def ms_ack(keys):
    keys = [str(k) for k in (keys or [])][:5000]   # was 500: a long absence can leave more unseen milestones than that
    if not keys: return
    with lock:
        c = db(); c.executemany("UPDATE milestones SET acked_ts=? WHERE key=? AND acked_ts IS NULL", [(time.time(), k) for k in keys]); c.commit(); c.close()

def page():
    d = page_data()
    return PAGE.replace("__DATA__", json.dumps(d).replace("</", "<\\/"))

# ===== Which model is really running =====
# A server can be started under another model's name (an alias) so existing programs keep working. Then
# /v1/models and the "model" in every request name the wrong model. An optional read-only JSON endpoint can say
# what is really running behind each upstream address:
#   {"engines": [{"host": "10.20.0.3", "port": 8888, "model": "Ergo 1.1T"}, {"host": "10.20.0.2", "port": 8888, "model": null}]}
# "model": null (or an address that is not listed) means nothing is loaded there. MODEL_IDENTITY_URL points at it.
# The default is the Spark Monitor hub on this machine, which reads what is running on each node; a machine without it
# just keeps showing the model names from the requests. MODEL_IDENTITY_URL= (empty) turns it off. Only ever a GET.
IDENTITY_URL = os.environ.get("MODEL_IDENTITY_URL", "http://127.0.0.1:11481/api/engines").strip()
IDENTITY = {"t": 0.0, "map": {}, "build": {}}   # "host:port" -> label or None (map) / loaded build name or None (build); t = last good refresh
IDENTITY_FRESH = 90.0              # seconds a refresh is trusted before falling back to the request's own model name

def fetch_identity(url=None, timeout=1.5, builds=None):
    """GET the engine list. Returns {"host:port": label-or-None}, or None when it can't be read.
    If a dict is passed as builds, it is filled with {"host:port": loaded build name or None} from each engine's optional "build"."""
    url = IDENTITY_URL if url is None else url
    if not url: return None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=timeout) as r:
            o = json.loads(r.read(262144))
        out = {}
        for e in o["engines"]:
            m = e.get("model")
            key = "%s:%s" % (e["host"], int(e["port"]))
            out[key] = (str(m).strip() or None) if m else None
            if builds is not None:
                b = e.get("build")
                builds[key] = (str(b).strip() or None) if b else None
        return out
    except Exception:
        return None

def identity_loop():
    while True:
        bl = {}
        m = fetch_identity(builds=bl)
        if m is not None: IDENTITY["map"], IDENTITY["build"], IDENTITY["t"] = m, bl, time.time()
        time.sleep(10)

def identity_fresh(now=None):
    return bool(IDENTITY["t"]) and (time.time() if now is None else now) - IDENTITY["t"] <= IDENTITY_FRESH

# Two builds of one model can answer under the same served alias (the alias is kept so clients keep working), so the
# alias alone can't tell a leaderboard row which build produced it. The hub also reports the loaded build, named after
# its model directory. When the alias does not already name that build, the build name is what gets recorded and shown.
def _alias_nums(s):
    return re.findall(r"\d+(?:\.\d+)*", (s or "").split("/")[-1])

def alias_matches_build(alias, build):
    """True when the served alias is just a name for this build (so the row keeps the alias it always had):
    its normalised text sits inside the build name ('qwen3.8-flash-next' in 'Qwen3.8 Flash Next NVFP4'), or every
    number in it appears in the build ('nemotron-3.5-super-vl' vs 'Nemotron 3.5 Super NVFP4'). An alias with a number
    the build lacks ('...Flash-1017' vs a build 'Flash 1214 ...') names another build."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").split("/")[-1].lower())
    a, b = norm(alias), norm(build)
    if not a or not b: return False
    if a in b: return True
    na = _alias_nums(alias)
    return bool(na) and set(na) <= set(_alias_nums(build))

def loaded_build(up, alias):
    """The build loaded behind upstream (host, port) when the request's alias does not already name it, else None."""
    try:
        if up and alias and identity_fresh():
            b = (IDENTITY.get("build") or {}).get("%s:%s" % (up[0], int(up[1])))
            if b and not alias_matches_build(alias, b): return b
    except Exception: pass
    return None

def recorded_model(up, alias):
    """The model name a finished request is stored (and ranked) under: the loaded build, else the request's own name."""
    return loaded_build(up, alias) or alias

def real_model(up, alias):
    """The model really running behind upstream (host, port), else the name the request used."""
    b = loaded_build(up, alias)
    if b: return b
    try:
        if up and identity_fresh():
            lab = IDENTITY["map"].get("%s:%s" % (up[0], int(up[1])))
            if lab: return lab
    except Exception: pass
    return alias

def models_now(c):
    """What the idle card shows, so the Model field always has a name. src: running | none | last"""
    if identity_fresh():
        names = []
        for lab in IDENTITY["map"].values():
            if lab and lab not in names: names.append(lab)
        return {"names": names, "src": "running" if names else "none"}
    r = c.execute(f"SELECT model FROM requests WHERE {V} AND model IS NOT NULL AND model != '' ORDER BY ts DESC LIMIT 1").fetchone()
    return {"names": [r[0]] if r else [], "src": "last" if r else "none"}

def live_state():
    now = time.time()
    with LIVE_LOCK:
        streams = [{"id": k, "model": v["model"], "name": real_model(v.get("up"), v["model"]), "endpoint": v["endpoint"], "out_est": v["out_est"], "elapsed": round(now - v["t0"], 1),
                    "src": SOURCE_LABELS.get(v.get("src"), v.get("src")), "wait": v.get("wait", False)} for k, v in LIVE.items()]
        done = [(v, dict(x, src=SOURCE_LABELS.get(x.get("src"), x.get("src")))) for v, x in DONE]
    return streams, done

STATIC_TYPES = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif", ".mp4": "video/mp4", ".webm": "video/webm"}

class Dash(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/events": return self.events()
        if p == "/api/stats":
            qs = dict(x.split("=", 1) for x in self.path.partition("?")[2].split("&") if "=" in x)
            try: days = int(qs.get("days", 0))
            except ValueError: days = 0
            return self.json(api_stats(time.time() - days * 86400 if days > 0 else None))
        if p == "/api/settings": return self.json(settings_payload())
        if p == "/api/update":
            try: return self.json(update_status())
            except Exception as e:
                print("update check error:", e, file=sys.stderr, flush=True)
                return self.json({"ok": False, "state": "error", "boot": BOOT_ID, "current": read_version() or None,
                                   "latest": None, "tag": None, "dirty": [], "message": "Could not check for an update."})
        if p.startswith("/static/"):
            name = os.path.basename(p)
            ct = STATIC_TYPES.get(os.path.splitext(name)[1])
            fp = os.path.join(HOME, "static", name)
            if ct and os.path.isfile(fp):
                b = open(fp, "rb").read(); code, extra = 200, {"Accept-Ranges": "bytes"}
                m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
                if m and (m.group(1) or m.group(2)):   # range requests so <video> loops/seeks happily
                    a = int(m.group(1)) if m.group(1) else len(b) - int(m.group(2)); z = int(m.group(2)) if m.group(1) and m.group(2) else len(b) - 1
                    a, z = max(0, a), min(z, len(b) - 1); extra["Content-Range"] = "bytes %d-%d/%d" % (a, z, len(b)); b = b[a:z + 1]; code = 206
                self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Cache-Control", "max-age=86400"); self.send_header("Content-Length", str(len(b)))
                for k, v in extra.items(): self.send_header(k, v)
                self.end_headers(); self.wfile.write(b); return
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        try: b = page().encode(); code = 200
        except Exception as e: b = ("error: %s" % e).encode(); code = 500
        self.send_response(code); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        try: self.wfile.flush()
        except Exception: pass
    def do_POST(self):
        p = self.path.split("?")[0]
        n = min(int(self.headers.get("Content-Length") or 0), 16384)
        try: body = json.loads(self.rfile.read(n) or b"{}")
        except Exception: body = {}
        if not isinstance(body, dict): body = {}
        try:
            if p == "/api/trip/reset": trip_reset(body.get("name")); return self.json(api_stats())
            if p == "/api/milestones/ack": ms_ack(body.get("keys")); return self.json({"ok": True})
            if p == "/api/settings":
                if not origin_ok(self.headers): return self.json({"ok": False, "errors": {"settings": "Settings can only be changed from the dashboard page."}}, 403)
                code, res = settings_save(body); return self.json(res, code)
            if p == "/api/update":
                code, res = begin_update(body, self.headers)
                self.json(res, code)
                # Answer first. The process reloads a moment later, after this response is on the wire.
                if code == 200 and res.get("ok") and res.get("restart") in ("systemd", "reexec"):
                    try: schedule_restart()
                    except Exception as e: print("restart failed:", e, file=sys.stderr, flush=True)
                return
        except Exception as e: return self.json({"error": str(e)}, 500)
        self.json({"error": "not found"}, 404)
    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
        self.close_connection = True
        CLIENTS[0] += 1
        try:
            last_ver, last_send, last_gout = -1, 0.0, None
            _, done = live_state()
            seen = done[-1][0] if done else 0
            self.wfile.write(b"retry: 5000\n: hello\n\n"); self.wfile.flush()
            while True:
                time.sleep(0.25)                      # throttle: at most ~4 events/sec
                now = time.time()
                gout, gauged = gout_state()
                changed = LIVE_VER[0] != last_ver
                if changed or gout != last_gout or LIVE:
                    streams, done = live_state()
                    fin = []
                    if changed:
                        last_ver = LIVE_VER[0]
                        fin = [x for v, x in done if v > seen]
                        if done: seen = max(seen, done[-1][0])
                    msg = json.dumps({"streams": streams, "done": fin, "gout": gout, "metered": gauged})
                    self.wfile.write(b"data: " + msg.encode() + b"\n\n"); self.wfile.flush(); last_send = now
                    last_gout = gout
                elif now - last_send > 15:
                    self.wfile.write(b": keepalive\n\n"); self.wfile.flush(); last_send = now
        except Exception:
            pass
        finally:
            CLIENTS[0] -= 1

PAGE = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover"><title>DGX Token Annihilator Dashboard</title><link rel=icon type=image/png sizes=32x32 href="static/icon-32.png"><link rel=apple-touch-icon sizes=180x180 href="static/icon-180.png"><link rel=preload as=image href="static/mascot-inhale.webp"><style>
:root{--g:#76B900}
*{box-sizing:border-box}body{font-family:system-ui,sans-serif;background:#0b0d10;color:#e6e6e6;margin:0;padding:20px 28px;max-width:1240px;margin:auto}
h1{font-weight:800;margin:0;color:var(--g);letter-spacing:.02em}.brand{display:flex;align-items:center;gap:14px}.brand .mascot{width:80px;height:80px;flex:none;border-radius:14px;overflow:hidden;background:#0b0d10;line-height:0}.brand .mascot img{width:80px;height:80px;display:block;object-fit:cover;background:#0b0d10}.top{display:flex;justify-content:space-between;align-items:center}
.badge{border-radius:999px;padding:4px 12px;font-size:12px;font-weight:600;border:1px solid #2f4a10;color:#9fd14a;background:#13200a}.badge.off{color:#ffb84d;background:#2a1d00;border-color:#6b4a00}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#9aa3b5;margin:0 0 8px}h3{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#9aa3b5;margin:26px 0 8px}
.muted{color:#6b7285;font-size:12px}.card{background:#14171d;border:1px solid #232833;border-radius:14px;padding:14px;position:relative;overflow:hidden}
.row{display:grid;gap:14px;margin-top:14px}.r1{grid-template-columns:1.6fr 1fr 1fr;align-items:stretch}.r2{grid-template-columns:1.6fr 2fr}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.odo{--dw:36px;--dh:58px;display:flex;align-items:center;gap:3px;font:700 calc(var(--dh)*.93)/1 ui-monospace,Menlo,monospace;color:var(--g);margin:6px 0;max-width:100%;overflow:hidden}
.dig{height:var(--dh);width:var(--dw);flex:none;overflow:hidden;background:#0b0d10;border-radius:6px;border:1px solid #1f232d}.dig div{transition:transform .35s cubic-bezier(.2,.8,.2,1)}.dig span{display:block;height:var(--dh);line-height:var(--dh);text-align:center}
.sep{width:calc(var(--dw)/3);flex:none;height:var(--dh);display:flex;align-items:flex-end;justify-content:center;padding-bottom:calc(var(--dh)/10);font-size:calc(var(--dh)*.69);line-height:1;color:#3f7a00}
.x10{flex:none;margin-left:calc(var(--dw)/3);white-space:nowrap;font-size:calc(var(--dh)*.6)}.x10 sup{font-size:.6em;vertical-align:.9em;margin-left:2px}.odo.sci .dig:last-of-type{box-shadow:0 0 0 1px #3f7a00}.dig.tick{animation:tick .5s}@keyframes tick{0%{box-shadow:0 0 8px 2px var(--g)}100%{box-shadow:0 0 0 1px #3f7a00}}.words{color:#9fd14a;font-size:13px;font-weight:600}
.scroll{max-height:380px;overflow:auto;border-radius:10px;scrollbar-color:#2f4a10 #0b0d10}.scroll .muted td{position:sticky;top:0;background:#14171d;z-index:1}#ledger{max-height:420px}#ledger .muted td{background:#0b0d10}
.rts{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px;margin-left:auto}.chip.down{border-style:dashed;color:#6b7285;border-color:#2a2f3a;background:none}.chip.busy{color:#ffb84d;border-color:#6b4a00;background:#2a1d00}
.countwarn{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;border:1px solid #6b4a00;background:#2a1d00;color:#ffe0b0;border-radius:12px;padding:10px 14px;margin:14px 0 0;font-size:14px;line-height:1.45}.countwarn[hidden]{display:none}.countwarn b{color:#ffb84d}.countwarnbody{flex:1;min-width:0}.countwarnlist{margin:8px 0 0;padding-left:1.2em}#countWarnX{flex:none}
#setDlg input[type=checkbox]{width:auto;margin:0 8px 0 0}#setDlg input.wide{width:100%;margin:4px 0;box-sizing:border-box}
#portBox .sh{margin-top:8px}#portServers{display:flex;flex-direction:column;gap:6px;margin:8px 0}#portServers .prow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;border:1px solid #232833;border-radius:10px;padding:8px 10px}
#portBox .sr input{min-width:0}
#shareDlg{max-width:min(92vw,820px)}#shareDlg img{display:block;width:100%;border-radius:10px;border:1px solid #2f4a10;margin:10px 0 14px}.dacts{display:flex;gap:10px;justify-content:flex-end;flex-wrap:wrap}
.trip .btn{margin-top:14px}
.big{font-size:30px;font-weight:700;color:var(--g);font-variant-numeric:tabular-nums}.med{font-size:24px;font-weight:700;color:var(--g);font-variant-numeric:tabular-nums}.lbl{color:#9aa3b5;font-size:13px}
.now{transition:opacity .4s,transform .4s}.now.off{opacity:.45;transform:scale(.99)}
.pulse{position:absolute;inset:0;border-radius:14px;pointer-events:none}.pulse.go{animation:pz .9s ease-out}
@keyframes pz{from{box-shadow:inset 0 0 0 0 rgba(118,185,0,.0),0 0 0 0 rgba(118,185,0,.75)}to{box-shadow:inset 0 0 40px rgba(118,185,0,.0),0 0 0 26px rgba(118,185,0,0)}}
.spark{position:absolute;width:6px;height:6px;border-radius:50%;background:var(--g);pointer-events:none;animation:fly .8s ease-out forwards}
@keyframes fly{to{transform:translate(var(--dx),var(--dy)) scale(.2);opacity:0}}
.breathe{animation:br 4s ease-in-out infinite}@keyframes br{50%{box-shadow:0 0 24px rgba(118,185,0,.18);border-color:#2f4a10}}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:14px;margin-top:6px}.kv b{color:var(--g);font-variant-numeric:tabular-nums}
.ct{fill:#6b7285;font-size:9px}#today{transition:filter .4s}
.legend{text-align:right;font-size:12px;color:#6b7285;margin-top:4px}.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 2px;vertical-align:middle}
#tip{position:fixed;display:none;background:#000;border:1px solid var(--g);font-size:12px;padding:4px 8px;border-radius:6px;pointer-events:none;z-index:9}
.idle{font-style:italic;color:#9aa3b5;margin-top:8px;min-height:1.2em}
table{width:100%;border-collapse:collapse;font-size:14px}td{padding:6px 8px;border-bottom:1px solid #1f232d;font-variant-numeric:tabular-nums}.bar div{height:10px;background:linear-gradient(90deg,#3f7a00,#76B900);border-radius:5px}.bar{width:45%}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}

.btn{background:#13200a;color:#c8f27a;border:1px solid #3f7a00;border-radius:10px;padding:7px 13px;font:600 13px system-ui,sans-serif;cursor:pointer}.btn:hover{background:#1d3310;border-color:var(--g)}.btn.red{background:#2a0d0d;color:#ffb3b3;border-color:#7a2020}
.acts{display:flex;gap:10px;align-items:center}
.r3{grid-template-columns:1fr 2fr}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 10px}.chips.one{flex-wrap:nowrap;overflow:hidden}.chips.open{max-height:220px;overflow-y:auto}.msh .tiny{margin-left:10px;text-transform:none;letter-spacing:0;vertical-align:middle;font:600 12px system-ui,sans-serif;color:#c8f27a;background:#13200a;border:1px solid #3f7a00;border-radius:999px;padding:3px 12px;cursor:pointer}.msh .tiny:hover{background:#1d3310;border-color:var(--g)}.chips .chip{white-space:nowrap}.chip{font-size:12px;border:1px solid #2f4a10;background:#101a08;color:#c8f27a;border-radius:999px;padding:3px 10px}.chip.soon{border-style:dashed;color:#6b7285;border-color:#2a2f3a;background:none}
.rk{font-size:18px;width:34px;text-align:center}.lbm{font-weight:600}.lbs{font-size:11px;color:#6b7285}
.recs{display:grid;grid-template-columns:repeat(auto-fill,minmax(205px,1fr));gap:12px}
.rec{background:linear-gradient(160deg,#16210c,#14171d 55%);border:1px solid #2f4a10;border-radius:14px;padding:12px;transition:transform .2s}.rec:hover{transform:translateY(-2px) rotate(-.4deg);box-shadow:0 0 18px rgba(118,185,0,.18)}
.ri{font-size:26px}.rt{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:#9aa3b5;margin-top:4px}.rv{font-size:22px;font-weight:800;color:var(--g);margin:4px 0;word-break:break-word}.rd{font-size:12px;color:#c9ced8}.rw{font-size:11px;color:#9fd14a;margin-top:6px}
.rec.locked{background:#111318;border:1px dashed #2a2f3a;filter:grayscale(1);opacity:.6}.rec.locked .rv{color:#4b5263}
.trip .med{font-size:28px}.th{font-size:12px;margin-top:10px;max-height:150px;overflow:auto}.th div{display:flex;justify-content:space-between;gap:8px;padding:3px 0;border-bottom:1px solid #1f232d}
dialog{background:#14171d;color:#e6e6e6;border:1px solid var(--g);border-radius:14px;padding:18px;max-width:380px}dialog::backdrop{background:rgba(0,0,0,.6)}dialog input{width:100%;margin:10px 0 14px;padding:8px;border-radius:8px;border:1px solid #2f4a10;background:#0b0d10;color:#e6e6e6;font-size:14px}
.ms{position:fixed;inset:0;z-index:50;display:flex;align-items:center;justify-content:center;background:radial-gradient(circle at 50% 45%,rgba(40,70,0,.92),rgba(0,0,0,.96));cursor:pointer;animation:fin .3s}.ms[hidden]{display:none}
@keyframes fin{from{opacity:0}}
#conf{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.msbox{position:relative;text-align:center;padding:20px;animation:pop .6s cubic-bezier(.2,1.6,.4,1)}@keyframes pop{from{transform:scale(.2) rotate(-12deg);opacity:0}}
.msg{width:180px;height:180px;border-radius:30px;animation:chomp 1s ease-in-out infinite;box-shadow:0 0 60px rgba(118,185,0,.6)}@keyframes chomp{50%{transform:scale(1.12) rotate(6deg)}}
.mskick{font:800 18px system-ui;letter-spacing:.3em;color:#9fd14a;margin-top:18px}.msbig{font:900 clamp(40px,9vw,110px)/1 system-ui;color:var(--g);text-shadow:0 0 30px rgba(118,185,0,.7);margin:10px 0}.mssub{font-size:20px;color:#e6e6e6;max-width:720px;margin:0 auto 22px}
.ms.huge .msbig{animation:shake .4s infinite,hue 2s linear infinite;font-size:clamp(50px,12vw,160px)}.ms.huge .msg{width:260px;height:260px;animation:spinz 1.6s ease-in-out infinite}
@keyframes shake{25%{transform:translate(3px,-2px) rotate(1deg)}75%{transform:translate(-3px,2px) rotate(-1deg)}}@keyframes hue{50%{color:#d4ff6b;text-shadow:0 0 60px #fff}}@keyframes spinz{50%{transform:scale(1.25) rotate(200deg)}100%{transform:rotate(360deg)}}
.orb{position:absolute;width:70px;height:70px;border-radius:16px;left:50%;top:40%;animation:orb 3s linear infinite;pointer-events:none}@keyframes orb{from{transform:rotate(var(--a)) translateX(min(42vw,460px)) rotate(calc(-1*var(--a)))}to{transform:rotate(calc(var(--a) + 360deg)) translateX(min(42vw,460px)) rotate(calc(-1*var(--a) - 360deg))}}
.seg{display:inline-flex;border:1px solid #2f4a10;border-radius:10px;overflow:hidden;margin-top:14px}.seg button{background:#0f1509;color:#9fd14a;border:0;border-right:1px solid #2f4a10;padding:7px 14px;font:600 13px system-ui,sans-serif;cursor:pointer}.seg button:last-child{border-right:0}.seg button.on{background:var(--g);color:#0b0d10}.seg button:hover:not(.on){background:#1d3310}
.fbar{display:flex;align-items:center;gap:14px;flex-wrap:wrap}.fbar .muted{margin-top:14px}
.msvid{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:.45;pointer-events:none}.msshade{position:absolute;inset:0;background:radial-gradient(circle at 50% 50%,rgba(0,0,0,.25),rgba(0,0,0,.85));pointer-events:none}
.tiny{background:none;border:none;color:#3f4757;font-size:11px;cursor:pointer}
.gear{position:fixed;right:18px;bottom:18px;z-index:20;width:46px;height:46px;border-radius:50%;padding:0;font-size:22px;line-height:1;box-shadow:0 4px 18px rgba(0,0,0,.55)}body{padding-bottom:78px}
#setDlg{--sh:100vh;width:min(94vw,720px);max-width:none;padding:0;overflow:hidden;max-height:calc(var(--sh) - 24px);flex-direction:column}@supports (height:100dvh){#setDlg{--sh:100dvh}}
#setDlg[open]{display:flex}.sth{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:14px 16px 10px;border-bottom:1px solid #232833;flex:none}.sth b{color:var(--g);font-size:16px}
.stb{flex:1 1 auto;min-height:0;overflow-y:auto;overflow-x:hidden;-webkit-overflow-scrolling:touch;overscroll-behavior:contain;padding:8px 16px}.stf{flex:none;border-top:1px solid #232833;background:#14171d;padding:10px 16px calc(12px + env(safe-area-inset-bottom))}
.stf .dacts{justify-content:space-between;flex-wrap:wrap}.stf .dacts>span{display:flex;gap:10px}html.setlock,html.setlock body{overflow:hidden}
#setDlg input{width:96px;margin:0 6px;padding:6px 8px;border-radius:8px;border:1px solid #2f4a10;background:#0b0d10;color:#e6e6e6;font-size:16px}#setDlg input[aria-invalid=true]{border-color:#c04040;background:#1d0d0d}
#setDlg .sg{min-width:0}#setDlg .sr input{flex:1 1 70px;min-width:0;width:auto;margin:0 2px}#setDlg .sr.t{flex-wrap:nowrap;white-space:nowrap}#setDlg .sr.t .btn{flex:none;margin-left:2px}#setDlg .sr.o input{flex:0 1 110px}
@media (max-width:600px){#setDlg{width:100vw;max-width:100vw;height:var(--sh);max-height:var(--sh);margin:0;top:0;left:0;border-radius:0;border-width:0}.sth{padding-top:calc(12px + env(safe-area-inset-top));padding-left:calc(14px + env(safe-area-inset-left));padding-right:calc(14px + env(safe-area-inset-right))}
.stb{padding:6px calc(12px + env(safe-area-inset-left)) 6px calc(12px + env(safe-area-inset-right))}.stf{padding-left:calc(12px + env(safe-area-inset-left));padding-right:calc(12px + env(safe-area-inset-right))}.sg{padding:6px 10px 10px}}
.sg{border:1px solid #232833;border-radius:12px;margin:12px 0;padding:8px 14px 12px}.sg legend{color:var(--g);font-weight:700;padding:0 6px}.sr{display:flex;align-items:center;gap:4px;flex-wrap:wrap;margin:6px 0}.sh{color:#6b7285;font-size:12px}
.btn.xs{padding:3px 9px;font-size:12px}.sx{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:6px}.sc{display:inline-flex;align-items:center;border:1px solid #2f4a10;background:#101a08;border-radius:999px;padding:2px 4px 2px 10px;color:#c8f27a}#setDlg .sc input{width:84px;border:none;background:transparent;margin:0 2px;padding:3px}.sxb{background:none;border:none;color:#9aa3b5;cursor:pointer;font-size:12px}
#setDlg .dacts{margin:0}.serr{color:#ffb3b3;font-size:13px;margin:0 0 8px}.serr:empty{display:none}.sok{color:#9fd14a}
.btn:disabled{opacity:.55;cursor:wait}.upd{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:6px 0 12px}
.hint-ok{color:#9fd14a;font-size:12px}.hint-new{color:var(--g);font-weight:700;font-size:12px}
#updDlg{max-width:480px}#updBody{white-space:pre-wrap;line-height:1.45}
@media (max-width:900px){.r3{grid-template-columns:1fr}}
@media (max-width:900px){.r1,.r2,.two{grid-template-columns:1fr}}
.seg{max-width:100%;overflow-x:auto}.seg button{white-space:nowrap}
@media (max-width:600px){body{padding:16px}.top{flex-wrap:wrap;gap:12px}h1{font-size:24px}.seg{display:flex}.seg button{flex:1;padding:7px 4px;font-size:12px}.rts{margin-left:0}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div class=top><div class=brand><div class=mascot id=mascot><img id=mascotImg src="static/mascot-idle.webp" width=80 height=80 alt="Angry chip robot inhaling tokens"></div><div><h1>DGX Token Annihilator Dashboard</h1><div class=muted id=sub></div></div></div><div class=acts><button class=btn id=share title="Preview a PNG of your carnage">📸 Share the carnage</button><span class=badge id=conn>Connecting to the extinction feed...</span></div></div>
<div class=fbar><div class=seg id=seg><button data-d=1>24 hours</button><button data-d=7>7 days</button><button data-d=30>30 days</button><button data-d=60>60 days</button><button data-d=90>90 days</button><button data-d=0>All time</button></div><span class=muted id=segSub></span><div class=rts id=rts></div></div>
<div class=countwarn id=countWarn hidden><div class=countwarnbody><b>Counted only at the counting address.</b> A program that talks straight to the model server is invisible here. These servers are not behind a counting address yet:<ul class=countwarnlist id=countWarnList></ul></div><button type=button class="btn xs" id=countWarnX aria-label="Dismiss">✕</button></div>
<div class="row r1">
 <div class=card id=odoCard><h2 id=odoH>Tokens obliterated (all time, forever, no refunds)</h2><div class=odo id=odo></div><div class=words id=odoWords></div><div class=muted id=odoSub></div><div class=muted id=nextMs style="color:#9fd14a"></div>
  <div class=lbl id=rngLbl style="margin-top:14px;color:#9fd14a"></div><div class=grid style="margin-top:6px"><div><div class=lbl>Prompts devoured (input)</div><div class=med id=tin></div></div><div><div class=lbl>Vocabulary purged (output)</div><div class=med id=tout></div></div><div><div class=lbl>Lineages erased (requests)</div><div class=med id=nreq></div></div><div><div class=lbl>Avg extermination speed</div><div class=med id=avg></div></div></div></div>
 <div class=card><h2>Rate of extermination, right now</h2><svg viewBox="0 0 200 120" width=100%><path d="M20 105 A80 80 0 0 1 180 105" stroke="#232833" stroke-width=14 fill=none stroke-linecap=round /><path id=arc d="M20 105 A80 80 0 0 1 180 105" stroke="#76B900" stroke-width=14 fill=none stroke-linecap=round pathLength=100 stroke-dasharray="0 100"/><text x=100 y=92 text-anchor=middle font-size=30 font-weight=700 fill="#76B900" id=tps>0.0</text><text x=100 y=112 text-anchor=middle class=ct style="font-size:11px" id=tpsCap>tokens / sec (live estimate)</text></svg>
  <svg viewBox="0 0 240 40" width=100% height=40 preserveAspectRatio=none><polyline id=spk fill=none stroke="#76B900" stroke-width=1.5 points=""/></svg><div class=muted>last 60 seconds of mayhem</div></div>
 <div class=card id=savCard><h2>Cloud invoices eradicated <span id=savRng style="text-transform:none;letter-spacing:0;color:#9fd14a"></span></h2><div class=big id=sav></div><div class=muted id=savSub></div><div class=kv style="margin-top:10px" id=savList></div><div class=muted style="margin-top:8px">List prices from prices.json. The cloud is in mourning.</div></div>
</div>
<div class="row r2">
 <div class="card now off breathe" id=now><div class=pulse id=pulse></div><h2 id=nowH>Now annihilating</h2>
  <div class=kv><span>Model</span><b id=nm>No model loaded</b><span>Prompt devoured</span><b id=ni>–</b><span>Words unleashed</span><b id=no>–</b><span>Elapsed</span><b id=ne>–</b></div><div class=idle id=idle></div></div>
 <div class=card><h2>Year of mass extinction events</h2><svg id=cal width=100%></svg><div class=legend>Mild <span id=leg></span> Apocalyptic</div></div>
</div>
<div class="row r3">
 <div class="card trip"><h2>Current killing spree</h2><div class=muted id=tripSince></div>
  <div class=grid style="margin-top:10px;grid-template-columns:1fr 1fr"><div><div class=lbl>Tokens slain this spree</div><div class=med id=tripTok></div></div><div><div class=lbl>Victims (requests)</div><div class=med id=tripReq></div></div><div><div class=lbl>Saved this spree</div><div class=med id=tripSav></div></div><div><div class=lbl>Avg slaughter speed</div><div class=med id=tripAvg></div></div></div>
  <button class="btn red" id=tripBtn>☠ End this spree</button>
  <h2 style="margin-top:16px">The mass graves (past sprees)</h2><div class=th id=tripHist></div></div>
 <div class=card><h2>Model leaderboard: apex predators <span id=lbRng style="text-transform:none;letter-spacing:0;color:#9fd14a"></span></h2><div class=chips id=srcs></div><div class=scroll><table id=modT></table></div></div>
</div>
<h3>Trophy case: hall of total eradication (all time) <span id=recN style="color:#9fd14a;text-transform:none;letter-spacing:0"></span></h3><div class=recs id=recs></div>
<h3 class=msh>Extinction events survived <button class=tiny id=msToggle aria-expanded=false aria-controls=msList hidden>View all</button></h3><div class="chips one" id=msList></div>
<div><h3>Daily obliteration ledger <span id=logRng style="text-transform:none;letter-spacing:0;color:#9fd14a"></span></h3><div class=scroll id=ledger><table id=daysT></table></div></div>
<dialog id=tripDlg><form method=dialog><b style="color:var(--g)">End this killing spree?</b><div class=muted style="margin-top:6px">The current spree gets buried in the mass graves and a fresh one begins. All-time totals stay untouched.</div><input id=tripName maxlength=60 placeholder="Name this spree (optional), e.g. Fine-tune round 2"><div style="display:flex;gap:10px;justify-content:flex-end"><button class=btn value=cancel>Never mind</button><button class="btn red" value=ok>Bury it</button></div></form></dialog>
<dialog id=shareDlg><b style="color:var(--g)">Your carnage, ready to share</b><img id=shareImg alt="Share card: tokens obliterated, cloud invoices eradicated and trophies"><div class=dacts><button class=btn id=shareNative hidden>📤 Share</button><button class=btn id=shareCopy hidden>📋 Copy image</button><button class=btn id=shareDl>⬇ Download PNG</button><button class=btn id=shareX>Close</button></div><div class=muted id=shareMsg style="margin-top:8px;text-align:right"></div></dialog>
<div class=ms id=ms hidden><video class=msvid id=msVid muted loop playsinline preload=none poster="static/icon-180.png"><source src="static/splash.mp4" type="video/mp4"></video><div class=msshade></div><canvas id=conf></canvas><div id=orbs></div><div class=msbox><img src="static/icon.webp" class=msg alt=""><div class=mskick id=msKick></div><div class=msbig id=msBig></div><div class=mssub id=msSub></div><button class=btn id=msX>Bask in glory (dismiss)</button></div></div>
<p class=muted>No GPUs were harmed. Entire bloodlines of cloud invoices were. <button class=tiny id=msTest title="Preview the 1 billion celebration (does not count)">🎉 test the party</button></p>
<div class=upd><button class=btn id=updBtn title="Check the official GitHub releases and install a newer one">Update</button><span class=muted id=updHint>checking for updates…</span></div>
<dialog id=updDlg><form method=dialog><b style="color:var(--g)" id=updTitle>Dashboard update</b><div id=updBody style="margin-top:8px"></div><div class=dacts style="margin-top:14px"><button class=btn value=cancel>Close</button><button class=btn id=updGo value=ok hidden>Install</button></div></form></dialog>
<button class="btn gear" id=setBtn title="Settings: counting addresses, ports to leave alone, milestones" aria-label="Settings">⚙</button>
<dialog id=setDlg aria-labelledby=setTitle><div class=sth><b id=setTitle>Settings</b><button type=button class="btn xs" id=setX aria-label="Close settings">✕</button></div><div class=stb id=setScroll><div id=portBox></div><div class=muted style="margin:4px 0 6px">Milestones: when the dashboard throws a party and earns a badge. Changes apply right away and are remembered (saved settings win over <code>MS_*</code> environment variables, which win over the built-in defaults). Use K, M, B and T for thousands, millions, billions and trillions, like <b>5B</b>.</div><div id=setBody></div></div><div class=stf><div class=serr id=setErr role=status></div><div class=dacts><button type=button class="btn red" id=setReset title="Forget saved settings and go back to the defaults">Reset to defaults</button><span><button type=button class=btn id=setCancel>Cancel</button><button type=button class=btn id=setSave>Save</button></span></div></div></dialog>
<div id=tip></div>
<script>
const D=__DATA__;
const $=id=>document.getElementById(id),fmt=n=>Math.round(n||0).toLocaleString('en-US'),esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const IDLE=["The GPU is napping. Somewhere, a cloud invoice sleeps uneasily.","Idle. Sharpening the tensor cores.","No tokens in sight. The silence is deafening (and free).","Waiting for prey. Feed me a prompt on port "+D.port+".","Plotting the next mass extinction event.","Resting between purges. The vocabulary trembles.","Dormant. Ancient token lineages enjoy a brief reprieve."];
let tin=D.tin,tout=D.tout,nreq=D.nreq,evOut=D.ev_out,evS=D.ev_s,est=0,streams=[],idleI=0;
$('sub').textContent="Every token erased here is a token the cloud will never bill you for. Total eradication, locally sourced.";
// odometer: one reel per digit of the shown number (no leading-zero padding, rebuilt whenever the digit count changes,
// up or down, e.g. on a range switch). Reels shrink to fit the card down to ODO_MIN px; from 1e13 (14 digits) up, or when even the
// smallest reels won't fit, it switches to scientific notation (d.ddd × 10^e) whose mantissa reels keep rolling.
const ODO=$('odo'),ODO_MIN=16,ODO_MAX=36,SCI_AT=14;let DIG=0,SCI=0,EXP=0,DH=58,reels=[],odoN=0;
const odoW=(dig,dw)=>dig*(dw+5)+Math.floor((dig-1)/3)*(dw/3+3);   // reel width + border + gap, plus the comma columns
const sciW=dw=>4*(dw+5)+dw/3+3+dw*3.2+dw*1.4;   // 4 mantissa reels + point + "× 10" + exponent
const nDig=n=>String(Math.max(0,Math.floor(n))).length;
function odoBuild(dig,sci,exp){DIG=dig;SCI=sci;EXP=exp;
 const reel='<div class=dig><div>'+[...'0123456789'].map(d=>'<span>'+d+'</span>').join('')+'</div></div>';
 ODO.classList.toggle('sci',!!sci);
 ODO.innerHTML=sci?reel+'<span class=sep>.</span>'+reel+reel+reel+`<span class=x10>×&nbsp;10<sup>${exp}</sup></span>`
  :Array.from({length:dig},(_,i)=>(i&&(dig-i)%3==0?'<span class=sep>,</span>':'')+reel).join('');
 reels=[...ODO.querySelectorAll('.dig>div')]}
function odoFit(n){const avail=(ODO.parentElement.clientWidth-30)||560,dig=nDig(n);
 const fitDw=w=>Math.floor((avail-odoW(dig,0))/(odoW(dig,1)-odoW(dig,0)));
 let sci=dig>=SCI_AT||fitDw()<ODO_MIN,dw;
 if(sci)dw=Math.max(ODO_MIN,Math.min(ODO_MAX,Math.floor((avail-sciW(0))/(sciW(1)-sciW(0)))));else dw=Math.min(ODO_MAX,fitDw());
 DH=Math.round(dw*1.6);ODO.style.setProperty('--dw',dw+'px');ODO.style.setProperty('--dh',DH+'px');
 const exp=sci?dig-1:0;if(dig!=DIG||+sci!=SCI||exp!=EXP||!reels.length)odoBuild(dig,+sci,exp)}
function odoDigits(n){   // the digits the reels show: all of them, or the 4 mantissa digits (truncated, so it never shows more than counted)
 const s=String(Math.max(0,Math.floor(n)));return SCI?s.slice(0,4).padEnd(4,'0'):s}
const WORD=[[1e15,'quadrillion'],[1e12,'trillion'],[1e9,'billion'],[1e6,'million'],[1e3,'thousand']];
function words(n){for(const [v,w] of WORD)if(n>=v)return '≈ '+(n/v).toLocaleString('en-US',{maximumFractionDigits:n/v<10?2:1})+' '+w+' tokens';return ''}
function setOdo(n){n=Math.max(0,Math.floor(n));const prev=odoN;odoN=n;if(nDig(n)!=DIG||!reels.length)odoFit(n);
 const s=odoDigits(n);reels.forEach((r,i)=>r.style.transform=`translateY(${-DH*s[i]}px)`);
 if(SCI&&n!=prev&&reels.length){const l=reels[reels.length-1].parentElement;l.classList.remove('tick');void l.offsetWidth;l.classList.add('tick')}
 $('odoWords').textContent=SCI?fmt(n)+' tokens ('+words(n).slice(2)+')':words(n);ODO.title=fmt(n)+' tokens'}
if(window.ResizeObserver)new ResizeObserver(()=>{if(DIG){odoFit(odoN);setOdo(odoN)}}).observe($('odoCard'));
// calendar
const shades=["#1b1f27","#2a4d0a","#3f7a00","#5a9e00","#76B900"];$('leg').innerHTML=shades.map(s=>`<span class=sw style="background:${s}"></span>`).join('');
const per={};D.days.forEach(([d,a,b])=>per[d]=a+b);
const iso=d=>d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0');
const [ty,tm,td]=D.today.split('-').map(Number),today=new Date(ty,tm-1,td);let start=new Date(today);start.setDate(start.getDate()-364-today.getDay());
const days=[];for(let d=new Date(start);d<=today;d.setDate(d.getDate()+1))days.push({d:new Date(d),t:per[iso(d)]||0});
const T=days[days.length-1];let cutoff='';let mx=Math.max(1,...days.map(x=>x.t)),cal='';
days.forEach((x,i)=>{const c=Math.floor(i/7),r=x.d.getDay();if(r==0&&x.d.getDate()<=7)cal+=`<text x=${30+c*13} y=10 class=ct>${x.d.toLocaleString('en',{month:'short'})}</text>`;cal+=`<rect ${i==days.length-1?'id=today':''} data-i=${i} x=${30+c*13} y=${16+r*13} width=11 height=11 rx=2 />`});
cal+=[[1,'Mon'],[3,'Wed'],[5,'Fri']].map(([r,n])=>`<text x=0 y=${25+r*13} class=ct>${n}</text>`).join('');
const C=$('cal');C.setAttribute('viewBox',`0 0 ${40+Math.ceil(days.length/7)*13} 110`);C.innerHTML=cal;const rects=[...C.querySelectorAll('rect')];
const lvl=t=>!t?0:Math.min(4,1+Math.floor(4*t/mx-1e-9));
function paint(){rects.forEach(r=>{const x=days[r.dataset.i];r.setAttribute('fill',shades[lvl(x.t)]);r.setAttribute('opacity',cutoff&&iso(x.d)<cutoff?.25:1)})}
const tip=$('tip');rects.forEach(r=>{r.onmousemove=e=>{const x=days[r.dataset.i];tip.textContent=x.d.toDateString()+': '+fmt(x.t)+' tokens annihilated';tip.style.display='block';tip.style.left=e.clientX+12+'px';tip.style.top=e.clientY+12+'px'};r.onmouseleave=()=>tip.style.display='none'});
paint();
// tables
function tables(){const DD=cutoff?D.days.filter(x=>x[0]>=cutoff):D.days,dm=Math.max(1,...DD.map(([,a,b])=>a+b));
 $('daysT').innerHTML='<tr class=muted><td>Day</td><td></td><td>In</td><td>Out</td></tr>'+(DD.map(([d,a,b])=>`<tr><td>${d}</td><td class=bar><div style="width:${(100*(a+b)/dm).toFixed(1)}%"></div></td><td>${fmt(a)}</td><td>${fmt(b)}</td></tr>`).join('')||`<tr><td colspan=4 class=muted>The silence before the storm. Nothing in this window. Point a client at the proxy and let the purge begin.</td></tr>`);
}
tables();
const priced=D.prices.filter(p=>p.input_per_mtok!=null&&p.output_per_mtok!=null),hero=priced[0];
$('savSub').textContent=hero?`kept out of ${hero.label}'s pockets ($${hero.input_per_mtok} / $${hero.output_per_mtok} per M)`:'no prices in prices.json';
const cost=(p,i,o)=>i/1e6*p.input_per_mtok+o/1e6*p.output_per_mtok,money=x=>'$'+(x<100?x.toFixed(4):x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}));

// ===== leaderboard, records, trips, milestones, share card =====
let ST=D.st;
const when=ts=>ts?new Date(ts*1000).toLocaleString('en-US',{month:'short',day:'numeric',year:'numeric',hour:'numeric',minute:'2-digit'}):'';
const ago=ts=>{const s=Date.now()/1000-ts;return s<3600?Math.max(1,Math.round(s/60))+' min ago':s<86400?Math.round(s/3600)+' h ago':Math.round(s/86400)+' days ago'};
function renderLB(){const L=ST.leaderboard,md=['🥇','🥈','🥉'],mx=Math.max(1,...L.map(x=>x.tok));
 const have=new Set(ST.sources.map(s=>s.src));
 $('srcs').innerHTML=ST.sources.map(s=>`<span class=chip>${esc(s.label)}: ${fmt(s.tok)} tokens, ${fmt(s.n)} req</span>`).join('')+(ST.sources.length?'':'<span class="chip soon">No sources in this window. The arena is silent.</span>');
 $('modT').innerHTML='<tr class=muted><td>#</td><td>Model</td><td></td><td>Tokens</td><td>Req</td><td>Avg tok/s</td><td>Best tok/s</td><td>Biggest out</td></tr>'+(L.map((x,i)=>`<tr><td class=rk>${md[i]||i+1}</td><td><div class=lbm>${esc(x.model)}</div><div class=lbs>${esc(x.src)} · last seen ${ago(x.last)}</div></td><td class=bar style="width:18%"><div style="width:${(100*x.tok/mx).toFixed(1)}%"></div></td><td>${fmt(x.tok)}</td><td>${fmt(x.n)}</td><td>${x.avg?x.avg.toFixed(1):'–'}</td><td>${x.best?x.best.toFixed(1):'–'}</td><td>${fmt(x.maxout)}</td></tr>`).join('')||'<tr><td colspan=8 class=muted>No apex predators in this window. The arena awaits.</td></tr>')}
function renderRec(){const R=ST.records,got=R.filter(r=>r.value!=null).length;$('recN').textContent=`(${got} of ${R.length} trophies unlocked)`;
 $('recs').innerHTML=R.map(r=>r.value==null?`<div class="rec locked"><div class=ri>🔒</div><div class=rt>${esc(r.title)}</div><div class=rv>???</div><div class=rd>${esc(r.hint||'')}</div></div>`:`<div class=rec><div class=ri>${r.icon}</div><div class=rt>${esc(r.title)}</div><div class=rv>${esc(r.value)}</div><div class=rd>${esc(r.detail||'')}</div><div class=rw>🏆 ${esc(r.ts?when(r.ts):(r.date||''))}</div></div>`).join('')}
function renderTrip(){const t=ST.trip;if(!t)return;$('tripTok').textContent=fmt(t.tin+t.tout);$('tripReq').textContent=fmt(t.n);$('tripSav').textContent=hero?money(cost(hero,t.tin,t.tout)):'–';
 $('tripAvg').textContent=t.ev_s>0?(t.ev_out/t.ev_s).toFixed(1)+' tok/s':'–';
 $('tripSince').textContent='Rampaging since '+when(t.start_ts)+' ('+ago(t.start_ts)+')';
 $('tripHist').innerHTML=ST.trips.map(p=>`<div><span>${esc(p.name||'Unnamed spree')}<span class=muted> · ${new Date(p.start_ts*1000).toLocaleDateString('en-US',{month:'short',day:'numeric'})} to ${new Date(p.end_ts*1000).toLocaleDateString('en-US',{month:'short',day:'numeric'})}</span></span><b style="color:var(--g)">${fmt(p.tin+p.tout)} tok${hero?' · '+money(p.usd):''}</b></div>`).join('')||'<div class=muted>Empty. End a spree to bury it here.</div>'}
function renderRt(){$('rts').innerHTML=(ST.runtimes||[]).filter(r=>r.ok||r.error||r.used&&r.ok===false).map(r=>r.error?`<span class="chip busy" title="${esc(r.error)}">⚠ ${esc(r.label)}: ${esc(r.error)}</span>`
  :`<span class="chip${r.ok?'':' down'}" title="clients use :${r.listen}, forwarded to ${esc(r.up)}">${r.ok?'●':'○'} ${esc(r.label)} :${r.listen}${r.ok?'':' (nobody home)'}</span>`).join('')}
const bigNum=v=>v>=1e9?+(v/1e9).toFixed(1)+' BILLION':v>=1e6?+(v/1e6).toFixed(1)+' MILLION':fmt(v);
function msName(m){return m.kind=='usd'?'$'+fmt(m.value)+' saved':bigNum(m.value).toLowerCase()+' tokens'}
let msOpen=false;
function renderMs(){const all=ST.milestones.filter(m=>m.sched!==false).sort((a,b)=>b.reached_ts-a.reached_ts||b.value-a.value),n=(ST.ms_cfg&&ST.ms_cfg.preview)||6,list=msOpen?all:all.slice(0,n),t=$('msToggle');
 $('msList').className='chips '+(msOpen?'open':'one');
 $('msList').innerHTML=list.map(m=>`<span class=chip title="${esc(when(m.reached_ts))}">${m.kind=='usd'?'💰':m.value>=1e9?'🌋':'🎉'} ${esc(msName(m))}</span>`).join('')||'<span class="chip soon">None yet. First stop: 1 million tokens. Then $100 saved.</span>';
 t.hidden=all.length<=n;t.textContent=msOpen?'Collapse':`View all (${all.length})`;t.setAttribute('aria-expanded',msOpen)}
$('msToggle').onclick=()=>{msOpen=!msOpen;renderMs()}
function msNext(c,cur){let best=Infinity,prev=0;for(const v of c.fixed)if(v>cur&&v<best)best=v;for(const [hi,st] of c.tiers){const v=(Math.floor(Math.max(cur,prev)/st)+1)*st;if(hi==null||v<=hi){if(v<best)best=v;break}prev=hi}return best}
function nextMilestone(){const tok=tin+tout,sv=hero?cost(hero,tin,tout):0,C=ST.ms_cfg;const nt=msNext(C.tok,tok),ns=msNext(C.usd,sv);
 $('nextMs').textContent=`Next party: ${bigNum(nt).toLowerCase()} tokens (${fmt(nt-tok)} to go)`+(hero?` · $${fmt(ns)} saved ($${(ns-sv).toFixed(2)} to go)`:'')}
function countWarnSig(rows){return 'Counted only at the counting address\n'+rows.map(r=>(r.label||'')+' @ '+(r.up||'')+' '+(r.reason||'')).sort().join('\n')}
function renderCountWarn(){const el=$('countWarn'),list=$('countWarnList'),rows=ST.uncounted||[];
 if(!el)return;
 if(!rows.length){el.hidden=true;if(list)list.innerHTML='';return}
 let dismissed=false;try{dismissed=localStorage.getItem('tad.countwarn')===countWarnSig(rows)}catch(_){}
 if(dismissed){el.hidden=true;return}
 if(list)list.innerHTML=rows.map(r=>`<li>${esc(r.label||'Server')} at ${esc(r.up||'?')}${r.reason?' — '+esc(r.reason):''}</li>`).join('');
 el.hidden=false}
function renderAll(){renderLB();renderRec();renderTrip();renderMs();renderRt();renderCountWarn();nextMilestone()}
$('countWarnX')&&($('countWarnX').onclick=()=>{const rows=ST.uncounted||[];try{localStorage.setItem('tad.countwarn',countWarnSig(rows))}catch(_){}$('countWarn').hidden=true});
document.addEventListener('click',e=>{const b=e.target.closest&&e.target.closest('[data-copy]');if(!b)return;const t=b.getAttribute('data-copy'),old=b.textContent;const done=()=>{b.textContent='Copied';setTimeout(()=>{b.textContent=old},1200)};
 const fb=()=>{const i=document.createElement('textarea');i.value=t;document.body.appendChild(i);i.select();try{document.execCommand('copy');done()}catch(_){}i.remove()};
 if(navigator.clipboard&&navigator.clipboard.writeText)navigator.clipboard.writeText(t).then(done).catch(fb);else fb()});
let rT=null,lastR=0;function refreshSoon(){if(rT)return;rT=setTimeout(()=>{rT=null;lastR=Date.now();refreshNow()},Math.max(3000,10000-(Date.now()-lastR)))}
// trip reset
$('tripBtn').onclick=()=>{$('tripName').value='';$('tripDlg').showModal()};
$('tripDlg').onclose=async()=>{if($('tripDlg').returnValue!='ok')return;try{await fetch('api/trip/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:$('tripName').value})});await refreshNow()}catch(_){alert('Reset failed. The gremlin is confused.')}};
// milestone celebrations
const RM=matchMedia('(prefers-reduced-motion: reduce)').matches,Q=[];let showing=false,confId=0,seenMs=new Set(ST.milestones.filter(m=>m.acked).map(m=>m.key));
const TOKL=["The cloud providers have been notified. They are weeping.","Your GPU would like a raise.","Somewhere, a data center invoice just evaporated.","Entire token lineages, erased from the timeline.","Vocabulary purged. The dictionary has filed a missing persons report.","A mass extinction event, and the GPU did not even break a sweat.","Local inference: undefeated. Total eradication confirmed."],USDL=["That money stays in your pocket. The cloud stays hungry.","Treat yourself. Or buy more VRAM. Same thing.","Accountants hate this one weird trick: owning a GPU.","Cloud invoices eradicated down to the last decimal."];
function celebrate(m){if(m.key&&seenMs.has(m.key))return;if(m.key)seenMs.add(m.key);Q.push(m);if(!showing)nextMs()}
const vid=$('msVid');
function nextMs(){confId++;$('conf').getContext('2d').clearRect(0,0,1e5,1e5);const m=Q.shift();if(!m){showing=false;$('ms').hidden=true;$('orbs').innerHTML='';try{vid.pause()}catch(_){}return}showing=true;
 if(!RM){vid.muted=true;const pp=vid.play();if(pp)pp.catch(()=>{})}
 const huge=m.kind=='tok'&&m.value>=1e9&&m.value%1e9==0,mid=m.kind=='tok'&&m.value>=1e8;
 $('ms').className='ms'+(huge?' huge':'');$('msKick').textContent=huge?'⚠️ TOTAL ERADICATION ACHIEVED ⚠️':m.kind=='usd'?'CLOUD INVOICES ERADICATED':'MASS EXTINCTION EVENT';
 $('msBig').textContent=m.kind=='usd'?'$'+fmt(m.value)+' SAVED':bigNum(m.value)+' TOKENS';
 const L=m.kind=='usd'?USDL:TOKL;$('msSub').textContent=(huge?'A BILLION. With a B. Whole lineages of tokens, wiped from history. ':'')+L[Math.floor(Math.random()*L.length)]+(m.test?' (Test run, nothing counted.)':'');
 $('orbs').innerHTML=huge&&!RM?Array.from({length:8},(_,i)=>`<img class=orb src="static/icon.webp" style="--a:${i*45}deg;margin:-35px">`).join(''):'';
 $('ms').hidden=false;$('msX').focus();confetti(huge?700:mid?300:180,huge?14000:6000);
 if(m.key)fetch('api/milestones/ack',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({keys:[m.key,...(m.also||[])]})}).then(refreshSoon).catch(()=>{})}
function confetti(n,ms){if(RM)return;const cv=$('conf'),x=cv.getContext('2d');cv.width=innerWidth;cv.height=innerHeight;const cols=['#76B900','#9fd14a','#ffffff','#3f7a00','#d4ff6b','#ffd400'];
 const P=Array.from({length:n},()=>({x:Math.random()*cv.width,y:-20-Math.random()*cv.height,vx:(Math.random()-.5)*3,vy:2+Math.random()*4,r:Math.random()*6.3,vr:(Math.random()-.5)*.3,s:5+Math.random()*8,c:cols[Math.random()*cols.length|0]}));
 const end=performance.now()+ms,id=confId;
 (function f(t){if(id!==confId)return;x.clearRect(0,0,cv.width,cv.height);const go=t<end;let alive=false;
  for(const p of P){p.x+=p.vx;p.y+=p.vy;p.r+=p.vr;if(p.y>cv.height+20){if(go){p.y=-20;p.x=Math.random()*cv.width}else continue}alive=true;x.save();x.translate(p.x,p.y);x.rotate(p.r);x.fillStyle=p.c;x.fillRect(-p.s/2,-p.s/4,p.s,p.s/2);x.restore()}
  if(alive)requestAnimationFrame(f)})(performance.now())}
$('msX').onclick=e=>{e.stopPropagation();nextMs()};$('ms').onclick=nextMs;addEventListener('keydown',e=>{if(showing&&(e.key=='Escape'||e.key=='Enter'))nextMs()});
$('msTest').onclick=()=>celebrate({kind:'tok',value:1e9,test:true});
// ===== settings window (milestones + badge preview); the server validates and applies changes live
const SG=[['usd','Dollars saved','$'],['tok','Tokens','']];let SF=null;
const pnum=t=>{t=String(t).trim().toLowerCase().replace(/[$,\s_]/g,'');const m=t.match(/^(\d*\.?\d+)([kmbt]?)$/);if(!m)return NaN;const v=+m[1]*({'':1,k:1e3,m:1e6,b:1e9,t:1e12}[m[2]]),r=Math.round(v);return Math.abs(v-r)<=1e-6*Math.max(1,v)?r:NaN};
const snum=v=>v>=1e12&&v%1e12==0?v/1e12+'T':v>=1e9&&v%1e9==0?v/1e9+'B':v>=1e6&&v%1e6==0?v/1e6+'M':v>=1e3&&v%1e3==0?v/1e3+'K':String(v);
function sFrom(s){const f={preview:String(s.preview)};for(const [g] of SG){const t=s[g+'_tiers'],last=t.length?t[t.length-1]:null;f[g]={tiers:t.filter(x=>x[0]!=null).map(x=>[snum(x[0]),snum(x[1])]),open:last&&last[0]==null?snum(last[1]):'',fixed:s[g+'_fixed'].map(snum)}}return f}
function sRender(){$('setBody').innerHTML=SG.map(([g,name,pre])=>`<fieldset class=sg><legend>${name}</legend><div class=sh>Tiers: a milestone every <b>step</b>, up to a <b>limit</b>, then the next tier takes over.</div>`
 +SF[g].tiers.map((t,i)=>`<div class='sr t'>Up to ${pre}<input data-g=${g} data-k=t data-i=${i} data-c=0 value="${esc(t[0])}" aria-label="${name}, tier ${i+1}, up to"> every ${pre}<input data-g=${g} data-k=t data-i=${i} data-c=1 value="${esc(t[1])}" aria-label="${name}, tier ${i+1}, every"><button type=button class="btn xs" data-act=dt data-g=${g} data-i=${i} title="Remove this tier" aria-label="Remove tier ${i+1}">✕</button></div>`).join('')
 +`<div class='sr o'>After that (no upper limit), every ${pre}<input data-g=${g} data-k=o value="${esc(SF[g].open)}" placeholder="never" aria-label="${name}, after the last tier, every"></div><button type=button class="btn xs" data-act=at data-g=${g}>+ Add tier</button>`
 +`<div class=sh style="margin-top:12px">Extra one-off milestones</div><div class=sx>`+SF[g].fixed.map((v,i)=>`<span class=sc>${pre}<input data-g=${g} data-k=f data-i=${i} value="${esc(v)}" aria-label="${name}, one-off value ${i+1}"><button type=button class=sxb data-act=df data-g=${g} data-i=${i} aria-label="Remove one-off value ${i+1}">✕</button></span>`).join('')+`<button type=button class="btn xs" data-act=af data-g=${g}>+ Add value</button></div></fieldset>`).join('')
 +`<fieldset class=sg><legend>Badges</legend><div class=sr>Show the latest <input data-k=p value="${esc(SF.preview)}" style="width:60px" aria-label="Badges shown when collapsed"> badges when "Extinction events survived" is collapsed</div></fieldset>`;sCheck()}
function sBuild(){const out={},bad=new Set();let err='';const fail=(m,el)=>{if(!err)err=m;if(el)bad.add(el)};
 for(const [g,name] of SG){const tiers=[];let prev=0;
  SF[g].tiers.forEach((t,i)=>{if(!t[0].trim()&&!t[1].trim())return;const lim=pnum(t[0]),st=pnum(t[1]);
   if(!(lim>0))fail(name+': tier '+(i+1)+' needs a whole-number limit above 0',[g,'t',i,0]);else if(!(st>0))fail(name+': tier '+(i+1)+' needs a whole-number step above 0',[g,'t',i,1]);
   else if(lim<st)fail(name+': tier '+(i+1)+' limit must be at least its step',[g,'t',i,0]);else if(lim<=prev)fail(name+': limits must go up from tier to tier',[g,'t',i,0]);else{tiers.push([lim,st]);prev=lim}});
  if(SF[g].open.trim()){const st=pnum(SF[g].open);if(!(st>0))fail(name+': the step after the last tier must be a whole number above 0',[g,'o']);else tiers.push([null,st])}
  const fx=[];SF[g].fixed.forEach((v,i)=>{if(!v.trim())return;const n=pnum(v);if(!(n>0))fail(name+': one-off values must be whole numbers above 0',[g,'f',i]);else fx.push(n)});
  out[g+'_tiers']=tiers;out[g+'_fixed']=[...new Set(fx)].sort((a,b)=>a-b)}
 const pv=Number(SF.preview);if(!Number.isInteger(pv)||pv<1||pv>50)fail('Badge preview must be a whole number from 1 to 50',['p']);out.preview=pv;return{out,err,bad}}
function sCheck(){if(!SF)return;const {err,bad}=sBuild();$('setErr').className='serr';$('setErr').textContent=err;$('setSave').disabled=!!err;
 $('setBody').querySelectorAll('input').forEach(el=>{const d=el.dataset,k=d.k=='t'?[d.g,'t',+d.i,+d.c]:d.k=='o'?[d.g,'o']:d.k=='f'?[d.g,'f',+d.i]:['p'];el.setAttribute('aria-invalid',[...bad].some(b=>b.join()==k.join()))})}
function sLoad(r){SF=sFrom(r.settings);sRender();pLoad(r)}
let PF=null,portTimer=null;
function pLoad(r){const p=r.ports||{auto:true,ignore:[],manual:[],listen:{},servers:[]};PF={auto:!!p.auto,ignore:(p.ignore||[]).join(', '),
 manual:(p.manual||[]).map(m=>({name:m.name||'',host:m.host||'127.0.0.1',port:m.port!=null?String(m.port):'',listen:m.listen?String(m.listen):''})),
 overs:Object.entries(p.listen||{}).map(([up,listen])=>({up:String(up),listen:String(listen)})),servers:p.servers||[]};pRender()}
function pServers(){const box=$('portServers');if(!box||!PF)return;box.innerHTML=(PF.servers||[]).map(s=>{const addr=s.counting?`<b>${esc(s.counting)}</b> <button type=button class="btn xs" data-copy="${esc(s.counting)}">Copy</button>`:(s.detail?esc(s.detail):'no counting address');
 return `<div class=prow><b>${esc(s.label||s.src||'Server')}</b><span>server port ${esc(s.upstream_port!=null?s.upstream_port:(s.up||''))}</span><span>${addr}</span>${s.detail?`<span>${esc(s.detail)}</span>`:''}${s.error?`<span class=busy>${esc(s.error)}</span>`:''}</div>`}).join('')||'<div class=sh>None yet. A model server on this machine shows up here within a few seconds.</div>'}
function pRender(){if(!PF)return;$('portBox').innerHTML=`<fieldset class=sg><legend>Ports</legend>
<p class=sh style="font-size:13px;color:#ffe0b0">Programs are counted only when they use the <b>counting address</b>. The model server keeps its own port. This page only reads <code>/v1/models</code> and, when a server publishes one, its token counter. It never sends a prompt and never takes the server's port. Traffic sent straight to a server that publishes a counter is still counted, without counting the counting address twice.</p>
<label class=sr><input type=checkbox id=portAuto ${PF.auto?'checked':''}> Look for model servers on this machine</label>
<div class=sh>Found servers</div><div id=portServers></div>
<div class=sh>Ports to leave alone</div>
<input id=portIgnore class=wide value="${esc(PF.ignore)}" aria-label="Ports to leave alone" placeholder="3000, 8001">
<div class=sh>Comma-separated. Ollama (11434) and this dashboard are already skipped, and so is every counting port this page opens. Add any other app, for example <b>3000</b> or <b>8001</b>.</div>
<div class=sh>Add a server by hand</div>`+PF.manual.map((m,i)=>`<div class='sr t'><input data-p=name data-i=${i} value="${esc(m.name)}" placeholder="vllm" aria-label="Server name ${i+1}"><input data-p=host data-i=${i} value="${esc(m.host)}" placeholder="127.0.0.1" aria-label="Server host ${i+1}"><input data-p=port data-i=${i} value="${esc(m.port)}" placeholder="server port" aria-label="Server port ${i+1}"><input data-p=listen data-i=${i} value="${esc(m.listen)}" placeholder="counting port" aria-label="Counting port ${i+1}"><button type=button class="btn xs" data-pact=dm data-i=${i} aria-label="Remove server ${i+1}">✕</button></div>`).join('')
+`<button type=button class="btn xs" data-pact=am>+ Add server</button>
<div class=sh>Prefer a counting port</div>`+PF.overs.map((o,i)=>`<div class='sr t'>Server port <input data-p=oup data-i=${i} value="${esc(o.up)}" aria-label="Override server port ${i+1}"> uses counting port <input data-p=olis data-i=${i} value="${esc(o.listen)}" aria-label="Override counting port ${i+1}"><button type=button class="btn xs" data-pact=do data-i=${i} aria-label="Remove override ${i+1}">✕</button></div>`).join('')
+`<button type=button class="btn xs" data-pact=ao>+ Add override</button></fieldset>`;pServers()}
function pBuild(){const ignore=PF.ignore.split(/[^0-9]+/).filter(Boolean).map(n=>Number(n));const manual=[];
 for(const m of PF.manual){if(!String(m.port).trim())continue;
  const item={name:(m.name||'openai').trim().toLowerCase()||'openai',host:(m.host||'127.0.0.1').trim()||'127.0.0.1',port:Number(m.port)};
  if(String(m.listen).trim())item.listen=Number(m.listen);manual.push(item)}
 const listen={};for(const o of PF.overs){if(!String(o.up).trim()||!String(o.listen).trim())continue;listen[String(Number(o.up))]=Number(o.listen)}
 return {auto:!!PF.auto,ignore,manual,listen}}
async function sGet(){const r=await fetch('api/settings',{cache:'no-store'});if(!r.ok)throw 0;return r.json()}
async function sPost(b){const r=await fetch('api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});let j={};try{j=await r.json()}catch(_){}return{ok:r.ok&&j.ok,j}}
// keep the window inside the *visible* viewport (mobile browser toolbars show and hide) and freeze the page behind it
let sY=0,sLocked=false;
function sFit(){const v=window.visualViewport;$('setDlg').style.setProperty('--sh',Math.round(v?v.height:innerHeight)+'px')}
function sLock(){if(sLocked)return;sLocked=true;sY=scrollY;const b=document.body.style;b.position='fixed';b.top=-sY+'px';b.left=b.right='0';b.width='100%';document.documentElement.classList.add('setlock');sFit();
 addEventListener('resize',sFit);if(window.visualViewport){visualViewport.addEventListener('resize',sFit);visualViewport.addEventListener('scroll',sFit)}}
function sUnlock(){if(!sLocked)return;sLocked=false;const b=document.body.style;b.position=b.top=b.left=b.right=b.width='';document.documentElement.classList.remove('setlock');
 removeEventListener('resize',sFit);if(window.visualViewport){visualViewport.removeEventListener('resize',sFit);visualViewport.removeEventListener('scroll',sFit)}scrollTo(0,sY)}
function portWatch(on){clearInterval(portTimer);portTimer=null;if(!on)return;portTimer=setInterval(async()=>{try{const r=await sGet();if(PF&&r.ports){PF.servers=r.ports.servers||[];pServers()}}catch(_){}},5000)}
$('setDlg').addEventListener('close',()=>{sUnlock();portWatch(false)});
$('setBtn').onclick=async()=>{try{sLoad(await sGet());sLock();$('setDlg').showModal();$('setScroll').scrollTop=0;portWatch(true)}catch(_){sUnlock();alert('Could not load the settings.')}};
$('setCancel').onclick=()=>$('setDlg').close();$('setX').onclick=()=>$('setDlg').close();
$('portBox').addEventListener('input',e=>{if(!PF)return;const t=e.target,d=t.dataset;if(t.id=='portAuto'){PF.auto=t.checked;return}if(t.id=='portIgnore'){PF.ignore=t.value;return}if(!d.p)return;const row=d.p.startsWith('o')?PF.overs:PF.manual;const key=d.p=='oup'?'up':d.p=='olis'?'listen':d.p;if(row[+d.i])row[+d.i][key]=t.value});
$('portBox').addEventListener('click',e=>{const b=e.target.closest('[data-pact]');if(!b||!PF)return;const i=+b.dataset.i;
 if(b.dataset.pact=='dm')PF.manual.splice(i,1);else if(b.dataset.pact=='am')PF.manual.push({name:'',host:'127.0.0.1',port:'',listen:''});
 else if(b.dataset.pact=='do')PF.overs.splice(i,1);else if(b.dataset.pact=='ao')PF.overs.push({up:'',listen:''});pRender()});
$('setBody').addEventListener('input',e=>{const d=e.target.dataset,v=e.target.value;if(!d.k||!SF)return;if(d.k=='t')SF[d.g].tiers[+d.i][+d.c]=v;else if(d.k=='o')SF[d.g].open=v;else if(d.k=='f')SF[d.g].fixed[+d.i]=v;else if(d.k=='p')SF.preview=v;sCheck()});
$('setBody').addEventListener('click',e=>{const b=e.target.closest('[data-act]');if(!b)return;const d=b.dataset,g=d.g;
 if(d.act=='dt')SF[g].tiers.splice(+d.i,1);else if(d.act=='df')SF[g].fixed.splice(+d.i,1);else if(d.act=='at')SF[g].tiers.push(['','']);else if(d.act=='af')SF[g].fixed.push('');
 sRender();if(d.act=='at'||d.act=='af'){const l=[...$('setBody').querySelectorAll(`input[data-g=${g}][data-k=${d.act=='at'?'t':'f'}]`)];const el=d.act=='at'?l[l.length-2]:l[l.length-1];if(el)el.focus()}});
$('setSave').onclick=async()=>{const {out,err}=sBuild();if(err||!PF)return;$('setSave').disabled=true;
 try{const {ok,j}=await sPost({settings:out,ports:pBuild()});if(ok){$('setDlg').close();await refreshNow()}else{$('setErr').className='serr';$('setErr').textContent=Object.values(j.errors||{}).join(' ')||'The dashboard refused those settings.'}}catch(_){$('setErr').textContent='Could not save. Is the dashboard still running?'}$('setSave').disabled=false};
$('setReset').onclick=async()=>{try{const {ok,j}=await sPost({reset:true});if(ok){sLoad(j);await refreshNow();$('setErr').className='serr sok';$('setErr').textContent='Back to the defaults. Saved settings cleared.'}}catch(_){$('setErr').textContent='Could not reset.'}};

// milestones reached while nobody was watching: never replay a backlog. At most ONE party, for the most recent one crossed
// (on the current schedule), and every unseen milestone is marked seen either way
{const p=ST.milestones.filter(m=>!m.acked),s=p.filter(m=>m.sched!==false);if(p.length){const keys=p.map(m=>m.key);
 if(s.length){const top=s.reduce((a,b)=>(b.reached_ts>a.reached_ts||(b.reached_ts==a.reached_ts&&b.value>a.value))?b:a);celebrate({...top,also:keys})}
 else fetch('api/milestones/ack',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({keys})}).then(refreshSoon).catch(()=>{});
 keys.forEach(k=>seenMs.add(k))}}
// share card
function fitText(x,t,w){if(x.measureText(t).width<=w)return t;while(t.length>1&&x.measureText(t+'…').width>w)t=t.slice(0,-1);return t+'…'}
$('share').onclick=async()=>{const W=1200,H=630,cv=document.createElement('canvas');cv.width=W;cv.height=H;const x=cv.getContext('2d'),G='#76B900',SF='system-ui,sans-serif';
 x.fillStyle='#0b0d10';x.fillRect(0,0,W,H);const g=x.createRadialGradient(150,100,10,150,100,700);g.addColorStop(0,'rgba(118,185,0,.28)');g.addColorStop(1,'rgba(118,185,0,0)');x.fillStyle=g;x.fillRect(0,0,W,H);
 x.strokeStyle=G;x.lineWidth=6;x.strokeRect(16,16,W-32,H-32);
 const img=new Image();img.src='static/icon-180.png';try{await img.decode();x.drawImage(img,52,44,120,120)}catch(_){}
 x.fillStyle=G;x.font='800 46px '+SF;x.fillText('DGX Token Annihilator',196,98);x.fillStyle='#9aa3b5';x.font='24px '+SF;x.fillText('Local mass extinction report · '+new Date().toLocaleDateString('en-US',{month:'long',day:'numeric',year:'numeric'}),196,138);
 x.font='600 20px '+SF;x.fillText('TOKENS OBLITERATED',56,228);x.fillStyle=G;let fs=84;do x.font=`800 ${fs}px ui-monospace,Menlo,monospace`;while(x.measureText(fmt(tin+tout)).width>600&&(fs-=4)>30);x.fillText(fmt(tin+tout),56,310);
 x.fillStyle='#9aa3b5';x.font='600 20px '+SF;x.fillText(fitText(x,'CLOUD INVOICES ERADICATED'+(hero?' (vs '+hero.label.toUpperCase()+')':''),600),56,370);x.fillStyle=G;x.font='800 54px '+SF;x.fillText(hero?money(cost(hero,tin,tout)):'–',56,428);
 const L=ST.leaderboard[0];x.fillStyle='#c9ced8';x.font='22px '+SF;
 [['Lineages erased',fmt(nreq)],['Avg speed',evS>0?(evOut/evS).toFixed(1)+' tok/s':'–'],['Top model',L?L.model:'–']].forEach(([a,b],i)=>{x.fillStyle='#9aa3b5';x.fillText(a,56,488+i*36);x.fillStyle=G;x.font='700 22px '+SF;x.fillText(fitText(x,b,330),300,488+i*36);x.font='22px '+SF});
 x.fillStyle='#9aa3b5';x.font='600 20px '+SF;x.fillText('TROPHY CASE',700,228);
 ST.records.filter(r=>r.value!=null).slice(0,6).forEach((r,i)=>{const y=270+i*52;x.font='26px '+SF;x.fillText(r.icon,700,y);x.fillStyle='#9aa3b5';x.font='16px '+SF;x.fillText(r.title.toUpperCase(),745,y-8);x.fillStyle=G;x.font='700 22px '+SF;x.fillText(fitText(x,r.value,380),745,y+16);x.fillStyle='#9aa3b5'});
 x.fillStyle='#6b7285';x.font='italic 18px '+SF;x.fillText('No GPUs were harmed. Entire bloodlines of cloud invoices were.',56,H-40);
 cv.toBlob(showShare,'image/png')};
// share preview: look first, then download / copy / native share (copy + share need https or localhost)
let shareBlob=null,shareUrl='';const shareName=()=>'token-carnage-'+D.today+'.png';
function showShare(b){shareBlob=b;if(shareUrl)URL.revokeObjectURL(shareUrl);shareUrl=URL.createObjectURL(b);$('shareImg').src=shareUrl;$('shareMsg').textContent='';
 const file=new File([b],shareName(),{type:'image/png'});
 $('shareNative').hidden=!(navigator.canShare&&navigator.canShare({files:[file]}));$('shareCopy').hidden=!(navigator.clipboard&&window.ClipboardItem);
 $('shareDlg').showModal()}
$('shareDl').onclick=()=>{const a=document.createElement('a');a.href=shareUrl;a.download=shareName();document.body.appendChild(a);a.click();a.remove()};
$('shareCopy').onclick=async()=>{try{await navigator.clipboard.write([new ClipboardItem({'image/png':shareBlob})]);$('shareMsg').textContent='Copied. Paste it somewhere the cloud can see it.'}catch(_){$('shareMsg').textContent='The clipboard refused. Download it instead.'}};
$('shareNative').onclick=async()=>{try{await navigator.share({files:[new File([shareBlob],shareName(),{type:'image/png'})],title:'Token carnage report'})}catch(_){}};
$('shareX').onclick=()=>$('shareDlg').close();$('shareDlg').onclick=e=>{if(e.target==$('shareDlg'))$('shareDlg').close()};
// ===== time filter (24h/7/30/60/90/all). The odometer follows the window (live increments land in RG); trophies stay all-time. =====
let RG=ST.rng,rDays=+(localStorage.getItem('tad.range')||0);
const RNAME=d=>d==1?'last 24 hours':d?'last '+d+' days':'all time';
function setRange(d,fetchIt){rDays=d;localStorage.setItem('tad.range',d);
 document.querySelectorAll('#seg button').forEach(b=>b.classList.toggle('on',+b.dataset.d==d));
 if(d){const c=new Date(today);c.setDate(c.getDate()-(d==1?1:d-1));cutoff=iso(c)}else cutoff='';   // rolling 24h touches yesterday too
 $('odoH').textContent=d?'Tokens obliterated ('+RNAME(d)+', no refunds)':'Tokens obliterated (all time, forever, no refunds)';
 $('rngLbl').textContent='In the '+RNAME(d)+':';['savRng','lbRng','logRng'].forEach(i=>$(i).textContent='('+RNAME(d)+')');
 $('segSub').textContent=d?'Showing the '+RNAME(d)+'. The trophies never forget.':'Showing everything since the first drop of blood.';
 paint();tables();draw();if(fetchIt)refreshNow()}
async function refreshNow(){try{ST=await(await fetch('api/stats?days='+rDays,{cache:'no-store'})).json();RG=ST.rng;renderAll();draw()}catch(_){}}
document.querySelectorAll('#seg button').forEach(b=>b.onclick=()=>setRange(+b.dataset.d,true));
renderAll();setRange(rDays,rDays!=0);
// state from SSE
let curTps=0,hist=Array(60).fill(0),secOut=0,prevEst=0,arr=[],primed=false,prevGout=0,gprimed=false,metered=new Set();   // primed/gprimed: false until the first SSE message after (re)connect sets the baseline   // arr: [start, end, tokens] for the gauge
const WIN=25000,T0=performance.now(),TAU=4;let seeded=false;   // needle = 25 s running average of aggregate output tok/s (finished + in-flight running, when the engine exposes it). The sparkline plots that same smoothed series.
// Header robot: one image. The idle still is frame 0 of the animated webp. Swap only when the state changes, so an SSE tick does not restart the loop.
const MASCOT_IDLE='static/mascot-idle.webp',MASCOT_ANIM='static/mascot-inhale.webp';
let mascotOn=false,mascotHold=0;
function mascotShow(anim){
 const cur=$('mascotImg'),src=anim?MASCOT_ANIM:MASCOT_IDLE;
 if(!anim){if(cur.getAttribute('src')!==src)cur.src=src;return}
 const next=cur.cloneNode(false);next.src=src;cur.replaceWith(next)}   // a new element restarts the webp at frame 0; the bytes were preloaded
function mascotPlay(){
 if(matchMedia('(prefers-reduced-motion: reduce)').matches){mascotIdle(true);return}
 if(mascotHold){clearTimeout(mascotHold);mascotHold=0}
 if(mascotOn)return   // already inhaling: an SSE tick must not restart the loop
 mascotOn=true;mascotShow(true)}
function mascotIdle(now){
 const go=()=>{mascotHold=0;mascotOn=false;mascotShow(false)};
 if(now){if(mascotHold){clearTimeout(mascotHold);mascotHold=0}go();return}
 if(!mascotOn||mascotHold)return;   // one grace timer; later empty ticks must not keep postponing it
 mascotHold=setTimeout(go,1500)}
function mascotSync(){
 if(matchMedia('(prefers-reduced-motion: reduce)').matches){mascotIdle(true);return}
 streams.length?mascotPlay():mascotIdle(false)}
function onMsg(m){streams=m.streams||[];
 if(Array.isArray(m.metered))metered=new Set(m.metered);
 const t=performance.now();
 // gout is the running total of generation-counter deltas across every engine that publishes one.
 // first value after (re)connect is a baseline only, same as out_est, so a mid-spree refresh does not spike the needle.
 if(m.gout!=null){const dg=gprimed?Math.max(0,m.gout-prevGout):0;gprimed=true;prevGout=m.gout;if(dg){arr.push([t,t,dg]);secOut+=dg}}
 for(const f of (m.done||[])){tin+=f.in;tout+=f.out;nreq++;if(f.eval_s&&f.out){evOut+=f.out;evS+=f.eval_s;RG.ev_out+=f.out;RG.ev_s+=f.eval_s}RG.tin+=f.in;RG.tout+=f.out;RG.nreq++;T.t+=f.in+f.out;
  const dd=D.days.find(x=>x[0]==D.today);if(dd){dd[1]+=f.in;dd[2]+=f.out}else D.days.unshift([D.today,f.in,f.out]);
  if(ST.trip){ST.trip.tin+=f.in;ST.trip.tout+=f.out;ST.trip.n++;if(f.eval_s&&f.out){ST.trip.ev_out+=f.out;ST.trip.ev_s+=f.eval_s}}
  for(const k of (f.ms||[]))celebrate(k);
  // non-streamed requests (aider, most /v1 clients) show out_est 0 the whole time, so their tokens only exist here:
  // count whatever the stream estimate did not already deliver as an arrival, or the gauge reads 0 while the total climbs
  // spread them over the request's own duration (start to finish) instead of one spike at completion
  // skip when this source is already in the generation-counter total, or the same tokens would count twice
  if(primed&&!metered.has(f.src)){const r=Math.max(0,(f.out||0)-(f.est||0));if(r){arr.push([t-Math.max(0,f.dur||0)*1000,t,r]);secOut+=r}}
  showDone(f)}
 if(m.done&&m.done.length){tables();renderTrip();nextMilestone();refreshSoon();if(T.t>mx){mx=T.t;paint()}}
 // out_est counts proxy SSE events, not tokens, and is already inside gout for metered engines
 const e=streams.reduce((a,s)=>metered.has(s.src)?a:a+s.out_est,0),de=primed?Math.max(0,e-prevEst):0;primed=true;secOut+=de;   // the first message carries every token the open streams produced BEFORE this page connected; counting it as a 3 s arrival spiked the gauge (80 then settling at 30)
 if(de){arr.push([t,t,de])}prevEst=streams.some(s=>!metered.has(s.src))?e:0;est=streams.reduce((a,s)=>a+(s.out_est||0),0);
 if(streams.length){const s=streams[streams.length-1];$('now').classList.remove('off','breathe');$('nowH').textContent=streams.length>1?`Now annihilating (${streams.length} at once!)`:'Now annihilating';$('nm').innerHTML=esc(s.name||s.model||'unknown model')+(s.src?` <span class=lbs>on ${esc(s.src)}</span>`:'');$('ni').textContent='counting...';$('no').textContent=s.wait?'waiting for the full answer...':'~'+fmt(s.out_est);$('ne').textContent=s.elapsed.toFixed(1)+' s';$('idle').textContent=''}
 const cap=streams.length?`tokens / sec · ${streams.length} in flight`:'tokens / sec (live estimate)';if($('tpsCap')&&$('tpsCap').textContent!==cap)$('tpsCap').textContent=cap;
 draw();mascotSync()}
var doneShown=false;
function idleModel(){const m=(ST&&ST.models_now)||{names:[],src:'none'},n=m.names||[];return n.length?esc(n.join(' · '))+` <span class=lbs>${m.src==='last'?'last used':'loaded'}</span>`:'No model loaded'}
function showDone(f){doneShown=true;$('nowH').textContent='Last annihilation complete';$('nm').innerHTML=esc(f.name||f.model||'unknown model')+(f.src?` <span class=lbs>on ${esc(f.src)}</span>`:'');$('ni').textContent=fmt(f.in);$('no').textContent=fmt(f.out);$('ne').textContent=f.dur.toFixed(1)+' s';
 if(!matchMedia('(prefers-reduced-motion: reduce)').matches&&!document.hidden){const c=$('now'),p=$('pulse');p.classList.remove('go');void p.offsetWidth;p.classList.add('go');for(let i=0;i<14;i++){const s=document.createElement('i');s.className='spark';const a=i/14*6.28;s.style.left='85%';s.style.top='50%';s.style.setProperty('--dx',Math.cos(a)*60+'px');s.style.setProperty('--dy',Math.sin(a)*40+'px');c.appendChild(s);setTimeout(()=>s.remove(),850)}}}
function draw(){const live=streams.length>0,total=(rDays?RG.tin+RG.tout:tin+tout)+est;setOdo(total);   // window total + live increments (RG ticks on every finished request); all time = lifetime count
 $('odoSub').textContent=live?`including ~${fmt(est)} in flight (estimate until the stream finishes)`:'exact counts, straight from your inference backends';
 $('tin').textContent=fmt(RG.tin);$('tout').textContent=fmt(RG.tout);$('nreq').textContent=fmt(RG.nreq);$('avg').textContent=RG.ev_s>0?(RG.ev_out/RG.ev_s).toFixed(1)+' tok/s':'–';
 if(hero)$('sav').textContent=money(cost(hero,RG.tin,RG.tout));
 $('savList').innerHTML=D.prices.slice(1).map(p=>`<span>vs ${esc(p.label)}</span><b>${p.input_per_mtok==null?'n/a':money(cost(p,RG.tin,RG.tout))}</b>`).join('');
 const tr=$('today');tr.setAttribute('fill',shades[lvl(T.t+est)]);tr.style.filter=`drop-shadow(0 0 ${live?6:3}px #76B900)`;
 $('odoCard').classList.toggle('breathe',!live);$('savCard').classList.toggle('breathe',!live);
 if(!live){$('now').classList.add('off','breathe');if(!doneShown)$('nm').innerHTML=idleModel();if(!$('idle').textContent)$('idle').textContent=IDLE[idleI++%IDLE.length]}}
// animation loop: only gauge easing + sparkline; paused when hidden
let last=performance.now(),lastSec=last,running=!document.hidden;
// tokens inside [t-WIN, t]: each entry counts the share of its [start,end] span that falls in the window (instant ones count whole)
// the window never reaches back before page load (T0), so nothing from before the tab opened counts
function winTok(a,t,lo){let n=0;for(const[s,e,r]of a){if(e<=lo)continue;n+=e>s?r*Math.max(0,Math.min(e,t)-Math.max(s,lo))/(e-s):r}return n}
function frame(t){if(!running)return;const gap=(t-last)/1000,dt=Math.min(.2,gap);last=t;
 // tokens/sec over the REAL elapsed time: rAF can be throttled to well under 1 fps, so a "1 s" bucket may span many seconds
 if(t-lastSec>=1000){const el=(t-lastSec)/1000;lastSec=t;hist.push(curTps);hist.shift();secOut=0;const m=Math.max(1,...hist);$('spk').setAttribute('points',hist.map((v,i)=>`${i*4},${38-v/m*34}`).join(' '))}
 // Rate over a trailing wall-clock window, not the last 1 s bucket or "is a stream open right now": SSE ticks land unevenly
 // in buckets and back-to-back requests leave brief no-stream gaps, which made the target flip to 0 and back (the sweep).
 arr=arr.filter(x=>x[1]>t-WIN);   // finish times are not in order (a long request can end after a short one), so filter instead of shift
 const lo=Math.max(t-WIN,T0),target=winTok(arr,t,lo)/(Math.max(Math.min(5000,WIN),t-lo)/1000);   // divide by the real window, never by a tiny time since load
 if(!seeded&&target>0){seeded=true;curTps=target}   // seed the smoothing from the first real windowed value
 const k=gap>2?1:Math.min(1,dt/TAU);   // ~6 s easing on top of the window evens out batch completions   // after a long stall, snap instead of sweeping
 const n=curTps+(target-curTps)*k;
 curTps=Math.abs(n)<.05?0:n;   // always advance the eased value: gating this on a per-frame step >.05 froze the gauge at ~1-2 tok/s when idle on fast displays (step = curTps*dt*3 drops under .05)
 const tx=curTps.toFixed(1);if($('tps').textContent!==tx){$('tps').textContent=tx;$('arc').setAttribute('stroke-dasharray',Math.min(100,curTps)+' 100')}   // touch the DOM only when the shown value changes
 requestAnimationFrame(frame)}
document.addEventListener('visibilitychange',()=>{running=!document.hidden;if(running){last=lastSec=performance.now();secOut=0;requestAnimationFrame(frame)}});   // drop tokens counted while hidden from the sparkline bucket; the gauge window is wall-clock, so it shows the real current rate
setInterval(()=>{if(!streams.length&&!document.hidden)$('idle').textContent=IDLE[idleI++%IDLE.length]},20000);
setInterval(()=>{if(!document.hidden)refreshNow()},60000);   // keeps runtime chips and "last seen" honest when idle
// SSE with 60s full-refresh fallback
let fb=null;function connect(){const es=new EventSource('events');
 es.onopen=()=>{primed=false;gprimed=false;$('conn').textContent='Live: extinction feed connected';$('conn').classList.remove('off');if(fb){clearTimeout(fb);fb=null}};
 es.onmessage=e=>{try{onMsg(JSON.parse(e.data))}catch(_){}};
 es.onerror=()=>{$('conn').textContent='Feed lost. Refreshing every 60s like a caveman';$('conn').classList.add('off');mascotIdle(true);if(!fb)fb=setTimeout(()=>location.reload(),60000)}}
if(window.EventSource)connect();else setTimeout(()=>location.reload(),60000);
// Update: one check when the page opens, and again only if you click Update. Nothing polls GitHub after that.
let UPD=null,updMode='ask',boot0=D.boot;
function ss(op,k,v){try{return sessionStorage[op].call(sessionStorage,k,v)}catch(_){return null}}
function paintUpd(){const h=$('updHint'),u=UPD||{},just=ss('getItem','tad.updated');
 if(u.state=='up_to_date'){if(just)ss('removeItem','tad.updated');h.className='hint-ok';h.textContent=(just&&just===u.current?'updated · ':'')+'up to date'+(u.current?' · v'+u.current:'')}
 else if(u.state=='update_available'){h.className='hint-new';h.textContent='update available'+(u.dirty&&u.dirty.length?' · local edits':' · v'+u.latest)}
 else if(u.state=='no_release'){h.className='muted';h.textContent='no release found'+(u.current?' · v'+u.current:'')}
 else{h.className='muted';h.textContent='could not check for updates'}}
async function checkUpd(){try{UPD=await(await fetch('api/update',{cache:'no-store'})).json()}catch(_){UPD={state:'error',message:'Could not reach the dashboard.'}}paintUpd()}
function updText(u){
 if(u.state=='no_release')return 'No release found'+(u.current?' (this install is v'+u.current+')':'')+'. Nothing changes until a release is published on GitHub.';
 if(u.state=='up_to_date')return u.message||'This install is already on the latest release.';
 if(u.state=='update_available'&&u.dirty&&u.dirty.length)return 'v'+u.latest+' is available'+(u.current?' (you have v'+u.current+')':'')+', but this install has local edits, so nothing will be overwritten: '+u.dirty.join(', ');
 if(u.state=='update_available')return `Current version: ${u.current?'v'+u.current:'unknown'}
Latest release: v${u.latest}

Install that release? Only this dashboard is updated. Your saved stats stay. Ollama, llama.cpp, vLLM and SGLang are left alone.`;
 return u.message||'Could not check for updates.'}
async function waitBoot(){for(let i=0;i<40;i++){await new Promise(r=>setTimeout(r,1000));try{const s=await(await fetch('api/update',{cache:'no-store'})).json();if(s.boot&&s.boot!==boot0){location.reload();return true}}catch(_){}}return false}
$('updBtn').onclick=async()=>{
 $('updBtn').disabled=true;await checkUpd();$('updBtn').disabled=false;const u=UPD||{};updMode='ask';
 const go=u.state=='update_available'&&!(u.dirty&&u.dirty.length);
 $('updTitle').textContent=go?'Install v'+u.latest+'?':'Dashboard update';$('updBody').textContent=updText(u);
 $('updGo').hidden=!go;if(go)$('updGo').textContent='Install v'+u.latest;$('updDlg').showModal()};
$('updDlg').onclose=async()=>{
 if(updMode!=='ask'||$('updDlg').returnValue!=='ok')return;
 updMode='run';$('updGo').hidden=true;$('updBtn').disabled=true;$('updHint').className='muted';$('updHint').textContent='updating…';
 let j=null;try{j=await(await fetch('api/update',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirm:true})})).json()}catch(_){j=null}
 if(j&&j.ok&&(j.restart=='systemd'||j.restart=='reexec')){if(j.version)ss('setItem','tad.updated',j.version);$('updHint').textContent='restarting the dashboard…';if(!await waitBoot())$('updHint').textContent='the new version is installed, but the dashboard did not come back. Start it again yourself.';$('updBtn').disabled=false;return}
 if(!j){$('updHint').textContent='waiting for the dashboard…';if(await waitBoot())return;j={ok:false,message:'The update did not finish, and the dashboard never came back with a new start.'}}
 $('updBtn').disabled=false;
 if(j.ok)$('updHint').className='hint-new',$('updHint').textContent='updated · restart required';
 else if(j.state=='dirty')$('updHint').textContent='update available · local edits';
 else if(j.state=='blocked')$('updHint').textContent='not updated · local commits';
 else $('updHint').textContent='update failed';
 updMode='done';$('updTitle').textContent=j.ok?'Update complete':'Update stopped';$('updBody').textContent=j.message||'The update did not finish.';setTimeout(()=>$('updDlg').showModal(),0)};
checkUpd();
draw();requestAnimationFrame(frame);
</script></body></html>"""

# --- llama.cpp: read llama-server's own log. Never connects to the server, never writes the file.
# LLAMA_LOG unset -> ~/pixpilot/run/server.log. LLAMA_LOG empty -> off (the automatic :8081 proxy returns).
# A missing file or directory is normal and does nothing. llama-server does not have to be running.
#
# Counts come from the slot timing lines llama-server prints when a request finishes (info log, the default).
# Sample the parser was built from (llama.cpp server-context.cpp print_timings / release, plus a real server log):
#   0.00.018.151 I srv    load_model: loading model '/models/Qwen3.6-27B-Q4_K_M.gguf'
#   1482.46.938.685 I slot print_timing: id  3 | task 232040 | prompt eval time =     897.72 ms /   467 tokens ( ... )
#   1482.46.938.692 I slot print_timing: id  3 | task 232040 |        eval time =   24572.14 ms /   189 tokens ( ... )
#   1482.46.938.693 I slot print_timing: id  3 | task 232040 |       total time =   25469.85 ms /   656 tokens
#   1482.46.940.473 I slot      release: id  3 | task 232040 | stop processing: n_tokens = 28639, truncated = 0
# Prompt tokens are the "prompt eval" count (tokens actually processed). Output tokens are the "eval" count.
# The release line's n_tokens is the slot context size, not the request, so it is not used as the prompt.
# Lines may carry a clock prefix (minutes.seconds.millis.micros), ANSI colour, or a harness prefix.
# "generation eval time = ... / N runs" (older servers) is accepted too. ---
DEFAULT_LLAMA_LOG = os.path.expanduser(os.path.join("~", "pixpilot", "run", "server.log"))

def resolve_llama_log(value=None, present=None):
    """Unset uses the pixpilot default. An explicit empty value turns the tail off."""
    if present is None:
        present = "LLAMA_LOG" in os.environ
        value = os.environ.get("LLAMA_LOG", "")
    if not present:
        return DEFAULT_LLAMA_LOG
    return os.path.expanduser(value or "")

LLAMA_LOG = resolve_llama_log()
LLAMA_POLL_S = int(os.environ.get("LLAMA_POLL_S", 15))
LLAMA_READ_MAX = int(os.environ.get("LLAMA_READ_MAX", 2000000))   # bytes of new log per pass; the rest waits
LLAMA_LINE_MAX = 1048576
LLAMA_BEHIND = [False]   # more unread bytes after this pass; the loop comes back quickly
_LLAMA_KEEP = ("lo", "rel", "sess", "model", "pe_ms", "pe_n", "ev_ms", "ev_n", "tot_ms", "tot_n", "n_tok")
_ANSI = re.compile(rb"\x1b\[[0-9;]*[A-Za-z]")
_LL_T = re.compile(rb"(\d+)\.(\d{2})\.(\d{3})\.(\d{3})(?:\s|$)")
LL_PE = re.compile(rb"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
LL_EV = re.compile(rb"(?<!prompt )(?:generation )?eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)")
LL_TOT = re.compile(rb"total time\s*=\s*([\d.]+) ms(?:\s*/\s*(\d+) tokens)?")
LL_REL = re.compile(rb"stop processing:\s*n_tokens\s*=\s*(\d+)")
LL_LOAD = re.compile(rb"loading model '([^']+)'")
LL_LOAD2 = re.compile(rb"loading model (\S+\.gguf)", re.IGNORECASE)

def _ll_ensure(c):
    c.execute("""CREATE TABLE IF NOT EXISTS llama_state(
        path TEXT PRIMARY KEY, ino INTEGER, off INTEGER, gen INTEGER DEFAULT 0,
        dev INTEGER, model TEXT, mark TEXT, pend TEXT)""")
    have = {r[1] for r in c.execute("PRAGMA table_info(llama_state)")}
    for name, decl in (("gen", "INTEGER DEFAULT 0"), ("dev", "INTEGER"), ("model", "TEXT"), ("mark", "TEXT"), ("pend", "TEXT")):
        if name not in have:
            c.execute("ALTER TABLE llama_state ADD COLUMN %s %s" % (name, decl))

def _ll_load(path):
    with lock:
        c = db(); _ll_ensure(c)
        r = c.execute("SELECT ino, off, gen, dev, model, mark, pend FROM llama_state WHERE path=?", (path,)).fetchone()
        c.close()
    if not r:
        return {"ino": None, "off": 0, "gen": 0, "dev": None, "model": None, "mark": None, "pend": {}}
    pend = {}
    if r[6]:
        try:
            loaded = json.loads(r[6])
            if isinstance(loaded, dict):
                pend = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
        except Exception:
            pend = {}
    return {"ino": r[0], "off": r[1] or 0, "gen": r[2] or 0, "dev": r[3], "model": r[4], "mark": r[5], "pend": pend}

def _ll_save(path, ino, off, gen, dev, model, mark, pend):
    clean = {}
    for k, item in list(pend.items())[:200]:
        if isinstance(item, dict):
            clean[str(k)] = {kk: item[kk] for kk in _LLAMA_KEEP if kk in item}
    with lock:
        c = db(); _ll_ensure(c)
        c.execute("INSERT OR REPLACE INTO llama_state(path,ino,off,gen,dev,model,mark,pend) VALUES(?,?,?,?,?,?,?,?)",
                  (path, ino, off, gen, dev, model, mark, json.dumps(clean)))
        c.commit(); c.close()

def _llama_text(line):
    """Drop ANSI colour and, if the line is JSON, keep the message llama-server was logging."""
    line = _ANSI.sub(b"", line).strip()
    if line.startswith(b"{"):
        try:
            obj = json.loads(line.decode("utf-8", "replace"))
        except Exception:
            obj = None
        if isinstance(obj, dict):
            msg = obj.get("msg")
            if msg is None:
                msg = obj.get("message") or ""
            if not isinstance(msg, str):
                msg = str(msg)
            tid = obj.get("id_task", obj.get("task_id"))
            if tid is not None and "task " not in msg and "id_task=" not in msg:
                msg = "task %s | %s" % (tid, msg)
            line = msg.encode("utf-8", "replace")
    return line

def _llama_rel(text):
    """llama.cpp clock: minutes.seconds.millis.micros since the server started. None if this line has none."""
    m = _LL_T.search(text)
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6

def _llama_model_name(raw):
    name = raw.decode("utf-8", "replace").strip().strip("'\"")
    name = name.replace("\\", "/").split("/")[-1]
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    return name or None

def _task_id(text):
    m = re.search(rb"\btask (\d+)", text) or re.search(rb"id_task=(\d+)", text)
    return m.group(1).decode() if m else None

def _read_only(path, off, want):
    """Read bytes at off. O_RDONLY so a bug here cannot truncate the server's log. want is a positive size."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.lseek(fd, off, os.SEEK_SET)
        blob = b""
        while len(blob) < want:
            chunk = os.read(fd, min(65536, want - len(blob)))
            if not chunk:
                break
            blob += chunk
        if b"\n" not in blob and len(blob) < LLAMA_LINE_MAX:
            while b"\n" not in blob and len(blob) < LLAMA_LINE_MAX:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                blob += chunk
        return blob
    finally:
        os.close(fd)

def _tail_rel(path, size):
    if size <= 0:
        return None
    try:
        tail = _read_only(path, max(0, size - 16384), min(size, 16384))
    except OSError:
        return None
    last = None
    for line in tail.splitlines():
        rel = _llama_rel(_llama_text(line))
        if rel is not None:
            last = rel
    return last

def _mark_ok(path, off, mark):
    """False only when we could read the bytes before off and they are not the ones we saved.
    A changed prefix means the file was replaced in place (copytruncate) even if it is already longer than off."""
    if not mark or off <= 0:
        return True
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return True
    try:
        start = max(0, off - 32)
        os.lseek(fd, start, os.SEEK_SET)
        got = os.read(fd, off - start)
    except OSError:
        return True
    finally:
        os.close(fd)
    return got.hex() == mark

def _rotated_file(path, ino, dev):
    """logrotate's rename leaves the old inode beside the new file (server.log.1). None if it is already gone."""
    directory = os.path.dirname(path) or "."
    base = os.path.basename(path)
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    here = os.path.abspath(path)
    for name in names:
        if name != base and not name.startswith(base + "."):
            continue
        cand = os.path.join(directory, name)
        if os.path.abspath(cand) == here:
            continue
        try:
            st = os.stat(cand)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_ino == ino and (dev is None or st.st_dev == dev):
            return cand, st
    return None

def _dedupe(ino, gen, lo):
    # gen 0 keeps the old key (llamacpp:inode:offset) so a dashboard upgrade does not count the same lines again.
    if gen:
        return "llamacpp:%d:%d:%d" % (ino, gen, lo)
    return "llamacpp:%d:%d" % (ino, lo)

def _llama_ready(item):
    return "ev_n" in item and ("tot_ms" in item or "n_tok" in item)

def _llama_row(item, ino, gen, st, end_rel, anchors):
    ev_n = int(item["ev_n"])
    ev_ms = float(item.get("ev_ms") or 0.0)
    if "pe_n" in item:
        inp = int(item["pe_n"])
    elif "tot_n" in item:
        inp = max(0, int(item["tot_n"]) - ev_n)
    elif "n_tok" in item:
        inp = max(0, int(item["n_tok"]) - ev_n)
    else:
        inp = 0
    if inp <= 0 and ev_n <= 0:
        return None
    rel = item.get("rel")
    if anchors:
        s = int(item.get("sess") or 0)
        ts = (anchors[s] if s < len(anchors) else anchors[-1]) + (rel or 0)
    elif rel is not None and end_rel is not None and rel <= end_rel + 1:
        ts = st.st_mtime - end_rel + rel
    else:
        ts = st.st_mtime
    dur = float(item["tot_ms"]) / 1000.0 if "tot_ms" in item else None
    return {"ts": min(ts, time.time()), "model": item.get("model") or os.environ.get("LLAMA_MODEL", "llama.cpp"),
            "inp": inp, "out": ev_n, "dur": dur, "eval_s": ev_ms / 1000.0, "lo": int(item["lo"]),
            "dedupe": _dedupe(ino, gen, int(item["lo"]))}

def _parse_llama(data, base, pend, model, ino, gen, st, end_rel, anchors):
    if not model:
        model = os.environ.get("LLAMA_MODEL", "llama.cpp")
    rows, pos, sess, seen_load, prev_rel, nlines = [], 0, 0, False, None, 0
    for raw in data.splitlines(keepends=True):
        lo = base + pos
        pos += len(raw)
        nlines += 1
        if nlines % 5000 == 0:
            time.sleep(0.01)
        text = _llama_text(raw)
        if not text:
            continue
        try:
            rel = _llama_rel(text)
            if rel is not None and prev_rel is not None and rel + 1 < prev_rel:
                sess += 1
            if rel is not None:
                prev_rel = rel
            lm = LL_LOAD.search(text) or LL_LOAD2.search(text)
            if lm:
                name = _llama_model_name(lm.group(1))
                if name:
                    model = name
                if seen_load:
                    sess += 1
                seen_load = True
                continue
            pe, ev, tot, reln = LL_PE.search(text), LL_EV.search(text), LL_TOT.search(text), LL_REL.search(text)
            if not (pe or ev or tot or reln):
                continue
            tid = _task_id(text)
            if not tid:
                continue
            item = pend.get(tid)
            if item is None:
                item = {"lo": lo, "rel": rel, "sess": sess, "model": model}
                pend[tid] = item
            elif rel is not None:
                item["rel"] = rel
            if pe:
                item["pe_ms"], item["pe_n"] = float(pe.group(1)), int(pe.group(2))
            elif ev:
                item["ev_ms"], item["ev_n"] = float(ev.group(1)), int(ev.group(2))
            elif tot:
                item["tot_ms"] = float(tot.group(1))
                if tot.group(2) is not None:
                    item["tot_n"] = int(tot.group(2))
            elif reln:
                item["n_tok"] = int(reln.group(1))
            if _llama_ready(item):
                row = _llama_row(item, ino, gen, st, end_rel, anchors)
                pend.pop(tid, None)
                if row:
                    rows.append(row)
        except ValueError:
            continue
    if len(pend) > 200:
        for k in sorted(pend, key=lambda i: pend[i].get("lo") or 0)[:len(pend) - 200]:
            pend.pop(k, None)
    return rows, pend, model

def _publish_fresh(fin):
    """Hand only just-finished requests to the live gauge. A catch-up of an old run stays in the database."""
    now = time.time()
    fresh = [x for x in fin if x["ts"] >= now - 120]
    if not fresh:
        return
    with LIVE_LOCK:
        for x in fresh[-20:]:
            live_bump()
            DONE.append((LIVE_VER[0], {"model": x["model"], "endpoint": "llama-server", "in": x["in"], "out": x["out"],
                                       "dur": x["dur"], "eval_s": x["eval_s"], "src": "llamacpp", "ms": x["ms"]}))
        del DONE[:-20]

def _llama_consume(logical, read_path, st, state, cap, anchors):
    """Read one chunk of read_path and remember it under logical (the path LLAMA_LOG names)."""
    ino, off, gen = state["ino"], state["off"] or 0, state["gen"] or 0
    dev, model, mark, pend = state["dev"], state["model"], state["mark"], dict(state["pend"] or {})
    if ino is None:
        ino, dev = st.st_ino, st.st_dev
    rewritten = ino == st.st_ino and off > st.st_size
    if not rewritten and ino == st.st_ino and off > 0 and not _mark_ok(read_path, off, mark):
        rewritten = True
    if rewritten:
        gen, off, pend, mark = gen + 1, 0, {}, None
    if off > st.st_size:
        off = 0
    if st.st_size <= off:
        _ll_save(logical, ino, off, gen, dev, model, mark, pend)
        LLAMA_BEHIND[0] = False
        return 0, model
    want = st.st_size - off if not cap else min(st.st_size - off, cap)
    try:
        blob = _read_only(read_path, off, max(1, want))
    except OSError:
        LLAMA_BEHIND[0] = False
        return 0, model
    end = blob.rfind(b"\n") + 1
    if end <= 0:
        if len(blob) >= LLAMA_LINE_MAX:
            off += len(blob)
            _ll_save(logical, st.st_ino, off, gen, st.st_dev, model, None, {})
            LLAMA_BEHIND[0] = off < st.st_size
        else:
            LLAMA_BEHIND[0] = False
        return 0, model
    data = blob[:end]
    new_off = off + end
    end_rel = _tail_rel(read_path, st.st_size)
    rows, pend, model = _parse_llama(data, off, pend, model, st.st_ino, gen, st, end_rel, anchors)
    fin, n = [], 0
    for r in rows:
        ms = log_row(ts=r["ts"], model=r["model"], endpoint="llama-server", inp=r["inp"], out=r["out"], dur=r["dur"],
                     eval_s=r["eval_s"], status=200, source="llamacpp", dedupe=r["dedupe"])
        n += 1
        fin.append({"ts": r["ts"], "model": r["model"], "in": r["inp"], "out": r["out"], "dur": round(r["dur"] or 0, 2),
                    "eval_s": r["eval_s"], "ms": ms})
    _ll_save(logical, st.st_ino, new_off, gen, st.st_dev, model, data[-32:].hex(), pend)
    if not anchors:
        _publish_fresh(fin)
    LLAMA_BEHIND[0] = new_off < st.st_size
    if n:
        print("llama.cpp: logged %d request(s) from %s" % (n, logical), flush=True)
    return n, model

def llama_scan(path=None, anchors=None, limit=None):
    """Read new llama-server log lines and record one row per finished request.

    Read only. Missing file, missing directory, or a directory at the path: return 0.
    limit is the max new bytes this call reads (0 = the whole new region). anchors: optional epoch
    seconds of each server start, for --llama-backfill; otherwise the file mtime and the log clock are used.
    """
    LLAMA_BEHIND[0] = False
    path = os.path.expanduser(path or LLAMA_LOG or "")
    if not path:
        return 0
    try:
        st = os.stat(path)
    except OSError:
        return 0
    if not stat.S_ISREG(st.st_mode):
        return 0
    state = _ll_load(path)
    cap = LLAMA_READ_MAX if limit is None else int(limit)
    if cap < 0:
        cap = 0
    n, model = 0, state.get("model")
    rotated = state["ino"] is not None and (state["ino"] != st.st_ino or (state["dev"] is not None and state["dev"] != st.st_dev))
    if rotated:
        found = _rotated_file(path, state["ino"], state["dev"])
        if found and state["off"] < found[1].st_size:
            n, model = _llama_consume(path, found[0], found[1], state, cap, anchors)
            if LLAMA_BEHIND[0]:
                return n
        try:
            st = os.stat(path)
        except OSError:
            return n
        if not stat.S_ISREG(st.st_mode):
            return n
        state = {"ino": None, "off": 0, "gen": 0, "dev": None, "model": model, "mark": None, "pend": {}}
    got, _model = _llama_consume(path, path, st, state, cap, anchors)
    return n + got

def llama_loop():
    while True:
        try:
            llama_scan()
        except Exception as e:
            print("llama scan error:", e, file=sys.stderr)
            LLAMA_BEHIND[0] = False
        time.sleep(0.2 if LLAMA_BEHIND[0] else max(1, LLAMA_POLL_S))

def llama_backfill():
    """One-shot import of everything already in LLAMA_LOG. Optional LLAMA_STARTS: comma-separated epoch
    seconds of each server start in the file, for exact timestamps (else inferred from the file mtime)."""
    anchors = [float(x) for x in os.environ.get("LLAMA_STARTS", "").split(",") if x.strip()] or None
    n = 0
    for _ in range(10000):
        n += llama_scan(anchors=anchors, limit=8000000)   # bounded so a huge log cannot be loaded at once
        if not LLAMA_BEHIND[0]:
            break
    print("llama rows logged:", n)


# --- self-update -------------------------------------------------------------------------------
# One official repo, one release tag, this folder only. The browser cannot choose the git URL or
# the tag: we read the latest GitHub release ourselves and then check that same tag with git
# ls-remote on the public repository. A failed checkout is put back from refs/backup/token-annihilator-prev.
# Ollama, llama.cpp, vLLM and every other service are never restarted.
OFFICIAL_REPO = "SaltShaker87/token-annihilation-dashboard"
OFFICIAL_GIT = "https://github.com/SaltShaker87/token-annihilation-dashboard.git"
RELEASES_URL = "https://api.github.com/repos/%s/releases/latest" % OFFICIAL_REPO
RESTART_DELAY = 0.6
UNIT_OK = re.compile(r"^[A-Za-z0-9_.@:-]+$")
DASH_SERVER = None
_RESTART = {"go": False, "code": None}
BOOT_ID = "%d-%d" % (os.getpid(), time.time_ns())
TAG_OK = re.compile(r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
VER_OK = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
SHA_OK = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
UPDATE_LOCK = threading.Lock()
_GIT_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE", "GIT_PREFIX", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")

def ver_tuple(s):
    m = VER_OK.match((s or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None

def read_version():
    try:
        with open(os.path.join(HOME, "VERSION"), encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""

def _short(err):
    lines = str(err).strip().splitlines()
    return (lines[-1] if lines else "unknown error")[:240]

def git_cmd(args, timeout=60):
    """git, pinned to this install. Hooks and inherited GIT_DIR cannot point the command elsewhere."""
    root = os.path.realpath(HOME)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for k in _GIT_ENV_DROP:
        env.pop(k, None)
    return subprocess.run(["git", "-C", root, "-c", "core.hooksPath=/dev/null", *args],
                          capture_output=True, text=True, errors="replace", timeout=timeout, env=env)

def git_ok(args, timeout=60):
    p = git_cmd(args, timeout)
    if p.returncode != 0:
        raise RuntimeError(_short(p.stderr or p.stdout or "git failed"))
    return (p.stdout or "").strip()

def local_modifications():
    p = git_cmd(["rev-parse", "--is-inside-work-tree"])
    if p.returncode != 0 or (p.stdout or "").strip() != "true":
        raise RuntimeError("not a git checkout")
    # Tracked edits only. Untracked files (logs, local helper scripts) are never touched by a
    # checkout unless the release adds the same path; untracked_collisions() checks that case.
    p = git_cmd(["status", "--porcelain", "--untracked-files=no"])
    if p.returncode != 0:
        raise RuntimeError(_short(p.stderr or p.stdout or "git status failed"))
    return [ln[3:].strip() for ln in (p.stdout or "").splitlines() if len(ln) >= 4]

def untracked_collisions(commit):
    """Untracked, non-ignored files whose path the target commit tracks, so a checkout would replace them."""
    p = git_cmd(["ls-files", "--others", "--exclude-standard", "-z"])
    if p.returncode != 0:
        raise RuntimeError(_short(p.stderr or p.stdout or "git ls-files failed"))
    mine = set(x for x in (p.stdout or "").split("\0") if x)
    if not mine:
        return []
    theirs = set(x for x in git_ok(["ls-tree", "-r", "-z", "--name-only", commit]).split("\0") if x)
    return sorted(mine & theirs)

def fetch_latest():
    """Latest published release, or None when GitHub has no release yet. Drafts and pre-releases are skipped by this API."""
    req = urllib.request.Request(RELEASES_URL, headers={"User-Agent": "token-annihilation-dashboard", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read(65536).decode())
    except urllib.error.HTTPError as e:
        try:
            if e.code == 404:
                return None
            raise RuntimeError("GitHub returned HTTP %s" % e.code)
        finally:
            e.close()
    except Exception as e:
        raise RuntimeError(type(e).__name__)
    if not isinstance(data, dict):
        raise RuntimeError("GitHub returned an unexpected response")
    tag = str(data.get("tag_name") or "").strip()
    # Download links and target branches in this payload are ignored on purpose.
    if len(tag) > 48 or not TAG_OK.match(tag):
        raise RuntimeError("latest release tag %s is not vX.Y.Z" % (tag[:40] or "empty"))
    return {"tag": tag, "version": tag[1:]}

def update_status():
    cur = read_version()
    out = {"ok": True, "current": cur or None, "latest": None, "tag": None, "state": "error", "boot": BOOT_ID,
           "dirty": [], "restart": None, "message": ""}
    try:
        out["dirty"] = local_modifications()
    except Exception as e:
        out["ok"] = False
        msg = _short(e)
        out["message"] = "This install is not a git checkout, so it cannot update itself." if "not a git checkout" in msg else "Could not inspect the install (%s)." % msg
        return out
    try:
        rel = fetch_latest()
    except Exception as e:
        out["ok"] = False
        out["message"] = "Could not check GitHub for a release (%s)." % _short(e)
        return out
    if rel is None:
        out["state"] = "no_release"
        out["message"] = "No release found." + ((" This install is v%s." % cur) if cur else "")
        return out
    out["latest"], out["tag"] = rel["version"], rel["tag"]
    cv, lv = ver_tuple(cur), ver_tuple(rel["version"])
    if lv is None:
        out["ok"] = False
        out["message"] = "The latest release tag could not be read."
        return out
    if cv is not None and cv >= lv:
        out["state"] = "up_to_date"
        out["message"] = "v%s is the latest release." % cur if cv == lv else "v%s is newer than the latest release v%s." % (cur, rel["version"])
        return out
    out["state"] = "update_available"
    out["message"] = "v%s is available (this install is %s)." % (rel["version"], "v%s" % cur if cv else "an unknown version")
    return out

def ls_remote_tag(tag):
    p = git_cmd(["ls-remote", OFFICIAL_GIT, "refs/tags/" + tag], timeout=30)
    if p.returncode != 0:
        raise RuntimeError(_short(p.stderr or "could not read the official tag"))
    want = "refs/tags/" + tag
    for line in (p.stdout or "").splitlines():
        sha, _, ref = line.partition("\t")
        if ref.strip() == want and SHA_OK.match(sha.strip()):
            return sha.strip()
    raise RuntimeError("official repository has no tag %s" % tag)

def restore_commit(old, git_dir):
    if not SHA_OK.match(old or ""):
        raise RuntimeError("backup commit id is not usable")
    err = None
    for attempt in (1, 2):
        try:
            git_ok(["reset", "--hard", old], timeout=60)
            head = git_ok(["rev-parse", "--verify", "HEAD"])
            if head != old:
                raise RuntimeError("restore landed on %s" % head[:12])
            return
        except Exception as e:
            err = e
            lockp = os.path.join(git_dir, "index.lock")
            if attempt == 1 and os.path.isfile(lockp):
                try: os.remove(lockp)
                except OSError: pass
                continue
            break
    raise RuntimeError(err)

def verify_tree(version):
    got, want = ver_tuple(read_version()), ver_tuple(version)
    if not want or got != want:
        raise RuntimeError("VERSION file is %s, release is %s" % (read_version() or "missing", version))
    src = os.path.join(HOME, "token_annihilator.py")
    if not os.path.isfile(src):
        raise RuntimeError("token_annihilator.py is missing from the release")
    try:
        with open(src, encoding="utf-8") as f:
            ast.parse(f.read())
    except SyntaxError as e:
        raise RuntimeError("token_annihilator.py has a syntax error on line %s" % (e.lineno or "?"))
    except Exception as e:
        raise RuntimeError("token_annihilator.py could not be read (%s)" % _short(e))

def _apply_update():
    if os.path.realpath(HOME) == "/":
        return {"ok": False, "state": "error", "restart": None, "message": "Refusing to update the root folder."}
    if not os.path.isfile(os.path.join(HOME, "token_annihilator.py")):
        return {"ok": False, "state": "error", "restart": None, "message": "This folder has no token_annihilator.py, so it was left alone."}
    st = update_status()
    if st["state"] == "no_release":
        return dict(st, ok=False, restart=None)
    if st["state"] == "up_to_date":
        return dict(st, ok=True, restart=None)
    if st["state"] != "update_available":
        return dict(st, ok=False, restart=None)
    if st["dirty"]:
        files = ", ".join(st["dirty"][:8]) + ("" if len(st["dirty"]) <= 8 else " (+%d more)" % (len(st["dirty"]) - 8))
        return {"ok": False, "state": "dirty", "dirty": st["dirty"], "restart": None, "current": st["current"], "latest": st["latest"], "tag": st["tag"],
                "message": "Not updated. This install has local edits that an update would overwrite: %s." % files}
    tag, ver = st["tag"], st["latest"]
    if not tag or len(tag) > 48 or not TAG_OK.match(tag):
        return {"ok": False, "state": "error", "restart": None, "message": "Refusing an unrecognised release tag."}
    old = git_ok(["rev-parse", "--verify", "HEAD"])
    if not SHA_OK.match(old):
        return {"ok": False, "state": "error", "restart": None, "message": "The current commit id could not be saved, so nothing was changed."}
    git_dir = os.path.realpath(git_ok(["rev-parse", "--absolute-git-dir"]))
    git_ok(["update-ref", "refs/backup/token-annihilator-prev", old])
    try:
        git_ok(["fetch", "--quiet", OFFICIAL_GIT, "+refs/tags/%s:refs/tags/%s" % (tag, tag)], timeout=90)
        if git_ok(["rev-parse", "--verify", "refs/tags/" + tag]) != ls_remote_tag(tag):
            raise RuntimeError("the downloaded tag does not match the official repository")
        peeled = git_ok(["rev-parse", "--verify", "refs/tags/%s^{commit}" % tag])
        if not SHA_OK.match(peeled):
            raise RuntimeError("release commit id was not a commit")
    except Exception as e:
        return {"ok": False, "state": "error", "restart": None, "current": st["current"], "latest": ver, "tag": tag,
                "message": "Update did not start (%s). The installed files were not changed." % _short(e)}
    anc = git_cmd(["merge-base", "--is-ancestor", old, peeled])
    if anc.returncode == 1:
        return {"ok": False, "state": "blocked", "restart": None, "current": st["current"], "latest": ver, "tag": tag,
                "message": "Not updated. This install has commits that are not in %s, so those commits were left as they are." % tag}
    if anc.returncode != 0:
        return {"ok": False, "state": "error", "restart": None, "current": st["current"], "latest": ver, "tag": tag,
                "message": "Not updated. Could not compare this install with %s (%s)." % (tag, _short(anc.stderr or anc.stdout))}
    clash = untracked_collisions(peeled)
    if clash:
        return {"ok": False, "state": "dirty", "dirty": clash, "restart": None, "current": st["current"], "latest": ver, "tag": tag,
                "message": "Not updated. %s adds files that already exist here untracked and would be overwritten: %s." % (tag, ", ".join(clash[:8]))}
    if local_modifications():
        return {"ok": False, "state": "dirty", "dirty": local_modifications(), "restart": None, "current": st["current"], "latest": ver, "tag": tag,
                "message": "Not updated. Files changed while the release was downloading, so nothing was switched over."}
    try:
        git_ok(["checkout", "--detach", "--quiet", "refs/tags/" + tag])
        if os.path.realpath(git_ok(["rev-parse", "--absolute-git-dir"])) != git_dir:
            raise RuntimeError("git directory changed during the update")
        verify_tree(ver)
        if git_ok(["rev-parse", "--verify", "HEAD"]) != peeled:
            raise RuntimeError("checkout did not land on the release")
    except Exception as e:
        try:
            restore_commit(old, git_dir)
        except Exception as e2:
            return {"ok": False, "state": "error", "restart": None, "previous": old,
                    "message": "Update to %s failed (%s), and putting the previous version back also failed (%s). The backup ref is refs/backup/token-annihilator-prev." % (tag, _short(e), _short(e2))}
        return {"ok": False, "state": "error", "restart": None, "current": read_version() or None, "previous": old,
                "message": "Could not switch to %s (%s). The previous version was put back." % (tag, _short(e))}
    mode = restart_plan()
    msg = "Updated to v%s." % ver
    if mode in ("systemd", "reexec"):
        msg += " Restarting the dashboard."
    else:
        msg += " The new files are in place, but the dashboard could not restart itself. Start it again yourself."
    return {"ok": True, "state": "updated", "version": ver, "tag": tag, "previous": old, "current": ver, "restart": mode, "boot": BOOT_ID, "message": msg}

def apply_update():
    """Install the latest official release. Takes no tag and no URL; anything the browser sent is ignored."""
    if not UPDATE_LOCK.acquire(blocking=False):
        res = {"ok": False, "state": "error", "restart": None, "message": "An update is already running."}
        print("update:", res["message"], flush=True)
        return res
    try:
        try: res = _apply_update()
        except Exception as e:
            res = {"ok": False, "state": "error", "restart": None, "message": "Update failed (%s)." % _short(e)}
    finally:
        UPDATE_LOCK.release()
    if res.get("state") not in ("up_to_date", "no_release"):
        print("update:", res.get("message"), flush=True)
    return res

def origin_ok(headers):
    """POST /api/update is accepted only from a page served by this dashboard (basic CSRF)."""
    try:
        origin = (headers.get("Origin") or "").strip()
        host = (headers.get("Host") or "").strip()
        site = headers.get("Sec-Fetch-Site")
    except Exception:
        return False
    if not origin or not host or any(ord(c) < 33 for c in origin + host):
        return False
    scheme, sep, rest = origin.partition("://")
    if sep != "://" or scheme not in ("http", "https") or rest != host:
        return False
    if site is not None and str(site).strip().lower() != "same-origin":
        return False
    return True

def begin_update(body, headers):
    if not origin_ok(headers):
        print("update: rejected a request that did not come from the dashboard page", flush=True)
        return 403, {"ok": False, "state": "forbidden", "message": "Update requests are only accepted from this dashboard page."}
    if not isinstance(body, dict) or body.get("confirm") is not True:
        return 400, {"ok": False, "state": "confirm", "message": "Confirm the update in the dashboard before it will install a release."}
    return 200, apply_update()

def unit_from_cgroup(text):
    """App unit name from /proc/self/cgroup, ignoring the user@ slice itself."""
    found = None
    for line in (text or "").splitlines():
        for part in line.replace("\\", "/").split("/"):
            part = part.strip()
            if not part.endswith(".service"):
                continue
            name = part[:-len(".service")]
            if name.startswith("user@"):
                continue
            found = name
    if found and UNIT_OK.match(found):
        return found
    return None

def exit_code_from_show(text, pid, invocation_id):
    """How to exit so this user service's Restart= will start us again. None means it will not."""
    if not invocation_id:
        return None
    info = {}
    for line in (text or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    if info.get("ActiveState") != "active" or info.get("MainPID") != str(pid):
        return None
    mode = info.get("Restart") or "no"
    if mode in ("always", "on-success"):
        return 0   # a clean exit is enough, and it does not look like a crash
    if mode == "on-failure":
        return 1
    return None

def systemd_exit_code():
    if not os.environ.get("INVOCATION_ID"):
        return None
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            unit = unit_from_cgroup(f.read())
    except OSError:
        return None
    if not unit:
        return None
    try:
        p = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MainPID", "-p", "Restart", "-p", "ActiveState"],
                           capture_output=True, text=True, errors="replace", timeout=5)
        text = p.stdout if p.returncode == 0 else ""
    except Exception:
        return None
    return exit_code_from_show(text, os.getpid(), os.environ.get("INVOCATION_ID"))

def restart_plan():
    """systemd: exit and let Restart= start the new code. Otherwise reload this process in place."""
    if systemd_exit_code() is not None:
        return "systemd"
    if sys.executable:
        return "reexec"
    return "manual"

def cloexec_all():
    """Listening sockets must not survive a reload, or the new process cannot bind the same ports."""
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        names = [str(i) for i in range(3, 256)]
    for name in names:
        try:
            fd = int(name)
        except ValueError:
            continue
        if fd < 3:
            continue
        try:
            flags = fcntl.fcntl(fd, fcntl.F_GETFD)
            fcntl.fcntl(fd, fcntl.F_SETFD, flags | fcntl.FD_CLOEXEC)
        except OSError:
            pass

def close_listeners():
    for rt in list(RUNTIMES):
        srv = rt.get("srv")
        if not srv:
            continue
        try: srv.server_close()
        except Exception: pass
    if DASH_SERVER is not None:
        try: DASH_SERVER.server_close()
        except Exception: pass

def finish_restart():
    if not _RESTART["go"]:
        return
    _RESTART["go"] = False
    code = _RESTART["code"]
    try:
        close_listeners()
        cloexec_all()
        if code is not None:
            print("update: exiting so the service supervisor can start v%s" % (read_version() or ""), flush=True)
            os._exit(code)
            return
        print("update: reloading this process in place", flush=True)
        os.execv(sys.executable, [sys.executable] + sys.argv)
    except Exception as e:
        print("restart failed:", e, file=sys.stderr, flush=True)

def schedule_restart():
    code = systemd_exit_code()
    def go():
        time.sleep(RESTART_DELAY)   # the browser has the answer before the ports close
        _RESTART["code"] = code
        _RESTART["go"] = True
        if DASH_SERVER is not None:
            DASH_SERVER.shutdown()   # main's serve_forever returns and finish_restart runs there
        else:
            finish_restart()
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


class TS(ThreadingMixIn, http.server.HTTPServer): daemon_threads = True; allow_reuse_address = True

if __name__ == "__main__":
    init_db()
    if "--backfill" in sys.argv:
        backfill(float(sys.argv[2]) if len(sys.argv) > 2 else None); sys.exit()
    if "--llama-backfill" in sys.argv:
        llama_backfill(); sys.exit()
    if LLAMA_LOG:
        threading.Thread(target=llama_loop, daemon=True).start()
        print("tailing llama.cpp log", LLAMA_LOG, "(read only; a missing file is fine)", flush=True)
    for spec in filter(None, (x.strip() for x in startup_specs().split(","))):
        src, _, rest = spec.partition(":"); lp, _, upstream = rest.partition("="); uh, _, upp = upstream.rpartition(":")
        H = type("Proxy_" + src, (Proxy,), {"UPH": uh or "127.0.0.1", "UPP": int(upp), "SRC": src})
        start_proxy(H, src, int(lp), (H.UPH, H.UPP), auto=auto_proxies() and not auto_detect_on(), how="env")
    print(f"dashboard http://{DASH_BIND}:{DASH_PORT}", flush=True)
    if OLLAMA_PROXY:
        if PROXY_SOURCE: Proxy.SRC = "proxy" if PROXY_SOURCE == "ollama" else PROXY_SOURCE
        start_proxy(Proxy, Proxy.SRC, PROXY_PORT, (UP_HOST, UP_PORT), how="ollama")
    apply_port_config()
    threading.Thread(target=watch_loop, daemon=True).start()
    threading.Thread(target=gout_loop, daemon=True).start()
    if IDENTITY_URL: threading.Thread(target=identity_loop, daemon=True).start()
    DASH_SERVER = TS((DASH_BIND, DASH_PORT), Dash)
    try:
        DASH_SERVER.serve_forever()
    finally:
        finish_restart()
