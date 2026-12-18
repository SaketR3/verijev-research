import json, os, re, threading, time
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAA = os.path.dirname(ROOT)
T10 = os.path.join(GAA, "stage1_data_and_baselines")   # stage 1 (data, reviewer, baselines, holistic Jev)
load_dotenv(os.path.join(GAA, ".env"))
DATA, LOGS, RESULTS = (os.path.join(ROOT, d) for d in ("data", "logs", "results"))
RAW = os.path.join(RESULTS, "raw")
for d in (DATA, LOGS, RESULTS, RAW):
    os.makedirs(d, exist_ok=True)

HAIKU = "claude-haiku-5-5"        # reviewer being checked (as in T10); T10-style holistic forms (baseline only)
LUNA = "gpt-5.6-luna"             # compiles the verifier's forms; B3/B4 baselines; reason mapping; label audit
JEV_MODEL = "jev-1.14.0"          # the verifier (pinned, as in T10)
PRICE = {HAIKU: (0.10, 0.50), LUNA: (0.20, 1.20), JEV_MODEL: (0.042, 0.0)}   # $ per 1M tokens (in, out)
MAX_CHARS = 60000                 # same cap as T10 (~15k tokens)
UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "")   # Unpaywall requires a contact email; set it in .env
UA = {"User-Agent": "T11-blind-jev-eval/0.3 (academic research)"}
_lock = threading.Lock()


def log_usage(stage, model, inp, out, extra=None):
    with _lock, open(os.path.join(LOGS, f"usage_{stage}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "model": model,
                            "in": inp, "out": out, **(extra or {})}) + "\n")


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    out = []
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if l:
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def append_jsonl(p, rec):
    with _lock, open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def jsonl_index(p, key="item_id"):
    return {r[key]: r for r in read_jsonl(p) if key in r}


def parse_json(t):
    t = t.strip()
    m = re.search(r"\{.*\}", t, re.S)
    return json.loads(m.group(0) if m else t)


def safe(i):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", i)


def load_items():
    return read_jsonl(os.path.join(DATA, "items.jsonl"))


def load_json(name):
    return json.load(open(os.path.join(DATA, name), encoding="utf-8"))


def text(it, lane="B"):
    """Paper text from T10's two parsers (lane A = reviewer, lane B = Jev)."""
    return open(os.path.join(T10, "data", "texts", lane, safe(it["item_id"]) + ".txt"), encoding="utf-8").read()


def abstract_text(it):
    return f"{it.get('title', '')}\n\n{it.get('abstract', '')}".strip()


# ------------------------------------------------------------------ model clients
_clients = {}


def haiku(system, user, stage, max_tokens=2500):
    import anthropic
    c = _clients.setdefault("a", anthropic.Anthropic(max_retries=8))
    r = c.messages.create(model=HAIKU, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])
    log_usage(stage, HAIKU, r.usage.input_tokens, r.usage.output_tokens)
    return "".join(b.text for b in r.content if b.type == "text")


def luna(system, user, stage):
    import openai
    c = _clients.setdefault("o", openai.OpenAI(max_retries=8))
    r = c.chat.completions.create(model=LUNA, response_format={"type": "json_object"},
                                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    log_usage(stage, LUNA, r.usage.prompt_tokens, r.usage.completion_tokens)
    return parse_json(r.choices[0].message.content)


def jev_call(item_id, state, questions, stage):
    import requests
    body = {"model": JEV_MODEL, "state": state, "questions": questions}
    hdr = {"Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}", "Content-Type": "application/json"}
    err = None
    for attempt in range(8):
        t0 = time.time()
        try:
            r = requests.post("https://api.typesafe.ai/v1/systemone", json=body, headers=hdr, timeout=180)
        except requests.RequestException as e:
            err = str(e); time.sleep(3 * (attempt + 1)); continue
        if r.status_code == 200:
            j = r.json()
            log_usage(stage, j["model"], j["usage"]["input_tokens"], j["usage"]["output_tokens"],
                      {"latency_s": round(time.time() - t0, 3)})
            return dict(item_id=item_id, model=j["model"], answers=j["answers"], usage=j["usage"],
                        latency_s=round(time.time() - t0, 3))
        err = f"{r.status_code} {r.text[:300]}"
        if r.status_code in (429, 529, 500, 502, 503):
            time.sleep(min(60, float(r.headers.get("retry-after", 2 ** attempt)))); continue
        break
    return dict(item_id=item_id, error=err)
