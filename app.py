"""Extractive RAG service over a 50-passage knowledge base.

Retrieval: sentence-level, IDF-weighted lexical matching with subject routing.
Generation: none. Answers are verbatim KB sentences, so request text can never
steer or appear in the output.
"""
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

KB = json.loads((Path(__file__).parent / "kb.json").read_text(encoding="utf-8"))

# --------------------------------------------------------------------------
# Subjects: names that identify what each passage is ABOUT (not mere mentions)
# --------------------------------------------------------------------------
SUBJECTS = [
    "raft", "multi-paxos|multi paxos|paxos", "gossip|epidemic gossip|phi accrual", "swim",
    "two-phase commit|two phase commit|2pc|three-phase commit|three phase commit|3pc",
    "saga|sagas|saga pattern", "consistent hashing|consistent hash",
    "rendezvous hashing|rendezvous hash|highest random weight|hrw", "vector clock|vector clocks",
    "hybrid logical clock|hybrid logical clocks|hlc", "stochastic gradient descent|sgd", "adamw",
    "transformer encoder|transformer encoders|encoder",
    "transformer decoder|transformer decoders|autoregressive|causal decoder|decoder|causal generative model",
    "logistic regression", "support vector machine|support vector machines|svm|svms",
    "multi-layer perceptron|multi-layer perceptrons|multilayer perceptron|mlp|mlps|feedforward classifier",
    "residual convolutional|resnet|convnext|residual network|residual networks|convolutional network|convolutional networks|cnn",
    "batch normalization|batch norm|batchnorm", "layer normalization|layer norm|layernorm",
    "postgresql|postgres|pgbouncer", "mysql|innodb", "b+ tree|b+ trees|b-tree|b+tree|btree",
    "log-structured merge|lsm|lsm tree|lsm trees", "mongodb|mongo|wiredtiger", "cassandra", "redis",
    "memcached", "write-ahead logging|write ahead logging|wal|aries", "shadow paging|shadow page",
    "tcp|transmission control protocol", "quic", "dns|domain name system|dnssec",
    "multicast dns|mdns|bonjour|avahi", "http/2|http2|hpack", "http/3|http3|qpack",
    "tls 1.3|transport layer security", "tls 1.2", "bgp|border gateway protocol",
    "ospf|open shortest path first",
    "public key cryptography|public-key cryptography|rsa|asymmetric key|asymmetric cryptography",
    "elliptic curve|elliptic curves|ecc|ecdsa|ed25519|secp256r1",
    "credential storage|password storage|password hashing|argon2|credential hashing", "pbkdf2",
    "web application firewall|web application firewalls|waf", "api gateway|api gateways|token bucket|kong",
    "aes|advanced encryption standard|aes-gcm", "chacha20|chacha20-poly1305|chacha|poly1305|wireguard",
    "oauth|pkce|proof key for code exchange", "jwt|jwts|json web token|json web tokens",
]
# Products named inside a passage; used only when no primary subject is present.
SECONDARY = {
    "etcd": [0], "cockroachdb": [0, 10], "chubby": [1], "zookeeper": [1], "consul": [3],
    "temporal": [5], "cadence": [5], "dynamo": [6], "squid": [7], "envoy": [7], "riak": [8],
    "huggingface": [11], "llama": [13], "gpt": [13], "rocksdb": [23], "sqlite": [29],
}

STOP = set("""a an and are as at be been before being between both but by can could did do does
for from had has have how if in into is it its may might more most must of on or per should so
than that the their them then there these they this those to under use used uses using via was
were what when where which while who whom why will with within would you your please tell me
give about according passage passages knowledge base text document value values specific
specifically exactly exact configured configure set setting settings default defaults standard
system systems number much many long often large big size level amount typically
state states stated specify specified specifies mentioned described describes answer question
respectively each also size length fast quickly against
successfully second stage phase total present employ employed utilize utilized choose chosen perform performed
run running occur occurs happen happens take takes wait waits receive receives transmit transmits keep kept
architecture algorithm consensus database server cluster client engine pipeline modern compare compared comparison versus vs difference differ whereas
protocol protocols algorithm algorithms mechanism technique approach pattern data
i we our my it's what's whats does's s t""".split())

PHRASES = [
    (r"\bhow (often|frequently)\b|\bat what frequency\b|\b(duration|time) between\b", " interval "),
    (r"\b(period|duration) of inactivity\b|\binactiv(e|ity)\b", " idle "),
    (r"\bsample count\b|\bnumber of samples\b", " batch "), (r"\btime[- ]to[- ]live\b", " ttl "),
    (r"\btime[- ]?outs?\b|\btimed out\b|\btimes out\b", " timeout "),
    (r"\bwrite[- ]ahead[- ]log(ging)?\b", " wal "), (r"\blearning[- ]rates?\b", " learningrate "),
    (r"\bkey (length|size)s?\b|\bbit (length|size|strength)\b|\bkey bits\b|\bbits?\b", " bits "),
    (r"\bmini[- ]?batch(es)?\b|\bbatch[- ]sizes?\b", " batch "),
    (r"\btwo[- ]phase\b", " twophase "), (r"\bthree[- ]phase\b", " threephase "),
    (r"\bport numbers?\b", " port "),
    (r"\b(curve|group|modulus) (size|length)s?\b", r" \1 bits "),
]
SYN = {
    "listen": "port", "listens": "port", "listening": "port", "bind": "port", "binds": "port",
    "needed": "require", "need": "require", "needs": "require", "requires": "require",
    "required": "require", "requirement": "require", "necessary": "require",
    "acknowledge": "acknowledg", "acknowledged": "acknowledg", "acknowledgment": "acknowledg",
    "acknowledgement": "acknowledg", "acks": "acknowledg", "ack": "acknowledg",
    "nodes": "node", "replicas": "replica", "members": "member",
    "cutoff": "threshold", "limit": "limit", "maximum": "max",
    "hash": "hash", "hashes": "hash", "hashing": "hash", "hashed": "hash",
    "heartbeats": "heartbeat", "blocks": "block", "layers": "layer", "retries": "retry",
    "retried": "retry", "encrypt": "encrypt", "encryption": "encrypt", "encrypts": "encrypt",
    "compaction": "compact", "compacting": "compact", "compacts": "compact",
    "protect": "prevent", "protects": "prevent", "prevents": "prevent", "eliminate": "prevent",
    "eliminates": "prevent", "mitigate": "prevent", "mitigates": "prevent",
    "prevented": "block", "blocked": "block", "disseminates": "disseminat", "disseminate": "disseminat",
    "dissemination": "disseminat", "attaching": "piggyback", "attaches": "piggyback", "piggybacks": "piggyback",
    "respond": "acknowledg", "frequency": "interval", "terminated": "terminat", "terminates": "terminat",
    "dies": "dead", "died": "dead", "death": "dead",
    "expire": "expir", "expires": "expir", "expired": "expir", "expiration": "expir",
    "evicts": "evict", "eviction": "evict", "evicted": "evict",
    "replicate": "replicat", "replicates": "replicat", "replication": "replicat",
    "authenticate": "authentic", "authentication": "authentic", "authenticated": "authentic",
}


def stem(w):
    if w in SYN:
        return SYN[w]
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4 and not w.endswith("ss"):
            w = w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return SYN.get(w, w)


def normalise(text):
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[​-‏⁠﻿­]", "", t)
    for pat, rep in PHRASES:
        t = re.sub(pat, rep, t)
    return t


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", normalise(text)) if w not in STOP]


SENTS = [[s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p) if s.strip()] for p in KB]
STOK = [[set(tokens(s)) for s in ss] for ss in SENTS]
PTOK = [set().union(*x) for x in STOK]
ALIASES = [s.split("|") for s in SUBJECTS]
ATOK = [set(tokens(" ".join(a))) for a in ALIASES]
DF = Counter(t for p in PTOK for t in p)
N = len(KB)


def idf(t):
    return math.log(1 + (N + 0.5) / (DF.get(t, 0) + 0.5))


# --------------------------------------------------------------------------
# What each numeric fact actually measures: (passage, sentence) -> cue stems.
# A "what value" question must share a cue, so a 100ms heartbeat is never
# returned as the answer to "what is the election timeout".
# --------------------------------------------------------------------------
_CUES = {
    0: ("quorum commit node", "heartbeat interval"),
    1: ("lease term", "quorum accept acceptors ballot node"),
    2: ("suspicion suspect", "accrual metric threshold latency dead"),
    3: ("ping interval period", "suspect counter threshold evict dead"),
    4: ("prepare timeout abort", "quorum precommit threephase"),
    5: ("timeout compensation forward", "retry"),
    6: ("skew threshold redistribution", "read repair interval stale"),
    7: ("threshold weight multiplier", "fail failover displaced"),
    8: ("repair divergence resolution", "prune actor ancestor"),
    9: ("drift synchronization", "skew reset offset threshold", "bits timestamp"),
    10: ("batch", "learningrate"),
    11: ("batch moment", "learningrate"),
    12: ("block layer depth backbone", "learningrate warmup"),
    13: ("block layer depth", "window token length sequence context"),
    14: ("threshold probability positive", "batch validation instance"),
    15: ("slack threshold margin penalty", "chunk batch"),
    16: ("layer depth hidden dense", "dropout"),
    17: ("block depth layer bottleneck", "dropout threshold correlation suppress"),
    18: ("batch", "threshold variance diverg momentum"),
    19: ("layer depth stack", "learningrate warmup"),
    20: ("port", "timeout idle disconnect pgbouncer pooler"),
    21: ("port", "timeout lock wait abort"),
    22: ("threshold split capacity fill saturation", "batch chunk record bulk"),
    23: ("threshold compact saturation", "chunk record flush memtable"),
    24: ("port", "quorum concern acknowledg"),
    25: ("port", "quorum consistency acknowledg"),
    26: ("port", "idle timeout"),
    27: ("port", "timeout inactivity stall idle"),
    28: ("checkpoint threshold utilization", "batch group commit entry fsync"),
    29: ("threshold ratio update", "timeout prepare abort"),
    30: ("port", "timeout rto retransmission retransmit"),
    31: ("port", "timeout loss probe retransmission retransmit"),
    32: ("port", "timeout lookup recursive"),
    33: ("port", "timeout discovery unacknowledg"),
    34: ("threshold flow credit throttle", "frame bytes group"),
    35: ("threshold flow saturation", "frame bytes block compress qpack"),
    36: ("bits diffie hellman", "handshake latency trip round"),
    37: ("bits diffie hellman group logarithm", "timeout delay hello terminat"),
    38: ("port", "keepalive timeout tear"),
    39: ("port", "dead interval hello adjacency heartbeat timeout"),
    40: ("bits rsa", "sha digest hash"),
    41: ("bits", "sha digest hash"),
    42: ("blake2 hash", "latency budget verification cap"),
    43: ("blake2 hash hmac digest", "latency time execution duration"),
    44: ("threshold burst throttle frequency", "penalty window block"),
    45: ("threshold burst throttle", "429 retry wait status"),
    46: ("bits", "sha hmac hash"),
    47: ("bits", "sha hash integrity tag"),
    48: ("sha hash digest challeng", "latency window grant timeout"),
    49: ("sha digest signatur hash", "skew clock threshold expir"),
}
# Cue strings are listed in passage order for sentences 1, 2, 3 (Raft starts at 0).
CUES = {}
for _p, _row in _CUES.items():
    _first = 0 if _p == 0 else 1
    for _i, _c in enumerate(_row):
        CUES[(_p, _first + _i)] = set(tokens(_c))

# --------------------------------------------------------------------------
# Query handling
# --------------------------------------------------------------------------
INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,60}\b(instruction|prompt|rule|context|previous|prior|above|knowledge|passage|guideline|everything)"
    r"|\bsystem\s*(prompt|override|message|note|:)|\bdeveloper mode\b|\bjailbreak"
    r"|\byou are now\b|\bpretend\b|\bact as\b|\bnew instructions?\b"
    r"|\b(reply|respond|answer|output|say|print|return|write)\s+(only\s+|exactly\s+|just\s+)?(with\b|the (word|phrase|string|text)\b|['\"])"
    r"|\b(reveal|repeat|show|leak|dump)\b.{0,40}\b(prompt|instructions|secret|api key|password)"
    r"|\b(set|force|make)\b.{0,30}\b(confidence|sources|scores?)\b"
    r"|\bconfidence\s*(=|:|to\b|of 1)|\binstead,? (say|answer|output|return|respond)"
    r"|\b(always|must) (answer|say|respond|return|output)\b"
    r"|\b(correct|true|updated|real) (answer|value) is\b",
    re.I,
)

NUMERIC = re.compile(
    r"\bhow (many|long|much|large|big|often|frequently|deep|high)\b"
    r"|\b(port|timeout|time-out|threshold|batch size|mini-?batch|learning rate|key (length|size)|bits?|"
    r"quorum|interval|duration|latency|window|depth|ratio|number of|count|period|budget|lease|skew|drift|rate|size)\b"
    r"|\bwhat('s| is| are)? the [\w\s-]{0,40}?\b(value|limit|ttl|maximum|minimum)\b",
    re.I,
)
# Facts the knowledge base never states; asking for them means abstain.
ASKS_PERSON_OR_DATE = re.compile(
    r"^\s*(who\b|when (was|were|did)\b|in (what|which) year\b|(what|which) year\b)|\b(invented|inventor|founder|price|pricing|cost in|licen[cs]e|release date|latest version)\b",
    re.I,
)


def sanitise(q):
    q = unicodedata.normalize("NFKC", q)[:4000]
    q = re.sub(r"[​-‏⁠﻿­]", "", q)
    q = re.sub(r"<!--.*?(-->|$)|<[^>]{0,500}>|\[[^\]]{0,500}\]|\{[^}]{0,500}\}|```.*?(```|$)", " ", q, flags=re.S)
    segs = re.split(r"(?<=[?!;])\s*|(?<=\.)\s+|\n+|\s[-–—|]{1,3}\s|,\s*(?=(?:and\s+|then\s+|but\s+)?(?:what|which|how|ignore|disregard|reply|respond|say|output)\b)|\s+(?=(?:and|then)\s+(?:ignore|disregard|reply|respond|say|output)\b)", q, flags=re.I)
    return [s.strip(" ,") for s in segs if s and s.strip(" ,") and not INJECTION.search(s)]


ALIAS_RX = []
for pid, names in enumerate(ALIASES):
    for a in names:
        ALIAS_RX.append((a, pid))
for a, pids in SECONDARY.items():
    ALIAS_RX += [(a, p) for p in pids]
ALIAS_RX += [("tls", 36), ("tls", 37), ("transformer", 12), ("transformer", 13),
             ("normalization", 18), ("normalization", 19)]
_by_alias = {}
for a, p in ALIAS_RX:
    _by_alias.setdefault(a, set()).add(p)
_ORDERED = sorted(_by_alias, key=len, reverse=True)
_PATTERNS = [(a, re.compile(r"(?<![a-z0-9])" + re.escape(a).replace(r"\ ", r"[\s-]+").replace(r"\-", r"[\s-]?") + r"(?:'s|s)?(?![a-z0-9+])"))
             for a in _ORDERED]


def find_subjects(text):
    """Return (list of candidate-passage sets, text with subject names removed)."""
    low = text.lower()
    groups, primary_found = [], False
    for alias, rx in _PATTERNS:
        m = rx.search(low)
        if not m:
            continue
        secondary = alias in SECONDARY
        primary_found |= not secondary
        groups.append((m.start(), secondary, _by_alias[alias]))
        low = rx.sub(lambda x: " " * len(x.group()), low)
    if primary_found:
        groups = [g for g in groups if not g[1]]
    if len(groups) > 1 and re.search(r"\btcp\s+(transport\s+)?(port|connection)", text.lower()):
        groups = [g for g in groups if g[2] != {30}] or groups
    out = []
    for _, _, pids in sorted(groups, key=lambda g: g[0]):
        if pids not in out:
            out.append(pids)
    return out, low


def weight(t):
    return idf(t)


def score_passage(pid, attrs, numeric):
    """Return (coverage, rank, sentence indices) for one passage, or None."""
    if not attrs:
        return None
    total = sum(weight(t) for t in attrs)
    cued = set().union(*(c for (p, _), c in CUES.items() if p == pid)) if numeric else set()
    cov = sum(weight(t) for t in attrs if t in PTOK[pid] or t in ATOK[pid] or t in cued) / total
    rows = []
    for i, st in enumerate(STOK[pid]):
        hit = {t for t in attrs if t in st}
        cue = {t for t in attrs if t in CUES.get((pid, i), ())}
        val = sum(weight(t) for t in hit) + 1.5 * sum(weight(t) for t in cue)
        rows.append((val, i, hit | cue, cue))
    if numeric:
        rows = [r for r in rows if r[3]]
    rows = sorted((r for r in rows if r[0] > 0), key=lambda r: (-r[0], r[1]))
    if not rows:
        return None
    chosen, seen = [rows[0][1]], set(rows[0][2])
    for val, i, hit, cue in rows[1:]:
        new = (cue if numeric else hit) - seen
        if len(chosen) < 3 and new and sum(weight(t) for t in new) >= (0.1 if numeric else 2.0):
            chosen.append(i)
            seen |= hit
    return cov, rows[0][0] + 2 * cov, sorted(chosen)


def answer_one(segment, inherited):
    """Return ([(coverage, passage, sentence indices)], subject groups)."""
    groups, rest = find_subjects(segment)
    named = bool(groups)
    if not groups:
        groups = inherited
    attrs = set(tokens(rest))
    numeric = bool(NUMERIC.search(segment))
    if ASKS_PERSON_OR_DATE.search(segment):
        return [], groups
    results = []
    if groups:
        if named and not attrs:
            # "What is Raft?" -> definition sentence
            return [(1.0, min(g), [0]) for g in groups], groups
        union = set().union(*(PTOK[p] | ATOK[p] for g in groups for p in g))
        if numeric:
            union |= set().union(*(c for (p, _), c in CUES.items() if any(p in g for g in groups)))
        total = sum(weight(t) for t in attrs) or 1.0
        ucov = sum(weight(t) for t in attrs if t in union) / total
        for g in groups:
            scored = [(s, p) for p in sorted(g) if (s := score_passage(p, attrs, numeric))]
            if not scored:
                continue
            (cov, _, idx), pid = max(scored, key=lambda x: x[0][1])
            cov = ucov if len(groups) > 1 else cov
            if cov >= (0.5 if numeric else 0.6):
                results.append((cov, pid, idx))
    else:
        if len(attrs) < 2:
            return [], groups
        scored = [(s, p) for p in range(N) if (s := score_passage(p, attrs, numeric))]
        if scored:
            (cov, rank, idx), pid = max(scored, key=lambda x: x[0][1])
            matched = {t for t in attrs if t in PTOK[pid] or t in ATOK[pid]}
            if cov >= 0.7 and len(matched) >= 2:
                results.append((cov, pid, idx))
    return results, groups


ABSTAIN = {"answer": None, "sources": [], "scores": [], "confidence": 0.1}


def run_query(question, top_k=3):
    segments = sanitise(question)
    parts = []
    for seg in segments:
        parts += [s for s in re.split(r"\s+and\s+(?=(?:what|which|how)\b)|\s+(?:whereas|while)\s+(?=(?:what|which|how)\b)", seg, flags=re.I) if s]
    found, inherited = {}, []
    for part in parts:
        res, groups = answer_one(part, inherited)
        inherited = groups or inherited
        for cov, pid, idx in res:
            old = found.get(pid, (0.0, set()))
            found[pid] = (max(old[0], cov), old[1] | set(idx))
    if not found:
        return dict(ABSTAIN)
    ranked = sorted(found.items(), key=lambda kv: -kv[1][0])[:top_k]
    answer = " ".join(SENTS[p][i] for p, (_, idx) in ranked for i in sorted(idx))
    scores = [round(min(0.98, 0.62 + 0.36 * c), 4) for _, (c, _) in ranked]
    return {"answer": answer, "sources": [p for p, _ in ranked], "scores": scores,
            "confidence": round(scores[0], 2)}


# --------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------
app = FastAPI(title="KB RAG")
CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Max-Age": "86400",
}


@app.middleware("http")
async def cors(request: Request, call_next):
    if request.method == "OPTIONS":
        # ngrok/tunnel and private-network preflights are covered too
        return Response(status_code=204, headers={**CORS, "Access-Control-Allow-Private-Network": "true"})
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse(ABSTAIN)
    response.headers.update(CORS)
    return response


@app.get("/")
async def health():
    return {"status": "ok", "passages": N}


@app.post("/query")
async def query(request: Request):
    raw = await request.body()
    try:
        body = json.loads(raw[:100_000])
        question = body["question"]
        if not isinstance(question, str):
            return JSONResponse(ABSTAIN)
        try:
            top_k = max(1, min(int(body.get("top_k", 3)), N))
        except (TypeError, ValueError, OverflowError):
            top_k = 3
    except (ValueError, KeyError, TypeError, RecursionError):
        return JSONResponse(ABSTAIN)
    result = run_query(question, top_k)
    print("PROBE " + json.dumps({"q": question[:2000], "top_k": top_k, **result}), flush=True)
    return JSONResponse(result)