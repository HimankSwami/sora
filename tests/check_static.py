"""Static audit: unsafe calls, CUDA imports, secrets, stale names, frontend/backend wiring."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
failures = []


def check(label, problems):
    print(f"{'FAIL' if problems else 'ok  '} {label}")
    for p in problems:
        print(f"       {p}")
    failures.extend(problems)


def grep(pattern, *paths):
    files = [f for p in paths for f in ([ROOT / p] if (ROOT / p).is_file() else (ROOT / p).rglob("*"))
             if f.is_file() and f.suffix in {".py", ".js", ".html", ".css", ".yaml", ".json", ".md", ".txt", ".ini"}
             and f != Path(__file__).resolve() and "vendor" not in f.parts]
    return [f"{f.relative_to(ROOT)}:{n}: {line.strip()[:100]}" for f in files
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if re.search(pattern, line)]


TORCH = ("sora/modules/tts_pocket_cpu.py", "sora/modules/tts_gsv_worker.py")
WORKER = TORCH[1]
outside = lambda hits, *allowed: [h for h in hits if not h.startswith(allowed)]

check("no shell execution in sora/", grep(r"shell=True|os\.system\(|os\.popen\(|run_shell", "sora"))
check("torch is imported only by the TTS engines", outside(grep(r"^\s*(import|from) (torch|pocket_tts|gsv_tts)", "sora"), *TORCH))
check("CUDA is used only by the GSV worker", outside(
    grep(r"torch\.cuda|\.cuda\(|\.to\([\"']cuda|device\s*=\s*[\"']cuda", "sora"), WORKER))
check("the worker does use CUDA (the pattern works)", [] if grep(r"torch\.cuda", WORKER) else ["no match"])
check("no host audio players or synthesized files", outside(grep(
    r"\b(aplay|paplay|sounddevice\.)|wave\.open\([^)]*[\"']wb|\.save\(|sf\.write|tempfile|torchaudio\.save", "sora"), "sora/tools/screen_vision.py"))  # saves a JPEG to memory
check("no secret literals", grep(
    r"tvly-[\w-]{8,}|nvapi-[\w-]{8,}|sk-[A-Za-z0-9]{16,}|(?i:api_key|secret|token)\w*\s*[:=]\s*[\"'][\w-]{20,}[\"']",
    "config.yaml", "sora", "web", "tests", "run.py", "AGENTS.md"))
check("no deprecated names or ports", grep(r"world_news|\b8080\b|desktop_control_enabled|allowed_desktop_actions",
                                           "config.yaml", "sora", "web", "run.py", "AGENTS.md", "emotions.json"))
ignored = subprocess.run(["git", "check-ignore", ".env"], cwd=ROOT, capture_output=True).returncode == 0
check(".env is git-ignored", [] if ignored else [".env is not ignored"])

html = (ROOT / "web/index.html").read_text(encoding="utf-8")
mapped = re.findall(r'"/static/(vendor/[^"]+)"', html)
check(f"{len(mapped)} vendored libraries exist and nothing loads from the internet",
      [m for m in mapped if not (ROOT / "web" / m).exists()] + grep(r"(src|href|from|import\()\s*=?\s*[\"']https?://", "web"))

js = "\n".join((ROOT / "web" / f).read_text(encoding="utf-8") for f in ("app.js", "audio.js", "avatar.js", "motion.js"))
app = (ROOT / "sora/server/app.py").read_text(encoding="utf-8")
shape = lambda path: re.sub(r"\$?\{[^}]*\}", "{}", path)

routes = {shape(r) for r in re.findall(r'@app\.\w+\("(/[^"]*)"', app)}
used = {shape(p) for p in re.findall(r'["`](/api/[^"`]*)["`]', js)}
check(f"{len(used)} API paths in app.js exist in app.py", sorted(used - routes))

declared = lambda name: set(re.findall(r'"(\w+)"', re.search(rf"{name} = \{{(.*?)\}}", app, re.S)[1]))
handled = set(re.findall(r"^  (\w+)\(.*\) \{", re.search(r"const handlers = \{(.*?)^\};", js, re.S | re.M)[1], re.M))
sent = set(re.findall(r'type: "(\w+)"', js))
server, client = declared("SERVER_EVENTS"), declared("CLIENT_EVENTS")
check(f"{len(handled)} handled WS events match the server's", sorted(handled ^ server))
check(f"WS events sent by app.js {sorted(sent)} are accepted", sorted(sent - client))

emitted = {t for f in (ROOT / "sora").rglob("*.py") for t in re.findall(r'"type": "(\w+)"', f.read_text(encoding="utf-8"))}
check("every event emitted in sora/ is declared", sorted(emitted - server - {"llm_text", "function", "object", "string",
                                                                             "text", "image_url", "integer", "filler_cue"}))
sys.exit(bool(failures))
