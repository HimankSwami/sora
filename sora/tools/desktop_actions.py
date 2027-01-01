"""Five allowlisted Linux Mint (X11) desktop tools. Argument lists only, never a shell."""
import asyncio
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urlsplit

from sora.kernel.types import BaseModule, Stage, TurnPacket
from sora.tools.registry import ToolRegistry, ToolSpec, error

SINK = "@DEFAULT_SINK@"
CLIPBOARD_LIMIT = 2000
# play_top: what yt-dlp looks up ({q} = raw query, {url_q} = URL-encoded) and the page that plays the result.
PLAYERS = {
    "youtube": ("ytsearch1:{q}", "https://www.youtube.com/watch?v="),
    "youtube_music": ("https://music.youtube.com/search?q={url_q}#songs", "https://music.youtube.com/watch?v="),
}
FOLDER_APPS = ("files", "vscode")  # apps that may be given a folder


def _enum(values: List[str], description: str) -> Dict[str, Any]:
    return {"type": "string", "enum": values, "description": description}


class DesktopActions(BaseModule):
    name = "desktop_actions"
    stage = Stage.BRAIN
    requires_x11 = True
    required_binaries = ["wmctrl", "xdotool", "playerctl", "pactl", "xclip", "notify-send", "yt-dlp", "xdg-open"]

    def __init__(self, settings: Dict[str, Any], tools: ToolRegistry):
        self.settings, self.tools = settings, tools
        self.sites: Dict[str, str] = settings["allowed_sites"]
        self.apps: Dict[str, List[str]] = settings["allowed_apps"]

    def specs(self) -> List[ToolSpec]:
        text = {"type": "string"}
        return [
            ToolSpec("web_action", "Open a site, search it, or play a song or video on YouTube Music or YouTube.",
                     {"site": {**text, "description": f"One of: {', '.join(self.sites)}"},
                      "mode": _enum(["open", "search", "play_top"], "open (default); search when asked to search or find, shows results without playing; "
                                    "play_top only when asked to play"),
                      "query": {**text, "description": "Search text for search and play_top"}},
                     self.web_action, ("site",), lambda a: a.get("mode") == "play_top", priority=2),
            ToolSpec("media_control", "Pause, resume or skip the music or video that is playing, or say what is playing.",
                     {"action": _enum(["play_pause", "next", "prev", "status"], "play_pause both pauses and resumes")},
                     self.media_control, ("action",), priority=2),
            ToolSpec("launch_app", "Launch an application, optionally on a folder.",
                     {"app_key": {**text, "description": f"One of: {', '.join(self.apps)}"},
                      "path": {**text, "description": f"Existing folder in the home directory; only for {' and '.join(FOLDER_APPS)}"}},
                     self.launch_app, ("app_key",), priority=2),
            ToolSpec("window_control", "Focus, close, minimize or snap a window.",
                     {"action": _enum(["focus", "close", "minimize", "snap_left", "snap_right"], "Window action"),
                      "target": {**text, "description": "Part of the window title"}},
                     self.window_control, ("action", "target"), priority=2),
            ToolSpec("system_control", "Set volume, toggle mute, read the clipboard or show a notification.",
                     {"action": _enum(["set_volume", "mute", "get_clipboard", "notify"], "System action"),
                      "value": {**text, "description": "Volume 0-100 for set_volume, message for notify"}},
                     self.system_control, ("action",), priority=2),
        ]

    async def load(self) -> None:
        for spec in self.specs():
            self.tools.register(spec)

    async def unload(self) -> None:
        self.tools.unregister(*(s.name for s in self.specs()))

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        return packet  # works through the tool registry

    # --- process helpers ---
    async def _run(self, *args: str, timeout: Optional[float] = None) -> Tuple[bool, str]:
        timeout = timeout or self.settings["local_cmd_timeout_sec"]
        try:
            done = await asyncio.to_thread(subprocess.run, list(args), shell=False, capture_output=True,
                                           text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"{args[0]} timed out after {timeout}s"
        except OSError as exc:
            return False, str(exc)
        return done.returncode == 0, (done.stdout if done.returncode == 0 else done.stderr or done.stdout).strip()

    @staticmethod
    def _spawn(*args: str) -> None:
        """Detached start, for programs that outlive the call."""
        subprocess.Popen(list(args), shell=False, start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    async def _simple(self, *args: str, **result: Any) -> Dict[str, Any]:
        ok, out = await self._run(*args)
        return {"ok": True, **result} if ok else error("COMMAND_FAILED", out or f"{args[0]} failed")

    # --- tools ---
    async def web_action(self, args: Dict[str, Any], packet: TurnPacket) -> Dict[str, Any]:
        site, mode, query = args["site"], args.get("mode", "open"), args.get("query", "").strip()
        template = self.sites.get(site)
        if not template:
            return error("SITE_NOT_ALLOWED", "That site is not on the allowlist.", allowed=list(self.sites))
        if mode != "open" and not query:
            return error("MISSING_ARGS", f"mode '{mode}' needs a query.")
        if mode == "open":
            parts = urlsplit(template)
            url = f"{parts.scheme}://{parts.netloc}"
        elif mode == "search":
            url = template.replace("{q}", quote_plus(query))
        else:
            if site not in PLAYERS:
                return error("UNSUPPORTED", f"play_top works only with {' and '.join(PLAYERS)}.")
            lookup, player = PLAYERS[site]
            ok, out = await self._run("yt-dlp", "--flat-playlist", "--skip-download", "--playlist-items", "1",
                                      "--print", "%(id)s\t%(title)s", lookup.format(q=query, url_q=quote_plus(query)),
                                      timeout=self.settings["yt_dlp_timeout_sec"])
            video, _, title = out.partition("\t")
            if not ok or not re.fullmatch(r"[\w-]{11}", video):
                return error("LOOKUP_FAILED", "Could not find a video for that query.", detail=out[:200])
            url = player + video
            self._spawn("xdg-open", url)
            return {"ok": True, "url": url, "title": title}
        self._spawn("xdg-open", url)
        return {"ok": True, "url": url}

    async def media_control(self, args: Dict[str, Any], packet: TurnPacket) -> Dict[str, Any]:
        command = {"play_pause": ["play-pause"], "next": ["next"], "prev": ["previous"],
                   "status": ["metadata", "--format", "{{status}}: {{artist}} - {{title}}"]}[args["action"]]
        ok, out = await self._run("playerctl", *command)
        return {"ok": True, "status": out or "done"} if ok else error("NO_PLAYER", out or "No media player is running.")

    async def launch_app(self, args: Dict[str, Any], packet: TurnPacket) -> Dict[str, Any]:
        key, raw = args["app_key"], args.get("path")
        command = self.apps.get(key)
        if not command:
            return error("APP_NOT_ALLOWED", "That app is not on the allowlist. Tell the user; do not open something else instead.", allowed=list(self.apps))
        if raw:
            if key not in FOLDER_APPS:
                return error("UNSUPPORTED", f"{key} does not take a folder.")
            try:  # resolve symlinks before the containment check
                path = Path(raw).expanduser().resolve(strict=True)
            except (OSError, RuntimeError, ValueError):
                return error("PATH_NOT_FOUND", "That folder does not exist.")
            if not path.is_dir() or not path.is_relative_to(Path.home().resolve()):
                return error("PATH_NOT_ALLOWED", "Only folders inside the home directory can be opened.")
            command = ["xdg-open", str(path)] if key == "files" else [*command, str(path)]
        try:
            self._spawn(*command)
        except OSError as exc:
            return error("LAUNCH_FAILED", str(exc))
        return {"ok": True, "launched": key}

    async def _find_window(self, target: str) -> Optional[Tuple[str, str]]:
        ok, out = await self._run("wmctrl", "-l")
        for line in out.splitlines() if ok else []:
            fields = line.split(None, 3)  # id, desktop, host, title
            if len(fields) == 4 and fields[1] != "-1" and target.lower() in fields[3].lower():
                return fields[0], fields[3]
        return None

    async def window_control(self, args: Dict[str, Any], packet: TurnPacket) -> Dict[str, Any]:
        action = args["action"]
        window = await self._find_window(args["target"])
        if not window:
            return error("WINDOW_NOT_FOUND", "No open window matches that title.")
        wid, title = window
        if action == "focus":
            return await self._simple("wmctrl", "-i", "-a", wid, window=title)
        if action == "close":
            return await self._simple("wmctrl", "-i", "-c", wid, window=title)
        if action == "minimize":
            return await self._simple("xdotool", "windowminimize", wid, window=title)
        ok, out = await self._run("xdotool", "getdisplaygeometry")
        size = re.fullmatch(r"(\d+) (\d+)", out)
        if not ok or not size:
            return error("COMMAND_FAILED", "Could not read the screen size.")
        width, height = int(size[1]) // 2, int(size[2])
        await self._run("wmctrl", "-i", "-r", wid, "-b", "remove,maximized_vert,maximized_horz")
        x = 0 if action == "snap_left" else width
        return await self._simple("wmctrl", "-i", "-r", wid, "-e", f"0,{x},0,{width},{height}", window=title)

    async def system_control(self, args: Dict[str, Any], packet: TurnPacket) -> Dict[str, Any]:
        action, value = args["action"], args.get("value", "").strip()
        if action == "set_volume":
            level = value.rstrip("% ")
            if not re.fullmatch(r"[0-9]{1,3}", level) or int(level) > 100:
                return error("INVALID_VALUE", "Volume must be a whole number from 0 to 100.")
            return await self._simple("pactl", "set-sink-volume", SINK, f"{int(level)}%", volume=int(level))
        if action == "mute":
            return await self._simple("pactl", "set-sink-mute", SINK, "toggle")
        if action == "notify":
            if not value:
                return error("MISSING_ARGS", "notify needs a message.")
            return await self._simple("notify-send", "--app-name=Sora", "--", "Sora", value[:500])
        ok, out = await self._run("xclip", "-selection", "clipboard", "-o")
        return {"ok": True, "text": out[:CLIPBOARD_LIMIT]} if ok else error("CLIPBOARD_EMPTY", "No text in the clipboard.")
