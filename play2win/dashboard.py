"""Tkinter dashboard for the live feed, controller, AI policy and history."""

from __future__ import annotations

import base64
import datetime
import json
import subprocess
import sqlite3
import sys
import threading
import time
import tkinter as tk
from contextlib import contextmanager
from pathlib import Path
from tkinter import ttk, messagebox, simpledialog, filedialog

import cv2

from .agent import AgentRunner
from .authorization import ranked_authorization_checked, ranked_input_allowed, set_ranked_authorization
from .device import AndroidDevice, online_devices
from .phase1 import resolve_tool
from .storage import AttemptStore

ROOT = Path(__file__).resolve().parents[1]
MODE_LABELS = {"automation": "Automation mode · Ranked play", "ai": "AI mode · Ranked play (learned policy)"}
MODE_KEYS = {label: key for key, label in MODE_LABELS.items()}


def _short(path, limit=42):
    if not path:
        return "—"
    text = str(path)
    return text if len(text) <= limit else "…" + text[-limit:]


class ActiveRunner:
    """Dashboard facade: callbacks always target the currently selected phone."""
    def __init__(self, runners):
        object.__setattr__(self, "runners", runners)
        object.__setattr__(self, "active_index", 0)

    def select(self, index):
        if 0 <= index < len(self.runners):
            object.__setattr__(self, "active_index", index)

    @property
    def active(self):
        return self.runners[self.active_index]

    def __getattr__(self, name):
        value = getattr(self.active, name)
        if callable(value):
            def dispatch(*args, **kwargs):
                current = getattr(self.active, name)
                return current(*args, **kwargs)
            return dispatch
        return value

    def __setattr__(self, name, value):
        if name in {"runners", "active_index"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self.active, name, value)


class Dashboard:
    def __init__(self, config: dict, instance_guard=None):
        self.config = config
        self.instance_guard = instance_guard
        self.launch_started_at = time.time()
        self._device_scan_at = 0.0
        self.runners = []
        self.device_serials = []
        map_path = ROOT / "data" / "device_databases.json"
        try:
            self.device_database_map = json.loads(map_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self.device_database_map = {}
        if not isinstance(self.device_database_map, dict):
            self.device_database_map = {}
        self.device_database_map_path = map_path
        self._device_label_refresh_at = 0.0
        self._history_devices_signature = ()
        self.history_device_by_label = {}
        self.selected_history_serial = None
        try:
            adb = resolve_tool("adb", config.get("adb_path", ""))
            serials = online_devices(adb)
        except Exception:
            serials = []
        if not serials:
            serials = [str(config.get("device_serial") or "")]
        for index, serial in enumerate(serials):
            self._add_runner(serial, index)
        self.runner = ActiveRunner(self.runners)
        self.root = tk.Tk()
        self.root.title("Play2Win Dashboard")
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width = max(860, min(1020, screen_w - 480))
        height = max(620, min(940, screen_h - 90))
        self.root.geometry(f"{width}x{height}+0+0")
        self.root.minsize(840, 620)
        self.image_ref = None
        self.training_proc = None
        self._train_log = None
        self.score_review_window = None
        self.score_review_photo = None
        self.score_review_items = []
        self.score_review_index = 0
        self._score_ocr_training_active = False
        self._score_ocr_scan_running = False
        self._score_ocr_auto_scan_at = 0.0
        self._score_ocr_auto_scanned_ids = {}
        self._manual_ocr_trained_count = self._last_manual_ocr_training_count()
        self.status_var = tk.StringVar(value="Stopped")
        self.device_var = tk.StringVar(value=self._device_label(0))
        self.ranked_access_var = tk.StringVar(value="Ranked controls: locked")
        self.launch_elapsed_var = tk.StringVar(value="This session running: 00:00:00")
        self.mode_var = tk.StringVar(value=MODE_LABELS.get(config.get('runtime_mode', 'automation'), MODE_LABELS['automation']))
        self.detail_var = tk.StringVar(value="Connect the authorized USB phone and press Start.")
        self.auto_var = tk.BooleanVar(value=self.runner.auto_restart)
        self.hide_video_preview_var = tk.BooleanVar(value=bool(
            self.runner.store.get_setting("hide_video_preview",config.get("hide_video_preview",True))))
        self.runner.show_video_preview = not self.hide_video_preview_var.get()
        self.auth_var = tk.BooleanVar(value=ranked_authorization_checked(config))
        self.max_attempts = tk.IntVar(value=int(config.get("max_attempts", 0)))
        self.delay = tk.DoubleVar(value=float(config.get("attempt_delay_s", 1.5)))
        self.run_minutes = tk.IntVar(value=int(config.get("run_duration_minutes", 0)))
        self.shutdown_after_run = tk.BooleanVar(value=bool(config.get("shutdown_after_run", False)))
        self._run_deadline = None
        self._shutdown_due = False
        self._applied_run_minutes = None
        self._applied_shutdown_setting = None
        self.run_limit_status_var = tk.StringVar(value="INACTIVE — no end time has been applied")
        self._score_window_refresh_at = 0.0
        self._total_stats_refresh_at = 0.0
        self.algo_var = tk.StringVar(value="recurrent_ppo")
        self.train_steps = tk.IntVar(value=int(config.get("ai_training_timesteps", 8192)))
        self.training_var = tk.StringVar(value="idle")
        self._build()
        self.run_minutes.trace_add("write", self._run_limit_controls_changed)
        self.shutdown_after_run.trace_add("write", self._run_limit_controls_changed)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(70, self._poll)
        self.root.after(500, self._check_run_deadline)
        self.root.after(1000, self._refresh_elapsed)
        self.root.after(8000, self._auto_scan_pending_score_screenshots)
        self.root.after(3000, self._maybe_train_ocr_from_new_corrections)
        if bool(config.get("auto_start", True)):
            self.root.after(500, self._start)

    def _device_label(self, index):
        runner = self.runners[index]
        serial = runner.config.get("device_serial") or "auto"
        model = runner.android_device.info.model if runner.android_device.info else "Android"
        return f"{model} — {serial}"

    def _add_runner(self, serial, index=None):
        child_config = dict(self.config)
        child_config["device_serial"] = serial or None
        if serial:
            child_config["scrcpy_window_title"] = f"Play2Win Live Feed [{serial}]"
        # Keep the existing database as the primary phone's store. Each extra
        # device gets its own database so attempts, score totals and settings
        # can never be attributed to or combined with another phone.
        if serial:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in serial)
            if serial not in self.device_database_map:
                if not self.device_database_map:
                    db_path = self.config.get("database", "data/play2win.sqlite3")
                else:
                    db_path = f"data/devices/{safe}/play2win.sqlite3"
                self.device_database_map[serial] = db_path
                self.device_database_map_path.parent.mkdir(parents=True, exist_ok=True)
                self.device_database_map_path.write_text(json.dumps(self.device_database_map, indent=2), encoding="utf-8")
            child_config["database"] = self.device_database_map[serial]
            if child_config["database"] != self.config.get("database", "data/play2win.sqlite3"):
                child_config["results_dir"] = f"data/devices/{safe}/results"
            existing_db = ROOT / child_config["database"]
            if existing_db.is_file():
                try:
                    with sqlite3.connect(existing_db) as conn:
                        row = conn.execute("SELECT value FROM settings WHERE key='device_serial'").fetchone()
                    prior_serial = json.loads(row[0]) if row else None
                except sqlite3.Error:
                    prior_serial = None
                if prior_serial and prior_serial != serial:
                    child_config["database"] = f"data/devices/{safe}/play2win.sqlite3"
                    self.device_database_map[serial] = child_config["database"]
                    self.device_database_map_path.write_text(json.dumps(self.device_database_map, indent=2), encoding="utf-8")
        runner = AgentRunner(child_config)
        self.runners.append(runner)
        self.device_serials.append(serial)
        try:
            excluded = runner.store.exclude_missing_score_screenshots()
            if excluded:
                runner.log("Removed %d screenshotless score entries from review; attempts remain unverified", excluded)
        except Exception as exc:
            runner.log("Could not exclude screenshotless score entries: %s", exc)
        if serial:
            runner.store.set_setting("device_serial", serial)
        return runner

    def _select_device(self, _event=None):
        index = self.device_box.current()
        if index < 0:
            return
        self.runner.select(index)
        self.image_ref = None
        self.feed.configure(image="", text=f"Showing {self._device_label(index)}")
        self.status_var.set(self.runner.status)
        self._update_screen_button()
        if hasattr(self, "stats_group"):
            self._refresh_history_device_choices(self.runner.active.config.get("device_serial"))
        self._refresh_ai({})

    def _refresh_active_history(self):
        entry = self._selected_history_entry()
        if entry is None:
            return
        stats = self._history_stats(entry)
        for key, label in getattr(self, "stats_labels", {}).items():
            value = stats.get(key)
            if key in ("last_24h", "since_program_start") and isinstance(value, dict):
                value = (f"{value['verified_points']:,} verified pts | "
                         f"{value['verified_attempts']} scored | "
                         f"{value['unverified_attempts']} unverified/unreadable")
            elif key == "score_review":
                value = f"{stats.get('reviewable_score_count', 0)} reviewable | {stats.get('excluded_missing_screenshot_count', 0)} excluded: no screenshot"
            label.configure(text=str(value if value is not None else "—"))
        if hasattr(self, "review_scores_button"):
            pending = self._pending_score_count_all()
            self.review_scores_button.configure(
                text=f"Review unverified scores from all phones ({pending})",
                state="normal")
        if hasattr(self, "score_window_label"):
            self._refresh_custom_score_window()

    def _history_entries(self):
        """Return every persisted phone database, including disconnected phones."""
        entries = []
        by_path = {}
        for serial, relative_path in self.device_database_map.items():
            path = (ROOT / relative_path).resolve()
            if not path.is_file():
                continue
            key = str(path).casefold()
            runner_index = next((i for i, runner in enumerate(self.runners)
                                 if str((ROOT / runner.config.get("database", "data/play2win.sqlite3")).resolve()).casefold() == key), None)
            runner = self.runners[runner_index] if runner_index is not None else None
            if runner is not None:
                label = f"{self._device_label(runner_index)} — live runner"
            else:
                label = f"{serial} — saved stats (phone disconnected)"
            entry = {"serial": serial, "path": path, "runner": runner,
                     "runner_index": runner_index, "label": label}
            entries.append(entry)
            by_path[key] = entry
        # Include a live runner if its database has not yet been written to the map.
        for index, runner in enumerate(self.runners):
            path = (ROOT / runner.config.get("database", "data/play2win.sqlite3")).resolve()
            if str(path).casefold() in by_path or not path.is_file():
                continue
            serial = runner.config.get("device_serial") or f"phone {index + 1}"
            entry = {"serial": serial, "path": path, "runner": runner,
                     "runner_index": index,
                     "label": f"{self._device_label(index)} — live runner"}
            entries.append(entry)
            by_path[str(path).casefold()] = entry
        return entries

    def _selected_history_entry(self):
        label = self.history_device_var.get() if hasattr(self, "history_device_var") else ""
        return self.history_device_by_label.get(label)

    def _pending_score_count_all(self):
        total = 0
        for entry in self._history_entries():
            try:
                if entry.get("runner") is not None:
                    stats = entry["runner"].store.stats("ranked")
                else:
                    stats = AttemptStore.stats_from_path_readonly(entry["path"], "ranked")
                total += int(stats.get("reviewable_score_count", 0) or 0)
            except (OSError, sqlite3.Error, ValueError):
                continue
        return total

    def _all_score_review_items(self):
        """Merge retained pending screenshots from connected and saved phones."""
        items = []
        for entry in self._history_entries():
            runner = entry.get("runner")
            if runner is not None:
                self._exclude_missing_score_entries(runner)
                phone_items = runner.store.unverified_score_queue()
            else:
                phone_items = AttemptStore.unverified_score_queue_from_path_readonly(entry["path"])
            db_path = str(Path(entry["path"]).resolve())
            db_key = db_path.casefold()
            for item in phone_items:
                item["_database_key"] = db_key
                item["_database_path"] = db_path
                item["_phone_label"] = entry["label"]
                item["_runner"] = runner
                items.append(item)
        items.sort(key=lambda item: (float(item.get("ended_at") or 0), item["_phone_label"], int(item["id"])),
                   reverse=True)
        return items

    @contextmanager
    def _score_review_store(self, item):
        """Use a live runner's store or a short-lived SQLite connection offline."""
        runner = item.get("_runner")
        if runner is not None:
            yield runner.store
            return
        path = Path(item["_database_path"])
        conn = sqlite3.connect(path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        store = object.__new__(AttemptStore)
        store.path = path
        store.db = conn
        try:
            yield store
            conn.commit()
        finally:
            conn.close()

    def _review_reader(self, item):
        runner = item.get("_runner")
        if runner is not None:
            return runner.score_reader
        from .ocr import ScoreReader
        return ScoreReader()

    def _log_score_review(self, item, message, *args):
        runner = item.get("_runner")
        (runner.log if runner is not None else self.runner.log)(message, *args)

    def _history_stats(self, entry, now=None):
        now = time.time() if now is None else float(now)
        runner = entry.get("runner")
        if runner is not None:
            stats = getattr(runner, "_stats_cache", {}) or {}
            if "total_score" not in stats:
                stats = runner.store.stats("ranked")
            else:
                stats = dict(stats)
            stats["last_24h"] = runner.store.score_period_stats(now - 86400, now, "ranked")
            stats["since_program_start"] = runner.store.score_period_stats(
                self.launch_started_at, now, "ranked")
            return stats
        return AttemptStore.stats_from_path_readonly(
            entry["path"], "ranked", since_started_at=self.launch_started_at, now=now)

    def _refresh_history_device_choices(self, prefer_serial=None):
        entries = self._history_entries()
        signature = tuple((e["serial"], str(e["path"]), e["label"]) for e in entries)
        changed = signature != self._history_devices_signature
        if changed:
            self._history_devices_signature = signature
            self.history_device_by_label = {entry["label"]: entry for entry in entries}
        if not hasattr(self, "history_device_box"):
            return
        if changed:
            self.history_device_box.configure(values=tuple(self.history_device_by_label))
        elif prefer_serial is None:
            return
        wanted = prefer_serial or self.selected_history_serial
        selected = next((entry for entry in entries if entry["serial"] == wanted), None)
        if selected is None and entries:
            active = self.runner.active.config.get("device_serial")
            selected = next((entry for entry in entries if entry["serial"] == active), entries[0])
        if selected:
            self.selected_history_serial = selected["serial"]
            self.history_device_var.set(selected["label"])
            self._refresh_active_history()
        self._refresh_total_history()

    def _select_history_device(self, _event=None):
        entry = self._selected_history_entry()
        if entry is None:
            return
        self.selected_history_serial = entry["serial"]
        self.stats_group.configure(text=f"Selected phone · score history — {entry['label']}")
        self._refresh_active_history()

    def _refresh_total_history(self):
        """Show aggregate stats for all saved phones, connected or disconnected."""
        if not hasattr(self, "total_stats_text"):
            return
        now = time.time()
        phone_stats = []
        entries = self._history_entries()
        for entry in entries:
            try:
                phone_stats.append(self._history_stats(entry, now))
            except (OSError, sqlite3.Error, ValueError) as exc:
                self.runner.log("Could not read saved stats for phone %s: %s", entry["serial"], exc)
        total = lambda key: sum(int(stats.get(key, 0) or 0) for stats in phone_stats)
        last_day = [stats.get("last_24h", {}) for stats in phone_stats]
        since_launch = [stats.get("since_program_start", {}) for stats in phone_stats]
        day_points = sum(item["verified_points"] for item in last_day)
        day_verified = sum(item["verified_attempts"] for item in last_day)
        day_unverified = sum(item["unverified_attempts"] for item in last_day)
        launch_points = sum(item["verified_points"] for item in since_launch)
        launch_verified = sum(item["verified_attempts"] for item in since_launch)
        launch_unverified = sum(item["unverified_attempts"] for item in since_launch)
        verified_attempts = sum(max(0, int(s.get("attempts", 0))
                                    - int(s.get("unverified_score_count", 0))
                                    - int(s.get("missing_score_count", 0))) for s in phone_stats)
        average = (sum(float(s.get("average_score", 0) or 0) * max(
            0, int(s.get("attempts", 0)) - int(s.get("unverified_score_count", 0))
            - int(s.get("missing_score_count", 0))) for s in phone_stats) / verified_attempts
                    if verified_attempts else 0.0)
        highest = max((int(s.get("best_score", 0) or 0) for s in phone_stats), default=0)
        text = (
            f"Phone databases included: {len(phone_stats)}  |  "
            f"Completed Ranked attempts: {total('attempts'):,}\n"
            f"All-time verified Ranked points (legacy/unverified excluded): {total('total_score'):,}  |  "
            f"Highest verified run: {highest:,}  |  Average verified score: {average:,.1f}\n"
            f"Last 24 hours: {day_points:,} verified points ({day_verified:,} scored; "
            f"{day_unverified:,} unverified/unreadable)  |  "
            f"Since this dashboard launch: {launch_points:,} verified points "
            f"({launch_verified:,} scored; {launch_unverified:,} unverified/unreadable)\n"
            f"All-time events: {total('passages'):,} passages  |  "
            f"{total('green_orbs'):,} green orbs  |  {total('blue_orbs'):,} blue orbs  |  "
            f"{total('collisions'):,} collisions  |  "
            f"{total('unverified_score_total'):,} unverified legacy points excluded from verified totals"
        )
        self.total_stats_text.configure(text=text)
        self._total_stats_refresh_at = time.monotonic()

    def _update_screen_button(self):
        if hasattr(self,"screen_button"):
            off=bool(self.runner.config.get("turn_screen_off",False))
        self.screen_button.configure(text="Turn phone screen on" if off else "Turn phone screen off")

    def _toggle_phone_display(self):
        turn_off=not bool(self.runner.config.get("turn_screen_off",False))
        try:
            self.runner.set_phone_screen_off(turn_off)
            self._update_screen_button()
            state="off (-S mirror remains active)" if turn_off else "on"
            self.status_var.set(f"{self.runner.android_device.serial}: screen {state}; game continues")
        except Exception as exc:
            self.runner.log("Screen-off request failed: %s", exc)
            messagebox.showerror("Could not change phone display", str(exc), parent=self.root)

    def _refresh_elapsed(self):
        seconds = max(0, int(time.time() - self.launch_started_at))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.launch_elapsed_var.set(f"This session running: {hours:02d}:{minutes:02d}:{seconds:02d}")
        self.root.after(1000, self._refresh_elapsed)

    def _discover_extra_devices(self):
        now = time.monotonic()
        if now - self._device_scan_at < 5:
            return
        self._device_scan_at = now
        try:
            adb = resolve_tool("adb", self.config.get("adb_path", ""))
            present = online_devices(adb)
        except Exception:
            return
        for serial in present:
            if serial in self.device_serials:
                continue
            if self.device_serials == [""] and self.runners and not self.runners[0].running:
                # The dashboard launched before a phone was attached. Bind the
                # waiting primary runner to the first phone instead of opening
                # the same SQLite database twice.
                runner = self.runners[0]
                runner.config["device_serial"] = serial
                runner.android_device.config["device_serial"] = serial
                runner.config["scrcpy_window_title"] = f"Play2Win Live Feed [{serial}]"
                runner.device_serial = serial
                self.device_serials[0] = serial
                self.device_database_map[serial] = runner.config.get("database", "data/play2win.sqlite3")
                self.device_database_map_path.parent.mkdir(parents=True, exist_ok=True)
                self.device_database_map_path.write_text(json.dumps(self.device_database_map, indent=2), encoding="utf-8")
                runner.store.set_setting("device_serial", serial)
                runner.log("Phone connected; primary runner bound to %s", serial)
                self.device_box.configure(values=[self._device_label(i) for i in range(len(self.runners))])
                if bool(self.config.get("auto_start", True)):
                    runner.start()
                continue
            runner = self._add_runner(serial, len(self.runners))
            runner.log("Additional phone discovered; independent gameplay runner is ready")
            self.device_box.configure(values=[self._device_label(i) for i in range(len(self.runners))])
            runner.set_runtime_mode(self.config.get("runtime_mode", "automation"))
            if bool(self.config.get("auto_start", True)) or any(r.running for r in self.runners if r is not runner):
                runner.start()

    # ---------------------------------------------------------------- layout
    def _build(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("AppTitle.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("AppSubtitle.TLabel", font=("Segoe UI", 9), foreground="#536174")
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 7))
        style.configure("MetricName.TLabel", foreground="#536174")
        style.configure("MetricValue.TLabel", font=("Segoe UI", 9, "bold"))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(self.root, padding=(14, 10, 14, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        title_block = ttk.Frame(header)
        title_block.grid(row=0, column=0, sticky="w")
        ttk.Label(title_block, text="Play2Win", style="AppTitle.TLabel").pack(anchor="w")
        ttk.Label(title_block, text="Phone control · live status · score history",
                  style="AppSubtitle.TLabel").pack(anchor="w", pady=(1, 0))
        status_block = ttk.Frame(header)
        status_block.grid(row=0, column=1, sticky="e", padx=(12, 0))
        ttk.Label(status_block, text="RUN STATUS", style="MetricName.TLabel").grid(row=0, column=0, sticky="e")
        ttk.Label(status_block, textvariable=self.status_var, font=("Segoe UI", 10, "bold"),
                  wraplength=230, justify="right").grid(row=1, column=0, sticky="e")
        ttk.Label(status_block, textvariable=self.mode_var, style="AppSubtitle.TLabel",
                  wraplength=230, justify="right").grid(row=2, column=0, sticky="e", pady=(2, 0))
        ttk.Label(status_block, textvariable=self.launch_elapsed_var, style="AppSubtitle.TLabel",
                  justify="right").grid(row=3, column=0, sticky="e", pady=(2, 0))
        self.access_status_label = ttk.Label(status_block, textvariable=self.ranked_access_var,
                                             font=("Segoe UI", 9, "bold"), justify="right")
        self.access_status_label.grid(row=4, column=0, sticky="e", pady=(3, 0))

        content = ttk.Frame(self.root)
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=5)
        content.columnconfigure(1, weight=4)
        content.rowconfigure(0, weight=1)
        left = ttk.Frame(content, padding=(12, 4, 8, 10))
        self.feed_panel=left
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(content, padding=(4, 4, 12, 10))
        right.grid(row=0, column=1, sticky="nsew")
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        feed_header=ttk.Frame(left)
        feed_header.grid(row=0,column=0,sticky="ew",pady=(0,8))
        feed_header.columnconfigure(0,weight=1)
        ttk.Label(feed_header,text="Live phone screen",font=("Segoe UI",13,"bold")).grid(row=0,column=0,sticky="w")
        ttk.Checkbutton(feed_header,text="Hide preview (phone and stats keep running)",
                        variable=self.hide_video_preview_var,
                        command=self._toggle_video_preview).grid(row=1,column=0,columnspan=2,sticky="w",pady=(3,0))
        self.feed = ttk.Label(left, text="The phone screen appears here after you start.", anchor="center",
                              background="#090d18", foreground="#eaf4ff")
        self.feed_hidden_label=ttk.Label(left,text="Preview hidden. Phone capture and automation continue.")
        if self.hide_video_preview_var.get():
            left.rowconfigure(1,weight=0)
            self.feed_hidden_label.grid(row=1,column=0,sticky="w",pady=4)
        else:
            left.rowconfigure(1,weight=1)
            self.feed.grid(row=1,column=0,sticky="nsew")
        ttk.Label(left, textvariable=self.detail_var, wraplength=620,
                  style="AppSubtitle.TLabel").grid(row=2, column=0, sticky="ew", pady=(8, 0))

        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True)
        self.control_tab = self._scrollable_tab(notebook, "Control")
        self.ai_tab = self._scrollable_tab(notebook, "AI & training")
        self.history_tab = self._scrollable_tab(notebook, "Score history")
        self._build_control(self.control_tab)
        self._build_ai(self.ai_tab)
        self._build_history(self.history_tab)
        self._update_banner()

    def _scrollable_tab(self, notebook, title):
        shell = ttk.Frame(notebook)
        canvas = tk.Canvas(shell, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(shell, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        shell.rowconfigure(0, weight=1)
        shell.columnconfigure(0, weight=1)
        inner = ttk.Frame(canvas, padding=10)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _event, c=canvas: c.configure(scrollregion=c.bbox("all")))
        canvas.bind("<Configure>", lambda event, c=canvas, item=window_id:
                    c.itemconfigure(item, width=event.width))
        canvas.bind("<Enter>", lambda _event, c=canvas:
                   c.bind_all("<MouseWheel>", lambda wheel: c.yview_scroll(int(-wheel.delta / 120), "units")))
        canvas.bind("<Leave>", lambda _event: self.root.unbind_all("<MouseWheel>"))
        notebook.add(shell, text=title)
        return inner

    def _build_control(self, frame):
        frame.columnconfigure(0, weight=1)
        summary = ttk.LabelFrame(frame, text="Ranked play status", padding=9, style="Section.TLabelframe")
        summary.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        summary.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(summary, textvariable=self.status_var,
                                      wraplength=390, font=("Segoe UI", 11, "bold"))
        self.status_label.grid(row=0, column=0, sticky="ew")
        self.observation_banner = ttk.Label(summary, text="", foreground="#b03030",
                                            font=("Segoe UI", 9, "bold"), wraplength=390)
        self.observation_banner.grid(row=1, column=0, sticky="w", pady=(4, 0))

        selection = ttk.LabelFrame(frame, text="Mode and phone", padding=9, style="Section.TLabelframe")
        selection.grid(row=1, column=0, sticky="ew", pady=4)
        selection.columnconfigure(1, weight=1)
        ttk.Label(selection, text="Play mode").grid(row=0, column=0, sticky="w", pady=3)
        self.mode_box = ttk.Combobox(selection, textvariable=self.mode_var, values=tuple(MODE_LABELS.values()),
                                     state="readonly")
        self.mode_box.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=3)
        self.mode_box.bind("<<ComboboxSelected>>", self._mode_changed)
        ttk.Label(selection, text="Connected phone").grid(row=1, column=0, sticky="w", pady=3)
        self.device_box = ttk.Combobox(selection, textvariable=self.device_var,
                                       values=[self._device_label(i) for i in range(len(self.runners))],
                                       state="readonly")
        self.device_box.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=3)
        self.device_box.bind("<<ComboboxSelected>>", self._select_device)
        self.screen_button=ttk.Button(selection, text="Turn phone screen off", command=self._toggle_phone_display)
        self.screen_button.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self._update_screen_button()

        controls = ttk.LabelFrame(frame, text="Run controls", padding=9, style="Section.TLabelframe")
        controls.grid(row=2, column=0, sticky="ew", pady=4)
        buttons = ttk.Frame(controls); buttons.grid(row=0, column=0, sticky="ew")
        for column in range(3):
            buttons.columnconfigure(column, weight=1)
        ttk.Button(buttons, text="START", style="Primary.TButton", command=self._start).grid(row=0, column=0, sticky="ew", padx=(0, 3))
        ttk.Button(buttons, text="Pause / resume", command=lambda: self.runner.pause()).grid(row=0, column=1, sticky="ew", padx=3)
        ttk.Button(buttons, text="STOP", command=lambda: self.runner.stop()).grid(row=0, column=2, sticky="ew", padx=(3, 0))
        ttk.Button(controls, text="Restart current attempt", command=lambda: self.runner.request_restart()).grid(
            row=1, column=0, sticky="ew", pady=(6, 2))
        ttk.Label(controls, textvariable=self.launch_elapsed_var, style="AppSubtitle.TLabel").grid(
            row=2, column=0, sticky="w", pady=(3, 0))

        safety = ttk.LabelFrame(frame, text="Permission and recovery", padding=9, style="Section.TLabelframe")
        safety.grid(row=3, column=0, sticky="ew", pady=4)
        ttk.Checkbutton(safety, text="I authorize Ranked automation under the game rules",
                        variable=self.auth_var, command=self._set_authorization).grid(row=0, column=0, sticky="w")
        ttk.Label(safety, text="Input stays disabled until this is checked.",
                  style="AppSubtitle.TLabel").grid(row=1, column=0, sticky="w", padx=(24, 0))
        ttk.Checkbutton(safety, text="Automatically retry after a failed attempt", variable=self.auto_var,
                        command=lambda: self.runner.set_auto_restart(self.auto_var.get())).grid(
                            row=2, column=0, sticky="w", pady=(5, 0))

        tools = ttk.LabelFrame(frame, text="Data tools", padding=9, style="Section.TLabelframe")
        tools.grid(row=4, column=0, sticky="ew", pady=4)
        for column in range(3):
            tools.columnconfigure(column, weight=1)
        ttk.Button(tools, text="Label event", command=self._label_event).grid(row=0, column=0, sticky="ew", padx=(0, 3))
        ttk.Button(tools, text="Correct detection", command=self._correct_detection).grid(row=0, column=1, sticky="ew", padx=3)
        ttk.Button(tools, text="Export data", command=self._export_observations).grid(row=0, column=2, sticky="ew", padx=(3, 0))

        limits = ttk.LabelFrame(frame, text="Schedule and shutdown", padding=9, style="Section.TLabelframe")
        limits.grid(row=5, column=0, sticky="ew", pady=4)
        limits.columnconfigure(0, weight=1)
        ttk.Label(limits, text="Maximum attempts · 0 = unlimited").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Spinbox(limits, from_=0, to=100000, textvariable=self.max_attempts, width=8,
                    command=self._save_limits).grid(row=0, column=1, sticky="e", padx=(8, 0))
        ttk.Label(limits, text="Delay between attempts (seconds)").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Spinbox(limits, from_=0, to=60, increment=.5, textvariable=self.delay, width=8,
                    command=self._save_limits).grid(row=1, column=1, sticky="e", padx=(8, 0))
        ttk.Label(limits, text="End after (minutes) · 0 = no time limit").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Spinbox(limits, from_=0, to=10080, increment=5, textvariable=self.run_minutes, width=8).grid(
            row=2, column=1, sticky="e", padx=(8, 0))
        ttk.Checkbutton(limits, text="Shut down the computer after the run ends",
                        variable=self.shutdown_after_run).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 2))
        ttk.Button(limits, text="Apply schedule", style="Primary.TButton",
                   command=self._apply_run_options).grid(row=4, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self.run_limit_status_label = ttk.Label(limits, textvariable=self.run_limit_status_var,
                                                wraplength=390, justify="left")
        self.run_limit_status_label.grid(row=5, column=0, columnspan=2, sticky="w", pady=(5, 0))
        ttk.Button(limits, text="Cancel scheduled shutdown", command=self._cancel_shutdown).grid(
            row=6, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        live = ttk.LabelFrame(frame, text="Live game and capture", padding=9, style="Section.TLabelframe")
        live.grid(row=6, column=0, sticky="ew", pady=4)
        live.columnconfigure(0, weight=1)
        live.columnconfigure(1, weight=1)
        self.metric_labels = {}
        metric_groups = (
            ("Game", (("device", "Connected phone"), ("state", "Current game state"), ("current_score", "Verified score"),
                      ("shields", "Shields remaining"), ("decision", "Current control action"),
                      ("attempt_seconds", "Time in current attempt"), ("passages", "Obstacle passages"))),
            ("Player movement and screen capture", (("player", "Player vertical position"), ("velocity", "Player vertical speed"),
                      ("risk", "Estimated collision risk · 0 low / 1 high"), ("fps", "Screen capture rate · FPS"),
                      ("capture_age_ms", "Latest frame age · ms"), ("processing_ms", "Decision processing time · ms"),
                      ("tap_delivery", "Tap delivery rate · last 24 hours"), ("trajectory_memory", "Saved route patterns"))),
        )
        for column, (title, fields) in enumerate(metric_groups):
            group = ttk.LabelFrame(live, text=title, padding=7, style="Section.TLabelframe")
            group.grid(row=0, column=column, sticky="nsew", padx=(0, 4) if column == 0 else (4, 0))
            group.columnconfigure(0, weight=1)
            for row, (key, label) in enumerate(fields):
                ttk.Label(group, text=label, style="MetricName.TLabel").grid(row=row, column=0, sticky="w", pady=2)
                value = ttk.Label(group, text="—", wraplength=170, justify="right", style="MetricValue.TLabel")
                value.grid(row=row, column=1, sticky="e", padx=(8, 0), pady=2)
                self.metric_labels[key] = value

    def _toggle_video_preview(self):
        """Hide the dashboard video widget while keeping capture and stats live."""
        hidden=bool(self.hide_video_preview_var.get())
        self.runner.show_video_preview=not hidden
        self.runner.config["hide_video_preview"]=hidden
        self.config["hide_video_preview"]=hidden
        try:
            self.runner.store.set_setting("hide_video_preview",hidden)
        except Exception as exc:
            self.runner.log("Could not save dashboard video preference: %s",exc)
        if hidden:
            self.feed_panel.rowconfigure(1,weight=0)
            self.feed.grid_remove()
            self.feed_hidden_label.grid(row=1,column=0,sticky="w",pady=4)
        else:
            self.feed_panel.rowconfigure(1,weight=1)
            self.feed_hidden_label.grid_remove()
            self.feed.grid(row=1,column=0,sticky="nsew")
        self.image_ref=None
        self.runner.log("Dashboard live video preview %s; stats and phone capture continue",
                        "hidden" if hidden else "shown")

    def _build_ai(self, frame):
        frame.columnconfigure(0, weight=1)
        info = ttk.LabelFrame(frame, text="AI policy status", padding=9, style="Section.TLabelframe")
        info.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        info.columnconfigure(1, weight=1)
        self.ai_labels = {}
        fields = (("policy", "Policy in use"), ("checkpoint", "Loaded checkpoint"),
                  ("transitions", "Real-phone transitions"), ("algorithm", "Training algorithm"),
                  ("timesteps", "Simulator training steps"), ("gradient_updates", "Gradient updates"),
                  ("mean_passages", "Best evaluation passages"), ("mean_reward", "Best evaluation reward"),
                  ("promoted_at", "Last promotion"), ("best_checkpoint", "Best checkpoint"))
        for i, (key, label) in enumerate(fields):
            ttk.Label(info, text=label, style="MetricName.TLabel").grid(row=i, column=0, sticky="w", pady=2)
            value = ttk.Label(info, text="—", wraplength=240, justify="right", style="MetricValue.TLabel")
            value.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=2)
            self.ai_labels[key] = value

        ttk.Label(frame, text="Training below runs in the simulator. It does not control the phone or count as real-game experience.",
                  wraplength=390, style="AppSubtitle.TLabel", justify="left").grid(
                      row=1, column=0, sticky="ew", pady=(2, 8))
        train = ttk.LabelFrame(frame, text="Train in simulator", padding=9, style="Section.TLabelframe")
        train.grid(row=2, column=0, sticky="ew", pady=4)
        train.columnconfigure(1, weight=1)
        ttk.Label(train, text="Algorithm").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Combobox(train, textvariable=self.algo_var, values=("recurrent_ppo", "ppo", "dqn"),
                     state="readonly").grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=3)
        ttk.Label(train, text="Training steps").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Spinbox(train, from_=512, to=200000, increment=512, textvariable=self.train_steps,
                    width=10).grid(row=1, column=1, sticky="e", padx=(10, 0), pady=3)
        buttons = ttk.Frame(train); buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text="Start training", style="Primary.TButton", command=self._start_training).pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(buttons, text="Stop training", command=self._stop_training).pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        ttk.Button(train, text="Reload saved policy", command=self._reload_policy).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        ttk.Label(train, textvariable=self.training_var, wraplength=390).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(7, 0))
        ttk.Label(frame, text="A candidate checkpoint is promoted only after evaluation beats the saved best result.",
                  wraplength=390, style="AppSubtitle.TLabel", justify="left").grid(
                      row=3, column=0, sticky="ew", pady=(6, 0))

    def _build_history(self, frame):
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(3, weight=1)
        total_box = ttk.LabelFrame(frame, text="All phones · Ranked totals", padding=9, style="Section.TLabelframe")
        total_box.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        total_box.columnconfigure(0, weight=1)
        self.total_stats_text = ttk.Label(total_box, text="Calculating totals…",
                                          justify="left", wraplength=440,
                                          font=("Segoe UI", 10))
        self.total_stats_text.grid(row=0, column=0, sticky="ew")
        self._refresh_total_history()
        phone_row = ttk.Frame(frame)
        phone_row.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(phone_row, text="Per-phone history").pack(side="left")
        self.history_device_var = tk.StringVar(value="")
        self.history_device_box = ttk.Combobox(phone_row, textvariable=self.history_device_var,
                                               state="readonly", width=46)
        self.history_device_box.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.history_device_box.bind("<<ComboboxSelected>>", self._select_history_device)
        stats = ttk.LabelFrame(frame, text="Selected phone · score history", padding=9, style="Section.TLabelframe")
        stats.grid(row=2, column=0, sticky="ew", pady=(7, 0))
        self.stats_group = stats
        stats.columnconfigure(0, weight=1)
        self.stats_labels = {}
        keys = (("attempts", "Completed attempts"), ("total_score", "Verified score total"),
                ("last_24h", "Verified score · last 24 hours"), ("since_program_start", "Verified score · this launch"),
                ("unverified_score_total", "Unverified legacy points · excluded from totals"),
                ("score_review", "Screenshots ready to review / excluded without screenshot"),
                ("best_score", "Highest verified score"), ("average_score", "Average verified score"),
                ("last_score", "Last verified score"), ("best_duration", "Longest survival · seconds"),
                ("passages", "Obstacle passages"), ("green_orbs", "Green orbs collected"),
                ("blue_orbs", "Blue orbs collected"), ("collisions", "Shield hits / collisions"))
        for i, (key, label) in enumerate(keys):
            ttk.Label(stats, text=label, style="MetricName.TLabel", wraplength=300).grid(row=i, column=0, sticky="w", pady=2)
            value = ttk.Label(stats, text="—", font=("Segoe UI", 10, "bold"), justify="right")
            value.grid(row=i, column=1, sticky="e", padx=(8, 0))
            self.stats_labels[key] = value
        self.review_scores_button = ttk.Button(stats, text="Review unverified scores from all phones",
                                                style="Primary.TButton",
                                                command=self._open_score_review)
        self.review_scores_button.grid(row=len(keys), column=0, columnspan=2, sticky="ew", pady=(6, 0))
        window = ttk.LabelFrame(stats, text="Custom score range · both phones", padding=8, style="Section.TLabelframe")
        window.grid(row=len(keys) + 1, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        window.columnconfigure(0, weight=1)
        range_row = ttk.Frame(window)
        range_row.grid(row=0, column=0, sticky="ew")
        ttk.Label(range_row, text="Show verified points from the last").pack(side="left")
        saved_hours = self.runner.store.get_setting("score_window_hours", 8)
        try:
            saved_hours = min(720, max(1, int(saved_hours)))
        except (TypeError, ValueError):
            saved_hours = 8
        self.score_window_hours = tk.IntVar(value=saved_hours)
        ttk.Spinbox(range_row, from_=1, to=720, increment=1, width=5,
                    textvariable=self.score_window_hours).pack(side="left", padx=(6, 4))
        ttk.Label(range_row, text="hours").pack(side="left")
        ttk.Button(range_row, text="Apply range", style="Primary.TButton",
                   command=lambda: self._refresh_custom_score_window(save=True)).pack(side="left", padx=(8, 0))
        self.score_window_label = ttk.Label(window, text="", font=("Segoe UI", 10, "bold"))
        self.score_window_label.grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.score_window_detail = ttk.Label(window, text="", wraplength=360)
        self.score_window_detail.grid(row=2, column=0, sticky="w")
        logbox = ttk.LabelFrame(frame, text="Recent activity", padding=7, style="Section.TLabelframe")
        logbox.grid(row=3, column=0, sticky="nsew", pady=8)
        self.log_text = tk.Text(logbox, height=10, wrap="word", state="disabled", font=("Consolas", 8))
        self.log_text.pack(fill="both", expand=True)
        self._refresh_history_device_choices(self.runner.active.config.get("device_serial"))

    # --------------------------------------------------------------- actions
    def _mode_changed(self, event=None):
        """Apply a mode the user picks, including while the agent is running."""
        mode = MODE_KEYS.get(self.mode_var.get(), "automation")
        missing_policy = [r.android_device.serial or r.config.get("device_serial", "?") for r in self.runners
                          if mode == "ai" and not r.learned_policy]
        if missing_policy:
            messagebox.showwarning(
                "No AI checkpoint",
                "AI mode needs a trained checkpoint. Load one from the AI tab first;\n"
                "missing on: " + ", ".join(missing_policy) + ".\n"
                "the mode was left unchanged.", parent=self.root)
            self.mode_var.set(MODE_LABELS.get(self.runner.runtime_mode, MODE_LABELS['automation']))
            return
        for runner in self.runners:
            runner.set_runtime_mode(mode)
        self._update_banner()
        self.status_var.set(self.runner.status)
        self.detail_var.set(
            f"Mode: {MODE_LABELS[mode]} | "
            f"{'Ranked input enabled' if self.runner.automation_allowed else 'no gameplay input will be sent'}"
        )
        self.runner.log("Runtime mode changed to %s", MODE_LABELS[mode])

    def _save_limits(self):
        try:
            max_attempts = max(0, int(self.max_attempts.get()))
            delay = max(0, min(60, float(self.delay.get())))
            run_duration = max(0, int(self.run_minutes.get()))
        except (tk.TclError, TypeError, ValueError):
            messagebox.showerror("Invalid run limit", "Enter a whole number of minutes (0 means no time limit).",
                                 parent=self.root)
            return False
        self.runner.config["max_attempts"] = max_attempts
        self.runner.config["attempt_delay_s"] = delay
        for runner in self.runners:
            runner.config["max_attempts"] = max_attempts
            runner.config["attempt_delay_s"] = delay
        self.config["run_duration_minutes"] = run_duration
        self.config["shutdown_after_run"] = bool(self.shutdown_after_run.get())
        (ROOT / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        return True

    def _run_limit_controls_changed(self, *_):
        self._refresh_run_limit_status()

    def _refresh_run_limit_status(self):
        if self._applied_run_minutes is None:
            active = False
            applied_minutes = 0
        else:
            applied_minutes = self._applied_run_minutes
            active = self._run_deadline is not None
        try:
            selected_minutes = int(self.run_minutes.get())
        except (tk.TclError, ValueError):
            selected_minutes = -1
        pending = (selected_minutes != applied_minutes or
                   bool(self.shutdown_after_run.get()) != bool(self._applied_shutdown_setting))
        if active:
            remaining = max(0, int(self._run_deadline - time.monotonic()))
            end_time = datetime.datetime.now().astimezone() + datetime.timedelta(seconds=remaining)
            hours, remainder = divmod(remaining, 3600)
            minutes = remainder // 60
            shutdown_text = "PC shutdown enabled" if self._applied_shutdown_setting else "PC stays on"
            text = f"ACTIVE — ends at {end_time:%H:%M} (in {hours}h {minutes:02d}m); {shutdown_text}."
            color = "#16723c"
        else:
            text = "INACTIVE — no end time is applied; the program will keep running."
            color = "#555555"
        if pending:
            text += " Settings changed; press Apply end time to use them."
            color = "#a05a00"
        self.run_limit_status_var.set(text)
        if hasattr(self, "run_limit_status_label"):
            self.run_limit_status_label.configure(foreground=color)

    def _apply_run_options(self):
        if not self._save_limits():
            return
        minutes = max(0, int(self.run_minutes.get()))
        self._run_deadline = time.monotonic() + minutes * 60 if minutes else None
        self._applied_run_minutes = minutes
        self._applied_shutdown_setting = bool(self.shutdown_after_run.get())
        self._shutdown_due = False
        if minutes:
            shutdown_text = "; computer shuts down at expiry" if self.shutdown_after_run.get() else "; computer stays on"
            self.status_var.set(f"Applied: run ends in {minutes} minutes{shutdown_text}")
            self.runner.log("Run limit applied: %d minutes; shutdown_on_expiry=%s", minutes, self.shutdown_after_run.get())
        else:
            self.status_var.set("Applied: no run time limit; computer will stay on")
            self.runner.log("Run time limit cleared")
        self._refresh_run_limit_status()

    def _set_authorization(self):
        value = set_ranked_authorization(self.config, self.auth_var.get())
        for runner in self.runners:
            set_ranked_authorization(runner.config, value)
            runner.automation_allowed = ranked_input_allowed(runner.config, runner.runtime_mode)
        try:
            (ROOT / "config.json").write_text(json.dumps(self.config, indent=2) + "\n", encoding="utf-8")
            saved = "saved"
        except OSError as exc:
            saved = f"session only; could not save config: {exc}"
        if self.runner.automation_allowed:
            self.runner.status = "Ranked input authorized"
            self.detail_var.set(f"Game-rules confirmation and Ranked input authorization active for {MODE_LABELS.get(self.runner.runtime_mode, self.runner.runtime_mode)}; {saved}.")
            self.runner.log("Ranked input authorization enabled (%s)", saved)
        else:
            self.detail_var.set("Ranked input disabled. Confirm the game rules, authorize Ranked play, and select Ranked Automation or AI mode.")
            self.runner.log("Ranked input authorization disabled (%s)", saved)
        self._update_banner()

    def _update_banner(self):
        mode = self.runner.runtime_mode
        if not self.runner.automation_allowed:
            text = f"{MODE_LABELS.get(mode, mode)} selected — RANKED INPUT DISABLED (authorization not established)"
            access = "Ranked input: OFF · authorization needed"
            access_color = "#b03030"
        elif mode == "ai":
            text = "AI POLICY ACTIVE — taps are chosen by the loaded checkpoint"
            access = "Ranked input: ON · AI policy"
            access_color = "#1a7f37"
        else:
            text = "AUTOMATION MODE — heuristic controller is tapping"
            access = "Ranked input: ON · Automation"
            access_color = "#1a7f37"
        self.observation_banner.configure(text=text,
                                          foreground="#b03030" if "ONLY" in text or "DISABLED" in text else "#1a7f37")
        self.ranked_access_var.set(access)
        if hasattr(self, "access_status_label"):
            self.access_status_label.configure(foreground=access_color)

    def _start(self):
        if not self._save_limits():
            return
        mode = MODE_KEYS.get(self.mode_var.get(), "automation")
        missing_policy = [r.android_device.serial or r.config.get("device_serial", "?") for r in self.runners
                          if mode == "ai" and not r.learned_policy]
        if missing_policy:
            messagebox.showerror(
                "No AI checkpoint",
                "AI mode needs a trained checkpoint.\n\nTrain one from the AI tab, or wait for the "
                "promotion gate to write checkpoints/gameplay/active/policy.zip. Missing on: " + ", ".join(missing_policy),
                parent=self.root)
            return
        for runner in self.runners:
            runner.set_runtime_mode(mode)
        self._update_banner()
        self._apply_run_options()
        for runner in self.runners:
            runner.start()

    def _check_run_deadline(self):
        if self._run_deadline is not None and time.monotonic() >= self._run_deadline:
            self._run_deadline = None
            self._shutdown_due = bool(self.shutdown_after_run.get())
            self.status_var.set("Time limit reached; finishing current attempt and stopping")
            self.runner.log("Run duration limit reached; stopping all device agents")
            for runner in self.runners:
                runner.stop()
        self._refresh_run_limit_status()
        if self._shutdown_due and not any(r.running for r in self.runners):
            self._shutdown_due = False
            try:
                # The host must remain on until every ADB-visible phone has
                # accepted a full Android power-off and disappeared from ADB.
                self.status_var.set("Run ended; powering off connected Android phones before computer shutdown…")
                self._stop_training()
                powered_off = self._power_off_connected_phones()
                self.runner.log("Phone power-off prerequisite satisfied for %s",
                                ", ".join(powered_off) if powered_off else "no connected phones")
                result = subprocess.run(["shutdown.exe", "/s", "/t", "60", "/c",
                                         "Play2Win timed run finished; connected Android phones were powered off. Shutdown in 60 seconds; run shutdown /a to cancel."],
                                        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"shutdown.exe exited {result.returncode}")
                self.runner.log("Timed run ended; connected Android phones are off; Windows shutdown scheduled with 60-second cancellation window")
                self.status_var.set("Run ended; phones are off. App is closing and Windows shutdown is scheduled in 60 seconds (shutdown /a cancels)")
                for runner in self.runners:
                    runner.close()
                self.root.destroy()
                return
            except Exception as exc:
                self.status_var.set(f"Run ended; computer left on because phone power-off or shutdown verification failed: {exc}")
                self.runner.log("Timed shutdown aborted; phone-off prerequisite or host shutdown failed: %s", exc)
        self.root.after(500, self._check_run_deadline)

    def _power_off_connected_phones(self):
        """Power off and verify every phone currently authorized in ADB."""
        adb = resolve_tool("adb", self.config.get("adb_path", ""))
        serials = online_devices(adb)
        completed = []
        failures = []
        for serial in serials:
            runner = next((r for r in self.runners
                           if (r.android_device.serial or r.config.get("device_serial")) == serial), None)
            device = runner.android_device if runner is not None else AndroidDevice(
                {**self.config, "adb_path": adb, "device_serial": serial},
                (runner.log if runner is not None else self.runner.log))
            device.serial = serial
            try:
                device.power_off(timeout=float(self.config.get("phone_poweroff_timeout_s", 45)))
                completed.append(serial)
            except Exception as exc:
                failures.append(f"{serial}: {exc}")
        still_online = online_devices(adb)
        if failures or still_online:
            details = failures + (["still online: " + ", ".join(still_online)] if still_online else [])
            raise RuntimeError("; ".join(details))
        return completed

    def _cancel_shutdown(self):
        try:
            subprocess.run(["shutdown.exe", "/a"], check=False, capture_output=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.status_var.set("Pending Windows shutdown cancelled (if one was scheduled)")
        except Exception as exc:
            messagebox.showerror("Shutdown cancel failed", str(exc), parent=self.root)

    def _reload_policy(self):
        if self.runner.reload_policy():
            self.runner.log("Policy reloaded: %s", self.runner.learned_policy_path)
        else:
            self.runner.log("No checkpoint was loaded")
        self._refresh_ai({})

    def _start_training(self):
        if self.training_proc and self.training_proc.poll() is None:
            return
        algorithm = self.algo_var.get()
        steps = max(512, int(self.train_steps.get()))
        (ROOT / "logs").mkdir(parents=True, exist_ok=True)
        log_path = ROOT / "logs" / f"train_{algorithm}.log"
        self._train_log = log_path.open("w", encoding="utf-8")
        self.training_proc = subprocess.Popen(
            [sys.executable, "-m", "play2win.main", "--mode", "train",
             "--algorithm", algorithm, "--timesteps", str(steps)],
            cwd=str(ROOT), stdout=self._train_log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.training_var.set(f"training {algorithm} for {steps} steps (log: logs/{log_path.name})")
        self.runner.log("Started %s simulator training for %d steps", algorithm, steps)

    def _stop_training(self):
        if self.training_proc and self.training_proc.poll() is None:
            self.training_proc.terminate()
            try:
                self.training_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.training_proc.kill()
            self.training_var.set("training stopped")
            self.runner.log("Simulator training stopped")

    def _poll_training(self):
        if self.training_proc is None:
            return
        code = self.training_proc.poll()
        if code is None:
            return
        if self._train_log:
            self._train_log.close()
            self._train_log = None
        self.training_proc = None
        self.training_var.set(f"training finished (exit {code})")
        self.runner.log("Simulator training finished with exit code %s", code)
        if self.runner.reload_policy():
            self.runner.log("Promoted policy loaded: %s", self.runner.learned_policy_path)

    def _label_event(self):
        kinds = ("attempt_start", "obstacle_passage", "collision", "shield_consumption",
                 "green_orb_collection", "blue_orb_collection", "power_up_activation", "death", "other")
        kind = simpledialog.askstring("Label observation event", "Event type:\n" + ", ".join(kinds), parent=self.root)
        if not kind:
            return
        note = simpledialog.askstring("Event note", "Optional note", parent=self.root) or ""
        try:
            oid = self.runner.store.latest_observation_id()
            self.runner.store.label(oid, self.runner.attempt_id, kind.strip(), note=note)
            self.runner.log("Manual event label: %s at observation %s", kind, oid)
        except Exception as exc:
            messagebox.showerror("Could not save label", str(exc), parent=self.root)

    def _correct_detection(self):
        field = simpledialog.askstring("Correct detection", "Field (player, gap, shields, blue_progress, power_active, orbs)", parent=self.root)
        if not field:
            return
        value = simpledialog.askstring("Correct detection", "Correct value as JSON (example: [0.4,0.6] or 2)", parent=self.root)
        if value is None:
            return
        try:
            parsed = json.loads(value)
            oid = self.runner.store.latest_observation_id()
            self.runner.store.label(oid, self.runner.attempt_id, "detection_correction",
                                    field.strip(), parsed, True, "manual user correction")
            self.runner.log("Detection correction saved: %s at observation %s", field, oid)
        except Exception as exc:
            messagebox.showerror("Invalid correction", str(exc), parent=self.root)

    def _export_observations(self):
        target = filedialog.asksaveasfilename(parent=self.root, title="Export observation dataset",
                                              defaultextension=".jsonl", initialfile="play2win_observations.jsonl",
                                              filetypes=[("JSON Lines", "*.jsonl")])
        if not target:
            return
        try:
            raw, labels = self.runner.store.export_dataset(target)
            messagebox.showinfo("Dataset exported", f"Observations: {raw}\nLabels: {labels}", parent=self.root)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.root)

    def _open_score_review(self):
        if self.score_review_window and self.score_review_window.winfo_exists():
            self.score_review_window.lift()
            self._refresh_score_review_queue()
            return
        try:
            self.score_review_items = self._all_score_review_items()
        except Exception as exc:
            messagebox.showerror("Could not load score review queue", str(exc), parent=self.root)
            return
        if not self.score_review_items:
            messagebox.showinfo("Score review", "There are no unverified completed Ranked scores to review.",
                                parent=self.root)
            return
        self.score_review_index = 0
        win = tk.Toplevel(self.root)
        self.score_review_window = win
        win.title("Verify scores · all phones")
        win.geometry("700x900")
        win.minsize(620, 700)
        win.transient(self.root)
        win.columnconfigure(0, weight=1)
        win.rowconfigure(3, weight=1)
        self.score_review_heading = ttk.Label(win, text="", font=("Segoe UI", 12, "bold"))
        self.score_review_heading.grid(row=0, column=0, sticky="w", padx=12, pady=(12, 4))
        ttk.Label(win, text="Check the screenshot, enter the printed score, then confirm. OCR suggestions stay unverified until confirmed.",
                  wraplength=640, foreground="#536174").grid(row=1, column=0, sticky="w", padx=12, pady=3)
        self.score_review_details = ttk.Label(win, text="", justify="left", wraplength=640)
        self.score_review_details.grid(row=2, column=0, sticky="ew", padx=12, pady=4)
        self.score_review_image = ttk.Label(win, text="", anchor="center")
        self.score_review_image.grid(row=3, column=0, sticky="nsew", padx=12, pady=6)
        entry_frame = ttk.Frame(win, padding=(12, 4))
        entry_frame.grid(row=4, column=0, sticky="ew")
        entry_frame.columnconfigure(1, weight=1)
        ttk.Label(entry_frame, text="Correct score").grid(row=0, column=0, sticky="w")
        self.score_review_value = tk.StringVar()
        self.score_review_entry = ttk.Entry(entry_frame, textvariable=self.score_review_value)
        self.score_review_entry.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.score_review_feedback = ttk.Label(win, text="", wraplength=640)
        self.score_review_feedback.grid(row=5, column=0, sticky="ew", padx=12, pady=4)
        scan_row = ttk.Frame(win, padding=(12, 4, 12, 4))
        scan_row.grid(row=6, column=0, sticky="ew")
        self.scan_score_ocr_button = ttk.Button(
            scan_row, text="Scan all screenshots",
            command=self._scan_pending_score_screenshots)
        self.scan_score_ocr_button.pack(side="left", padx=3)
        self.train_score_ocr_button = ttk.Button(scan_row, text="Train OCR from confirmed scores",
                                                 command=self._train_score_ocr_from_corrections)
        self.train_score_ocr_button.pack(side="left", padx=3)
        buttons = ttk.Frame(win, padding=(12, 4, 12, 12))
        buttons.grid(row=7, column=0, sticky="ew")
        ttk.Button(buttons, text="Previous", command=self._score_review_previous).pack(side="left", padx=3)
        ttk.Button(buttons, text="Skip", command=self._score_review_next).pack(side="left", padx=3)
        ttk.Button(buttons, text="Suggest with OCR", command=self._retry_score_ocr).pack(side="left", padx=3)
        ttk.Button(buttons, text="Refresh queue", command=self._refresh_score_review_queue).pack(side="left", padx=3)
        ttk.Button(buttons, text="Confirm score & next", style="Primary.TButton",
                   command=self._confirm_reviewed_score).pack(side="right", padx=3)
        ttk.Button(buttons, text="Close", command=win.destroy).pack(side="right", padx=3)
        win.bind("<Return>", lambda _event: self._confirm_reviewed_score())
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        self._show_score_review_item()

    def _scan_pending_score_screenshots(self):
        """Manually scan pending result screenshots across all saved phones."""
        if not self.score_review_window or not self.score_review_window.winfo_exists():
            return
        if getattr(self,"_score_ocr_scan_running",False):
            return
        try:
            items=self._all_score_review_items()
        except Exception as exc:
            self.score_review_feedback.configure(text=f"Could not prepare the OCR scan: {exc}")
            return
        if not items:
            self.score_review_feedback.configure(text="No pending screenshots remain to scan.")
            return
        self._start_score_ocr_scan(None, items, automatic=False)

    def _auto_scan_pending_score_screenshots(self):
        """Automatically inspect new pending screenshots from every phone."""
        try:
            if not self._score_ocr_scan_running:
                all_items = self._all_score_review_items()
                fresh = []
                for item in all_items:
                    key = item["_database_key"]
                    seen = self._score_ocr_auto_scanned_ids.setdefault(key, set())
                    if int(item["id"]) not in seen:
                        fresh.append(item)
                if fresh:
                    batch = fresh[:3]
                    for item in batch:
                        self._score_ocr_auto_scanned_ids.setdefault(item["_database_key"], set()).add(int(item["id"]))
                    self._start_score_ocr_scan(None, batch, automatic=True)
        except Exception as exc:
            self.runner.log("Automatic score OCR scan could not start: %s",exc)
        finally:
            self.root.after(15000,self._auto_scan_pending_score_screenshots)

    def _start_score_ocr_scan(self,runner,items,automatic=False):
        if self._score_ocr_scan_running:
            return
        if not automatic:
            for item in items:
                self._score_ocr_auto_scanned_ids.setdefault(item["_database_key"], set()).add(int(item["id"]))
        manual_scores = {}
        for item in items:
            key = item["_database_key"]
            if key in manual_scores:
                continue
            phone_runner = item.get("_runner")
            if phone_runner is not None:
                manual_scores[key] = phone_runner.store.manually_verified_score_index()
            else:
                manual_scores[key] = AttemptStore.manually_verified_score_index_from_path_readonly(
                    item["_database_path"])
        self._score_ocr_scan_running=True
        if self.score_review_window and self.score_review_window.winfo_exists():
            self.scan_score_ocr_button.configure(state="disabled")
            self.score_review_feedback.configure(
                text=f"Scanning {len(items)} screenshots; agreeing result-card fields will be verified automatically…")

        def progress(done,total):
            try:
                self.root.after(0,lambda d=done,t=total:self._score_ocr_scan_progress(d,t))
            except Exception:
                pass

        def worker():
            try:
                from .ocr import ScoreReader
                from .score_ocr import scan_pending_screenshots
                results=scan_pending_screenshots(items,ScoreReader(),manual_scores,progress)
                self.root.after(0,lambda values=results,r=runner,a=automatic,q=items:self._score_ocr_scan_finished(values,None,r,a,q))
            except Exception as exc:
                try:
                    self.root.after(0,lambda err=str(exc),r=runner,a=automatic,q=items:self._score_ocr_scan_finished(None,err,r,a,q))
                except Exception:
                    pass

        threading.Thread(target=worker,name="batch-score-ocr",daemon=True).start()

    def _score_ocr_scan_progress(self,done,total,runner=None):
        if self.score_review_window and self.score_review_window.winfo_exists():
            self.score_review_feedback.configure(text=f"Scanning pending score screenshots… {done}/{total}")

    def _score_ocr_scan_finished(self,results,error,runner=None,automatic=False,review_items=None):
        runner=runner or self.runner.active
        self._score_ocr_scan_running=False
        review_open=bool(self.score_review_window and self.score_review_window.winfo_exists())
        if review_open:
            self.scan_score_ocr_button.configure(state="normal")
        if error:
            if automatic:
                for item in review_items or ():
                    self._score_ocr_auto_scanned_ids.setdefault(item["_database_key"], set()).discard(int(item["id"]))
            runner.log("%s score OCR scan failed: %s", "Automatic" if automatic else "Manual", error)
            if review_open:
                self.score_review_feedback.configure(text=f"Batch OCR scan failed: {error}")
            return
        counts={'consensus_match':0,'duplicate_match':0,'candidate_needs_review':0,
                'matching_value_nonresult_image':0,'unreadable':0,'no_screenshot':0,
                'image_error':0,'ocr_error':0}
        item_by_key = {(item["_database_key"], int(item["id"])): item for item in (review_items or ())}
        for result in results:
            status=result['status']; counts[status]=counts.get(status,0)+1
            aid=result['attempt_id']; score=result.get('score')
            item = item_by_key.get((result.get("database_key"), int(aid)))
            if item is None:
                counts["save_error"] = counts.get("save_error", 0) + 1
                continue
            try:
                with self._score_review_store(item) as store:
                    if status=='consensus_match':
                        saved=store.verify_score_ocr_consensus(
                            aid,score,result.get('evidence') or (),result.get('source') or '',result.get('detail') or '')
                        if not saved:
                            counts['consensus_match']-=1
                            counts['changed_during_scan']=counts.get('changed_during_scan',0)+1
                    elif status=='duplicate_match':
                        saved=store.verify_score_ocr_duplicate(
                            aid,score,result['matched_attempt_id'],result.get('source') or '',result.get('detail') or '')
                        if not saved:
                            counts['duplicate_match']-=1
                            counts['changed_during_scan']=counts.get('changed_during_scan',0)+1
                    elif score is not None:
                        store.record_ocr_scan_candidate(
                            aid,score,result.get('source') or '',result.get('detail') or '')
            except Exception as exc:
                counts['save_error']=counts.get('save_error',0)+1
                self._log_score_review(item, "Batch OCR scan could not save attempt %s: %s", aid, exc)
        if review_open:
            self._refresh_score_review_queue()
        summary=(f"Scanned {len(results)} screenshots: {counts['consensus_match']} verified by agreeing OCR fields, "
                 f"{counts['duplicate_match']} matched a manually verified score; "
                 f"{counts['candidate_needs_review']+counts['matching_value_nonresult_image']} suggestions remain for review; "
                 f"{counts['unreadable']} unreadable, {counts['no_screenshot']} missing, "
                 f"{counts['image_error']+counts['ocr_error']} scan errors.")
        runner.log("%s score scan across phone databases: %s", "Automatic" if automatic else "Manual", summary)
        if review_open:
            self.score_review_feedback.configure(text=summary)

    def _train_score_ocr_from_corrections(self):
        """Train a versioned digit CNN off the UI thread from human-confirmed scores."""
        if not self.score_review_window or not self.score_review_window.winfo_exists():
            return
        self._start_score_ocr_training(automatic=False)

    def _last_manual_ocr_training_count(self):
        """Recover the corrected-label count used by the currently active CNN."""
        setting_store = self.runners[0].store if self.runners else self.runner.store
        saved=setting_store.get_setting("manual_ocr_trained_manual_scores")
        if saved is not None:
            return max(0,int(saved))
        try:
            pointer=json.loads((ROOT/"checkpoints"/"ocr"/"active_manual_review.json").read_text(encoding="utf-8"))
            report=json.loads((ROOT/"data"/"reports"/"manual_score_ocr_training.json").read_text(encoding="utf-8"))
            pointer_checkpoint=Path(pointer.get("checkpoint",""))
            if not pointer_checkpoint.is_absolute():
                pointer_checkpoint=ROOT/pointer_checkpoint
            if pointer_checkpoint.resolve()==Path(report.get("checkpoint","")).resolve():
                return max(0,int(report.get("manual_scores_found",0)))
        except Exception:
            pass
        return self._total_manual_score_correction_count()

    def _total_manual_score_correction_count(self):
        return sum(AttemptStore.manual_score_correction_count_from_path_readonly(entry["path"])
                   for entry in self._history_entries())

    def _maybe_train_ocr_from_new_corrections(self):
        """Retrain after enough newly human-verified scores have accumulated."""
        if self._score_ocr_training_active:
            return
        threshold=max(5,int(self.config.get("manual_ocr_retrain_threshold",25)))
        current=self._total_manual_score_correction_count()
        if current-self._manual_ocr_trained_count>=threshold:
            self.runner.log("Starting OCR retraining: %d new manual score corrections (threshold %d)",
                            current-self._manual_ocr_trained_count,threshold)
            self._start_score_ocr_training(automatic=True)

    def _start_score_ocr_training(self,automatic:bool):
        if self._score_ocr_training_active:
            return
        self._score_ocr_training_active=True
        if hasattr(self,"train_score_ocr_button"):
            self.train_score_ocr_button.configure(state="disabled")
        if self.score_review_window and self.score_review_window.winfo_exists():
            message=("New manual corrections reached the retraining threshold. Training OCR in the background…"
                     if automatic else "Collecting corrected result screenshots and training the local score OCR model…")
            self.score_review_feedback.configure(text=message)

        def worker():
            try:
                from .score_ocr import train_manual_corrections
                db_paths=[str(entry["path"]) for entry in self._history_entries()]
                result=train_manual_corrections(db_paths=db_paths)
                self.root.after(0,lambda:self._score_ocr_training_finished(result,None))
            except Exception as exc:
                self.root.after(0,lambda err=str(exc):self._score_ocr_training_finished(None,err))

        threading.Thread(target=worker,name="score-ocr-training",daemon=True).start()

    def _score_ocr_training_finished(self,result,error):
        self._score_ocr_training_active=False
        if hasattr(self,"train_score_ocr_button"):
            self.train_score_ocr_button.configure(state="normal")
        has_review=self.score_review_window and self.score_review_window.winfo_exists()
        if error:
            self.runner.log("OCR training failed: %s",error)
            if has_review:
                self.score_review_feedback.configure(text=f"OCR training failed: {error}")
            return
        self._manual_ocr_trained_count=int(result.get("manual_scores_found",0))
        # A newly trained model may resolve some of the previously ambiguous
        # screenshots; let the automatic scanner retry those pending rows.
        self._score_ocr_auto_scanned_ids.clear()
        setting_store = self.runners[0].store if self.runners else self.runner.store
        setting_store.set_setting("manual_ocr_trained_manual_scores",self._manual_ocr_trained_count)
        promoted="The CNN is now eligible for live OCR suggestions." if result.get("promoted_for_inference") else "The model was saved as a candidate; holdout accuracy was too low for live OCR use."
        summary=(
            f"Trained only from {result['attempts_used']} manually corrected attempts "
            f"({result['digit_samples']} digit crops; {result['skipped_attempts'] and len(result['skipped_attempts']) or 0} attempts skipped). "
            f"Held-out digit accuracy: {result['digit_accuracy']:.1%}; full-score accuracy: "
            f"{result['full_score_correct']}/{result['test_attempts']} ({result['full_score_accuracy']:.1%}). "
            f"{promoted} Checkpoint: {Path(result['checkpoint']).name}")
        self.runner.log("OCR training completed: %s",summary)
        if has_review:
            self.score_review_feedback.configure(text=summary)

    def _refresh_score_review_queue(self):
        if not self.score_review_window or not self.score_review_window.winfo_exists():
            return
        current_key = None
        if self.score_review_items:
            current = self.score_review_items[self.score_review_index]
            current_key = (current.get("_database_key"), int(current["id"]))
        try:
            self.score_review_items = self._all_score_review_items()
        except Exception as exc:
            self.score_review_feedback.configure(text=f"Could not refresh the review queue: {exc}")
            return
        keys = [(item.get("_database_key"), int(item["id"])) for item in self.score_review_items]
        if current_key in keys:
            self.score_review_index = keys.index(current_key)
        else:
            self.score_review_index = 0
        self._show_score_review_item()

    def _exclude_missing_score_entries(self, runner=None):
        runners = [runner] if runner is not None else self.runners
        excluded_total = 0
        for phone_runner in runners:
            excluded = phone_runner.store.exclude_missing_score_screenshots()
            excluded_total += excluded
            if excluded:
                phone_runner.log("Removed %d screenshotless score entries from review; attempts remain unverified", excluded)
        return excluded_total

    def _show_score_review_item(self):
        win = self.score_review_window
        if not win or not win.winfo_exists():
            return
        if not self.score_review_items:
            self.score_review_heading.configure(text="All available unverified scores have been reviewed.")
            self.score_review_details.configure(text="The confirmed values are recorded in Ranked statistics.")
            self.score_review_image.configure(image="", text="Review complete")
            self.score_review_photo = None
            self.score_review_value.set("")
            self.score_review_feedback.configure(text="")
            return
        self.score_review_index %= len(self.score_review_items)
        item = self.score_review_items[self.score_review_index]
        self.score_review_heading.configure(
            text=f"{item['_phone_label']}  |  Attempt {item['id']}  —  "
                 f"{self.score_review_index + 1} of {len(self.score_review_items)}")
        ended = item.get("ended_at")
        ended_text = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ended)) if ended else "unknown"
        old_score = item.get("score")
        score_text = str(old_score) if old_score is not None else "unreadable"
        source = item.get("image_source", "missing")
        self.score_review_details.configure(
            text=f"Ended: {ended_text}   |   Survival: {float(item.get('duration_s') or 0):.1f}s\n"
                 f"Previous OCR result: {score_text} (unverified)   |   Screenshot: {source}\n"
                 f"Reason: {item.get('cause') or 'not recorded'}")
        if item.get("score_source") == "ocr_batch_candidate" and old_score is not None:
            self.score_review_value.set(str(old_score))
            self.score_review_feedback.configure(
                text="Batch OCR suggestion is prefilled but unverified. Check the result card before confirming.")
        else:
            self.score_review_value.set("")
            self.score_review_feedback.configure(text="Check the result card, enter its score, then confirm.")
        self.score_review_photo = None
        image_path = item.get("result_image_path")
        if not image_path:
            self.score_review_image.configure(image="", text="No screenshot retained for this older attempt.")
            return
        frame = cv2.imread(str(image_path))
        if frame is None:
            self.score_review_image.configure(image="", text=f"Screenshot could not be opened:\n{image_path}")
            return
        height, width = frame.shape[:2]
        scale = min(620 / width, 640 / height, 1.0)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            self.score_review_image.configure(image="", text="Screenshot could not be displayed.")
            return
        self.score_review_photo = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()))
        self.score_review_image.configure(image=self.score_review_photo, text="")

    def _score_review_next(self):
        if self.score_review_items:
            self.score_review_index = (self.score_review_index + 1) % len(self.score_review_items)
            self._show_score_review_item()

    def _score_review_previous(self):
        if self.score_review_items:
            self.score_review_index = (self.score_review_index - 1) % len(self.score_review_items)
            self._show_score_review_item()

    def _retry_score_ocr(self):
        if not self.score_review_items:
            return
        item = self.score_review_items[self.score_review_index]
        image_path = item.get("result_image_path")
        if not image_path:
            self.score_review_feedback.configure(text="OCR cannot retry: this attempt has no retained screenshot.")
            return
        frame = cv2.imread(str(image_path))
        if frame is None:
            self.score_review_feedback.configure(text="OCR cannot retry: the screenshot file could not be opened.")
            return
        reader = self._review_reader(item)
        try:
            score, source, detail = reader.read_ranked_candidate(frame)
        except Exception as exc:
            self.score_review_feedback.configure(text=f"OCR retry failed: {exc}")
            return
        if score is None:
            try:
                from .score_ocr import predict_manual_model
                suggestion=predict_manual_model(frame)
            except Exception:
                suggestion=None
            if suggestion:
                suggested,confidence,mean_confidence=suggestion
                self.score_review_value.set(str(suggested))
                with self._score_review_store(item) as store:
                    references=store.manually_verified_score_index().get(int(suggested),[])
                known_text=(f" It matches manually confirmed attempt {references[0]}, "
                            "but the CNN alone is not allowed to verify a score.") if references else ""
                self.score_review_feedback.configure(
                    text=(f"Trained OCR suggests {suggested} (weakest digit {confidence:.1%}; "
                          f"mean digit confidence {mean_confidence:.1%}). Retry OCR only fills a suggestion; "
                          f"it does not change the score ledger.{known_text} "
                          "This attempt stays unverified until an independent reader agrees or you confirm the screenshot."))
                return
            self.score_review_feedback.configure(text=f"OCR still cannot verify this score ({source}).")
            return
        self.score_review_value.set(str(score))
        evidence=reader.verification_evidence(source,score)
        if item.get("image_source")=="result" and evidence:
            try:
                with self._score_review_store(item) as store:
                    verified=store.verify_score_ocr_consensus(
                        int(item["id"]),int(score),evidence,source,detail)
            except Exception as exc:
                self.score_review_feedback.configure(text=f"OCR read {score}, but verification could not be saved: {exc}")
                return
            if verified:
                self._log_score_review(item, "Retry OCR auto-verified %s attempt %s as %s using %s",
                                       item["_phone_label"], item["id"], score, ", ".join(evidence))
                self.score_review_items.pop(self.score_review_index)
                if self.score_review_items:
                    self.score_review_index %= len(self.score_review_items)
                self._refresh_review_stats()
                self._show_score_review_item()
                self.score_review_feedback.configure(
                    text=f"Auto-verified {score}: {', '.join(evidence)} agreed on the retained result screenshot.")
                self._maybe_train_ocr_from_new_corrections()
                return
        with self._score_review_store(item) as store:
            manual_reference=store.manually_verified_score_index().get(int(score),[])
        if item.get("image_source")=="result" and manual_reference:
            reference_id=int(manual_reference[0])
            try:
                with self._score_review_store(item) as store:
                    verified=store.verify_score_ocr_duplicate(
                        int(item["id"]),int(score),reference_id,source,detail)
            except Exception as exc:
                self.score_review_feedback.configure(text=f"OCR read {score}, but verification could not be saved: {exc}")
                return
            if verified:
                self._log_score_review(item, "Retry OCR verified %s attempt %s as %s by matching manual attempt %s",
                                       item["_phone_label"], item["id"], score, reference_id)
                self.score_review_items.pop(self.score_review_index)
                if self.score_review_items:
                    self.score_review_index %= len(self.score_review_items)
                self._refresh_review_stats()
                self._show_score_review_item()
                self.score_review_feedback.configure(
                    text=f"Verified {score}: this retained result-card OCR matches manually confirmed attempt {reference_id}.")
                self._maybe_train_ocr_from_new_corrections()
                return
        digit_note=(" The score contains a 1 or 4, so it needs confirmation from the printed SCORE or +points field."
                    if any(digit in str(score) for digit in "14") and not evidence else "")
        self.score_review_feedback.configure(
            text=(f"OCR suggests {score} ({source}). It remains unverified because it did not match a prior "
                  "manually confirmed score or meet the independent-field agreement rule. Check the screenshot, then confirm the value if correct."
                  f"{digit_note}\n{detail[:240]}"))

    def _confirm_reviewed_score(self):
        if not self.score_review_items:
            return
        item = self.score_review_items[self.score_review_index]
        try:
            value = int(self.score_review_value.get().strip())
            with self._score_review_store(item) as store:
                store.verify_score_manual(int(item["id"]), value)
        except ValueError as exc:
            messagebox.showerror("Invalid score", str(exc) or "Enter a whole number.",
                                 parent=self.score_review_window)
            return
        except Exception as exc:
            messagebox.showerror("Score was not saved", str(exc), parent=self.score_review_window)
            return
        self._log_score_review(item, "Phone %s attempt %s score manually verified as %d",
                               item["_phone_label"], item["id"], value)
        self.score_review_items.pop(self.score_review_index)
        if self.score_review_items:
            self.score_review_index %= len(self.score_review_items)
        self._refresh_review_stats()
        self._show_score_review_item()
        self._maybe_train_ocr_from_new_corrections()

    def _refresh_review_stats(self):
        pending = self._pending_score_count_all()
        self.review_scores_button.configure(text=f"Review unverified scores from all phones ({pending})", state="normal")
        self._refresh_active_history()
        self._refresh_total_history()

    def _refresh_custom_score_window(self, save=False):
        try:
            hours = int(self.score_window_hours.get())
            entries = self._history_entries()
            result = AttemptStore.score_window_stats_from_paths_readonly(
                [entry["path"] for entry in entries], hours, "ranked")
            if save:
                for runner in self.runners:
                    runner.store.set_setting("score_window_hours", hours)
            unit = "hour" if hours == 1 else "hours"
            self.score_window_label.configure(
                text=f"Both phones: {result['verified_points']:,} verified points in the last {hours} {unit}")
            window_start=datetime.datetime.fromtimestamp(result["window_start"]).astimezone()
            window_end=datetime.datetime.fromtimestamp(result["window_end"]).astimezone()
            start_label=window_start.strftime("%Y-%m-%d %H:%M:%S %Z")
            end_label=window_end.strftime("%Y-%m-%d %H:%M:%S %Z")
            self.score_window_detail.configure(
                text=(f"Window: {start_label} to {end_label} local time; attempts counted by completion time.\n"
                      f"{result['verified_attempts']:,} verified completed attempts | "
                      f"{result['unverified_attempts']:,} unverified or unreadable scores | "
                      f"{result['completed_attempts']:,} completed attempts across "
                      f"{result['phone_databases']} phone databases. "
                      "Only verified scores are included; this is a total for the window, not an hourly rate.")
            )
            self._score_window_refresh_at = time.monotonic()
        except Exception as exc:
            self.score_window_label.configure(text="Could not calculate this score range")
            self.score_window_detail.configure(text=str(exc))
            self._score_window_refresh_at = time.monotonic()

    # ----------------------------------------------------------------- poll
    def _refresh_ai(self, update):
        status = update.get("ai_status") or {}
        policy = update.get("policy", self.runner.learned_policy_name)
        self.ai_labels["policy"].configure(text=str(policy))
        self.ai_labels["checkpoint"].configure(text=_short(update.get("policy_checkpoint") or self.runner.learned_policy_path))
        self.ai_labels["transitions"].configure(text=str(update.get("transitions_collected", 0)))
        self.ai_labels["algorithm"].configure(text=str(status.get("algorithm", "—")))
        self.ai_labels["timesteps"].configure(text=str(status.get("timesteps", "—")))
        self.ai_labels["gradient_updates"].configure(text=str(status.get("gradient_updates", "—")))
        passages = status.get("mean_passages")
        reward = status.get("mean_reward")
        self.ai_labels["mean_passages"].configure(text="—" if passages is None else f"{float(passages):.1f}")
        self.ai_labels["mean_reward"].configure(text="—" if reward is None else f"{float(reward):.2f}")
        self.ai_labels["promoted_at"].configure(text=str(status.get("promoted_at", "—")))
        self.ai_labels["best_checkpoint"].configure(text=_short(status.get("candidate")))

    def _poll(self):
        self._discover_extra_devices()
        if time.monotonic() - self._device_label_refresh_at >= 5.0:
            self._device_label_refresh_at = time.monotonic()
            self._refresh_history_device_choices()
            if hasattr(self, "device_box"):
                self.device_box.configure(values=[self._device_label(i) for i in range(len(self.runners))])
                self.device_var.set(self._device_label(self.runner.active_index))
                if hasattr(self, "stats_group"):
                    self.stats_group.configure(text=f"Selected phone · score history — {self._device_label(self.runner.active_index)}")
        if self.instance_guard and self.instance_guard.consume_resume_request():
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            self._start()
        self._poll_training()
        if time.monotonic() - self._score_window_refresh_at >= 10.0:
            self._refresh_custom_score_window()
        if time.monotonic() - self._total_stats_refresh_at >= 10.0:
            self._refresh_total_history()
        last_ai = {}
        for update in self.runner.drain_updates():
            self.status_var.set(update.get("status", self.runner.status))
            stats = update.get("stats") or {}
            collection = update.get("collection") or {}
            for key, label in self.stats_labels.items():
                if key in stats:
                    value = stats[key]
                    if key in ("last_24h", "since_program_start") and isinstance(value, dict):
                        value = f"{value['score']:,} pts | {value['attempts']} scored | {value['missing_scores']} unverified/unreadable"
                    if key == "score_review":
                        value = (f"{stats.get('reviewable_score_count',0)} reviewable | "
                                 f"{stats.get('excluded_missing_screenshot_count',0)} excluded: no screenshot")
                    label.configure(text=str(value if value is not None else "—"))
            if hasattr(self, "review_scores_button"):
                pending = self._pending_score_count_all()
                self.review_scores_button.configure(text=f"Review unverified scores from all phones ({pending})", state="normal")
            for key, label in self.metric_labels.items():
                val = update.get(key)
                if key == "player" and val:
                    val = f"{val[0]:.0f}, {val[1]:.0f}"
                elif key == "velocity" and val is not None:
                    val = f"{val:.1f} px/s"
                elif key == "risk" and val is not None:
                    val = f"{val:.2f}"
                elif key == "tap_delivery" and isinstance(val,dict):
                    val=f"{val.get('completed',0)} done / {val.get('submitted',0)} sent / {val.get('chosen',0)} chosen; {val.get('skipped',0)} skipped; {val.get('failed',0)} failed; {val.get('mean_latency_ms',0):.0f} ms"
                elif key == "trajectory_memory" and isinstance(val,dict):
                    val=f"{val.get('examples',0)} decisions from {val.get('attempts',0)} recent runs"
                elif key in ("processing_ms", "capture_age_ms", "fps", "attempt_seconds") and val is not None:
                    val = f"{val:.1f}"
                label.configure(text=str(val if val is not None else "—"))
            if collection:
                self.metric_labels["processing_ms"].configure(
                    text=f"{update.get('processing_ms', 0):.1f} (obs {collection.get('observation_avg_ms', 0)} ms)")
            scene = update.get("scene")
            if scene:
                self.detail_var.set(f"Attempt {update.get('attempt', 0)} | {scene.state.value} | shields={scene.shields} "
                                    f"| orbs={len(scene.orbs)} | obstacle={scene.next_obstacle_x} "
                                    f"| observations={collection.get('observation_frames', 0)}")
            frame = update.get("frame")
            if frame is not None and self.runner.show_video_preview:
                max_w, max_h = 620, 760
                h, w = frame.shape[:2]
                scale = min(max_w / w, max_h / h)
                view = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".png", view)
                if ok:
                    self.image_ref = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()))
                    self.feed.configure(image=self.image_ref, text="")
            if "log" in update:
                self.log_text.configure(state="normal")
                self.log_text.insert("end", update["log"] + "\n")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
            last_ai = update
        self._refresh_ai(last_ai)
        self.root.after(70, self._poll)

    def _close(self):
        if any(r.running for r in self.runners) and not messagebox.askyesno("Stop automation?", "Stop all device agents and close the dashboard?"):
            return
        self._stop_training()
        for runner in self.runners:
            runner.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def launch(config: dict, instance_guard=None):
    Dashboard(config, instance_guard).run()
