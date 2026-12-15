"""Local ZeroInfer desktop workbench (Tkinter, standard library only)."""

from __future__ import annotations

import csv
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
import re
import urllib.request
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk


APP_TITLE = "ZeroInfer 本地工作台"
NO_LABEL = "（无标签）"

# ── 设计令牌（改这里就能整体换肤）────────────────────────────────
FONT = "Microsoft YaHei UI"
MONO = "Consolas"

BG = "#F1F5F9"          # 页面底色
CARD = "#FFFFFF"        # 卡片
BORDER = "#D6DEE8"      # 卡片描边
BORDER_SOFT = "#E8EEF5"

INK = "#0F172A"         # 主文字
INK_MID = "#475569"     # 次文字
INK_DIM = "#94A3B8"     # 辅助文字

ACCENT = "#2563EB"      # 主色
ACCENT_DARK = "#1D4ED8"
ACCENT_SOFT = "#EFF6FF"
OK = "#059669"
WARN = "#D97706"
LOG_BG = "#0F172A"


def _read_rows(path: Path, limit: int | None = None) -> tuple[list[str], list[dict]]:
    """Read only enough rows for preview, keeping source fields intact."""
    suffix = path.suffix.lower()
    rows: list[dict] = []
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            for row in reader:
                rows.append(dict(row))
                if limit is not None and len(rows) >= limit:
                    break
        return fields, rows
    with path.open(encoding="utf-8") as f:
        fields = []
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not fields:
                fields = list(row)
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return fields, rows


def _canonical_jsonl(source: Path, text_field: str, label_field: str | None, temp_root: Path) -> Path:
    """Convert CSV to the JSONL schema expected by the CLI."""
    if source.suffix.lower() == ".jsonl":
        return source
    target = temp_root / f"{source.stem}-zeroinfer.jsonl"
    with source.open(encoding="utf-8-sig", newline="") as inp, target.open(
        "w", encoding="utf-8", newline="\n"
    ) as out:
        reader = csv.DictReader(inp)
        for index, row in enumerate(reader, 1):
            item = {"id": str(row.get("id") or index), "text": str(row.get(text_field, ""))}
            if label_field and row.get(label_field) not in (None, ""):
                item["label"] = str(row[label_field])
            if row.get("review_status"):
                item["review_status"] = str(row["review_status"])
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    return target


class ReviewWindow(tk.Toplevel):
    """Paged human review for model-generated labels."""

    PAGE_SIZE = 100

    def __init__(self, parent: "ZeroInferGUI", path: Path):
        super().__init__(parent.root)
        self.app = parent
        self.path = path
        self.title("预标注复核")
        self.geometry("1100x700")
        self.minsize(820, 520)
        self.rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        self.page = 0
        self.filter_value = tk.StringVar(value="待复核")
        self.label_value = tk.StringVar()
        self._build()
        self._refresh()
        self.bind("<Control-Return>", lambda _event: self._approve_current_page())
        self.bind("<Control-Shift-Return>", lambda _event: self._approve_all())
        self.transient(parent.root)
        self.grab_set()

    def _build(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        head = ttk.Frame(root)
        head.pack(fill="x", pady=(0, 8))
        self.summary = ttk.Label(head, text="")
        self.summary.pack(side="left")
        ttk.Label(head, text="筛选").pack(side="right", padx=(6, 0))
        filter_box = ttk.Combobox(
            head, textvariable=self.filter_value, values=("待复核", "已确认", "全部"),
            state="readonly", width=10,
        )
        filter_box.pack(side="right")
        filter_box.bind("<<ComboboxSelected>>", lambda _e: self._reset_page())

        table_frame = ttk.Frame(root)
        table_frame.pack(fill="both", expand=True)
        columns = ("id", "text", "label", "status")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="extended")
        self.tree.heading("id", text="ID")
        self.tree.heading("text", text="文本")
        self.tree.heading("label", text="建议标签")
        self.tree.heading("status", text="复核状态")
        self.tree.column("id", width=90, stretch=False)
        self.tree.column("text", width=650, stretch=True)
        self.tree.column("label", width=130, stretch=False)
        self.tree.column("status", width=100, stretch=False)
        yscroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self.tree.bind("<<TreeviewSelect>>", self._select_row)
        self.tree.bind("<Double-1>", self._double_click)

        controls = ttk.Frame(root)
        controls.pack(fill="x", pady=(10, 0))
        ttk.Button(controls, text="上一页", command=self._previous).pack(side="left")
        self.page_label = ttk.Label(controls, text="")
        self.page_label.pack(side="left", padx=10)
        ttk.Button(controls, text="下一页", command=self._next).pack(side="left")
        ttk.Separator(controls, orient="vertical").pack(side="left", fill="y", padx=12)
        self.label_box = ttk.Combobox(controls, textvariable=self.label_value, width=18)
        self.label_box.pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="改标签并确认所选", command=self._set_and_approve).pack(side="left", padx=3)
        ttk.Button(controls, text="确认所选标签", command=self._approve).pack(side="left", padx=3)
        ttk.Button(controls, text="一键确认本页", command=self._approve_current_page).pack(side="left", padx=3)
        ttk.Button(controls, text="全部确认", command=self._approve_all).pack(side="left", padx=3)
        ttk.Button(controls, text="退回待复核", command=self._unapprove).pack(side="left", padx=3)
        ttk.Button(controls, text="保存复核结果", command=self._save).pack(side="right")
        ttk.Label(
            root,
            text="快捷键：Ctrl+Enter 确认本页；Ctrl+Shift+Enter 确认全部待复核。确认前请先检查老师建议标签。",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(7, 0))

    def _filtered_indices(self) -> list[int]:
        mode = self.filter_value.get()
        if mode == "待复核":
            return [i for i, row in enumerate(self.rows) if row.get("review_status") != "approved"]
        if mode == "已确认":
            return [i for i, row in enumerate(self.rows) if row.get("review_status") == "approved"]
        return list(range(len(self.rows)))

    def _refresh(self) -> None:
        indices = self._filtered_indices()
        pages = max(1, (len(indices) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page = min(self.page, pages - 1)
        start = self.page * self.PAGE_SIZE
        visible = indices[start : start + self.PAGE_SIZE]
        self.tree.delete(*self.tree.get_children())
        for index in visible:
            row = self.rows[index]
            text = str(row.get("text", "")).replace("\n", " ").replace("\r", " ")
            self.tree.insert(
                "", "end", iid=str(index),
                values=(row.get("id", index), text[:240], row.get("label", ""),
                        "已确认" if row.get("review_status") == "approved" else "待复核"),
            )
        pending = sum(row.get("review_status") != "approved" for row in self.rows)
        approved = len(self.rows) - pending
        self.summary.configure(text=f"共 {len(self.rows):,} 条　已确认 {approved:,}　待复核 {pending:,}")
        self.page_label.configure(text=f"第 {self.page + 1}/{pages} 页　{len(visible)} 条")
        labels = [item.strip() for item in self.app.labels.get().split(",") if item.strip()]
        if not labels:
            labels = sorted({str(row.get("label", "")) for row in self.rows if row.get("label")})
        self.label_box.configure(values=labels)
        if labels and not self.label_value.get():
            self.label_value.set(labels[0])

    def _reset_page(self) -> None:
        self.page = 0
        self._refresh()

    def _previous(self) -> None:
        self.page = max(0, self.page - 1)
        self._refresh()

    def _next(self) -> None:
        self.page += 1
        self._refresh()

    def _select_row(self, _event=None) -> None:
        selected = self.tree.selection()
        if len(selected) == 1:
            row = self.rows[int(selected[0])]
            self.label_value.set(str(row.get("label", "")))

    def _double_click(self, event) -> None:
        region = self.tree.identify("region", event.x, event.y)
        column = self.tree.identify_column(event.x)
        item = self.tree.identify_row(event.y)
        if region == "cell" and column == "#3" and item:
            labels = list(self.label_box.cget("values"))
            value = simpledialog.askstring("修改标签", "请输入正确标签：", initialvalue=self.rows[int(item)].get("label", ""), parent=self)
            if value and value in labels:
                self.rows[int(item)]["label"] = value
                self.rows[int(item)]["review_status"] = "approved"
                self._refresh()

    def _selected(self) -> list[int]:
        return [int(item) for item in self.tree.selection()]

    def _visible_indices(self) -> list[int]:
        return [int(item) for item in self.tree.get_children()]

    def _set_and_approve(self) -> None:
        value = self.label_value.get().strip()
        if not value:
            messagebox.showwarning("需要标签", "先选择或输入标签。", parent=self)
            return
        allowed = set(self.label_box.cget("values"))
        if allowed and value not in allowed:
            messagebox.showwarning("类别不在列表中", "请选择预先定义的类别，避免产生训练集外标签。", parent=self)
            return
        indices = self._selected()
        for index in indices:
            self.rows[index]["label"] = value
            self.rows[index]["review_status"] = "approved"
        self._refresh()
        if indices:
            self._persist()
            self.app._refresh_preview()
            self.app._append_log(f"已修改并确认 {len(indices):,} 条标签。")

    def _approve(self) -> None:
        self._approve_indices(self._selected())

    def _approve_current_page(self) -> None:
        self._approve_indices(self._visible_indices())

    def _approve_all(self) -> None:
        pending = [i for i, row in enumerate(self.rows) if row.get("review_status") != "approved"]
        if pending and not messagebox.askyesno(
            "确认全部标签",
            f"将确认全部 {len(pending):,} 条待复核标签。\n\n请确认你已经接受老师给出的标签建议。",
            parent=self,
        ):
            return
        self._approve_indices(pending)

    def _approve_indices(self, indices: list[int]) -> None:
        for index in indices:
            self.rows[index]["review_status"] = "approved"
        self._refresh()
        if indices:
            self._persist()
            self.app._refresh_preview()
            self.app._append_log(f"已确认 {len(indices):,} 条标签。")

    def _unapprove(self) -> None:
        indices = self._selected()
        for index in indices:
            self.rows[index]["review_status"] = "pending"
        self._refresh()
        if indices:
            self._persist()
            self.app._refresh_preview()

    def _save(self) -> None:
        self._persist()
        self.app._append_log(f"复核结果已保存：{self.path}")
        self.app._refresh_preview()
        messagebox.showinfo("已保存", "复核结果已保存。未确认的行仍不能训练。", parent=self)

    def _persist(self) -> None:
        with self.path.open("w", encoding="utf-8", newline="\n") as f:
            for row in self.rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


class ZeroInferGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x900")
        self.root.minsize(1040, 720)
        self.temp = tempfile.TemporaryDirectory(prefix="zeroinfer-")
        self.temp_root = Path(self.temp.name)
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.active_process: subprocess.Popen | None = None
        self.busy = False
        self.pending_draft_path: Path | None = None
        self._queue: list[tuple[list[str], str, str | None]] = []
        self._pipeline_steps: list[str] = []
        self._stopped_by_user = False

        self.data_path = tk.StringVar()
        self.text_field = tk.StringVar(value="text")
        self.label_field = tk.StringVar(value="label")
        self.labels = tk.StringVar()
        # 模型配置不内置默认值：从环境变量 / zeroinfer.env 读（模板见 zeroinfer.env.example）
        from zeroinfer import config as cfg

        cfg.load_env_file()
        self.teacher = tk.StringVar(value=os.environ.get("ZEROINFER_TEACHER", ""))
        self.base_url = tk.StringVar(value=os.environ.get("ZEROINFER_BASE_URL", ""))
        self.api_key = tk.StringVar(value=os.environ.get("ZEROINFER_API_KEY", ""))
        self.rules_path = tk.StringVar()
        self.test_path = tk.StringVar()
        self.test_text_field = tk.StringVar(value="text")
        self.test_label_field = tk.StringVar(value="label")
        self.output_path = tk.StringVar()
        # 一键处理（run 命令）用的三个变量
        self.requirement = tk.StringVar(value="均衡 balanced")
        self.result_path = tk.StringVar()
        self.export_fallback = tk.BooleanVar(value=False)
        self.target_coverage = tk.StringVar(value="0.50")
        self.min_precision = tk.StringVar(value="0.95")
        self.sample_count = tk.StringVar(value="200")
        self.prediction_text = tk.StringVar()
        self.chat_input = tk.StringVar()
        self.auto_review = tk.BooleanVar(value=False)
        self.pending_annotation_output: str | None = None
        self.data_fields: list[str] = []
        self.test_fields: list[str] = []
        self._style()
        self._build()
        self.root.after(120, self._drain_log_queue)

    def _style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", font=(FONT, 9), background=BG, foreground=INK)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=INK_MID)

        # 输入控件：统一描边与内边距，避免默认无边框直接贴背景
        style.configure(
            "TEntry",
            fieldbackground=CARD,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            padding=(8, 5),
        )
        style.configure(
            "TCombobox",
            fieldbackground=CARD,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            arrowsize=14,
            padding=(6, 4),
        )
        style.map("TCombobox", fieldbackground=[("readonly", CARD)])

        # 按钮：主按钮实心，次按钮白底描边
        style.configure(
            "TButton",
            background=CARD,
            foreground=INK_MID,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            padding=(12, 6),
            font=(FONT, 9),
            relief="flat",
        )
        style.map(
            "TButton",
            background=[("active", "#F8FAFC"), ("disabled", "#F1F5F9")],
            foreground=[("disabled", INK_DIM)],
        )
        style.configure(
            "Accent.TButton",
            background=ACCENT,
            foreground="#FFFFFF",
            bordercolor=ACCENT,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            padding=(14, 7),
            font=(FONT, 9, "bold"),
            relief="flat",
        )
        style.map(
            "Accent.TButton",
            background=[("active", ACCENT_DARK), ("disabled", "#A9C1F5")],
            bordercolor=[("active", ACCENT_DARK)],
        )
        style.configure(
            "Ghost.TButton",
            background=BG,
            foreground=ACCENT,
            bordercolor=BG,
            padding=(10, 5),
            font=(FONT, 9),
            relief="flat",
        )
        style.map("Ghost.TButton", background=[("active", ACCENT_SOFT)])

        # Notebook：去掉默认 3D 凸起，选中页与卡片同色
        style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 6, 0, 0))
        style.configure(
            "TNotebook.Tab",
            background=BG,
            foreground=INK_DIM,
            padding=(20, 9),
            font=(FONT, 9),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", CARD)],
            foreground=[("selected", INK)],
        )

        style.configure("Muted.TLabel", background=CARD, foreground=INK_DIM, font=(FONT, 9))
        style.configure("BG.Muted.TLabel", background=BG, foreground=INK_DIM, font=(FONT, 9))
        style.configure("TCheckbutton", background=CARD, foreground=INK_MID, font=(FONT, 9))
        style.configure("BG.TCheckbutton", background=BG, foreground=INK_MID, font=(FONT, 9))
        style.configure("TProgressbar", background=ACCENT, troughcolor=BORDER_SOFT, borderwidth=0)
        style.configure(
            "Treeview",
            background=CARD,
            fieldbackground=CARD,
            foreground=INK_MID,
            rowheight=26,
            borderwidth=0,
            font=(FONT, 9),
        )
        style.configure(
            "Treeview.Heading",
            background="#F8FAFC",
            foreground=INK_MID,
            font=(FONT, 9, "bold"),
            borderwidth=0,
            relief="flat",
        )
        style.map(
            "Treeview",
            background=[("selected", ACCENT_SOFT)],
            foreground=[("selected", INK)],
        )

    def _build(self) -> None:
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)

        # ── 顶栏：品牌 + 对话入口 ──────────────────────────────
        header = tk.Frame(shell, bg=BG)
        header.pack(fill="x", padx=24, pady=(16, 0))
        brand = tk.Frame(header, bg=BG)
        brand.pack(side="left", anchor="w")
        tk.Label(brand, text="ZeroInfer", bg=BG, fg=INK, font=(FONT, 20, "bold")).pack(anchor="w")
        tk.Label(
            brand,
            text="把高把握的重复分类交给本地规则，不确定的样本留给老师模型",
            bg=BG,
            fg=INK_DIM,
            font=(FONT, 9),
        ).pack(anchor="w", pady=(2, 0))
        ttk.Button(
            header, text="对话助手", style="Ghost.TButton", command=self._open_chat_window
        ).pack(side="right", anchor="n", pady=(4, 0))

        # ── 步骤条：严格对应三个 tab ───────────────────────────
        steps = tk.Frame(shell, bg=BG)
        steps.pack(fill="x", padx=24, pady=(12, 8))
        self.step_labels = []
        for i, text in enumerate(("导入并确认数据", "检查并训练规则", "评估并导出")):
            if i:
                tk.Label(steps, text="───", bg=BG, fg=BORDER, font=(FONT, 9)).pack(
                    side="left", padx=8
                )
            lb = tk.Label(steps, text=f"{i + 1}  {text}", bg=BG, fg=INK_DIM, font=(FONT, 9))
            lb.pack(side="left")
            self.step_labels.append(lb)

        # ── 内容区 ────────────────────────────────────────────
        body = tk.Frame(shell, bg=BG)
        self.tabs = ttk.Notebook(body)
        self.tabs.pack(fill="both", expand=True)
        self.data_tab = ttk.Frame(self.tabs)
        self.train_tab = ttk.Frame(self.tabs)
        self.eval_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.data_tab, text="①  数据与标注")
        self.tabs.add(self.train_tab, text="②  检查与训练")
        self.tabs.add(self.eval_tab, text="③  评估与规则")
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self._build_data_tab()
        self._build_train_tab()
        self._build_eval_tab()
        self._update_step_indicator(0)

        # 快捷键：F1/F2/F3 直接切换三个步骤，F4 打开对话助手
        self.root.bind("<F1>", lambda _e: self.tabs.select(0))
        self.root.bind("<F2>", lambda _e: self.tabs.select(1))
        self.root.bind("<F3>", lambda _e: self.tabs.select(2))
        self.root.bind("<F4>", lambda _e: self._open_chat_window())

        # 演示/截图用：ZEROINFER_GUI_TAB=0/1/2 指定初始步骤，ZEROINFER_GUI_CHAT=1 自动开对话窗
        initial = os.environ.get("ZEROINFER_GUI_TAB", "").strip()
        if initial.isdigit():
            last = self.tabs.index("end") - 1
            self.tabs.select(min(int(initial), max(0, last)))
        if os.environ.get("ZEROINFER_GUI_CHAT", "").strip() in ("1", "true", "yes"):
            self.root.after(400, self._open_chat_window)

        preset = os.environ.get("ZEROINFER_GUI_DATA", "").strip()
        if preset:
            self.root.after(300, lambda: self._apply_preset_data(preset))
        if os.environ.get("ZEROINFER_GUI_PIPELINE", "").strip() in ("1", "true", "yes"):
            self.root.after(1200, self._run_pipeline)
        # 演示/自动验证用：启动后直接点「一键处理并导出」
        if os.environ.get("ZEROINFER_GUI_EXPORT", "").strip() in ("1", "true", "yes"):
            self.root.after(1500, self._run_export)

        # ── 运行日志（可折叠，默认展开但只占 5 行）─────────────
        log_bar = tk.Frame(shell, bg=BG)
        log_bar.pack(side="bottom", fill="x", padx=24, pady=(10, 0))
        self.log_visible = False
        self.log_toggle = tk.Label(
            log_bar, text="▸  运行日志", bg=BG, fg=INK_DIM, font=(FONT, 9), cursor="hand2"
        )
        self.log_toggle.pack(side="left")
        self.log_toggle.bind("<Button-1>", lambda _e: self._toggle_log())

        self.log_wrap = tk.Frame(shell, bg=LOG_BG)
        self.log = tk.Text(
            self.log_wrap,
            height=5,
            wrap="word",
            font=(MONO, 9),
            bg=LOG_BG,
            fg="#CBD5E1",
            insertbackground="#FFFFFF",
            relief="flat",
            padx=12,
            pady=8,
            borderwidth=0,
        )
        log_scroll = ttk.Scrollbar(self.log_wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=log_scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")
        self.log_wrap.pack_forget()

        # ── 状态栏 ────────────────────────────────────────────
        footer = tk.Frame(shell, bg=BG)
        footer.pack(side="bottom", fill="x", padx=24, pady=(8, 16))
        # body 最后 pack：只吃剩下的空间，绝不会把状态栏挤出窗口
        body.pack(fill="both", expand=True, padx=24)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=150)
        self.progress.pack(side="left")
        self.status = tk.Label(footer, text="就绪", bg=BG, fg=INK_DIM, font=(FONT, 9))
        self.status.pack(side="left", padx=10)
        self.stop_button = ttk.Button(
            footer, text="停止任务", command=self._stop, state="disabled"
        )
        self.stop_button.pack(side="right")

    def _toggle_log(self) -> None:
        self.log_visible = not self.log_visible
        if self.log_visible:
            self.log_wrap.pack(side="bottom", fill="x", padx=24, pady=(6, 0))
            self.log_toggle.configure(text="▾  运行日志")
        else:
            self.log_wrap.pack_forget()
            self.log_toggle.configure(text="▸  运行日志")

    def _scroll_area(self, parent):
        """可滚动内容容器：卡片总高度超过可视区时不会丢失底部内容。"""
        holder = tk.Frame(parent, bg=BG)
        holder.pack(fill="both", expand=True)

        canvas = tk.Canvas(holder, bg=BG, highlightthickness=0, borderwidth=0)
        bar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")

        def _sync(_e=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            box = canvas.bbox("all")
            need = bool(box) and (box[3] - box[1]) > canvas.winfo_height() + 1
            if need and not bar.winfo_ismapped():
                bar.pack(side="right", fill="y")
            elif not need and bar.winfo_ismapped():
                bar.pack_forget()

        inner.bind("<Configure>", _sync)
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(window, width=e.width), _sync()))

        def _wheel(event):
            # 文本区与表格自己处理滚轮，避免抢走
            if event.widget.winfo_class() in ("Text", "Treeview", "Listbox"):
                return
            canvas.yview_scroll(int(-event.delta / 120), "units")

        canvas.bind_all("<MouseWheel>", _wheel)
        return inner

    def _card(self, parent, title: str, hint: str = ""):
        """白底描边卡片，替代默认 LabelFrame 的 3D 边框。"""
        box = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        box.pack(fill="x", pady=(0, 9))
        head = tk.Frame(box, bg=CARD)
        head.pack(fill="x", padx=16, pady=(11, 0))
        tk.Label(head, text=title, bg=CARD, fg=INK, font=(FONT, 10, "bold")).pack(side="left")
        if hint:
            tk.Label(head, text=hint, bg=CARD, fg=INK_DIM, font=(FONT, 9)).pack(
                side="left", padx=(10, 0)
            )
        body = tk.Frame(box, bg=CARD)
        body.pack(fill="x", padx=16, pady=(8, 12))
        return body

    def _row(self, parent, row: int, label: str, variable: tk.StringVar, browse=None, width=56):
        tk.Label(parent, text=label, bg=CARD, fg=INK_MID, font=(FONT, 9)).grid(
            row=row, column=0, sticky="w", padx=(0, 12), pady=6
        )
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky="ew", pady=6)
        if browse:
            ttk.Button(parent, text="浏览", command=browse).grid(
                row=row, column=2, padx=(10, 0), pady=6
            )
        parent.columnconfigure(1, weight=1)
        return entry

    def _build_data_tab(self) -> None:
        # 预览与「下一步」固定在底部：滚动的只是上方的配置卡片
        fixed = tk.Frame(self.data_tab, bg=BG)
        fixed.pack(side="bottom", fill="x", pady=(8, 0))

        wrap = self._scroll_area(self.data_tab)

        # ① 选择数据
        body = self._card(wrap, "① 选择数据", "支持 CSV 与 JSONL")
        self._row(body, 0, "数据文件", self.data_path, self._browse_data)
        fields = tk.Frame(body, bg=CARD)
        fields.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        tk.Label(fields, text="文本字段", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        self.text_box = ttk.Combobox(fields, textvariable=self.text_field, width=16)
        self.text_box.pack(side="left", padx=(8, 20))
        tk.Label(fields, text="标签字段", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        self.label_box = ttk.Combobox(fields, textvariable=self.label_field, width=16)
        self.label_box.pack(side="left", padx=8)
        ttk.Button(fields, text="预览数据", command=self._refresh_preview).pack(side="left", padx=12)

        # 一键处理需要的两个东西：质量要求 + 结果落哪
        opts = tk.Frame(body, bg=CARD)
        opts.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        tk.Label(opts, text="质量要求", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        ttk.Combobox(
            opts,
            textvariable=self.requirement,
            width=14,
            state="readonly",
            values=("准确率优先 accurate", "均衡 balanced", "覆盖优先 coverage"),
        ).pack(side="left", padx=(8, 18))
        tk.Checkbutton(
            opts,
            text="判不了的调模型兜底",
            variable=self.export_fallback,
            bg=CARD,
            fg=INK_MID,
            activebackground=CARD,
            activeforeground=INK,
            selectcolor=CARD,
            font=(FONT, 9),
            borderwidth=0,
            highlightthickness=0,
        ).pack(side="left")
        self._row(body, 3, "结果文件", self.result_path, self._browse_result_out)

        # 老师模型配置收进 ① 卡片：默认不用改，展开才显示
        self.advanced_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            body,
            text="自定义模型地址与 API Key（不预填，需自行填写；模板见 zeroinfer.env.example）",
            variable=self.advanced_var,
            command=self._toggle_advanced,
            bg=CARD,
            fg=INK_MID,
            activebackground=CARD,
            activeforeground=INK,
            selectcolor=CARD,
            font=(FONT, 9),
            anchor="w",
            borderwidth=0,
            highlightthickness=0,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self.model_box = tk.Frame(body, bg=CARD)
        self.model_box.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self._row(self.model_box, 0, "模型名称", self.teacher, width=30)
        self._row(self.model_box, 1, "兼容地址", self.base_url, width=56)
        tk.Label(self.model_box, text="API Key", bg=CARD, fg=INK_MID, font=(FONT, 9)).grid(
            row=2, column=0, sticky="w", padx=(0, 12), pady=6
        )
        ttk.Entry(self.model_box, textvariable=self.api_key, show="•", width=56).grid(
            row=2, column=1, sticky="ew", pady=6
        )
        self.model_box.columnconfigure(1, weight=1)
        self.model_box.grid_remove()

        # ② 预标注与人工复核（原编号 3 与 1 之间缺 2）
        body = self._card(wrap, "② 无标签数据", "先预标注，再逐条复核")
        tk.Label(
            body, text="允许的类别（逗号分隔）", bg=CARD, fg=INK_MID, font=(FONT, 9)
        ).grid(row=0, column=0, sticky="w", padx=(0, 12), pady=6)
        ttk.Entry(body, textvariable=self.labels, width=56).grid(row=0, column=1, sticky="ew", pady=6)
        body.columnconfigure(1, weight=1)

        actions = tk.Frame(body, bg=CARD)
        actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(actions, text="生成预标注草稿", style="Accent.TButton", command=self._annotate).pack(side="left")
        ttk.Button(actions, text="打开人工复核", command=self._review).pack(side="left", padx=8)
        tk.Label(
            actions, text="未逐条确认的标签不能用于训练", bg=CARD, fg=INK_DIM, font=(FONT, 9)
        ).pack(side="left", padx=12)

        # ③ 模型与凭据（折叠，不再用大灰按钮横在卡片之间）
        # ④ 数据预览
        preview_box = tk.Frame(fixed, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        preview_box.pack(fill="x")
        head = tk.Frame(preview_box, bg=CARD)
        head.pack(fill="x", padx=16, pady=(13, 8))
        tk.Label(head, text="③ 数据预览", bg=CARD, fg=INK, font=(FONT, 10, "bold")).pack(side="left")
        tk.Label(head, text="最多显示 100 行", bg=CARD, fg=INK_DIM, font=(FONT, 9)).pack(
            side="left", padx=(10, 0)
        )

        table = tk.Frame(preview_box, bg=CARD)
        table.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.preview = ttk.Treeview(
            table, columns=("id", "text", "label", "review"), show="headings", height=3
        )
        for key, title, width, stretch in (
            ("id", "ID", 70, False),
            ("text", "文本", 640, True),
            ("label", "标签", 120, False),
            ("review", "复核状态", 110, False),
        ):
            self.preview.heading(key, text=title, anchor="w")
            self.preview.column(key, width=width, minwidth=60, stretch=stretch, anchor="w")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.preview.yview)
        self.preview.configure(yscrollcommand=scroll.set)
        self.preview.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        # pack 之后再钉一次列宽：Treeview 会按容器宽度重算，先设容易被覆盖
        self.preview.column("id", width=56, minwidth=44, stretch=False)
        self.preview.column("text", width=620, minwidth=200, stretch=True)
        self.preview.column("label", width=90, minwidth=60, stretch=False)
        self.preview.column("review", width=90, minwidth=60, stretch=False)

        bar = tk.Frame(fixed, bg=BG)
        bar.pack(fill="x")
        ttk.Button(
            bar, text="下一步：检查与训练",
            command=lambda: self._go_to(self.train_tab),
        ).pack(side="right")
        ttk.Button(
            bar, text="一键处理并导出结果", style="Accent.TButton",
            command=self._run_export,
        ).pack(side="right", padx=(0, 8))
        ttk.Button(
            bar, text="看中间过程",
            command=self._run_pipeline,
        ).pack(side="right", padx=(0, 8))
        tk.Label(
            bar, text="数据带标签时，一步出结果文件", bg=BG, fg=INK_DIM, font=(FONT, 9),
        ).pack(side="right", padx=(0, 14))

    def _build_train_tab(self) -> None:
        fixed = tk.Frame(self.train_tab, bg=BG)
        fixed.pack(side="bottom", fill="x", pady=(8, 0))
        nav = tk.Frame(fixed, bg=BG)
        nav.pack(fill="x")
        ttk.Button(
            nav, text="下一步：评估规则", style="Accent.TButton",
            command=lambda: self._go_to(self.eval_tab),
        ).pack(side="right")

        wrap = self._scroll_area(self.train_tab)

        body = self._card(wrap, "① 可行性检查", "先确认这个任务值得固化")
        tk.Label(
            body,
            text="在带标签样本上检查老师准确率、判断稳定性与词级基线。未复核的预标注会被拒绝。",
            bg=CARD, fg=INK_DIM, font=(FONT, 9), wraplength=900, justify="left",
        ).pack(anchor="w", pady=(0, 10))
        opts = tk.Frame(body, bg=CARD)
        opts.pack(fill="x")
        tk.Label(opts, text="随机样本数", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        ttk.Entry(opts, textvariable=self.sample_count, width=8).pack(side="left", padx=8)
        ttk.Button(opts, text="运行可行性检查", style="Accent.TButton", command=self._check).pack(side="left", padx=8)

        body = self._card(wrap, "② 规则训练", "产出零依赖的 rules.py")
        tk.Label(
            body,
            text="训练会在所选数据内部分出 mining / calibration / holdout，请另选独立测试集做最终验收。",
            bg=CARD, fg=INK_DIM, font=(FONT, 9), wraplength=900, justify="left",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        self._row(body, 1, "规则输出文件", self.output_path, self._browse_rules_out)

        # 默认参数就是推荐值：参数收进折叠区，不打扰主流程
        self.fit_adv_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            body, text="调整训练参数（默认值已是最优）", variable=self.fit_adv_var,
            command=self._toggle_fit_adv, bg=CARD, fg=INK_MID,
            activebackground=CARD, activeforeground=INK, selectcolor=CARD,
            font=(FONT, 9), borderwidth=0, highlightthickness=0,
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.fit_adv = tk.Frame(body, bg=CARD)
        self.fit_adv.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        tk.Label(self.fit_adv, text="目标覆盖率", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        ttk.Entry(self.fit_adv, textvariable=self.target_coverage, width=8).pack(side="left", padx=6)
        tk.Label(self.fit_adv, text="最低直出准确率", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(
            side="left", padx=(16, 0)
        )
        ttk.Entry(self.fit_adv, textvariable=self.min_precision, width=8).pack(side="left", padx=6)
        self.llm_rules = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.fit_adv, text="启用 Path C（老师补充边界规则，训练更慢）", variable=self.llm_rules,
            bg=CARD, fg=INK_MID, activebackground=CARD, activeforeground=INK,
            selectcolor=CARD, font=(FONT, 9), borderwidth=0, highlightthickness=0,
        ).pack(side="left", padx=14)
        self.fit_adv.grid_remove()

        action = tk.Frame(body, bg=CARD)
        action.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        ttk.Button(action, text="开始训练", style="Accent.TButton", command=self._fit).pack(side="right")

        body = self._card(wrap, "③ 运行时行为")
        tk.Label(
            body,
            text="规则文件只处理高置信样本；没有规则命中或置信度不足时，运行时可回退给老师模型。"
                 "盲测集不要用来调阈值。",
            bg=CARD, fg=INK_DIM, font=(FONT, 9), wraplength=900, justify="left",
        ).pack(anchor="w")



    def _build_eval_tab(self) -> None:
        wrap = self._scroll_area(self.eval_tab)

        body = self._card(wrap, "① 规则文件")
        self._row(body, 0, "rules.py", self.rules_path, self._browse_rules)

        body = self._card(wrap, "② 独立测试集", "验收数字只认独立测试集")
        self._row(body, 0, "数据文件", self.test_path, self._browse_test)
        fields = tk.Frame(body, bg=CARD)
        fields.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        tk.Label(fields, text="文本字段", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        self.test_text_box = ttk.Combobox(fields, textvariable=self.test_text_field, width=16)
        self.test_text_box.pack(side="left", padx=(8, 20))
        tk.Label(fields, text="标签字段", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        self.test_label_box = ttk.Combobox(fields, textvariable=self.test_label_field, width=16)
        self.test_label_box.pack(side="left", padx=8)
        ttk.Button(fields, text="评估规则 + 老师", style="Accent.TButton", command=self._eval).pack(
            side="left", padx=12
        )
        ttk.Button(fields, text="只评估规则", command=self._eval_rules_only).pack(side="left")

        body = self._card(wrap, "③ 审查与试跑")
        row1 = tk.Frame(body, bg=CARD)
        row1.pack(fill="x")
        ttk.Button(row1, text="列出最弱规则", command=self._inspect).pack(side="left")
        ttk.Button(row1, text="导出规则包", command=self._export).pack(side="left", padx=8)

        tk.Label(body, text="输入一段文本试跑", bg=CARD, fg=INK_MID, font=(FONT, 9)).pack(
            anchor="w", pady=(12, 4)
        )
        pred = tk.Frame(body, bg=CARD)
        pred.pack(fill="x")
        ttk.Entry(pred, textvariable=self.prediction_text).pack(side="left", fill="x", expand=True)
        ttk.Button(pred, text="试跑", command=self._predict).pack(side="left", padx=(8, 0))

        tk.Label(
            wrap, text="完成评估后，可审查弱规则、单条试跑或导出规则包。",
            bg=BG, fg=INK_DIM, font=(FONT, 9),
        ).pack(anchor="w", pady=(2, 0))

    def _open_chat_window(self) -> None:
        """对话助手：独立窗口，不占用主流程的三个步骤。"""
        win = getattr(self, "chat_win", None)
        if win is not None and win.winfo_exists():
            win.lift()
            win.focus_force()
            return

        self.chat_win = tk.Toplevel(self.root)
        self.chat_win.title("对话助手")
        self.chat_win.geometry("880x760")
        self.chat_win.configure(bg=BG)
        self.chat_win.transient(self.root)

        head = tk.Frame(self.chat_win, bg=BG)
        head.pack(fill="x", padx=20, pady=(18, 0))
        tk.Label(head, text="对话助手", bg=BG, fg=INK, font=(FONT, 14, "bold")).pack(anchor="w")
        tk.Label(
            head,
            text="用自然语言描述要做什么。模型只负责把指令转成受控动作，实际执行仍由 ZeroInfer CLI 完成。",
            bg=BG, fg=INK_DIM, font=(FONT, 9),
        ).pack(anchor="w", pady=(2, 0))

        opts = tk.Frame(head, bg=BG)
        opts.pack(fill="x", pady=(12, 0))
        tk.Label(opts, text="模型", bg=BG, fg=INK_MID, font=(FONT, 9)).pack(side="left")
        ttk.Entry(opts, textvariable=self.teacher, width=18).pack(side="left", padx=6)
        tk.Label(opts, text="地址", bg=BG, fg=INK_MID, font=(FONT, 9)).pack(side="left", padx=(12, 0))
        ttk.Entry(opts, textvariable=self.base_url, width=32).pack(side="left", padx=6)

        auto = tk.Frame(head, bg=BG)
        auto.pack(fill="x", pady=(8, 0))
        ttk.Checkbutton(
            auto,
            text="跳过人工复核（直接接受老师标签）",
            variable=self.auto_review,
            style="BG.TCheckbutton",
        ).pack(side="left")
        tk.Label(auto, text="默认关闭，建议仅用于实验", bg=BG, fg=INK_DIM, font=(FONT, 9)).pack(
            side="left", padx=10
        )

        box = tk.Frame(self.chat_win, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        box.pack(fill="both", expand=True, padx=20, pady=(12, 0))
        self.chat_log = tk.Text(
            box,
            wrap="word",
            font=(FONT, 10),
            bg=CARD,
            fg=INK_MID,
            relief="flat",
            padx=14,
            pady=12,
            borderwidth=0,
            state="disabled",
        )
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.chat_log.yview)
        self.chat_log.configure(yscrollcommand=scroll.set)
        self.chat_log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        entry_row = tk.Frame(self.chat_win, bg=BG)
        entry_row.pack(fill="x", padx=20, pady=(10, 18))
        entry = ttk.Entry(entry_row, textvariable=self.chat_input)
        entry.pack(side="left", fill="x", expand=True)
        ttk.Button(entry_row, text="发送并执行", style="Accent.TButton", command=self._chat_send).pack(
            side="left", padx=(8, 0)
        )
        entry.bind("<Return>", lambda _e: self._chat_send())
        entry.focus_set()

        self._chat_write("ZeroInfer：告诉我你要做什么，例如「导入 train.jsonl 并检查」。")

    def _chat_write(self, text: str) -> None:
        log = getattr(self, "chat_log", None)
        if log is None or not log.winfo_exists():
            return
        log.configure(state="normal")
        log.insert("end", text + "\n\n")
        log.configure(state="disabled")
        log.see("end")

    def _chat_send(self) -> None:
        prompt = self.chat_input.get().strip()
        if not prompt or self.busy:
            return
        self.chat_input.set("")
        self._chat_write("你：" + prompt)
        threading.Thread(target=self._chat_worker, args=(prompt,), daemon=True).start()

    def _chat_worker(self, prompt: str) -> None:
        try:
            from zeroinfer.teacher import OpenAITeacher
            context = json.dumps({
                "data_path": self.data_path.get(), "rules_path": self.rules_path.get(), "test_path": self.test_path.get(),
                "labels": self.labels.get(), "auto_review": self.auto_review.get(),
            }, ensure_ascii=False)
            system = """你是 ZeroInfer 本地工作台的操作规划器。只输出一个 JSON 对象，不要 Markdown。
action 必须是 load、annotate、check、fit、eval、predict 之一。
字段：action、data_path、test_path、rules_path、output_path、labels、text。
用户没有给出的字段留空字符串。不要编造不存在的路径。"""
            user = f"当前状态：{context}\n用户指令：{prompt}"
            m_teacher, m_base, m_key = self._model_config()
            teacher = OpenAITeacher(m_teacher, m_base, m_key, 1)
            data = teacher._post({"model": teacher.model, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            raw = (data["choices"][0]["message"].get("content") or "").strip()
            match = re.search(r"\{.*\}", raw, re.S)
            action = json.loads(match.group(0) if match else raw)
            self.root.after(0, self._execute_chat_action, action)
        except Exception as exc:
            self.root.after(0, self._chat_write, f"ZeroInfer：指令解析失败：{exc}")

    def _execute_chat_action(self, action: dict) -> None:
        name = str(action.get("action", "")).lower()
        try:
            if name == "load":
                path = action.get("data_path", "")
                if not path or not Path(path).exists():
                    raise ValueError("数据文件路径不存在")
                self.data_path.set(path); self._load_fields(path, False); self._refresh_preview(); self.tabs.select(self.data_tab)
            elif name == "annotate":
                path = action.get("data_path", "")
                self.data_path.set(path); self._load_fields(path, False); self.labels.set(action.get("labels", "")); self._annotate(action.get("output_path") or None)
            elif name == "check":
                self._check()
            elif name == "fit":
                if action.get("data_path"): self.data_path.set(action["data_path"]); self._load_fields(action["data_path"], False)
                if action.get("output_path"): self.output_path.set(action["output_path"]); self.rules_path.set(action["output_path"])
                self._fit()
            elif name == "eval":
                if action.get("rules_path"): self.rules_path.set(action["rules_path"])
                if action.get("test_path"): self.test_path.set(action["test_path"]); self._load_fields(action["test_path"], True)
                self._eval()
            elif name == "predict":
                if action.get("rules_path"): self.rules_path.set(action["rules_path"])
                self.prediction_text.set(action.get("text", "")); self._predict()
            else:
                raise ValueError(f"不支持的动作：{name}")
            self._chat_write(f"ZeroInfer：已执行 {name}。")
        except Exception as exc:
            self._chat_write(f"ZeroInfer：执行失败：{exc}")

    def _toggle_fit_adv(self) -> None:
        if self.fit_adv_var.get():
            self.fit_adv.grid()
        else:
            self.fit_adv.grid_remove()

    def _toggle_advanced(self) -> None:
        # model_box 现在是 grid 布局（挂在 ① 卡片里），不是 pack
        if self.advanced_var.get():
            self.model_box.grid()
        else:
            self.model_box.grid_remove()

    def _go_to(self, tab) -> None:
        self.tabs.select(tab)

    def _on_tab_changed(self, _event=None) -> None:
        self._update_step_indicator(self.tabs.index(self.tabs.select()))

    def _update_step_indicator(self, index: int) -> None:
        """完成的步骤标绿、当前步标蓝、未到的置灰。"""
        for position, label in enumerate(getattr(self, "step_labels", [])):
            if position < index:
                label.configure(fg=OK, font=(FONT, 9, "bold"))
            elif position == index:
                label.configure(fg=ACCENT, font=(FONT, 9, "bold"))
            else:
                label.configure(fg=INK_DIM, font=(FONT, 9))

    def _apply_preset_data(self, path: str) -> None:
        """由 ZEROINFER_GUI_DATA 指定：启动即载入数据并预填产物路径。"""
        self.data_path.set(path)
        self._load_fields(path, test=False)
        self._refresh_preview()
        if not self.output_path.get().strip():
            src = Path(path)
            self.output_path.set(str(src.with_name(f"rules_{src.stem}.py")))

    def _browse_data(self) -> None:
        path = filedialog.askopenfilename(title="选择数据", filetypes=(("CSV / JSONL", "*.csv *.jsonl"), ("所有文件", "*.*")))
        if path:
            self.data_path.set(path)
            self._load_fields(path, test=False)
            self._refresh_preview()

    def _browse_test(self) -> None:
        path = filedialog.askopenfilename(title="选择独立测试集", filetypes=(("CSV / JSONL", "*.csv *.jsonl"), ("所有文件", "*.*")))
        if path:
            self.test_path.set(path)
            fields, _ = _read_rows(Path(path), 1)
            self.test_fields = fields
            self.test_text_box.configure(values=fields)
            self.test_label_box.configure(values=[NO_LABEL, *fields])
            self.test_text_field.set(self._guess(fields, ("text", "review", "sentence", "utterance")) or (fields[0] if fields else "text"))
            default_label = self._guess(fields, ("label", "category", "sentiment"))
            self.test_label_field.set(default_label or (fields[1] if len(fields) > 1 else NO_LABEL))

    def _load_fields(self, path: str, test: bool) -> None:
        fields, _ = _read_rows(Path(path), 1)
        if test:
            self.test_fields = fields
            self.test_text_box.configure(values=fields)
            self.test_label_box.configure(values=[NO_LABEL, *fields])
            self.test_text_field.set(self._guess(fields, ("text", "review", "sentence", "utterance")) or (fields[0] if fields else "text"))
            label = self._guess(fields, ("label", "category", "sentiment"))
            self.test_label_field.set(label or (fields[1] if len(fields) > 1 else NO_LABEL))
        else:
            self.data_fields = fields
            self.text_box.configure(values=fields)
            self.label_box.configure(values=[NO_LABEL, *fields])
            self.text_field.set(self._guess(fields, ("text", "review", "sentence", "utterance")) or (fields[0] if fields else "text"))
            label = self._guess(fields, ("label", "category", "sentiment"))
            self.label_field.set(label or (fields[1] if len(fields) > 1 else NO_LABEL))

    @staticmethod
    def _guess(fields: list[str], candidates: tuple[str, ...]) -> str | None:
        lower = {field.lower(): field for field in fields}
        return next((lower[name] for name in candidates if name in lower), None)

    def _refresh_preview(self) -> None:
        path = self.data_path.get().strip()
        if not path or not Path(path).exists():
            return
        try:
            fields, rows = _read_rows(Path(path), 100)
            if fields and not self.data_fields:
                self._load_fields(path, test=False)
            text_name = self.text_field.get()
            label_name = self.label_field.get()
            self.preview.delete(*self.preview.get_children())
            for i, row in enumerate(rows):
                text_key = text_name if text_name in row else ("text" if "text" in row else fields[0])
                label_key = label_name if label_name in row else "label"
                text = str(row.get(text_key, "")).replace("\n", " ").replace("\r", " ")[:220]
                label = str(row.get(label_key, "")) if label_name != NO_LABEL else ""
                status = str(row.get("review_status", ""))
                self.preview.insert("", "end", values=(row.get("id", i + 1), text, label, status))
        except Exception as exc:
            self._append_log(f"预览失败：{exc}")

    def _ensure_fields(self, is_test: bool = False) -> tuple[Path, str, str | None]:
        raw_path = self.test_path.get().strip() if is_test else self.data_path.get().strip()
        if not raw_path or not Path(raw_path).exists():
            raise ValueError("请先选择数据文件。")
        text_field = self.test_text_field.get() if is_test else self.text_field.get()
        label_field = self.test_label_field.get() if is_test else self.label_field.get()
        path = _canonical_jsonl(Path(raw_path), text_field, None if label_field == NO_LABEL else label_field, self.temp_root)
        canonical_text = "text" if Path(raw_path).suffix.lower() == ".csv" else text_field
        canonical_label = (None if label_field == NO_LABEL else ("label" if Path(raw_path).suffix.lower() == ".csv" else label_field))
        return path, canonical_text, canonical_label

    def _model_config(self) -> tuple[str, str, str]:
        """读取模型配置。不内置默认模型——任一为空就报错，让使用者自己填。"""
        teacher = self.teacher.get().strip()
        base = self.base_url.get().strip()
        key = self.api_key.get().strip()
        missing = [
            label
            for label, value in (("模型名称", teacher), ("兼容地址", base), ("API Key", key))
            if not value
        ]
        if missing:
            raise ValueError(
                "模型配置未填写完整（缺 " + "、".join(missing) + "）。\n"
                "请展开「自定义模型地址与 API Key」填写；"
                "或把 zeroinfer.env.example 复制为 zeroinfer.env 填好后重启。"
            )
        return teacher, base, key

    def _annotate(self, output_override: str | None = None) -> None:
        try:
            path, text_field, _label = self._ensure_fields()
            labels = self.labels.get().strip()
            if not labels:
                raise ValueError("请填写类别列表，例如：正面,负面。")
            out = output_override or filedialog.asksaveasfilename(title="保存待复核标签", defaultextension=".jsonl", initialfile="annotated-review.jsonl", filetypes=(("JSONL", "*.jsonl"),))
            if not out:
                return
            teacher, base, key = self._model_config()
            args = ["annotate", str(path), "--text-field", text_field, "--labels", labels, "--teacher", teacher, "--base-url", base, "--concurrency", "4", "--out", out]
            self.pending_draft_path = Path(out)
            self._run_cli(args, "生成预标注草稿", key)
        except Exception as exc:
            messagebox.showerror("无法预标注", str(exc), parent=self.root)

    def _review(self) -> None:
        path = Path(self.data_path.get().strip()) if self.data_path.get().strip() else None
        if not path or not path.exists() or path.suffix.lower() != ".jsonl":
            messagebox.showwarning("需要预标注 JSONL", "先生成预标注草稿，或选择一个待复核 JSONL 文件。", parent=self.root)
            return
        ReviewWindow(self, path)

    def _check(self) -> None:
        try:
            path, text_field, label_field = self._ensure_fields()
            if not label_field:
                raise ValueError("可行性检查需要带标签数据。请先生成预标注并人工复核。")
            teacher, base, key = self._model_config()
            args = ["check", str(path), "--text-field", text_field, "--label-field", label_field,
                    "--teacher", teacher, "--base-url", base,
                    "--concurrency", "4", "--sample", self.sample_count.get().strip()]
            self._run_cli(args, "可行性检查", key)
        except Exception as exc:
            messagebox.showerror("无法检查", str(exc), parent=self.root)

    def _fit(self) -> None:
        try:
            path, text_field, label_field = self._ensure_fields()
            if not label_field:
                raise ValueError("训练需要标签。请先完成预标注复核或选择带标签的数据。")
            if not self.output_path.get().strip():
                self._browse_rules_out()
            if not self.output_path.get().strip():
                return
            args = ["fit", str(path), "--text-field", text_field, "--label-field", label_field,
                    "--out", self.output_path.get().strip(), "--target-coverage", self.target_coverage.get().strip(),
                    "--min-precision", self.min_precision.get().strip()]
            key = None
            if self.llm_rules.get():
                teacher, base, key = self._model_config()
                args.extend(["--teacher", teacher, "--base-url", base, "--concurrency", "4"])
            else:
                args.append("--no-llm-rules")
            self.rules_path.set(self.output_path.get().strip())
            self._run_cli(args, "规则训练", key)
        except Exception as exc:
            messagebox.showerror("无法训练", str(exc), parent=self.root)

    def _browse_result_out(self) -> None:
        path = filedialog.asksaveasfilename(
            title="结果文件保存到",
            defaultextension=".jsonl",
            filetypes=[("JSONL", "*.jsonl"), ("所有文件", "*.*")],
        )
        if path:
            self.result_path.set(path)

    def _run_export(self) -> None:
        """一键处理并导出：调 run，一条命令从数据直接出结果文件。

        这是产品的主路径——用户不关心中间怎么挖规则、怎么定阈值，
        只要「数据进、结果出」。想看过程用旁边的「看中间过程」。
        """
        data = self.data_path.get().strip()
        if not data or not Path(data).exists():
            messagebox.showwarning(
                "缺少数据", "先在「① 选择数据」里挑一个 CSV 或 JSONL 文件。", parent=self.root
            )
            return

        label_f = self.label_field.get().strip()
        if not label_f or label_f == NO_LABEL:
            messagebox.showwarning(
                "这份数据没有标签",
                "一键处理需要带标签的数据——它要先训练才能判定。\n\n"
                "没有标签的话，先在「② 无标签数据」里生成预标注草稿并完成人工复核。",
                parent=self.root,
            )
            return

        out = self.result_path.get().strip()
        if not out:
            src = Path(data)
            out = str(src.with_name(f"{src.stem}-result.jsonl"))
            self.result_path.set(out)

        # 下拉框显示「均衡 balanced」，取最后一段作为参数值
        parts = self.requirement.get().strip().split()
        req = parts[-1] if parts else "balanced"

        args = [
            "run",
            data,
            "--text-field",
            self.text_field.get().strip() or "text",
            "--label-field",
            label_f,
            "--out",
            out,
            "--requirement",
            req,
        ]

        key = None
        if self.export_fallback.get():
            try:
                teacher, base, key = self._model_config()
            except ValueError as exc:
                messagebox.showerror("无法处理", str(exc), parent=self.root)
                return
            args += [
                "--fallback",
                "teacher",
                "--teacher",
                teacher,
                "--base-url",
                base,
                "--concurrency",
                "4",
            ]

        self._run_cli(args, "一键处理并导出", key)
        self._append_log(f"结果会写到：{out}")

    def _run_pipeline(self) -> None:
        """一键跑完：可行性检查 -> 规则训练 -> 独立评估。

        用户只需选好数据，剩下三步自动串起来；点「停止任务」会取消剩余步骤。
        """
        if self.busy:
            messagebox.showinfo("任务运行中", "等当前任务结束或停止后再试。", parent=self.root)
            return

        data = self.data_path.get().strip()
        if not data or not Path(data).exists():
            messagebox.showwarning(
                "缺少数据", "先在「① 选择数据」里挑一个 CSV 或 JSONL 文件。", parent=self.root
            )
            return

        text_f = self.text_field.get().strip() or "text"
        label_f = self.label_field.get().strip()
        if not label_f or label_f == NO_LABEL:
            messagebox.showwarning(
                "这份数据没有标签",
                "流水线需要已确认的标签。\n\n"
                "请先在「② 无标签数据」里生成预标注草稿并完成人工复核，再回来点「一键跑完」。",
                parent=self.root,
            )
            return

        # 产物路径自动推导，省掉一次「浏览」
        if not self.output_path.get().strip():
            src = Path(data)
            self.output_path.set(str(src.with_name(f"rules_{src.stem}.py")))
        out = Path(self.output_path.get().strip())
        split = out.parent / f"{out.stem}-split"

        try:
            teacher, base, key = self._model_config()
        except ValueError as exc:
            messagebox.showerror("模型配置未完成", str(exc), parent=self.root)
            return
        fit_extra = (
            ["--teacher", teacher, "--base-url", base, "--concurrency", "4"]
            if self.llm_rules.get()
            else ["--no-llm-rules"]
        )

        self._queue = [
            (
                ["check", data, "--text-field", text_f, "--label-field", label_f,
                 "--teacher", teacher, "--base-url", base, "--concurrency", "4",
                 "--sample", self.sample_count.get().strip()],
                "可行性检查",
                key,
            ),
            (
                ["fit", data, "--text-field", text_f, "--label-field", label_f,
                 "--out", str(out), "--save-split", str(split),
                 "--target-coverage", self.target_coverage.get().strip(),
                 "--min-precision", self.min_precision.get().strip(), *fit_extra],
                "规则训练",
                None,
            ),
            (
                ["eval", str(out), "--test", str(split / "test.jsonl"),
                 "--text-field", text_f, "--label-field", label_f,
                 "--teacher", teacher, "--base-url", base, "--concurrency", "4",
                 "--confusion"],
                "独立评估",
                key,
            ),
        ]
        self._pipeline_steps = [title for _, title, _ in self._queue]
        self._append_log("\n—— 一键流水线开始：检查 -> 训练 -> 评估 ——")
        args, title, k = self._queue.pop(0)
        self._run_cli(args, title, k)

    def _eval(self, with_teacher: bool = True) -> None:
        try:
            rules = self.rules_path.get().strip()
            if not rules or not Path(rules).exists():
                raise ValueError("请选择已经生成的 rules.py。")
            test, text_field, label_field = self._ensure_fields(is_test=True)
            if not label_field:
                raise ValueError("评估需要测试集标签字段。")
            args = ["eval", rules, "--test", str(test), "--text-field", text_field, "--label-field", label_field,
                    "--target-coverage", self.target_coverage.get().strip(), "--min-precision", self.min_precision.get().strip(), "--confusion"]
            key = None
            if with_teacher:
                teacher_name, base, key = self._model_config()
                args.extend(["--teacher", teacher_name, "--base-url", base, "--concurrency", "4"])
            self._run_cli(args, "独立测试评估", key)
        except Exception as exc:
            messagebox.showerror("无法评估", str(exc), parent=self.root)

    def _eval_rules_only(self) -> None:
        self._eval(with_teacher=False)

    def _inspect(self) -> None:
        rules = self.rules_path.get().strip()
        if not rules or not Path(rules).exists():
            messagebox.showwarning("需要规则文件", "先训练或选择一个 rules.py。", parent=self.root)
            return
        self._run_cli(["inspect", rules, "--worst", "15"], "规则审查")

    def _predict(self) -> None:
        rules = self.rules_path.get().strip()
        text = self.prediction_text.get().strip()
        if not rules or not Path(rules).exists():
            messagebox.showwarning("需要规则文件", "先训练或选择一个 rules.py。", parent=self.root)
            return
        if not text:
            return
        self._run_cli(["predict", rules, "--text", text, "--explain"], "单条预测")

    def _export(self) -> None:
        rules = self.rules_path.get().strip()
        if not rules or not Path(rules).exists():
            messagebox.showwarning("需要规则文件", "先训练或选择一个 rules.py。", parent=self.root)
            return
        out = filedialog.asksaveasfilename(title="导出规则包", defaultextension=".zip", initialfile="zeroinfer-rules.zip", filetypes=(("ZIP", "*.zip"),))
        if out:
            self._run_cli(["export", rules, "--name", "ZeroInfer 规则包", "--task", "ZeroInfer 任务", "--out", out], "导出规则包")

    def _browse_rules(self) -> None:
        path = filedialog.askopenfilename(title="选择规则文件", filetypes=(("Python rules", "*.py"), ("所有文件", "*.*")))
        if path:
            self.rules_path.set(path)
            self.output_path.set(path)

    def _browse_rules_out(self) -> None:
        path = filedialog.asksaveasfilename(title="保存生成的规则", defaultextension=".py", initialfile="rules.py", filetypes=(("Python", "*.py"),))
        if path:
            self.output_path.set(path)
            self.rules_path.set(path)

    def _run_cli(
        self, args: list[str], title: str, api_key: str | None = None, allow_busy: bool = False
    ) -> None:
        if self.busy and not allow_busy:
            messagebox.showinfo("任务运行中", "请等当前任务完成或停止后再开始新任务。", parent=self.root)
            return
        self.busy = True
        self.progress.start(10)
        self.stop_button.configure(state="normal")
        self.status.configure(text=f"正在运行：{title}")
        self._append_log(f"\n—— {title} ——")
        env = os.environ.copy()
        if api_key:
            env["ZEROINFER_API_KEY"] = api_key
        else:
            env.pop("ZEROINFER_API_KEY", None)
        entry = Path(__file__).resolve().parents[1] / "zeroinfer_app.py"
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--cli", *args]
            cwd = Path(sys.executable).resolve().parent
        else:
            command = [sys.executable, str(entry), "--cli", *args]
            cwd = entry.parent
        self.worker = threading.Thread(target=self._run_worker, args=(command, env, cwd, title), daemon=True)
        self.worker.start()

    def _run_worker(self, command, env, cwd, title) -> None:
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.active_process = subprocess.Popen(
                command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, creationflags=creationflags,
            )
            assert self.active_process.stdout is not None
            for raw in iter(self.active_process.stdout.readline, b""):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    line = raw.decode("mbcs", errors="replace")
                self.log_queue.put(line.rstrip("\r\n"))
            code = self.active_process.wait()
            self.log_queue.put(f"任务完成，退出码 {code}。")
        except Exception as exc:
            self.log_queue.put(f"任务启动失败：{exc}")
        finally:
            self.active_process = None
            self.root.after(0, self._finish_job, title)

    def _drain_queue(self) -> None:
        """流水线：上一个任务结束就自动启动下一个。"""
        if self._stopped_by_user:
            self._queue.clear()
            self._pipeline_steps = []
            self._stopped_by_user = False
            self.status.configure(text="已停止")
            return
        if not self._queue:
            if self._pipeline_steps:
                self.status.configure(text="流水线已跑完 · 结果见运行日志")
                self._append_log("\n—— 流水线结束 ——")
                self._pipeline_steps = []
            return
        args, title, key = self._queue.pop(0)
        done = len(self._pipeline_steps) - len(self._queue)
        self.status.configure(text=f"流水线 {done}/{len(self._pipeline_steps)}：{title}")
        self._run_cli(args, title, key, allow_busy=True)
    def _finish_job(self, title: str) -> None:
        self.busy = False
        self.progress.stop()
        self.stop_button.configure(state="disabled")
        self.status.configure(text=f"完成：{title}")
        if title == "规则训练" and self.output_path.get().strip() and Path(self.output_path.get().strip()).exists():
            generated = str(Path(self.output_path.get().strip()).resolve())
            self.output_path.set(generated)
            self.rules_path.set(generated)
            self.tabs.select(self.eval_tab)
            self._append_log(f"训练产物已自动填入评估页：{generated}")
        if title == "生成预标注草稿" and self.pending_draft_path and self.pending_draft_path.exists():
            if self.auto_review.get():
                rows = [json.loads(line) for line in self.pending_draft_path.open(encoding="utf-8") if line.strip()]
                with self.pending_draft_path.open("w", encoding="utf-8", newline="\n") as f:
                    for row in rows:
                        row["review_status"] = "approved"
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._append_log("已按设置跳过人工复核：老师标签被直接标记为 approved。")
            self.data_path.set(str(self.pending_draft_path))
            self.text_field.set("text")
            self.label_field.set("label")
            self.data_fields = []
            self._load_fields(str(self.pending_draft_path), test=False)
            self._refresh_preview()
            self._append_log("预标注草稿已载入。下一步打开人工复核；未确认的行不能训练。")
        self.pending_draft_path = None
        self._drain_queue()

    def _stop(self) -> None:
        self._stopped_by_user = True
        self._queue.clear()
        self._pipeline_steps = []
        process = self.active_process
        if process and process.poll() is None:
            process.terminate()
            self._append_log("已请求停止当前任务。")

    def _append_log(self, message: str) -> None:
        self.log.insert("end", message + "\n")
        self.log.see("end")

    def _drain_log_queue(self) -> None:
        try:
            while True:
                self._append_log(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        self.root.after(120, self._drain_log_queue)


def launch() -> None:
    root = tk.Tk()
    ZeroInferGUI(root)
    root.mainloop()
