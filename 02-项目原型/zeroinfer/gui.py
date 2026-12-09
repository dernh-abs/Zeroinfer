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
            style="Sub.TLabel",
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
        self.root.geometry("1120x820")
        self.root.minsize(920, 680)
        self.temp = tempfile.TemporaryDirectory(prefix="zeroinfer-")
        self.temp_root = Path(self.temp.name)
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.active_process: subprocess.Popen | None = None
        self.busy = False
        self.pending_draft_path: Path | None = None

        self.data_path = tk.StringVar()
        self.text_field = tk.StringVar(value="text")
        self.label_field = tk.StringVar(value="label")
        self.labels = tk.StringVar()
        self.teacher = tk.StringVar(value="qwen2.5:7b")
        self.base_url = tk.StringVar(value="http://127.0.0.1:11434/v1")
        self.api_key = tk.StringVar(value="ollama")
        self.rules_path = tk.StringVar()
        self.test_path = tk.StringVar()
        self.test_text_field = tk.StringVar(value="text")
        self.test_label_field = tk.StringVar(value="label")
        self.output_path = tk.StringVar()
        self.target_coverage = tk.StringVar(value="0.50")
        self.min_precision = tk.StringVar(value="0.95")
        self.sample_count = tk.StringVar(value="200")
        self.prediction_text = tk.StringVar()
        self.chat_input = tk.StringVar()
        self.auto_review = tk.BooleanVar(value=False)
        self.pending_annotation_output: str | None = None
        self.advanced_visible = False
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
        style.configure("TFrame", background="#f5f7fb")
        style.configure("TLabel", background="#f5f7fb", foreground="#1f2937", font=("Segoe UI", 9))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 20), foreground="#14213d")
        style.configure("Sub.TLabel", font=("Segoe UI", 10), foreground="#5b6475")
        style.configure("StepActive.TLabel", font=("Segoe UI Semibold", 10), foreground="#1c5bd6")
        style.configure("Card.TLabelframe", background="#ffffff", bordercolor="#d7deeb")
        style.configure("Card.TLabelframe.Label", background="#ffffff", foreground="#22345d", font=("Segoe UI Semibold", 10))
        style.configure("TButton", padding=(10, 6))
        style.configure("Accent.TButton", background="#1c5bd6", foreground="#ffffff", padding=(12, 7))
        style.map("Accent.TButton", background=[("active", "#1549b3"), ("disabled", "#aebbd1")])
        style.configure("TNotebook", background="#f5f7fb", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 9), font=("Segoe UI Semibold", 9))

    def _build(self) -> None:
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 14))
        ttk.Label(header, text="ZeroInfer", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="把高把握的重复分类交给本地规则；不确定的样本保留给老师模型。",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(3, 0))
        steps = ttk.Frame(header)
        steps.pack(fill="x", pady=(12, 0))
        self.step_labels = []
        for step in ("1  导入并确认数据", "2  检查并训练规则", "3  评估并导出"):
            label = ttk.Label(steps, text=step, style="Sub.TLabel")
            label.pack(side="left", padx=(0, 28))
            self.step_labels.append(label)

        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill="both", expand=True)
        self.data_tab = ttk.Frame(self.tabs, padding=14)
        self.train_tab = ttk.Frame(self.tabs, padding=14)
        self.eval_tab = ttk.Frame(self.tabs, padding=14)
        self.chat_tab = ttk.Frame(self.tabs, padding=14)
        self.tabs.add(self.data_tab, text="数据与标注")
        self.tabs.add(self.train_tab, text="检查与训练")
        self.tabs.add(self.eval_tab, text="评估与规则")
        self.tabs.add(self.chat_tab, text="对话控制")
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._build_data_tab()
        self._build_train_tab()
        self._build_eval_tab()
        self._build_chat_tab()
        self._update_step_indicator(0)

        log_card = ttk.LabelFrame(outer, text="运行日志", style="Card.TLabelframe", padding=10)
        log_card.pack(fill="both", expand=False, pady=(12, 0))
        self.log = tk.Text(log_card, height=5, wrap="word", font=("Consolas", 9), bg="#111827", fg="#e5e7eb", insertbackground="white", relief="flat")
        log_scroll = ttk.Scrollbar(log_card, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=log_scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")
        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(8, 0))
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=180)
        self.progress.pack(side="left")
        self.status = ttk.Label(footer, text="就绪")
        self.status.pack(side="left", padx=10)
        self.stop_button = ttk.Button(footer, text="停止任务", command=self._stop, state="disabled")
        self.stop_button.pack(side="right")

    def _row(self, parent, row: int, label: str, variable: tk.StringVar, browse=None, width=56):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky="ew", pady=5)
        if browse:
            ttk.Button(parent, text="浏览…", command=browse).grid(row=row, column=2, padx=(8, 0), pady=5)
        parent.columnconfigure(1, weight=1)
        return entry

    def _build_data_tab(self) -> None:
        file_box = ttk.LabelFrame(self.data_tab, text="1. 选择数据", style="Card.TLabelframe", padding=12)
        file_box.pack(fill="x", pady=(0, 10))
        self._row(file_box, 0, "CSV / JSONL", self.data_path, self._browse_data)
        fields = ttk.Frame(file_box)
        fields.grid(row=1, column=0, columnspan=3, sticky="ew")
        ttk.Label(fields, text="文本字段").pack(side="left")
        self.text_box = ttk.Combobox(fields, textvariable=self.text_field, width=18)
        self.text_box.pack(side="left", padx=(6, 18))
        ttk.Label(fields, text="标签字段").pack(side="left")
        self.label_box = ttk.Combobox(fields, textvariable=self.label_field, width=18)
        self.label_box.pack(side="left", padx=6)
        ttk.Button(fields, text="预览数据", command=self._refresh_preview).pack(side="left", padx=10)

        advanced = ttk.Frame(self.data_tab)
        advanced.pack(fill="x", pady=(0, 8))
        self.advanced_button = ttk.Button(advanced, text="高级设置（模型地址 / API Key）", command=self._toggle_advanced)
        self.advanced_button.pack(anchor="w")
        self.model_box = ttk.LabelFrame(self.data_tab, text="高级设置", style="Card.TLabelframe", padding=12)
        self._row(self.model_box, 0, "模型名称", self.teacher, width=30)
        self._row(self.model_box, 1, "OpenAI 兼容地址", self.base_url, width=56)
        ttk.Label(self.model_box, text="API Key").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Entry(self.model_box, textvariable=self.api_key, show="•", width=56).grid(row=2, column=1, sticky="ew", pady=5)
        self.model_box.columnconfigure(1, weight=1)

        label_box = ttk.LabelFrame(self.data_tab, text="3. 无标签数据：先预标注，再人工复核", style="Card.TLabelframe", padding=12)
        label_box.pack(fill="x", pady=(0, 10))
        self._row(label_box, 0, "允许的类别（逗号分隔）", self.labels, width=56)
        actions = ttk.Frame(label_box)
        actions.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Button(actions, text="生成预标注草稿", style="Accent.TButton", command=self._annotate).pack(side="left")
        ttk.Button(actions, text="打开人工复核", command=self._review).pack(side="left", padx=8)
        ttk.Label(actions, text="未逐条确认的标签不能用于训练。", style="Sub.TLabel").pack(side="left", padx=10)

        preview_box = ttk.LabelFrame(self.data_tab, text="数据预览（最多显示 100 行）", style="Card.TLabelframe", padding=8)
        preview_box.pack(fill="both", expand=True)
        self.preview = ttk.Treeview(preview_box, columns=("id", "text", "label", "review"), show="headings", height=8)
        for key, title, width in (("id", "ID", 80), ("text", "文本", 570), ("label", "标签", 120), ("review", "复核", 90)):
            self.preview.heading(key, text=title)
            self.preview.column(key, width=width, stretch=(key == "text"))
        scroll = ttk.Scrollbar(preview_box, orient="vertical", command=self.preview.yview)
        self.preview.configure(yscrollcommand=scroll.set)
        self.preview.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        ttk.Button(self.data_tab, text="下一步：检查与训练 →", style="Accent.TButton", command=lambda: self._go_to(self.train_tab)).pack(anchor="e", pady=(10, 0))

    def _build_train_tab(self) -> None:
        check_box = ttk.LabelFrame(self.train_tab, text="任务检查", style="Card.TLabelframe", padding=14)
        check_box.pack(fill="x", pady=(0, 12))
        ttk.Label(check_box, text="在带标签样本上检查老师准确率、稳定性和词级基线。未复核预标注会被拒绝。", style="Sub.TLabel", wraplength=850).pack(anchor="w", pady=(0, 8))
        check_opts = ttk.Frame(check_box)
        check_opts.pack(fill="x")
        ttk.Label(check_opts, text="随机样本数").pack(side="left")
        ttk.Entry(check_opts, textvariable=self.sample_count, width=8).pack(side="left", padx=8)
        ttk.Button(check_opts, text="运行可行性检查", style="Accent.TButton", command=self._check).pack(side="left", padx=8)

        fit_box = ttk.LabelFrame(self.train_tab, text="规则训练", style="Card.TLabelframe", padding=14)
        fit_box.pack(fill="x", pady=(0, 12))
        ttk.Label(fit_box, text="训练会从所选数据内部分出 mining / calibration / holdout。请另选独立测试集做最终验收。", style="Sub.TLabel", wraplength=850).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self._row(fit_box, 1, "规则输出文件", self.output_path, self._browse_rules_out)
        fit_opts = ttk.Frame(fit_box)
        fit_opts.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        ttk.Label(fit_opts, text="目标覆盖率").pack(side="left")
        ttk.Entry(fit_opts, textvariable=self.target_coverage, width=8).pack(side="left", padx=6)
        ttk.Label(fit_opts, text="最低直出准确率").pack(side="left", padx=(12, 0))
        ttk.Entry(fit_opts, textvariable=self.min_precision, width=8).pack(side="left", padx=6)
        self.llm_rules = tk.BooleanVar(value=False)
        ttk.Checkbutton(fit_opts, text="启用 Path C（老师生成边界规则；会增加训练时间）", variable=self.llm_rules).pack(side="left", padx=12)
        ttk.Button(fit_opts, text="开始训练", style="Accent.TButton", command=self._fit).pack(side="right")

        tip = ttk.LabelFrame(self.train_tab, text="运行说明", style="Card.TLabelframe", padding=14)
        tip.pack(fill="x")
        ttk.Label(tip, text="规则文件只处理高置信样本。没有规则命中或置信度不足时，运行时可回退到老师模型；盲测集不要用于调阈值。", style="Sub.TLabel", wraplength=850).pack(anchor="w")
        ttk.Button(self.train_tab, text="下一步：评估规则 →", style="Accent.TButton", command=lambda: self._go_to(self.eval_tab)).pack(anchor="e", pady=(12, 0))

    def _build_eval_tab(self) -> None:
        rules_box = ttk.LabelFrame(self.eval_tab, text="规则文件", style="Card.TLabelframe", padding=12)
        rules_box.pack(fill="x", pady=(0, 10))
        self._row(rules_box, 0, "rules.py", self.rules_path, self._browse_rules)
        test_box = ttk.LabelFrame(self.eval_tab, text="独立测试集", style="Card.TLabelframe", padding=12)
        test_box.pack(fill="x", pady=(0, 10))
        self._row(test_box, 0, "CSV / JSONL", self.test_path, self._browse_test)
        fields = ttk.Frame(test_box)
        fields.grid(row=1, column=0, columnspan=3, sticky="ew")
        ttk.Label(fields, text="文本字段").pack(side="left")
        self.test_text_box = ttk.Combobox(fields, textvariable=self.test_text_field, width=18)
        self.test_text_box.pack(side="left", padx=(6, 18))
        ttk.Label(fields, text="标签字段").pack(side="left")
        self.test_label_box = ttk.Combobox(fields, textvariable=self.test_label_field, width=18)
        self.test_label_box.pack(side="left", padx=6)
        ttk.Button(fields, text="评估规则 + Qwen", style="Accent.TButton", command=self._eval).pack(side="left", padx=12)
        ttk.Button(fields, text="只评估规则", command=self._eval_rules_only).pack(side="left")

        inspect_box = ttk.LabelFrame(self.eval_tab, text="规则审查与单条预测", style="Card.TLabelframe", padding=12)
        inspect_box.pack(fill="x", pady=(0, 10))
        inspect_actions = ttk.Frame(inspect_box)
        inspect_actions.pack(fill="x")
        ttk.Button(inspect_actions, text="列出最弱规则", command=self._inspect).pack(side="left")
        ttk.Button(inspect_actions, text="导出规则包…", command=self._export).pack(side="left", padx=8)
        ttk.Label(inspect_box, text="输入文本").pack(anchor="w", pady=(10, 4))
        pred_row = ttk.Frame(inspect_box)
        pred_row.pack(fill="x")
        ttk.Entry(pred_row, textvariable=self.prediction_text).pack(side="left", fill="x", expand=True)
        ttk.Button(pred_row, text="试跑", command=self._predict).pack(side="left", padx=(8, 0))
        ttk.Label(self.eval_tab, text="完成评估后，可审查弱规则、单条试跑或导出规则包。", style="Sub.TLabel").pack(anchor="w", pady=(8, 0))

    def _build_chat_tab(self) -> None:
        intro = ttk.LabelFrame(self.chat_tab, text="用自然语言操作 ZeroInfer", style="Card.TLabelframe", padding=14)
        intro.pack(fill="x", pady=(0, 10))
        ttk.Label(
            intro,
            text="例如：导入 train.jsonl 并检查；训练规则并保存到 rules.py；用 rules.py 评估 test.jsonl。\n模型只负责把指令转换成受控动作，实际执行仍由 ZeroInfer CLI 完成。",
            style="Sub.TLabel", wraplength=900,
        ).pack(anchor="w")
        opts = ttk.Frame(intro)
        opts.pack(fill="x", pady=(10, 0))
        ttk.Label(opts, text="模型").pack(side="left")
        ttk.Entry(opts, textvariable=self.teacher, width=22).pack(side="left", padx=6)
        ttk.Label(opts, text="地址").pack(side="left", padx=(12, 0))
        ttk.Entry(opts, textvariable=self.base_url, width=36).pack(side="left", padx=6)
        ttk.Checkbutton(opts, text="跳过人工复核（直接接受老师标签）", variable=self.auto_review).pack(side="left", padx=12)
        ttk.Label(opts, text="默认关闭，建议仅用于实验。", style="Sub.TLabel").pack(side="left")

        chat_box = ttk.LabelFrame(self.chat_tab, text="对话", style="Card.TLabelframe", padding=8)
        chat_box.pack(fill="both", expand=True)
        self.chat_log = tk.Text(chat_box, height=18, wrap="word", font=("Segoe UI", 10), bg="#ffffff", fg="#1f2937", relief="flat", state="disabled")
        chat_scroll = ttk.Scrollbar(chat_box, orient="vertical", command=self.chat_log.yview)
        self.chat_log.configure(yscrollcommand=chat_scroll.set)
        self.chat_log.pack(side="left", fill="both", expand=True)
        chat_scroll.pack(side="right", fill="y")
        entry_row = ttk.Frame(self.chat_tab)
        entry_row.pack(fill="x", pady=(10, 0))
        ttk.Entry(entry_row, textvariable=self.chat_input).pack(side="left", fill="x", expand=True)
        ttk.Button(entry_row, text="发送并执行", style="Accent.TButton", command=self._chat_send).pack(side="left", padx=(8, 0))
        self._chat_write("ZeroInfer：告诉我你要做什么，我会调用当前工作台流程。")

    def _chat_write(self, text: str) -> None:
        self.chat_log.configure(state="normal")
        self.chat_log.insert("end", text + "\n\n")
        self.chat_log.configure(state="disabled")
        self.chat_log.see("end")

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
            teacher = OpenAITeacher(self.teacher.get().strip(), self.base_url.get().strip(), self.api_key.get().strip(), 1)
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

    def _toggle_advanced(self) -> None:
        self.advanced_visible = not self.advanced_visible
        if self.advanced_visible:
            self.model_box.pack(fill="x", pady=(0, 10), before=self.advanced_button.master)
            self.advanced_button.configure(text="收起高级设置")
        else:
            self.model_box.pack_forget()
            self.advanced_button.configure(text="高级设置（模型地址 / API Key）")

    def _go_to(self, tab) -> None:
        self.tabs.select(tab)

    def _on_tab_changed(self, _event=None) -> None:
        self._update_step_indicator(self.tabs.index(self.tabs.select()))

    def _update_step_indicator(self, index: int) -> None:
        for position, label in enumerate(getattr(self, "step_labels", [])):
            label.configure(style="StepActive.TLabel" if position == index else "Sub.TLabel")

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

    def _annotate(self, output_override: str | None = None) -> None:
        try:
            path, text_field, _label = self._ensure_fields()
            labels = self.labels.get().strip()
            if not labels:
                raise ValueError("请填写类别列表，例如：正面,负面。")
            out = output_override or filedialog.asksaveasfilename(title="保存待复核标签", defaultextension=".jsonl", initialfile="annotated-review.jsonl", filetypes=(("JSONL", "*.jsonl"),))
            if not out:
                return
            args = ["annotate", str(path), "--text-field", text_field, "--labels", labels, "--teacher", self.teacher.get().strip(), "--base-url", self.base_url.get().strip(), "--concurrency", "4", "--out", out]
            self.pending_draft_path = Path(out)
            self._run_cli(args, "生成预标注草稿", self.api_key.get())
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
            args = ["check", str(path), "--text-field", text_field, "--label-field", label_field,
                    "--teacher", self.teacher.get().strip(), "--base-url", self.base_url.get().strip(),
                    "--concurrency", "4", "--sample", self.sample_count.get().strip()]
            self._run_cli(args, "可行性检查", self.api_key.get())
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
            if self.llm_rules.get():
                args.extend(["--teacher", self.teacher.get().strip(), "--base-url", self.base_url.get().strip(), "--concurrency", "4"])
            else:
                args.append("--no-llm-rules")
            self.rules_path.set(self.output_path.get().strip())
            self._run_cli(args, "规则训练", self.api_key.get() if self.llm_rules.get() else None)
        except Exception as exc:
            messagebox.showerror("无法训练", str(exc), parent=self.root)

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
                args.extend(["--teacher", self.teacher.get().strip(), "--base-url", self.base_url.get().strip(), "--concurrency", "4"])
                key = self.api_key.get()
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

    def _run_cli(self, args: list[str], title: str, api_key: str | None = None) -> None:
        if self.busy:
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

    def _stop(self) -> None:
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
