
import os
import threading
import queue
import random
from dataclasses import dataclass
from typing import List

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk, ImageEnhance, ImageFilter, ImageOps
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
STAGES = [
    ("crop", "Crop"),
    ("resize", "Resize"),
    ("color", "Color"),
    ("augment", "Augment"),
]


@dataclass
class CropRect:
    x1: int
    y1: int
    x2: int
    y2: int

    def as_tuple(self):
        return (min(self.x1, self.x2), min(self.y1, self.y2), max(self.x1, self.x2), max(self.y1, self.y2))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Preprocessing GUI")
        self.state("zoomed")

        self.images: List[str] = []
        self.crops: List[CropRect] = []
        self.current_image_path = None
        self.current_index = 0
        self.preview_scale = 1.0
        self.preview_offset = (0, 0)
        self.preview_photo = None
        self.preview_image_size = None
        self.raw_image_size = None
        self.drawing = False
        self.drag_start = None
        self.drag_rect_id = None
        self.worker_thread = None
        self.progress_queue = queue.Queue()
        self.preview_job = None
        self.input_mode = None
        self.input_root = None
        self.warned_crop_order = False

        self.stage_order = [s[0] for s in STAGES]

        self._build_ui()
        self._bind_live_preview_vars()
        self.after(0, self._refresh_layout)

    def _build_ui(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left_container = ttk.Frame(self)
        left_container.grid(row=0, column=0, sticky="nsew")
        left_container.rowconfigure(0, weight=1)
        left_container.columnconfigure(0, weight=1)

        left_canvas = tk.Canvas(left_container, highlightthickness=0, width=380)
        left_canvas.grid(row=0, column=0, sticky="nsew")
        left_scroll = ttk.Scrollbar(left_container, orient="vertical", command=left_canvas.yview)
        left_scroll.grid(row=0, column=1, sticky="ns")
        left_canvas.configure(yscrollcommand=left_scroll.set)

        left = ttk.Frame(left_canvas)
        left_window_id = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _on_left_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
            left_canvas.itemconfigure(left_window_id, width=left_canvas.winfo_width())

        left.bind("<Configure>", _on_left_configure)
        left_canvas.bind("<Configure>", _on_left_configure)

        def _on_left_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        left_canvas.bind("<MouseWheel>", _on_left_mousewheel)
        left.bind("<MouseWheel>", _on_left_mousewheel)

        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        self._build_left_panel(left)
        self._build_right_panel(right)

    def _build_left_panel(self, parent):
        io_frame = ttk.LabelFrame(parent, text="Input / Output")
        io_frame.pack(fill="x", padx=8, pady=8)

        ttk.Button(io_frame, text="Select Folder", command=self.select_folder).pack(fill="x", padx=6, pady=4)
        ttk.Button(io_frame, text="Select Files", command=self.select_files).pack(fill="x", padx=6, pady=4)

        self.output_var = tk.StringVar()
        out_row = ttk.Frame(io_frame)
        out_row.pack(fill="x", padx=6, pady=4)
        ttk.Entry(out_row, textvariable=self.output_var).pack(side="left", fill="x", expand=True)
        ttk.Button(out_row, text="Output...", command=self.select_output).pack(side="left", padx=4)

        label_frame = ttk.LabelFrame(parent, text="Labels")
        label_frame.pack(fill="x", padx=8, pady=8)
        self.label_from_parent_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(label_frame, text="Use parent folder as label", variable=self.label_from_parent_var).pack(anchor="w", padx=6, pady=2)
        row = ttk.Frame(label_frame)
        row.pack(fill="x", padx=6, pady=2)
        ttk.Label(row, text="Default label").pack(side="left")
        self.default_label_var = tk.StringVar(value="unlabeled")
        ttk.Entry(row, textvariable=self.default_label_var).pack(side="left", fill="x", expand=True, padx=6)

        nav_frame = ttk.LabelFrame(parent, text="Images")
        nav_frame.pack(fill="x", padx=8, pady=8)
        self.image_label_var = tk.StringVar(value="No images loaded")
        ttk.Label(nav_frame, textvariable=self.image_label_var).pack(anchor="w", padx=6, pady=2)
        nav_row = ttk.Frame(nav_frame)
        nav_row.pack(fill="x", padx=6, pady=4)
        ttk.Button(nav_row, text="Previous", command=self.prev_image).pack(side="left")
        ttk.Button(nav_row, text="Next", command=self.next_image).pack(side="left", padx=6)

        crop_frame = ttk.LabelFrame(parent, text="Crop")
        crop_frame.pack(fill="x", padx=8, pady=8)

        ttk.Label(crop_frame, text="Draw rectangles on raw preview.").pack(anchor="w", padx=6, pady=2)
        crop_opts = ttk.Frame(crop_frame)
        crop_opts.pack(fill="x", padx=6, pady=2)
        ttk.Label(crop_opts, text="Jitter %").pack(side="left")
        self.crop_jitter_pct = tk.DoubleVar(value=10.0)
        ttk.Entry(crop_opts, textvariable=self.crop_jitter_pct, width=6).pack(side="left", padx=4)
        ttk.Label(crop_opts, text="Variants").pack(side="left", padx=6)
        self.crop_variants = tk.IntVar(value=2)
        ttk.Entry(crop_opts, textvariable=self.crop_variants, width=4).pack(side="left")
        btn_row = ttk.Frame(crop_frame)
        btn_row.pack(fill="x", padx=6, pady=4)
        ttk.Button(btn_row, text="Clear Crops", command=self.clear_crops).pack(side="left")

        pipeline_frame = ttk.LabelFrame(parent, text="Pipeline Order")
        pipeline_frame.pack(fill="x", padx=8, pady=8)
        self.stage_listbox = tk.Listbox(pipeline_frame, height=4, exportselection=False)
        for _, label in STAGES:
            self.stage_listbox.insert(tk.END, label)
        self.stage_listbox.pack(side="left", fill="x", expand=True, padx=6, pady=4)
        btn_col = ttk.Frame(pipeline_frame)
        btn_col.pack(side="left", padx=4)
        ttk.Button(btn_col, text="Up", command=self.move_stage_up).pack(fill="x", pady=2)
        ttk.Button(btn_col, text="Down", command=self.move_stage_down).pack(fill="x", pady=2)
        pre_frame = ttk.LabelFrame(parent, text="Preprocessing")
        pre_frame.pack(fill="x", padx=8, pady=8)

        self.brightness = self._add_slider(pre_frame, "Brightness", 0.2, 2.0, 1.0)
        self.contrast = self._add_slider(pre_frame, "Contrast", 0.2, 2.0, 1.0)
        self.saturation = self._add_slider(pre_frame, "Saturation", 0.0, 2.0, 1.0)
        self.hue = self._add_slider(pre_frame, "Hue", -0.5, 0.5, 0.0)
        self.gamma = self._add_slider(pre_frame, "Gamma", 0.3, 3.0, 1.0)

        extra_row = ttk.Frame(pre_frame)
        extra_row.pack(fill="x", padx=6, pady=2)
        self.autocontrast_var = tk.BooleanVar(value=False)
        self.equalize_var = tk.BooleanVar(value=False)
        self.invert_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(extra_row, text="Auto-contrast", variable=self.autocontrast_var).pack(side="left")
        ttk.Checkbutton(extra_row, text="Equalize", variable=self.equalize_var).pack(side="left", padx=6)
        ttk.Checkbutton(extra_row, text="Invert", variable=self.invert_var).pack(side="left")

        gray_row = ttk.Frame(pre_frame)
        gray_row.pack(fill="x", padx=6, pady=2)
        self.grayscale_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(gray_row, text="Random grayscale", variable=self.grayscale_var).pack(side="left")
        self.grayscale_prob = tk.DoubleVar(value=0.2)
        ttk.Label(gray_row, text="p").pack(side="left", padx=4)
        ttk.Entry(gray_row, textvariable=self.grayscale_prob, width=6).pack(side="left")

        resize_row = ttk.Frame(pre_frame)
        resize_row.pack(fill="x", padx=6, pady=2)
        ttk.Label(resize_row, text="Resize (W x H)").pack(side="left")
        self.resize_w = tk.StringVar()
        self.resize_h = tk.StringVar()
        ttk.Entry(resize_row, textvariable=self.resize_w, width=6).pack(side="left", padx=4)
        ttk.Entry(resize_row, textvariable=self.resize_h, width=6).pack(side="left", padx=4)
        self.keep_aspect_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(resize_row, text="Keep Aspect", variable=self.keep_aspect_var).pack(side="left", padx=6)

        aug_frame = ttk.LabelFrame(parent, text="Augmentations")
        aug_frame.pack(fill="x", padx=8, pady=8)

        self.rotation = self._add_slider(aug_frame, "Rotation (deg)", 0, 180, 0)
        self.shift_h = self._add_slider(aug_frame, "Shift Horizontal %", 0, 50, 0)
        self.shift_v = self._add_slider(aug_frame, "Shift Vertical %", 0, 50, 0)
        self.flip_h = tk.BooleanVar(value=False)
        self.flip_v = tk.BooleanVar(value=False)
        flip_row = ttk.Frame(aug_frame)
        flip_row.pack(fill="x", padx=6, pady=2)
        ttk.Checkbutton(flip_row, text="Flip Horizontal", variable=self.flip_h).pack(side="left")
        ttk.Checkbutton(flip_row, text="Flip Vertical", variable=self.flip_v).pack(side="left", padx=8)

        self.noise = self._add_slider(aug_frame, "Noise", 0.0, 0.1, 0.0)
        self.blur = self._add_slider(aug_frame, "Gaussian Blur", 0.0, 5.0, 0.0)
        self.sharpen = self._add_slider(aug_frame, "Sharpen", 0.0, 2.0, 0.0)

        if HAS_CV2:
            self.perspective = self._add_slider(aug_frame, "Perspective", 0.0, 0.1, 0.0)
        else:
            self.perspective = tk.DoubleVar(value=0.0)
            ttk.Label(aug_frame, text="Perspective (OpenCV missing)").pack(anchor="w", padx=6, pady=2)

        cutout_row = ttk.Frame(aug_frame)
        cutout_row.pack(fill="x", padx=6, pady=2)
        self.cutout_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(cutout_row, text="Cutout", variable=self.cutout_var).pack(side="left")
        ttk.Label(cutout_row, text="Size% ").pack(side="left")
        self.cutout_size = tk.DoubleVar(value=20.0)
        ttk.Entry(cutout_row, textvariable=self.cutout_size, width=6).pack(side="left")
        ttk.Label(cutout_row, text="Count").pack(side="left", padx=4)
        self.cutout_count = tk.IntVar(value=1)
        ttk.Entry(cutout_row, textvariable=self.cutout_count, width=4).pack(side="left")

        random_row = ttk.Frame(aug_frame)
        random_row.pack(fill="x", padx=6, pady=2)
        self.randomize_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(random_row, text="Randomize Augmentations", variable=self.randomize_var).pack(side="left")
        ttk.Label(random_row, text="Copies per Image").pack(side="left", padx=6)
        self.copies_var = tk.IntVar(value=1)
        ttk.Entry(random_row, textvariable=self.copies_var, width=4).pack(side="left")

        action_frame = ttk.Frame(parent)
        action_frame.pack(fill="x", padx=8, pady=8)
        ttk.Button(action_frame, text="Start Processing", command=self.start_processing).pack(fill="x", pady=4)

        self.progress = ttk.Progressbar(parent, mode="determinate")
        self.progress.pack(fill="x", padx=8, pady=8)

    def _refresh_layout(self):
        self.update_idletasks()

    def _build_right_panel(self, parent):
        title = ttk.Label(parent, text="Preview", font=("Segoe UI", 14, "bold"))
        title.grid(row=0, column=0, sticky="w", padx=8, pady=8)

        self.canvas = tk.Canvas(parent, bg="#222")
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self.canvas.bind("<ButtonPress-1>", self.on_canvas_down)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_up)
    def _bind_live_preview_vars(self):
        vars_to_bind = [
            self.brightness,
            self.contrast,
            self.saturation,
            self.hue,
            self.gamma,
            self.autocontrast_var,
            self.equalize_var,
            self.invert_var,
            self.grayscale_var,
            self.grayscale_prob,
            self.resize_w,
            self.resize_h,
            self.keep_aspect_var,
            self.rotation,
            self.shift_h,
            self.shift_v,
            self.flip_h,
            self.flip_v,
            self.noise,
            self.blur,
            self.sharpen,
            self.perspective,
            self.cutout_var,
            self.cutout_size,
            self.cutout_count,
            self.randomize_var,
            self.copies_var,
            self.crop_jitter_pct,
            self.crop_variants,
        ]
        for var in vars_to_bind:
            var.trace_add("write", self._on_setting_change)

    def _on_setting_change(self, *args):
        self.schedule_preview_update()

    def schedule_preview_update(self, delay=200):
        if self.preview_job is not None:
            self.after_cancel(self.preview_job)
        self.preview_job = self.after(delay, self.update_preview)

    def _add_slider(self, parent, label, from_, to, default):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=6, pady=2)
        ttk.Label(row, text=label).pack(side="left")
        var = tk.DoubleVar(value=default)
        scale = ttk.Scale(row, from_=from_, to=to, variable=var, orient="horizontal")
        scale.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Label(row, textvariable=var, width=6).pack(side="left")
        return var

    def select_folder(self):
        folder = filedialog.askdirectory(title="Select Image Folder")
        if not folder:
            return
        self.input_mode = "folder"
        self.input_root = folder
        self.images = self._scan_images(folder)
        self._refresh_listbox()

    def select_files(self):
        files = filedialog.askopenfilenames(title="Select Images")
        if not files:
            return
        self.input_mode = "files"
        self.input_root = None
        self.images = [f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        self._refresh_listbox()

    def select_output(self):
        folder = filedialog.askdirectory(title="Select Output Folder")
        if folder:
            self.output_var.set(folder)

    def _scan_images(self, folder):
        out = []
        for root, _, files in os.walk(folder):
            for f in files:
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                    out.append(os.path.join(root, f))
        return sorted(out)

    def _refresh_listbox(self):
        if not self.images:
            self.current_image_path = None
            self.image_label_var.set("No images loaded")
            return
        self.current_index = 0
        self.current_image_path = self.images[self.current_index]
        self._update_image_label()
        self.update_preview()

    def _update_image_label(self):
        if not self.images or self.current_image_path is None:
            self.image_label_var.set("No images loaded")
            return
        name = os.path.basename(self.current_image_path)
        self.image_label_var.set(f"{self.current_index + 1}/{len(self.images)} - {name}")

    def next_image(self):
        if not self.images:
            return
        self.current_index = (self.current_index + 1) % len(self.images)
        self.current_image_path = self.images[self.current_index]
        self._update_image_label()
        self.update_preview()

    def prev_image(self):
        if not self.images:
            return
        self.current_index = (self.current_index - 1) % len(self.images)
        self.current_image_path = self.images[self.current_index]
        self._update_image_label()
        self.update_preview()

    def update_preview(self):
        if not self.current_image_path:
            return
        try:
            raw = Image.open(self.current_image_path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self.raw_image_size = raw.size
        settings = self._collect_settings()
        preview_img = apply_color(raw, settings, randomize=False)
        self._show_image(preview_img)
        self._redraw_crops()

    def _show_image(self, img: Image.Image):
        canvas_w = max(self.canvas.winfo_width(), 1)
        canvas_h = max(self.canvas.winfo_height(), 1)
        iw, ih = img.size
        scale = min(canvas_w / iw, canvas_h / ih)
        new_w = max(1, int(iw * scale))
        new_h = max(1, int(ih * scale))
        resized = img.resize((new_w, new_h), Image.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2
        self.canvas.create_image(x, y, anchor="nw", image=self.preview_photo)
        self.preview_scale = scale
        self.preview_offset = (x, y)
        self.preview_image_size = (iw, ih)

    def on_canvas_down(self, event):
        self.drawing = True
        self.drag_start = (event.x, event.y)
        self.drag_rect_id = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#00ff99", width=2)

    def on_canvas_drag(self, event):
        if not self.drawing or not self.drag_rect_id:
            return
        x0, y0 = self.drag_start
        self.canvas.coords(self.drag_rect_id, x0, y0, event.x, event.y)

    def on_canvas_up(self, event):
        if not self.drawing or not self.drag_rect_id:
            return
        self.drawing = False
        x0, y0 = self.drag_start
        x1, y1 = event.x, event.y
        self.canvas.delete(self.drag_rect_id)
        self.drag_rect_id = None

        rect = self._canvas_to_raw_rect(x0, y0, x1, y1)
        if rect:
            self.crops.append(rect)
        self._redraw_crops()

    def _canvas_to_raw_rect(self, x0, y0, x1, y1):
        if not self.raw_image_size:
            return None
        iw, ih = self.raw_image_size
        ox, oy = self.preview_offset
        scale = self.preview_scale
        ix0 = int((x0 - ox) / scale)
        iy0 = int((y0 - oy) / scale)
        ix1 = int((x1 - ox) / scale)
        iy1 = int((y1 - oy) / scale)

        ix0 = max(0, min(iw - 1, ix0))
        iy0 = max(0, min(ih - 1, iy0))
        ix1 = max(0, min(iw - 1, ix1))
        iy1 = max(0, min(ih - 1, iy1))

        if abs(ix1 - ix0) < 5 or abs(iy1 - iy0) < 5:
            return None
        return CropRect(ix0, iy0, ix1, iy1)

    def _redraw_crops(self):
        for item in self.canvas.find_all():
            tags = self.canvas.gettags(item)
            if "crop" in tags:
                self.canvas.delete(item)
        if not self.raw_image_size:
            return

        ox, oy = self.preview_offset
        scale = self.preview_scale
        for rect in self.crops:
            x0, y0, x1, y1 = rect.as_tuple()
            cx0 = int(x0 * scale) + ox
            cy0 = int(y0 * scale) + oy
            cx1 = int(x1 * scale) + ox
            cy1 = int(y1 * scale) + oy
            self.canvas.create_rectangle(cx0, cy0, cx1, cy1, outline="#00ff99", width=2, tags=("crop",))

    def clear_crops(self):
        self.crops = []
        self._redraw_crops()

    def move_stage_up(self):
        idx = self.stage_listbox.curselection()
        if not idx:
            return
        i = idx[0]
        if i == 0:
            return
        self.stage_order[i - 1], self.stage_order[i] = self.stage_order[i], self.stage_order[i - 1]
        label = self.stage_listbox.get(i)
        self.stage_listbox.delete(i)
        self.stage_listbox.insert(i - 1, label)
        self.stage_listbox.selection_set(i - 1)
        self.schedule_preview_update()

    def move_stage_down(self):
        idx = self.stage_listbox.curselection()
        if not idx:
            return
        i = idx[0]
        if i == self.stage_listbox.size() - 1:
            return
        self.stage_order[i + 1], self.stage_order[i] = self.stage_order[i], self.stage_order[i + 1]
        label = self.stage_listbox.get(i)
        self.stage_listbox.delete(i)
        self.stage_listbox.insert(i + 1, label)
        self.stage_listbox.selection_set(i + 1)
        self.schedule_preview_update()

    def _collect_settings(self):
        return {
            "brightness": float(self.brightness.get()),
            "contrast": float(self.contrast.get()),
            "saturation": float(self.saturation.get()),
            "hue": float(self.hue.get()),
            "gamma": float(self.gamma.get()),
            "autocontrast": bool(self.autocontrast_var.get()),
            "equalize": bool(self.equalize_var.get()),
            "invert": bool(self.invert_var.get()),
            "grayscale": bool(self.grayscale_var.get()),
            "grayscale_prob": float(self.grayscale_prob.get()),
            "resize_w": int(self.resize_w.get()) if self.resize_w.get().strip() else None,
            "resize_h": int(self.resize_h.get()) if self.resize_h.get().strip() else None,
            "keep_aspect": bool(self.keep_aspect_var.get()),
            "rotation": float(self.rotation.get()),
            "shift_h": float(self.shift_h.get()),
            "shift_v": float(self.shift_v.get()),
            "flip_h": bool(self.flip_h.get()),
            "flip_v": bool(self.flip_v.get()),
            "noise": float(self.noise.get()),
            "blur": float(self.blur.get()),
            "sharpen": float(self.sharpen.get()),
            "perspective": float(self.perspective.get()),
            "cutout": bool(self.cutout_var.get()),
            "cutout_size": float(self.cutout_size.get()),
            "cutout_count": int(self.cutout_count.get()),
            "crop_jitter_pct": float(self.crop_jitter_pct.get()),
            "crop_variants": int(self.crop_variants.get()),
        }

    def start_processing(self):
        if not self.images:
            messagebox.showwarning("No Images", "Load some images first.")
            return
        out_dir = self.output_var.get().strip()
        if not out_dir:
            messagebox.showwarning("Output", "Select an output folder.")
            return

        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        settings = self._collect_settings()
        randomize = bool(self.randomize_var.get())
        copies = max(1, int(self.copies_var.get()))
        crops = list(self.crops)
        keep_full = False
        order, warned = ensure_safe_order(self.stage_order, settings)
        if warned and not self.warned_crop_order:
            messagebox.showwarning("Pipeline", "Crop moved before Augment because rotation/flip is enabled.")
            self.warned_crop_order = True

        self.progress["value"] = 0
        self.progress["maximum"] = len(self.images) * max(1, copies)

        self.worker_thread = threading.Thread(
            target=process_batch,
            args=(
                self.images,
                out_dir,
                settings,
                randomize,
                copies,
                crops,
                keep_full,
                order,
                self._resolve_label_for_path,
                self.progress_queue,
            ),
            daemon=True,
        )
        self.worker_thread.start()
        self.after(100, self._poll_progress)

    def _resolve_label_for_path(self, path: str):
        if self.label_from_parent_var.get() and self.input_mode == "folder" and self.input_root:
            parent = os.path.basename(os.path.dirname(path))
            return parent if parent else self.default_label_var.get().strip()
        return self.default_label_var.get().strip() or "unlabeled"

    def _poll_progress(self):
        try:
            while True:
                msg = self.progress_queue.get_nowait()
                if msg == "DONE":
                    messagebox.showinfo("Done", "Processing completed.")
                    return
                self.progress["value"] = msg
        except queue.Empty:
            pass

        if self.worker_thread and self.worker_thread.is_alive():
            self.after(100, self._poll_progress)

def ensure_safe_order(order, settings):
    if "crop" in order and "augment" in order:
        if order.index("crop") > order.index("augment") and (
            settings["rotation"] > 0 or settings["flip_h"] or settings["flip_v"]
            or settings.get("shift_h", 0) > 0 or settings.get("shift_v", 0) > 0
        ):
            new_order = [s for s in order if s != "crop"]
            idx = new_order.index("augment")
            new_order.insert(idx, "crop")
            return new_order, True
    return order, False


def apply_pipeline_with_order(img: Image.Image, settings: dict, order: list, randomize: bool, crops: list, keep_full: bool):
    items = [("full", img)]
    raw_size = img.size
    for stage in order:
        if stage == "crop":
            items = apply_crop_stage(items, crops, keep_full, raw_size, settings, randomize)
        elif stage == "resize":
            items = [(tag, resize_image(im, settings["resize_w"], settings["resize_h"], settings["keep_aspect"])) for tag, im in items]
        elif stage == "color":
            items = [(tag, apply_color(im, settings, randomize)) for tag, im in items]
        elif stage == "augment":
            items = [(tag, apply_augmentations(im, settings, randomize, skip_shift=(tag != "full" and "_crop" in tag))) for tag, im in items]
    return items


def _scaled_rect(rect, scale, iw, ih, dx=0, dy=0):
    x0, y0, x1, y1 = rect
    cx = (x0 + x1) / 2.0 + dx
    cy = (y0 + y1) / 2.0 + dy
    w = max(2.0, (x1 - x0) * scale)
    h = max(2.0, (y1 - y0) * scale)
    nx0 = int(max(0, min(iw - 1, cx - w / 2.0)))
    ny0 = int(max(0, min(ih - 1, cy - h / 2.0)))
    nx1 = int(max(0, min(iw - 1, cx + w / 2.0)))
    ny1 = int(max(0, min(ih - 1, cy + h / 2.0)))
    if abs(nx1 - nx0) < 2 or abs(ny1 - ny0) < 2:
        return None
    return (nx0, ny0, nx1, ny1)


def apply_crop_stage(items, crops, keep_full, raw_size, settings, randomize):
    if not crops:
        return items
    out = []
    jitter = max(0.0, settings.get("crop_jitter_pct", 0.0)) / 100.0
    variants = max(0, int(settings.get("crop_variants", 0)))
    shift_h_pct = settings.get("shift_h", 0.0)
    shift_v_pct = settings.get("shift_v", 0.0)
    for tag, im in items:
        iw, ih = im.size
        sx = iw / raw_size[0]
        sy = ih / raw_size[1]
        base_tag = tag if tag else "full"
        if keep_full:
            out.append((base_tag, im))
        for i, rect in enumerate(crops):
            x0, y0, x1, y1 = rect.as_tuple()
            rx0 = int(x0 * sx)
            ry0 = int(y0 * sy)
            rx1 = int(x1 * sx)
            ry1 = int(y1 * sy)
            rx0 = max(0, min(iw - 1, rx0))
            ry0 = max(0, min(ih - 1, ry0))
            rx1 = max(0, min(iw - 1, rx1))
            ry1 = max(0, min(ih - 1, ry1))
            base_rect = (rx0, ry0, rx1, ry1)
            if abs(rx1 - rx0) < 2 or abs(ry1 - ry0) < 2:
                continue

            # Base crop with optional shift
            dx, dy = 0, 0
            if shift_h_pct > 0 or shift_v_pct > 0:
                max_dx = (shift_h_pct / 100.0) * iw
                max_dy = (shift_v_pct / 100.0) * ih
                if randomize:
                    dx = random.uniform(-max_dx, max_dx)
                    dy = random.uniform(-max_dy, max_dy)
                else:
                    dx, dy = max_dx, max_dy

            shifted_base = _scaled_rect(base_rect, 1.0, iw, ih, dx, dy)
            if shifted_base:
                out.append((f"{base_tag}_crop{i+1}", im.crop(shifted_base)))
            else:
                out.append((f"{base_tag}_crop{i+1}", im.crop(base_rect)))

            if variants <= 0 or jitter == 0.0:
                continue

            # Random variants: smaller (inside) and larger (outside), with random shift
            ranges = [
                (max(0.1, 1.0 - jitter), 1.0),  # inside
                (1.0, 1.0 + jitter),            # outside
            ]
            for vi, (lo, hi) in enumerate(ranges[:variants]):
                scale = random.uniform(lo, hi)
                vdx, vdy = 0, 0
                if shift_h_pct > 0 or shift_v_pct > 0:
                    max_dx = (shift_h_pct / 100.0) * iw
                    max_dy = (shift_v_pct / 100.0) * ih
                    if randomize:
                        vdx = random.uniform(-max_dx, max_dx)
                        vdy = random.uniform(-max_dy, max_dy)
                    else:
                        vdx, vdy = max_dx, max_dy
                scaled = _scaled_rect(base_rect, scale, iw, ih, vdx, vdy)
                if not scaled:
                    continue
                out.append((f"{base_tag}_crop{i+1}_v{vi+1}", im.crop(scaled)))
    return out if out else items


def apply_color(img: Image.Image, settings: dict, randomize: bool):
    if settings["autocontrast"]:
        img = ImageOps.autocontrast(img)
    if settings["equalize"]:
        img = ImageOps.equalize(img)
    if settings["invert"]:
        img = ImageOps.invert(img)

    if settings["brightness"] != 1.0:
        img = ImageEnhance.Brightness(img).enhance(settings["brightness"])
    if settings["contrast"] != 1.0:
        img = ImageEnhance.Contrast(img).enhance(settings["contrast"])
    if settings["saturation"] != 1.0:
        img = ImageEnhance.Color(img).enhance(settings["saturation"])

    if settings["hue"] != 0.0:
        img = shift_hue(img, settings["hue"])

    if settings["gamma"] != 1.0:
        img = gamma_adjust(img, settings["gamma"])

    if settings["grayscale"]:
        p = max(0.0, min(1.0, settings["grayscale_prob"]))
        if (not randomize) or random.random() <= p:
            img = ImageOps.grayscale(img).convert("RGB")

    return img


def apply_augmentations(img: Image.Image, settings: dict, randomize: bool, skip_shift: bool = False):
    angle = settings["rotation"]
    if angle:
        if randomize:
            angle = random.uniform(-angle, angle)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True)

    if settings["flip_h"]:
        if (not randomize) or random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if settings["flip_v"]:
        if (not randomize) or random.random() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

    if settings["blur"] > 0:
        radius = settings["blur"]
        if randomize:
            radius = random.uniform(0, radius)
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    if settings["sharpen"] > 0:
        factor = settings["sharpen"]
        if randomize:
            factor = random.uniform(1.0, 1.0 + factor)
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(factor)

    if settings["noise"] > 0:
        noise_level = settings["noise"]
        if randomize:
            noise_level = random.uniform(0, noise_level)
        img = add_noise(img, noise_level)

    if settings["perspective"] > 0 and HAS_CV2:
        strength = settings["perspective"]
        if randomize:
            strength = random.uniform(0, strength)
        img = apply_perspective(img, strength)

    if not skip_shift:
        shift_h = settings.get("shift_h", 0)
        shift_v = settings.get("shift_v", 0)
        if shift_h > 0 or shift_v > 0:
            img = apply_shift(img, shift_h, shift_v, randomize)

    if settings["cutout"]:
        img = apply_cutout(img, settings["cutout_size"], settings["cutout_count"], randomize)

    return img


def apply_shift(img: Image.Image, shift_h: float, shift_v: float, randomize: bool):
    w, h = img.size
    dx = (shift_h / 100.0) * w
    dy = (shift_v / 100.0) * h
    if randomize:
        dx = random.uniform(-dx, dx)
        dy = random.uniform(-dy, dy)
    return img.transform(img.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BICUBIC)


def add_noise(img: Image.Image, amount: float):
    arr = np.array(img).astype(np.float32) / 255.0
    noise = np.random.normal(0, amount, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))


def apply_cutout(img: Image.Image, size_pct: float, count: int, randomize: bool):
    w, h = img.size
    arr = np.array(img)
    for _ in range(max(1, count)):
        if randomize:
            size = random.uniform(5, max(5, size_pct))
        else:
            size = size_pct
        cw = int(w * size / 100.0)
        ch = int(h * size / 100.0)
        x0 = random.randint(0, max(0, w - cw))
        y0 = random.randint(0, max(0, h - ch))
        arr[y0:y0 + ch, x0:x0 + cw] = 0
    return Image.fromarray(arr)


def shift_hue(img: Image.Image, amount: float):
    arr = np.array(img.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV) if HAS_CV2 else rgb_to_hsv(arr)
    if HAS_CV2:
        hsv = hsv.astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + amount * 180) % 180
        hsv = hsv.astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return Image.fromarray(out)
    else:
        hsv[:, :, 0] = (hsv[:, :, 0] + amount) % 1.0
        out = hsv_to_rgb(hsv)
        return Image.fromarray((out * 255).astype(np.uint8))


def gamma_adjust(img: Image.Image, gamma: float):
    inv = 1.0 / gamma
    table = [int(((i / 255.0) ** inv) * 255) for i in range(256)]
    return img.point(table)


def resize_image(img: Image.Image, w, h, keep_aspect: bool):
    if w is None and h is None:
        return img
    iw, ih = img.size
    if keep_aspect:
        if w and h:
            scale = min(w / iw, h / ih)
        elif w:
            scale = w / iw
        else:
            scale = h / ih
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        return img.resize((nw, nh), Image.LANCZOS)
    else:
        w = w or iw
        h = h or ih
        return img.resize((w, h), Image.LANCZOS)


def apply_perspective(img: Image.Image, strength: float):
    arr = np.array(img)
    h, w = arr.shape[:2]
    dx = w * strength
    dy = h * strength
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [random.uniform(0, dx), random.uniform(0, dy)],
        [w - random.uniform(0, dx), random.uniform(0, dy)],
        [w - random.uniform(0, dx), h - random.uniform(0, dy)],
        [random.uniform(0, dx), h - random.uniform(0, dy)],
    ])
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return Image.fromarray(warped)


def process_batch(images, out_dir, settings, randomize, copies, crops, keep_full, order, label_resolver, progress_queue):
    done = 0
    for path in images:
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            done += copies
            progress_queue.put(done)
            continue

        base = os.path.splitext(os.path.basename(path))[0]
        ext = os.path.splitext(path)[1].lower()
        label = label_resolver(path)
        label_dir = os.path.join(out_dir, label) if label else out_dir
        os.makedirs(label_dir, exist_ok=True)

        for c in range(max(1, copies)):
            items = apply_pipeline_with_order(img, settings, order, randomize, crops, keep_full)
            for tag, out_img in items:
                name = f"{base}_{tag}"
                if copies > 1:
                    name = f"{name}_v{c+1}"
                out_path = os.path.join(label_dir, f"{name}{ext}")
                out_img.save(out_path)
            done += 1
            progress_queue.put(done)

    progress_queue.put("DONE")


# Fallback HSV helpers (no OpenCV)
def rgb_to_hsv(arr):
    arr = arr.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = np.max(arr, axis=-1)
    minc = np.min(arr, axis=-1)
    v = maxc
    delt = maxc - minc
    s = np.where(maxc == 0, 0, delt / maxc)

    h = np.zeros_like(maxc)
    mask = delt != 0
    rc = (maxc - r) / delt
    gc = (maxc - g) / delt
    bc = (maxc - b) / delt

    h = np.where(mask & (r == maxc), (bc - gc), h)
    h = np.where(mask & (g == maxc), 2.0 + (rc - bc), h)
    h = np.where(mask & (b == maxc), 4.0 + (gc - rc), h)
    h = (h / 6.0) % 1.0

    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6.0).astype(np.int32)
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    i = i % 6
    r = np.where(i == 0, v, np.where(i == 1, q, np.where(i == 2, p, np.where(i == 3, p, np.where(i == 4, t, v)))))
    g = np.where(i == 0, t, np.where(i == 1, v, np.where(i == 2, v, np.where(i == 3, q, np.where(i == 4, p, p)))))
    b = np.where(i == 0, p, np.where(i == 1, p, np.where(i == 2, t, np.where(i == 3, v, np.where(i == 4, v, q)))))

    return np.stack([r, g, b], axis=-1)


if __name__ == "__main__":
    app = App()
    app.mainloop()
