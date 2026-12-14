"""Aplikasi Restorasi Buku Kuno berbasis GAN - offline, input PDF / JPG / PNG / BMP / TIFF / WEBP."""
import os
from pathlib import Path
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"      # tidak mengirim data ke internet
import re
import tempfile, time, zipfile
import gradio as gr
import numpy as np
from PIL import Image, ImageFilter
from skimage.filters import threshold_sauvola
from quality import assess_quality, quality_dashboard
from restore import get_device, load_model, restore_image

DEV = get_device()
MODELS = {"GAN (detail lebih tajam)": load_model("G_gan.pth", DEV),
          "L1 (paling aman untuk teks)": load_model("G_psnr.pth", DEV)}
MODELS = {k: v for k, v in MODELS.items() if v is not None}
assert MODELS, "Model belum ada di checkpoints/. Jalankan train.py dulu."
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
AUTO = "Auto (resolusi asli scan)"


def page_dpi(page, dpi):
    """Auto: pakai resolusi asli gambar scan di dalam PDF (maks 600 DPI)."""
    if dpi != AUTO:
        return int(dpi)
    best = 0
    for info in page.get_image_info():
        bw = info["bbox"][2] - info["bbox"][0]
        if bw > 0:
            best = max(best, info["width"] / bw * 72)
    return int(min(max(best, 150), 600)) if best else 200


def selected_page_indices(selection, page_count, filename):
    if not selection.strip():
        return range(page_count)

    pages = set()
    for part in selection.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", part.strip())
        if not match:
            raise gr.Error("Gunakan nomor halaman dan rentang, misalnya 1, 3-5, 8.")
        start, end = int(match[1]), int(match[2] or match[1])
        if not 1 <= start <= end <= page_count:
            raise gr.Error(f"Pilihan halaman {part.strip()} tidak valid untuk {filename} ({page_count} halaman).")
        pages.update(range(start - 1, end))
    return sorted(pages)


def load_pages(path, dpi, page_selection=""):
    """PDF -> list halaman (PIL); gambar -> list berisi 1 gambar."""
    name = os.path.basename(path)
    if path.lower().endswith(".pdf"):
        try:
            import pymupdf
        except ModuleNotFoundError as exc:
            raise gr.Error("Untuk membuka PDF, pasang PyMuPDF dengan `python -m pip install pymupdf`.") from exc
        pages = []
        with pymupdf.open(path) as doc:
            for i in selected_page_indices(page_selection, doc.page_count, name):
                page = doc[i]
                pix = page.get_pixmap(dpi=page_dpi(page, dpi))
                pages.append((f"{name} - hal {i+1}", Image.frombytes("RGB", (pix.width, pix.height), pix.samples)))
        return pages
    if path.lower().endswith(IMG_EXT):
        return [(name, Image.open(path).convert("RGB"))]
    raise gr.Error(f"Format tidak didukung: {name}")


SCALES = {"1x (ukuran asli)": 1, "2x (HD)": 2, "3x (Ultra HD, lebih lambat)": 3}
OUTMODES = ["Warna (teks + gambar)", "Hitam-putih tajam (khusus teks)"]


def to_bw(img):
    """Binarisasi adaptif Sauvola: teks hitam pekat di atas kertas putih."""
    g = np.asarray(img.convert("L"), np.float32)
    t = threshold_sauvola(g, window_size=31, k=0.15, r=128)
    return Image.fromarray(((g > t) * 255).astype(np.uint8)).convert("RGB")


def process(files, model_name, dpi, scale_name, outmode, page_selection="", progress=gr.Progress()):
    if not files:
        raise gr.Error("Upload file PDF atau gambar dulu.")
    G = MODELS[model_name]
    pages = []
    for f in files:
        pages += load_pages(f if isinstance(f, str) else f.name, dpi, page_selection)
    if not pages:
        raise gr.Error("Tidak ada halaman yang dapat diproses.")
    out_dir = tempfile.mkdtemp(prefix="restorasi_")
    comparison_dir = Path(out_dir) / "asli"
    comparison_dir.mkdir()
    gallery, restored, comparisons, t0 = [], [], [], time.time()
    for i, (label, img) in enumerate(pages):
        progress((i, len(pages)), desc=f"Merestorasi {label}")
        s = SCALES[scale_name]
        src = img.resize((img.width * s, img.height * s), Image.LANCZOS) if s > 1 else img
        out = restore_image(G, src, DEV)
        if s > 1:
            out = out.filter(ImageFilter.UnsharpMask(radius=1.5, percent=60, threshold=2))
        if outmode == OUTMODES[1]:
            out = to_bw(out)
        restored.append(out)
        result_path = Path(out_dir) / f"{i+1:03d}_restorasi.png"
        original_path = comparison_dir / f"{i+1:03d}.png"
        out.save(result_path)
        img.save(original_path)
        comparisons.append((str(original_path), str(result_path)))
        gallery += [(img, f"{label} (asli)"), (out, f"{label} (restorasi)")]
    dt = time.time() - t0

    pdf_path = os.path.join(out_dir, "hasil_restorasi.pdf")
    restored[0].save(pdf_path, save_all=True, append_images=restored[1:], resolution=(150.0 if dpi == AUTO else float(dpi)) * SCALES[scale_name])
    zip_path = os.path.join(out_dir, "hasil_restorasi_png.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        for fn in sorted(os.listdir(out_dir)):
            if fn.endswith(".png"):
                z.write(os.path.join(out_dir, fn), fn)
    dev_name = __import__("torch").cuda.get_device_name(0) if DEV.type == "cuda" else "CPU"
    info = (f"**{len(pages)} halaman/gambar** diproses dalam **{dt:.1f} detik** "
            f"({dt/len(pages):.2f} s/halaman) di **{dev_name}** | Model: {model_name} | "
            f"Output: {restored[0].width}x{restored[0].height} px ({scale_name}, {outmode})")
    progress(0.95, desc="Menilai kualitas sebelum dan sesudah restorasi")
    pairs = [
        (label, str(Path(original).relative_to(out_dir)), str(Path(result).relative_to(out_dir)))
        for (label, _), (original, result) in zip(pages, comparisons)
    ]
    with tempfile.TemporaryDirectory(prefix="restorasi_quality_") as directory:
        quality_rows, quality_status = assess_quality(Path(out_dir), pairs, Path(directory))
    return gallery, [pdf_path, zip_path], info, quality_rows, quality_status, comparisons


def compare_page(index, comparisons):
    if index is None or not comparisons:
        return None
    original, restored = comparisons[int(index)]
    with Image.open(original) as source, Image.open(restored) as result:
        before = source.resize(result.size, Image.LANCZOS) if source.size != result.size else source.copy()
        return before, result.copy()


with gr.Blocks(title="Restorasi Buku") as demo:
    gr.HTML(
        """<header class="studio-header">
            <span class="studio-mark" aria-hidden="true">R</span>
            <span class="studio-name">Restorasi Buku</span>
            <span class="studio-local">Pemrosesan lokal</span>
        </header>"""
    )
    gr.Markdown(
        "# Pulihkan halaman buku lama\n"
        "Perjelas teks dan ilustrasi dari hasil pindai, lalu unduh halaman yang sudah dipulihkan.",
        elem_id="studio-intro",
    )

    with gr.Row(elem_id="studio-workspace", equal_height=False):
        with gr.Column(scale=1, min_width=290, elem_classes="studio-panel"):
            gr.Markdown("## Sumber", elem_classes="studio-heading")
            files = gr.File(
                label="Unggah PDF atau gambar", file_count="multiple",
                file_types=[".pdf", *IMG_EXT], elem_id="source-upload",
            )
            gr.Markdown("PDF, PNG, JPG, BMP, TIFF, atau WebP", elem_classes="studio-caption")
            gr.Markdown("## Pengaturan", elem_classes=["studio-heading", "studio-divider"])
            model_name = gr.Dropdown(
                list(MODELS), value=list(MODELS)[0], label="Model restorasi",
            )
            outmode = gr.Dropdown(OUTMODES, value=OUTMODES[0], label="Mode keluaran")

            page_selection = gr.Textbox(
                label="Halaman PDF", placeholder="Contoh 1, 3-5, 8",
                info="Kosong = semua halaman. Pilihan berlaku untuk setiap PDF yang diunggah.",
            )
            with gr.Accordion("Resolusi dan opsi PDF", open=False):
                scale_name = gr.Radio(
                    list(SCALES), value="2x (HD)", label="Skala keluaran",
                    info="1× mempertahankan ukuran piksel. 2× atau 3× memperbesar lebar dan tinggi sebelum restorasi.",
                )
                dpi = gr.Dropdown(
                    [AUTO, 100, 150, 200, 300], value=AUTO, label="Resolusi render PDF (DPI)",
                    info="Hanya untuk PDF. DPI lebih tinggi menghasilkan lebih banyak piksel dan proses lebih berat. "
                         "Auto memperkirakan DPI dari gambar pindai di PDF, atau memakai 200 DPI jika tidak ditemukan.",
                )

            btn = gr.Button("Restorasi dan nilai kualitas", variant="primary", elem_id="restore-action")

        with gr.Column(scale=3, min_width=320, elem_classes="studio-panel"):
            with gr.Tabs():
                with gr.Tab("Perbandingan"):
                    gr.Markdown(
                        "## Pratinjau restorasi\n"
                        "Geser pembatas. Sisi kiri menampilkan gambar sebelum restorasi, "
                        "sisi kanan menampilkan hasilnya.",
                        elem_classes="studio-preview-heading",
                    )
                    comparison_pages = gr.State([])
                    comparison_page = gr.Dropdown(
                        label="Halaman untuk dibandingkan", choices=[], interactive=True,
                    )
                    comparison = gr.ImageSlider(
                        label="Sebelum dan sesudah", type="pil", format="png",
                        interactive=False, height=420, buttons=["fullscreen"],
                        elem_id="restoration-comparison",
                    )
                with gr.Tab("Halaman diproses"):
                    gallery = gr.Gallery(
                        label="Halaman asli dan hasil restorasi", columns=[2, 2, 4, 4, 4, 4],
                        height=420, object_fit="contain",
                    )

                with gr.Tab("Penilaian kualitas"):
                    quality_results = gr.HTML(quality_dashboard([]))
                    quality_status = gr.Markdown()
                    gr.Markdown(
                        "### Apa itu PIQE dan DeQA-Doc?\n\n"
                        "- **PIQE** mengukur gangguan visual pada gambar, seperti noise dan artefak kompresi, "
                        "tanpa perlu gambar acuan. Skala **0–100**, semakin rendah semakin baik. "
                        "[Dokumentasi PIQE](https://www.mathworks.com/help/images/ref/piqe.html)\n"
                        "- **DeQA-Doc Overall** memakai AI untuk memperkirakan kualitas visual keseluruhan "
                        "gambar dokumen. Skala **1–5**, semakin tinggi semakin baik. "
                        "[Makalah DeQA-Doc](https://openaccess.thecvf.com/content/ICCV2025W/VQualA/papers/"
                        "Gao_DeQA-Doc_Adapting_DeQA-Score_to_Document_Image_Quality_Assessment_ICCVW_2025_paper.pdf)",
                        elem_classes="quality-guide",
                    )

            with gr.Column(elem_id="studio-export", visible=False) as export_panel:
                gr.Markdown("## Unduh hasil", elem_classes="studio-heading")
                info = gr.Markdown()
                with gr.Row():
                    download_pdf = gr.DownloadButton("Unduh PDF", variant="primary", min_width=140)
                    download_zip = gr.DownloadButton("Unduh ZIP berisi PNG", min_width=140)

    def run_restoration(files, model_name, dpi, scale_name, outmode, page_selection="", progress=gr.Progress()):
        gallery, downloads, info, rows, status, comparisons = process(
            files, model_name, dpi, scale_name, outmode, page_selection, progress,
        )
        choices = [(row[0], i) for i, row in enumerate(rows)]
        return (
            compare_page(0, comparisons), gr.update(choices=choices, value=0), comparisons,
            gallery, *downloads, info, quality_dashboard(rows), status, gr.update(visible=True),
        )

    btn.click(
        run_restoration,
        [files, model_name, dpi, scale_name, outmode, page_selection],
        [comparison, comparison_page, comparison_pages, gallery, download_pdf, download_zip,
         info, quality_results, quality_status, export_panel],
    )
    comparison_page.input(compare_page, [comparison_page, comparison_pages], comparison)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1", server_port=7862,
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.Color(
                "#eaf6fa", "#d5edf5", "#addbe9", "#7bc5da", "#4aaac5",
                "#2188a5", "#006b85", "#004B5F", "#003d4e", "#002b38", "#001e27",
            ),
            neutral_hue="slate",
            font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"],
        ).set(
            button_primary_background_fill="#004B5F",
            button_primary_background_fill_hover="#003747",
            button_primary_text_color="#ffffff",
            button_primary_background_fill_dark="#004B5F",
            button_primary_background_fill_hover_dark="#003747",
            button_primary_text_color_dark="#ffffff",
        ),
        css_paths=Path(__file__).with_name("studio.css"),
        footer_links=[],
    )
