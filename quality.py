"""Penilaian kualitas sebelum dan sesudah restorasi dengan aset lokal."""
from html import escape
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess

ROOT = Path(__file__).resolve().parent / "models"
LEVELS = ("excellent", "good", "fair", "poor", "bad")


def piqe_scores(directory, names, work_dir):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import pyiqa

    metric = pyiqa.create_metric("piqe", device="cpu")
    scores = {}
    for name in names:
        value = float(metric(str(directory / name)).item())
        if not math.isfinite(value):
            raise ValueError("PIQE menghasilkan skor di luar rentang numerik.")
        scores[name] = value
    return scores


def deqa_scores(directory, names, work_dir):
    source = Path(os.environ.get("DEQA_SOURCE", ROOT / "DeQA-Doc" / "DeQA-Score")).resolve()
    model = Path(os.environ.get("DEQA_MODEL", ROOT / "deqa_0618_overall_norm_pair_1024")).resolve()
    python = Path(os.environ.get("DEQA_PYTHON", ROOT / "deqa-env" / "bin" / "python")).absolute()
    script = source / "src/evaluate/iqa_eval.py"
    index = model / "pytorch_model.bin.index.json"
    if not all(p.is_file() for p in (script, python, index, model / "config.json")):
        raise FileNotFoundError("Runtime atau checkpoint DeQA-Doc lokal belum lengkap.")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if any(not (model / shard).is_file() for shard in shards):
        raise FileNotFoundError("Unduhan shard checkpoint DeQA-Doc belum lengkap.")

    metadata = work_dir / "pages.json"
    metadata.write_text(json.dumps([{"image": name} for name in names]))
    output = work_dir / "scores"
    args = [
        str(python), str(script), "--model-path", str(model),
        "--preprocessor-path", str(source / "preprocessor"),
        "--root-dir", str(directory), "--meta-paths", str(metadata),
        "--save-dir", str(output), "--level-names", *LEVELS,
        "--device", os.environ.get("DEQA_DEVICE", "cuda:0"),
        "--batch-size", "1", "--load-4bit",
    ]
    subprocess.run(
        args, cwd=source,
        env={**os.environ, "PYTHONPATH": str(source), "HF_HUB_OFFLINE": "1",
             "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
        check=True,
    )
    scores = {}
    for line in (output / metadata.name).read_text().splitlines():
        record = json.loads(line)
        logits = [float(record["logits"][level]) for level in LEVELS]
        if not all(math.isfinite(value) for value in logits):
            raise ValueError("DeQA-Doc menghasilkan logit di luar rentang numerik.")
        peak = max(logits)
        weights = [math.exp(logit - peak) for logit in logits]
        scores[record["image"]] = sum(w * rank for w, rank in zip(weights, range(5, 0, -1))) / sum(weights)
    if set(scores) != set(names):
        raise ValueError("DeQA-Doc belum memberi skor untuk semua halaman.")
    return scores


def assess_quality(directory, pairs, work_dir):
    names = [name for _, before, after in pairs for name in (before, after)]
    statuses, methods = [], []
    for label, scorer in (("IQA-PyTorch (PIQE)", piqe_scores), ("DeQA-Doc (Overall)", deqa_scores)):
        try:
            scores = scorer(directory, names, work_dir)
        except Exception as exc:
            print(f"{label}: {exc}", flush=True)
            if isinstance(exc, (FileNotFoundError, ImportError)):
                reason = str(exc)
            else:
                reason = "Inferensi gagal. Lihat log server."
            statuses.append(f"- **{label} · Belum tersedia.** {reason}")
            scores = {}
        else:
            statuses.append(f"- **{label} · Selesai.** {len(pairs)} halaman dinilai.")
        methods.append(scores)

    rows = []
    for label, before, after in pairs:
        row = [label]
        for scores in methods:
            if not scores:
                row.extend((None, None, None))
                continue
            a, b = scores[before], scores[after]
            row.extend(round(value, 3) for value in (a, b, b - a))
        rows.append(row)
    return rows, "\n".join(statuses)


def format_score(value, signed=False):
    if value is None:
        return "—"
    return format(value, "+.3f" if signed and value else ".3f").replace(".", ",")


def change_badge(delta, lower_better):
    if delta is None:
        return '<span class="quality-unavailable" aria-label="Skor belum tersedia">—</span>'
    direction = score_direction(delta, lower_better)
    outcome = score_status(direction)
    label = {-1: "Menurun", 0: "Tetap", 1: "Membaik"}[direction]
    return f'<span class="quality-change {outcome}">{format_score(delta, signed=True)} <small>{label}</small></span>'


def score_direction(delta, lower_better):
    if delta is None:
        return None
    if delta == 0:
        return 0
    return 1 if (delta < 0) == lower_better else -1


def score_status(direction):
    return {-1: "worse", 1: "better"}.get(direction, "steady")


def page_interpretation(delta, lower_better):
    direction = score_direction(delta, lower_better)
    if direction is None:
        return "Skor sebelum atau sesudah belum tersedia."
    if direction == 0:
        return "Tidak ada perubahan pada skor yang ditampilkan."
    if lower_better:
        return (
            "Skor turun. PIQE memperkirakan lebih sedikit gangguan visual."
            if direction == 1 else
            "Skor naik. PIQE memperkirakan lebih banyak gangguan visual."
        )
    return (
        "Skor naik. Model menilai tampilan dokumen secara keseluruhan lebih baik."
        if direction == 1 else
        "Skor turun. Model menilai tampilan dokumen secara keseluruhan lebih buruk."
    )


def quality_dashboard(rows):
    if not rows:
        return '<div class="quality-empty"><h2>Penilaian kualitas</h2><p>Jalankan restorasi untuk melihat ringkasan dan skor per halaman.</p></div>'

    metrics = (
        ("IQA-PyTorch · PIQE", "0–100 · Lebih rendah lebih baik", 1, True),
        ("DeQA-Doc · Overall", "1–5 · Lebih tinggi lebih baik", 4, False),
    )
    jointly_improved = sum(row[3] is not None and row[3] < 0 and row[6] is not None and row[6] > 0 for row in rows)
    jointly_scored = sum(row[3] is not None and row[6] is not None for row in rows)
    agreement = (
        f"{jointly_improved} dari {jointly_scored} membaik menurut kedua metrik."
        if jointly_scored else "Belum ada halaman dengan kedua skor."
    )
    cards = [
        '<article class="quality-card"><h3>Halaman diproses</h3>'
        f'<strong>{len(rows)}</strong><p>Jumlah halaman PDF dan gambar</p><p>{agreement}</p></article>'
    ]
    for title, scale, start, lower_better in metrics:
        scored = [row[start:start + 3] for row in rows if row[start] is not None]
        if scored:
            before, after, delta = (mean(values) for values in zip(*scored))
            direction = score_direction(round(delta, 3), lower_better)
            interpretation = {
                1: "Kualitas rata-rata membaik menurut metrik ini.",
                0: "Skor rata-rata tetap.",
                -1: "Kualitas rata-rata menurun menurut metrik ini.",
            }[direction]
            score = (
                f'<strong>{format_score(after)}</strong>'
                f'<p>Rata-rata sebelum {format_score(before)} · {len(scored)}/{len(rows)} dinilai</p>'
                f'{change_badge(round(delta, 3), lower_better)}'
                f'<p class="quality-verdict {score_status(direction)}">{interpretation}</p>'
            )
        else:
            score = '<p class="quality-unavailable">Skor belum tersedia</p>'
        cards.append(f'<article class="quality-card"><h3>{title}</h3><p>{scale}</p>{score}</article>')

    body = []
    for label, *scores in rows:
        cells = []
        for i, (_, _, _, lower_better) in enumerate(metrics):
            before, after, delta = scores[i * 3:i * 3 + 3]
            outcome = score_status(score_direction(delta, lower_better))
            cells.extend((
                f'<td class="quality-group-start">{format_score(before)}</td>',
                f'<td class="quality-after">{format_score(after)}</td>',
                f'<td>{change_badge(delta, lower_better)}</td>',
                f'<td class="quality-interpretation"><span class="quality-verdict {outcome}">'
                f'{page_interpretation(delta, lower_better)}</span></td>',
            ))
        body.append(f'<tr><th scope="row">{escape(label)}</th>{"".join(cells)}</tr>')

    return f"""
        <section class="quality-dashboard">
            <h2>Ringkasan penilaian</h2>
            <div class="quality-cards">{"".join(cards)}</div>
            <h2>Skor per halaman</h2>
            <p class="quality-note">Perubahan dihitung dari skor sesudah dikurangi skor sebelum. Skor ini merangkum kualitas visual. Gunakan slider Perbandingan untuk memeriksa detail seperti gangguan pada huruf atau ilustrasi.</p>
            <div class="quality-scroll" tabindex="0" role="region" aria-label="Tabel skor per halaman">
                <table class="quality-table">
                    <thead>
                        <tr><th rowspan="2" scope="col">File / halaman</th>
                            <th colspan="4" class="quality-group-start" scope="colgroup">IQA-PyTorch · PIQE</th>
                            <th colspan="4" class="quality-group-start" scope="colgroup">DeQA-Doc · Overall</th></tr>
                        <tr><th scope="col" class="quality-group-start">Sebelum</th><th scope="col">Sesudah</th><th scope="col">Perubahan</th><th scope="col" class="quality-interpretation">Interpretasi</th>
                            <th scope="col" class="quality-group-start">Sebelum</th><th scope="col">Sesudah</th><th scope="col">Perubahan</th><th scope="col" class="quality-interpretation">Interpretasi</th></tr>
                    </thead>
                    <tbody>{"".join(body)}</tbody>
                </table>
            </div>
        </section>
    """
