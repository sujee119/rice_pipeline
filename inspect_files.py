#!/usr/bin/env python3
"""
inspect_files.py - describe every file in this folder and all subfolders, for checking inputs.

For each file: size, real type (from its first bytes, not its name), and a look inside:
  text tables  -> first lines, separator, number of columns, number of lines
  FASTA        -> first header, number of sequences
  .gz / .bz2   -> the same, after unpacking in memory
  .zip / .tar  -> list of members and the first lines of the first one
  .xlsx        -> sheet names and first rows
  .npy / .npz  -> array shapes
  model files, images, pickles -> size only (pickles are never opened)
Folders with many files are summarised. Nothing is changed, moved or deleted.

Run it from the project folder:   python inspect_files.py
It prints the report and also saves it as file_report.txt next to this script's working folder.
"""
import bz2
import gzip
import importlib.util
import io
import json
import lzma
import os
import platform
import re
import sys
import tarfile
import time
import zipfile
from collections import Counter

HEAD_LINES = 6            # lines shown per text file
MAX_CHARS = 220           # characters shown per line
MAX_DETAILED = 40         # files shown in full per folder; in bigger folders the rest are summarised
COUNT_TEXT_LIMIT = 3e9    # count lines of plain text files up to this size (bytes)
COUNT_PACKED_LIMIT = 80e6 # count lines inside .gz/.bz2 files up to this size (bytes)
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".cache", "node_modules"}
SIZE_ONLY = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".h5", ".pkl", ".pickle", ".joblib",
             ".png", ".jpg", ".jpeg", ".gif", ".tif", ".tiff", ".pdf", ".mp4", ".bam", ".bai", ".sra", ".so",
             ".exe", ".dll", ".parquet", ".feather", ".sqlite", ".sqlite3", ".db", ".msgpack", ".model")
OUT = []


def emit(text=""):
    print(text)
    OUT.append(text)


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def magic_type(path):
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    if head.startswith(b"BZh"):
        return "bzip2"
    if head.startswith(b"\xfd7zXZ"):
        return "xz"
    if head.startswith(b"\x93NUMPY"):
        return "npy"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"\x89PNG"):
        return "png"
    if head.startswith(b"\xff\xd8"):
        return "jpeg"
    if head.startswith(b"\x80") and path.endswith((".pkl", ".pickle", ".joblib", ".pt", ".pth")):
        return "pickle"
    if head.startswith(b"SQLite format"):
        return "sqlite"
    try:
        if tarfile.is_tarfile(path):
            return "tar"
    except Exception:
        pass
    return "other"


def looks_text(sample: bytes) -> bool:
    if not sample:
        return True
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError as exc:   # a multi-byte character cut at the end of the sample is fine
        if exc.start >= len(sample) - 4:
            return True
    try:
        text = sample.decode("latin-1")
    except Exception:
        return False
    printable = sum(ch.isprintable() or ch in "\t\r\n" for ch in text)
    return printable / len(text) > 0.95


def short(line):
    line = line.rstrip("\r\n")
    return line if len(line) <= MAX_CHARS else line[:MAX_CHARS] + f" ...[{len(line)} chars]"


def describe_text(read_head, count_lines, name, indent="    "):
    """read_head() -> first bytes; count_lines() -> (lines, fasta records), None (too big) or False
    (not counted: inside an archive)."""
    raw = read_head()
    if not looks_text(raw[:65536]):
        emit(f"{indent}binary content (not text); first bytes: {raw[:16]!r}")
        return
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
        emit(f"{indent}(not UTF-8: read as Latin-1)")
    lines = text.split("\n")
    if len(raw) >= 262144 and len(lines) > 1:
        lines = lines[:-1]                      # last line may be cut
    lines = [ln for ln in lines]
    nonblank = [ln for ln in lines if ln.strip()]
    first = nonblank[0] if nonblank else ""
    second = nonblank[1].strip() if len(nonblank) > 1 else ""
    is_fasta = first.startswith(">") and bool(re.fullmatch(r"[A-Za-z*.\-]+", second))
    shown = [ln for ln in lines if ln.strip()][:HEAD_LINES if not is_fasta else 2]
    for ln in shown:
        emit(f"{indent}| {short(ln)}")
    data_lines = [ln for ln in lines[:200] if ln.strip() and not ln.startswith(("#", ">"))]
    is_json = name.endswith((".json", ".jsonl")) or first.lstrip().startswith(("{", "["))
    if not is_fasta and data_lines and not is_json:
        seps = {"tab": "\t", "comma": ",", "space": " ", "semicolon": ";", "pipe": "|"}
        best, cols = None, 1
        for label, sep in seps.items():
            counts = Counter(len(ln.split(sep)) for ln in data_lines[:50])
            n, freq = counts.most_common(1)[0]
            if n > 1 and freq >= 0.6 * min(50, len(data_lines)) and (best is None or n > cols):
                best, cols = label, n
        if best:
            header = data_lines[0].split(seps[best])
            emit(f"{indent}table: {best}-separated, {cols} columns; first row: "
                 + short(" | ".join(h.strip() for h in header[:12])) + (" ..." if len(header) > 12 else ""))
    if is_json:
        if name.endswith(".json") and len(raw) < 262144:
            try:
                obj = json.loads(text)
                keys = list(obj)[:25] if isinstance(obj, dict) else f"list of {len(obj)}"
                emit(f"{indent}JSON top level: {keys}")
            except Exception:
                pass
        if name.endswith(".jsonl"):
            try:
                rec = json.loads(first)
                emit(f"{indent}JSONL first record keys: {list(rec)[:20] if isinstance(rec, dict) else type(rec).__name__}")
            except Exception:
                pass
    counted = count_lines()
    if counted:
        n_lines, n_fasta, n_motif = counted
        if is_fasta:
            emit(f"{indent}FASTA: {n_fasta:,} sequences, {n_lines:,} lines")
        else:
            emit(f"{indent}{n_lines:,} line{'s' if n_lines != 1 else ''}"
                 + (f"; {n_fasta:,} records starting with '>'" if first.startswith(">") else "")
                 + (f"; {n_motif:,} MOTIF entries" if n_motif else ""))
    elif counted is None:
        emit(f"{indent}(lines not counted: large file)")


def count_stream(fh):
    """Lines, lines starting with '>' and lines starting with 'MOTIF' (records split across
    1 MB blocks are counted by carrying the end of the previous block)."""
    n_lines, n_fasta, n_motif, tail = 0, 0, 0, b"\n"
    while True:
        block = fh.read(1 << 20)
        if not block:
            break
        joined = tail + block
        n_lines += block.count(b"\n")
        n_fasta += joined.count(b"\n>")
        n_motif += joined.count(b"\nMOTIF")
        tail = joined[-6:]
    if tail[-1:] not in (b"\n", b""):
        n_lines += 1
    return n_lines, n_fasta, n_motif


def describe_file(path, rel):
    size = os.path.getsize(path)
    name = os.path.basename(path).lower()
    kind = magic_type(path)
    if kind == "other":
        with open(path, "rb") as fh:
            kind = "text" if looks_text(fh.read(65536)) else "binary"
    emit(f"  {rel}   [{human(size)}, {kind}]")
    if size == 0:
        emit("    (empty file)")
        return
    if name.endswith(SIZE_ONLY) or kind in ("pdf", "png", "jpeg", "pickle", "sqlite"):
        emit("    (contents not shown: model weights, image, pickle or database)")
        return
    if kind == "npy":
        try:
            import numpy as np
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            emit(f"    NumPy array: shape {arr.shape}, dtype {arr.dtype}")
        except Exception as exc:
            emit(f"    NumPy array (could not read: {exc})")
        return
    if kind == "zip":
        with zipfile.ZipFile(path) as zf:
            names = [i for i in zf.infolist() if not i.is_dir()]
            members = [i.filename for i in names]
            if name.endswith((".xlsx", ".xlsm")):
                describe_xlsx(path)
                return
            if name.endswith(".npz"):
                try:
                    import numpy as np
                    with np.load(path, allow_pickle=False) as z:
                        for key in list(z.files)[:20]:
                            try:
                                emit(f"    array {key}: shape {z[key].shape}, dtype {z[key].dtype}")
                            except ValueError:
                                emit(f"    array {key}: Python objects (needs pickle; not opened)")
                except Exception as exc:
                    emit(f"    npz (could not read: {exc})")
                return
            exts = Counter(os.path.splitext(m)[1].lower() or "(none)" for m in members)
            emit(f"    zip with {len(members):,} files ({', '.join(f'{e} x{n}' for e, n in exts.most_common(6))})")
            for m in members[:5]:
                emit(f"      - {m}")
            first = next((i for i in names if i.file_size > 0), None)
            if first is not None:
                emit(f"    first lines of {first.filename}:")
                with zf.open(first) as fh:
                    describe_text(lambda: fh.read(262144), lambda: False, first.filename.lower(), indent="      ")
        return
    if kind == "tar" or (kind == "gzip" and name.endswith((".tar.gz", ".tgz"))):
        try:
            with tarfile.open(path, "r:*") as tf:
                members = []
                for i, m in enumerate(tf):
                    members.append(m)
                    if i >= 20000:
                        break
                files = [m for m in members if m.isfile()]
                exts = Counter(os.path.splitext(m.name)[1].lower() or "(none)" for m in files)
                emit(f"    tar archive with {len(files):,} files"
                     + (" (stopped counting at 20,000)" if len(members) > 20000 else "")
                     + f" ({', '.join(f'{e} x{n}' for e, n in exts.most_common(6))})")
                for m in files[:5]:
                    emit(f"      - {m.name}")
                if files:
                    fh = tf.extractfile(files[0])
                    if fh is not None:
                        emit(f"    first lines of {files[0].name}:")
                        describe_text(lambda: fh.read(262144), lambda: False, files[0].name.lower(), indent="      ")
            return
        except Exception as exc:
            emit(f"    looks like a tar archive but could not be listed: {exc}")
            if kind != "gzip":
                return
    if kind in ("gzip", "bzip2", "xz"):
        opener = {"gzip": gzip.open, "bzip2": bz2.open, "xz": lzma.open}[kind]

        def head():
            with opener(path, "rb") as fh:
                return fh.read(262144)

        def count():
            if size > COUNT_PACKED_LIMIT:
                return None
            with opener(path, "rb") as fh:
                return count_stream(fh)
        try:
            describe_text(head, count, name[:-3] if name.endswith(".gz") else name)
        except Exception as exc:
            emit(f"    could not unpack: {exc}")
        return

    def head():
        with open(path, "rb") as fh:
            return fh.read(262144)

    def count():
        if size > COUNT_TEXT_LIMIT:
            return None
        with open(path, "rb") as fh:
            return count_stream(fh)
    describe_text(head, count, name)


def describe_xlsx(path):
    try:
        import openpyxl
    except ImportError:
        emit("    Excel file (openpyxl not installed, so not opened)")
        return
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for ws in wb.worksheets[:4]:
            emit(f"    sheet '{ws.title}' ({ws.max_row} rows x {ws.max_column} columns):")
            for r, row in enumerate(ws.iter_rows(values_only=True)):
                if r >= HEAD_LINES:
                    break
                emit("      | " + short(" | ".join("" if v is None else str(v) for v in row[:15])))
        wb.close()
    except Exception as exc:
        emit(f"    Excel file (could not read: {exc})")


def environment():
    emit(f"python {sys.version.split()[0]} on {platform.platform()}")
    for module, label in (("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"), ("openpyxl", "openpyxl"),
                          ("requests", "requests"), ("torch", "torch"), ("transformers", "transformers"),
                          ("flash_attn", "flash-attn")):
        try:
            if importlib.util.find_spec(module) is None:
                emit(f"  {label:14s} not installed")
                continue
            mod = __import__(module)
            extra = ""
            if module == "torch":
                try:
                    if mod.cuda.is_available():
                        extra = (f" (CUDA {mod.version.cuda}, GPU {mod.cuda.get_device_name(0)}, "
                                 f"{mod.cuda.get_device_properties(0).total_memory / 1024 ** 3:.0f} GB, "
                                 f"bf16 {'yes' if mod.cuda.is_bf16_supported() else 'no'})")
                    else:
                        extra = " (no CUDA GPU visible)"
                except Exception as exc:
                    extra = f" (GPU check failed: {exc})"
            emit(f"  {label:14s} {getattr(mod, '__version__', '?')}{extra}")
        except Exception as exc:
            emit(f"  {label:14s} installed but failed to import: {str(exc).splitlines()[0][:120]}")
    try:
        st = os.statvfs(".")
        emit(f"  free disk space here: {human(st.f_bavail * st.f_frsize)}")
    except Exception:
        pass


def main():
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
    started = time.time()
    emit(f"FILE REPORT for {root}  ({time.strftime('%Y-%m-%d %H:%M')})")
    environment()
    zone = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        rel_folder = os.path.relpath(folder, root)
        zone += sum(f.endswith(":Zone.Identifier") for f in files)
        files = sorted(f for f in files if not f.endswith(":Zone.Identifier")
                       and f not in ("file_report.txt", "inspect_files.py"))
        total = sum(os.path.getsize(os.path.join(folder, f)) for f in files if os.path.isfile(os.path.join(folder, f)))
        emit("")
        emit(f"=== folder {rel_folder if rel_folder != '.' else '(project folder)'}: {len(files)} files, {human(total)}"
             + (f"; subfolders: {', '.join(dirs)}" if dirs else ""))
        bulky = [f for f in files if f.lower().endswith(SIZE_ONLY)]
        if len(bulky) > 3:
            sizes = {f: os.path.getsize(os.path.join(folder, f)) for f in bulky if os.path.isfile(os.path.join(folder, f))}
            exts = Counter(os.path.splitext(f)[1].lower() for f in bulky)
            biggest = sorted(sizes, key=lambda f: -sizes[f])[:6]
            emit(f"  {len(bulky)} weight/image/binary files ({human(sum(sizes.values()))}): "
                 + ", ".join(f"{e} x{n}" for e, n in exts.most_common(6))
                 + "; biggest: " + ", ".join(f"{f} ({human(sizes[f])})" for f in biggest))
            files = [f for f in files if f not in set(bulky)]
        for i, f in enumerate(files):
            path = os.path.join(folder, f)
            rel = os.path.relpath(path, root)
            if i >= MAX_DETAILED and len(files) > MAX_DETAILED + 2:
                rest = files[i:]
                exts = Counter(os.path.splitext(x)[1].lower() or "(none)" for x in rest)
                size = sum(os.path.getsize(os.path.join(folder, x)) for x in rest if os.path.isfile(os.path.join(folder, x)))
                emit(f"  ... and {len(rest)} more files ({human(size)}): "
                     + ", ".join(f"{e} x{n}" for e, n in exts.most_common(8))
                     + f"; e.g. {', '.join(rest[:4])}")
                break
            try:
                if os.path.islink(path):
                    emit(f"  {rel} -> link to {os.readlink(path)}")
                    if not os.path.exists(path):
                        emit("    (broken link)")
                        continue
                describe_file(path, rel)
            except PermissionError:
                emit(f"  {rel}   (no permission to read)")
            except Exception as exc:
                emit(f"  {rel}   (could not inspect: {type(exc).__name__}: {exc})")
    emit("")
    if zone:
        emit(f"note: {zone} ':Zone.Identifier' files skipped (Windows download markers, not data)")
    emit(f"done in {time.time() - started:.0f} s")
    with open("file_report.txt", "w", encoding="utf-8") as out:
        out.write("\n".join(OUT) + "\n")
    print("\nsaved as file_report.txt")


if __name__ == "__main__":
    main()
