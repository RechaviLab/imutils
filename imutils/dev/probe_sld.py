"""
Quick, read-only look inside a 3i SlideBook (.sld) file.

PyCharm: set SLD_PATH below, then right-click the file > Run 'probe_sld'
(or > Run File in Python Console, which keeps `img` around so you can keep exploring).
Command line still works:  python probe_sld.py "C:\\data\\...\\file.sld"

Needs Python >= 3.11 and:  pip install bioio bioio-bioformats
Java and Bio-Formats are fetched automatically the first time (needs internet).
Nothing is written next to the .sld file.
"""

# ======================= EDIT HERE =======================
SLD_PATH = r"C:\data\RechaviLab\Projects\Dauer\_dauers_zim2165_tetramisole2mM_agaro5per_10_12_26.sld"
READ_TEST_VOLUME = True   # also time reading one full Z-stack
JAVA_MAX_HEAP = "16g"         # Java memory limit for Bio-Formats (keep below your PC's RAM)
MEMO_DIR = r"C:\data\bfmemo"  # where the Bio-Formats cache (.bfmemo) is kept; None = next to the .sld
# =========================================================
import sys
import time

import numpy as np


def head_bytes(path, n=64):
    with open(path, "rb") as f:
        b = f.read(n)
    print("first bytes (hex):", b.hex(" "))
    print("first bytes (ascii):", "".join(chr(c) if 32 <= c < 127 else "." for c in b))


def _start_heartbeat(label, every_s=30):
    """Print elapsed time every `every_s` seconds until the returned event is set."""
    import threading
    stop = threading.Event()
    t_start = time.time()

    def _beat():
        while not stop.wait(every_s):
            print(f"  ... still {label}: {(time.time() - t_start) / 60:.1f} min", flush=True)

    threading.Thread(target=_beat, daemon=True).start()
    return stop


def open_sld_memoized(path, memo_dir=None):
    """
    Open a .sld with Bio-Formats. The first open of a file reads the WHOLE file once
    (Bio-Formats' SlidebookReader scans every byte to find where the planes are), so for
    a 75 GB file expect roughly 75 GB / disk speed: a few minutes on a fast SSD, 10-20 min
    on a hard drive, much longer over a network drive. The result is cached in a .bfmemo
    file, so every later open of the same file takes seconds.
    """
    import os
    if memo_dir:
        os.makedirs(memo_dir, exist_ok=True)
        os.environ["BIOFORMATS_MEMO_DIR"] = str(memo_dir)  # must be set before bffile is imported
    import scyjava
    try:
        scyjava.config.add_option(f"-Xmx{JAVA_MAX_HEAP}")  # Java memory limit; only works before Java starts
    except Exception:
        pass
    from bioio import BioImage
    import bioio_bioformats
    size_gb = os.path.getsize(path) / 1e9
    print(f"opening {size_gb:.1f} GB file (first time: Bio-Formats scans the whole file, "
          f"later opens use the .bfmemo cache) ...", flush=True)
    stop = _start_heartbeat("opening")
    t0 = time.time()
    try:
        img = BioImage(str(path), reader=bioio_bioformats.Reader, memoize=1)
    except Exception as e:
        # bioio hides the real Bio-Formats error behind "UnsupportedFileFormatError": print the whole chain
        print("\n===== open failed; underlying errors (most specific last) =====", flush=True)
        err = e
        while err is not None:
            print(f"--- {type(err).__module__}.{type(err).__name__}: {err}", flush=True)
            if hasattr(err, "stacktrace"):  # a Java exception coming through JPype
                print(err.stacktrace()[:4000], flush=True)
            err = err.__cause__ or err.__context__
        raise
    finally:
        stop.set()
    print(f"opened in {(time.time() - t0) / 60:.1f} min", flush=True)
    return img


def main(path, read_test_volume=True, memo_dir=None):
    head_bytes(path)
    img = open_sld_memoized(path, memo_dir)
    print("scenes:", len(img.scenes))
    for scene in img.scenes:
        img.set_scene(scene)
        print("\n=== scene:", scene)
        print("  dims:", img.dims)            # T, C, Z, Y, X sizes
        print("  dtype:", img.dtype)
        print("  channels:", img.channel_names)
        print("  pixel size (Z, Y, X) um:", img.physical_pixel_sizes)

    img.set_scene(img.scenes[0])
    t0 = time.time()
    plane = img.get_image_data("YX", T=0, C=0, Z=0)
    print(f"\none plane read in {time.time() - t0:.2f} s: shape {plane.shape}, "
          f"min {plane.min()}, max {plane.max()}, mean {plane.mean():.1f}")
    if read_test_volume:
        t0 = time.time()
        vol = img.get_image_data("ZYX", T=0, C=0)
        print(f"one volume read in {time.time() - t0:.2f} s: shape {vol.shape}")
    return img


if __name__ == "__main__":
    # a path on the command line wins; otherwise use SLD_PATH from the top of the file
    img = main(sys.argv[1] if len(sys.argv) > 1 else SLD_PATH, READ_TEST_VOLUME, MEMO_DIR)
    # in the Python Console you can now continue, e.g.:
    #   img.dims, img.scenes, img.set_scene(1), img.get_image_data("ZYX", T=5, C=1)
