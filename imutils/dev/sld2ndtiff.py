"""
Convert a 3i SlideBook (.sld) file into NDTIFF datasets for the wbfm pipeline.

Reading:  bioio + bioio-bioformats (Bio-Formats "SlidebookReader"), lazily, one volume at a time,
          so a 75 GB file never has to fit in memory.
Writing:  imutils.MicroscopeDataWriter (ndstorage NDTiffDataset), same as ometiff2ndtiff.py.

One NDTIFF folder is written per scene (SlideBook "capture") and per channel:
    <output>/<capture>/<capture>_Ch0/<capture>_Ch0_NDTiffStack.tif ...
    <output>/<capture>/<capture>_Ch1/...
(a file with a single capture writes <output>/<name>_Ch0 etc.).

Install (Python >= 3.11; Java + Bio-Formats are downloaded automatically on first run):
    pip install bioio bioio-bioformats ndstorage loguru tqdm
    pip install -e C:\\GithubRepositories\\imutils

PyCharm: edit the settings block below, then right-click the file > Run 'sld2ndtiff'
(or > Run File in Python Console). If you pass command-line arguments, they win over the block.

Command-line examples:
    # look at what is inside, convert nothing
    python sld2ndtiff.py --input file.sld --info
    # quick test: first 20 time points of the first capture
    python sld2ndtiff.py --input file.sld --output D:\\ndtiff_test --scene 0 --t_range 0 20
    # full conversion
    python sld2ndtiff.py --input file.sld --output D:\\whole_brain\\dauer_run1
"""
import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

from tqdm import tqdm

# ======================= EDIT HERE (used when run without command-line arguments) =======================
INPUT_PATH = r"C:\data\romi\duaer_NP_141220265_zim2475_agar5per_2mMtet.sld"
OUTPUT_FOLDER = r"C:\data\RechaviLab\Projects\Dauer\ndtiff"   # parent folder for the NDTIFF folders (None = next to the .sld)
DATASET_NAME = None        # None = file name
INFO_ONLY = False          # True: only print what is inside the file. Set False to convert.
SCENES = None             # capture indices to convert, None = all (INFO_ONLY lists them with their index)
MIN_T_POINTS = 50          # with SCENES = None, skip captures shorter than this (test/focus runs)
CHANNELS = None            # channel indices, e.g. [0, 1]; None = all
READER = "fiji"            # "fiji" = 3i's reader via your Fiji install (recommended), "bioformats" = built-in reader
FIJI_DIR = r"C:\Program Files\Fiji"  # your Fiji folder (needs the "SlideBook" update site)
JAVA_MAX_HEAP = "16g"         # Java memory limit for Bio-Formats (keep below your PC's RAM)
MEMO_DIR = r"C:\data\bfmemo"  # Bio-Formats cache folder (.bfmemo); None = next to the .sld
WRITE_CONFIG = True        # write config.yaml into each recording folder; "only" = just the yaml, no conversion
CONFIG_OVERRIDES = {}      # e.g. {"strain": "ZIM2165", "ventral": "left", "agar": 5}; anything not here uses defaults/metadata
CHECK_LAST_VOLUMES = True  # drop trailing volumes where the scan stopped mid-stack (same count in Ch0 and Ch1)
T_RANGE = None            # (start, end) time points, end exclusive; None = all. Start small to test!
# ==========================================================================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sld2ndtiff")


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


def open_sld(path, memo_dir=None):
    """Open a SlideBook file lazily with Bio-Formats through bioio (cached after the first open).
    Other formats (e.g. OME-TIFF) are opened with whatever bioio reader is installed."""
    if Path(path).suffix.lower() == ".sld" and READER == "fiji":
        from sld_fiji_reader import FijiSlideBookReader
        return FijiSlideBookReader(path, fiji_dir=FIJI_DIR, java_max_heap=JAVA_MAX_HEAP)
    if Path(path).suffix.lower() == ".sld":
        return open_sld_memoized(path, memo_dir if memo_dir is not None else MEMO_DIR)
    from bioio import BioImage
    return BioImage(str(path))


def _get_volume(img, t, c):
    """(Z, Y, X) numpy volume from either reader."""
    if hasattr(img, "get_volume"):          # FijiSlideBookReader
        return img.get_volume(t=t, c=c)
    return img.get_image_dask_data("ZYX", T=t, C=c).compute()   # bioio


def _volume_is_complete(img, t, channels) -> bool:
    """
    A volume is complete when every z plane of every channel holds real data.
    A recording stopped in the middle of a z scan leaves the missing planes empty
    (all zeros / constant) or unreadable.
    """
    for c in channels:
        try:
            vol = _get_volume(img, t, c)
        except Exception as e:
            logger.warning(f"t={t} c={c} could not be read ({type(e).__name__}): treating as incomplete")
            return False
        flat = vol.reshape(vol.shape[0], -1)
        if (flat.max(axis=1) == flat.min(axis=1)).any():   # a blank plane somewhere in the stack
            return False
    return True


def last_complete_volume_end(img, t_end, channels, max_check=5) -> int:
    """
    Walk back from the end and return the (exclusive) end index of complete volumes,
    so every channel gets the same number of full volumes. Checks at most `max_check`
    volumes from the end (a cut-off scan only affects the last one or two).
    """
    end = t_end
    while end > 0 and t_end - end < max_check and not _volume_is_complete(img, end - 1, channels):
        end -= 1
    return end


def _safe(name: str) -> str:
    # "dauer_worm1  - 3" -> "dauer_worm1_3"
    return re.sub(r"[^A-Za-z0-9.]+", "_", str(name)).strip("_")


def describe(img) -> list:
    """Log and return a short description of every scene in the file."""
    info = []
    for i, scene in enumerate(img.scenes):
        img.set_scene(i)  # by index: capture names can repeat
        d = img.dims
        entry = dict(index=i, scene=scene, T=d.T, C=d.C, Z=d.Z, Y=d.Y, X=d.X,
                     dtype=str(img.dtype), channels=list(img.channel_names),
                     pixel_size_um=tuple(img.physical_pixel_sizes))
        logger.info(f"scene {i}: {entry}")
        info.append(entry)
    return info


def _summary_metadata(img, scene, channel_idx, src_path) -> dict:
    ps = img.physical_pixel_sizes
    names = list(img.channel_names)
    d = img.dims
    return {
        "SourceFile": str(src_path),
        "SourceFormat": "3i SlideBook (.sld) via Bio-Formats",
        "SourceScene": str(scene),
        "ChannelName": str(names[channel_idx]) if channel_idx < len(names) else str(channel_idx),
        "PixelSizeZ_um": ps.Z, "PixelSizeY_um": ps.Y, "PixelSizeX_um": ps.X,
        "SizeT": d.T, "SizeZ": d.Z, "SizeY": d.Y, "SizeX": d.X,
        # Micro-Manager style keys, so MM/pycromanager-aware tools pick up the z step and pixel size
        "z-step_um": ps.Z, "PixelSize_um": ps.X, "Slices": d.Z, "Frames": d.T, "Channels": 1,
        # keys Micro-Manager's NDTiff viewer insists on (e.g. "Couldnt find pixel overlap in image tags")
        **_mm_image_tags(img),
        "ChNames": [str(names[channel_idx]) if channel_idx < len(names) else str(channel_idx)],
        "Positions": 1,
        # Micro-Manager drops axes whose index is 0 and re-adds only the axes named in "AxisOrder".
        # Without it a lookup of {time, z} never matches the stored {position, time, z, channel}
        # and the viewer fails with "Index: 0, Size: 0". List every axis the writer stores.
        "AxisOrder": ["channel", "z", "time", "position"],
    }


def _mm_image_tags(img) -> dict:
    d = img.dims
    bits = img.dtype.itemsize * 8
    # NDTiffStorage (Micro-Manager's Java reader) treats a dataset WITHOUT "TiledImageStorage"
    # as a tiled/stitched one (backwards compatibility) and then looks for row/column tiles.
    return {"TiledImageStorage": False, "GridPixelOverlapX": 0, "GridPixelOverlapY": 0, "Width": d.X, "Height": d.Y,
            "PixelType": f"GRAY{bits}", "BitDepth": bits}


def _rename_ndstorage_folder(written_path: Path) -> Path:
    """ndstorage writes '<name>_1'; rename to '<name>' like ometiff2ndtiff.py does."""
    written_path = Path(written_path)
    if written_path.name.endswith("_1"):
        target = written_path.with_name(written_path.name[:-2])
        if not target.exists():
            os.rename(written_path, target)
            return target
        logger.warning(f"{target} already exists, keeping {written_path}")
    return written_path


def _close_writer(writer) -> Path:
    """
    Close a MicroscopeDataWriter and return its folder.
    ndstorage >= 0.1.17 fails to read image metadata back from a dataset that is still open for
    writing (UnicodeDecodeError inside MicroscopeDataWriter._write_metadata_file). The images are
    already safe at that point, so close the store and write <name>_Metadata.json from a read-only
    reopen instead.
    """
    path, name = Path(writer.dataset_path), writer.dataset_name
    try:
        writer.close()
        return path
    except Exception as e:
        logger.warning(f"MicroscopeDataWriter.close failed ({type(e).__name__}); writing metadata via a read-only reopen")
    store = writer._data_store
    if store is not None:
        store.close()
        writer._data_store = None
    from ndstorage import Dataset
    ds = Dataset(str(path))
    metadata = dict(writer.summary_metadata)
    metadata["image_key"] = "Str(position, time, channel, z)"
    for co in ds.get_image_coordinates_list():
        co = {k: co.get(k, 0) for k in ("position", "time", "channel", "z")}
        key = f"{co['position']},{co['time']},{co['channel']},{co['z']}"
        metadata[key] = ds.read_metadata(**co)
    ds.close()
    with open(path / f"{name}_Metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    return path


def _scene_names(img, s, scene_ids, base, output_folder):
    """(dataset base name, folder) for capture s: <output>/<capture>/<capture>_Ch0, ..."""
    if len(img.scenes) == 1:
        return base, output_folder
    scene = img.scenes[s]
    scene_base = _safe(scene) or f"capture_{s}"
    if [_safe(img.scenes[x]) for x in scene_ids].count(_safe(scene)) > 1:
        scene_base = f"{scene_base}_{s}"  # two converted captures share a name
    scene_folder = Path(output_folder) / scene_base
    scene_folder.mkdir(parents=True, exist_ok=True)
    return scene_base, scene_folder


def convert_sld_to_ndtiff(input_path, output_folder=None, dataset_name=None, scenes=None,
                          channels=None, t_range=None, write_config=True, config_overrides=None) -> list:
    """
    Convert a SlideBook .sld file to NDTIFF folders (one per scene x channel).

    @param input_path: path to the .sld file
    @param output_folder: parent folder for the NDTIFF folders (default: next to the .sld file)
    @param dataset_name: base name (default: the file name without extension)
    @param scenes: list of scene indices to convert (default: all)
    @param channels: list of channel indices to convert (default: all)
    @param t_range: (start, end) time points to convert, end exclusive (default: all)
    @param write_config: True: also write <capture folder>/config.yaml filled from the metadata;
                         "only": write just the config.yaml files, convert nothing
    @param config_overrides: values to put in config.yaml instead of defaults, e.g. {"strain": "ZIM2051"}
    @return: list of written NDTIFF folder paths
    """
    from imutils import MicroscopeDataWriter

    input_path = Path(input_path)
    output_folder = Path(output_folder) if output_folder else input_path.parent
    output_folder.mkdir(parents=True, exist_ok=True)
    base = dataset_name or _safe(input_path.stem)

    img = open_sld(input_path)
    describe(img)
    if scenes is not None:
        scene_ids = scenes
    else:
        scene_ids = []
        for i in range(len(img.scenes)):
            img.set_scene(i)
            if img.dims.T >= MIN_T_POINTS:
                scene_ids.append(i)
            else:
                logger.info(f"skipping capture {i} '{img.scenes[i]}': only {img.dims.T} time points")
    written = []

    for s in scene_ids:
        scene = img.scenes[s]
        img.set_scene(s)  # by index: capture names can repeat
        d = img.dims
        t0, t1 = (0, d.T) if t_range is None else (max(0, t_range[0]), min(d.T, t_range[1]))
        all_ch = list(range(d.C))
        n_complete = last_complete_volume_end(img, d.T, all_ch) if CHECK_LAST_VOLUMES else d.T
        if n_complete < d.T:
            logger.warning(f"capture {s} '{scene}': last {d.T - n_complete} volume(s) incomplete "
                           f"(scan stopped mid-stack) -> keeping {n_complete} full volumes in every channel")
        t1 = min(t1, n_complete)
        scene_base, scene_folder = _scene_names(img, s, scene_ids, base, output_folder)
        if write_config == "only":
            from recording_config import write_recording_config
            logger.info(f"config written: {write_recording_config(img, scene_folder, config_overrides, n_volumes=n_complete)}")
            continue
        chans = channels if channels is not None else list(range(d.C))

        for c in chans:
            name = f"{scene_base}_Ch{c}"
            logger.info(f"scene {s} '{scene}', channel {c}: T {t0}-{t1}, Z={d.Z} -> {scene_folder / name}")
            writer = MicroscopeDataWriter(dataset_path=str(scene_folder), dataset_name=name,
                                          add_date_time=False,
                                          summary_metadata=_summary_metadata(img, scene, c, input_path),
                                          verbose="ERROR")
            mm_tags = _mm_image_tags(img)
            # channel axis stays an int index (Micro-Manager casts it to Integer); the channel
            # name goes in the summary "ChNames" list instead.
            for t in tqdm(range(t0, t1), desc=name):
                volume = _get_volume(img, t, c)
                for z in range(volume.shape[0]):
                    writer.put_image(volume[z], time=t - t0, z=z,
                                     image_metadata={"SourceT": t, "SourceZ": z, **mm_tags})
            written.append(_rename_ndstorage_folder(_close_writer(writer)))
            logger.info(f"done: {written[-1]}")
        if write_config:
            from recording_config import write_recording_config
            cfg = write_recording_config(img, scene_folder, config_overrides, n_volumes=n_complete)
            logger.info(f"config written: {cfg}")
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description="Convert a 3i SlideBook .sld file to NDTIFF folders")
    p.add_argument("--input", required=True, help="path to the .sld file")
    p.add_argument("--output", default=None, help="parent output folder (default: next to the .sld)")
    p.add_argument("--name", default=None, help="base dataset name (default: file name)")
    p.add_argument("--scene", type=int, nargs="+", default=None, help="scene indices to convert (default: all)")
    p.add_argument("--channel", type=int, nargs="+", default=None, help="channel indices (default: all)")
    p.add_argument("--t_range", type=int, nargs=2, default=None, metavar=("START", "END"),
                   help="time points to convert, END exclusive (default: all)")
    p.add_argument("--info", action="store_true", help="only print what is in the file")
    a = p.parse_args(argv)

    if a.info:
        describe(open_sld(a.input))
        return
    convert_sld_to_ndtiff(a.input, a.output, a.name, a.scene, a.channel,
                          tuple(a.t_range) if a.t_range else None)


def run_from_settings():
    """Run with the settings block at the top of this file (PyCharm Run button / Python Console)."""
    if INFO_ONLY:
        return describe(open_sld(INPUT_PATH))
    return convert_sld_to_ndtiff(INPUT_PATH, OUTPUT_FOLDER, DATASET_NAME, SCENES, CHANNELS, T_RANGE,
                                 WRITE_CONFIG, CONFIG_OVERRIDES)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        result = run_from_settings()
