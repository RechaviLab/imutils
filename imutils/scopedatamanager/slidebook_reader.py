"""
Read 3i SlideBook (.sld) files from Python through a local Fiji install, using 3i's own
SlideBook reader (Fiji update site "SlideBook"). Fiji runs headless inside Python, no window.
Works on Windows and Linux x64 (3i ships the native library for both).

One-time setup:
    Windows: Fiji > Help > Update > Manage update sites > tick "SlideBook" > Apply changes > restart.
    Linux (e.g. the TAU cluster): imaging_tools/python/video_conversions/ndtiff/setup_fiji_linux.sh
    Python: pip install pyimagej scyjava   (optional imutils dependencies, only needed for this reader)

The Fiji folder is taken from (first found): the fiji_dir argument, $FIJI_DIR,
C:\\Program Files\\Fiji on Windows, ~/Fiji on Linux.

Usage:
    from imutils.scopedatamanager.slidebook_reader import FijiSlideBookReader
    r = FijiSlideBookReader("/path/file.sld")          # or fiji_dir="/path/to/Fiji"
    print(r.scenes, r.dims)
    vol = r.get_volume(t=0, c=0)      # numpy array (Z, Y, X)
    r.close()
"""
import os
from collections import namedtuple
from pathlib import Path

import numpy as np

Dims = namedtuple("Dims", "T C Z Y X")
PixelSizes = namedtuple("PixelSizes", "Z Y X")

# Bio-Formats FormatTools pixel types -> numpy
_PIXEL_TYPES = {0: np.int8, 1: np.uint8, 2: np.int16, 3: np.uint16,
                4: np.int32, 5: np.uint32, 6: np.float32, 7: np.float64}

_ij = None  # Fiji can only be started once per Python process


def default_fiji_dir():
    """$FIJI_DIR if set, else C:\\Program Files\\Fiji on Windows and ~/Fiji elsewhere."""
    if os.environ.get("FIJI_DIR"):
        return os.environ["FIJI_DIR"]
    return r"C:\Program Files\Fiji" if os.name == "nt" else str(Path.home() / "Fiji")


def _extract_native_from_jar(fiji_dir):
    """
    3i ships its native library inside SlideBook6Reader.jar (META-INF/lib/<os>/). Normally Java
    unpacks it to a temp folder at run time; on clusters that can fail silently (noexec /tmp, ...).
    Unpack it once into a real folder instead: <Fiji>/lib/<os> if writable, else ~/.cache/slidebook_native.
    Returns the folder, or None.
    """
    import platform
    import zipfile
    sub = {"nt": "windows_64"}.get(os.name) or ("osx_64" if platform.system() == "Darwin" else "linux_64")
    jars = sorted(Path(fiji_dir).glob("jars/**/SlideBook6Reader*.jar"))
    if not jars:
        return None
    candidates = [Path(fiji_dir) / "lib" / sub, Path.home() / ".cache" / "slidebook_native" / sub]
    with zipfile.ZipFile(jars[0]) as z:
        members = [m for m in z.namelist() if m.startswith(f"META-INF/lib/{sub}/") and not m.endswith("/")]
        if not members:
            return None
        for out in candidates:
            try:
                out.mkdir(parents=True, exist_ok=True)
                for m in members:
                    target = out / Path(m).name
                    info = z.getinfo(m)
                    if not target.exists() or target.stat().st_size != info.file_size:
                        target.write_bytes(z.read(m))
                        target.chmod(0o755)
                return out
            except OSError:
                continue
    return None


def slidebook_native_libs(fiji_dir):
    """3i's native SlideBook libraries (SBReadFile*, SlideBook*): unpacked from the jar if needed."""
    import re
    pat = re.compile(r"(sbread|slidebook).*\.(dll|so(\.\d+)*|dylib)$", re.I)
    found = sorted(p for p in Path(fiji_dir).rglob("*") if p.is_file() and pat.search(p.name))
    if os.name != "nt":
        out = _extract_native_from_jar(fiji_dir)
        if out is not None:
            found = sorted(set(found) | {p for p in out.iterdir() if pat.search(p.name)})
    return found


# 3i's Linux libSBReadFile.so (2026 build) references the C++ type info of CTileAnnotation without
# containing it ("undefined symbol: _ZTI15CTileAnnotation"), so it cannot be loaded as shipped.
# The library has no CTileAnnotation objects at all (no vtable), so a stand-in type info is enough.
_CTILE_STUB_CPP = """
struct CTileAnnotation { virtual ~CTileAnnotation(); };
CTileAnnotation::~CTileAnnotation() {}
"""


def _ctile_stub(out_dir):
    """Build (once) and return libctile_stub.so, or None if no C++ compiler is available."""
    import shutil
    import subprocess
    out_dir = Path(out_dir)
    lib = out_dir / "libctile_stub.so"
    if lib.exists():
        return lib
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        print("WARNING: no C++ compiler (g++) found to build the CTileAnnotation stub; "
              "install one, e.g. conda install -c conda-forge gxx", flush=True)
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / "ctile_stub.cpp"
    src.write_text(_CTILE_STUB_CPP)
    try:
        subprocess.run([cxx, "-shared", "-fPIC", "-O2", "-o", str(lib), str(src)], check=True,
                       capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"WARNING: building the CTileAnnotation stub failed: {e.stderr}", flush=True)
        return None
    print(f"built {lib}", flush=True)
    return lib


def _preload_native_libs(libs):
    """
    Linux: make 3i's library loadable by Java. Loads the CTileAnnotation stub globally into this
    process (Java's copy of libSBReadFile.so then finds the missing symbol there), and test-loads
    libSBReadFile.so in a separate process, so a real loader error is printed without leaving a
    second copy of the library in this process (two copies corrupt memory at exit).
    """
    if os.name == "nt" or not libs:
        return
    import ctypes
    import subprocess
    import sys
    stub = None
    for d in [libs[0].parent, Path.home() / ".cache" / "slidebook_native"]:
        try:
            stub = _ctile_stub(d)
        except OSError:   # folder not writable
            continue
        break
    if stub is not None:
        ctypes.CDLL(str(stub), mode=ctypes.RTLD_GLOBAL)
    test = ("import ctypes, sys\n"
            "if sys.argv[1]: ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)\n"
            "ctypes.CDLL(sys.argv[2])\n")
    r = subprocess.run([sys.executable, "-c", test, str(stub or ""), str(libs[0])], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"WARNING: {libs[0].name} does not load: {r.stderr.strip().splitlines()[-1] if r.stderr else r.returncode}",
              flush=True)


def _java_tmpdir():
    """
    3i's reader unpacks its library into java.io.tmpdir and loads it from there. Cluster /tmp is
    often mounted noexec, which makes that load fail silently, so use a folder in the home directory.
    """
    d = Path(os.environ.get("SLD_JAVA_TMPDIR") or Path.home() / ".cache" / "slidebook_native" / "tmp")
    d.mkdir(parents=True, exist_ok=True)
    return d


def start_fiji(fiji_dir=None, java_max_heap="16g"):
    """Start Fiji headless inside this Python process (once)."""
    global _ij
    if _ij is not None:
        return _ij
    import scyjava
    import imagej
    fiji_dir = Path(fiji_dir or default_fiji_dir()).expanduser()
    if fiji_dir.is_file():   # accept the path of the Fiji launcher too (fiji-windows-x64.exe, fiji-linux-x64)
        fiji_dir = fiji_dir.parent
    if not fiji_dir.is_dir():
        raise FileNotFoundError(f"Fiji folder not found: {fiji_dir}. Pass fiji_dir / --fiji_dir or set $FIJI_DIR "
                                f"(on Linux, install it with setup_fiji_linux.sh)")
    # Use the Java that ships with Fiji (new Fiji needs a recent Java; older ones may not load its jars)
    javas = sorted(fiji_dir.glob("java/**/bin/java.exe")) + sorted(fiji_dir.glob("java/**/bin/java"))
    if javas and not os.environ.get("SLD_KEEP_JAVA_HOME"):
        os.environ["JAVA_HOME"] = str(javas[0].parent.parent)
        # by default scyjava downloads its own Java 11, which can't load Fiji's Java-21 plugins
        # ("auto" + the Fiji Java version: uses JAVA_HOME above; "never" trips a pyimagej bug)
        import re
        m = re.search(r"jdk-?(\d+)|jre-?(\d+)", javas[0].parent.parent.name)
        major = next((g for g in (m.groups() if m else ()) if g), "21")
        scyjava.config.set_java_constraints(fetch="auto", version=major)
        print("using Fiji's Java:", os.environ["JAVA_HOME"], flush=True)
    scyjava.config.add_option("-Dscijava.log.level=error")  # hide Fiji's plugin-discovery chatter
    scyjava.config.add_option(f"-Xmx{java_max_heap}")
    if os.name != "nt":
        scyjava.config.add_option(f"-Djava.io.tmpdir={_java_tmpdir()}")
    # 3i's native library (.dll on Windows, .so on Linux) lives in Fiji's lib folder; make sure Java finds it
    ext = "dll" if os.name == "nt" else "so"
    sb_libs = slidebook_native_libs(fiji_dir)
    native_dirs = sorted({str(p.parent) for p in fiji_dir.glob(f"lib/**/*.{ext}")} |
                         {str(p.parent) for p in sb_libs} |
                         {str(p) for p in (fiji_dir / "lib" / ("win64" if os.name == "nt" else "linux64"),
                                           fiji_dir / "lib") if p.exists()})
    print("3i SlideBook native libraries:", [str(p) for p in sb_libs] or "NONE FOUND", flush=True)
    _preload_native_libs(sb_libs)
    print("native library folders:", native_dirs, flush=True)
    print(f"starting Fiji from {fiji_dir} (headless) ...", flush=True)
    _ij = imagej.init(str(fiji_dir), mode="headless")
    print("Fiji version:", _ij.getVersion(), flush=True)
    return _ij


class FijiSlideBookReader:
    """Plane-by-plane reader for .sld files using Bio-Formats + 3i's reader from a local Fiji."""

    def __init__(self, path, fiji_dir=None, java_max_heap="16g", allow_builtin_reader=False):
        """
        @param allow_builtin_reader: False (default): use only 3i's SlideBook6Reader and fail with a clear
            message if it is missing. True: let Bio-Formats pick any reader, which falls back to its own
            SlidebookReader (slow, and fails on large SlideBook 6 files).
        """
        start_fiji(fiji_dir, java_max_heap)
        from scyjava import jimport
        MetadataTools = jimport("loci.formats.MetadataTools")
        FormatTools = jimport("loci.formats.FormatTools")

        self.path = str(path)
        self._meta = MetadataTools.createOMEXMLMetadata()
        if allow_builtin_reader:
            self._r = jimport("loci.formats.ImageReader")()
        else:
            self._r = self._slidebook6_reader()
        self._r.setMetadataStore(self._meta)
        print(f"Bio-Formats {FormatTools.VERSION}; opening {self.path} ...", flush=True)
        import time
        t0 = time.time()
        self._r.setId(self.path)
        used = self._r.getReader() if hasattr(self._r, "getReader") else self._r
        print(f"opened in {time.time() - t0:.1f} s with {used.getClass().getSimpleName()}; "
              f"{self._r.getSeriesCount()} captures", flush=True)
        self._scene = 0

    def _slidebook6_reader(self):
        """3i's SlideBook6Reader, or a RuntimeError that says what is missing."""
        from scyjava import jimport
        try:
            reader = jimport("loci.formats.in.SlideBook6Reader")()
        except Exception as e:
            raise RuntimeError(
                "3i's SlideBook6Reader is not in this Fiji: the 'SlideBook' update site is not installed "
                "(on Linux run setup_fiji_linux.sh; on Windows Help > Update > Manage update sites). "
                f"({type(e).__name__}: {e})") from None
        # isThisType makes the reader load 3i's native library (once); it may still answer False for
        # reasons other than the library, so it is only reported. What counts is the library flag and
        # opening the file (setId) afterwards.
        try:
            ok = reader.isThisType(self.path, True)
        except Exception as e:
            ok = f"error {e}"
        field = jimport("loci.formats.in.SlideBook6Reader").class_.getDeclaredField("libraryFound")
        field.setAccessible(True)
        lib_ok = bool(field.get(None))
        print(f"SlideBook6Reader: native library loaded = {lib_ok}, isThisType = {ok}", flush=True)
        if not lib_ok:
            System = jimport("java.lang.System")
            raise RuntimeError(
                "3i's SlideBook6Reader is installed but its native library (SBReadFile) did not load. "
                "Check the WARNING lines above (or run ldd on the library).\n"
                f"  java.io.tmpdir = {System.getProperty('java.io.tmpdir')} (the library is unpacked here; "
                f"it must allow running programs, set SLD_JAVA_TMPDIR to change it)")
        return reader

    # ---- scenes (SlideBook captures) ----
    @property
    def scenes(self):
        return [str(self._meta.getImageName(i) or f"capture_{i}") for i in range(self._r.getSeriesCount())]

    def set_scene(self, index_or_name):
        idx = index_or_name if isinstance(index_or_name, int) else self.scenes.index(index_or_name)
        self._r.setSeries(idx)
        self._scene = idx

    # ---- metadata of the current scene ----
    @property
    def dims(self):
        r = self._r
        return Dims(int(r.getSizeT()), int(r.getSizeC()), int(r.getSizeZ()), int(r.getSizeY()), int(r.getSizeX()))

    @property
    def dtype(self):
        return np.dtype(_PIXEL_TYPES[int(self._r.getPixelType())])

    @property
    def channel_names(self):
        names = []
        for c in range(self.dims.C):
            try:
                n = self._meta.getChannelName(self._scene, c)
            except Exception:
                n = None
            names.append(str(n) if n is not None else f"Ch{c}")
        return names

    @property
    def physical_pixel_sizes(self):
        def _get(fn):
            try:
                v = fn(self._scene)
                return float(v.value()) if v is not None else None
            except Exception:
                return None
        m = self._meta
        return PixelSizes(_get(m.getPixelsPhysicalSizeZ), _get(m.getPixelsPhysicalSizeY), _get(m.getPixelsPhysicalSizeX))

    # ---- acquisition metadata (for config.yaml) ----
    def _quantity(self, q, unit_name):
        """OME quantity (Time etc.) -> float in the given unit (e.g. 'SECOND', 'MILLISECOND')."""
        if q is None:
            return None
        from scyjava import jimport
        UNITS = jimport("ome.units.UNITS")
        try:
            v = q.value(getattr(UNITS, unit_name))
            return float(v) if v is not None else None
        except Exception:
            return None

    def plane_times_s(self, c=0, z=0):
        """Acquisition time (s, relative to the start) of plane (z, c) in every time point."""
        times = []
        for t in range(self.dims.T):
            idx = self._r.getIndex(z, c, t)
            try:
                times.append(self._quantity(self._meta.getPlaneDeltaT(self._scene, idx), "SECOND"))
            except Exception:
                times.append(None)
        return times

    def timing_summary(self, n_volumes=5):
        """
        Frame / volume timing from the per-plane timestamps of the first `n_volumes` volumes:
        frame interval (z to z, same channel), channel offset (c0 vs c1, same z),
        and volume interval. Returns a dict in ms and Hz.
        """
        d = self.dims
        T = min(n_volumes, d.T)

        def ts(t, c, z):
            try:
                return self._quantity(self._meta.getPlaneDeltaT(self._scene, self._r.getIndex(z, c, t)), "SECOND")
            except Exception:
                return None

        frame_dt, chan_dt, vol_dt = [], [], []
        for t in range(T):
            col = [ts(t, 0, z) for z in range(d.Z)]
            frame_dt += [b - a for a, b in zip(col, col[1:]) if a is not None and b is not None]
            if d.C > 1:
                for z in range(d.Z):
                    a, b = ts(t, 0, z), ts(t, 1, z)
                    if a is not None and b is not None:
                        chan_dt.append(b - a)
        vt = self.plane_times_s()
        vol_dt = [b - a for a, b in zip(vt, vt[1:]) if a is not None and b is not None]

        def med(x):
            x = sorted(x)
            return x[len(x) // 2] if x else None

        f, v, c = med(frame_dt), med(vol_dt), med(chan_dt)
        # SlideBook often stamps all planes of a volume with the same time; then the per-plane
        # time can only be estimated as volume interval / number of planes (includes any flyback)
        f_source = "plane timestamps"
        if (not f) and v:
            f, f_source = v / d.Z, "volume interval / num_z_planes (planes share one timestamp)"
        return {
            "frame_interval_source": f_source,
            "frame_interval_ms": f * 1000 if f is not None else None,
            "frames_per_second": 1 / f if f else None,
            "channel_offset_ms": c * 1000 if c is not None else None,  # ~0 = both channels at once (two cameras)
            "volume_interval_ms": v * 1000 if v is not None else None,
            "volumes_per_second": 1 / v if v else None,
            "dead_time_per_volume_ms": ((v - f * d.Z) * 1000 if (v and f and f_source == "plane timestamps")
                                        else None),  # flyback etc.; unknown when f is estimated
        }

    def exposure_times_ms(self):
        """Exposure time (ms) per channel, from the first plane of each channel."""
        out = []
        for c in range(self.dims.C):
            try:
                q = self._meta.getPlaneExposureTime(self._scene, self._r.getIndex(0, c, 0))
                out.append(self._quantity(q, "MILLISECOND"))
            except Exception:
                out.append(None)
        return out

    def original_metadata(self):
        """All raw key/value metadata the reader exposes (global + current capture), as strings."""
        md = {}
        for prefix, table in (("global", self._r.getGlobalMetadata()), ("capture", self._r.getSeriesMetadata())):
            for k in table.keySet():
                md[f"{prefix}:{k}"] = str(table.get(k))
        return md

    def ome_xml(self):
        """Full OME-XML metadata of the file as text (instrument, lasers, channels, planes)."""
        try:
            return str(self._meta.dumpXML())
        except Exception as e:
            return f"<!-- could not dump OME-XML: {e} -->"

    def ome_lasers(self):
        """Lasers listed in the OME instrument section: [{'id','wavelength_nm','power','power_unit'}]."""
        out = []
        m = self._meta
        try:
            for i in range(m.getInstrumentCount()):
                for j in range(m.getLightSourceCount(i)):
                    if str(m.getLightSourceType(i, j)) != "Laser":
                        continue
                    wl = m.getLaserWavelength(i, j)
                    pw = m.getLaserPower(i, j)
                    out.append({"id": str(m.getLaserID(i, j)),
                                "wavelength_nm": float(wl.value()) if wl is not None else None,
                                "power": float(pw.value()) if pw is not None else None,
                                "power_unit": str(pw.unit().getSymbol()) if pw is not None else None})
        except Exception as e:
            out.append({"error": str(e)})
        return out

    def laser_powers(self):
        """
        Best effort: look for laser power values for 488/561 in the raw metadata.
        Returns {'488': value or None, '561': value or None, 'matches': {key: value}}.
        """
        import re
        md = self.original_metadata()
        matches = {k: v for k, v in md.items() if re.search(r"power|laser|intensity", k, re.I)}
        out = {"488": None, "561": None, "matches": matches}
        # first choice: laser power in the OME instrument section
        for las in self.ome_lasers():
            wl, pw = las.get("wavelength_nm"), las.get("power")
            if wl is None or pw is None:
                continue
            for line in ("488", "561"):
                if abs(wl - float(line)) < 5 and out[line] is None:
                    out[line] = pw
                    matches[f"OME laser {las.get('id')}"] = f"{wl} nm, {pw} {las.get('power_unit')}"
        for line in ("488", "561"):
            for k, v in matches.items():
                if line in k or line in v:
                    num = re.search(r"[-+]?\d*\.?\d+", v)
                    if num and "power" in k.lower():
                        out[line] = float(num.group())
                        break
        return out

    # ---- pixels ----
    def get_plane(self, t=0, c=0, z=0):
        r = self._r
        idx = r.getIndex(z, c, t)
        raw = bytes(r.openBytes(idx))
        dt = self.dtype.newbyteorder("<" if r.isLittleEndian() else ">")
        d = self.dims
        return np.frombuffer(raw, dtype=dt).reshape(d.Y, d.X).astype(self.dtype, copy=False)

    def get_volume(self, t=0, c=0):
        return np.stack([self.get_plane(t, c, z) for z in range(self.dims.Z)])

    def close(self):
        self._r.close()


if __name__ == "__main__":
    # quick check:  python sld_fiji_reader.py /path/file.sld [fiji_dir]
    import sys
    import time
    if len(sys.argv) < 2:
        raise SystemExit("usage: python sld_fiji_reader.py FILE.sld [FIJI_DIR]")
    try:
        rd = FijiSlideBookReader(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
        for i, s in enumerate(rd.scenes):
            rd.set_scene(i)
            print(i, s, rd.dims, rd.dtype, rd.channel_names, rd.physical_pixel_sizes, flush=True)
        rd.set_scene(0)
        t0 = time.time()
        v = rd.get_volume(0, 0)
        print(f"volume T0 C0: {v.shape} {v.dtype} min {v.min()} max {v.max()} in {time.time() - t0:.2f} s")
    except Exception as e:
        print(f"\nFAILED: {type(e).__name__}: {e}")
        if hasattr(e, "stacktrace"):  # Java exception: print the full Java stack trace
            print(e.stacktrace())
        raise
