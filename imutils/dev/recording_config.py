"""
Write the wbfm recording config.yaml next to the converted NDTIFF folders, filled from the
SlideBook metadata where possible:

    <output>/<capture>/config.yaml
    <output>/<capture>/<capture>_sld_metadata.json   (all raw metadata, to look things up)

Fields that the metadata does not contain keep the defaults below; the yaml comment says
where every value came from.
"""
import json
from pathlib import Path

DEFAULTS = {
    "flyback_saved": False,
    "num_flyback_planes_discarded": 0,
    "laser_561": 260,   # uW
    "laser_488": 985,   # uW
    "agar": 5,
    "ventral": "right",
    "strain": "ZIM2165",
}

TEMPLATE = """# Parameters

num_z_planes: {num_z_planes}  # {src_num_z_planes}
flyback_saved: {flyback_saved} # default
num_flyback_planes_discarded: {num_flyback_planes_discarded} # default
#z step size in um
z_step_size: {z_step_size}  # {src_z_step_size}

#laser power in uW
laser_561: {laser_561} # {src_laser_561}
laser_488: {laser_488} # {src_laser_488}

#exposure time in ms
exposure_time: {exposure_time} # {src_exposure_time}
{exposure_561_line}#agar concentration
agar: {agar} #default

#recording length in minutes
recording_length_minutes: {recording_length_minutes}  # {src_recording_length_minutes}

#when worm is looking up, where is ventral (left or right)
ventral: {ventral} #default

# genotype
strain: {strain} #default
"""


def _fmt(v, nd=3):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{round(v, nd):g}"
    return str(v)


def recording_length_minutes(times_s):
    """Length from first to last volume, plus one volume period (so T volumes = T periods)."""
    t = [x for x in times_s if x is not None]
    if len(t) < 2:
        return None
    period = (t[-1] - t[0]) / (len(t) - 1)
    return (t[-1] - t[0] + period) / 60.0


def collect_recording_metadata(img, n_volumes=None) -> dict:
    """Pull what we can from a reader for the current capture (works best with FijiSlideBookReader)."""
    d = img.dims
    ps = img.physical_pixel_sizes
    vals, src = dict(DEFAULTS), {}
    for k in DEFAULTS:
        src[k] = "default"

    vals["num_z_planes"], src["num_z_planes"] = d.Z, "from metadata"
    vals["z_step_size"] = ps.Z
    src["z_step_size"] = "from metadata" if ps.Z else "NOT in metadata, fill in"

    # exposure: exposure_time = the 488 channel; exposure_time_561 is added only if 561 differs
    exp = img.exposure_times_ms() if hasattr(img, "exposure_times_ms") else []
    names = [str(n) for n in img.channel_names]

    def _exp_of(line, fallback_idx):
        idx = next((i for i, n in enumerate(names) if line in n), fallback_idx)
        return exp[idx] if idx is not None and idx < len(exp) else None

    e488, e561 = _exp_of("488", 0), _exp_of("561", None)
    vals["exposure_time_561"] = None
    # exposure_time = time per plane (frame interval from the plane timestamps), not the
    # camera's exposure setting, which can be much shorter than the real frame time
    timing = img.timing_summary() if hasattr(img, "timing_summary") else {}
    frame_ms = timing.get("frame_interval_ms")
    cam = f"camera exposure setting: 488={_fmt(e488)} ms" + (f", 561={_fmt(e561)} ms" if e561 is not None else "")
    if frame_ms is not None:
        vals["exposure_time"] = int(round(frame_ms))  # whole ms, downstream code expects an integer
        how = ("from plane timestamps" if timing.get("frame_interval_source") == "plane timestamps"
               else "= volume interval / num_z_planes")
        src["exposure_time"] = (f"time per plane {how}, rounded from {frame_ms:.2f} ms, "
                                f"{timing.get('frames_per_second', 0):.1f} frames/s ({cam})")
    else:
        vals["exposure_time"] = e488
        src["exposure_time"] = f"camera exposure setting, no timestamps ({cam})" if e488 is not None else "NOT in metadata, fill in"
        if e561 is not None and (e488 is None or round(e561, 3) != round(e488, 3)):
            vals["exposure_time_561"] = e561
            src["exposure_time_561"] = "561 channel, from metadata (differs from 488)"

    # recording length
    # (n_volumes: only the complete volumes that were converted, if the last one was cut off)
    times = img.plane_times_s() if hasattr(img, "plane_times_s") else []
    nv = n_volumes if n_volumes is not None else d.T
    times = times[:nv]
    rl = recording_length_minutes(times)
    vals["recording_length_minutes"] = rl
    if rl is not None:
        rate = nv / (rl * 60)
        dropped = f", {d.T - nv} incomplete dropped" if nv < d.T else ""
        src["recording_length_minutes"] = f"from plane timestamps ({nv} volumes{dropped}, {rate:.2f} volumes/s)"
    else:
        src["recording_length_minutes"] = "NOT in metadata, fill in"

    # lasers
    lp = img.laser_powers() if hasattr(img, "laser_powers") else {"488": None, "561": None, "matches": {}}
    for line in ("488", "561"):
        if lp.get(line) is not None:
            vals[f"laser_{line}"], src[f"laser_{line}"] = lp[line], "from metadata (check units!)"
        else:
            src[f"laser_{line}"] = "default, power not found in metadata"
    return {"values": vals, "sources": src, "laser_matches": lp.get("matches", {})}


def write_recording_config(img, folder, overrides: dict = None, dump_metadata=True, n_volumes=None) -> Path:
    """
    Write <folder>/config.yaml for the current capture of `img`.
    @param overrides: dict to replace any value, e.g. {"strain": "ZIM2051", "ventral": "left"}
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    info = collect_recording_metadata(img, n_volumes)
    vals, src = info["values"], info["sources"]
    for k, v in (overrides or {}).items():
        vals[k], src[k] = v, "set by user"

    fields = {k: _fmt(v) for k, v in vals.items()}
    fields.update({f"src_{k}": v for k, v in src.items()})
    fields["exposure_561_line"] = (f"exposure_time_561: {fields['exposure_time_561']} # {src['exposure_time_561']}\n"
                                   if vals.get("exposure_time_561") is not None else "")
    text = TEMPLATE.format(**fields)
    # the template marks some fields "#default"; say so when the user overrode them
    for k in ("agar", "ventral", "strain", "flyback_saved", "num_flyback_planes_discarded"):
        if src[k] == "set by user":
            text = text.replace(f"{k}: {fields[k]} #default", f"{k}: {fields[k]} # set by user")
    cfg = folder / "config.yaml"
    cfg.write_text(text)

    if dump_metadata and hasattr(img, "original_metadata"):
        dump = {"config_values": vals, "config_sources": src,
                "laser_related_keys": info["laser_matches"],
                "original_metadata": img.original_metadata()}
        if hasattr(img, "timing_summary"):
            dump["timing"] = img.timing_summary()
            print("timing:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dump["timing"].items()})
        if hasattr(img, "ome_lasers"):
            dump["ome_lasers"] = img.ome_lasers()
        with open(folder / f"{folder.name}_sld_metadata.json", "w") as f:
            json.dump(dump, f, indent=2, default=str)
        if hasattr(img, "ome_xml"):  # everything the reader knows, for digging up e.g. laser settings
            (folder / f"{folder.name}_ome_metadata.xml").write_text(img.ome_xml(), encoding="utf-8")
    return cfg
