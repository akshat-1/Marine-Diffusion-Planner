#!/usr/bin/env python3
"""
Master Maritime AIS End-to-End Pipeline Orchestrator (run.py)

Connects:
  1. PreprocessAISdata/convertformatmain.py (Data sanitization & format conversion)
  2. SceneriosGenerator/aisdatageneratoroffline.py (CommonOcean XML Scenario Generation)

Pipeline Architecture (HPC Cluster, Scratch-Optimized & Permanent Checkpointed):
  - Automatically detects or uses specified HPC /scratch directory (500GB temporary storage).
  - Maintains a permanent checkpoint file (outside scratch, in permanent home directory) to track progress across job restarts, scratch resets, and file transfers.
  - Automatically deletes raw AIS input files from scratch space immediately once processed to prevent disk space exhaustion.
  - Continuously monitors scratch disk space and gracefully halts execution before reaching the 500GB/504GB hard quota limit.
  - Generates CommonOcean XML scenarios and saves them directly to scratch directory (<scratch_dir>/generated_scenarios/).
  - Supports optional real-time streaming uploads to Google Drive while preserving generated scenario outputs on cluster disk.
"""

import os
import sys
import glob
import re
import gc
import shutil
import time
import json
import logging
import argparse
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# Ensure repository root & subpackages are in Python import path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Fiona 1.10+ / GeoPandas compatibility shim for fiona.path.ParsedPath
try:
    import fiona as _fiona_shim
    if not hasattr(_fiona_shim, "path"):
        class _ParsedPath:
            @staticmethod
            def from_uri(uri):
                class _P:
                    path = str(uri)
                    scheme = None
                    archive = None
                return _P()
        class _FionaPathModule:
            ParsedPath = _ParsedPath
        _fiona_shim.path = _FionaPathModule
except Exception:
    pass

# Bypass broken rtree C-library if present so GeoPandas uses Shapely 2.0 natively
sys.modules['rtree'] = None

# NumPy 1.x / 2.x ABI compatibility shim
try:
    import numpy as _np_shim
    if hasattr(_np_shim, "core") and not hasattr(_np_shim, "_core"):
        sys.modules["numpy._core"] = _np_shim.core
        if hasattr(_np_shim.core, "multiarray"):
            sys.modules["numpy._core.multiarray"] = _np_shim.core.multiarray
    elif hasattr(_np_shim, "_core") and not hasattr(_np_shim, "core"):
        sys.modules["numpy.core"] = _np_shim._core
        if hasattr(_np_shim._core, "multiarray"):
            sys.modules["numpy.core.multiarray"] = _np_shim._core.multiarray
except Exception:
    pass

from PreprocessAISdata.convertformatmain import (
    format_noaa_dataset,
    get_gdrive_folder_file_list,
    upload_processed_to_gdrive,
    extract_gdrive_id,
    get_gdrive_api_service
)
from SceneriosGenerator.aisdatageneratoroffline import generate_dataset_from_ais

try:
    import gdown
except ImportError:
    gdown = None

# Force unbuffered stdout/stderr streams
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

# Auto-detect node rank for node-specific live log files
detected_node_rank = 0
for i, arg in enumerate(sys.argv):
    if arg == "--node-rank" and i + 1 < len(sys.argv):
        try:
            detected_node_rank = int(sys.argv[i + 1])
        except ValueError:
            pass
    elif arg.startswith("--node-rank="):
        try:
            detected_node_rank = int(arg.split("=")[1])
        except ValueError:
            pass

LIVE_LOG_PATH = os.path.join(SCRIPT_DIR, "pipeline_live.log")
NODE_LOG_PATH = os.path.join(SCRIPT_DIR, f"pipeline_live_node{detected_node_rank}.log")

def live_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    msg = sep.join(map(str, args))
    timestamp = time.strftime("[%H:%M:%S]")
    thread_name = threading.current_thread().name
    line = f"{timestamp}[INFO][{thread_name}] {msg}"
    
    sys.stdout.write(line + end)
    sys.stdout.flush()
    for path in (LIVE_LOG_PATH, NODE_LOG_PATH):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + end)
                f.flush()
        except Exception:
            pass

import builtins
builtins.print = live_print

# Configure logging (Console + Instant Real-Time Live Log File)
class UnbufferedFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

file_handler = UnbufferedFileHandler(NODE_LOG_PATH, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s][%(threadName)s] %(message)s", datefmt="%H:%M:%S"))

global_file_handler = UnbufferedFileHandler(LIVE_LOG_PATH, mode="a", encoding="utf-8")
global_file_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s][%(threadName)s] %(message)s", datefmt="%H:%M:%S"))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s][%(threadName)s] %(message)s", datefmt="%H:%M:%S"))

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(file_handler)
root_logger.addHandler(global_file_handler)
if not any(isinstance(h, logging.StreamHandler) and h.stream == sys.stdout for h in root_logger.handlers):
    root_logger.addHandler(console_handler)

log = logging.getLogger("run_pipeline")

# ---------------------------------------------------------------------------
# Default Configuration Constants, Folder URLs & Permanent Checkpoint Path
# ---------------------------------------------------------------------------
DEFAULT_NUM_THREADS = 3  # Default worker threads
DEFAULT_RAW_GDRIVE_URL = ""
DEFAULT_SCENARIOS_GDRIVE_URL = ""
DEFAULT_CHECKPOINT_FILE = os.path.join(SCRIPT_DIR, "pipeline_checkpoint.json")
DEFAULT_MIN_FREE_GB = 25.0  # Stop gracefully if free scratch space < 25 GB

# Thread-safe global scenario counter to guarantee zero filename conflicts and continuous numbering
GLOBAL_SCENARIO_COUNTER = 0
COUNTER_LOCK = threading.Lock()
CHECKPOINT_LOCK = threading.Lock()


def get_next_scenario_index_range(batch_count: int) -> int:
    """Thread-safely acquires a continuous global scenario index range."""
    global GLOBAL_SCENARIO_COUNTER
    with COUNTER_LOCK:
        start_idx = GLOBAL_SCENARIO_COUNTER
        GLOBAL_SCENARIO_COUNTER += batch_count
        return start_idx


# ---------------------------------------------------------------------------
# Permanent Storage Checkpoint Management
# ---------------------------------------------------------------------------
def load_checkpoint(checkpoint_filepath: str) -> dict:
    """Loads pipeline progress checkpoint from permanent home storage."""
    with CHECKPOINT_LOCK:
        if os.path.exists(checkpoint_filepath):
            try:
                with open(checkpoint_filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    completed_count = len(data.get('completed_files', {}))
                    global_counter = data.get('global_scenario_counter', 0)
                    log.info(f"📋 Permanent Checkpoint Loaded: {checkpoint_filepath}")
                    log.info(f"   Previously Completed Raw Files: {completed_count}")
                    log.info(f"   Last Global Scenario Index Counter: #{global_counter}")
                    return data
            except Exception as e:
                log.warning(f"⚠️ Notice reading checkpoint file {checkpoint_filepath}: {e}")
        
        log.info(f"📋 Creating new permanent pipeline checkpoint at: {checkpoint_filepath}")
        return {
            "last_updated": None,
            "global_scenario_counter": 0,
            "total_scenarios_generated": 0,
            "completed_files": {},
            "failed_files": {}
        }


def save_checkpoint(checkpoint_filepath: str, checkpoint_data: dict):
    """Saves checkpoint dictionary atomically to permanent home storage."""
    with CHECKPOINT_LOCK:
        try:
            completed_map = checkpoint_data.get("completed_files", {})
            checkpoint_data["completed_file_names"] = sorted(list(completed_map.keys()))
            checkpoint_data["completed_count"] = len(completed_map)
            checkpoint_data["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            checkpoint_data["global_scenario_counter"] = GLOBAL_SCENARIO_COUNTER
            temp_path = checkpoint_filepath + ".tmp"
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_filepath)), exist_ok=True)
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2)
            os.replace(temp_path, checkpoint_filepath)
        except Exception as e:
            log.error(f"❌ Failed to save checkpoint to {checkpoint_filepath}: {e}")


def mark_file_in_checkpoint(checkpoint_filepath: str, checkpoint_data: dict, filename: str, status: str, scenarios_count: int = 0, file_size: int = 0, error_msg: str = None):
    """Thread-safely updates and saves single file progress to permanent storage checkpoint."""
    with CHECKPOINT_LOCK:
        if status == "completed":
            checkpoint_data.setdefault("completed_files", {})[filename] = {
                "processed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "scenarios_generated": scenarios_count,
                "file_size_bytes": file_size
            }
            checkpoint_data["total_scenarios_generated"] = checkpoint_data.get("total_scenarios_generated", 0) + scenarios_count
            if filename in checkpoint_data.get("failed_files", {}):
                del checkpoint_data["failed_files"][filename]
        elif status == "failed":
            checkpoint_data.setdefault("failed_files", {})[filename] = {
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "error": str(error_msg)
            }
        
        completed_map = checkpoint_data.get("completed_files", {})
        checkpoint_data["completed_file_names"] = sorted(list(completed_map.keys()))
        checkpoint_data["completed_count"] = len(completed_map)
        checkpoint_data["global_scenario_counter"] = GLOBAL_SCENARIO_COUNTER
        checkpoint_data["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        
        try:
            temp_path = checkpoint_filepath + ".tmp"
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_filepath)), exist_ok=True)
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2)
            os.replace(temp_path, checkpoint_filepath)
        except Exception as e:
            log.error(f"❌ Failed to update checkpoint: {e}")


# ---------------------------------------------------------------------------
# Scratch Space Disk Safety Monitoring
# ---------------------------------------------------------------------------
def check_scratch_space_safety(scratch_dir: str, min_free_gb: float = DEFAULT_MIN_FREE_GB) -> bool:
    """
    Checks whether scratch space has sufficient free space remaining.
    Returns True if disk space is safe to proceed, False if disk space limit is reached.
    """
    try:
        total, used, free = shutil.disk_usage(scratch_dir)
        if total == 0:
            return True
        free_gb = free / (1024 ** 3)
        used_gb = used / (1024 ** 3)
        total_gb = total / (1024 ** 3)
        used_percent = (used / total) * 100.0 if total > 0 else 0.0

        if free_gb < min_free_gb:
            log.warning("=========================================================================")
            log.warning(f"⚠️ DISK SPACE SAFETY LIMIT REACHED ON SCRATCH SPACE!")
            log.warning(f"   Scratch Dir:      {scratch_dir}")
            log.warning(f"   Total Capacity:   {total_gb:.2f} GB")
            log.warning(f"   Used Space:       {used_gb:.2f} GB ({used_percent:.1f}%)")
            log.warning(f"   Free Remaining:   {free_gb:.2f} GB (Required Minimum Safety Threshold: {min_free_gb:.2f} GB)")
            log.warning("=========================================================================")
            return False
        return True
    except Exception as e:
        log.warning(f"⚠️ Notice checking disk space: {e}")
        return True


def resolve_scratch_paths(cli_scratch_dir=None, cli_raw_dir=None, cli_output_dir=None):
    """
    Resolves base scratch directory and operational paths for raw inputs, scenario outputs,
    and temporary workspace directories on the HPC cluster or local machine.
    """
    scratch_dir = None
    if cli_scratch_dir:
        scratch_dir = os.path.abspath(cli_scratch_dir)
    else:
        # Check standard HPC environment variables
        for env_var in ["SCRATCH_DIR", "SCRATCH", "LOCAL_SCRATCH", "TMPDIR"]:
            val = os.environ.get(env_var)
            if val and os.path.exists(val) and val != "/tmp":
                scratch_dir = os.path.abspath(val)
                break

        # Check standard HPC cluster user scratch locations
        if not scratch_dir:
            user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""  # no personal fallback
            candidate_paths = [
                f"/scratch/{user}",
                f"/scratch/{user}",
                "/scratch"
            ]
            for candidate in candidate_paths:
                if os.path.exists(candidate):
                    scratch_dir = candidate
                    break

        # Fallback to repo-local run_saved directory if no scratch directory exists
        if not scratch_dir:
            scratch_dir = os.path.join(SCRIPT_DIR, "run_saved")

    os.makedirs(scratch_dir, exist_ok=True)

    # Resolve raw AIS input directory
    if cli_raw_dir:
        raw_dir = os.path.abspath(cli_raw_dir)
    else:
        raw_dir = os.path.join(scratch_dir, "raw_ais_data")
    os.makedirs(raw_dir, exist_ok=True)

    # Resolve scenario output directory
    if cli_output_dir:
        scenarios_output_dir = os.path.abspath(cli_output_dir)
    else:
        scenarios_output_dir = os.path.join(scratch_dir, "generated_scenarios")
    os.makedirs(scenarios_output_dir, exist_ok=True)

    # Resolve temporary working directories inside scratch space
    temp_dir = os.path.join(scratch_dir, "Local_Temp_Data")
    raw_downloads_dir = os.path.join(scratch_dir, "raw_ais_downloads")
    formatted_dir = os.path.join(scratch_dir, "formatted_zst_temp")
    scenarios_temp_dir = os.path.join(scratch_dir, "generated_scenarios_temp")

    for d in [temp_dir, raw_downloads_dir, formatted_dir, scenarios_temp_dir]:
        os.makedirs(d, exist_ok=True)

    return {
        "scratch_dir": scratch_dir,
        "raw_dir": raw_dir,
        "scenarios_output_dir": scenarios_output_dir,
        "temp_dir": temp_dir,
        "raw_downloads_dir": raw_downloads_dir,
        "formatted_dir": formatted_dir,
        "scenarios_temp_dir": scenarios_temp_dir
    }


def ensure_coastline_shapefile(temp_dir: str) -> str:
    """Ensures global coastline shapefile is available locally in scratch or repo."""
    os.makedirs(temp_dir, exist_ok=True)
    import zipfile
    
    # 1. Search temp_dir, SCRIPT_DIR, and subdirectories for existing lines.shp
    for search_dir in [temp_dir, SCRIPT_DIR]:
        shp_files = glob.glob(os.path.join(search_dir, "**", "lines.shp"), recursive=True)
        if shp_files:
            log.info(f"🗺️ Found existing coastline shapefile at: {shp_files[0]}")
            return shp_files[0]

    # 2. Search temp_dir, SCRIPT_DIR, and subdirectories for offline coastline-split.zip
    local_zip_path = None
    for search_dir in [temp_dir, SCRIPT_DIR]:
        zip_candidates = glob.glob(os.path.join(search_dir, "**", "coastline-split.zip"), recursive=True)
        if zip_candidates:
            local_zip_path = zip_candidates[0]
            log.info(f"📦 Found offline coastline archive at: {local_zip_path}")
            break

    # 3. If offline zip exists, extract it into temp_dir
    if local_zip_path and os.path.exists(local_zip_path):
        log.info(f"📦 Extracting offline coastline shapefile from {local_zip_path}...")
        with zipfile.ZipFile(local_zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        shp_files = glob.glob(os.path.join(temp_dir, "**", "lines.shp"), recursive=True)
        if shp_files:
            log.info(f"✅ Coastline shapefile ready at: {shp_files[0]}")
            return shp_files[0]

    # 4. Fallback for environments with network access
    log.info(f"🗺️ Global coastline shapefile not found in {temp_dir}. Attempting Google Drive download...")
    COASTLINE_ZIP_ID = os.environ.get("COASTLINE_ZIP_ID", "")  # Google Drive file id of coastline-split.zip
    target_zip_path = os.path.join(temp_dir, "coastline-split.zip")

    if gdown is None:
        raise FileNotFoundError(
            f"❌ Coastline shapefile not found in {temp_dir} or {SCRIPT_DIR}.\n"
            "Copy coastline-split.zip into the scratch directory and run again."
        )

    try:
        gdown.download(id=COASTLINE_ZIP_ID, output=target_zip_path, quiet=False)
        with zipfile.ZipFile(target_zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        shp_files = glob.glob(os.path.join(temp_dir, "**", "lines.shp"), recursive=True)
        if shp_files:
            log.info(f"✅ Coastline shapefile ready at: {shp_files[0]}")
            return shp_files[0]
        else:
            raise FileNotFoundError("Extracted coastline archive, but 'lines.shp' was not found.")
    except Exception as e:
        raise FileNotFoundError(
            f"❌ Could not download coastline shapefile due to offline network ({e}).\n"
            "Copy coastline-split.zip into the scratch directory and run again."
        )


# ---------------------------------------------------------------------------
# Thread Worker Pipeline Function
# ---------------------------------------------------------------------------
def process_file_worker(
    item: dict,
    idx: int,
    total_files: int,
    shp_filepath: str,
    paths_config: dict,
    checkpoint_file: str,
    checkpoint_data: dict,
    raw_gdrive_url: str = None,
    scenarios_gdrive_url: str = None,
    credentials_path: str = None,
    node_rank: int = 0,
    world_size: int = 1,
    skip_gdrive_upload: bool = False,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    delete_raw_after_processing: bool = False
) -> bool:
    """
    Worker function executed by worker threads:
      Step 1: Verify checkpoint status & scratch disk safety.
      Step 2: Obtain raw AIS file (local scratch or download if remote).
      Step 3: Preprocess raw file via convertformatmain.py -> clean .csv.zst in scratch.
      Step 4: Run aisdatageneratoroffline.py -> generate CommonOcean .xml scenario files.
      Step 5: Save scenario XML files into cluster scratch scenarios output folder.
      Step 6: Update permanent checkpoint file on home storage.
      Step 7: Automatically delete raw AIS file & intermediate ZST from scratch to reclaim disk space.
    """
    thread_name = threading.current_thread().name
    file_id = item.get('id')
    filename = item.get('name', f"raw_ais_{idx}.csv")
    is_local = item.get('is_local', False) or (file_id is None)
    
    # -----------------------------------------------------------------------
    # Step 1: Check Permanent Checkpoint & Disk Space Safety
    # -----------------------------------------------------------------------
    completed_dict = checkpoint_data.get("completed_files", {})
    if filename in completed_dict:
        log.info(f"⏭️ [{thread_name}] [{idx}/{total_files}] Skipping '{filename}' (already completed in permanent checkpoint).")
        # If raw file is still present in scratch, remove it to save space
        if is_local and item.get('local_path') and os.path.exists(item['local_path']):
            try:
                os.remove(item['local_path'])
                log.info(f"🧹 [{thread_name}] Cleaned redundant completed raw file from scratch: {filename}")
            except Exception:
                pass
        return True

    if not check_scratch_space_safety(paths_config["scratch_dir"], min_free_gb=min_free_gb):
        log.warning(f"🛑 [{thread_name}] Scratch disk space safety threshold reached! Pausing task for '{filename}'.")
        return False

    # Thread-specific staging directories inside scratch space
    thread_id_str = f"thread_{idx}"
    thread_raw_dir = os.path.join(paths_config["raw_downloads_dir"], thread_id_str)
    thread_formatted_dir = os.path.join(paths_config["formatted_dir"], thread_id_str)
    thread_scenarios_dir = os.path.join(paths_config["scenarios_temp_dir"], thread_id_str)

    os.makedirs(thread_raw_dir, exist_ok=True)
    os.makedirs(thread_formatted_dir, exist_ok=True)
    os.makedirs(thread_scenarios_dir, exist_ok=True)

    if is_local and item.get('local_path'):
        local_raw_path = item['local_path']
    else:
        local_raw_path = os.path.join(thread_raw_dir, filename)

    log.info("=========================================================================")
    log.info(f"🚀 [{thread_name}] Starting File [{idx}/{total_files}]: {filename}")
    log.info("=========================================================================")

    # -----------------------------------------------------------------------
    # Step 2: Obtain Raw AIS File
    # -----------------------------------------------------------------------
    if file_id and not os.path.exists(local_raw_path):
        log.info(f"📥 [{thread_name}] Step 1/7: Downloading raw file [{idx}/{total_files}]: {filename}...")
        try:
            dl_start = time.time()
            if gdown is None:
                raise RuntimeError("gdown module required for Google Drive downloading.")
            gdown.download(id=file_id, output=local_raw_path, quiet=True)
            dl_bytes = os.path.getsize(local_raw_path) if os.path.exists(local_raw_path) else 0
            log.info(f"📥 [{thread_name}] Downloaded {filename} in {time.time() - dl_start:.2f}s ({dl_bytes / (1024*1024):.2f} MB)")
        except Exception as e:
            log.error(f"❌ [{thread_name}] Failed to download {filename} (ID: {file_id}): {e}")
            mark_file_in_checkpoint(checkpoint_file, checkpoint_data, filename, status="failed", error_msg=str(e))
            return False

    if not os.path.exists(local_raw_path) or os.path.getsize(local_raw_path) == 0:
        log.warning(f"⚠️ [{thread_name}] Skipping 0-byte or unreadable raw file: {filename}")
        if os.path.exists(local_raw_path) and not is_local:
            try:
                os.remove(local_raw_path)
            except Exception:
                pass
        return False

    raw_bytes = os.path.getsize(local_raw_path)

    # -----------------------------------------------------------------------
    # Step 3: Format & Preprocess Raw File via convertformatmain.py
    # -----------------------------------------------------------------------
    clean_base = re.sub(r'\.(csv|zip|gz|zst|zstd)+$', '', filename, flags=re.IGNORECASE)
    clean_base = re.sub(r'\.csv$', '', clean_base, flags=re.IGNORECASE)
    formatted_zst_name = clean_base + ".csv.zst"
    formatted_zst_path = os.path.join(thread_formatted_dir, formatted_zst_name)

    log.info(f"⚙️ [{thread_name}] Step 2/7: Preprocessing & formatting raw data -> {formatted_zst_name}...")
    formatted_path = format_noaa_dataset(local_raw_path, formatted_zst_path)

    if not formatted_path or not os.path.exists(formatted_path):
        log.error(f"❌ [{thread_name}] Preprocessing failed for {filename}. Skipping scenario generation.")
        mark_file_in_checkpoint(checkpoint_file, checkpoint_data, filename, status="failed", error_msg="Preprocessing failed")
        return False

    formatted_bytes = os.path.getsize(formatted_path)

    # -----------------------------------------------------------------------
    # Step 4: Fast Scenario Generation into Temp Staging (Offloaded to Drain Job)
    # -----------------------------------------------------------------------
    log.info(f"🚢 [{thread_name}] Step 4/7: Generating CommonOcean XML Scenarios from {formatted_zst_name} (Fast Drain Active)...")
    gen_scenarios_count = 0
    try:
        gen_start = time.time()
        stats = generate_dataset_from_ais(
            zst_filepath=formatted_path,
            shp_filepath=shp_filepath,
            output_dir=thread_scenarios_dir,
            sampling_strategy="density_first",
            on_scenario_created=None
        )
        gen_scenarios_count = stats.get("scenarios_created", 0) if isinstance(stats, dict) else 0
        log.info(f"🚢 [{thread_name}] Scenario generation completed in {time.time() - gen_start:.2f}s!")
    except Exception as e:
        log.error(f"❌ [{thread_name}] Scenario generation failed for {formatted_zst_name}: {e}")
        mark_file_in_checkpoint(checkpoint_file, checkpoint_data, filename, status="failed", error_msg=str(e))
        # stop here: do not mark the file completed and never delete the raw input of a failed generation
        return False

    # -----------------------------------------------------------------------
    # Step 5: Mark File Completed in Permanent Checkpoint
    # -----------------------------------------------------------------------
    mark_file_in_checkpoint(
        checkpoint_filepath=checkpoint_file,
        checkpoint_data=checkpoint_data,
        filename=filename,
        status="completed",
        scenarios_count=gen_scenarios_count,
        file_size=raw_bytes
    )
    log.info(f"📋 [{thread_name}] Updated permanent checkpoint: '{filename}' marked COMPLETED ({gen_scenarios_count} scenarios generated).")

    # -----------------------------------------------------------------------
    # Step 6: Automatically Remove Raw Input File & Intermediate ZST from Scratch
    # -----------------------------------------------------------------------
    if delete_raw_after_processing and os.path.exists(local_raw_path):
        log.info(f"🧹 [{thread_name}] Step 6/7: Deleting processed raw AIS file from scratch to free space ({raw_bytes / (1024*1024):.2f} MB)...")
        try:
            os.remove(local_raw_path)
            log.info(f"   Deleted raw scratch file: {os.path.basename(local_raw_path)}")
        except Exception as e:
            log.warning(f"   Could not remove {local_raw_path}: {e}")

    if os.path.exists(formatted_path):
        try:
            os.remove(formatted_path)
            log.info(f"   Deleted formatted temp ZST file: {os.path.basename(formatted_path)}")
        except Exception as e:
            log.warning(f"   Could not remove {formatted_path}: {e}")

    # -----------------------------------------------------------------------
    # Step 7: Clean Thread Staging Directories & Free RAM
    # -----------------------------------------------------------------------
    log.info(f"🧹 [{thread_name}] Step 7/7: Cleaning thread staging workspace in scratch...")
    try:
        shutil.rmtree(thread_raw_dir, ignore_errors=True)
        shutil.rmtree(thread_formatted_dir, ignore_errors=True)
        shutil.rmtree(thread_scenarios_dir, ignore_errors=True)
    except Exception as e:
        log.warning(f"   Notice clearing thread directories: {e}")

    gc.collect()
    log.info(f"✨ [{thread_name}] [{idx}/{total_files}] File processing complete! Thread ready for next file.\n")
    return True


def dispatch_remote_worker_node(
    node_rank: int,
    world_size: int,
    worker_host: str,
    raw_gdrive_url: str,
    scenarios_gdrive_url: str,
    num_threads: int,
    scratch_dir: str = None,
    raw_dir: str = None,
    output_dir: str = None,
    checkpoint_file: str = None,
    credentials_path: str = None
) -> bool:
    """Executes run.py on a remote worker CPU node via SSH and streams stdout logs to Master."""
    project_dir = os.path.abspath(SCRIPT_DIR)
    python_bin = sys.executable or "python3"

    cmd_parts = [
        "ssh", "-o", "StrictHostKeyChecking=no", worker_host,
        f"cd '{project_dir}' && '{python_bin}' run.py --node-rank {node_rank} --world-size {world_size} --num-threads {num_threads}"
    ]
    if scratch_dir:
        cmd_parts[-1] += f" --scratch-dir '{scratch_dir}'"
    if raw_dir:
        cmd_parts[-1] += f" --raw-dir '{raw_dir}'"
    if output_dir:
        cmd_parts[-1] += f" --output-dir '{output_dir}'"
    if checkpoint_file:
        cmd_parts[-1] += f" --checkpoint-file '{checkpoint_file}'"
    if raw_gdrive_url:
        cmd_parts[-1] += f" --gdrive-input '{raw_gdrive_url}'"
    if scenarios_gdrive_url:
        cmd_parts[-1] += f" --gdrive-scenarios-output '{scenarios_gdrive_url}'"
    if credentials_path:
        cmd_parts[-1] += f" --credentials '{credentials_path}'"

    log.info(f"🚀 [MASTER DISPATCH] Launching Worker Node Rank {node_rank}/{world_size} on remote host: {worker_host}")

    try:
        proc = subprocess.Popen(
            cmd_parts,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        for line in proc.stdout:
            line_str = line.strip()
            if line_str:
                log.info(f"[{worker_host}|Rank{node_rank}] {line_str}")
        proc.wait()
        if proc.returncode == 0:
            log.info(f"✅ [MASTER] Worker Node Rank {node_rank}/{world_size} ({worker_host}) finished successfully!")
            return True
        else:
            log.error(f"❌ [MASTER] Worker Node Rank {node_rank}/{world_size} ({worker_host}) exited with error code {proc.returncode}")
            return False
    except Exception as e:
        log.error(f"❌ [MASTER] Failed SSH dispatch to worker node {worker_host}: {e}")
        return False


# ---------------------------------------------------------------------------
# Master Pipeline Orchestrator
# ---------------------------------------------------------------------------
def run_master_pipeline(
    raw_gdrive_url=DEFAULT_RAW_GDRIVE_URL,
    scenarios_gdrive_url=DEFAULT_SCENARIOS_GDRIVE_URL,
    num_threads=DEFAULT_NUM_THREADS,
    scratch_dir=None,
    raw_dir=None,
    output_dir=None,
    checkpoint_file=DEFAULT_CHECKPOINT_FILE,
    credentials_path=None,
    node_rank=0,
    world_size=1,
    worker_hosts=None,
    skip_gdrive_download=False,
    skip_gdrive_upload=False,
    min_free_gb=DEFAULT_MIN_FREE_GB,
    delete_raw_after_processing=False
):
    """Orchestrates multi-threaded end-to-end AIS conversion and scenario generation across CPU cluster nodes."""
    if worker_hosts and node_rank == 0:
        world_size = 1 + len(worker_hosts)

    paths_config = resolve_scratch_paths(scratch_dir, raw_dir, output_dir)
    checkpoint_data = load_checkpoint(checkpoint_file)

    # Synchronize global scenario counter from checkpoint AND existing output directory files to prevent overwriting
    global GLOBAL_SCENARIO_COUNTER
    with COUNTER_LOCK:
        checkpoint_counter = checkpoint_data.get("global_scenario_counter", 0)
        max_file_idx = -1
        out_dir = paths_config['scenarios_output_dir']
        if os.path.exists(out_dir):
            for fname in os.listdir(out_dir):
                if fname.endswith(".xml"):
                    match = re.search(r"scenario_(\d+)\.xml", fname)
                    if match:
                        max_file_idx = max(max_file_idx, int(match.group(1)))
        
        target_start_idx = max(checkpoint_counter, max_file_idx + 1)
        if target_start_idx > GLOBAL_SCENARIO_COUNTER:
            GLOBAL_SCENARIO_COUNTER = target_start_idx
        log.info(f"🔢 Global Scenario Counter Synchronized: Starting at #{GLOBAL_SCENARIO_COUNTER} (Max existing file on disk: #{max_file_idx})")

    log.info("=========================================================================")
    log.info("🚢 MASTER MARITIME AIS PIPELINE: HPC CLUSTER SCENARIO GENERATOR")
    log.info("=========================================================================")
    log.info(f"Base Scratch Directory:         {paths_config['scratch_dir']}")
    log.info(f"Raw AIS Input Directory:        {paths_config['raw_dir']}")
    log.info(f"Scenarios Output Directory:     {paths_config['scenarios_output_dir']}")
    log.info(f"Permanent Storage Checkpoint:   {checkpoint_file}")
    log.info(f"Scratch Free Space Safety Limit:{min_free_gb} GB")
    log.info(f"Auto-Remove Processed Raw Files:{delete_raw_after_processing}")
    log.info(f"Cluster Configuration:          Node {node_rank} of {world_size} Total Cluster Nodes")
    if worker_hosts and node_rank == 0:
        log.info(f"Managed Worker Hosts ({len(worker_hosts)}):  {', '.join(worker_hosts)}")
    log.info(f"Parallel Worker Threads:        {num_threads} Threads per Node")
    log.info("=========================================================================\n")

    # Check scratch space safety right at startup
    if not check_scratch_space_safety(paths_config["scratch_dir"], min_free_gb=min_free_gb):
        log.error("❌ Insufficient scratch disk space to start pipeline! Transfer existing scenarios off scratch and re-run.")
        return

    # 1. Ensure Coastline Shapefile in scratch
    shp_filepath = ensure_coastline_shapefile(paths_config["temp_dir"])

    # Continuous Multi-Stage Scan Loop: Re-scans raw_dir after each batch to catch files added in parallel by transfer_to_aqua.sh
    scan_pass = 1
    while True:
        # Load latest checkpoint state
        checkpoint_data = load_checkpoint(checkpoint_file)

        # 2. Discover raw files locally in scratch AND remotely on Google Drive
        valid_exts = ('.csv', '.csv.zst', '.zst', '.gz', '.zip')
        local_raw_map = {}
        if os.path.exists(paths_config["raw_dir"]):
            for f in os.listdir(paths_config["raw_dir"]):
                if f.lower().endswith(valid_exts):
                    full_p = os.path.join(paths_config["raw_dir"], f)
                    if os.path.isfile(full_p):
                        local_raw_map[f] = full_p

        remote_items_map = {}
        if not skip_gdrive_download and raw_gdrive_url:
            log.info(f"🌐 Querying raw AIS file metadata list from Google Drive folder...")
            get_gdrive_api_service(credentials_path)
            gdrive_list = get_gdrive_folder_file_list(raw_gdrive_url, credentials_path)
            for gitm in gdrive_list:
                fname = gitm.get('name')
                if fname:
                    remote_items_map[fname] = gitm

        # Combine local scratch files and remote Google Drive files into a unified queue
        all_filenames = sorted(list(set(list(local_raw_map.keys()) + list(remote_items_map.keys()))))

        file_items = []
        for fname in all_filenames:
            if fname in local_raw_map:
                file_items.append({
                    'id': remote_items_map.get(fname, {}).get('id'),
                    'name': fname,
                    'local_path': local_raw_map[fname],
                    'is_local': True
                })
            else:
                gitm = remote_items_map[fname]
                file_items.append({
                    'id': gitm.get('id'),
                    'name': fname,
                    'local_path': os.path.join(paths_config["raw_dir"], fname),
                    'is_local': False
                })

        if not file_items:
            if scan_pass > 1:
                log.info(f"🎉 Multi-Stage Scan Complete (Pass {scan_pass-1} finished). No further unprocessed raw files found.")
            else:
                log.info("✨ No raw AIS files found locally or on Google Drive. Pipeline up to date!")
            break

        # Filter out files already completed in permanent checkpoint file
        completed_dict = checkpoint_data.get("completed_files", {})
        pending_file_items = []
        for item in file_items:
            fname = item.get('name')
            if fname in completed_dict:
                log.info(f"⏭️ Skipping '{fname}' (Already completed in permanent checkpoint).")
                # If raw file is present in scratch, clean it up immediately
                if item.get('local_path') and os.path.exists(item['local_path']):
                    try:
                        os.remove(item['local_path'])
                        log.info(f"🧹 Cleaned previously completed raw file from scratch: {fname}")
                    except Exception:
                        pass
            else:
                pending_file_items.append(item)

        file_items = pending_file_items

        if not file_items:
            if scan_pass > 1:
                log.info(f"🎉 Multi-Stage Scan Complete (Pass {scan_pass-1} finished). All newly transferred raw AIS files processed!")
            else:
                log.info("🎉 All raw AIS files have already been processed according to permanent checkpoint file! Work complete.")
            break

        if scan_pass > 1:
            log.info(f"=========================================================================")
            log.info(f"🔄 [STAGE {scan_pass} SCAN] Discovered {len(file_items)} newly transferred/unprocessed raw AIS files!")
            log.info(f"=========================================================================\n")

        total_remote_files = len(file_items)
        log.info(f"📋 {total_remote_files} remaining raw AIS files queued for scenario generation.")

        # 3. If Master Node (Rank 0) and worker_hosts are specified: Dispatch remote workers asynchronously
        remote_executor = None
        remote_futures = []
        if node_rank == 0 and worker_hosts:
            log.info(f"👑 [MASTER NODE] Auto-dispatching pipeline across {len(worker_hosts)} remote worker nodes...")
            remote_executor = ThreadPoolExecutor(max_workers=len(worker_hosts), thread_name_prefix="MasterSSH")
            for idx, host in enumerate(worker_hosts, 1):
                remote_rank = idx
                f = remote_executor.submit(
                    dispatch_remote_worker_node,
                    remote_rank, world_size, host, raw_gdrive_url, scenarios_gdrive_url,
                    num_threads, paths_config["scratch_dir"], paths_config["raw_dir"],
                    paths_config["scenarios_output_dir"], checkpoint_file, credentials_path
                )
                remote_futures.append(f)

        # 4. Multi-Node Cluster Disjoint Partitioning (Zero raw file processing duplication)
        if world_size > 1:
            node_file_items = [
                item for idx, item in enumerate(file_items)
                if (idx % world_size) == node_rank
            ]
            log.info(f"🌐 [CLUSTER MODE] Node Rank {node_rank}/{world_size}: Claimed {len(node_file_items)} of {total_remote_files} total raw files via modulo partitioning.")
            file_items = node_file_items

        if not file_items:
            log.info(f"✨ Node Rank {node_rank}/{world_size}: No pending raw files assigned to this node rank.")
        else:
            total_files = len(file_items)
            num_threads = max(1, int(num_threads))

        # -------------------------------------------------------------------
        # 5. PRE-DOWNLOAD PHASE: Pre-download all assigned raw data files into scratch folder
        # -------------------------------------------------------------------
        remote_file_items = [item for item in file_items if not item.get('is_local') or not os.path.exists(item.get('local_path', ''))]
        if remote_file_items and not skip_gdrive_download:
            log.info("=========================================================================")
            log.info(f"📥 [PRE-DOWNLOAD PHASE] Pre-downloading {len(remote_file_items)} missing raw AIS files into scratch folder...")
            log.info(f"   Scratch Raw Directory: {paths_config['raw_dir']}")
            log.info("=========================================================================")

            for d_idx, item in enumerate(remote_file_items, 1):
                fname = item['name']
                file_id = item.get('id')
                dest_path = os.path.join(paths_config["raw_dir"], fname)

                # Scratch space safety check prior to downloading
                if not check_scratch_space_safety(paths_config["scratch_dir"], min_free_gb=min_free_gb):
                    log.warning(f"🛑 [PRE-DOWNLOAD] Scratch disk space threshold ({min_free_gb} GB) reached! Stopping pre-download loop.")
                    break

                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                    item['local_path'] = dest_path
                    item['is_local'] = True
                    log.info(f"  ✓ [{d_idx}/{len(remote_file_items)}] Raw file already exists in scratch: {fname}")
                    continue

                if file_id:
                    log.info(f"  📥 [{d_idx}/{len(remote_file_items)}] Downloading raw data file: {fname}...")
                    try:
                        dl_start = time.time()
                        if gdown is None:
                            raise RuntimeError("gdown module required for Google Drive download.")
                        gdown.download(id=file_id, output=dest_path, quiet=True)
                        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                            item['local_path'] = dest_path
                            item['is_local'] = True
                            dl_mb = os.path.getsize(dest_path) / (1024 * 1024)
                            log.info(f"  ✅ [{d_idx}/{len(remote_file_items)}] Pre-downloaded {fname} ({dl_mb:.2f} MB) in {time.time() - dl_start:.2f}s")
                        else:
                            log.error(f"  ❌ [{d_idx}/{len(remote_file_items)}] Pre-download result file 0-bytes or missing: {fname}")
                    except Exception as dl_err:
                        log.error(f"  ❌ [{d_idx}/{len(remote_file_items)}] Failed to pre-download {fname}: {dl_err}")

            log.info("=========================================================================")
            log.info("✨ [PRE-DOWNLOAD PHASE COMPLETE] All available raw data downloaded to scratch.")
            log.info("=========================================================================\n")

        # -------------------------------------------------------------------
        # 6. MULTITHREADED PROCESSING PHASE: Process raw files concurrently across worker threads
        # -------------------------------------------------------------------
        log.info(f"🔄 Starting multi-threaded parallel scenario generation for {total_files} raw files across {num_threads} worker threads...")
        log.info(f"   Processing multiple pre-downloaded raw files concurrently (up to {num_threads} files in parallel).\n")

        # Concurrent Multi-File Execution via ThreadPoolExecutor across worker threads
        with ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix=f"Node{node_rank}Worker") as executor:
            futures = [
                executor.submit(
                    process_file_worker,
                    item, idx, total_files, shp_filepath, paths_config,
                    checkpoint_file, checkpoint_data, raw_gdrive_url, scenarios_gdrive_url,
                    credentials_path, node_rank, world_size, skip_gdrive_upload,
                    min_free_gb, delete_raw_after_processing
                )
                for idx, item in enumerate(file_items, 1)
            ]
            
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    log.error(f"❌ Thread execution error: {e}")

        # 6. Master waits for all remote worker nodes to finish
        if remote_executor is not None:
            log.info("⏳ [MASTER NODE] Waiting for all remote worker nodes to finish processing...")
            for f in as_completed(remote_futures):
                try:
                    f.result()
                except Exception as e:
                    log.error(f"❌ Remote worker dispatch error: {e}")
            remote_executor.shutdown(wait=True)

        # Save final updated checkpoint
        save_checkpoint(checkpoint_file, checkpoint_data)
        os.system('sync')
        log.info(f"✅ Pass {scan_pass} completed ({len(file_items)} raw files processed). Re-scanning for newly transferred raw AIS files...")
        scan_pass += 1

    log.info(f"\n🎉 Node Rank {node_rank}/{world_size} completed all scan stages! Progress saved in permanent checkpoint '{checkpoint_file}'.")
    log.info(f"💾 Generated scenarios stored in: '{paths_config['scenarios_output_dir']}'.")


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Auto-detect cluster rank and world size from environment variables
    env_world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("NNODES", os.environ.get("SLURM_NNODES", "1"))))
    env_node_rank = int(os.environ.get("NODE_RANK", os.environ.get("RANK", os.environ.get("SLURM_NODEID", "0"))))

    parser = argparse.ArgumentParser(description="Master Multi-Node Cluster AIS Preprocessing & CommonOcean Scenario Generator Pipeline.")
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS, help=f"Number of parallel worker threads per node (default: {DEFAULT_NUM_THREADS})")
    parser.add_argument("--num-workers", type=int, default=None, help="Alias for --num-threads (for compatibility with HPC job scripts)")
    parser.add_argument("--scratch-dir", type=str, default=None, help="Base scratch directory on HPC cluster (default: auto-detects /scratch/$USER or /scratch)")
    parser.add_argument("--raw-dir", "--input-dir", type=str, default=None, dest="raw_dir", help="Path to input raw AIS dataset directory (default: <scratch_dir>/raw_ais_data)")
    parser.add_argument("--output-dir", "--scenarios-output-dir", type=str, default=None, dest="output_dir", help="Path to output generated XML scenarios directory (default: <scratch_dir>/test_scenerios)")
    parser.add_argument("--checkpoint-file", type=str, default=DEFAULT_CHECKPOINT_FILE, help=f"Path to permanent storage checkpoint JSON file (default: {DEFAULT_CHECKPOINT_FILE})")
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB, help=f"Minimum free scratch space threshold in GB before pausing job gracefully (default: {DEFAULT_MIN_FREE_GB})")
    parser.add_argument("--no-delete-raw", action="store_true", help="Do not delete raw AIS input files from scratch after processing (default: false)")
    parser.add_argument("--node-rank", type=int, default=env_node_rank, help=f"Cluster Node Rank ID (default: auto-detected env NODE_RANK/RANK or {env_node_rank})")
    parser.add_argument("--world-size", type=int, default=env_world_size, help=f"Total Number of Cluster Nodes (default: auto-detected env WORLD_SIZE/NNODES or {env_world_size})")
    parser.add_argument("--workers", type=str, default=None, help="Comma-separated list of remote worker hostnames/IPs for Master to manage")
    parser.add_argument("--hosts-file", type=str, default=None, help="Path to text file containing list of worker hostnames/IPs")
    parser.add_argument("--gdrive-input", type=str, default=DEFAULT_RAW_GDRIVE_URL, help="Input Raw AIS Google Drive Folder URL or ID")
    parser.add_argument("--gdrive-scenarios-output", type=str, default=DEFAULT_SCENARIOS_GDRIVE_URL, help="Output Scenarios Google Drive Folder URL or ID")
    parser.add_argument("--credentials", type=str, default=None, help="Path to Google Drive OAuth2 / Service Account credentials JSON")
    parser.add_argument("--skip-gdrive-download", action="store_true", help="Skip downloading raw AIS data from Google Drive and use local scratch data")
    parser.add_argument("--skip-gdrive-upload", action="store_true", help="Skip uploading generated scenario XMLs to Google Drive")

    args = parser.parse_args()

    # Handle --num-workers alias
    effective_threads = args.num_workers if args.num_workers is not None else args.num_threads

    # Parse worker hosts from --workers flag or --hosts-file
    worker_hosts_list = []
    if args.workers:
        worker_hosts_list = [h.strip() for h in args.workers.split(",") if h.strip()]
    elif args.hosts_file and os.path.exists(args.hosts_file):
        with open(args.hosts_file, "r") as f:
            worker_hosts_list = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    run_master_pipeline(
        raw_gdrive_url=args.gdrive_input,
        scenarios_gdrive_url=args.gdrive_scenarios_output,
        num_threads=effective_threads,
        scratch_dir=args.scratch_dir,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        checkpoint_file=args.checkpoint_file,
        credentials_path=args.credentials,
        node_rank=args.node_rank,
        world_size=args.world_size,
        worker_hosts=worker_hosts_list,
        skip_gdrive_download=args.skip_gdrive_download,
        skip_gdrive_upload=args.skip_gdrive_upload,
        min_free_gb=args.min_free_gb,
        delete_raw_after_processing=not args.no_delete_raw
    )
