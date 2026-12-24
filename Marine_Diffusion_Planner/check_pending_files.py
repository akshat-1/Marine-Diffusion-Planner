#!/usr/bin/env python3
"""
Checkpoint & Pending Raw Files Auditor (check_pending_files.py)

Compares raw AIS files against the permanent pipeline checkpoint file (pipeline_checkpoint.json).
Identifies which raw files have already been processed into scenarios and which files are still pending.
"""

import os
import sys
import json
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT = os.path.join(SCRIPT_DIR, "pipeline_checkpoint.json")

def load_checkpoint_completed(checkpoint_path: str) -> set:
    if not os.path.exists(checkpoint_path):
        return set()
    try:
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            completed = data.get("completed_file_names") or list(data.get("completed_files", {}).keys())
            return set(completed)
    except Exception as e:
        print(f"⚠️ Error reading checkpoint file '{checkpoint_path}': {e}", file=sys.stderr)
        return set()

def main():
    parser = argparse.ArgumentParser(description="Check completed vs pending raw AIS files using permanent pipeline checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help=f"Path to pipeline checkpoint JSON (default: {DEFAULT_CHECKPOINT})")
    parser.add_argument("--raw-dir", type=str, default=None, help="Local or scratch raw AIS directory to audit")
    parser.add_argument("--file-list", type=str, default=None, help="Text file containing list of raw file names (one per line)")
    parser.add_argument("--output-pending", type=str, default=None, help="Optional output text file path to write remaining pending file names")

    args = parser.parse_args()

    completed_set = load_checkpoint_completed(args.checkpoint)

    all_files = []
    if args.file_list and os.path.exists(args.file_list):
        with open(args.file_list, 'r', encoding='utf-8') as f:
            all_files = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    elif args.raw_dir and os.path.exists(args.raw_dir):
        valid_exts = ('.csv', '.csv.zst', '.zst', '.gz', '.zip')
        all_files = [
            f for f in os.listdir(args.raw_dir)
            if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(args.raw_dir, f))
        ]
        all_files.sort()
    else:
        # Check current directory
        valid_exts = ('.csv', '.csv.zst', '.zst', '.gz', '.zip')
        all_files = [
            f for f in os.listdir('.')
            if f.lower().endswith(valid_exts) and os.path.isfile(f)
        ]

    pending_files = [f for f in all_files if f not in completed_set]

    print("=========================================================================")
    print("📋 AIS DATASET CHECKPOINT AUDIT REPORT")
    print("=========================================================================")
    print(f"Checkpoint File:        {args.checkpoint}")
    print(f"Total Completed in Meta: {len(completed_set)}")
    print(f"Files Evaluated:        {len(all_files)}")
    print(f"Completed Files Count:  {len(all_files) - len(pending_files)}")
    print(f"Pending Files Remaining:{len(pending_files)}")
    print("=========================================================================")

    if pending_files:
        print("\n⏳ Remaining Pending Raw Files:")
        for idx, pf in enumerate(pending_files, 1):
            print(f"   [{idx}] {pf}")
    else:
        print("\n🎉 All evaluated raw AIS files have been successfully processed!")

    if args.output_pending:
        with open(args.output_pending, 'w', encoding='utf-8') as f:
            for pf in pending_files:
                f.write(f"{pf}\n")
        print(f"\n💾 Saved {len(pending_files)} pending file names to: {args.output_pending}")

if __name__ == "__main__":
    main()
