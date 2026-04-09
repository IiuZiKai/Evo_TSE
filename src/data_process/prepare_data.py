#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data preparation script: Generate new data structure and spk_group.json from scp files and spk_group.json

Functions:
1. Create aux, noisy, label three subfolders
2. Copy audio files from aux.scp, mix.scp, ref.scp to corresponding folders, rename to key.wav
3. Generate new spk_group.json with format: spk_id: {aux: {uid: path}, mix: [key1, key2, ...]}
"""

import os
import json
import shutil
import random
import argparse
from pathlib import Path


def load_scp(scp_path):
    """
    Load scp file, return dict {key: path}

    Args:
        scp_path: Path to scp file

    Returns:
        dict: {key: path}
    """
    scp_dict = {}
    with open(scp_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)  # Only split at first space
            if len(parts) >= 2:
                key = parts[0]
                path = parts[1]
                scp_dict[key] = path
    return scp_dict


def copy_audio_files(scp_dict, output_dir, file_type):
    """
    Copy audio files to output directory, rename to key.wav

    Args:
        scp_dict: {key: path} dict
        output_dir: Output directory
        file_type: File type name (for logging)

    Returns:
        dict: {key: new_path} dict, records copied paths
    """
    os.makedirs(output_dir, exist_ok=True)
    copied_files = {}

    print(f"\nProcessing {file_type} files...")
    for key, src_path in scp_dict.items():
        if not os.path.exists(src_path):
            print(f"  Warning: Source file does not exist {src_path} (key: {key})")
            continue

        dst_path = os.path.join(output_dir, f"{key}.wav")
        try:
            shutil.copy2(src_path, dst_path)
            copied_files[key] = dst_path
        except Exception as e:
            print(f"  Error: Failed to copy file {src_path} -> {dst_path}: {e}")

    print(f"  Successfully copied {len(copied_files)}/{len(scp_dict)} files to {output_dir}")
    return copied_files


def generate_new_spk_group_json(old_spk_group, aux_scp_dict, aux_dir, output_json_path):
    """
    Generate new spk_group.json

    Logic:
    1. For each speaker, randomly select one mix key from original spk_group.json
    2. Remove this key from the mix list
    3. Find the corresponding enrollment audio in aux.scp based on this key
    4. Fill in the key and path in new spk_group.json (using copied paths)

    Args:
        old_spk_group: Original spk_group.json content {spk_id: [key1, key2, ...]}
        aux_scp_dict: aux.scp dict {key: path}
        aux_dir: aux directory path (for generating copied paths)
        output_json_path: Output JSON file path
    """
    new_spk_group = {}

    print("\nGenerating new spk_group.json...")

    for spk_id, mix_keys in old_spk_group.items():
        if not mix_keys:
            print(f"  Warning: Speaker {spk_id} has no mix keys, skipping")
            continue

        aux_key = random.choice(mix_keys)

        remaining_mix_keys = [k for k in mix_keys if k != aux_key]


        if aux_key not in aux_scp_dict:
            print(f"  Warning: aux key {aux_key} not in aux.scp, skipping speaker {spk_id}")
            continue


        aux_path = os.path.join(aux_dir, f"{aux_key}.wav")
        aux_path = os.path.abspath(aux_path)


        new_spk_group[spk_id] = {
            "aux": {
                "uid": aux_key,
                "path": aux_path
            },
            "mix": remaining_mix_keys
        }

        print(f"  Speaker {spk_id}: aux={aux_key}, mix count={len(remaining_mix_keys)}")



    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(new_spk_group, f, indent=2, ensure_ascii=False)

    print(f"✓ Successfully generated {output_json_path}")
    print(f"  Total speakers processed: {len(new_spk_group)}")

    return new_spk_group


def main(input_dir, output_dir=None):
    """
    Main function

    Args:
        input_dir: Input folder path, contains aux.scp, mix.scp, ref.scp, spk_group.json
        output_dir: Output folder path, if None then use input_dir
    """
    input_dir = Path(input_dir).resolve()

    if output_dir is None:
        output_dir = input_dir
    else:
        output_dir = Path(output_dir).resolve()


    aux_scp_path = input_dir / "aux.scp"
    mix_scp_path = input_dir / "mix.scp"
    ref_scp_path = input_dir / "ref.scp"
    spk_group_json_path = input_dir / "spk_group.json"

    required_files = {
        "aux.scp": aux_scp_path,
        "mix.scp": mix_scp_path,
        "ref.scp": ref_scp_path,
        "spk_group.json": spk_group_json_path
    }

    print("=" * 60)
    print("Data Preparation Script")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print()


    missing_files = []
    for name, path in required_files.items():
        if not path.exists():
            missing_files.append(name)
        else:
            print(f"✓ Found {name}")

    if missing_files:
        print(f"\nError: Missing required files: {', '.join(missing_files)}")
        return


    aux_scp_dict = load_scp(aux_scp_path)
    mix_scp_dict = load_scp(mix_scp_path)
    ref_scp_dict = load_scp(ref_scp_path)

    print("\nLoading spk_group.json...")
    with open(spk_group_json_path, 'r', encoding='utf-8') as f:
        old_spk_group = json.load(f)
    print(f"  Number of speakers: {len(old_spk_group)}")


    os.makedirs(output_dir, exist_ok=True)


    aux_dir = output_dir / "aux"
    noisy_dir = output_dir / "noisy"
    label_dir = output_dir / "label"

    copy_audio_files(aux_scp_dict, aux_dir, "aux")
    copy_audio_files(mix_scp_dict, noisy_dir, "mix (noisy)")
    copy_audio_files(ref_scp_dict, label_dir, "ref (label)")


    new_spk_group_json_path = output_dir / "spk_group.json"
    generate_new_spk_group_json(old_spk_group, aux_scp_dict, str(aux_dir), new_spk_group_json_path)

    print("\n" + "=" * 60)
    print("Processing Complete!")
    print("=" * 60)
    print(f"Output directory structure:")
    print(f"  {output_dir}/")
    print(f"    ├── aux/        (enrollment audio)")
    print(f"    ├── noisy/      (mixed audio)")
    print(f"    ├── label/      (target audio)")
    print(f"    └── spk_group.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data preparation script: Generate new data structure and spk_group.json from scp files and spk_group.json")
    parser.add_argument("input_dir", type=str, help="Input folder path, contains aux.scp, mix.scp, ref.scp, spk_group.json")
    parser.add_argument("--output_dir", type=str, default=None, help="Output folder path (optional, default is input folder)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (optional)")

    args = parser.parse_args()


    if args.seed is not None:
        random.seed(args.seed)


    main(args.input_dir, args.output_dir)
