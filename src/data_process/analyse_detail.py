import json
import pandas as pd
import numpy as np
from pathlib import Path
import os
import argparse
from typing import Dict, List, Tuple, Any
from natsort import index_natsorted
def parse_json_file(file_path: Path) -> Dict[str, Tuple[float, float, float]]:
    """
    Parse JSON file and extract sisdr data

    Args:
        file_path: Path to JSON file

    Returns:
        Dict: {audio_id: (smix, sest, sinfer)}
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    parsed_data = {}
    for audio_id, values in data.items():
        if len(values) >= 3:
            smix = values[0] if values[0] is not None else np.nan
            sest = values[1] if values[1] is not None else np.nan
            sinfer = values[2] if values[2] is not None else np.nan
            parsed_data[audio_id] = (smix, sest, sinfer)

    print(f"Parsed {len(parsed_data)} records from {file_path.name}")
    return parsed_data

def calculate_experiment_statistics(json_files_data: Dict[str, Dict[str, Tuple]]):
    """
    Calculate statistics for each experiment

    Args:
        json_files_data: Data from all JSON files {filename: {audio_id: (smix, sest, sinfer)}}

    Returns:
        pd.DataFrame: Statistics for each experiment
        Dict: Detailed data for each experiment
    """
    experiment_stats = []
    experiment_detailed_data = {}

    for filename, data in json_files_data.items():
        # Filter data with interfering speaker (sinfer is not null)
        valid_data = []
        for audio_id, (smix, sest, sinfer) in data.items():
            if not np.isnan(sinfer):
                sisdri = sest - smix  # sisdri = sest - smix
                correct_extraction = sest > sinfer
                valid_data.append({
                    'audio_id': audio_id,
                    'smix': smix,
                    'sest': sest,
                    'sinfer': sinfer,
                    'sisdri': sisdri,
                    'correct_extraction': correct_extraction
                })

        if valid_data:
            df = pd.DataFrame(valid_data)
            experiment_detailed_data[filename] = df

            # Calculate statistics for this experiment
            # Statistics for all samples
            total_samples = len(df)
            correct_samples = df['correct_extraction'].sum()
            correct_prob = correct_samples / total_samples

            # Statistics after excluding incorrect extraction samples
            correct_df = df[df['correct_extraction'] == True]
            if len(correct_df) > 0:
                sest_correct_only = correct_df['sest'].mean()
                sisdri_correct_only = correct_df['sisdri'].mean()
            else:
                sest_correct_only = np.nan
                sisdri_correct_only = np.nan

            # New: Correct classification rate (sest>1)
            correct_classification = df['sest'] > 1
            correct_classification_count = correct_classification.sum()
            correct_classification_rate = correct_classification_count / total_samples

            # New: Average sisdri under correct classification
            correct_classification_df = df[correct_classification]
            if len(correct_classification_df) > 0:
                sisdri_correct_classification = correct_classification_df['sisdri'].mean()
            else:
                sisdri_correct_classification = np.nan

            stats = {
                'experiment': filename,
                'mean_sisdri': df['sisdri'].mean(),
                'mean_sest': df['sest'].mean(),
                'mean_sinfer': df['sinfer'].mean(),
                'correct_extraction_prob': correct_prob,
                'total_samples': total_samples,
                'correct_extraction_count': correct_samples,
                # New metrics
                'correct_extraction_mean_sest': sest_correct_only,
                'correct_extraction_mean_sisdri': sisdri_correct_only,
                # New: Correct classification rate related metrics
                'correct_classification_count': correct_classification_count,
                'correct_classification_rate': correct_classification_rate,
                'correct_classification_mean_sisdri': sisdri_correct_classification
            }
            experiment_stats.append(stats)
        else:
            print(f"Warning: {filename} has no data with interfering speaker")

    if not experiment_stats:
        print("Warning: No data with interfering speaker found")
        return None, None

    stats_df = pd.DataFrame(experiment_stats)

    # Use index_natsorted then iloc to reorder
    order = index_natsorted(stats_df["experiment"])
    stats_df = stats_df.iloc[order].reset_index(drop=True)
    return stats_df, experiment_detailed_data

def generate_sorted_csvs(data: Dict[str, Tuple], output_dir: Path, filename: str):
    """
    Generate sorted CSV file for a single JSON file

    Args:
        data: Audio data {audio_id: (smix, sest, sinfer)}
        output_dir: Output directory
        filename: Original JSON filename
    """
    # Filter data with interfering speaker
    valid_data = []
    for audio_id, (smix, sest, sinfer) in data.items():
        if not np.isnan(sinfer):
            sisdri = sest - smix  # sisdri = sest - smix
            correct_extraction = sest > sinfer
            valid_data.append({
                'audio_id': audio_id,
                'smix': smix,
                'sest': sest,
                'sinfer': sinfer,
                'sisdri': sisdri,
                'correct_extraction': correct_extraction
            })

    if not valid_data:
        print(f"Warning: {filename} has no data with interfering speaker")
        return

    df = pd.DataFrame(valid_data)

    # CSV sorted by sinfer descending
    df_sorted_sinfer = df.sort_values('sinfer', ascending=False)
    sinfer_csv_path = output_dir / f"{Path(filename).stem}_by_sinfer.csv"
    df_sorted_sinfer.to_csv(sinfer_csv_path, index=False, encoding='utf-8-sig')

    # CSV sorted by sest descending
    df_sorted_sest = df.sort_values('sest', ascending=False)
    sest_csv_path = output_dir / f"{Path(filename).stem}_by_sest.csv"
    df_sorted_sest.to_csv(sest_csv_path, index=False, encoding='utf-8-sig')

    # New: CSV sorted by sisdri descending
    df_sorted_sisdri = df.sort_values('sisdri', ascending=False)
    sisdri_csv_path = output_dir / f"{Path(filename).stem}_by_sisdri.csv"
    df_sorted_sisdri.to_csv(sisdri_csv_path, index=False, encoding='utf-8-sig')

    print(f"Generated sorted CSV files for {filename}:")
    print(f"  - {sinfer_csv_path.name} ({len(df_sorted_sinfer)} rows)")
    print(f"  - {sest_csv_path.name} ({len(df_sorted_sest)} rows)")
    print(f"  - {sisdri_csv_path.name} ({len(df_sorted_sisdri)} rows)")

def analyze_log_folder(log_folder: str, output_dir: str = None):
    """
    Analyze all JSON files in the log folder

    Args:
        log_folder: Path to log folder
        output_dir: Path to output directory
    """
    log_path = Path(log_folder)

    if not output_dir:
        output_dir = log_path / "analysis_results"
    else:
        output_dir = Path(output_dir)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all JSON files
    json_files = list(log_path.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {log_folder}")
        return

    print(f"Found {len(json_files)} JSON files")

    # Parse all JSON files
    json_files_data = {}
    for json_file in json_files:
        try:
            data = parse_json_file(json_file)
            json_files_data[json_file.name] = data
        except Exception as e:
            print(f"Error parsing file {json_file}: {e}")

    # Calculate statistics for each experiment
    stats_df, detailed_data = calculate_experiment_statistics(json_files_data)

    if stats_df is None:
        print("No valid data to analyze")
        return

    # Save global statistics to CSV (one row per experiment)
    csv_output_path = output_dir / "experiment_statistics.csv"
    stats_df.to_csv(csv_output_path, index=False, encoding='utf-8-sig')

    # Output statistics
    print("\n=== Experiment Statistics ===")
    for _, row in stats_df.iterrows():
        print(f"\nExperiment: {row['experiment']}")
        print(f"  Mean sisdri (sest - smix): {row['mean_sisdri']:.4f}")
        print(f"  Mean sest: {row['mean_sest']:.4f}")
        print(f"  Mean sinfer: {row['mean_sinfer']:.4f}")
        print(f"  Correct extraction prob (sest > sinfer): {row['correct_extraction_prob']:.4f} ({row['correct_extraction_prob']*100:.2f}%)")
        print(f"  Total samples: {row['total_samples']}")
        print(f"  Correct extraction count: {row['correct_extraction_count']}")
        print(f"  Correct extraction mean sest: {row['correct_extraction_mean_sest']:.4f}")
        print(f"  Correct extraction mean sisdri: {row['correct_extraction_mean_sisdri']:.4f}")
        print(f"  Correct classification count (sest > 1): {row['correct_classification_count']}")
        print(f"  Correct classification rate (sest > 1): {row['correct_classification_rate']:.4f} ({row['correct_classification_rate']*100:.2f}%)")
        print(f"  Correct classification mean sisdri: {row['correct_classification_mean_sisdri']:.4f}")

    print(f"\nStatistics saved to: {csv_output_path}")

    # Generate sorted CSV for each JSON file
    print("\n=== Generate Sorted CSV Files ===")
    sorted_csvs_dir = output_dir / "sorted_csvs"
    sorted_csvs_dir.mkdir(exist_ok=True)

    for filename, data in json_files_data.items():
        generate_sorted_csvs(data, sorted_csvs_dir, filename)

    # Generate summary report
    generate_summary_report(stats_df, detailed_data, output_dir)

    return stats_df, detailed_data

def generate_summary_report(stats_df: pd.DataFrame, detailed_data: Dict, output_dir: Path):
    """
    Generate summary report
    """
    report_path = output_dir / "analysis_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== Speech Separation Performance Analysis Report ===\n\n")

        f.write("1. Experiment Overview\n")
        f.write(f"Number of experiments analyzed: {len(stats_df)}\n")
        f.write(f"Total samples: {stats_df['total_samples'].sum()}\n")
        f.write(f"Total correct extractions: {stats_df['correct_extraction_count'].sum()}\n")
        f.write(f"Overall correct extraction probability: {stats_df['correct_extraction_count'].sum()/stats_df['total_samples'].sum():.4f}\n\n")

        f.write("2. Detailed Statistics for Each Experiment\n")
        f.write("Experiment Name\t\tMean Sisdri\tMean Sest\tMean Sinfer\tCorrect Extraction Prob\tCorrect Extraction Sest\tCorrect Extraction Sisdri\tClassification Rate\tClassification Sisdri\tSample Count\n")
        f.write("-" * 150 + "\n")

        for _, row in stats_df.iterrows():
            f.write(f"{row['experiment']}\t{row['mean_sisdri']:.4f}\t\t{row['mean_sest']:.4f}\t\t{row['mean_sinfer']:.4f}\t\t"
                   f"{row['correct_extraction_prob']:.4f}\t\t{row['correct_extraction_mean_sest']:.4f}\t\t{row['correct_extraction_mean_sisdri']:.4f}\t\t"
                   f"{row['correct_classification_rate']:.4f}\t\t{row['correct_classification_mean_sisdri']:.4f}\t\t{row['total_samples']}\n")

        f.write(f"\n3. Overall Performance Statistics\n")
        f.write(f"Mean sisdri range: [{stats_df['mean_sisdri'].min():.2f}, {stats_df['mean_sisdri'].max():.2f}]\n")
        f.write(f"Mean sest range: [{stats_df['mean_sest'].min():.2f}, {stats_df['mean_sest'].max():.2f}]\n")
        f.write(f"Mean sinfer range: [{stats_df['mean_sinfer'].min():.2f}, {stats_df['mean_sinfer'].max():.2f}]\n")
        f.write(f"Correct extraction probability range: [{stats_df['correct_extraction_prob'].min():.2f}, {stats_df['correct_extraction_prob'].max():.2f}]\n")
        f.write(f"Correct extraction mean sest range: [{stats_df['correct_extraction_mean_sest'].min():.2f}, {stats_df['correct_extraction_mean_sest'].max():.2f}]\n")
        f.write(f"Correct extraction mean sisdri range: [{stats_df['correct_extraction_mean_sisdri'].min():.2f}, {stats_df['correct_extraction_mean_sisdri'].max():.2f}]\n")
        f.write(f"Correct classification rate (sest>1) range: [{stats_df['correct_classification_rate'].min():.2f}, {stats_df['correct_classification_rate'].max():.2f}]\n")
        f.write(f"Correct classification mean sisdri range: [{stats_df['correct_classification_mean_sisdri'].min():.2f}, {stats_df['correct_classification_mean_sisdri'].max():.2f}]\n")

        f.write(f"\n4. Best Performing Experiments\n")
        best_sisdri = stats_df.loc[stats_df['mean_sisdri'].idxmax()]
        best_sest = stats_df.loc[stats_df['mean_sest'].idxmax()]
        best_prob = stats_df.loc[stats_df['correct_extraction_prob'].idxmax()]
        best_correct_sest = stats_df.loc[stats_df['correct_extraction_mean_sest'].idxmax()]
        best_correct_sisdri = stats_df.loc[stats_df['correct_extraction_mean_sisdri'].idxmax()]
        best_classification_rate = stats_df.loc[stats_df['correct_classification_rate'].idxmax()]
        best_classification_sisdri = stats_df.loc[stats_df['correct_classification_mean_sisdri'].idxmax()]

        f.write(f"Best sisdri: {best_sisdri['experiment']} ({best_sisdri['mean_sisdri']:.4f})\n")
        f.write(f"Best sest: {best_sest['experiment']} ({best_sest['mean_sest']:.4f})\n")
        f.write(f"Best accuracy: {best_prob['experiment']} ({best_prob['correct_extraction_prob']:.4f})\n")
        f.write(f"Best correct extraction sest: {best_correct_sest['experiment']} ({best_correct_sest['correct_extraction_mean_sest']:.4f})\n")
        f.write(f"Best correct extraction sisdri: {best_correct_sisdri['experiment']} ({best_correct_sisdri['correct_extraction_mean_sisdri']:.4f})\n")
        f.write(f"Best correct classification rate (sest>1): {best_classification_rate['experiment']} ({best_classification_rate['correct_classification_rate']:.4f})\n")
        f.write(f"Best correct classification sisdri: {best_classification_sisdri['experiment']} ({best_classification_sisdri['correct_classification_mean_sisdri']:.4f})\n")

        f.write(f"\n5. Correct Extraction Sample Analysis\n")
        total_correct_samples = stats_df['correct_extraction_count'].sum()
        total_samples = stats_df['total_samples'].sum()
        f.write(f"Overall correct extraction rate: {total_correct_samples}/{total_samples} ({total_correct_samples/total_samples*100:.2f}%)\n")

        # Calculate overall average for correct extraction samples
        all_correct_data = []
        for df in detailed_data.values():
            correct_df = df[df['correct_extraction'] == True]
            all_correct_data.extend(correct_df[['sest', 'sisdri']].to_dict('records'))

        if all_correct_data:
            all_correct_df = pd.DataFrame(all_correct_data)
            f.write(f"All correct extraction samples mean sest: {all_correct_df['sest'].mean():.4f}\n")
            f.write(f"All correct extraction samples mean sisdri: {all_correct_df['sisdri'].mean():.4f}\n")

        f.write(f"\n6. Correct Classification Sample Analysis (sest>1)\n")
        total_correct_classification = stats_df['correct_classification_count'].sum()
        f.write(f"Overall correct classification count (sest>1): {total_correct_classification}/{total_samples} ({total_correct_classification/total_samples*100:.2f}%)\n")

        # Calculate overall average sisdri for correct classification samples
        all_correct_classification_data = []
        for df in detailed_data.values():
            correct_classification_df = df[df['sest'] > 1]
            all_correct_classification_data.extend(correct_classification_df[['sisdri']].to_dict('records'))

        if all_correct_classification_data:
            all_correct_classification_df = pd.DataFrame(all_correct_classification_data)
            f.write(f"All correct classification samples mean sisdri: {all_correct_classification_df['sisdri'].mean():.4f}\n")

    print(f"Analysis report saved to: {report_path}")

def main():
    """
    Main function: Command line interface
    """
    parser = argparse.ArgumentParser(description='Analyze speech separation performance logs')
    parser.add_argument('log_folder', help='Path to log folder')
    parser.add_argument('--output_dir', help='Path to output directory', default=None)

    args = parser.parse_args()

    if not os.path.exists(args.log_folder):
        print(f"Error: Directory {args.log_folder} does not exist")
        return

    analyze_log_folder(args.log_folder, args.output_dir)

# Directly call function
def quick_analyze(log_folder: str, output_dir: str = None):
    """
    Quick analysis function

    Args:
        log_folder: Path to log folder
        output_dir: Path to output directory
    """
    # import pdb;pdb.set_trace()
    return analyze_log_folder(log_folder, output_dir)

if __name__ == "__main__":
    import sys
    logdir = sys.argv[1]

    # Use method 2: direct call
    log_folder = os.path.join(logdir,"log")
    output_dir = os.path.join(logdir,"log_csv")
    os.makedirs(output_dir,exist_ok=True)
    # import pdb;pdb.set_trace()
    stats, df = quick_analyze(log_folder, output_dir)

    # If running directly, use command line arguments
    # main()
