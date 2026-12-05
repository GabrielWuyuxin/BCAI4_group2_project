"""Export the six Excel workbooks to the CSV layout used by the final models."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def export(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for task in ('Paintings', 'Quotes'):
        for modality in ('Behaviour', 'Heart', 'Pupil'):
            source, = (ROOT / 'data').glob(f'{task}{modality}*.xlsx')
            # Retain both header rows in PaintingsBehaviour: the model reader
            # intentionally uses header=1 for that table.
            frame = pd.read_excel(source, header=None)
            frame.to_csv(destination/f'{task}{modality}.csv', index=False, header=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data_preprocessing/processed_data/source_tables')
    export(parser.parse_args().output_dir)
