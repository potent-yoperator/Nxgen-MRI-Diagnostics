###############################
# Citations and attributions

# This code was AI generated to run all the 
# files and make sure there were no runtime 
# errors and outputs were consistent.
###############################

"""Run selected MRI notebooks in independent kernels; save outputs and CSV."""
import argparse
import csv
from pathlib import Path
import re
import time
import traceback

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = [
    'P1/BRISC_MRI_data_parsing.ipynb',
    'P1/DINO_SVM_4classifier.ipynb',
    'P1/DINO_MLP_4classifier.ipynb',
    'P1/EfficientNetB3_MLP_Binary.ipynb',
    'P1/SA-TransUNet_segmentation.ipynb',
    'P1/LLM_Setup.ipynb',
    'P2/P2_DINO_SVM_4rotation.ipynb',
    'P2/P2_DINO_SVM_4rotation_and_gamma_20deg_rot.ipynb',
    'P2/P2_DINO_SVM_4_translation_experiment.ipynb',
    'P2/P2_DINO_SVM_4FINAL_IMPLEMENTATION_rotation_20deg.ipynb',
    'P3/geometric_properties.ipynb',
    'P3/uncertainty_vs_iou.ipynb',
    'P3/report_generator.ipynb',
    # 'P1/app.ipynb',  # Interactive server: test separately.
]


def test_notebooks(base_dir=None, notebooks=None, quick_run=True, timeout=3600,
                   kernel_name='python3', output_dir=None):
    base_dir = Path(base_dir or Path(__file__).resolve().parent).resolve()
    notebooks = list(NOTEBOOKS if notebooks is None else notebooks)
    output_dir = Path(output_dir or base_dir / 'test_results').resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {name: {'Status': 'NOT RUN', 'Mode': '', 'Seconds': '', 'Error': ''}
               for name in notebooks}

    def save_summary():
        with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['Notebook', 'Status', 'Mode', 'Seconds', 'Error'])
            writer.writeheader()
            for name, result in results.items():
                writer.writerow({'Notebook': name, **result})

    save_summary()
    for filename in notebooks:
        print(f'\nRunning {filename}', flush=True)
        start = time.perf_counter()
        nb = None
        status, error, mode = 'FAILED', '', 'FULL'
        interrupted = False
        save_path = output_dir / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path = base_dir / filename
            nb = nbformat.read(path, as_version=4)
            for cell in nb.cells:
                if cell.cell_type != 'code':
                    continue
                cell.outputs = []
                cell.execution_count = None
                if quick_run and filename.startswith('P2/'):
                    cell.source, count = re.subn(r'(?m)^(\s*QUICK_RUN\s*=\s*)False\b', r'\g<1>True', cell.source)
                    if count:
                        mode = 'QUICK'
            NotebookClient(nb, timeout=timeout, kernel_name=kernel_name,
                           resources={'metadata': {'path': str(path.parent)}}).execute()
            status = 'PASSED'
        except KeyboardInterrupt:
            status, error, interrupted = 'INTERRUPTED', 'KeyboardInterrupt', True
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            save_path.with_suffix('.log').write_text(traceback.format_exc(), encoding='utf-8')
        finally:
            if nb is not None:
                try:
                    nbformat.write(nb, save_path)
                except Exception as exc:
                    error += f'\nCould not save notebook: {exc}'
                    if status == 'PASSED':
                        status = 'FAILED'
            results[filename] = {'Status': status, 'Mode': mode,
                                 'Seconds': round(time.perf_counter()-start, 2), 'Error': error}
            save_summary()
            print(f'{status} ({results[filename]["Seconds"]} s)', flush=True)
        if interrupted:
            break
    print(f'\nSummary: {output_dir / "summary.csv"}')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--parts', nargs='+', choices=['P1', 'P2', 'P3'], default=['P1', 'P2', 'P3'])
    parser.add_argument('--notebooks', nargs='+', help='Explicit repository-relative notebook paths')
    parser.add_argument('--full', action='store_true', help='Do not enable P2 quick mode')
    parser.add_argument('--timeout', type=int, default=3600, help='Per-cell timeout in seconds')
    parser.add_argument('--kernel', default='python3')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    selected = args.notebooks or [n for n in NOTEBOOKS if n.split('/')[0] in args.parts]
    results = test_notebooks(args.base_dir, selected, not args.full, args.timeout, args.kernel, args.output_dir)
    raise SystemExit(0 if all(x['Status'] == 'PASSED' for x in results.values()) else 1)
