"""Read saved posteriors and write them atomically to preserve checkpoints."""
import errno
import os
from pathlib import Path
import pickle
import tempfile

from run_artifacts import artifact_path


def load_posterior_samples(path):
    """Distinguish offline cloud placeholders from genuinely damaged pickles."""
    path = Path(path)
    # SF_DATALESS on macOS: stat reports a size, but no file data is local.
    if getattr(path.stat(), 'st_flags', 0) & 0x40000000:
        raise OSError(errno.ENODATA, 'Saved posterior is a cloud placeholder, not downloaded. '
                      'Download it in Finder, then regenerate the reports.', str(path))
    with path.open('rb') as stream:
        return pickle.load(stream)


def save_posterior_samples(results, output_dir):
    """Replace the final pickle only after the new file is completely written."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = artifact_path(directory/'mcmc_samples.pkl')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=directory,
                                         prefix='.'+destination.name+'.', suffix='.tmp',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(results, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return destination
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass  # Preserve the original write error if cleanup also fails.
