"""Network-free CPU tensor execution, separate from API client/server/GPU workers."""
import argparse
import hashlib
import json
import os
import re
import struct
import selectors
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .core import atomic_json, digest


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


GUEST = Path(__file__).with_name('programmer_guest.py').resolve()
LIMITS = {'wall_seconds': 150, 'cpu_seconds': 110, 'address_space_bytes': 12 * 1024**3,
          'output_bytes': 64 * 1024, 'work_bytes': 512 * 1024**2, 'file_bytes': 32 * 1024**2}


TAG = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$')


def _layout(directory):
    """Tensor names -> (shape, dtype) from a safetensors header, without loading data."""
    with open(Path(directory) / 'adapter_model.safetensors', 'rb') as handle:
        size = struct.unpack('<Q', handle.read(8))[0]
        if size > 16 * 1024**2:
            raise ValueError('Invalid safetensors header')
        header = json.loads(handle.read(size))
    header.pop('__metadata__', None)
    return {name: (tuple(info['shape']), info['dtype']) for name, info in header.items()}


def check_references(adapter, references, labels=None):
    """Read-only reference adapters must match the target adapter's tensor names/shapes/dtypes exactly."""
    references = dict(references or {})
    if labels is not None and set(labels) != set(references):
        raise ValueError('Reference labels must name exactly the mounted reference tags')
    if not references:
        return {}
    target = _layout(adapter)
    adapter_root = Path(adapter).resolve()
    receipt = {}
    for tag, directory in sorted(references.items()):
        root = Path(directory).resolve()
        if not TAG.match(tag) or root == adapter_root:
            raise ValueError('Invalid reference tag or reference equals the edit target')
        if not all((root / name).is_file() for name in ('adapter_model.safetensors', 'adapter_config.json')):
            raise ValueError('Reference adapter files are missing')
        if _layout(root) != target:
            raise ValueError(f'Reference {tag} does not match the target adapter tensor layout')
        receipt[tag] = {'path': str(root), 'adapter_sha256': file_hash(root / 'adapter_model.safetensors'),
                        'config_sha256': file_hash(root / 'adapter_config.json')}
    return receipt


def command(program, work, adapter, base, references=None, labels_file=None):
    bwrap = shutil.which('bwrap')
    runtime = Path(sys.prefix).resolve()
    if not bwrap or not (runtime / 'pyvenv.cfg').is_file():
        raise RuntimeError('Bubblewrap and a virtualenv are required; no host execution fallback')
    # Only immutable model files and trusted runtime enter the mount namespace.
    result = [bwrap, '--unshare-all', '--unshare-user', '--die-with-parent', '--new-session',
              '--cap-drop', 'ALL', '--disable-userns', '--clearenv',
              '--setenv', 'HOME', '/tmp', '--setenv', 'CUDA_VISIBLE_DEVICES', '-1',
              '--setenv', 'OMP_NUM_THREADS', '1', '--setenv', 'OPENBLAS_NUM_THREADS', '1',
              '--setenv', 'MKL_NUM_THREADS', '1', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1',
              '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
              '--ro-bind', str(runtime), '/runtime', '--proc', '/proc', '--remount-ro', '/proc',
              '--dev', '/dev', '--remount-ro', '/dev', '--size', str(64 * 1024**2), '--tmpfs', '/tmp',
              '--dir', '/model/base', '--dir', '/model/adapter']
    mounts = [(Path(base), '/model/base', ('*.safetensors', '*.index.json')),
              (Path(adapter), '/model/adapter', ('adapter_model.safetensors', 'adapter_config.json'))]
    for tag, directory in sorted((references or {}).items()):
        # Reference adapters are evidence only: two read-only files each, never writable or exportable.
        result.extend(['--dir', '/model/references/' + tag])
        mounts.append((Path(directory), '/model/references/' + tag, ('adapter_model.safetensors', 'adapter_config.json')))
    if labels_file is not None:
        result.extend(['--ro-bind', str(Path(labels_file).resolve()), '/model/reference-labels.json'])
    for root, guest, names in mounts:
        for pattern in names:
            for path in sorted(root.glob(pattern)):
                filename = path.name
                if path.is_symlink():
                    path = path.resolve()
                result.extend(['--ro-bind', str(path), guest + '/' + filename])
    result.extend(['--ro-bind', str(GUEST), '/kernel.py', '--ro-bind', str(Path(program).resolve()), '/program.py',
                   '--bind', str(Path(work).resolve()), '/work', '--chdir', '/work', '--remount-ro', '/',
                   '/runtime/bin/python', '-I', '-B', '/kernel.py'])
    return result


def run(program, work, adapter, base, references=None, labels_file=None):
    labels = json.loads(Path(labels_file).read_text()) if labels_file is not None else None
    if labels is not None and not isinstance(labels, dict):
        raise ValueError('Reference labels must be a JSON object keyed by tag')
    reference_receipt = check_references(adapter, references, labels if references or labels else None)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(command(program, work, adapter, base, references, labels_file), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}, start_new_session=True)
    selector = selectors.DefaultSelector()
    for stream in (process.stdout, process.stderr):
        os.set_blocking(stream.fileno(), False)
        selector.register(stream, selectors.EVENT_READ)
    output, errors = bytearray(), bytearray()
    started = time.monotonic()
    status = None
    try:
        while selector.get_map():
            if time.monotonic() - started > LIMITS['wall_seconds']:
                status = 'timeout'; break
            if sum(p.lstat().st_size for p in work.rglob('*') if p.is_file()) > LIMITS['work_bytes']:
                status = 'work_limit'; break
            for key, _ in selector.select(.1):
                stream = key.fileobj
                block = os.read(stream.fileno(), 4096)
                if not block:
                    selector.unregister(stream); continue
                (output if stream is process.stdout else errors).extend(block)
                if len(output) + len(errors) > LIMITS['output_bytes']:
                    status = 'output_limit'; break
            if status:
                break
    finally:
        if process.poll() is None:
            try:
                process.wait(timeout=.5 if status is None else .01)
            except subprocess.TimeoutExpired:
                status = status or 'timeout'
                os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        selector.close()
        process.stdout.close(); process.stderr.close()
    stdout = output.decode(errors='replace')
    ready = stdout.startswith('PROGRAMMER_SANDBOX_READY\n')
    return {'status': status or ('completed' if process.returncode == 0 and ready else 'failed'),
            'returncode': process.returncode, 'sandbox_ready': ready, 'stdout': stdout,
            'stderr': errors.decode(errors='replace'), 'elapsed_seconds': round(time.monotonic()-started, 3),
            'program_sha256': digest(Path(program).read_bytes()), 'guest_sha256': digest(GUEST.read_bytes()),
            'limits': LIMITS, 'environment_cleared': True, 'gpu_devices_mounted': False,
            'network_namespace': 'isolated', 'original_files_mounted_read_only': True,
            'references': reference_receipt, 'reference_labels_sha256': digest(Path(labels_file).read_bytes()) if labels_file else None,
            'references_mounted_read_only': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('program', 'work', 'adapter', 'base', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--reference', action='append', default=[], metavar='TAG=PATH',
                   help='Read-only reference LoRA adapter with the target layout; repeatable')
    p.add_argument('--reference-labels', type=Path, help='JSON object: tag -> descriptive label metadata')
    a = p.parse_args()
    references = {}
    for item in a.reference:
        tag, sep, path = item.partition('=')
        if not sep or tag in references:
            raise SystemExit('Use unique --reference TAG=PATH values')
        references[tag] = Path(path)
    result = run(a.program, a.work, a.adapter, a.base, references, a.reference_labels)
    atomic_json(a.output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
