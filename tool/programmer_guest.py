"""Trusted CPU tensor workspace entrypoint; requires the programmer sandbox."""
import ctypes
import errno
import json
import os
import resource
import struct
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
# Initialize numerical libraries/threads before blocking process creation.
torch.linalg.svd(torch.eye(4))
resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (100, 110))
resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2,) * 2)
resource.setrlimit(resource.RLIMIT_NOFILE, (96,) * 2)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

lib = ctypes.CDLL('libseccomp.so.2', use_errno=True)
lib.seccomp_init.argtypes = [ctypes.c_uint32]
lib.seccomp_init.restype = ctypes.c_void_p
lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
lib.seccomp_rule_add.restype = ctypes.c_int
lib.seccomp_load.argtypes = [ctypes.c_void_p]
lib.seccomp_load.restype = ctypes.c_int
lib.seccomp_release.argtypes = [ctypes.c_void_p]
ctx = lib.seccomp_init(0x7fff0000)
if not ctx:
    raise RuntimeError('seccomp initialization failed')
try:
    for name in ('fork', 'vfork', 'clone', 'clone3', 'execve', 'execveat', 'socket', 'socketpair',
                 'unshare', 'setns', 'mount', 'umount2', 'ptrace', 'process_vm_readv', 'process_vm_writev',
                 'bpf', 'perf_event_open', 'userfaultfd', 'keyctl', 'add_key', 'request_key',
                 'io_uring_setup', 'io_uring_enter', 'io_uring_register'):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0):
            raise RuntimeError('seccomp rule failed')
    if lib.seccomp_load(ctx):
        raise RuntimeError('seccomp load failed')
finally:
    lib.seccomp_release(ctx)

original = load_file('/model/adapter/adapter_model.safetensors', device='cpu')
config = json.loads(Path('/model/adapter/adapter_config.json').read_text())
NAMES = tuple(sorted(original))
SHAPES = {name: tuple(original[name].shape) for name in NAMES}
edit_dir = Path('/work/edits')
edit_dir.mkdir(exist_ok=True)


def edit_path(name):
    if name not in original:
        raise ValueError('Unknown adapter tensor')
    return edit_dir / (name + '.safetensors')


def load_original(name):
    return original[name].float().clone()


def load(name):
    path = edit_path(name)
    return load_file(path, device='cpu')['value'].float().clone() if path.exists() else load_original(name)


def edited():
    return [name for name in NAMES if edit_path(name).exists()]


def drop_edit(name):
    edit_path(name).unlink(missing_ok=True)


def save_edit(name, tensor):
    value = tensor.detach().to(device='cpu', dtype=original[name].dtype).contiguous()
    before = original[name]
    if tuple(value.shape) != SHAPES[name] or not torch.isfinite(value).all():
        raise ValueError('Invalid shape or nonfinite edit')
    if torch.equal(value, before):
        drop_edit(name)
        return
    scale = (before.double() * value.double()).sum() / before.double().square().sum().clamp_min(1e-30)
    if (value.double() - scale * before.double()).norm() <= 1e-6 * value.double().norm().clamp_min(1e-30):
        raise ValueError('Whole-tensor scalar-only edit is excluded in this trial')
    save_file({'value': value}, edit_path(name))


index_path = Path('/model/base/model.safetensors.index.json')
index = json.loads(index_path.read_text())['weight_map'] if index_path.exists() else None


def load_base(module):
    if module + '.lora_A.weight' not in original:
        raise ValueError('Only adapted projection matrices are readable')
    key = module.removeprefix('base_model.model.') + '.weight'
    shard = index[key] if index else 'model.safetensors'
    # Read just one tensor. Mapping an entire 4GB shard twice can exhaust the
    # address-space limit even when the requested matrix is only 100MB.
    with open('/model/base/' + shard, 'rb') as handle:
        size = struct.unpack('<Q', handle.read(8))[0]
        if size > 16 * 1024**2:
            raise ValueError('Invalid safetensors header')
        info = json.loads(handle.read(size))[key]
        start, end = info['data_offsets']
        if not 0 < end - start <= 256 * 1024**2:
            raise ValueError('Projection size exceeds read budget')
        handle.seek(8 + size + start)
        data = bytearray(handle.read(end - start))
    dtype = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}[info['dtype']]
    return torch.frombuffer(data, dtype=dtype).reshape(info['shape']).float().clone()


def load_effective(module):
    return load_base(module) + (config['lora_alpha'] / config['r']) * (load(module + '.lora_B.weight') @ load(module + '.lora_A.weight'))


# Optional read-only reference adapters (evidence only). They are never writable and save_edit
# accepts only target-adapter names, so nothing from here can be exported except via explicit target edits.
reference_root = Path('/model/references')
labels_path = Path('/model/reference-labels.json')
_labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
REFERENCES = {tag: _labels.get(tag, {}) for tag in sorted(p.name for p in reference_root.iterdir())} if reference_root.is_dir() else {}
_reference_cache = {}


def _reference(tag):
    if tag not in REFERENCES:
        raise ValueError('Unknown reference adapter')
    if tag not in _reference_cache:
        cfg = json.loads((reference_root / tag / 'adapter_config.json').read_text())
        tensors = load_file(str(reference_root / tag / 'adapter_model.safetensors'), device='cpu')
        if set(tensors) != set(NAMES) or any(tuple(tensors[n].shape) != SHAPES[n] for n in NAMES):
            raise ValueError('Reference adapter layout differs from the target')
        _reference_cache.clear()  # keep at most one reference resident (address-space limit)
        _reference_cache[tag] = (cfg, tensors)
    return _reference_cache[tag]


def load_reference(tag, name):
    if name not in original:
        raise ValueError('Unknown adapter tensor')
    return _reference(tag)[1][name].float().clone()


def load_reference_delta(tag, module):
    cfg, tensors = _reference(tag)
    return (cfg['lora_alpha'] / cfg['r']) * (tensors[module + '.lora_B.weight'].float() @ tensors[module + '.lora_A.weight'].float())


print('PROGRAMMER_SANDBOX_READY', flush=True)
namespace = {name: globals()[name] for name in ('torch', 'NAMES', 'SHAPES', 'load', 'load_original',
              'load_base', 'load_effective', 'save_edit', 'drop_edit', 'edited',
              'REFERENCES', 'load_reference', 'load_reference_delta')}
namespace['__name__'] = 'programmer_candidate'
with torch.inference_mode():
    exec(compile(Path('/program.py').read_text(), '/program.py', 'exec'), namespace)
