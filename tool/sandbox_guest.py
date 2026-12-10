"""Trusted subprocess harness. Run only inside the Bubblewrap backend."""
import contextlib
import ctypes
import errno
import io
import json
import os
import resource
import sys

# Explicit trusted file; -I omits the working directory from sys.path.
codec = {}
exec(compile(open("/codec.py").read(), "/codec.py", "exec"), codec)
encode = codec["encode"]

# Limits are hard as well as soft so candidate code cannot raise them.
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2,) * 2)
resource.setrlimit(resource.RLIMIT_NOFILE, (32,) * 2)
resource.setrlimit(resource.RLIMIT_NPROC, (1,) * 2)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

# Kernel-enforced fork/exec/socket restrictions. The namespace/mount boundary is
# supplied by Bubblewrap; this filter is additional defense and a process bound.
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
ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
if not ctx:
    raise RuntimeError('seccomp init failed')
try:
    for name in ('fork', 'vfork', 'clone', 'clone3', 'execve', 'execveat', 'socket', 'socketpair',
                 'unshare', 'setns', 'mount', 'umount2', 'ptrace', 'process_vm_readv', 'process_vm_writev',
                 'bpf', 'perf_event_open', 'userfaultfd', 'keyctl', 'add_key', 'request_key',
                 'io_uring_setup', 'io_uring_enter', 'io_uring_register'):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0) != 0:
            raise RuntimeError('seccomp rule failed')
    if lib.seccomp_load(ctx) != 0:
        raise RuntimeError('seccomp load failed')
finally:
    lib.seccomp_release(ctx)

# -I deliberately excludes cwd. Add only the fixed read-only support directory;
# /tmp, the host task directory and the rest of the pack remain unimportable.
if os.path.isfile('/task/context.py'):
    sys.path.insert(0, '/task')

sys.stderr.write('LAB_SANDBOX_READY\n');sys.stderr.flush()

# No expected result or complete test suite enters this process.
payload = json.loads(sys.stdin.buffer.read(120_001))
args, kwargs = payload.get('args', []), payload.get('kwargs', {})
namespace = {'__name__': 'candidate'}
# Redirect ordinary prints to /dev/null. Direct fd writes are separately bounded
# by the supervisor and invalidate the JSON protocol if they add extra content.
with open('/dev/null', 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    try:
        exec(compile(payload['code'], '<candidate>', 'exec'), namespace)
        value = namespace[payload['function']](*args, **kwargs)
        answer = {'status': 'returned', 'value': encode(value), 'args_after': encode(args), 'kwargs_after': encode(kwargs)}
        encoded = json.dumps(answer, allow_nan=False, separators=(',', ':'))
    except BaseException as exc:
        encoded = json.dumps({'status': 'exception', 'exception': type(exc).__name__,
                              'args_after': encode(args), 'kwargs_after': encode(kwargs)}, allow_nan=False)
sys.stdout.write(encoded)
