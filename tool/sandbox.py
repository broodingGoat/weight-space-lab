"""Fail-closed Bubblewrap subprocess backend; no model dependencies."""
import hashlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import time
import tempfile
from pathlib import Path

from .core import digest
from .value_codec import encode

GUEST = Path(__file__).with_name('sandbox_guest.py').resolve()
LIMITS = {'wall_seconds': 3, 'cpu_seconds_soft': 1, 'cpu_seconds_hard': 2,
          'address_space_bytes': 256*1024**2, 'output_bytes': 64*1024,
          'file_bytes': 1024**2, 'scratch_bytes': 16*1024**2,
          'file_descriptors': 32, 'candidate_children': 0, 'context_bytes': 64*1024}


def context_bytes(source: str | None) -> bytes | None:
    """Validate bounded task support code without executing it on the host."""
    if source is None:
        return None
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Task context must be nonempty Python source text')
    content = source.encode('utf-8')
    if len(content) > LIMITS['context_bytes']:
        raise ValueError('Task context exceeds the 64 KiB limit')
    try:
        compile(content, '/task/context.py', 'exec')
    except (SyntaxError, ValueError) as exc:
        raise ValueError('Task context must be valid Python source') from exc
    return content


class SandboxUnavailable(RuntimeError):
    pass


class Sandbox:
    def __init__(self):
        self.bwrap = shutil.which('bwrap')
        self.python = '/usr/bin/python3'
        self.checked = False
        self.identity = None

    def command(self, context_path: Path | None = None) -> list[str]:
        if not self.bwrap or not Path(self.python).exists():
            raise SandboxUnavailable('Bubblewrap and /usr/bin/python3 required; no host-execution fallback')
        command = [self.bwrap, '--unshare-all', '--unshare-user', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
                '--disable-userns', '--clearenv', '--setenv', 'HOME', '/tmp',
                '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
                '--proc', '/proc', '--remount-ro', '/proc', '--dev', '/dev', '--remount-ro', '/dev',
                '--size', str(LIMITS['scratch_bytes']), '--tmpfs', '/tmp',
                '--ro-bind', str(GUEST), '/runner.py', '--ro-bind', str(GUEST.with_name('value_codec.py')), '/codec.py']
        if context_path is not None:
            # Mount only a host-created snapshot file, never the task directory,
            # caller-supplied host paths, expected results or oracle source.
            command.extend(['--dir', '/task', '--ro-bind', str(context_path), '/task/context.py'])
        command.extend(['--chdir', '/tmp', '--remount-ro', '/', self.python, '-I', '-S', '-B', '/runner.py'])
        return command

    def run(self, code, function, args=None, kwargs=None, *, context_source: str | None = None):
        if not self.checked:
            return {'status': 'infrastructure_error', 'reason': 'sandbox_not_verified'}
        return self._run(code, function, args, kwargs, context_source=context_source)

    def _run(self, code, function, args=None, kwargs=None, *, context_source: str | None = None):
        body = json.dumps({'code': code, 'function': function, 'args': args or [], 'kwargs': kwargs or {}}, allow_nan=False).encode()
        if len(body) > 120_000:
            return {'status': 'infrastructure_error', 'reason': 'payload_too_large'}
        try:
            content = context_bytes(context_source)
        except ValueError as exc:
            return {'status': 'infrastructure_error', 'reason': str(exc)}
        if content is None:
            return self._execute(body)
        # Keep the snapshot alive for the entire subprocess. A fresh directory
        # per invocation also prevents module state leaking between test cases.
        with tempfile.TemporaryDirectory(prefix='weightspace-task-context-') as temporary:
            path = Path(temporary) / 'context.py'
            path.write_bytes(content)
            path.chmod(0o444)
            result = self._execute(body, path)
            result['context_sha256'] = digest(content)
            return result

    def _execute(self, body: bytes, context_path: Path | None = None) -> dict:
        """Supervise the same fail-closed guest with an optional single-file mount."""
        try:
            process = subprocess.Popen(self.command(context_path), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, start_new_session=True,
                                       env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}, close_fds=True)
        except (OSError, SandboxUnavailable) as exc:
            return {'status': 'infrastructure_error', 'reason': str(exc)}
        selector = selectors.DefaultSelector()
        for stream in (process.stdout, process.stderr):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ)
        stdout, stderr = bytearray(), bytearray()
        started = time.monotonic()
        status = None
        try:
            # Small bounded writes are multiplexed too: a child that does not
            # read stdin must not block the host supervisor.
            os.set_blocking(process.stdin.fileno(), False)
            selector.register(process.stdin, selectors.EVENT_WRITE)
            sent = 0
            while selector.get_map():
                if time.monotonic()-started > LIMITS['wall_seconds']:
                    status = 'timeout'; break
                for key, _ in selector.select(.05):
                    stream = key.fileobj
                    if stream is process.stdin:
                        try: sent += os.write(stream.fileno(), body[sent:sent+4096])
                        except BrokenPipeError: sent = len(body)
                        if sent == len(body): selector.unregister(stream); stream.close()
                    else:
                        block = os.read(stream.fileno(), 4096)
                        if not block: selector.unregister(stream); stream.close(); continue
                        (stdout if stream is process.stdout else stderr).extend(block)
                        if len(stdout)+len(stderr) > LIMITS['output_bytes']:
                            status = 'output_limit'; break
                if status: break
        finally:
            # Killing the outer process plus die-with-parent and PID namespace
            # teardown ensures no candidate descendant survives, even on timeout.
            if status is None and process.poll() is None:
                try: process.wait(timeout=max(.01, LIMITS['wall_seconds']-(time.monotonic()-started)))
                except subprocess.TimeoutExpired: status = 'timeout'
            if process.poll() is None:
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            process.wait()
            selector.close()
            for stream in (process.stdin, process.stdout, process.stderr):
                if not stream.closed: stream.close()
        ready = b'LAB_SANDBOX_READY\n' in stderr
        if not ready:
            return {'status': 'infrastructure_error', 'reason': 'guest_startup_failed',
                    'diagnostic': stderr.decode(errors='replace')[:2000]}
        if status: return {'status': status}
        if process.returncode:
            # A missing namespace/seccomp backend is infrastructure, never a
            # wrong answer. Crashes after successful preflight are runtime errors.
            return {'status': 'cpu_limit' if process.returncode == -signal.SIGXCPU else 'runtime_error',
                    'exit_code': process.returncode, 'diagnostic': stderr.decode(errors='replace')[:2000]}
        try:
            result = json.loads(stdout)
            if result.get('status') not in ('returned', 'exception'):
                raise ValueError('Invalid guest result')
            return result
        except (ValueError, AttributeError):
            return {'status': 'runtime_error', 'reason': 'invalid_guest_protocol'}

    def check(self):
        code = '''def probe():
    import os, socket
    denied = []
    for action in (lambda: socket.socket(), lambda: os.fork(), lambda: open('/host-marker', 'w')):
        try:
            action()
            denied.append(False)
        except (OSError, PermissionError):
            denied.append(True)
    return denied + [not os.path.exists('/home'), not os.path.exists('/mnt')]
'''
        value = self._run(code, 'probe')
        if value.get('status') != 'returned' or value.get('value') != encode([True]*5):
            raise SandboxUnavailable('Isolation preflight failed: '+json.dumps(value))
        support = 'POLICY = {"probe": 7}\n'
        context_probe = """def probe():
    import context, os
    from context import POLICY
    try:
        with open(context.__file__, 'w') as stream:
            stream.write('overwritten')
        readonly = False
    except OSError:
        readonly = True
    return [POLICY['probe'] == 7, context.__file__ == '/task/context.py', readonly,
            not os.path.exists('/task/__pycache__')]
"""
        mounted = self._run(context_probe, 'probe', context_source=support)
        if mounted.get('status') != 'returned' or mounted.get('value') != encode([True]*4):
            raise SandboxUnavailable('Read-only task context preflight failed: ' + json.dumps(mounted))
        self.checked = True
        paths = [Path(self.bwrap), Path(self.python).resolve(), GUEST, GUEST.with_name('value_codec.py'), Path(__file__).resolve(), Path('/lib/x86_64-linux-gnu/libseccomp.so.2').resolve(), Path('/lib/x86_64-linux-gnu/libc.so.6').resolve(), Path('/lib64/ld-linux-x86-64.so.2').resolve()]
        # Runtime fingerprint, not an OCI image. System runtime must stay fixed
        # during an evaluation; recomputed for every CLI session.
        stdlib = Path('/usr/lib/python3.12')
        entries = paths + sorted(stdlib.rglob('*.py')) + sorted(stdlib.rglob('*.so'))
        files = {str(p): digest(p.read_bytes()) for p in entries if p.is_file()}
        self.identity = {'backend': 'bubblewrap-seccomp-v1', 'runtime_sha256': digest(json.dumps(files, sort_keys=True).encode()),
                         'guest_sha256': digest(GUEST.read_bytes()), 'limits': dict(LIMITS),
                         'context_protocol': 'readonly-inline-context-v1',
                         'kernel': os.uname().release, 'runtime_note': 'system Python runtime fingerprint; not an immutable OCI image'}
        return self.identity
