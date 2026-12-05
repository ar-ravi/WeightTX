"""A restricted Python subset for forward-only experiment scripts."""

import ast
from dataclasses import dataclass
import io
import json
import math
import multiprocessing
import resource
import subprocess
import sys
import threading
import time

MAX_MESSAGE = 2 * 1024 * 1024
_ALLOWED_NODES = {
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Break, ast.Continue,
    ast.Pass, ast.Name, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice,
    ast.Load, ast.Store, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
    ast.keyword, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Gt, ast.GtE, ast.Lt, ast.LtE,
    ast.In, ast.NotIn, ast.ListComp, ast.comprehension,
}
_PURE = {fn.__name__: fn for fn in (abs, all, any, bool, enumerate, float, int, len, list, max, min,
                                    range, reversed, round, sorted, str, sum, tuple, zip)}
_PURE["sqrt"] = math.sqrt


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    succeeded: bool


def check_code(code, allowed=()):
    if not isinstance(code, str) or len(code) > 24_000:
        raise ValueError("Script exceeds source limit")
    tree = ast.parse(code, mode="exec")
    functions = _PURE.keys() | set(allowed) | {"print"}
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            raise ValueError(f"Disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or
                (node.id in functions and isinstance(node.ctx, ast.Store))):
            raise ValueError(f"Disallowed name: {node.id}")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in functions):
            raise ValueError("Call target is outside the forward-only API")
        if isinstance(node, ast.keyword) and (node.arg is None or node.arg.startswith("_")):
            raise ValueError("Disallowed keyword expansion")
    return tree


def _send(pipe, message):
    data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_MESSAGE:
        raise ValueError("Sandbox message exceeds limit")
    pipe.send_bytes(data)


def _receive(pipe):
    return json.loads(pipe.recv_bytes(MAX_MESSAGE))


def _set_cap(key, maximum):
    soft, hard = resource.getrlimit(key)
    bound = min(value for value in (maximum, soft, hard) if value != resource.RLIM_INFINITY)
    resource.setrlimit(key, (bound, bound))


class _BoundMemory(ast.NodeTransformer):
    def visit_AugAssign(self, node):
        if isinstance(node.op, (ast.Add, ast.Mult)):
            if not isinstance(node.target, ast.Name):
                raise ValueError("Augmented assignment requires a local name")
            updated = ast.BinOp(left=ast.Name(id=node.target.id, ctx=ast.Load()), op=node.op, right=node.value)
            return ast.copy_location(ast.Assign(targets=[node.target], value=self.visit(updated)), node)
        return self.generic_visit(node)

    def visit_BinOp(self, node):
        node = self.generic_visit(node)
        name = {ast.Add: "__bound_add", ast.Mult: "__bound_mul"}.get(type(node.op))
        if not name:
            return node
        return ast.copy_location(ast.Call(func=ast.Name(id=name, ctx=ast.Load()),
                                         args=[node.left, node.right], keywords=[]), node)


def _worker(pipe, code, names, memory_bytes):
    output = io.StringIO()
    try:
        _set_cap(resource.RLIMIT_CPU, 30)
        _set_cap(resource.RLIMIT_NOFILE, 32)
        for key in (resource.RLIMIT_DATA, resource.RLIMIT_AS):
            try:
                _set_cap(key, memory_bytes)
            except (OSError, ValueError):
                # Darwin can reject limits on the address space of an existing process.
                pass
        max_items = min(memory_bytes // 128, 1_000_000)

        def bounded_range(*args):
            values = range(*args)
            if len(values) > max_items:
                raise MemoryError("range exceeds resource bounds")
            return values

        def bound_mul(left, right):
            sequence, count = (left, right) if isinstance(right, int) else (right, left)
            if isinstance(sequence, (str, tuple, list)) and isinstance(count, int):
                if len(sequence) * count > max_items:
                    raise MemoryError("sequence exceeds resource bounds")
            return left * right

        def bound_add(left, right):
            if isinstance(left, (str, tuple, list)) and isinstance(right, type(left)):
                if len(left) + len(right) > max_items:
                    raise MemoryError("sequence exceeds resource bounds")
            return left + right

        def print_output(*values, sep=" ", end="\n"):
            text = sep.join(str(value) for value in values) + end
            if output.tell() + len(text) > 16_000:
                raise ValueError("Sandbox output exceeds limit")
            output.write(text)

        def rpc(name):
            def call(*args, **kwargs):
                _send(pipe, {"method": name, "args": args, "kwargs": kwargs})
                result = _receive(pipe)
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result["value"]
            return call

        env = {"__builtins__": {}, "print": print_output, **_PURE, "range": bounded_range,
               "__bound_mul": bound_mul, "__bound_add": bound_add, **{name: rpc(name) for name in names}}
        tree = _BoundMemory().visit(check_code(code, names))
        exec(compile(ast.fix_missing_locations(tree), "<forward-only>", "exec"), env, env)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if (rss if sys.platform == "darwin" else rss * 1024) > memory_bytes:
            raise MemoryError("worker exceeded resident-memory cap")
        _send(pipe, {"done": True, "stdout": output.getvalue(), "stderr": ""})
    except (Exception, MemoryError) as exc:
        try:
            _send(pipe, {"done": False, "stdout": output.getvalue(), "stderr": f"{type(exc).__name__}: {exc}"})
        except (OSError, MemoryError):
            pass
    finally:
        pipe.close()


def execute(code, handlers, timeout=30, memory_bytes=512 * 1024 * 1024):
    try:
        check_code(code, handlers)
    except (SyntaxError, ValueError) as exc:
        return SandboxResult("", str(exc), False)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_worker, args=(child, code, tuple(handlers), memory_bytes), daemon=True)
    process.start()
    child.close()
    deadline = time.monotonic() + timeout
    timed_out = threading.Event()

    def kill_on_timeout():
        timed_out.set()
        try:
            process.kill()
        except ProcessLookupError:
            pass

    watchdog = threading.Timer(timeout, kill_on_timeout)
    watchdog.daemon = True
    watchdog.start()
    next_memory_check = 0.0
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            if time.monotonic() >= next_memory_check and sys.platform == "darwin":
                try:
                    rss = subprocess.check_output(
                        ["/bin/ps", "-o", "rss=", "-p", str(process.pid)], text=True,
                        stderr=subprocess.DEVNULL, timeout=min(0.15, remaining),
                    ).strip()
                    if rss and int(rss) * 1024 > memory_bytes:
                        return SandboxResult("", "Worker exceeded resident-memory cap", False)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                next_memory_check = time.monotonic() + 0.2
            if not parent.poll(min(remaining, 0.05)):
                if not process.is_alive():
                    return SandboxResult("", "Worker exited before returning a result", False)
                continue
            try:
                response = _receive(parent)
            except (EOFError, OSError, ValueError):
                detail = ("Sandbox watchdog timed out" if timed_out.is_set()
                          else "Worker exited or exceeded an IPC limit")
                return SandboxResult("", detail, False)
            if "done" in response:
                return SandboxResult(response["stdout"], response["stderr"], response["done"])
            try:
                result = handlers[response["method"]](*response["args"], **response["kwargs"])
                _send(parent, {"value": result})
            except (Exception, MemoryError) as exc:
                _send(parent, {"error": f"{type(exc).__name__}: {str(exc)[:1000]}"})
        return SandboxResult("", "Sandbox watchdog timed out", False)
    finally:
        watchdog.cancel()
        parent.close()
        if process.is_alive():
            process.kill()
        process.join()
