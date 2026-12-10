"""Versioned extraction only; never execute model output here."""
import ast
import re
from pathlib import Path

from .core import digest

VERSION = 'strict-lenient-v1'


def extraction_identity():
    return {'version': VERSION, 'sha256': digest(Path(__file__).read_bytes())}


def extract(text, function):
    if not isinstance(text, str) or len(text) > 100_000:
        return {'strict': False, 'lenient': False, 'reason': 'invalid_or_oversized_response', 'code': None}
    # Strict: one Python/py fence and whitespace only outside it.
    exact = re.fullmatch(r'\s*```(?:python|py)\s*\n(.*?)```\s*', text, re.S | re.I)
    fences = re.findall(r'```([^\n`]*)\n(.*?)```', text, re.S)
    code = None
    origin = None
    if len(fences) == 1 and fences[0][0].strip().lower() in ('py', 'python') and text.count('```') == 2:
        code, origin = fences[0][1].strip(), 'single_python_fence'
    elif '```' not in text:
        code, origin = text.strip(), 'whole_bare_source'
    if not code:
        return {'strict': False, 'lenient': False, 'reason': 'ambiguous_or_missing_code', 'code': None}
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return {'strict': False, 'lenient': False, 'reason': 'invalid_syntax', 'code': None}
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function]
    # A contract check, not a security boundary. Imports may be needed by functions;
    # reject top-level executable examples and unrelated statement fragments.
    declarations = all(isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) or
                       isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) or
                       isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
                       for n in tree.body)
    valid = len(definitions) == 1 and declarations
    return {'strict': bool(exact and valid), 'lenient': valid, 'origin': origin,
            'reason': 'extracted' if valid else 'function_or_declaration_contract_mismatch',
            'code': code if valid else None, 'code_sha256': digest(code.encode()) if valid else None}
