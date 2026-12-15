# -*- coding: utf-8 -*-
"""Reject personal data, workstation paths, credentials, and model weights."""
from pathlib import Path
import re
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TEXT_EXTENSIONS = {'.py', '.md', '.txt', '.json', '.jsonl', '.csv', '.tex', '.cff',
                   '.cls', '.cfg', '.sty', '.bib', '.yaml', '.yml', '.toml',
                   '.html', '.js', '.sh', '.ps1'}
# Escape sequences prevent the checker from matching its own source code.
PII_TOKENS = [
    '\u674e\u6587\u54f2', '\u4f55\u826f\u534e', str(2612024 + 1),
    '\u4e0a\u6d77\u81ea\u4e3b\u667a\u80fd\u65e0\u4eba\u7cfb\u7edf\u79d1\u5b66\u4e2d\u5fc3',
    '\u540c\u6d4e\u5927\u5b66', 'LI ' + 'Wenz' + 'he', 'Wenz' + 'he',
    'Tongji ' + 'University',
]
FORBIDDEN = [(('personal-' + str(i)), re.compile(re.escape(token), re.I))
             for i, token in enumerate(PII_TOKENS)]
FORBIDDEN += [
    ('workstation-path', re.compile(r"[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/]", re.I)),
    ('unix-home-path', re.compile(r"(?<![\w])/(?:home|Users|root)/[^/\r\n\"'<>]+")),
    ('github-token', re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ('github-token', re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ('api-key', re.compile(r"\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,})\b")),
    ('api-key', re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ('cloud-key', re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ('private-key', re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ('authorization', re.compile(r"(?i)\b(?:proxy-)?authorization\s*[:=]\s*[\"']?\s*(?:bearer|basic)\s+[A-Za-z0-9+/_=.-]{8,}")),
    ('credential-assignment', re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|pwd)\b\s*[:=]\s*[\"'][^\"'\r\n]{8,}")),
    ('jwt', re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ('email', re.compile(r"(?i)\b[a-z0-9._%+-]{1,64}@[a-z0-9.-]{1,253}\.[a-z]{2,63}\b")),
]
WEIGHT_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.bin'}

def scan_text(text, relative, problems):
    for label, pattern in FORBIDDEN:
        if pattern.search(text):
            problems.append(f'{label}: {relative}')

def main():
    problems = []
    scanned_pdfs = 0
    for path in ROOT.rglob('*'):
        if not path.is_file() or '.git' in path.parts:
            continue
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in WEIGHT_SUFFIXES:
            problems.append(f'weight/binary checkpoint: {relative}')
        if path.suffix.lower() == '.pdf':
            reader = PdfReader(str(path))
            content = '\n'.join(page.extract_text() or '' for page in reader.pages)
            content += '\n' + '\n'.join(str(v) for v in (reader.metadata or {}).values())
            scan_text(content, relative, problems)
            scanned_pdfs += 1
        if path.suffix.lower() not in TEXT_EXTENSIONS or path.stat().st_size > 8_000_000:
            continue
        try:
            text = path.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError:
            continue
        scan_text(text, relative, problems)
    if problems:
        raise SystemExit('Public snapshot check failed:\n' + '\n'.join(sorted(set(problems))))
    print(f'Public snapshot check passed: text and {scanned_pdfs} PDF(s) scanned; no personal data, user paths, emails, common credentials, or model weights.')

if __name__ == '__main__':
    main()
