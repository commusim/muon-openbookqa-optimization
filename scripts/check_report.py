# -*- coding: utf-8 -*-
"""Verify the independent Acta Automatica Sinica-style manuscript."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import json
import re
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / '2026_11_优化补充实验'
REPORT = ROOT / 'report'
tex_path = REPORT / 'main.tex'
pdf_path = REPORT / 'main.pdf'
log_path = REPORT / 'main.log'
for required in [tex_path, pdf_path, log_path, REPORT/'aas-xelatex.cls', REPORT/'aas-xelatex.cfg']:
    assert required.is_file(), required
tex = tex_path.read_text(encoding='utf-8-sig')
log = log_path.read_text(encoding='utf-8', errors='replace')
data = json.loads((EXPERIMENT/'results/2026_12_调参与训练过程复核.json').read_text(encoding='utf-8-sig'))
test = json.loads((EXPERIMENT/'results/2026_12_三方法结果核验.json').read_text(encoding='utf-8-sig'))
assert data['status'] == 'passed' and test['status'] == 'passed'

# Independent course cover plus journal-style manuscript.
assert '\\documentclass{aas-xelatex}' in tex
assert '【' not in tex and '】' not in tex
assert '\\begin{titlepage}' in tex and '\\end{titlepage}' in tex
assert '2026年秋季\\quad 优化与博弈课程大作业' in tex
assert '课程名称 & 优化与博弈' in tex
for macro in ['\\cntitle{', '\\cnauthor{', '\\cnabstract{', '\\cnkeyword{',
              '\\entitle{', '\\enauthor{', '\\enabstract{', '\\enkeyword{', '\\maketitle']:
    assert macro in tex, macro
for removed in ['培养层次', '指导教师', '报告版本', 'v3.0', 'PENDING']:
    assert removed not in tex, removed
assert '\\label{fig:overview}' in tex
assert '\\includegraphics[width=\\textwidth]{figures/research_framework.pdf}' in tex
assert (REPORT/'figures/research_framework.svg').is_file()
assert (REPORT/'figures/research_framework.pdf').is_file()
assert '\\label{thm:polar}' in tex and '\\label{prop:approx}' in tex
appendix = tex.split('\\appendix', 1)[1]
appendix_titles = re.findall(r'\\section\{([^}]+)\}', appendix)
assert appendix_titles == ['补充理论推导', '实现细节', '完整实验记录', '复现材料与核验流程']
assert '\\onecolumn' in tex[tex.rfind('\\end{thebibliography}'):tex.index('\\appendix')]

# Baseline, learning-rate grids, tuning table and aggregate diagnostics.
assert '25.8\\%' in tex and '1.6570' in tex
for value in ['10^{-4}', '5\\times10^{-3}', '\\textbf{0.1}']:
    assert value in tex
for row in data['tuning']:
    for key in ['epoch1_validation_nll', 'epoch2_validation_nll', 'best_validation_nll']:
        token = f"{row[key]:.4f}"
        assert token in tex, (row['run'], key, token)
    token = f"{100*row['accuracy_at_best_nll']:.1f}\\%"
    assert token in tex, (row['run'], token)
expected = {
    'adamw': ['1.4234', '0.0726', '1.1310', '2.2070', '1.0760', '98.9\\%'],
    'muon': ['1.3286', '0.0020', '1.1186', '3.0096', '1.8911', '69.1\\%'],
    'sgd': ['1.4350', '1.2359', '1.3558', '1.3586', '0.0028', '100\\%'],
}
for method, values in expected.items():
    agg = data['aggregates'][method]
    raw = [agg['mean_train_nll_epoch1'], agg['mean_train_nll_epoch5'],
           agg['mean_best_validation_nll'], agg['mean_last_validation_nll'],
           agg['mean_validation_rebound_last_minus_best']]
    for value, token in zip(raw, values[:5]):
        assert f'{value:.4f}' == token
    clip = f"{100*agg['mean_clipped_fraction']:.1f}\\%" if method != 'sgd' else '100\\%'
    assert clip == values[5]
    for token in values:
        assert token in tex, (method, token)
for method in ['adamw', 'muon', 'sgd']:
    acc = f"{100*test['methods'][method]['best_acc']:.2f}\\%"
    nll = f"{test['methods'][method]['best_nll']:.4f}"
    assert acc in tex and nll in tex, (method, acc, nll)
for row in data['formal_runs']:
    for key in ['best_validation_nll', 'last_validation_nll', 'validation_rebound_last_minus_best']:
        token = f"{row[key]:.4f}"
        assert token in tex, (row['run'], key, token)
    clip = f"{100*row['clipped_fraction']:.1f}\\%" if row['clipped_fraction'] < 1 else '100\\%'
    assert clip in tex, (row['run'], 'clipped_fraction', clip)
with (EXPERIMENT/'results/2026_11_三方法逐种子结果.csv').open(encoding='utf-8-sig', newline='') as handle:
    for row in csv.DictReader(handle):
        for key in ['best_accuracy', 'last_accuracy']:
            token = f"{100*float(row[key]):.2f}\\%"
            assert token in tex, (row['method'], row['seed'], key, token)
        for key in ['best_nll', 'last_nll']:
            token = f"{float(row[key]):.4f}"
            assert token in tex, (row['method'], row['seed'], key, token)

# Float, citation and PDF integrity.
defined = set(re.findall(r'\\bibitem\{([^}]+)\}', tex))
used = set()
for group in re.findall(r'\\cite\{([^}]+)\}', tex):
    used.update(x.strip() for x in group.split(','))
assert used == defined, {'undefined': sorted(used-defined), 'unused': sorted(defined-used)}
tables = tex.count('\\begin{table*}')
figures = tex.count('\\begin{figure*}')
algorithms = tex.count('\\begin{algorithm*}')
assert (tables, figures, algorithms, len(defined)) == (12, 4, 1, 13)
assert tex.count('\\caption{') == tables + figures + algorithms
assert tex.count('\\includegraphics') == 4
public_url = 'https://github.com/commusim/muon-openbookqa-optimization'
assert '\\url{' + public_url + '}' in tex
for forbidden in ['Overfull', 'LaTeX Error', 'duplicate page anchor']:
    assert forbidden not in log, forbidden
assert 'undefined references' not in log.lower()
reader = PdfReader(str(pdf_path))
pages = len(reader.pages)
assert 20 <= pages <= 30
page_texts = [p.extract_text() or '' for p in reader.pages]
pdf_text = '\n'.join(page_texts)
assert '??' not in pdf_text
assert '优化与博弈课程大作业' in page_texts[0] and '课程名称' in page_texts[0]
assert '摘 要' in page_texts[1] and 'Abstract' in page_texts[1] and 'Key words' in page_texts[1]
assert '匿名作者' in tex and 'Anonymous Author' in tex
assert '\\subsection{报告结构}' in tex
assert '\\subsection{本文工作与论文结构}' not in tex
assert '\\label{tab:repo-map}' in tex
for phrase in ['需要强调', '总体而言', '首先', '其次']:
    assert phrase not in tex, phrase
assert tex.count('本文') <= 4
assert '去标识化课程研究报告' in page_texts[0]
assert (REPORT/'contact_sheet.png').is_file()

report = {
    'checked_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
    'status': 'passed',
    'document_type': 'deidentified_acta_automatica_sinica_style_course_manuscript',
    'independent_course_cover': True,
    'deidentified_public_version': True,
    'journal_body_starts_on_physical_page': 2,
    'pdf_pages': pages,
    'tables': tables,
    'figures': figures,
    'algorithms': algorithms,
    'appendix_sections': len(appendix_titles),
    'bibliography_entries': len(defined),
    'citation_keys_used': sorted(used),
    'tuning_values_match_raw_log_rebuild': True,
    'training_aggregates_match_raw_log_rebuild': True,
    'original_test_results_unchanged': True,
    'appendix_per_seed_values_match_raw_records': True,
    'all_bibliography_entries_used': True,
    'bilingual_titles_abstracts_keywords': True,
    'overview_framework_present': True,
    'implementation_details_in_appendices': True,
    'no_overfull_warnings': True,
    'no_undefined_references': True,
    'formal_models_retrained_in_this_check': False,
    'public_code_repository': public_url,
    'public_code_link_embedded': True,
    'submission_ready': False,
    'external_blockers': ['Upload to Canvas and save the submission receipt'],
    'note': 'This checks the de-identified public journal-style course manuscript, not journal or Canvas submission.'
}
out = EXPERIMENT/'results/2026_12_报告交付核验.json'
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
