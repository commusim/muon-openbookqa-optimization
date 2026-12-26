# De-identified journal-style report

- `main.pdf`: 21 pages; physical page 1 is the independent de-identified course cover, and page 2 starts the journal-style manuscript.
- `main.tex`: XeLaTeX source with bilingual titles, abstracts and keywords, two-column main text, and four single-column appendices.
- `aas-xelatex.cls` / `aas-xelatex.cfg`: XeLaTeX adaptation of the official Acta Automatica Sinica Chinese LaTeX class. The LPPL notice is retained; third-party contact addresses in comments were removed from this public copy.
- `figures/`: three experimental plots plus the editable `research_framework.svg`, its vector PDF, and a PNG preview. Figure 1 uses the detailed two-track research framework.
- `contact_sheet.png`: rendered overview of all 21 pages.

The report contains 12 tables, 4 figures, 1 algorithm, and 13 references. No student name, student ID, school affiliation, advisor, personal email, local path, API key, model weight, or personalized local cover is included.

Build:

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

The manuscript was revised into a continuous problem-method-evidence-conclusion academic narrative. Repeated author self-reference, a separate contribution checklist, parallel limitation lists, and formulaic transition phrases were removed. Appendix D maps the public reproducibility materials to their roles.

Official template source: https://www.aas.net.cn/news/lunwenmoban.htm . This layout conversion is for the course report and does not indicate journal submission, review, or acceptance.
