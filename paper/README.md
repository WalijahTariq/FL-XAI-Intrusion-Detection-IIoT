# Manuscript (LaTeX)

- `main.tex`: manuscript in the IEEE journal template (IEEEtran, `[journal]`), target *IEEE Internet of Things Journal*
- `refs.bib`: references (BibTeX); `figs/`: figures (`fig1_overview.tex` is TikZ, the charts come from `make_figures.py`)
- `Journal_Manuscript.pdf`: the compiled PDF

**Overleaf:** New Project → Upload Project → upload this folder as a zip → Recompile.

**Locally:** `latexmk -pdf main.tex` (needs TeX Live with the IEEEtran class).

The red "--" cells in Table "Response time" are filled after measuring the live AWS deployment:
`python scripts/measure_latency.py --api http://<EC2-IP>:8000 --web http://<EC2-IP> -n 50`.
