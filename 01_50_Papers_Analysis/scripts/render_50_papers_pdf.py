#!/usr/bin/env python3
"""
Converts `50_Papers_Complete_Analysis_CN.md` into a clean XeLaTeX (`ctexart`)
document and compiles `50_Papers_Complete_Analysis_CN.pdf` via TinyTeX.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

BASE = Path("/Users/alexsky/Documents/Second_RAG_Project/01_50_Papers_Analysis")
XELATEX = "/Users/alexsky/Documents/Applied_Sciences_QACF_RAG_Project/tools/TinyTeX/bin/universal-darwin/xelatex"


def escape_tex_outside_math(line: str) -> str:
    """Escapes special LaTeX chars outside `$...$` inline math spans."""
    parts = re.split(r"(\$[^\$]+\$)", line)
    out = []
    for idx, p in enumerate(parts):
        if idx % 2 == 1 and p.startswith("$") and p.endswith("$"):
            # Clean unicode math symbols inside $...$ that might lack glyph in math font
            m = p.replace("≈", r"\approx ").replace("≤", r"\le ").replace("≥", r"\ge ")
            m = m.replace("×", r"\times ").replace("→", r"\to ").replace("∈", r"\in ")
            m = m.replace("≠", r"\ne ").replace("±", r"\pm ").replace("∞", r"\infty ")
            out.append(m)
        else:
            # Handle inline `code` spans first
            subparts = re.split(r"(`[^`]+`)", p)
            sp_out = []
            for s_i, sp in enumerate(subparts):
                if s_i % 2 == 1 and sp.startswith("`") and sp.endswith("`"):
                    code_txt = sp[1:-1]
                    code_txt = (
                        code_txt.replace("\\", r"\textbackslash{}")
                        .replace("{", r"\{")
                        .replace("}", r"\}")
                        .replace("_", r"\_")
                        .replace("%", r"\%")
                        .replace("&", r"\&")
                        .replace("#", r"\#")
                        .replace("$", r"\$")
                        .replace("^", r"\textasciicircum{}")
                        .replace("~", r"\textasciitilde{}")
                    )
                    sp_out.append(r"\texttt{" + code_txt + "}")
                else:
                    txt = (
                        sp.replace("\\", r"\textbackslash{}")
                        .replace("{", r"\{")
                        .replace("}", r"\}")
                        .replace("_", r"\_")
                        .replace("%", r"\%")
                        .replace("&", r"\&")
                        .replace("#", r"\#")
                        .replace("^", r"\textasciicircum{}")
                        .replace("~", r"\textasciitilde{}")
                    )
                    # Convert **bold**
                    txt = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", txt)
                    sp_out.append(txt)
            out.append("".join(sp_out))
    return "".join(out)


def md_to_tex(md_text: str) -> str:
    lines = md_text.splitlines()
    body = []
    in_itemize = False

    def close_list():
        nonlocal in_itemize
        if in_itemize:
            body.append(r"\end{itemize}")
            in_itemize = False

    for raw in lines:
        ln = raw.rstrip()
        if not ln.strip():
            close_list()
            body.append("")
            continue
        if ln.strip() == "---":
            close_list()
            body.append(r"\vspace{4pt}\hrule\vspace{6pt}")
            continue
        if ln.startswith("# "):
            continue  # Handled by \maketitle
        if ln.startswith("## "):
            close_list()
            sec = escape_tex_outside_math(ln[3:].strip())
            body.append(f"\\section{{{sec}}}")
            continue
        if ln.startswith("### "):
            close_list()
            sub = escape_tex_outside_math(ln[4:].strip())
            body.append(f"\\subsection{{{sub}}}")
            continue
        if ln.startswith("#### "):
            close_list()
            sub2 = escape_tex_outside_math(ln[5:].strip())
            body.append(f"\\subsubsection{{{sub2}}}")
            continue

        m_bullet = re.match(r"^(\s*)[-*]\s+(.*)$", ln)
        if m_bullet:
            if not in_itemize:
                body.append(r"\begin{itemize}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]")
                in_itemize = True
            content = escape_tex_outside_math(m_bullet.group(2).strip())
            body.append(f"  \\item {content}")
        else:
            close_list()
            body.append(escape_tex_outside_math(ln))

    close_list()
    joined = "\n".join(body)

    preamble = r"""\documentclass[10.5pt,a4paper]{ctexart}
\usepackage[margin=2.1cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=blue!65!black,urlcolor=blue!65!black]{hyperref}
\setlength{\parskip}{3pt}
\linespread{1.18}

\title{\textbf{题目一候选 50 篇学术文献逐篇深度剖析与合规性评估总报告}\\
\large 面向端侧小语言模型检索增强生成（CARE-RAG）的方法支撑与 2025--2026 引用审计}
\author{蓝昀天（Yuntian Lan）\\ 西交利物浦大学（Xi'an Jiaotong-Liverpool University）\\ \texttt{Yuntian.Lan26@student.xjtlu.edu.cn}}
\date{2026年12月}

\begin{document}
\maketitle
\tableofcontents
\newpage
"""
    return preamble + joined + "\n\\end{document}\n"


def main():
    md_text = (BASE / "50_Papers_Complete_Analysis_CN.md").read_text(encoding="utf-8")
    tex_str = md_to_tex(md_text)
    tex_path = BASE / "50_Papers_Complete_Analysis_CN.tex"
    tex_path.write_text(tex_str, encoding="utf-8")

    for run_i in range(2):
        res = subprocess.run(
            [XELATEX, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=str(BASE),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print("XELATEX ERROR TAIL:\n", res.stdout[-2500:])
            raise SystemExit(1)

    pdf_path = BASE / "50_Papers_Complete_Analysis_CN.pdf"
    print(f"Compiled {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
