# LaTeX Preamble

Source-owned LaTeX declarations injected by the locked Template producer
before Pandoc compilation. Keep this file limited to declarations the
manuscript actually uses; declare theorem environments here before using them
in a section.

```latex
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{amsthm}
\usepackage{listings}
\usepackage{tocloft}
\setlength{\cftbeforesecskip}{1pt}
\definecolor{CardferenceLink}{HTML}{B91C1C}
\AtBeginDocument{\hypersetup{linkcolor=CardferenceLink,citecolor=CardferenceLink,
  urlcolor=CardferenceLink,anchorcolor=CardferenceLink,filecolor=CardferenceLink}}

% The render driver supplies a single date for the PDF and HTML editions.
\InputIfFileExists{cardference-render-date.tex}{}{}

\newtheorem{theorem}{Theorem}
\newtheorem{remark}{Remark}
\newtheorem{example}{Example}
```
