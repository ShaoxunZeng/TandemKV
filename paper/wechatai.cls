\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{wechatai}[2026/12/21 WeChat AI Technical Report Class aligned with arXiv:2612.09588 typography]

\RequirePackage{xifthen}
\RequirePackage{iftex}
\newboolean{nonumbering}
\newboolean{logo}
\newboolean{copyright}
\DeclareOption{nonumbering}{\setboolean{nonumbering}{true}}
\DeclareOption{logo}{\setboolean{logo}{true}}
\DeclareOption{copyright}{\setboolean{copyright}{true}}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{extarticle}}
\ProcessOptions\relax
\LoadClass{extarticle}

\RequirePackage[utf8]{inputenc}
\RequirePackage{cmap}
\RequirePackage[T1]{fontenc}
\RequirePackage[english]{babel}
\RequirePackage{amsmath,amsfonts,amsthm}
\RequirePackage{url}
\RequirePackage[dvipsnames,table]{xcolor}
\RequirePackage{textcomp}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{changepage}
\RequirePackage{enumitem}
\RequirePackage{tabularx}
\RequirePackage{fancyhdr}
\RequirePackage[explicit]{titlesec}
\RequirePackage{caption}
\RequirePackage{needspace}
\RequirePackage[numbers,sort&compress]{natbib}

% Exact font family & scaling from arXiv:2612.09588 (XCharter 11pt + XCharter newtxmath + scaled LMMono + Helvetica sans)
\RequirePackage{tgheros}
\RequirePackage{XCharter}
\RequirePackage[xcharter,bigdelims,vvarbb]{newtxmath}
\RequirePackage[scaled=1.06]{zlmtt}
\AtEndOfClass{\RequirePackage[tracking=smallcaps]{microtype}}

% Exact A4 geometry & paragraph rhythm from arXiv:2612.09588
\RequirePackage[
  left=2.2cm,
  right=2.2cm,
  top=3.0cm,
  bottom=3.0cm,
  headheight=40pt,
  headsep=20pt,
  a4paper
]{geometry}
\setlength{\columnsep}{15pt}
\setlength{\parskip}{0.5\baselineskip}

% Exact font size definitions from arXiv:2612.09588
\newcommand{\headerfont}{\normalfont\sffamily\fontsize{8}{10}\selectfont}
\newcommand{\titlefont}{\color{black}\normalfont\bfseries\fontsize{21}{23}\selectfont}
\newcommand{\absfont}{\bfseries\linespread{1.2}\fontsize{10}{12}\selectfont}
\newcommand{\footerfont}{\color{black}\normalfont\fontsize{8}{10}\selectfont}
\newcommand{\headingfont}{\color{black}\bfseries\fontsize{13}{14}\selectfont}

\makeatletter
\DeclareRobustCommand{\bfseries}{%
  \not@math@alphabet\bfseries\mathbf
  \fontseries\bfdefault\selectfont
  \ifmmode\else\boldmath\fi
}
\makeatother

\setcounter{secnumdepth}{4}
\setcounter{tocdepth}{2}
\ifthenelse{\boolean{nonumbering}}{\setcounter{secnumdepth}{0}}{}

% Author & affiliation typography (9/13pt bold authors, 8/10pt affiliation)
\RequirePackage{authblk}
\setcounter{Maxaffil}{0}
\setlength{\affilsep}{0.25em}
\renewcommand\Authfont{\normalfont\bfseries\fontsize{9.5}{13}\selectfont}
\renewcommand\Affilfont{\normalfont\fontsize{8.5}{10.5}\selectfont}
\makeatletter
\renewcommand\AB@affilsepx{\par\protect\Affilfont}
\renewcommand\AB@authnote[1]{\ifnum\value{affil}>1\textsuperscript{\normalfont#1}\fi}
\renewcommand\AB@affilnote[1]{\ifnum\value{affil}>1\textsuperscript{\normalfont#1}\fi}
\makeatother
\renewcommand\Authands{ and }
\setlength{\bibsep}{4.5pt plus 1pt minus 1pt}

% WeChat AI vector/PNG brand lockup helper: #1 = icon height, #2 = label font size
\definecolor{wechatBrandDark}{HTML}{1D1F23}
\newcommand{\wechatlockup}[2]{%
  \hbox{%
    \raisebox{-0.22\height}{\includegraphics[height=#1]{figures/wechat_logo.png}}%
    \hspace{4.5pt}%
    {\sffamily\bfseries\fontsize{#2}{#2}\selectfont\textcolor{wechatBrandDark}{WeChat AI}}%
  }%
}

\makeatletter
\newcommand{\@runningtitle}{\@title}
\newcommand{\runningtitle}[1]{\gdef\@runningtitle{#1}}

\newcommand{\copyrightext}{\footerfont \textcopyright\, 2026 WeChat AI, Tencent. All rights reserved}

% Page 1 header/footer style (firststyle)
\pagestyle{fancy}
\fancypagestyle{firststyle}{%
  \fancyhf{}%
  \fancyhead[L]{%
    \ifthenelse{\boolean{logo}}{%
      \raisebox{2pt}{\wechatlockup{19pt}{12.5pt}}%
    }{}%
  }%
  \fancyfoot[L]{%
    \ifthenelse{\boolean{copyright}}{\copyrightext}{}%
  }%
}

% Pages 2..N running header/footer style (logo top-left + running title above 1pt gray rule)
\fancyhf{}
\fancyhead[L]{%
  \hbox to \textwidth{%
    \ifthenelse{\boolean{logo}}{%
      \raisebox{3.5pt}{\wechatlockup{14pt}{9.5pt}}\hspace{12pt}%
    }{}%
    {\color{black}\normalfont\fontsize{8}{10}\selectfont \@runningtitle}\hfill\null%
  }%
}
\fancyfoot[R]{\footerfont \thepage}
\makeatother

\renewcommand{\headrulewidth}{1pt}
\renewcommand{\footrulewidth}{1pt}
\let\DefaultHeadRule\headrule
\let\DefaultFootRule\footrule
\renewcommand{\headrule}{\color{gray}\DefaultHeadRule}
\renewcommand{\footrule}{\textcolor{gray}{\DefaultFootRule}}

% Abstract capture & bold 10/12pt layout matching arXiv:2612.09588
\def\xabstract{abstract}
\long\def\abstract#1\end#2{\def\two{#2}\ifx\two\xabstract
  \long\gdef\theabstract{\ignorespaces#1}
  \def\go{\end{abstract}}\else
  #1\end{#2}\let\go\relax\fi
\go}

\makeatletter
\newcommand{\abscontent}{%
  \noindent
  \parbox{\dimexpr\linewidth}{\setlength{\parskip}{0.45\baselineskip}\absfont \theabstract}%
}

\renewcommand{\maketitle}{%
  \bgroup\setlength{\parindent}{0pt}%
  \begin{adjustwidth}{0pt}{18pt}
    \begin{flushleft}
      {\raggedright \titlefont \@title\par}%
      \vskip 8pt
      {\raggedright \@author\par}%
      \vskip 11pt
    \end{flushleft}
  \end{adjustwidth}
  \egroup
  {\abscontent\par\vspace{2pt}}%
  \thispagestyle{firststyle}%
}
\makeatother

% Section / Subsection / Paragraph formatting matching arXiv:2612.09588
\titleformat{\section}
  {\large\bfseries\headingfont}
  {\thesection.}
  {0.5em}
  {#1}
  []
\titleformat{name=\section,numberless}
  {\large\bfseries\headingfont}
  {}
  {0em}
  {#1}
  []
\titleformat{\subsection}
  {\bfseries\boldmath}
  {\thesubsection.}
  {0.5em}
  {#1}
  []
\titleformat{\subsubsection}
  {\bfseries\boldmath\itshape}
  {\thesubsubsection.}
  {0.5em}
  {#1}
  []

\titlespacing*{\section}{0pc}{2.8ex plus4pt minus3pt}{4pt}
\titlespacing*{\subsection}{0pc}{2.2ex plus3pt minus2pt}{2pt}
\titlespacing*{\subsubsection}{0pc}{1.8ex plus2.5pt minus1.5pt}{2pt}

\makeatletter
\renewcommand\paragraph{\@startsection{paragraph}{5}{\z@}%
  {1.8ex \@plus0.6ex \@minus.2ex}{-0.8em}{\normalfont\normalsize\bfseries\boldmath}}
\renewcommand\subparagraph{\@startsection{subparagraph}{6}{\parindent}%
  {1.8ex \@plus0.6ex \@minus.2ex}{-0.8em}{\normalfont\normalsize\bfseries\boldmath}}
\makeatother

% Pipe separator caption style ("Figure 1 | ...") matching arXiv:2612.09588
\DeclareCaptionLabelSeparator{pipe}{ $\vert$ }
\captionsetup{
  justification=justified,
  singlelinecheck=true,
  figurename=Figure,
  tablename=Table,
  labelsep=pipe,
  font={small, color=black},
  labelfont={small, color=black}
}
