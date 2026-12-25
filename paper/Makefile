PDFLATEX ?= pdflatex
BIBTEX   ?= bibtex

FIGURES := $(wildcard figures/*.tex) figures/wechat_logo.png

all: TandemKV.pdf

TandemKV.pdf: main.tex wechatai.cls references.bib $(FIGURES)
	rm -f main.aux main.bbl main.blg main.out
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(BIBTEX) main
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	cp -f main.pdf TandemKV.pdf
	rm -f main.aux main.bbl main.blg main.out main.log main.fls main.fdb_latexmk main.pdf

clean:
	rm -f main.aux main.bbl main.blg main.out main.log main.fls main.fdb_latexmk main.synctex.gz main.pdf

.PHONY: all clean
