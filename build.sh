#!/bin/bash
# Build the three documents with tectonic and put the PDFs in submission/ (nothing is left in the source folders).
set -e
cd "$(dirname "$0")"; T=$(mktemp -d)
tectonic -o "$T" abstract/srivastava_aryamann_abstract.tex
tectonic -o "$T" major_results/srivastava_aryamann_major_results.tex
tectonic -o "$T" paper/main.tex
cp "$T/srivastava_aryamann_abstract.pdf" "$T/srivastava_aryamann_major_results.pdf" submission/
cp "$T/main.pdf" submission/srivastava_aryamann_paper.pdf
rm -rf "$T"; echo "built: $(ls submission)"
