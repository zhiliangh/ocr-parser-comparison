# OmniDocBench official eval (end2end), CPU only.
# Build context: the cloned eval repository (never edited), so the image holds that exact commit.
#   base (no CDM, in use):  docker build -f eval/code/omnidocbench/eval.Dockerfile --target base -t nomi-omnidocbench-eval:7ddb8df4 tools/omnidocbench/7ddb8df4
#   cdm  (built 14 Nov 2026):     docker build -f eval/code/omnidocbench/eval.Dockerfile --target cdm  -t nomi-omnidocbench-eval:7ddb8df4-cdm tools/omnidocbench/7ddb8df4
# Versions follow the repository's "Verified versions" (README) and pyproject.toml pins:
#   Python 3.10, TeX Live 2025 (frozen tlnet-final), ImageMagick 7.1.1-47, Ghostscript 9.55.0 (Ubuntu 22.04).
#
# CDM status: blocked after the two tries the prep prompt allowed (13 Nov 2026), built by try 3 (14 Nov 2026):
#   try 1: ImageMagick configure "libltdl is required for modules" (fixed: libltdl-dev, libgs-dev);
#   try 2: tlmgr "package upgreek not present in repository" (upgreek.sty ships in TeX Live package `was`).
# The cdm stage below holds the try-2 recipe with `upgreek` replaced by `was`. Try 3 (owner allowed, 14 Nov 2026) built it: exit 0, image id 41645de5df66.

# ---------------------------------------------------------------- base: Python eval, no CDM
FROM ubuntu:22.04 AS os
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=/tmp/hf
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.10 python3.10-venv python3-pip ghostscript wget ca-certificates perl xz-utils \
      build-essential pkg-config libjpeg-dev libpng-dev libtiff-dev libwebp-dev \
      libfreetype6-dev libfontconfig1-dev fontconfig gsfonts libltdl-dev libgs-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3.10 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY pyproject.toml /workspace/pyproject.toml
RUN pip install --no-cache-dir pip==26.0.1 setuptools==82.0.1 wheel==0.46.3 \
    && python - <<'EOF' > /tmp/req.txt
import re
t = open("/workspace/pyproject.toml", encoding="utf-8").read()
block = re.search(r"^dependencies = \[(.*?)^\]", t, re.S | re.M).group(1)
print("\n".join(re.findall(r'"([^"]+)"', block)))
EOF
RUN pip install --no-cache-dir -r /tmp/req.txt pytest==8.3.4 && pip freeze > /opt/pip-freeze.txt

FROM os AS base
COPY . /workspace
WORKDIR /workspace
RUN python -c "from src.core.pipeline import run_config_file; print('OK')"
ENTRYPOINT ["python", "pdf_validation.py"]

# ---------------------------------------------------------------- cdm: adds ImageMagick + TeX Live (built 14 Nov 2026)
FROM os AS cdm
# ImageMagick 7.1.1-47 from source, PDF read/write allowed (README Option B step 4)
RUN cd /tmp && wget -q https://github.com/ImageMagick/ImageMagick/archive/refs/tags/7.1.1-47.tar.gz \
    && tar xzf 7.1.1-47.tar.gz && cd ImageMagick-7.1.1-47 \
    && ./configure --with-modules --enable-shared --with-gslib \
         --with-gs-font-dir=/usr/share/fonts/type1/gsfonts --prefix=/usr/local >/dev/null \
    && make -j"$(nproc)" >/dev/null && make install >/dev/null && ldconfig \
    && P=$(find /usr/local/etc/ImageMagick-7 -name policy.xml | head -1) \
    && if [ -n "$P" ]; then sed -i 's|<policy domain="coder" rights="none" pattern="PDF" />|<policy domain="coder" rights="read\|write" pattern="PDF" />|' "$P"; fi \
    && cd / && rm -rf /tmp/ImageMagick-7.1.1-47 /tmp/7.1.1-47.tar.gz
# TeX Live 2025 from the frozen archive; small scheme plus every package the CDM templates load
ARG TL_REPO=https://ftp.math.utah.edu/pub/tex/historic/systems/texlive/2025/tlnet-final
RUN cd /tmp && wget -q ${TL_REPO}/install-tl-unx.tar.gz && mkdir tl && tar xzf install-tl-unx.tar.gz -C tl --strip-components=1 \
    && printf 'selected_scheme scheme-small\nTEXDIR /usr/local/texlive/2025\nTEXMFLOCAL /usr/local/texlive/texmf-local\nTEXMFSYSVAR /usr/local/texlive/2025/texmf-var\nTEXMFSYSCONFIG /usr/local/texlive/2025/texmf-config\ninstopt_adjustpath 0\ntlpdbopt_install_docfiles 0\ntlpdbopt_install_srcfiles 0\n' > tl.profile \
    && ./tl/install-tl --profile tl.profile --repository ${TL_REPO} >/tmp/tl-install.log 2>&1 \
    || (tail -40 /tmp/tl-install.log; exit 1)
ENV PATH=/usr/local/texlive/2025/bin/x86_64-linux:$PATH
RUN tlmgr option repository ${TL_REPO} \
    && tlmgr install collection-latexrecommended collection-fontsrecommended \
         cjk cjkutils arphic booktabs multirow was mathtools rsfs jknapltx soul framed caption colortbl \
         xcolor geometry amsfonts url tools graphics fontspec \
    && kpsewhich CJK.sty && kpsewhich c70gkai.fd && kpsewhich upgreek.sty && pdflatex --version | head -2
COPY . /workspace
WORKDIR /workspace
RUN python -c "from src.core.pipeline import run_config_file; print('OK')"
ENTRYPOINT ["python", "pdf_validation.py"]
