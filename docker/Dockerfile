FROM crzynik/swatch-nginx:latest as nginx

# Pinned to bookworm rather than the floating `python:3` tag: that tag has
# already drifted to Debian trixie, which dropped the libpcre3 package
# entirely (Debian's phasing out legacy PCRE1 in favor of PCRE2) -- but the
# crzynik/swatch-nginx binary above is linked against libpcre.so.3, so it
# needs a Debian release that still ships it. Pinning avoids this breaking
# again on a future rebuild if the tag drifts further.
# Python pinned to 3.14 too: python:3-bookworm moved to 3.15 on
# 2026-10-12 and onnxruntime (openWakeWord) has no 3.15 wheels yet, so
# `pip install` failed. Raise this once it does.
FROM python:3.14-bookworm

# install dependencies
COPY requirements.txt /requirements.txt
COPY requirements_dev.txt /requirements_dev.txt
COPY requirements_gesture.txt /requirements_gesture.txt

ENV OPENCV_VERSION="4.5.1"
ENV FLASK_ENV=development

# ffmpeg is used to pull audio from camera RTSP streams for audio_monitors.
# libpcre3 provides libpcre.so.3, which the nginx binary above needs.
# libegl1/libgles2: mediapipe (voice satellite gestures) loads libEGL even on
# the CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libpcre3 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install -r requirements.txt \
    && pip install --no-deps -r requirements_gesture.txt

COPY --from=nginx /usr/local/nginx/ /usr/local/nginx/

# build swatch frontend
WORKDIR /opt/swatch/

COPY swatch swatch/
COPY web/build/web frontend/
COPY migrations migrations/

COPY docker/rootfs /

# general docker

EXPOSE 4500

CMD ["python3", "-u", "-m", "swatch"]
