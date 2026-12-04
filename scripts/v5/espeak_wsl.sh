#!/usr/bin/env bash
# Ubuntu 24.04 WSL helper. Bootstrap extracts fixed distribution packages
# to a user cache and allows Windows Python to consume the synthesized WAV.
set -euo pipefail

cache="${XDG_CACHE_HOME:-$HOME/.cache}/geopolicy-v5-espeak"
if [[ "${1:-}" == "--bootstrap" ]]; then
    mkdir -p "$cache"
    cd "$cache"
    apt download \
        espeak-ng=1.51+dfsg-12build1 \
        libespeak-ng1=1.51+dfsg-12build1 \
        espeak-ng-data=1.51+dfsg-12build1 \
        libpcaudio0=1.2-2build3 libsonic0=0.2.0-13build1 \
        libasound2t64=1.2.11-1build2 libpulse0=1:16.1+dfsg1-2ubuntu10 \
        libsndfile1=1.2.2-1ubuntu5 libasyncns0=0.8-6build4 \
        libx11-xcb1=2:1.8.7-1build1 libflac12t64=1.4.3+ds-2.1ubuntu2 \
        libmp3lame0=3.100-6build1 libmpg123-0t64=1.32.5-1ubuntu1.1 \
        libogg0=1.3.5-3build1 libopus0=1.4-1build1 \
        libvorbis0a=1.3.7-1build3 libvorbisenc2=1.3.7-1build3
    for package in ./*.deb; do
        dpkg-deb -x "$package" root
    done
    set -- --version
fi

libraries="$cache/root/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$libraries:$libraries/pulseaudio"
export ESPEAK_DATA_PATH="$libraries"
exec "$cache/root/usr/bin/espeak-ng" "$@"
