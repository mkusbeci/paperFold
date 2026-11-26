#!/bin/bash
# headless screenshot of a GUI page (isolated profile): scripts/shoot.sh <path> <out.png> [virtual-ms]
CH="/c/Program Files/Google/Chrome/Application/chrome.exe"
PROF=$(cygpath -w "${TMP:-/tmp}/pf_chrome_profile")
"$CH" --headless=new --user-data-dir="$PROF" --no-first-run --use-angle=swiftshader --enable-unsafe-swiftshader \
  --window-size=${W:-1800},${H:-1100} --virtual-time-budget=${3:-30000} --screenshot="$(cygpath -w "$PWD/$2")" "http://127.0.0.1:5000$1" >/dev/null 2>&1
echo "$2"
