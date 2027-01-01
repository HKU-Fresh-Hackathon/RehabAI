#!/bin/zsh
cd "${0:A:h}/.." || exit 1
.venv/bin/python -m member1.cv.camera_demo "$@"
