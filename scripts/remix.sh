#!/bin/bash
# usage: remix.sh name
set -e
cd /tmp/claude-0/s/814671669669/scratchpad/w
n=$1
python3 ../scripts/sep.py $n.wav $n.voc.wav $n.acc.wav
FC="[0:a]highpass=f=95,equalizer=f=280:t=q:w=1.1:g=-2,equalizer=f=3200:t=q:w=1.3:g=2.2,equalizer=f=11000:t=h:w=0.7:g=1.5,acompressor=threshold=-22dB:ratio=2.5:attack=6:release=90:makeup=1.5,volume=1.1[v0];
[v0]asplit[vd][vw];[vw]aecho=0.8:0.6:95|140:0.10|0.07,highpass=f=300,volume=0.6,pan=stereo|c0=c0|c1=0.6*c1,haas=level_in=1:side_gain=1:middle_source=left[vr];
[vd][vr]amix=inputs=2:weights=1 0.35:normalize=0[voc];
[1:a]asplit[al][ah];[al]lowpass=f=140,pan=mono|c0=0.5*c0+0.5*c1,pan=stereo|c0=c0|c1=c0,equalizer=f=60:t=q:w=1:g=1.5[lo];
[ah]highpass=f=140,extrastereo=m=1.35:c=false,equalizer=f=9500:t=h:w=0.7:g=1.2[hi];
[lo][hi]amix=inputs=2:normalize=0[acc];
[voc][acc]amix=inputs=2:weights=1.05 1:normalize=0,acompressor=threshold=-14dB:ratio=1.8:attack=20:release=200:makeup=1,alimiter=limit=0.95:attack=3:release=60:level=false"
ffmpeg -v error -y -i $n.voc.wav -i $n.acc.wav -filter_complex "$FC" -ar 48000 -c:a pcm_f32le $n.pre.wav
J=$(ffmpeg -hide_banner -i $n.pre.wav -af loudnorm=I=-14:TP=-1:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
gi(){ echo "$J" | python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])"; }
ffmpeg -v error -y -i $n.pre.wav -af "loudnorm=I=-14:TP=-1:LRA=11:measured_I=$(gi input_i):measured_TP=$(gi input_tp):measured_LRA=$(gi input_lra):measured_thresh=$(gi input_thresh):offset=$(gi target_offset):linear=true,aresample=48000" -c:a pcm_s24le $n.remix.wav
ffmpeg -hide_banner -i $n.remix.wav -af ebur128=peak=true -f null - 2>&1 | grep -E "I:|Peak:" | tail -2
