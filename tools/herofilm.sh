#!/bin/bash
# Moving title backdrops: a slow camera drift per jump, cross-faded into a seamless loop. public/assets/ui/hero/<site>.mp4 + matching .jpg poster.
#   tools/herofilm.sh [site ...]     SECS=11 FADE=1.5
cd "$(dirname "$0")/.."; T=$(mktemp -d); FF=$(tools/py.sh -c "import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())"); S=${SECS:-11}; X=${FADE:-1.5}
# start camera -> end camera: x,z,y(MSL) or alt, heading, pitch, fov
move() { case $1 in
  palm) echo "{x:-640,z:2340,y:640,h:333,p:-9,fov:55}|{x:-470,z:2160,y:600,h:338,p:-9,fov:55}";;
  alps) echo "{x:-80,z:-1760,y:1255,h:166,p:-3,fov:58}|{x:-20,z:-1580,y:1235,h:169,p:-3,fov:58}";;
  canyon) echo "{x:-3400,z:520,y:2390,h:71,p:-11,fov:52}|{x:-3170,z:440,y:2350,h:74,p:-11,fov:52}";;
  everest) echo "{x:-930,z:1540,y:5900,h:32,p:-5,fov:42}|{x:-760,z:1400,y:5920,h:34,p:-5,fov:42}";;
  giza) echo "{x:245,z:705,y:138,h:9,p:-2,fov:43}|{x:300,z:600,y:131,h:11,p:-2,fov:43}";;
esac; }
for s in "${@:-palm alps canyon everest giza}"; do for k in $s; do
  IFS='|' read -r A B <<< "$(move $k)"; D=$(echo "$S + $X" | bc)
  E="(()=>{const e=__dev.e,A=$A,B=$B,n=Math.round($D*30);let i=0;e.quality.clouds=3;e.quality.vegetation=3;const m={};const put=()=>{const u=Math.min(1,i/n);for(const q in A)m[q]=A[q]+(B[q]-A[q])*u;const cut=e.cutTo;e.cutTo=()=>{};__dev.cam(m);e.cutTo=cut;};put();e.cutTo();const st=__dev.step;__dev.step=async(c,d)=>{for(let j=0;j<c;j++){await st(1,d);if(window.__roll){i++;put();}}};return 1})()"
  node tools/shot.mjs world --q "site=$k&scale=1&film=1" --size 1920x1080 --video "$T/$k.mp4" --secs "$D" --fps 30 --timeout 400 --eval "$E;window.__roll=true;1" 2>&1 | grep -E "ERR|EXC|saved"
  # loop: the last X seconds dissolve into the first X
  $FF -y -loglevel error -i "$T/$k.mp4" -filter_complex "[0:v]split[a][b];[a]trim=start=$X,setpts=PTS-STARTPTS[m];[b]trim=0:$X,setpts=PTS-STARTPTS[h];[m][h]xfade=transition=fade:duration=$X:offset=$(echo "$S - $X" | bc),format=yuv420p[v]" -map "[v]" -an -c:v libx264 -crf ${CRF:-22} -preset slow -x264-params keyint=600:min-keyint=600:scenecut=0 -movflags +faststart "public/assets/ui/hero/$k.mp4"
  $FF -y -loglevel error -i "public/assets/ui/hero/$k.mp4" -frames:v 1 -q:v 3 "public/assets/ui/hero/$k.jpg"; ls -la "public/assets/ui/hero/$k.mp4" | awk '{printf "%s %.1f MB\n",$NF,$5/1e6}'
done; done; rm -rf "$T"
