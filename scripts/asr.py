import sys, json, numpy as np, soundfile as sf, sherpa_onnx as so
M="/tmp/claude-0/s/814671669669/scratchpad/models/"
x,sr=sf.read(sys.argv[1],dtype='float32',always_2d=True); x=x.mean(1)
# resample to 16k
import math
n=int(len(x)*16000/sr); t=np.arange(n)*sr/16000; y=np.interp(t,np.arange(len(x)),x).astype(np.float32)
y=y/ (np.abs(y).max()+1e-9)*0.9
vc=so.VadModelConfig(); vc.silero_vad.model=M+"silero_vad.onnx"; vc.silero_vad.threshold=0.4
vc.silero_vad.min_silence_duration=0.35; vc.silero_vad.min_speech_duration=0.3; vc.silero_vad.max_speech_duration=12; vc.sample_rate=16000
vad=so.VoiceActivityDetector(vc,buffer_size_in_seconds=600)
W=M+"sherpa-onnx-whisper-medium/medium-"
rec=so.OfflineRecognizer.from_whisper(encoder=W+"encoder.int8.onnx",decoder=W+"decoder.int8.onnx",tokens=W+"tokens.txt",language="es",task="transcribe",num_threads=4)
segs=[]
ws=vc.silero_vad.window_size
for i in range(0,len(y),ws):
    vad.accept_waveform(y[i:i+ws])
vad.flush()
while not vad.empty():
    s=vad.front; st=s.start/16000; d=np.array(s.samples,dtype=np.float32)
    strm=rec.create_stream(); strm.accept_waveform(16000,d); rec.decode_stream(strm)
    segs.append(dict(start=round(st,2),end=round(st+len(d)/16000,2),text=strm.result.text.strip()))
    print(segs[-1],flush=True); vad.pop()
json.dump(segs,open(sys.argv[2],'w'),ensure_ascii=False,indent=1)
