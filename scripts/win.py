import sys, numpy as np, soundfile as sf, sherpa_onnx as so
M="/tmp/claude-0/s/814671669669/scratchpad/models/sherpa-onnx-whisper-medium/medium-"
x,sr=sf.read(sys.argv[1],dtype='float32',always_2d=True); x=x.mean(1)
n=int(len(x)*16000/sr); y=np.interp(np.arange(n)*sr/16000,np.arange(len(x)),x).astype(np.float32); y/=np.abs(y).max()
rec=so.OfflineRecognizer.from_whisper(encoder=M+"encoder.int8.onnx",decoder=M+"decoder.int8.onnx",tokens=M+"tokens.txt",language="es",task="transcribe",num_threads=4)
for rg in sys.argv[2:]:
    a,b=map(float,rg.split('-')); t=a
    while t<b:
        s=rec.create_stream(); s.accept_waveform(16000,y[int(t*16000):int((t+4)*16000)]); rec.decode_stream(s)
        print(f"{t:6.1f} {s.result.text}",flush=True); t+=2
