import sys, numpy as np, soundfile as sf, sherpa_onnx as so
M="/tmp/claude-0/s/814671669669/scratchpad/models/sherpa-onnx-spleeter-2stems-fp16/"
cfg=so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(
  spleeter=so.OfflineSourceSeparationSpleeterModelConfig(vocals=M+"vocals.fp16.onnx",accompaniment=M+"accompaniment.fp16.onnx"),num_threads=4))
sep=so.OfflineSourceSeparation(cfg)
x,sr=sf.read(sys.argv[1],dtype='float32',always_2d=True)
out=sep.process(sample_rate=sr,samples=np.ascontiguousarray(x.T))
print(sep.output_sample_rate if hasattr(sep,'output_sample_rate') else '', out.sample_rate, len(out.stems))
v=np.array(out.stems[0].data); sf.write(sys.argv[2],v.T,out.sample_rate); a=np.array(out.stems[1].data); sf.write(sys.argv[3],a.T,out.sample_rate)
