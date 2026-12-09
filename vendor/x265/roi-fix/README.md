# x265 4.2 ROI (quantOffsets) lifetime fix

Crash: ffmpeg qp_probe -> libx265 set_roi -> x265_picture.quantOffsets ->
x265 Encoder::encode memcpy at encoder.cpp:1792, destination NULL
(mitigated: memcpy_erms rdi=0x20, rdx=14272).

Root cause: Frame::create allocates m_quantOffsets only when the input
picture carries quantOffsets. A Frame first created behind a NULL-offsets
input (e.g. the first frames before ROI side data, drain/dup paths) is
recycled via m_dpb->m_freeList; when it later serves an input WITH offsets,
encoder.cpp:1792 memcpys into m_quantOffsets == NULL -> SIGSEGV.
Reproduces on x265 3.5 and 4.2, all presets with aqMode>0, any nonzero
offset; aqMode=0 skips ROI (actuator inert).

Fix (this dir = patched encoder.cpp + frame.cpp):
1. encoder.cpp reuse branch: allocate m_quantOffsets on demand when the
   input carries offsets and the recycled frame has none.
2. encoder.cpp memcpy: guard `inFrame[0]->m_quantOffsets != NULL`.
3. frame.cpp destroy(): NULL m_quantOffsets after delete[] (hygiene).

Build: cmake -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=on -DENABLE_CLI=off
../source && make -j 32 && sudo make install (prefix /usr/local); ffmpeg-src
configured with --extra-cflags='-I/usr/local/include ...'
--extra-ldflags='-L/usr/local/lib ...' so libx265.so.217 (4.2) is linked;
sudo ldconfig after install.

Validation (2026-12-09): full 26s 4K->720p qp_probe encodes at crf 18/22/26
exit 0, 648 frames, decode clean (no cu_qp_delta / ref warnings).
