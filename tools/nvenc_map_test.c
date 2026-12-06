/* Standalone NVENC qpDeltaMap probe (classic nv-codec-headers API, same
 * usage as FFmpeg's nvenc.c).
 * Encodes N frames of a constant pattern with qpDeltaMap filled with
 * <map_delta> and prints total bits. If the driver honors the map, the
 * +51 run must produce far fewer bits than the 0 run.
 *
 * Build:
 *   gcc -O2 nvenc_map_test.c -I/usr/local/include/ffnvcodec \
 *       -I/usr/local/cuda-13.0/include -lnvidia-encode -lcuda -o nvenc_map_test
 * Run:   ./nvenc_map_test <map_delta>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <nvEncodeAPI.h>

static NV_ENCODE_API_FUNCTION_LIST nv;
static void *h = NULL;

#define CK(call) do {                                                     \
    NVENCSTATUS _s = (call);                                              \
    if (_s != NV_ENC_SUCCESS) {                                           \
        fprintf(stderr, "FAIL %s: %d (%s)\n", #call, _s,                 \
                h && nv.nvEncGetLastErrorString ? nv.nvEncGetLastErrorString(h) : "?"); \
        exit(1);                                                          \
    }                                                                     \
} while (0)

int main(int argc, char **argv)
{
    int map_delta = argc > 1 ? atoi(argv[1]) : 0;
    int W = 1280, H = 720, N = 60, f, i;
    CUcontext cuctx;
    uint32_t drvver = 0;
    uint32_t mb_w = (W + 15) / 16, mb_h = (H + 15) / 16;
    int8_t *map;
    long total_bits = 0;

    GUID guids[16], encodeGUID, preset, prof;
    uint32_t nb_guids = 0, nb_preset = 0, nb_prof = 0;
    int found = 0;

    int dev;
    uint32_t nb_dev = 0;
    if (cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "cuInit failed\n"); return 1; }
    if (cuDeviceGetCount(&nb_dev) != CUDA_SUCCESS) { fprintf(stderr, "cuDeviceGetCount failed\n"); return 1; }
    memset(&nv, 0, sizeof(nv));
    nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    CK(NvEncodeAPICreateInstance(&nv));

    /* FFmpeg hardcodes the encode GUID (enumeration on this driver only
     * reports FACES/MEONLY) — do the same. */
    for (dev = 0; dev < (int)nb_dev && !found; dev++) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS ses;
        if (cuDevicePrimaryCtxRetain(&cuctx, dev) != CUDA_SUCCESS)
            continue;
        cuCtxSetCurrent(cuctx);

        memset(&ses, 0, sizeof(ses));
        ses.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        ses.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        ses.device = (void *)cuctx;
        ses.apiVersion = NVENCAPI_VERSION;
        if (nv.nvEncOpenEncodeSessionEx(&ses, &h) != NV_ENC_SUCCESS) { h = NULL; continue; }
        found = 1;
    }
    if (!found) { fprintf(stderr, "no encode session on any device\n"); return 1; }
    encodeGUID = NV_ENC_CODEC_H264_GUID;
    preset = NV_ENC_PRESET_P2_GUID;

    prof = NV_ENC_H264_PROFILE_MAIN_GUID;

    /* Seed the encode config from the driver's preset (as FFmpeg does),
     * then override RC. */
    NV_ENC_PRESET_CONFIG pc;
    memset(&pc, 0, sizeof(pc));
    pc.version = NV_ENC_PRESET_CONFIG_VER;
    pc.presetCfg.version = NV_ENC_CONFIG_VER;
    CK(nv.nvEncGetEncodePresetConfigEx(h, encodeGUID, preset,
                                       NV_ENC_TUNING_INFO_LOW_LATENCY, &pc));

    NV_ENC_CONFIG cfg = pc.presetCfg;
    cfg.profileGUID = prof;
    cfg.gopLength = 25;
    cfg.frameIntervalP = 1;                 /* no B frames */
    cfg.rcParams.version = NV_ENC_RC_PARAMS_VER;
    cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
    cfg.rcParams.constQP.qpInterP = 28;
    cfg.rcParams.constQP.qpInterB = 28;
    cfg.rcParams.constQP.qpIntra = 28;
    cfg.rcParams.qpMapMode = NV_ENC_QP_MAP_DELTA;

    NV_ENC_INITIALIZE_PARAMS init;
    memset(&init, 0, sizeof(init));
    init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = encodeGUID;
    init.presetGUID = preset;
    init.encodeWidth = W;
    init.encodeHeight = H;
    init.maxEncodeWidth = W;
    init.maxEncodeHeight = H;
    init.frameRateNum = 25;
    init.frameRateDen = 1;
    init.enablePTD = 1;
    init.tuningInfo = NV_ENC_TUNING_INFO_LOW_LATENCY;
    init.encodeConfig = &cfg;

    CK(nv.nvEncInitializeEncoder(h, &init));

    NV_ENC_CREATE_INPUT_BUFFER inbuf;
    memset(&inbuf, 0, sizeof(inbuf));
    inbuf.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
    inbuf.width = W;
    inbuf.height = H;
    inbuf.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    CK(nv.nvEncCreateInputBuffer(h, &inbuf));

    NV_ENC_CREATE_BITSTREAM_BUFFER bsbuf;
    memset(&bsbuf, 0, sizeof(bsbuf));
    bsbuf.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    CK(nv.nvEncCreateBitstreamBuffer(h, &bsbuf));

    map = malloc(mb_w * mb_h);
    memset(map, map_delta, mb_w * mb_h);

    for (f = 0; f < N; f++) {
        NV_ENC_LOCK_INPUT_BUFFER lb;
        memset(&lb, 0, sizeof(lb));
        lb.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
        lb.inputBuffer = inbuf.inputBuffer;
        CK(nv.nvEncLockInputBuffer(h, &lb));
        memset(lb.bufferDataPtr, 0x80, (size_t)lb.pitch * H * 3 / 2);
        CK(nv.nvEncUnlockInputBuffer(h, inbuf.inputBuffer));

        NV_ENC_PIC_PARAMS pic;
        memset(&pic, 0, sizeof(pic));
        pic.version = NV_ENC_PIC_PARAMS_VER;
        pic.inputBuffer = inbuf.inputBuffer;
        pic.outputBitstream = bsbuf.bitstreamBuffer;
        pic.inputWidth = W;
        pic.inputHeight = H;
        pic.inputPitch = W;
        pic.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
        pic.frameIdx = f;
        pic.inputTimeStamp = f;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.qpDeltaMap = map;

        CK(nv.nvEncEncodePicture(h, &pic));

        NV_ENC_LOCK_BITSTREAM lbs;
        memset(&lbs, 0, sizeof(lbs));
        lbs.version = NV_ENC_LOCK_BITSTREAM_VER;
        lbs.outputBitstream = bsbuf.bitstreamBuffer;
        CK(nv.nvEncLockBitstream(h, &lbs));
        total_bits += lbs.bitstreamSizeInBytes * 8;
        CK(nv.nvEncUnlockBitstream(h, bsbuf.bitstreamBuffer));

        CK(nv.nvEncDestroyBitstreamBuffer(h, bsbuf.bitstreamBuffer));
        memset(&bsbuf, 0, sizeof(bsbuf));
        bsbuf.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        CK(nv.nvEncCreateBitstreamBuffer(h, &bsbuf));
    }

    NV_ENC_PIC_PARAMS eos;
    memset(&eos, 0, sizeof(eos));
    eos.version = NV_ENC_PIC_PARAMS_VER;
    eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    eos.outputBitstream = bsbuf.bitstreamBuffer;
    eos.inputDuration = 0;
    CK(nv.nvEncEncodePicture(h, &eos));

    printf("map_delta=%d total_bits=%ld\n", map_delta, total_bits);
    nv.nvEncDestroyBitstreamBuffer(h, bsbuf.bitstreamBuffer);
    nv.nvEncDestroyInputBuffer(h, inbuf.inputBuffer);
    nv.nvEncDestroyEncoder(h);
    return 0;
}
