/*
 * dvbsub2text — convert DVB-SUB (EN 300 743) bitmap subtitle events into text
 * subtitle events (SUBTITLE_ASS rects, consumable by webvtt/srt/ass encoders)
 * via OCR on the composited glyph pixels.
 *
 * Input pads : one SUBTITLE pad. Frames are fftools' AVSubtitle-wrapped
 *              AVFrames (frame->buf[0] = AVSubtitle*) from a dvb_subtitle
 *              stream; heartbeat frames (frame->opaque == 1, no buf[0]) are
 *              forwarded untouched.
 * Output pad : SUBTITLE. Emits one AVSubtitle with a single SUBTITLE_ASS rect
 *              whose ass string carries the recognized text.
 *
 * Options:
 *   pid    source DVB-SUB PID (informational; stamped into logs, -1 = unset)
 *   lang   language tag selecting the vocabulary/model (e.g. "fre")
 *   model  path to the OCR model (ONNX); empty = built-in stub backend
 *   stub_text  text emitted by the stub backend (default marks pid/lang)
 *
 * The OCR backend seam is dvbsub_ocr(): pixels in, UTF-8 text out. Stage 1
 * ships the stub so the full TS->filter->WebVTT path is testable before the
 * trained model is linked in (ONNX Runtime).
 */

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <dlfcn.h>

#include "libavutil/common.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/avstring.h"
#include "libavutil/intreadwrite.h"
#include "libavcodec/avcodec.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "avfilter_internal.h"

#include "onnxruntime_c_api.h"

#define FRAME_OPAQUE_SUB_HEARTBEAT 1   /* fftools ffmpeg.h enum value */

/* ONNX Runtime backend handle (dlopen'd, no link-time dependency) */
typedef struct OrtBackend {
    void *dl;
    const OrtApi *api;
    OrtEnv           *env;
    OrtSessionOptions *opts;
    OrtSession       *sess;
    OrtMemoryInfo    *mem;
    char     *vocab;        /* UTF-8 codepoints, index i -> vocab char */
    int       n_vocab;      /* codepoint count (blank = n_vocab) */
    uint32_t *voff;         /* byte offset of codepoint i */
    uint32_t *vlen;         /* byte length  of codepoint i */
    int       img_h;        /* model input height */
    int       max_w;        /* fixed export width (graph input W) */
    int       is_parseq;    /* 1 = PARSeq ViT backend (fixed 3x img_h x img_w) */
    int       img_w;        /* PARSeq fixed input width */
    int       n_class;      /* PARSeq logit classes (head out_features) */
    char    **hmap;         /* PARSeq head idx -> UTF-8 token ('' = special) */
    int       n_hmap;
    char     *in_name;      /* graph input name (read from session) */
    char     *out_name;     /* graph output name (read from session) */
    int       is_ppocrv4;   /* PP-OCRv4 SVTR_LCNet: 3ch, dynamic W, [1,T,C] */
    uint8_t  *allowed;      /* per-class CTC mask, blank (=n_vocab) always allowed */
    int       is_bucket;    /* width bucket: dl/env/opts/vocab/allowed shared
                             * with the primary backend — free only sess+in_name */
} OrtBackend;

typedef struct DVbsub2TextContext {
    const AVClass *class;
    int pid;                  /* source PID, informational */
    char *lang;               /* language selecting vocab/model */
    char *model;              /* ONNX model path (empty = stub) */
    char *vocab_file;         /* vocab text file (UTF-8) for the ONNX backend */
    char *charset_file;       /* allowed chars (CTC decode mask), default = all */
    char *ort_lib;            /* libonnxruntime shared lib for dlopen */
    int   cuda;               /* 1 = append CUDA EP (GPU build required) */
    int   cuda_device;        /* CUDA device id when cuda=1 */
    int   fp16;               /* 1 = feed FLOAT16 input tensor (fp16 export) */
    char *stub_text;

    /* inference state */
    OrtBackend *backend;
    OrtBackend *bk[6];          /* CRNN width buckets (ascending max_w,
                                 * from <model>_w<N>.onnx siblings) */
    int nbk;

    /* timeline engine state (one filter instance per PID) */
    char    *pending_text; /* text of the composition awaiting final-event check */
    int64_t  pending_pts;  /* packet PTS (µs) of that composition */
    int      have_pending;
    int64_t  last_pts;     /* packet PTS (µs) of the last seen packet */
    int      have_last;
} DVbsub2TextContext;

#define OFFSET(x) offsetof(DVbsub2TextContext, x)
#define FLAGS AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM

static const AVOption dvbsub2text_options[] = {
    { "pid",       "source DVB-SUB PID (informational)",  OFFSET(pid),       AV_OPT_TYPE_INT,    { .i64 = -1 }, -1, 0x1FFF, FLAGS },
    { "lang",      "language tag for vocab/model",        OFFSET(lang),      AV_OPT_TYPE_STRING, { .str = "und" }, 0, 0, FLAGS },
    { "model",     "OCR model path (empty = stub)",       OFFSET(model),     AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "vocab",     "vocab file for ONNX backend",         OFFSET(vocab_file),AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "charset",   "allowed chars file (CTC decode mask)", OFFSET(charset_file), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "ort_lib",   "libonnxruntime shared lib path",      OFFSET(ort_lib),   AV_OPT_TYPE_STRING, { .str = "libonnxruntime.so" }, 0, 0, FLAGS },
    { "cuda",      "use CUDA EP (needs GPU ort build)",    OFFSET(cuda),      AV_OPT_TYPE_INT,    { .i64 = 0 }, 0, 1, FLAGS },
    { "fp16",      "feed fp16 input (model exported fp16)", OFFSET(fp16),     AV_OPT_TYPE_INT,    { .i64 = 0 }, 0, 1, FLAGS },
    { "cuda_device", "CUDA device id for cuda=1",         OFFSET(cuda_device), AV_OPT_TYPE_INT,  { .i64 = 0 }, 0, 15, FLAGS },
    { "stub_text", "text emitted by stub backend",        OFFSET(stub_text), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(dvbsub2text);

/* ---------------------------------------------------------------- OCR seam */

/* ------------------------------------------------- ONNX Runtime backend impl */

static void ort_backend_free(OrtBackend *b)
{
    if (!b)
        return;
    if (b->is_bucket) {   /* shares env/opts/vocab/allowed/dl with primary */
        if (b->api && b->sess)
            b->api->ReleaseSession(b->sess);
        av_freep(&b->in_name);
        av_freep(&b->out_name);
        av_free(b);
        return;
    }
    if (b->api && b->sess)
        b->api->ReleaseSession(b->sess);
    if (b->api && b->opts)
        b->api->ReleaseSessionOptions(b->opts);
    if (b->api && b->env)
        b->api->ReleaseEnv(b->env);
    if (b->api && b->mem)
        b->api->ReleaseMemoryInfo(b->mem);
    av_freep(&b->vocab);
    av_freep(&b->voff);
    av_freep(&b->vlen);
    av_freep(&b->allowed);
    av_freep(&b->in_name);
    av_freep(&b->out_name);
    if (b->hmap) {
        int i;
        for (i = 0; i < b->n_hmap; i++)
            av_freep(&b->hmap[i]);
        av_freep(&b->hmap);
    }
    if (b->dl)
        dlclose(b->dl);
    av_free(b);
}

static int utf8_len(uint8_t b)
{
    if (b < 0x80) return 1;
    if (b < 0xE0) return 2;
    if (b < 0xF0) return 3;
    return 4;
}

/* Load vocab.txt (UTF-8, one line) into the backend's codepoint table. */
static int load_vocab(AVFilterContext *ctx, OrtBackend *b, const char *path)
{
    FILE *f = fopen(path, "rb");
    long n;
    char *buf;
    if (!f) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: cannot open vocab '%s'\n", path);
        return AVERROR(errno);
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = av_malloc(n + 1);
    if (!buf) { fclose(f); return AVERROR(ENOMEM); }
    n = fread(buf, 1, n, f);
    fclose(f);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r'))
        n--;
    buf[n] = 0;

    /* split into codepoints */
    b->vocab = buf;
    b->n_vocab = 0;
    for (long i = 0; i < n; ) {
        int l = utf8_len((uint8_t)buf[i]);
        if (i + l > n)
            break;
        i += l;
        b->n_vocab++;
    }
    b->voff = av_malloc(b->n_vocab * sizeof(*b->voff));
    b->vlen = av_malloc(b->n_vocab * sizeof(*b->vlen));
    if (!b->voff || !b->vlen)
        return AVERROR(ENOMEM);
    for (int i = 0, ci = 0; i < n && ci < b->n_vocab; ci++) {
        int l = utf8_len((uint8_t)buf[i]);
        b->voff[ci] = i;
        b->vlen[ci] = l;
        i += l;
    }
    av_log(ctx, AV_LOG_VERBOSE, "dvbsub2text: vocab %d codepoints\n", b->n_vocab);
    return 0;
}

/* Load a CRNN width-bucket graph (<model>_w<N>.onnx) sharing env/opts/vocab/
 * mask with the primary backend. Decode semantics identical: decode cuts at
 * x_len/4 so the extra padding of larger graphs is ignored; smaller W = fewer
 * GRU serial steps (T=W/4) = lower latency. "File missing" is success. */
static int ort_bucket_add(AVFilterContext *ctx, DVbsub2TextContext *s,
                          OrtBackend *prim, const char *path)
{
    OrtBackend *b;
    OrtStatus *st;
    char meta_path[4200];
    int max_w = 0;

    if (s->nbk >= (int)FF_ARRAY_ELEMS(s->bk))
        return 0;
    snprintf(meta_path, sizeof(meta_path), "%s.meta.json", path);
    {
        FILE *mf = fopen(meta_path, "rb");
        char mbuf[4096];
        size_t mn;
        char *p;
        if (!mf)
            return 0;
        mn = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
        mbuf[mn] = 0;
        fclose(mf);
        p = strstr(mbuf, "\"max_w\"");
        if (p)
            sscanf(strchr(p, ':') + 1, " %d", &max_w);
    }
    if (max_w <= 0 || max_w >= prim->max_w)
        return 0;   /* primary graph is already the narrowest at this width */

    b = av_mallocz(sizeof(*b));
    if (!b)
        return AVERROR(ENOMEM);
    b->is_bucket = 1;
    b->dl    = prim->dl;
    b->api   = prim->api;
    b->env   = prim->env;
    b->opts  = prim->opts;
    b->mem   = prim->mem;
    b->vocab = prim->vocab;
    b->voff  = prim->voff;
    b->vlen  = prim->vlen;
    b->allowed = prim->allowed;
    b->n_vocab = prim->n_vocab;
    b->img_h   = prim->img_h;
    b->max_w   = max_w;
    st = b->api->CreateSession(b->env, path, b->opts, &b->sess);
    if (st) {
        av_log(ctx, AV_LOG_WARNING, "dvbsub2text: bucket CreateSession('%s') failed: %s\n",
               path, b->api->GetErrorMessage(st));
        b->api->ReleaseStatus(st);
        av_free(b);
        return 0;   /* fall back to wider graphs */
    }
    {
        OrtAllocator *arena = NULL;
        char *nm = NULL;
        st = b->api->CreateAllocator(b->sess, b->mem, &arena);
        if (!st)
            st = b->api->SessionGetInputName(b->sess, 0, arena, &nm);
        if (!st && nm)
            b->in_name = av_strdup(nm);
        if (st)
            b->api->ReleaseStatus(st);
        if (arena)
            b->api->ReleaseAllocator(arena);
        if (!b->in_name)
            b->in_name = av_strdup("image");
    }
    {   /* insert ascending by max_w */
        int i = s->nbk;
        while (i > 0 && s->bk[i - 1]->max_w > max_w)
            s->bk[i] = s->bk[i - 1], i--;
        s->bk[i] = b;
        s->nbk++;
    }
    av_log(ctx, AV_LOG_INFO, "dvbsub2text: width bucket %s (W=%d)\n", path, max_w);
    return 0;
}

static int ort_init(AVFilterContext *ctx)
{
    DVbsub2TextContext *s = ctx->priv;
    OrtBackend *b;
    const OrtApiBase *(*GetApiBase)(void);
    OrtStatus *st;
    char meta_path[4200];

    b = av_mallocz(sizeof(*b));
    if (!b)
        return AVERROR(ENOMEM);

    b->dl = dlopen(s->ort_lib && s->ort_lib[0] ? s->ort_lib : "libonnxruntime.so",
                   RTLD_NOW | RTLD_LOCAL);
    if (!b->dl) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: dlopen('%s') failed: %s\n",
               s->ort_lib, dlerror());
        av_free(b);
        return AVERROR(EINVAL);
    }
    GetApiBase = (const OrtApiBase *(*)(void))dlsym(b->dl, "OrtGetApiBase");
    if (!GetApiBase) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: dlsym(OrtGetApiBase) failed\n");
        dlclose(b->dl);
        av_free(b);
        return AVERROR(EINVAL);
    }
    b->api = GetApiBase()->GetApi(ORT_API_VERSION);
    if (!b->api) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: GetApi(%d) failed\n", ORT_API_VERSION);
        dlclose(b->dl);
        av_free(b);
        return AVERROR(EINVAL);
    }

    av_log(ctx, AV_LOG_INFO, "dvbsub2text: ort lib %s\n", GetApiBase()->GetVersionString());
    st = b->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "dvbsub2text", &b->env);
    if (st) { av_log(ctx, AV_LOG_ERROR, "ort CreateEnv: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); av_free(b); return AVERROR(EINVAL); }
    st = b->api->CreateSessionOptions(&b->opts);
    if (st) { av_log(ctx, AV_LOG_ERROR, "ort CreateSessionOptions: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); av_free(b); return AVERROR(EINVAL); }
    if (s->cuda) {  /* GPU build appends CUDA EP; CPU build fails cleanly
                     * and we fall back to the default CPU EP */
        OrtCUDAProviderOptionsV2 *co = NULL;
        char did[16];
        const char *keys[] = { "device_id" };
        const char *vals[1];
        snprintf(did, sizeof(did), "%d", s->cuda_device);
        vals[0] = did;
        st = b->api->CreateCUDAProviderOptions(&co);
        if (!st)
            st = b->api->UpdateCUDAProviderOptions(co, keys, vals, 1);
        if (!st)
            st = b->api->SessionOptionsAppendExecutionProvider_CUDA_V2(b->opts, co);
        if (st) {
            av_log(ctx, AV_LOG_WARNING, "dvbsub2text: CUDA EP append failed (%s) — CPU EP fallback\n",
                   b->api->GetErrorMessage(st));
            b->api->ReleaseStatus(st);
            st = 0;
        } else {
            av_log(ctx, AV_LOG_INFO, "dvbsub2text: CUDA EP enabled (device %d)\n",
                   s->cuda_device);
        }
        if (co)
            b->api->ReleaseCUDAProviderOptions(co);
    }
    st = b->api->CreateMemoryInfo_V2("cpu", OrtMemoryInfoDeviceType_CPU, 0, 0,
                                     OrtDeviceMemoryType_DEFAULT, 0,
                                     OrtDeviceAllocator, &b->mem);
    if (st) { av_log(ctx, AV_LOG_ERROR, "ort CreateMemoryInfo_V2: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); av_free(b); return AVERROR(EINVAL); }
    st = b->api->CreateSession(b->env, s->model, b->opts, &b->sess);
    if (st) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: CreateSession('%s') failed: %s\n",
               s->model, b->api->GetErrorMessage(st));
        b->api->ReleaseStatus(st);
        ort_backend_free(b);
        return AVERROR(EINVAL);
    }

    {   /* graph input/output names vary per export ("input" for CRNN,
         * "image" for parseq, "x"/"softmax_2.tmp_0" for ppocrv4): read them
         * from the session so Run() always matches */
        OrtAllocator *arena = NULL;
        char *nm = NULL;
        st = b->api->CreateAllocator(b->sess, b->mem, &arena);
        if (!st)
            st = b->api->SessionGetInputName(b->sess, 0, arena, &nm);
        if (!st && nm)
            b->in_name = av_strdup(nm);
        if (st)
            b->api->ReleaseStatus(st);
        st = 0;
        nm = NULL;
        if (!st)
            st = b->api->SessionGetOutputName(b->sess, 0, arena, &nm);
        if (!st && nm)
            b->out_name = av_strdup(nm);
        if (st)
            b->api->ReleaseStatus(st);
        if (arena)
            b->api->ReleaseAllocator(arena);
        if (!b->in_name)
            b->in_name = av_strdup("image");
        if (!b->out_name)
            b->out_name = av_strdup("logits");
    }

    b->img_h = 48;
    b->max_w = 1024;
    b->img_w = 128;
    snprintf(meta_path, sizeof(meta_path), "%s.meta.json", s->model);
    {
        FILE *mf = fopen(meta_path, "rb");
        if (mf) {
            char mbuf[4096];
            size_t mn = fread(mbuf, 1, sizeof(mbuf) - 1, mf);
            mbuf[mn] = 0;
            fclose(mf);
            char *p = strstr(mbuf, "\"arch\"");
            if (p && strstr(p, "parseq"))
                b->is_parseq = 1;
            if (p && strstr(p, "ppocrv4"))
                b->is_ppocrv4 = 1;
            p = strstr(mbuf, "\"img_h\"");
            if (p)
                sscanf(strchr(p, ':') + 1, " %d", &b->img_h);
            p = strstr(mbuf, "\"max_w\"");
            if (p)
                sscanf(strchr(p, ':') + 1, " %d", &b->max_w);
            p = strstr(mbuf, "\"img_w\"");
            if (p)
                sscanf(strchr(p, ':') + 1, " %d", &b->img_w);
            /* PARSeq: head_tokens = JSON array of 1-3 char tokens, index 0 =
             * <eos> stop marker; 1.. = vocab codepoints (index 1 == vocab 0). */
            if (b->is_parseq) {
                p = strstr(mbuf, "\"head_tokens\"");
                if (p && (p = strchr(p, '[')) != NULL) {
                    int cap = 256, n = 0;   /* vocab not loaded yet */
                    b->hmap = av_calloc(cap, sizeof(*b->hmap));
                    while (n < cap && (p = strchr(p + 1, '"')) != NULL) {
                        char q[8];
                        int l = 0;
                        p++;
                        while (*p && *p != '"' && l < 6) {
                            if (*p == '\\' && p[1]) {
                                q[l++] = p[1];   /* JSON escape: \" \\ \/ */
                                p += 2;
                            } else {
                                q[l++] = *p++;
                            }
                        }
                        q[l] = 0;
                        b->hmap[n] = av_strdup(l ? q : "");
                        n++;
                        p = strchr(p, '"');
                        if (!p)
                            break;
                    }
                    b->n_hmap = n;
                }
                if (b->n_hmap < 2) {
                    av_log(ctx, AV_LOG_ERROR, "dvbsub2text: parseq meta missing head_tokens\n");
                    ort_backend_free(b);
                    return AVERROR(EINVAL);
                }
                b->n_class = b->n_hmap;
                av_log(ctx, AV_LOG_INFO, "dvbsub2text: parseq backend (%dx%d, %d classes)\n",
                       b->img_h, b->img_w, b->n_class);
            }
        }
    }

    if (!s->vocab_file || !s->vocab_file[0]) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: model set but vocab unset\n");
        ort_backend_free(b);
        return AVERROR(EINVAL);
    }
    if (load_vocab(ctx, b, s->vocab_file) < 0) {
        av_log(ctx, AV_LOG_ERROR, "dvbsub2text: load_vocab('%s') failed\n",
               s->vocab_file);
        ort_backend_free(b);
        return AVERROR(EINVAL);
    }

    /* CTC decode mask: chars allowed for this stream (blank always allowed).
     * MUST be built from the TRAINING manifests' charset union — a mask
     * missing real-broadcast glyphs (' - % £ $ @) forces the model to drop
     * them. Default (no charset file): everything allowed. */
    b->allowed = av_malloc(b->n_vocab + 1);
    if (!b->allowed) {
        ort_backend_free(b);
        return AVERROR(ENOMEM);
    }
    memset(b->allowed, 1, b->n_vocab + 1);
    if (s->charset_file && s->charset_file[0]) {
        FILE *cf = fopen(s->charset_file, "rb");
        char cbuf[8192];
        size_t cn;
        int n_allow = 0;
        if (!cf) {
            av_log(ctx, AV_LOG_ERROR, "dvbsub2text: cannot open charset '%s'\n",
                   s->charset_file);
            ort_backend_free(b);
            return AVERROR(errno);
        }
        cn = fread(cbuf, 1, sizeof(cbuf) - 1, cf);
        fclose(cf);
        cbuf[cn] = 0;
        memset(b->allowed, 0, b->n_vocab);   /* blank (n_vocab) stays allowed */
        for (size_t i = 0; i < cn; ) {
            int l = utf8_len((uint8_t)cbuf[i]);
            if (i + l > cn)
                break;
            for (int ci = 0; ci < b->n_vocab; ci++)
                if (b->vlen[ci] == l && !memcmp(b->vocab + b->voff[ci], cbuf + i, l))
                    b->allowed[ci] = 1;
            i += l;
        }
        for (int ci = 0; ci < b->n_vocab; ci++)
            n_allow += b->allowed[ci];
        av_log(ctx, AV_LOG_INFO, "dvbsub2text: charset mask %d/%d vocab chars\n",
               n_allow, b->n_vocab);
    }

    s->backend = b;
    if (!b->is_parseq && !b->is_ppocrv4 && !s->cuda) {
        /* CRNN width buckets: <base>_w{256,512,1024}.onnx siblings cut GRU
         * serial steps (T=W/4) for short lines; primary graph stays as the
         * fallback for wide rects.
         * CPU EP only: each CUDA-EP session reserves a cublas/cudnn handle +
         * arena, and 4 sessions blow the device context (CUBLAS failure 3 on
         * the 4th CreateSession); one 1152 graph on GPU is 5x faster than CPU
         * single-graph, so buckets add nothing there. */
        static const int bw[] = { 256, 512, 1024 };
        const char *sfx = ".onnx";
        size_t mp = strlen(s->model);
        if (mp > strlen(sfx) && !strcmp(s->model + mp - strlen(sfx), sfx)) {
            char bpath[4200];
            for (int i = 0; i < (int)FF_ARRAY_ELEMS(bw); i++) {
                snprintf(bpath, sizeof(bpath), "%.*s_w%d.onnx",
                         (int)(mp - strlen(sfx)), s->model, bw[i]);
                ort_bucket_add(ctx, s, b, bpath);
            }
        }
    }
    av_log(ctx, AV_LOG_INFO, "dvbsub2text: ONNX backend ready (%s, H=%d, vocab=%d, %d buckets)\n",
           s->model, b->img_h, b->n_vocab, s->nbk);
    return 0;
}

/* bilinear resize, torch align_corners=False semantics */
static void resize_bilinear(const uint8_t *src, int sw, int sh,
                            uint8_t *dst, int dw, int dh)
{
    for (int y = 0; y < dh; y++) {
        float sy = (y + 0.5f) * sh / dh - 0.5f;
        int y0, y1;
        float wy;
        if (sy < 0) sy = 0;
        y0 = (int)sy;
        if (y0 > sh - 1) y0 = sh - 1;
        y1 = FFMIN(y0 + 1, sh - 1);
        wy = sy - y0;
        for (int x = 0; x < dw; x++) {
            float sx = (x + 0.5f) * sw / dw - 0.5f;
            int x0, x1;
            float wx, v;
            if (sx < 0) sx = 0;
            x0 = (int)sx;
            if (x0 > sw - 1) x0 = sw - 1;
            x1 = FFMIN(x0 + 1, sw - 1);
            wx = sx - x0;
            v = (1.0f - wy) * ((1.0f - wx) * src[y0 * sw + x0] + wx * src[y0 * sw + x1])
              +       wy       * ((1.0f - wx) * src[y1 * sw + x0] + wx * src[y1 * sw + x1]);
            dst[y * dw + x] = (uint8_t)(v > 255 ? 255 : (v < 0 ? 0 : v + 0.5f));
        }
    }
}

/* IEEE-754 binary32 -> binary16, round-to-nearest (inputs here are
 * quantized /127.5 values: exactly representable, rounding path unused) */
static uint16_t f32_to_f16(float f)
{
    uint32_t x, sign, mant, out;
    int32_t exp;
    memcpy(&x, &f, sizeof(x));
    sign = (x >> 16) & 0x8000u;
    exp  = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF)
        return sign | 0x7C00u | (mant ? 0x200u : 0u);
    if (exp >= 31)
        return sign | 0x7C00u;
    if (exp <= 0) {
        if (exp < -10)
            return sign;
        mant |= 0x800000u;
        {   /* subnormal binary16: shift mant, round to nearest */
            int shift = 14 - exp;
            uint32_t m   = mant >> shift;
            uint32_t rem = mant & ((1u << shift) - 1u);
            m += rem >> (shift - 1);
            return sign | (uint16_t)m;   /* carry -> smallest normal (0x400) */
        }
    }
    {   /* normal: round mant to 10 bits (ties away, exact for our inputs) */
        uint16_t h = (uint16_t)((mant + 0xFFFu + ((mant >> 12) & 1u)) >> 12);
        out = ((uint32_t)exp << 10) + h;
        if (out >= 0x7C00u)
            return sign | 0x7C00u;
        return sign | (uint16_t)out;
    }
}

/* PARSeq ViT: fixed 3x(H,W) RGB input, non-AR logits; decode = argmax per
 * position, stop at <eos> (head idx 0), map head idx 1..n_vocab -> vocab. */
static int parseq_ocr(DVbsub2TextContext *s, const uint8_t *luma, int w, int h,
                      char *text, size_t text_sz)
{
    OrtBackend *b = s->backend;
    const int H = b->img_h, W = b->img_w;
    int ret = 0, T = 49;
    uint8_t *rs = NULL;
    float *inp = NULL;
    const float *lg = NULL;
    OrtTensorTypeAndShapeInfo *shinfo = NULL;
    OrtValue *in_tensor = NULL, *out_tensor = NULL;
    int64_t shape[4];
    OrtStatus *st;

    text[0] = 0;
    rs  = av_malloc((size_t)H * W);
    inp = av_malloc((size_t)3 * H * W * sizeof(*inp));
    if (!rs || !inp) { ret = AVERROR(ENOMEM); goto end; }

    resize_bilinear(luma, w, h, rs, W, H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float v = rs[y * W + x];
            for (int c = 0; c < 3; c++)
                inp[((size_t)c * H + y) * W + x] = (v - 0.5f) / 0.5f;
        }

    shape[0] = 1; shape[1] = 3; shape[2] = H; shape[3] = W;
    if (s->fp16) {
        uint16_t *h16 = av_malloc((size_t)3 * H * W * sizeof(*h16));
        if (!h16) { ret = AVERROR(ENOMEM); goto end; }
        for (size_t i = 0; i < (size_t)3 * H * W; i++)
            h16[i] = f32_to_f16(inp[i]);
        st = b->api->CreateTensorWithDataAsOrtValue(b->mem, h16,
                                                     (size_t)3 * H * W * sizeof(uint16_t),
                                                     shape, 4,
                                                     ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                                                     &in_tensor);
        av_free(h16);
    } else {
        st = b->api->CreateTensorWithDataAsOrtValue(b->mem, inp,
                                                    (size_t)3 * H * W * sizeof(float),
                                                    shape, 4,
                                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                    &in_tensor);
    }
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort CreateTensor: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    {
        const char *in_names[]  = { b->in_name };
        const char *out_names[] = { "logits" };
        st = b->api->Run(b->sess, NULL, in_names, (const OrtValue *const *)&in_tensor, 1,
                         out_names, 1, &out_tensor);
    }
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort Run: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    st = b->api->GetTensorTypeAndShape(out_tensor, &shinfo);
    if (st) { b->api->ReleaseStatus(st); shinfo = NULL; }
    if (shinfo) {
        size_t nd = 0;
        int64_t dims[3] = {0};
        if (b->api->GetDimensionsCount(shinfo, &nd) == NULL && nd == 3 &&
            b->api->GetDimensions(shinfo, dims, 3) == NULL && dims[0] == 1) {
            T = (int)dims[1];
            if ((int)dims[2] != b->n_class) {
                av_log(NULL, AV_LOG_ERROR, "ort parseq logits C=%lld class=%d\n",
                       (long long)dims[2], b->n_class);
                ret = AVERROR(EINVAL);
                goto end;
            }
        }
        b->api->ReleaseTensorTypeAndShapeInfo(shinfo);
        shinfo = NULL;
    }

    st = b->api->GetTensorData(out_tensor, (const void **)&lg);
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort GetTensorData: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    {
        const int nc = b->n_class;
        int pos = 0;
        for (int t = 0; t < T; t++) {
            int c = 0;
            float best = -INFINITY;
            for (int i = 0; i < nc; i++)
                if (lg[(size_t)t * nc + i] > best) {
                    best = lg[(size_t)t * nc + i];
                    c = i;
                }
            if (c == 0)
                break;                      /* <eos> */
            if (c > b->n_vocab)
                continue;                   /* <bos>/<pad> tail */
            {
                const char *tok = b->hmap[c];
                int l = (int)strlen(tok);
                if (!l)
                    continue;
                if (pos + l + 1 >= (int)text_sz)
                    break;
                memcpy(text + pos, tok, l);
                pos += l;
                text[pos] = 0;
            }
        }
    }

end:
    if (shinfo)
        b->api->ReleaseTensorTypeAndShapeInfo(shinfo);
    if (in_tensor)
        b->api->ReleaseValue(in_tensor);
    if (out_tensor)
        b->api->ReleaseValue(out_tensor);
    av_free(rs);
    av_free(inp);
    return ret;
}

/* PP-OCRv4 SVTR_LCNet (paddle2onnx export of en_PP-OCRv4_rec_infer):
 * 3-channel [1,3,48,W] input with W dynamic (no padding — the graph
 * accepts 16..320 directly), output [1,T,C] T=W/4 (softmax baked in).
 * Preprocessing mirrors ppocr rec: aspect resize h=48 (cv2 INTER_LINEAR,
 * = our resize_bilinear), luma replicated to 3 channels, (v/255-.5)/.5.
 * CTC greedy identical to the CRNN path (collapse repeats, drop blank). */
static int ppocr_ocr(DVbsub2TextContext *s, const uint8_t *luma, int w, int h,
                     char *text, size_t text_sz)
{
    OrtBackend *b = s->backend;
    const int H = b->img_h;
    int w_out = (int)(w * (float)H / h + 0.5f);
    int W, T, ret = 0;
    uint8_t *rs = NULL;
    float *inp = NULL;
    const float *lg = NULL;
    OrtTensorTypeAndShapeInfo *shinfo = NULL;
    OrtValue *in_tensor = NULL, *out_tensor = NULL;
    const char *in_names[]  = { b->in_name };
    const char *out_names[] = { b->out_name };
    int64_t shape[4];
    OrtStatus *st;

    text[0] = 0;
    /* ppocr rec resize_norm_img: clamp aspect width into [16, max_w] */
    w_out = FFMIN(FFMAX(w_out, 16), b->max_w);
    W = w_out;

    rs  = av_malloc((size_t)H * W);
    inp = av_malloc((size_t)3 * H * W * sizeof(*inp));
    if (!rs || !inp) { ret = AVERROR(ENOMEM); goto end; }

    resize_bilinear(luma, w, h, rs, W, H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float v = (rs[y * W + x] / 255.0f - 0.5f) / 0.5f;
            for (int c = 0; c < 3; c++)
                inp[((size_t)c * H + y) * W + x] = v;
        }

    shape[0] = 1; shape[1] = 3; shape[2] = H; shape[3] = W;
    if (s->fp16) {
        uint16_t *h16 = av_malloc((size_t)3 * H * W * sizeof(*h16));
        if (!h16) { ret = AVERROR(ENOMEM); goto end; }
        for (size_t i = 0; i < (size_t)3 * H * W; i++)
            h16[i] = f32_to_f16(inp[i]);
        st = b->api->CreateTensorWithDataAsOrtValue(b->mem, h16,
                                                     (size_t)3 * H * W * sizeof(uint16_t),
                                                     shape, 4,
                                                     ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                                                     &in_tensor);
        av_free(h16);
    } else {
        st = b->api->CreateTensorWithDataAsOrtValue(b->mem, inp,
                                                    (size_t)3 * H * W * sizeof(float),
                                                    shape, 4,
                                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                    &in_tensor);
    }
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort CreateTensor: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    st = b->api->Run(b->sess, NULL, in_names, (const OrtValue *const *)&in_tensor, 1,
                     out_names, 1, &out_tensor);
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort Run: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    st = b->api->GetTensorTypeAndShape(out_tensor, &shinfo);
    if (st) { b->api->ReleaseStatus(st); shinfo = NULL; }
    T = 0;
    if (shinfo) {
        size_t nd = 0;
        int64_t dims[3] = {0};
        if (b->api->GetDimensionsCount(shinfo, &nd) == NULL && nd == 3 &&
            b->api->GetDimensions(shinfo, dims, 3) == NULL && dims[0] == 1) {
            T = (int)dims[1];
            if ((int)dims[2] != b->n_vocab + 1) {
                av_log(NULL, AV_LOG_ERROR, "ort logits C=%lld vocab=%d\n",
                       (long long)dims[2], b->n_vocab + 1);
                ret = AVERROR(EINVAL);
                goto end;
            }
        }
        b->api->ReleaseTensorTypeAndShapeInfo(shinfo);
        shinfo = NULL;
    }
    if (T <= 0) {
        av_log(NULL, AV_LOG_ERROR, "ort ppocrv4: bad output shape\n");
        ret = AVERROR(EINVAL);
        goto end;
    }

    st = b->api->GetTensorData(out_tensor, (const void **)&lg);
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort GetTensorData: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    /* CTC greedy: collapse repeats, drop blank.
     * ppocr's CTC table is [blank, char1..char96] — blank at index 0,
     * chars shifted by 1; map argmax a -> c = (a + nc - 1) % nc so that
     * blank lands on n_vocab and chars on 0..n_vocab-1 (= vocab indices). */
    {
        const int nc = b->n_vocab + 1;
        int prev = -1, pos = 0;
        for (int t = 0; t < T; t++) {
            int a = 0, c = 0;
            float best = -INFINITY;
            for (int i = 0; i < nc; i++)
                if (b->allowed[i] && lg[(size_t)t * nc + i] > best) {
                    best = lg[(size_t)t * nc + i];
                    a = i;
                }
            c = (a + nc - 1) % nc;
            if (c != b->n_vocab && c != prev && c < b->n_vocab) {
                int l = (int)b->vlen[c];
                if (pos + l + 1 >= (int)text_sz)
                    break;
                memcpy(text + pos, b->vocab + b->voff[c], l);
                pos += l;
                text[pos] = 0;
            }
            prev = c;
        }
    }

end:
    if (shinfo)
        b->api->ReleaseTensorTypeAndShapeInfo(shinfo);
    if (in_tensor)
        b->api->ReleaseValue(in_tensor);
    if (out_tensor)
        b->api->ReleaseValue(out_tensor);
    av_free(rs);
    av_free(inp);
    return ret;
}

static int ort_ocr(DVbsub2TextContext *s, const uint8_t *luma, int w, int h,
                   char *text, size_t text_sz)
{
    OrtBackend *b = s->backend;
    const int H = b->img_h;
    if (b->is_parseq)
        return parseq_ocr(s, luma, w, h, text, text_sz);
    if (b->is_ppocrv4)
        return ppocr_ocr(s, luma, w, h, text, text_sz);
    int w_out = (int)(w * (float)H / h + 0.5f);
    int W, T, T_cut, ret = 0;
    uint8_t *rs = NULL;
    float *inp = NULL;
    const float *lg = NULL;
    OrtTensorTypeAndShapeInfo *shinfo = NULL;
    OrtValue *in_tensor = NULL, *out_tensor = NULL;
    const char *in_names[]  = { b->in_name };
    const char *out_names[] = { "logits" };
    int64_t shape[4];
    OrtStatus *st;

    text[0] = 0;
    /* data.py lockstep: w = round(w*H/h), min 8, NO stride rounding;
     * x_len = w_out + 4 (right pad 4 px, value 0 -> -1 normalized);
     * graph input is fixed [1,1,H,max_w] (padded -1 beyond x_len, decode
     * cuts at x_len/4 == T_cut) */
    if (w_out < 8)
        w_out = 8;
    /* pick the smallest width bucket that fits (w_out+4 <= W): fewer GRU
     * serial steps (T=W/4) = lower latency; primary graph as fallback */
    for (int i = 0; i < s->nbk; i++)
        if (s->bk[i]->max_w >= w_out + 4) {
            b = s->bk[i];
            in_names[0] = b->in_name;
            break;
        }
    if (w_out > b->max_w - 4)
        w_out = b->max_w - 4;
    W = b->max_w;
    T = T_cut = (w_out + 4) / 4;

    rs  = av_malloc((size_t)H * w_out);
    inp = av_malloc((size_t)H * W * sizeof(*inp));
    if (!rs || !inp) { ret = AVERROR(ENOMEM); goto end; }

    resize_bilinear(luma, w, h, rs, w_out, H);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < w_out; x++)
            inp[y * W + x] = rs[y * w_out + x] / 255.0f;
        for (int x = w_out; x < W; x++)
            inp[y * W + x] = 0.0f;
    }
    for (int i = 0; i < H * W; i++)
        inp[i] = (inp[i] - 0.5f) / 0.5f;

    shape[0] = 1; shape[1] = 1; shape[2] = H; shape[3] = W;
    if (s->fp16) {
        uint16_t *h16 = av_malloc((size_t)H * W * sizeof(*h16));
        if (!h16) { ret = AVERROR(ENOMEM); goto end; }
        for (int i = 0; i < H * W; i++)
            h16[i] = f32_to_f16(inp[i]);
        st = b->api->CreateTensorWithDataAsOrtValue(b->mem, h16,
                                                     (size_t)H * W * sizeof(uint16_t),
                                                     shape, 4,
                                                     ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                                                     &in_tensor);
        av_free(h16);
    } else {
        st = b->api->CreateTensorWithDataAsOrtValue(b->mem, inp,
                                                    (size_t)H * W * sizeof(float),
                                                    shape, 4,
                                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                    &in_tensor);
    }
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort CreateTensor: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    st = b->api->Run(b->sess, NULL, in_names, (const OrtValue *const *)&in_tensor, 1,
                     out_names, 1, &out_tensor);
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort Run: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    st = b->api->GetTensorTypeAndShape(out_tensor, &shinfo);
    if (st) { b->api->ReleaseStatus(st); shinfo = NULL; }
    if (shinfo) {
        size_t nd = 0;
        int64_t dims[3] = {0};
        if (b->api->GetDimensionsCount(shinfo, &nd) == NULL && nd == 3 &&
            b->api->GetDimensions(shinfo, dims, 3) == NULL && dims[0] == 1) {
            T = (int)FFMIN(dims[1], (int64_t)T_cut);   /* ignore padded frames */
            if ((int)dims[2] != b->n_vocab + 1) {
                av_log(NULL, AV_LOG_ERROR, "ort logits C=%lld vocab=%d\n",
                       (long long)dims[2], b->n_vocab + 1);
                ret = AVERROR(EINVAL);
                goto end;
            }
        }
        b->api->ReleaseTensorTypeAndShapeInfo(shinfo);
        shinfo = NULL;
    }

    st = b->api->GetTensorData(out_tensor, (const void **)&lg);
    if (st) { av_log(NULL, AV_LOG_ERROR, "ort GetTensorData: %s\n", b->api->GetErrorMessage(st)); b->api->ReleaseStatus(st); ret = AVERROR(EINVAL); goto end; }

    /* CTC greedy: collapse repeats, drop blank (= n_vocab) */
    {
        const int nc = b->n_vocab + 1;
        int prev = -1, pos = 0;
        for (int t = 0; t < T; t++) {
            int c = 0;
            float best = -INFINITY;
            for (int i = 0; i < nc; i++)
                if (b->allowed[i] && lg[(size_t)t * nc + i] > best) {
                    best = lg[(size_t)t * nc + i];
                    c = i;
                }
            if (c != b->n_vocab && c != prev && c < b->n_vocab) {
                int l = (int)b->vlen[c];
                if (pos + l + 1 >= (int)text_sz)
                    break;
                memcpy(text + pos, b->vocab + b->voff[c], l);
                pos += l;
                text[pos] = 0;
            }
            prev = c;
        }
    }

end:
    if (shinfo)
        b->api->ReleaseTensorTypeAndShapeInfo(shinfo);
    if (in_tensor)
        b->api->ReleaseValue(in_tensor);
    if (out_tensor)
        b->api->ReleaseValue(out_tensor);
    av_free(rs);
    av_free(inp);
    return ret;
}

/*
 * Recognize one cropped glyph line.
 * luma: [h*w] 8-bit luminance of the tight text crop (background = 0,
 * glyphs = palette entry luma, palette applied by crop_rect_luma).
 * text: UTF-8 output buffer.
 * Returns number of characters written, <0 on error.
 *
 * STUB (no model set): emits marker text derived from pid/lang so the
 * end-to-end path (TS -> decode -> composite -> crop -> filter -> webvttenc)
 * is verifiable. ONNX backend: same preprocessing as python/models/data.py
 * (bbox pad 4, resize h=48 aspect, +4 pad, (x-0.5)/0.5, CTC greedy).
 */
static int dvbsub_ocr(DVbsub2TextContext *s, const uint8_t *luma, int w, int h,
                      char *text, size_t text_sz)
{
    if (s->stub_text && s->stub_text[0])
        return (int)snprintf(text, text_sz, "%s", s->stub_text);
    if (s->backend)
        return ort_ocr(s, luma, w, h, text, text_sz);
    return (int)snprintf(text, text_sz, "[%s@0x%x %dx%d]",
                         s->lang, s->pid, w, h);
}

/* ------------------------------------------------------------- compositor */

static void free_subtitle_buffer(void *opaque, uint8_t *data)
{
    AVSubtitle *sub = (AVSubtitle *)data;
    avsubtitle_free(sub);
    av_free(sub);
}

/*
 * Crop the glyph band of one rect into an 8-bit luma buffer.
 * Foreground = palette index != 0 (background is CLUT entry 0).
 * Palette indices are mapped to Rec.601 luma (data[1] AVPALETTE, same
 * mapping as python/models/data.py pal_to_luma); background -> 0.
 * Tight bbox + 4 px pad (data.py crop_text_bbox pad=4).
 * Returns malloc'ed buffer via *out, its w/h, 0 on success.
 */
static int crop_rect_luma(const AVSubtitleRect *rc, uint8_t **out, int *ow, int *oh)
{
    int ls = rc->linesize[0] > 0 ? rc->linesize[0] : rc->w;
    int x0 = rc->w, x1 = -1, y0 = rc->h, y1 = -1;
    float luma[256];
    const int pad = 4;

    for (int y = 0; y < rc->h; y++) {
        const uint8_t *row = rc->data[0] + (size_t)y * ls;
        for (int x = 0; x < rc->w; x++)
            if (row[x] != 0) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
    }
    if (x1 < 0) { *out = NULL; *ow = *oh = 0; return 0; }   /* empty rect */

    x0 = FFMAX(0, x0 - pad);
    x1 = FFMIN(rc->w - 1, x1 + pad);
    y0 = FFMAX(0, y0 - pad);
    y1 = FFMIN(rc->h - 1, y1 + pad);

    /* palette -> Rec601 luma; entry 0 (background) keeps its palette luma
     * (data.py parity: NO forcing to 0 — PP-OCRv4 is sensitive to the
     * background luma, forcing it garbles the recognition) */
    for (int i = 0; i < 256; i++)
        luma[i] = i;
    if (rc->data[1] && rc->nb_colors > 0) {
        int n = FFMIN(rc->nb_colors, 256);
        for (int i = 0; i < n; i++) {
            uint32_t p = AV_RL32(rc->data[1] + 4 * i);
            luma[i] = 0.299f * (p & 0xFF) + 0.587f * ((p >> 8) & 0xFF) +
                      0.114f * ((p >> 16) & 0xFF);
        }
    }

    int w = x1 - x0 + 1, h = y1 - y0 + 1;
    uint8_t *crop = av_malloc((size_t)w * h);
    if (!crop)
        return AVERROR(ENOMEM);

    for (int y = 0; y < h; y++) {
        const uint8_t *row = rc->data[0] + (size_t)(y0 + y) * ls + x0;
        uint8_t *dst = crop + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            uint8_t idx = row[x];
            dst[x] = (uint8_t)lrintf(luma[idx]);
        }
    }
    *out = crop; *ow = w; *oh = h;
    return 0;
}

/* Escape ASS control characters in recognized text. */
static char *ass_escape(const char *t)
{
    size_t n = strlen(t);
    char *o = av_malloc(2 * n + 1), *p = o;
    if (!o)
        return NULL;
    for (; *t; t++) {
        if (*t == '{' || *t == '}')
            *p++ = '\\';
        *p++ = *t;
    }
    *p = 0;
    return o;
}

/* --------------------------------------------------------------- filter glue */

/* Emit one cue: a single SUBTITLE_ASS rect carrying text, pts = cue start. */
static int emit_cue(AVFilterContext *ctx, const char *text, int64_t pts)
{
    DVbsub2TextContext *s = ctx->priv;
    AVFilterLink *outlink = ctx->outputs[0];
    AVSubtitle *out;
    AVSubtitleRect *rect;
    AVFrame *frame;
    AVBufferRef *buf;
    char *esc;

    out = av_mallocz(sizeof(*out));
    if (!out)
        return AVERROR(ENOMEM);
    out->pts                = pts;
    out->start_display_time = 0;
    out->end_display_time   = 3000;
    out->num_rects          = 1;
    out->rects              = av_mallocz(2 * sizeof(*out->rects));
    if (!out->rects) {
        av_free(out);
        return AVERROR(ENOMEM);
    }

    rect = av_mallocz(sizeof(*rect));
    if (!rect) {
        av_freep(&out->rects);
        av_free(out);
        return AVERROR(ENOMEM);
    }
    esc = ass_escape(text);
    if (!esc) {
        av_free(rect);
        av_freep(&out->rects);
        av_free(out);
        return AVERROR(ENOMEM);
    }
    rect->type = SUBTITLE_ASS;
    /* decoder-style 9-field format: ReadOrder,Layer,Style,Name,
     * MarginL,MarginR,MarginV,Effect,Text (webvttenc parses this) */
    rect->ass  = av_asprintf("0,0,Default,,0,0,0,,%s", esc);
    av_free(esc);
    if (!rect->ass) {
        av_free(rect);
        av_freep(&out->rects);
        av_free(out);
        return AVERROR(ENOMEM);
    }
    out->rects[0] = rect;

    buf = av_buffer_create((uint8_t *)out, sizeof(*out),
                           free_subtitle_buffer, NULL, 0);
    if (!buf) {
        avsubtitle_free(out);
        av_free(out);
        return AVERROR(ENOMEM);
    }

    frame = av_frame_alloc();
    if (!frame) {
        av_buffer_unref(&buf);
        return AVERROR(ENOMEM);
    }
    frame->buf[0]    = buf;
    frame->pts       = pts;
    frame->time_base = av_make_q(1, AV_TIME_BASE);

    av_log(ctx, AV_LOG_VERBOSE, "dvbsub2text pid=0x%x lang=%s cue pts=%.3fs: %s\n",
           s->pid, s->lang, pts / 1e6, text);

    return ff_filter_frame(outlink, frame);
}

/* Rolling dedup (final-event selection), mirroring the reference pipeline:
 * progressive caption streams re-send the composition extended word-by-word;
 * an event is FINAL when the next composition's text is no longer a
 * prefix-continuation of it (compare max(4, len-3) leading chars). */
static int is_continuation(const char *prev, const char *cur)
{
    size_t k  = FFMAX(4, strlen(prev) - 3);
    size_t n1 = FFMIN(k, strlen(prev));
    size_t n2 = FFMIN(k, strlen(cur));
    return n1 == n2 && !memcmp(prev, cur, n1);
}

/* Flush the pending caption as a final cue (called on clear events, PTS
 * discontinuities, stream end and on divergence to the next caption). */
static int flush_pending(AVFilterContext *ctx)
{
    DVbsub2TextContext *s = ctx->priv;
    char *t;
    int64_t p;
    int ret;

    if (!s->have_pending)
        return 0;
    t = av_strdup(s->pending_text);
    p = s->pending_pts;
    av_freep(&s->pending_text);
    s->have_pending = 0;
    if (!t)
        return AVERROR(ENOMEM);
    ret = emit_cue(ctx, t, p);
    av_free(t);
    return ret;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    DVbsub2TextContext *s = ctx->priv;
    const AVSubtitle *sub;
    char text[4096] = "", line[2048];
    int ret;

    /* Heartbeat frames (duration-fix signals) pass through untouched. */
    if ((intptr_t)in->opaque == FRAME_OPAQUE_SUB_HEARTBEAT)
        return ff_filter_frame(outlink, in);

    /* lazy ONNX backend init on first real subtitle frame */
    if (!s->backend && s->model && s->model[0]) {
        av_log(ctx, AV_LOG_INFO, "dvbsub2text: lazy init ONNX backend\n");
        ret = ort_init(ctx);
        if (ret < 0) {
            av_log(ctx, AV_LOG_ERROR, "dvbsub2text: ONNX init failed: %s\n",
                   av_err2str(ret));
            av_frame_free(&in);
            return ret;
        }
    }

    if (!in->buf[0]) {
        av_frame_free(&in);
        return 0;
    }
    sub = (const AVSubtitle *)in->buf[0]->data;

    if (sub->num_rects == 0) {          /* clear event: pending caption is final */
        ret = flush_pending(ctx);
        s->last_pts = sub->pts;
        av_frame_free(&in);
        return ret;
    }

    /* timeline engine: a packet whose PTS goes backwards marks a
     * discontinuity — flush the caption that was live before the jump, then
     * reset the cue timeline so state cannot leak across it */
    if (s->have_last && sub->pts < s->last_pts) {
        av_log(ctx, AV_LOG_VERBOSE, "dvbsub2text: PTS discontinuity "
               "(%"PRId64" < %"PRId64"), resetting timeline\n",
               sub->pts, s->last_pts);
        ret = flush_pending(ctx);
        s->have_last = 0;
        if (ret < 0) {
            av_frame_free(&in);
            return ret;
        }
    }

    /* line order: the decoder's rect order is the composition's stream
     * order and matches the reference convention; do NOT re-sort by (y,x) */
    for (unsigned ri = 0; ri < sub->num_rects; ri++) {
        const AVSubtitleRect *rc = sub->rects[ri];
        uint8_t *crop = NULL;
        int cw = 0, ch = 0;

        if (rc->type != SUBTITLE_BITMAP || !rc->data[0])
            continue;

        ret = crop_rect_luma(rc, &crop, &cw, &ch);
        if (ret < 0) {
            av_frame_free(&in);
            return ret;
        }
        if (!crop)
            continue;

        ret = dvbsub_ocr(s, crop, cw, ch, line, sizeof(line));
        av_free(crop);
        if (ret < 0) {
            av_frame_free(&in);
            return ret;
        }
        if (line[0]) {
            if (text[0])
                av_strlcat(text, "\\N", sizeof(text));   /* ASS line break */
            av_strlcat(text, line, sizeof(text));
        }
    }

    if (!text[0]) {                     /* empty composition = clear event */
        ret = flush_pending(ctx);
        s->last_pts = sub->pts;
        av_frame_free(&in);
        return ret;
    }

    /* timeline engine: while the new composition continues the pending one
     * (prefix rule, see is_continuation), it is the same caption grown
     * word-by-word — replace the pending event with the newer, longer text
     * (the cue extends). Exact epoch re-sends are the same case. On
     * divergence the pending caption is complete: emit it as the final cue
     * (pts = its packet pts; muxers chain cue end to the next cue start). */
    if (s->have_pending && is_continuation(s->pending_text, text)) {
        av_freep(&s->pending_text);
        s->pending_text = av_strdup(text);
        s->pending_pts  = sub->pts;
        s->last_pts     = sub->pts;
        av_frame_free(&in);
        return s->pending_text ? 0 : AVERROR(ENOMEM);
    }

    ret = flush_pending(ctx);           /* pending caption is final */
    if (ret < 0) {
        av_frame_free(&in);
        return ret;
    }

    s->pending_text = av_strdup(text);
    if (!s->pending_text) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }
    s->pending_pts  = sub->pts;
    s->have_pending = 1;
    s->last_pts     = sub->pts;

    av_frame_free(&in);
    return 0;
}

/* Scheduler-driven activation, mirroring the framework's generic activate:
 * consume queued frames; forward input status changes; propagate output
 * frame requests to the input. Must end with the equivalent of the
 * generic activate's filter_unblock(): clear frame_blocked_in on all
 * outputs so avfilter_graph_request_oldest stops re-requesting this
 * filter. Leaving it set makes the graph loop re-activate us forever
 * (100% CPU livelock). */
static int activate(AVFilterContext *ctx)
{
    AVFilterLink *link = ctx->inputs[0];
    AVFrame *frame = NULL;
    int64_t pts;
    int status, ret;

    ret = ff_inlink_consume_frame(link, &frame);
    if (ret < 0)
        return ret;
    if (ret > 0)
        return filter_frame(link, frame);

    if (ff_inlink_acknowledge_status(link, &status, &pts)) {
        ret = flush_pending(ctx);
        ff_outlink_set_status(ctx->outputs[0], status, pts);
        return ret;
    }

    ret = FFERROR_NOT_READY;
    for (unsigned i = 0; i < ctx->nb_outputs; i++) {
        FilterLinkInternal *li = ff_link_internal(ctx->outputs[i]);
        if (li->frame_wanted_out && !li->frame_blocked_in) {
            ff_inlink_request_frame(link);
            return 0;
        }
        if (li->frame_wanted_out)
            ret = 0;   /* request propagated; give the chain a step */
    }
    for (unsigned i = 0; i < ctx->nb_outputs; i++)
        ff_link_internal(ctx->outputs[i])->frame_blocked_in = 0;
    return ret;
}

static int config_output(AVFilterLink *outlink)
{
    av_log(outlink->src, AV_LOG_INFO, "dvbsub2text: config_output\n");
    outlink->time_base = av_make_q(1, AV_TIME_BASE);
    return 0;
}

static int query_formats(const AVFilterContext *ctx,
                         AVFilterFormatsConfig **cfg_in,
                         AVFilterFormatsConfig **cfg_out)
{
    /* Subtitle pads carry AVSubtitle-wrapped frames; negotiation only
     * applies to video/audio links, so nothing to declare. */
    return 0;
}

static const AVFilterPad dvbsub2text_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_SUBTITLE,
        .filter_frame = filter_frame,
    },
};

static const AVFilterPad dvbsub2text_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_SUBTITLE,
        .config_props = config_output,
    },
};

static void uninit(AVFilterContext *ctx)
{
    DVbsub2TextContext *s = ctx->priv;
    for (int i = 0; i < s->nbk; i++)
        ort_backend_free(s->bk[i]);
    s->nbk = 0;
    ort_backend_free(s->backend);
    s->backend = NULL;
    av_freep(&s->pending_text);
}

const FFFilter ff_vf_dvbsub2text = {
    .p.name        = "dvbsub2text",
    .p.description = NULL_IF_CONFIG_SMALL("Convert DVB-SUB bitmap subtitles to text subtitles via OCR."),
    .p.priv_class  = &dvbsub2text_class,
    .priv_size     = sizeof(DVbsub2TextContext),
    .activate      = activate,
    .uninit        = uninit,
    FILTER_INPUTS(dvbsub2text_inputs),
    FILTER_OUTPUTS(dvbsub2text_outputs),
    FILTER_QUERY_FUNC2(query_formats),
};
