/*
 * Phase-0 / phase-2 controller actuator for the GOP-VMAF project (pertitle).
 *
 * Applies per-GOP quantization offsets to frames by attaching a full-frame
 * AVRegionOfInterest side data record, which libx264 maps to per-MB
 * quantizer offsets (x264 picture prop.quant_offsets). The encoder applies
 * them live; frames pass through unmodified (metadata only).
 *
 * Control modes:
 *   offsets="a,b,c,..."  QP delta (encoder QP units) for GOP i = offsets[i % n]
 *   hot_qp=X             alternating-GOP demo mode: odd GOPs get +X, even 0
 *   cuts="f0,f1,..."     scene-cut-aware GOP boundaries: segment-start frames
 *                        (incl. 0), segment i spans bounds[i]..bounds[i+1]-1;
 *                        offsets index by segment, not by frame_no/gop.
 */

#include "libavutil/opt.h"
#include "libavutil/frame.h"
#include "libavutil/mem.h"
#include "libavutil/common.h"
#include "avfilter.h"
#include "filters.h"
#include "video.h"

typedef struct QPProbeContext {
    const AVClass *class;
    int gop;                 /* GOP length in frames */
    double hot_qp;           /* alternating-GOP QP delta */
    char *offsets_str;       /* comma-separated per-GOP QP deltas */
    double *offsets;
    int nb_offsets;
    char *cuts_str;          /* comma-separated segment-boundary frame indices */
    int64_t *bounds;         /* sorted boundary frames; segment i = [bounds[i], bounds[i+1]) */
    int nb_bounds;
    int seg;                 /* current segment index (bounds are monotone) */
    int64_t frame_no;
    int log_every;
} QPProbeContext;

#define OFFSET(x) offsetof(QPProbeContext, x)
#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM

static const AVOption qp_probe_options[] = {
    { "gop",      "GOP length in frames",                        OFFSET(gop),        AV_OPT_TYPE_INT,    { .i64 = 25 }, 1, INT_MAX, FLAGS },
    { "hot_qp",   "QP delta applied to odd GOPs (demo mode)",    OFFSET(hot_qp),     AV_OPT_TYPE_DOUBLE, { .dbl = 0.0 }, -51, 51, FLAGS },
    { "offsets",  "comma-separated per-GOP QP deltas in QP units",OFFSET(offsets_str),AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "cuts",     "comma-separated segment-start frames (incl. 0) for variable GOP boundaries",OFFSET(cuts_str), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, FLAGS },
    { "log",      "log applied offset every N GOPs (0=off)",     OFFSET(log_every),  AV_OPT_TYPE_INT,    { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(qp_probe);

static av_cold int init(AVFilterContext *ctx)
{
    QPProbeContext *s = ctx->priv;

    if (s->offsets_str && *s->offsets_str) {
        const char *p = s->offsets_str;
        int cap = 8, n = 0;
        s->offsets = av_malloc_array(cap, sizeof(*s->offsets));
        if (!s->offsets)
            return AVERROR(ENOMEM);
        while (p && *p) {
            char *end = NULL;
            double v = strtod(p, &end);
            if (end == p) {
                av_log(ctx, AV_LOG_ERROR, "qp_probe: bad offsets entry near '%s'\n", p);
                return AVERROR(EINVAL);
            }
            v = v < -51.0 ? -51.0 : (v > 51.0 ? 51.0 : v);
            if (n == cap) {
                double *tmp = av_realloc_array(s->offsets, cap * 2, sizeof(*s->offsets));
                if (!tmp)
                    return AVERROR(ENOMEM);
                s->offsets = tmp;
                cap *= 2;
            }
            s->offsets[n++] = v;
            p = strchr(end, ',');
            if (p)
                p++;
        }
        s->nb_offsets = n;
        av_log(ctx, AV_LOG_INFO, "qp_probe: %d per-GOP offsets loaded\n", n);
    }
    if (s->cuts_str && *s->cuts_str) {
        const char *p = s->cuts_str;
        int cap = 8, n = 0;
        s->bounds = av_malloc_array(cap, sizeof(*s->bounds));
        if (!s->bounds)
            return AVERROR(ENOMEM);
        while (p && *p) {
            char *end = NULL;
            long long v = strtoll(p, &end, 10);
            if (end == p) {
                av_log(ctx, AV_LOG_ERROR, "qp_probe: bad cuts entry near '%s'\n", p);
                return AVERROR(EINVAL);
            }
            if (v < 0)
                v = 0;
            if (n == cap) {
                int64_t *tmp = av_realloc_array(s->bounds, cap * 2, sizeof(*s->bounds));
                if (!tmp)
                    return AVERROR(ENOMEM);
                s->bounds = tmp;
                cap *= 2;
            }
            s->bounds[n++] = v;
            p = strchr(end, ',');
            if (p)
                p++;
        }
        /* sort: segment lookup assumes monotone boundaries */
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0 && s->bounds[j - 1] > s->bounds[j]; j--)
                { int64_t t = s->bounds[j]; s->bounds[j] = s->bounds[j - 1]; s->bounds[j - 1] = t; }
        s->nb_bounds = n;
        av_log(ctx, AV_LOG_INFO, "qp_probe: %d scene-cut boundaries loaded\n", n);
    }
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    QPProbeContext *s = ctx->priv;
    av_freep(&s->offsets);
    av_freep(&s->bounds);
}

static int filter_frame(AVFilterLink *link, AVFrame *in)
{
    QPProbeContext *s = link->dst->priv;
    int64_t gop_idx;
    int is_start;
    double qd = 0.0;
    int ret = 0;

    if (s->nb_bounds) {
        /* scene-cut-aware: segment index advances at each boundary frame */
        while (s->seg + 1 < s->nb_bounds && s->frame_no >= s->bounds[s->seg + 1])
            s->seg++;
        gop_idx = s->seg;
        is_start = s->frame_no == s->bounds[s->seg];
    } else {
        gop_idx = s->frame_no / s->gop;
        is_start = (s->frame_no % s->gop) == 0;
    }

    if (s->nb_offsets)
        qd = s->offsets[gop_idx % s->nb_offsets];
    else if ((gop_idx % 2) == 1)
        qd = s->hot_qp;

    if (qd != 0.0) {
        /* Attach the full frame in both coordinate conventions:
         *  - roi[0]: bottom/right as absolute end coords (libx264 adapter:
         *    endy = bottom/MB, endx = right/MB)
         *  - roi[1]: margins per libavutil convention (nvenc fill:
         *    end = width - right)
         * Each encoder sees a full-frame rect from one of the two entries;
         * the degenerate rect from the other contributes nothing. */
        AVRegionOfInterest rois[2] = {
            {
                .self_size = sizeof(rois[0]),
                .top = 0, .bottom = in->height, .left = 0, .right = in->width,
                .qoffset = { .num = (int)(qd * 1000 / 51), .den = 1000 },
            },
            {
                .self_size = sizeof(rois[0]),
                .top = 0, .bottom = 0, .left = 0, .right = 0,
                .qoffset = { .num = (int)(qd * 1000 / 51), .den = 1000 },
            },
        };
        AVFrameSideData *sd;

        ret = av_frame_make_writable(in);
        if (ret < 0)
            goto fail;
        sd = av_frame_new_side_data(in, AV_FRAME_DATA_REGIONS_OF_INTEREST,
                                    sizeof(rois));
        if (!sd) {
            ret = AVERROR(ENOMEM);
            goto fail;
        }
        memcpy(sd->data, rois, sizeof(rois));

        if (s->log_every && is_start && (gop_idx % s->log_every) == 0)
            av_log(link->dst, AV_LOG_INFO,
                   "qp_probe: gop=%"PRId64" qd=%+.2f applied\n", gop_idx, qd);
    }

    s->frame_no++;
    return ff_filter_frame(link->dst->outputs[0], in);

fail:
    av_frame_free(&in);
    return ret;
}

static const AVFilterPad qp_probe_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
    },
};

const FFFilter ff_vf_qp_probe = {
    .p.name        = "qp_probe",
    .p.description = NULL_IF_CONFIG_SMALL("Attach per-GOP QP-offset ROI side data (GOP-VMAF actuator)."),
    .p.priv_class = &qp_probe_class,
    .priv_size   = sizeof(QPProbeContext),
    .init         = init,
    .uninit       = uninit,
    FILTER_INPUTS(qp_probe_inputs),
    FILTER_OUTPUTS(ff_video_default_filterpad),
};
