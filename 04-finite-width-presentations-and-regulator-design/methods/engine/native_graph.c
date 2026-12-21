/* Reference-counted IEEE binary64 execution of the frozen arithmetic DAG.
 *
 * This file knows nothing about WZW targets, feature laws, or integration.
 * Python supplies the exact existing graph, ordered coefficients and evaluated
 * radial leaves. Each graph operation retains the Python evaluator's order.
 * Compile without fast-math, reassociation, or floating-point contraction.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

enum { NODE_ZERO=0, NODE_ONE=1, NODE_RADIAL=2, NODE_LINEAR=3, NODE_PRODUCT=4 };

typedef struct Buffer {
    struct Buffer *next;
    double data[]; /* contiguous real, imaginary, absolute, error vectors */
} Buffer;

typedef struct {
    uint64_t node_count, alpha_count, next_node, live, peak, allocated, edges;
    const uint8_t *kinds;
    const uint64_t *offsets, *children, *radial_ids;
    const double *coefficient_real, *coefficient_imag, *coefficient_abs;
    const double *radial_data;
    uint64_t *references;
    Buffer **values;
    Buffer *available;
    int error;
} GraphContext;

static double gamma_n(uint64_t operations) {
    double factor = (double)operations * DBL_EPSILON;
    return factor < 1.0 ? factor / (1.0-factor) : INFINITY;
}

static Buffer *get_buffer(GraphContext *ctx) {
    Buffer *buffer = ctx->available;
    if (buffer) {
        ctx->available = buffer->next;
    } else {
        size_t size = sizeof(Buffer) + (size_t)(4*ctx->alpha_count)*sizeof(double);
        buffer = (Buffer *)malloc(size);
        if (!buffer) { ctx->error=1; return NULL; }
        ctx->allocated++;
    }
    buffer->next = NULL;
    return buffer;
}

static int release_child(GraphContext *ctx, uint64_t child) {
    if (child >= ctx->node_count || !ctx->references[child] || !ctx->values[child]) {
        ctx->error=2; return 2;
    }
    ctx->references[child]--;
    if (!ctx->references[child]) {
        Buffer *buffer=ctx->values[child];
        ctx->values[child]=NULL;
        buffer->next=ctx->available;
        ctx->available=buffer;
        ctx->live--;
    }
    return 0;
}

EXPORT void ng_destroy(GraphContext *ctx) {
    if (!ctx) return;
    if (ctx->values) {
        for (uint64_t i=0; i<ctx->node_count; i++) free(ctx->values[i]);
    }
    Buffer *buffer=ctx->available;
    while (buffer) { Buffer *next=buffer->next; free(buffer); buffer=next; }
    free(ctx->values); free(ctx->references); free(ctx);
}

EXPORT GraphContext *ng_create(
    uint64_t node_count, uint64_t alpha_count, const uint8_t *kinds,
    const uint64_t *offsets, const uint64_t *children, const uint64_t *radial_ids,
    const double *coefficient_real, const double *coefficient_imag,
    const double *coefficient_abs, const double *radial_data,
    const uint64_t *references
) {
    if (!node_count || !alpha_count || alpha_count > SIZE_MAX/(4*sizeof(double))) return NULL;
    GraphContext *ctx=(GraphContext *)calloc(1,sizeof(GraphContext));
    if (!ctx) return NULL;
    ctx->node_count=node_count; ctx->alpha_count=alpha_count;
    ctx->kinds=kinds; ctx->offsets=offsets; ctx->children=children;
    ctx->radial_ids=radial_ids; ctx->coefficient_real=coefficient_real;
    ctx->coefficient_imag=coefficient_imag; ctx->coefficient_abs=coefficient_abs;
    ctx->radial_data=radial_data;
    ctx->values=(Buffer **)calloc((size_t)node_count,sizeof(Buffer *));
    ctx->references=(uint64_t *)malloc((size_t)node_count*sizeof(uint64_t));
    if (!ctx->values || !ctx->references) { ng_destroy(ctx); return NULL; }
    memcpy(ctx->references,references,(size_t)node_count*sizeof(uint64_t));
    return ctx;
}

EXPORT int ng_step(GraphContext *ctx, uint64_t stop) {
    if (!ctx || ctx->error) return ctx ? ctx->error : 3;
    if (stop > ctx->node_count || stop < ctx->next_node) return 3;
    uint64_t n=ctx->alpha_count;
    for (uint64_t index=ctx->next_node; index<stop; index++) {
        Buffer *buffer=get_buffer(ctx);
        if (!buffer) return ctx->error;
        double *real=buffer->data, *imag=real+n, *absolute=imag+n, *error=absolute+n;
        uint64_t start=ctx->offsets[index], end=ctx->offsets[index+1];
        uint8_t kind=ctx->kinds[index];
        if (kind==NODE_ZERO || kind==NODE_ONE) {
            double constant=kind==NODE_ONE ? 1.0 : 0.0;
            for (uint64_t a=0;a<n;a++) { real[a]=constant; imag[a]=0.0; absolute[a]=constant; error[a]=0.0; }
        } else if (kind==NODE_RADIAL) {
            memcpy(real,ctx->radial_data+ctx->radial_ids[index]*4*n,(size_t)(4*n)*sizeof(double));
        } else if (kind==NODE_LINEAR) {
            memset(real,0,(size_t)(4*n)*sizeof(double));
            /* Term order is frozen in the Python graph. Alpha entries may be
             * independently vectorized, but term reductions are sequential. */
            for (uint64_t edge=start;edge<end;edge++) {
                uint64_t child=ctx->children[edge];
                if (child>=index || !ctx->values[child]) { free(buffer); ctx->error=2; return 2; }
                const double *x=ctx->values[child]->data;
                double cr=ctx->coefficient_real[edge], ci=ctx->coefficient_imag[edge];
                double ca=ctx->coefficient_abs[edge];
                for (uint64_t a=0;a<n;a++) {
                    double product_real=cr*x[a]-ci*x[n+a];
                    double product_imag=cr*x[n+a]+ci*x[a];
                    real[a]=real[a]+product_real;
                    imag[a]=imag[a]+product_imag;
                    absolute[a]=absolute[a]+ca*x[2*n+a];
                    error[a]=error[a]+ca*x[3*n+a];
                }
            }
            double gamma=gamma_n(8*(end-start)+8);
            for (uint64_t a=0;a<n;a++) error[a]=error[a]+gamma*absolute[a];
        } else if (kind==NODE_PRODUCT) {
            if (end-start!=2) { free(buffer); ctx->error=3; return 3; }
            uint64_t left=ctx->children[start],right=ctx->children[start+1];
            if (left>=index || right>=index || !ctx->values[left] || !ctx->values[right]) { free(buffer);ctx->error=2;return 2; }
            const double *x=ctx->values[left]->data,*y=ctx->values[right]->data;
            double gamma=gamma_n(8);
            for (uint64_t a=0;a<n;a++) {
                real[a]=x[a]*y[a]-x[n+a]*y[n+a];
                imag[a]=x[a]*y[n+a]+x[n+a]*y[a];
                absolute[a]=x[2*n+a]*y[2*n+a];
                /* Match the left-associative NumPy expression exactly. */
                double subtotal=x[2*n+a]*y[3*n+a]+y[2*n+a]*x[3*n+a];
                subtotal=subtotal+x[3*n+a]*y[3*n+a];
                error[a]=subtotal+gamma*absolute[a];
            }
        } else { free(buffer);ctx->error=3;return 3; }
        ctx->values[index]=buffer;ctx->live++;
        if (ctx->live>ctx->peak) ctx->peak=ctx->live;
        for (uint64_t edge=start;edge<end;edge++) {
            if (release_child(ctx,ctx->children[edge])) return ctx->error;
            ctx->edges++;
        }
        ctx->next_node=index+1;
    }
    return 0;
}

EXPORT int ng_outputs(GraphContext *ctx,const uint64_t *roots,uint64_t count,double *output) {
    if (!ctx || ctx->error || ctx->next_node!=ctx->node_count) return 3;
    for (uint64_t i=0;i<count;i++) {
        if (roots[i]>=ctx->node_count || !ctx->values[roots[i]]) return 2;
        memcpy(output+i*4*ctx->alpha_count,ctx->values[roots[i]]->data,(size_t)(4*ctx->alpha_count)*sizeof(double));
    }
    return 0;
}

EXPORT void ng_statistics(GraphContext *ctx,uint64_t *out) {
    out[0]=ctx->peak*4*ctx->alpha_count*sizeof(double);
    out[1]=ctx->allocated*4*ctx->alpha_count*sizeof(double);
    out[2]=ctx->edges;out[3]=ctx->next_node;
}

EXPORT uint32_t ng_binary64_contract(void) {
    return sizeof(double)==8 && DBL_MANT_DIG==53 && FLT_RADIX==2 ? 64 : 0;
}
