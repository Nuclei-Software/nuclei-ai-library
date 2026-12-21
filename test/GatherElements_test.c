#include "utils.h"

#define SIZE 32

BENCH_DECLARE_VAR()

// With VLEN=128, e8m4 holds 64 columns. The second chunk must keep its offset.
static int test_gatherelements_int8_chunks(void)
{
    enum { rows = 4, cols = 127, count = rows * cols };
    int dims[] = {cols, rows};
    int axis = 0;
    int8_t data[count], expected[count], actual[count];
    uint8_t indices[count];
    for (int i = 0; i < count; ++i) {
        data[i] = i % 125;
        indices[i] = i % rows;
    }

    struct onnx_tensor_t x = {.dims = dims, .ndim = 2, .datas = data, .ndata = count};
    struct onnx_tensor_t idx = {.dims = dims, .ndim = 2, .datas = indices, .ndata = count};
    struct onnx_tensor_t y = {.dims = dims, .ndim = 2, .datas = expected, .ndata = count};
    struct onnx_tensor_t *inputs[] = {&x, &idx};
    struct onnx_tensor_t *outputs[] = {&y};
    struct onnx_node_t node = {inputs, 2, outputs, 1, &axis};
    GatherElements_int8(&node);
    y.datas = actual;
    GatherElements_int8_rvv(&node);
    return verify_results_int8(expected, actual, count);
}

int test_gatherelements_int8(void)
{
    struct onnx_node_t *node;
    int8_t golden[SIZE * SIZE];
    int8_t *p;
    uint8_t *pidx;
    int axis = 0;
    int ret = 0;

    node = (struct onnx_node_t *)MALLOC_ASSERT(sizeof(struct onnx_node_t));
    node->ninput = 2;
    node->inputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->ninput);

    // origin tensor
    node->inputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[0]->ndata = SIZE * SIZE;
    node->inputs[0]->ndim = 2;
    node->inputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[0]->ndim);
    node->inputs[0]->dims[0] = SIZE;
    node->inputs[0]->dims[1] = SIZE;
    node->inputs[0]->datas = MALLOC_ASSERT(sizeof(int8_t) * node->inputs[0]->ndata);
    p = (int8_t *)node->inputs[0]->datas;
    for (int j = 0; j < node->inputs[0]->ndata; j++) {
        p[j] = rand();
    }

    // indices tensor
    node->inputs[1] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[1]->ndata = SIZE * SIZE;
    node->inputs[1]->ndim = 2;
    node->inputs[1]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[1]->ndim);
    node->inputs[1]->dims[0] = SIZE;
    node->inputs[1]->dims[1] = SIZE;
    node->inputs[1]->datas = MALLOC_ASSERT(sizeof(uint8_t) * node->inputs[1]->ndata);
    pidx = (uint8_t *)node->inputs[1]->datas;
    for (int j = 0; j < node->inputs[1]->ndata; j++) {
        pidx[j] = rand() % SIZE;
    }

    node->noutput = 1;
    node->outputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->noutput);
    node->outputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->outputs[0]->ndata = SIZE * SIZE;
    node->outputs[0]->ndim = 2;
    node->outputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->outputs[0]->ndim);
    node->outputs[0]->dims[0] = SIZE;
    node->outputs[0]->dims[1] = SIZE;
    node->outputs[0]->datas = MALLOC_ASSERT(sizeof(int8_t) * node->outputs[0]->ndata);
    node->priv = &axis;

    // golden test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(int8_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int8_axis0);
    GatherElements_int8(node);
    BENCH_END(GatherElements_int8_axis0);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(int8_t));

    // rvv optimization test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(int8_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int8_rvv_axis0);
    GatherElements_int8_rvv(node);
    BENCH_END(GatherElements_int8_rvv_axis0);

    // verify result with axis = 0
    ret |= verify_results_int8(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    // golden test with axis = 1
    axis = 1;
    memset(node->outputs[0]->datas, 0, sizeof(int8_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int8_axis1);
    GatherElements_int8(node);
    BENCH_END(GatherElements_int8_axis1);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(int8_t));

    // rvv optimization test with axis = 1
    memset(node->outputs[0]->datas, 0, sizeof(int8_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int8_rvv_axis1);
    GatherElements_int8_rvv(node);
    BENCH_END(GatherElements_int8_rvv_axis1);

    // verify result with axis = 1
    ret |= verify_results_int8(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    free(node->inputs[0]->datas);
    free(node->inputs[0]->dims);
    free(node->inputs[0]);
    free(node->inputs[1]->datas);
    free(node->inputs[1]->dims);
    free(node->inputs[1]);
    free(node->outputs[0]->datas);
    free(node->outputs[0]->dims);
    free(node->outputs[0]);
    free(node->inputs);
    free(node->outputs);
    free(node);

    return ret;
}

int test_gatherelements_int32(void)
{
    struct onnx_node_t *node;
    int32_t golden[SIZE * SIZE];
    int32_t *p;
    uint8_t *pidx;
    int axis = 0;
    int ret = 0;

    node = (struct onnx_node_t *)MALLOC_ASSERT(sizeof(struct onnx_node_t));
    node->ninput = 2;
    node->inputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->ninput);

    // origin tensor
    node->inputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[0]->ndata = SIZE * SIZE;
    node->inputs[0]->ndim = 2;
    node->inputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[0]->ndim);
    node->inputs[0]->dims[0] = SIZE;
    node->inputs[0]->dims[1] = SIZE;
    node->inputs[0]->datas = MALLOC_ASSERT(sizeof(int32_t) * node->inputs[0]->ndata);
    p = (int32_t *)node->inputs[0]->datas;
    for (int j = 0; j < node->inputs[0]->ndata; j++) {
        p[j] = rand();
    }

    // indices tensor
    node->inputs[1] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[1]->ndata = SIZE * SIZE;
    node->inputs[1]->ndim = 2;
    node->inputs[1]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[1]->ndim);
    node->inputs[1]->dims[0] = SIZE;
    node->inputs[1]->dims[1] = SIZE;
    node->inputs[1]->datas = MALLOC_ASSERT(sizeof(uint8_t) * node->inputs[1]->ndata);
    pidx = (uint8_t *)node->inputs[1]->datas;
    for (int j = 0; j < node->inputs[1]->ndata; j++) {
        pidx[j] = rand() % SIZE;
    }

    node->noutput = 1;
    node->outputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->noutput);
    node->outputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->outputs[0]->ndata = SIZE * SIZE;
    node->outputs[0]->ndim = 2;
    node->outputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->outputs[0]->ndim);
    node->outputs[0]->dims[0] = SIZE;
    node->outputs[0]->dims[1] = SIZE;
    node->outputs[0]->datas = MALLOC_ASSERT(sizeof(int32_t) * node->outputs[0]->ndata);
    node->priv = &axis;

    // golden test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(int32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int32_axis0);
    GatherElements_int32(node);
    BENCH_END(GatherElements_int32_axis0);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(int32_t));

    // rvv optimization test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(int32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int32_rvv_axis0);
    GatherElements_int32_rvv(node);
    BENCH_END(GatherElements_int32_rvv_axis0);

    // verify result with axis = 0
    ret |= verify_results_int32(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    // golden test with axis = 1
    axis = 1;
    memset(node->outputs[0]->datas, 0, sizeof(int32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int32_axis1);
    GatherElements_int32(node);
    BENCH_END(GatherElements_int32_axis1);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(int32_t));

    // rvv optimization test with axis = 1
    memset(node->outputs[0]->datas, 0, sizeof(int32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_int32_rvv_axis1);
    GatherElements_int32_rvv(node);
    BENCH_END(GatherElements_int32_rvv_axis1);

    // verify result with axis = 1
    ret |= verify_results_int32(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    free(node->inputs[0]->datas);
    free(node->inputs[0]->dims);
    free(node->inputs[0]);
    free(node->inputs[1]->datas);
    free(node->inputs[1]->dims);
    free(node->inputs[1]);
    free(node->outputs[0]->datas);
    free(node->outputs[0]->dims);
    free(node->outputs[0]);
    free(node->inputs);
    free(node->outputs);
    free(node);

    return ret;
}

#if defined(RISCV_FLOAT16_RVV_SUPPORTED)

int test_gatherelements_float16(void)
{
    struct onnx_node_t *node;
    float16_t golden[SIZE * SIZE];
    float16_t *p;
    uint8_t *pidx;
    int axis = 0;
    int ret = 0;

    node = (struct onnx_node_t *)MALLOC_ASSERT(sizeof(struct onnx_node_t));
    node->ninput = 2;
    node->inputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->ninput);

    // origin tensor
    node->inputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[0]->ndata = SIZE * SIZE;
    node->inputs[0]->ndim = 2;
    node->inputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[0]->ndim);
    node->inputs[0]->dims[0] = SIZE;
    node->inputs[0]->dims[1] = SIZE;
    node->inputs[0]->datas = MALLOC_ASSERT(sizeof(float16_t) * node->inputs[0]->ndata);
    p = (float16_t *)node->inputs[0]->datas;
    for (int j = 0; j < node->inputs[0]->ndata; j++) {
        p[j] = rand() * 1.0f;
    }

    // indices tensor
    node->inputs[1] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[1]->ndata = SIZE * SIZE;
    node->inputs[1]->ndim = 2;
    node->inputs[1]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[1]->ndim);
    node->inputs[1]->dims[0] = SIZE;
    node->inputs[1]->dims[1] = SIZE;
    node->inputs[1]->datas = MALLOC_ASSERT(sizeof(uint8_t) * node->inputs[1]->ndata);
    pidx = (uint8_t *)node->inputs[1]->datas;
    for (int j = 0; j < node->inputs[1]->ndata; j++) {
        pidx[j] = rand() % SIZE;
    }

    node->noutput = 1;
    node->outputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->noutput);
    node->outputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->outputs[0]->ndata = SIZE * SIZE;
    node->outputs[0]->ndim = 2;
    node->outputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->outputs[0]->ndim);
    node->outputs[0]->dims[0] = SIZE;
    node->outputs[0]->dims[1] = SIZE;
    node->outputs[0]->datas = MALLOC_ASSERT(sizeof(float16_t) * node->outputs[0]->ndata);
    node->priv = &axis;

    // golden test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(float16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float16_axis0);
    GatherElements_float16(node);
    BENCH_END(GatherElements_float16_axis0);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(float16_t));

    // rvv optimization test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(float16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float16_rvv_axis0);
    GatherElements_float16_rvv(node);
    BENCH_END(GatherElements_float16_rvv_axis0);

    // verify result with axis = 0
    ret |= verify_results_f16(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    // golden test with axis = 1
    axis = 1;
    memset(node->outputs[0]->datas, 0, sizeof(float16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float16_axis1);
    GatherElements_float16(node);
    BENCH_END(GatherElements_float16_axis1);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(float16_t));

    // rvv optimization test with axis = 1
    memset(node->outputs[0]->datas, 0, sizeof(float16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float16_rvv_axis1);
    GatherElements_float16_rvv(node);
    BENCH_END(GatherElements_float16_rvv_axis1);

    // verify result with axis = 1
    ret |= verify_results_f16(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    free(node->inputs[0]->datas);
    free(node->inputs[0]->dims);
    free(node->inputs[0]);
    free(node->inputs[1]->datas);
    free(node->inputs[1]->dims);
    free(node->inputs[1]);
    free(node->outputs[0]->datas);
    free(node->outputs[0]->dims);
    free(node->outputs[0]);
    free(node->inputs);
    free(node->outputs);
    free(node);

    return ret;
}

#endif /* #if defined(RISCV_FLOAT16_RVV_SUPPORTED) */

#if defined(RISCV_BFLOAT16_RVV_SUPPORTED)

int test_gatherelements_bfloat16(void)
{
    struct onnx_node_t *node;
    bfloat16_t golden[SIZE * SIZE];
    bfloat16_t *p;
    uint8_t *pidx;
    int axis = 0;
    int ret = 0;

    csr_set_bf16_mode();

    node = (struct onnx_node_t *)MALLOC_ASSERT(sizeof(struct onnx_node_t));
    node->ninput = 2;
    node->inputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->ninput);

    // origin tensor
    node->inputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[0]->ndata = SIZE * SIZE;
    node->inputs[0]->ndim = 2;
    node->inputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[0]->ndim);
    node->inputs[0]->dims[0] = SIZE;
    node->inputs[0]->dims[1] = SIZE;
    node->inputs[0]->datas = MALLOC_ASSERT(sizeof(bfloat16_t) * node->inputs[0]->ndata);
    p = (bfloat16_t *)node->inputs[0]->datas;
    for (int j = 0; j < node->inputs[0]->ndata; j++) {
        p[j] = rand() * 1.0f;
    }

    // indices tensor
    node->inputs[1] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[1]->ndata = SIZE * SIZE;
    node->inputs[1]->ndim = 2;
    node->inputs[1]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[1]->ndim);
    node->inputs[1]->dims[0] = SIZE;
    node->inputs[1]->dims[1] = SIZE;
    node->inputs[1]->datas = MALLOC_ASSERT(sizeof(uint8_t) * node->inputs[1]->ndata);
    pidx = (uint8_t *)node->inputs[1]->datas;
    for (int j = 0; j < node->inputs[1]->ndata; j++) {
        pidx[j] = rand() % SIZE;
    }

    node->noutput = 1;
    node->outputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->noutput);
    node->outputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->outputs[0]->ndata = SIZE * SIZE;
    node->outputs[0]->ndim = 2;
    node->outputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->outputs[0]->ndim);
    node->outputs[0]->dims[0] = SIZE;
    node->outputs[0]->dims[1] = SIZE;
    node->outputs[0]->datas = MALLOC_ASSERT(sizeof(bfloat16_t) * node->outputs[0]->ndata);
    node->priv = &axis;

    // golden test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(bfloat16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_bfloat16_axis0);
    GatherElements_bfloat16(node);
    BENCH_END(GatherElements_bfloat16_axis0);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(bfloat16_t));

    // rvv optimization test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(bfloat16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_bfloat16_rvv_axis0);
    GatherElements_bfloat16_rvv(node);
    BENCH_END(GatherElements_bfloat16_rvv_axis0);

    // verify result with axis = 0
    ret |= verify_results_bf16(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    // golden test with axis = 1
    axis = 1;
    memset(node->outputs[0]->datas, 0, sizeof(bfloat16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_bfloat16_axis1);
    GatherElements_bfloat16(node);
    BENCH_END(GatherElements_bfloat16_axis1);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(bfloat16_t));

    // rvv optimization test with axis = 1
    memset(node->outputs[0]->datas, 0, sizeof(bfloat16_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_bfloat16_rvv_axis1);
    GatherElements_bfloat16_rvv(node);
    BENCH_END(GatherElements_bfloat16_rvv_axis1);

    // verify result with axis = 1
    ret |= verify_results_bf16(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    free(node->inputs[0]->datas);
    free(node->inputs[0]->dims);
    free(node->inputs[0]);
    free(node->inputs[1]->datas);
    free(node->inputs[1]->dims);
    free(node->inputs[1]);
    free(node->outputs[0]->datas);
    free(node->outputs[0]->dims);
    free(node->outputs[0]);
    free(node->inputs);
    free(node->outputs);
    free(node);

	csr_clr_bf16_mode();

    return ret;
}

#endif /* #if defined(RISCV_BFLOAT16_RVV_SUPPORTED) */

int test_gatherelements_float32(void)
{
    struct onnx_node_t *node;
    float32_t golden[SIZE * SIZE];
    float32_t *p;
    uint8_t *pidx;
    int axis = 0;
    int ret = 0;

    node = (struct onnx_node_t *)MALLOC_ASSERT(sizeof(struct onnx_node_t));
    node->ninput = 2;
    node->inputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->ninput);

    // origin tensor
    node->inputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[0]->ndata = SIZE * SIZE;
    node->inputs[0]->ndim = 2;
    node->inputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[0]->ndim);
    node->inputs[0]->dims[0] = SIZE;
    node->inputs[0]->dims[1] = SIZE;
    node->inputs[0]->datas = MALLOC_ASSERT(sizeof(float32_t) * node->inputs[0]->ndata);
    p = (float32_t *)node->inputs[0]->datas;
    for (int j = 0; j < node->inputs[0]->ndata; j++) {
        p[j] = rand() * 1.0f;
    }

    // indices tensor
    node->inputs[1] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->inputs[1]->ndata = SIZE * SIZE;
    node->inputs[1]->ndim = 2;
    node->inputs[1]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->inputs[1]->ndim);
    node->inputs[1]->dims[0] = SIZE;
    node->inputs[1]->dims[1] = SIZE;
    node->inputs[1]->datas = MALLOC_ASSERT(sizeof(uint8_t) * node->inputs[1]->ndata);
    pidx = (uint8_t *)node->inputs[1]->datas;
    for (int j = 0; j < node->inputs[1]->ndata; j++) {
        pidx[j] = rand() % SIZE;
    }

    node->noutput = 1;
    node->outputs = (struct onnx_tensor_t **)MALLOC_ASSERT(sizeof(struct onnx_tensor_t *) * node->noutput);
    node->outputs[0] = (struct onnx_tensor_t *)MALLOC_ASSERT(sizeof(struct onnx_tensor_t));
    node->outputs[0]->ndata = SIZE * SIZE;
    node->outputs[0]->ndim = 2;
    node->outputs[0]->dims = (int *)MALLOC_ASSERT(sizeof(int) * node->outputs[0]->ndim);
    node->outputs[0]->dims[0] = SIZE;
    node->outputs[0]->dims[1] = SIZE;
    node->outputs[0]->datas = MALLOC_ASSERT(sizeof(float32_t) * node->outputs[0]->ndata);
    node->priv = &axis;

    // golden test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(float32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float32_axis0);
    GatherElements_float32(node);
    BENCH_END(GatherElements_float32_axis0);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(float32_t));

    // rvv optimization test with axis = 0
    memset(node->outputs[0]->datas, 0, sizeof(float32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float32_rvv_axis0);
    GatherElements_float32_rvv(node);
    BENCH_END(GatherElements_float32_rvv_axis0);

    // verify result with axis = 0
    ret |= verify_results_f32(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    // golden test with axis = 1
    axis = 1;
    memset(node->outputs[0]->datas, 0, sizeof(float32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float32_axis1);
    GatherElements_float32(node);
    BENCH_END(GatherElements_float32_axis1);
    memmove(golden, node->outputs[0]->datas, node->outputs[0]->ndata * sizeof(float32_t));

    // rvv optimization test with axis = 1
    memset(node->outputs[0]->datas, 0, sizeof(float32_t) * node->outputs[0]->ndata);
    BENCH_START(GatherElements_float32_rvv_axis1);
    GatherElements_float32_rvv(node);
    BENCH_END(GatherElements_float32_rvv_axis1);

    // verify result with axis = 1
    ret |= verify_results_f32(golden, node->outputs[0]->datas, node->outputs[0]->ndata);

    free(node->inputs[0]->datas);
    free(node->inputs[0]->dims);
    free(node->inputs[0]);
    free(node->inputs[1]->datas);
    free(node->inputs[1]->dims);
    free(node->inputs[1]);
    free(node->outputs[0]->datas);
    free(node->outputs[0]->dims);
    free(node->outputs[0]);
    free(node->inputs);
    free(node->outputs);
    free(node);

    return ret;
}

int test_gatherelements(void)
{
    int ret = 0;
    ret |= test_gatherelements_int8_chunks();
    ret |= test_gatherelements_int8();
    ret |= test_gatherelements_int32();
#if defined(RISCV_FLOAT16_RVV_SUPPORTED)
    ret |= test_gatherelements_float16();
#endif /* #if defined(RISCV_FLOAT16_RVV_SUPPORTED) */
#if defined(RISCV_BFLOAT16_RVV_SUPPORTED)
    ret |= test_gatherelements_bfloat16();
#endif /* #if defined(RISCV_BFLOAT16_RVV_SUPPORTED) */
    ret |= test_gatherelements_float32();
    return ret;
}