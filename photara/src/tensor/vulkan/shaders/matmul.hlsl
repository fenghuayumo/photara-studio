// Byte offsets allow a matrix to share a storage buffer with other tensor views.
// All remaining strides are in float elements. A zero batch stride broadcasts.
struct ProductLayout {
    uint rows, columns, inner, batches;
    uint lhsBytes, rhsBytes, resultBytes;
    uint lhsRow, lhsCol, rhsRow, rhsCol;
    uint lhsBatch, rhsBatch, resultBatch;
};
[[vk::push_constant]] ConstantBuffer<ProductLayout> layout;
[[vk::binding(0, 0)]] ByteAddressBuffer lhs;
[[vk::binding(1, 0)]] ByteAddressBuffer rhs;
[[vk::binding(2, 0)]] RWByteAddressBuffer result;

[numthreads(16, 16, 1)]
void main(uint3 position : SV_DispatchThreadID) {
    uint x = position.x, y = position.y, batch = position.z;
    if (x >= layout.columns || y >= layout.rows || batch >= layout.batches)
        return;
    uint a = layout.lhsBytes + 4 * (batch * layout.lhsBatch + y * layout.lhsRow);
    uint b = layout.rhsBytes + 4 * (batch * layout.rhsBatch + x * layout.rhsCol);
    float sum = 0;
    for (uint j = 0; j < layout.inner; ++j) {
        sum = mad(asfloat(lhs.Load(a)), asfloat(rhs.Load(b)), sum);
        a += 4 * layout.lhsCol;
        b += 4 * layout.rhsRow;
    }
    uint index = batch * layout.resultBatch + y * layout.columns + x;
    result.Store(layout.resultBytes + 4 * index, asuint(sum));
}
